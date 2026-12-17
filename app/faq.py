"""顾客端 FAQ 引擎：规则 → 意图分类 → Qdrant 检索。"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .config import get_settings, resolve_path
from .rag import vector_store
from .rag.embeddings import get_embedder

logger = logging.getLogger(__name__)

LABEL_NAMES = {
    0: "商品咨询",
    1: "团购核销",
    2: "退款售后",
    3: "配送查询",
    4: "转人工",
    5: "账号问题",
}

GREETING = re.compile(r"^(你好|您好|hi|hello|嗨|在吗|在么|在不在|有人吗)[\s!！。？?，,~～]*$", re.I)
THANKS = re.compile(r"^(谢谢|感谢|多谢|辛苦了|thanks|thank you)[\s!！。？?，,~～]*$", re.I)
BYE = re.compile(r"^(再见|拜拜|bye|goodbye)[\s!！。？?，,~～]*$", re.I)
HUMAN = re.compile(
    r"^(转人工|找人工|要人工|人工客服|人工服务|客服电话|找真人|转客服|我要投诉|投诉)[\s!！。？?，,~～]*$"
)

AFTER_SALES_PROBLEM = (
    "小了",
    "大了",
    "不合适",
    "不合身",
    "穿不下",
    "挤脚",
    "夹脚",
    "偏小",
    "偏大",
    "不合脚",
    "穿不上",
    "尺码不对",
    "坏了",
    "质量问题",
    "发错",
    "少发",
    "漏发",
)
AFTER_SALES_NEUTRAL = ("换货", "退货", "退款")

GREETING_REPLY = "您好呀～我是店铺客服助手，发货、物流、退换货、尺码、优惠都可以问我哟～"
THANKS_REPLY = "不客气呀～还有其他问题随时找我哟～"
BYE_REPLY = "好嘞，祝您购物愉快，拜拜哟～"
HANDOFF_REPLY = "已经帮您记下转人工啦，客服马上就来哟～您也可以先把订单号或具体问题发给我，我先帮您看看～"
FALLBACK_REPLY = "哎呀，我暂时没找到特别准确的答案…您可以换个说法，或者我帮您转人工看看哟～"


class FAQEngine:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.intent_session: ort.InferenceSession | None = None
        self.intent_tokenizer: Tokenizer | None = None
        self.intent_ready = False
        self.embedding_ready = False
        self.faq_count = 0

    def initialize(self) -> None:
        intent_path = resolve_path(self.settings.intent_model_path)
        tokenizer_path = resolve_path(self.settings.intent_tokenizer_path)
        try:
            sess_opts = ort.SessionOptions()
            threads = int(os.getenv("ORT_NUM_THREADS", "0") or 0)
            if threads > 0:
                sess_opts.intra_op_num_threads = threads
                sess_opts.inter_op_num_threads = 1
                sess_opts.enable_cpu_mem_arena = False
            self.intent_session = ort.InferenceSession(
                str(intent_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )
            tokenizer_file = tokenizer_path / "tokenizer.json"
            self.intent_tokenizer = Tokenizer.from_file(str(tokenizer_file))
            self.intent_tokenizer.enable_truncation(max_length=64)
            self.intent_tokenizer.enable_padding(length=64)
            self.intent_ready = True
            logger.info("intent model loaded: %s", intent_path)
        except Exception as exc:  # noqa: BLE001
            logger.error("intent model init failed: %s", exc)

        try:
            get_embedder()  # 显式验证向量模型可加载
            vector_store.ensure_collection()
            ingested = vector_store.ingest_defaults()
            self.faq_count = vector_store.count()
            self.embedding_ready = self.faq_count > 0
            logger.info("faq ready: count=%s ingested=%s", self.faq_count, ingested)
        except Exception as exc:  # noqa: BLE001
            logger.error("faq retrieval init failed: %s", exc)

    def status(self) -> dict:
        return {
            "intent_ready": self.intent_ready,
            "embedding_ready": self.embedding_ready,
            "faq_count": self.faq_count,
        }

    def classify(self, text: str) -> tuple[int, float]:
        if not self.intent_ready or self.intent_session is None or self.intent_tokenizer is None:
            return -1, 0.0
        encoding = self.intent_tokenizer.encode(text)
        logits = self.intent_session.run(
            ["logits"],
            {
                "input_ids": np.asarray([encoding.ids], dtype=np.int64),
                "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
                "token_type_ids": np.asarray([encoding.type_ids], dtype=np.int64),
            },
        )[0][0]
        exp = np.exp(logits - logits.max())
        probabilities = exp / exp.sum()
        label = int(probabilities.argmax())
        confidence = float(probabilities[label])
        if any(keyword in text for keyword in AFTER_SALES_PROBLEM + AFTER_SALES_NEUTRAL):
            return 2, max(confidence, 0.85)
        return label, confidence

    def search(self, text: str, top_k: int | None = None) -> list[dict]:
        if not self.embedding_ready:
            return []
        top_k = top_k or self.settings.faq_top_k
        vector = get_embedder().embed_one(text).tolist()
        results = vector_store.search(vector, top_k=max(top_k, 5))
        for item in results:
            # 自建 FAQ 略加权，避免被真实语料里的门店个案答案压过
            item["score"] = min(1.0, item["score"] + (0.05 if item.get("priority") else 0.0))
        results.sort(key=lambda item: item["score"], reverse=True)
        curated = [item for item in results if item.get("source") == "curated"]
        if curated and results and curated[0]["score"] >= results[0]["score"] - 0.08:
            results.remove(curated[0])
            results.insert(0, curated[0])
        return results[:top_k]

    def _warm_faq_reply(self, text: str, reply: str) -> str:
        if any(keyword in text for keyword in AFTER_SALES_PROBLEM):
            if not any(marker in reply for marker in ("不好意思", "抱歉", "别着急", "费心")):
                return "不好意思宝宝，让您费心啦，先别着急哟～" + reply
        elif any(keyword in text for keyword in AFTER_SALES_NEUTRAL):
            if not reply.startswith(("您好", "不好意思", "抱歉")):
                return "好嘞，我把相关规则帮您理一下哟～" + reply
        return reply

    def _rule_reply(self, text: str) -> dict | None:
        if GREETING.match(text):
            return self._reply(GREETING_REPLY, "rule_greeting")
        if THANKS.match(text):
            return self._reply(THANKS_REPLY, "rule_thanks")
        if BYE.match(text):
            return self._reply(BYE_REPLY, "rule_bye")
        if HUMAN.match(text):
            return self._reply(HANDOFF_REPLY, "handoff", intent="转人工")
        return None

    def _reply(
        self,
        reply: str,
        route: str,
        intent: str | None = None,
        confidence: float | None = None,
        sources: list[dict] | None = None,
    ) -> dict:
        return {
            "reply": reply,
            "route": route,
            "intent": intent,
            "confidence": confidence,
            "sources": sources or [],
            "latency_ms": 0.0,
        }

    def answer(self, message: str, top_k: int | None = None) -> dict:
        started = time.perf_counter()
        text = " ".join(message.strip().split())
        rule = self._rule_reply(text)
        if rule is not None:
            rule["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
            return rule

        if not self.embedding_ready:
            result = self._reply(FALLBACK_REPLY, "fallback")
            result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
            return result

        label, confidence = self.classify(text)
        intent_name = LABEL_NAMES.get(label)
        if label == 4 and confidence >= self.settings.intent_confidence_threshold:
            result = self._reply(HANDOFF_REPLY, "handoff", intent=intent_name, confidence=round(confidence, 4))
            result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
            return result

        results = self.search(text, top_k=top_k)
        best = results[0] if results else None
        if best is not None and best["score"] >= self.settings.faq_sim_threshold:
            sources = [
                {
                    "question": item["question"],
                    "category": item["category"],
                    "score": round(item["score"], 4),
                    "source": item["source"],
                }
                for item in results[:3]
            ]
            result = self._reply(
                self._warm_faq_reply(text, best["answer"]),
                "faq",
                intent=intent_name,
                confidence=round(confidence, 4),
                sources=sources,
            )
            result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
            return result

        if label == 4:
            result = self._reply(HANDOFF_REPLY, "handoff", intent=intent_name, confidence=round(confidence, 4))
        else:
            result = self._reply(FALLBACK_REPLY, "fallback", intent=intent_name, confidence=round(confidence, 4))
            result["sources"] = [
                {
                    "question": item["question"],
                    "category": item["category"],
                    "score": round(item["score"], 4),
                    "source": item["source"],
                }
                for item in results[:3]
            ]
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return result

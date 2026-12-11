"""导出部署模型：rbt3 意图分类 ONNX INT8 + BGE-small 向量 ONNX。

用法：
    python ml/export_onnx.py --run-dir ml/runs/20261210-223850-rbt3-expanded
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import PROCESSED, compute_metrics, load_jsonl

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
EXPANDED = ROOT / "data" / "processed_expanded"


class IntentWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).logits


class EmbeddingWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).last_hidden_state


def _export(model, inputs, output_path: Path, output_names: list[str]) -> None:
    # 固定 batch=1、seq=64；聊天一次一条，避免旧导出器与 transformers 5.x 的兼容问题
    torch.onnx.export(
        model,
        inputs,
        str(output_path),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=True,
    )


def _tokenizer_inputs(tokenizer, text: str = "这是一条测试文本", max_len: int = 64):
    encoded = tokenizer(
        [text],
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    token_type_ids = encoded.get("token_type_ids")
    if token_type_ids is None:
        token_type_ids = torch.zeros_like(input_ids)
    return input_ids, attention_mask, token_type_ids


def _intent_tokenizer(path: Path) -> Tokenizer:
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.enable_truncation(max_length=64)
    tokenizer.enable_padding(length=64)
    return tokenizer


def _predict_intent(session: ort.InferenceSession, tokenizer: Tokenizer, rows: list[dict]) -> list[int]:
    predictions: list[int] = []
    for row in rows:
        encoding = tokenizer.encode(row["text"])
        logits = session.run(
            ["logits"],
            {
                "input_ids": np.asarray([encoding.ids], dtype=np.int64),
                "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
                "token_type_ids": np.asarray([encoding.type_ids], dtype=np.int64),
            },
        )[0]
        predictions.append(int(logits.argmax(axis=1)[0]))
    return predictions


def _intent_latency(session: ort.InferenceSession, tokenizer: Tokenizer, text: str, repeats: int = 30) -> dict:
    encoding = tokenizer.encode(text)
    input_ids = np.asarray([encoding.ids], dtype=np.int64)
    attention_mask = np.asarray([encoding.attention_mask], dtype=np.int64)
    token_type_ids = np.asarray([encoding.type_ids], dtype=np.int64)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        session.run(
            ["logits"],
            {"input_ids": input_ids, "attention_mask": attention_mask, "token_type_ids": token_type_ids},
        )
        samples.append((time.perf_counter() - start) * 1000)
    return {
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
        "mean_ms": float(np.mean(samples)),
    }


def export_intent(run_dir: Path, base_model: Path) -> dict:
    MODELS.mkdir(parents=True, exist_ok=True)
    fp32_dir = MODELS / "intent_rbt3_fp32"
    fp32_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=6, attn_implementation="eager"
    )
    state = torch.load(run_dir / "model.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    model.save_pretrained(fp32_dir)
    tokenizer.save_pretrained(fp32_dir)

    tokenizer_dir = MODELS / "intent_tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    for name in ["tokenizer.json", "vocab.txt", "special_tokens_map.json", "tokenizer_config.json", "added_tokens.json"]:
        source = fp32_dir / name
        if source.exists():
            shutil.copy2(source, tokenizer_dir / name)

    inputs = _tokenizer_inputs(tokenizer)
    fp32_onnx = MODELS / "intent_rbt3_fp32.onnx"
    int8_onnx = MODELS / "intent_rbt3_int8.onnx"
    _export(IntentWrapper(model), inputs, fp32_onnx, ["logits"])
    quantize_dynamic(str(fp32_onnx), str(int8_onnx), weight_type=QuantType.QInt8)

    test = load_jsonl(PROCESSED / "intent_test.jsonl")
    real = load_jsonl(EXPANDED / "real_test.jsonl")
    onnx_tokenizer = _intent_tokenizer(tokenizer_dir / "tokenizer.json")
    results = {}
    for name, path in [("fp32", fp32_onnx), ("int8", int8_onnx)]:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        predictions = _predict_intent(session, onnx_tokenizer, test)
        real_predictions = _predict_intent(session, onnx_tokenizer, real)
        results[name] = {
            "test": compute_metrics([row["label"] for row in test], predictions),
            "real_test": compute_metrics([row["label"] for row in real], real_predictions),
            "latency": _intent_latency(session, onnx_tokenizer, test[0]["text"]),
            "size_mb": round(path.stat().st_size / 1024 / 1024, 2),
        }
        print(
            f"{name}: test_acc={results[name]['test']['accuracy']:.4f} "
            f"test_f1={results[name]['test']['macro_f1']:.4f} "
            f"real_acc={results[name]['real_test']['accuracy']:.4f} "
            f"p50={results[name]['latency']['p50_ms']:.2f}ms "
            f"size={results[name]['size_mb']}MB"
        )

    (MODELS / "intent_onnx_eval.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return results


def export_embedding(base_model: Path, max_len: int = 64) -> dict:
    MODELS.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    model = AutoModel.from_pretrained(base_model, attn_implementation="eager")
    model.eval()

    tokenizer_dir = MODELS / "bge_tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(tokenizer_dir)

    inputs = _tokenizer_inputs(tokenizer, max_len=max_len)
    onnx_path = MODELS / "bge-small-zh.onnx"
    _export(EmbeddingWrapper(model), inputs, onnx_path, ["last_hidden_state"])

    # 用 ONNX 与 PyTorch 的 CLS 归一化向量对比，确认导出一致性
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    samples = ["什么时候发货", "退款多久到账", "你好，在吗"]
    cosine = []
    dim = 0
    for text in samples:
        encoded = tokenizer(
            [text], padding="max_length", truncation=True, max_length=max_len, return_tensors="pt"
        )
        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(encoded["input_ids"])
        with torch.no_grad():
            torch_cls = model(**encoded).last_hidden_state[:, 0, :]
            torch_cls = torch.nn.functional.normalize(torch_cls, dim=-1).numpy()
        onnx_cls = session.run(
            ["last_hidden_state"],
            {
                "input_ids": encoded["input_ids"].numpy().astype(np.int64),
                "attention_mask": encoded["attention_mask"].numpy().astype(np.int64),
                "token_type_ids": token_type_ids.numpy().astype(np.int64),
            },
        )[0][:, 0, :]
        onnx_cls = onnx_cls / np.linalg.norm(onnx_cls, axis=1, keepdims=True)
        cosine.append(float(np.sum(torch_cls * onnx_cls)))
        dim = int(onnx_cls.shape[1])
    result = {
        "size_mb": round(onnx_path.stat().st_size / 1024 / 1024, 2),
        "dim": dim,
        "cosine_torch_vs_onnx": cosine,
    }
    (MODELS / "bge_onnx_eval.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("embedding:", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="ml/runs/20261210-223850-rbt3-expanded")
    parser.add_argument("--base-model", default="model_cache/modelscope/dienstag_rbt3")
    parser.add_argument("--bge-model", default="model_cache/modelscope/BAAI_bge-small-zh-v1.5")
    args = parser.parse_args()
    print("intent export...")
    export_intent(Path(args.run_dir), Path(args.base_model))
    print("embedding export...")
    export_embedding(Path(args.bge_model))


if __name__ == "__main__":
    main()

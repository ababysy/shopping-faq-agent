"""FastAPI 入口：健康检查、顾客/商家 Agent、FAQ 检索、SSE 流式。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import redis
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import memory
from .agents.customer import CustomerAgent
from .agents.merchant import MerchantAgent
from .config import get_settings
from .db import check_db, ensure_chat_session, init_db, log_chat_message
from .faq import FAQEngine
from .rag import vector_store
from .rag.vector_store import get_qdrant
from .schemas import ChatRequest, ChatResponse, FaqSearchResponse
from .seed import seed_all

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

settings = get_settings()
STATIC_DIR = Path(__file__).resolve().parent / "static"
faq_engine = FAQEngine()
customer_agent = CustomerAgent(faq_engine)
merchant_agent = MerchantAgent()
ORDER_RE = re.compile(r"SO\d{10}")
TOOL_HINTS = ("我的订单", "订单号", "物流", "到哪", "快递单号", "催发货", "推荐", "有没有货", "库存", "小了", "大了", "不合适", "不合身", "穿不下", "挤脚", "夹脚", "偏小", "偏大", "不合脚", "穿不上", "尺码不对")
# ponytail: 单进程滑动窗口 IP 限流（上限 5000 IP）；多实例部署请改用网关或 Redis 限流
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, deque[float]] = {}


def _enforce_rate_limit(http_request: Request) -> None:
    limit = settings.rate_limit_per_minute
    if limit <= 0:
        return
    forwarded = http_request.headers.get("x-forwarded-for", "")
    client_ip = (
        forwarded.split(",")[0].strip()
        if forwarded
        else (http_request.client.host if http_request.client else "unknown")
    )
    now = time.monotonic()
    cutoff = now - 60.0
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS.get(client_ip)
        if bucket is None:
            if len(_RATE_BUCKETS) >= 5000:
                _RATE_BUCKETS.clear()
            bucket = deque()
            _RATE_BUCKETS[client_ip] = bucket
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试。")
        bucket.append(now)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        init_db()
        seed_all()
        logger.info("database ready")
    except Exception as exc:  # noqa: BLE001
        logger.error("database init failed: %s", exc.__class__.__name__)

    faq_engine.initialize()
    logger.info("faq engine status: %s", faq_engine.status())
    yield
    try:
        get_qdrant().close()
    except Exception as exc:  # noqa: BLE001
        logger.warning("qdrant close skipped: %s", exc.__class__.__name__)


app = FastAPI(
    title="简易购物自动问答系统",
    version="0.4.0",
    description="《深度学习实践》大作业 · 进阶题 4",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _check_postgres() -> str:
    try:
        check_db()
        return "ok"
    except Exception as exc:  # noqa: BLE001
        return f"error: {exc.__class__.__name__}"


def _check_qdrant() -> str:
    try:
        vector_store.check_health()
        return "ok"
    except Exception as exc:  # noqa: BLE001
        return f"error: {exc.__class__.__name__}"


def _check_redis() -> str:
    if memory.is_memory_mode():
        return "ok"
    try:
        client = redis.Redis.from_url(
            settings.redis_url, socket_timeout=2, socket_connect_timeout=2
        )
        client.ping()
        return "ok"
    except Exception as exc:  # noqa: BLE001
        return f"error: {exc.__class__.__name__}"


def _check_models() -> str:
    status = faq_engine.status()
    if status["intent_ready"] and status["embedding_ready"]:
        return "ok"
    return f"error: intent={status['intent_ready']} embedding={status['embedding_ready']}"


def _should_use_agent(message: str, faq_result: dict) -> bool:
    route = faq_result.get("route", "")
    if route in {"rule_greeting", "rule_thanks", "rule_bye", "handoff"}:
        return False
    if ORDER_RE.search(message) or any(keyword in message for keyword in TOOL_HINTS):
        return True
    if route == "faq":
        best_score = (faq_result.get("sources") or [{}])[0].get("score", 0)
        return best_score < 0.70
    return True


def _prepare_session(session_id: str | None, channel: str, customer_id: int | None = None) -> str:
    sid = session_id or str(uuid.uuid4())
    try:
        return str(ensure_chat_session(sid, customer_id, channel))
    except Exception as exc:  # noqa: BLE001
        logger.warning("ensure session failed: %s", exc.__class__.__name__)
        return sid


def _log_turn(session_id: str, message: str, result: dict) -> None:
    memory.append_message(session_id, "user", message)
    memory.append_message(session_id, "assistant", result["reply"])
    try:
        log_chat_message(session_id, "user", message, latency_ms=result.get("latency_ms"))
        log_chat_message(
            session_id,
            "assistant",
            result["reply"],
            intent=result.get("intent"),
            tool_calls=result.get("tool_calls", []),
            latency_ms=result.get("latency_ms"),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("chat log failed: %s", exc.__class__.__name__)


def _customer_answer(message: str, session_id: str, customer_id: int | None) -> dict:
    faq_result = faq_engine.answer(message)
    if _should_use_agent(message, faq_result):
        result = customer_agent.answer(message, session_id, customer_id)
    else:
        result = dict(faq_result)
        result.setdefault("tool_calls", [])
    if result.get("intent") is None:
        result["intent"] = faq_result.get("intent")
        result["confidence"] = faq_result.get("confidence")
    if result.get("route") == "handoff":
        ticket_result = customer_agent.tools.execute(
            "handoff", {"reason": message}, session_id
        )
        result["tool_calls"] = [ticket_result]
        ticket_id = (ticket_result.get("data") or {}).get("ticket_id")
        if ticket_id:
            result["reply"] += f" 工单号：{ticket_id}。"
    result["session_id"] = session_id
    return result


def _merchant_answer(message: str, session_id: str) -> dict:
    result = merchant_agent.answer(message, session_id)
    result["session_id"] = session_id
    return result


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _chunks(text: str, size: int = 18) -> list[str]:
    return [text[index : index + size] for index in range(0, len(text), size)] or [""]


async def _stream_turn(kind: str, message: str, session_id: str, customer_id: int | None = None):
    yield _sse("meta", {"session_id": session_id, "mode": kind})
    yield _sse("status", {"text": "正在理解您的问题…"})
    try:
        if kind == "customer":
            result = await asyncio.to_thread(_customer_answer, message, session_id, customer_id)
        else:
            result = await asyncio.to_thread(_merchant_answer, message, session_id)
        _log_turn(session_id, message, result)
    except Exception as exc:  # noqa: BLE001
        logger.exception("%s stream failed", kind)
        yield _sse("error", {"message": "服务暂时不可用，请稍后重试。"})
        return

    for item in result.get("tool_calls", []):
        yield _sse(
            "tool",
            {
                "tool": item.get("tool"),
                "ok": item.get("ok"),
                "summary": item.get("summary"),
                "latency_ms": item.get("latency_ms"),
            },
        )
    yield _sse("status", {"text": "正在整理回答…"})
    for chunk in _chunks(result.get("reply", "")):
        yield _sse("delta", {"text": chunk})
        await asyncio.sleep(0.012)
    yield _sse("done", result)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/version")
def version() -> dict:
    return {"name": "shopping-faq-agent", "version": app.version}


@app.post("/api/chat/customer", response_model=ChatResponse)
def chat_customer(request: ChatRequest, http_request: Request) -> ChatResponse:
    _enforce_rate_limit(http_request)
    session_id = _prepare_session(request.session_id, "customer", request.customer_id)
    result = _customer_answer(request.message, session_id, request.customer_id)
    _log_turn(session_id, request.message, result)
    return ChatResponse(**result)


@app.post("/api/chat/customer/stream")
async def chat_customer_stream(request: ChatRequest, http_request: Request) -> StreamingResponse:
    _enforce_rate_limit(http_request)
    session_id = _prepare_session(request.session_id, "customer", request.customer_id)
    return StreamingResponse(
        _stream_turn("customer", request.message, session_id, request.customer_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/chat/merchant", response_model=ChatResponse)
def chat_merchant(request: ChatRequest, http_request: Request) -> ChatResponse:
    _enforce_rate_limit(http_request)
    session_id = _prepare_session(request.session_id, "merchant")
    result = _merchant_answer(request.message, session_id)
    _log_turn(session_id, request.message, result)
    return ChatResponse(**result)


@app.post("/api/chat/merchant/stream")
async def chat_merchant_stream(request: ChatRequest, http_request: Request) -> StreamingResponse:
    _enforce_rate_limit(http_request)
    session_id = _prepare_session(request.session_id, "merchant")
    return StreamingResponse(
        _stream_turn("merchant", request.message, session_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/merchant/overview")
def merchant_overview() -> dict:
    return merchant_agent.tools.execute("inventory_overview", {})


@app.get("/api/faq/search", response_model=FaqSearchResponse)
def faq_search(q: str, top_k: int = 5) -> FaqSearchResponse:
    results = faq_engine.search(q, top_k=min(max(top_k, 1), 10))
    return FaqSearchResponse(query=q, results=results)


@app.get("/health")
def health() -> JSONResponse:
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {
            "postgres": pool.submit(_check_postgres),
            "qdrant": pool.submit(_check_qdrant),
            "redis": pool.submit(_check_redis),
            "models": pool.submit(_check_models),
        }
        checks = {"app": "ok", **{name: future.result() for name, future in futures.items()}}
    ok = all(value == "ok" for value in checks.values())
    return JSONResponse(checks, status_code=200 if ok else 503)

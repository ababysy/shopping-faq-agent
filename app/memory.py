"""会话短期记忆：优先 Redis，未配置或不可用时自动降级为进程内 TTL 缓存。"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict

import redis

from .config import get_settings

logger = logging.getLogger(__name__)

# ponytail: 单进程内存缓存上限 2000 会话；多 worker 部署请配置外部 REDIS_URL
_MEM_LOCK = threading.Lock()
_MEM_MAX_SESSIONS = 2000
_MEM_STORE: OrderedDict[str, tuple[float, list[dict]]] = OrderedDict()


def is_memory_mode() -> bool:
    url = (get_settings().redis_url or "").strip().lower()
    return url in {"", "memory", "none"}


def _client() -> redis.Redis:
    settings = get_settings()
    return redis.Redis.from_url(
        settings.redis_url,
        decode_responses=True,
        socket_timeout=2,
        socket_connect_timeout=2,
    )


def _key(session_id: str) -> str:
    return f"session:{session_id}:messages"


def _mem_load(session_id: str, limit: int) -> list[dict]:
    now = time.monotonic()
    with _MEM_LOCK:
        entry = _MEM_STORE.get(session_id)
        if not entry:
            return []
        expires_at, messages = entry
        if expires_at <= now:
            _MEM_STORE.pop(session_id, None)
            return []
        _MEM_STORE.move_to_end(session_id)
        return list(messages[-limit:])


def _mem_append(session_id: str, role: str, content: str, ttl: int) -> None:
    now = time.monotonic()
    with _MEM_LOCK:
        entry = _MEM_STORE.get(session_id)
        messages = list(entry[1]) if entry and entry[0] > now else []
        messages.append({"role": role, "content": content})
        _MEM_STORE[session_id] = (now + ttl, messages[-20:])
        _MEM_STORE.move_to_end(session_id)
        while len(_MEM_STORE) > _MEM_MAX_SESSIONS:
            _MEM_STORE.popitem(last=False)


def load_history(session_id: str, limit: int = 10) -> list[dict]:
    if not session_id:
        return []
    if is_memory_mode():
        return _mem_load(session_id, limit)
    try:
        raw = _client().lrange(_key(session_id), -limit, -1)
    except Exception as exc:  # noqa: BLE001
        logger.warning("redis load failed, falling back to memory: %s", exc.__class__.__name__)
        return _mem_load(session_id, limit)
    history = []
    for item in raw:
        try:
            history.append(json.loads(item))
        except json.JSONDecodeError:
            continue
    return history


def append_message(session_id: str, role: str, content: str) -> None:
    if not session_id:
        return
    settings = get_settings()
    if is_memory_mode():
        _mem_append(session_id, role, content, settings.session_ttl_seconds)
        return
    try:
        client = _client()
        key = _key(session_id)
        client.rpush(key, json.dumps({"role": role, "content": content}, ensure_ascii=False))
        client.ltrim(key, -20, -1)
        client.expire(key, settings.session_ttl_seconds)
    except Exception as exc:  # noqa: BLE001
        logger.warning("redis append failed, falling back to memory: %s", exc.__class__.__name__)
        _mem_append(session_id, role, content, settings.session_ttl_seconds)

"""Redis 会话短期记忆：最近 N 轮消息。"""

from __future__ import annotations

import json
import logging

import redis

from .config import get_settings

logger = logging.getLogger(__name__)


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


def load_history(session_id: str, limit: int = 10) -> list[dict]:
    if not session_id:
        return []
    try:
        raw = _client().lrange(_key(session_id), -limit, -1)
    except Exception as exc:  # noqa: BLE001
        logger.warning("redis load failed: %s", exc.__class__.__name__)
        return []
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
    try:
        client = _client()
        key = _key(session_id)
        client.rpush(key, json.dumps({"role": role, "content": content}, ensure_ascii=False))
        client.ltrim(key, -20, -1)
        client.expire(key, settings.session_ttl_seconds)
    except Exception as exc:  # noqa: BLE001
        logger.warning("redis append failed: %s", exc.__class__.__name__)

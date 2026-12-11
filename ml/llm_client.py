"""极简 DeepSeek JSON 客户端（供数据标注/改写脚本使用）。

只从 .env 读取 Key，不打印 Key；失败重试；返回解析后的 dict。
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def _load_env() -> dict[str, str]:
    values: dict[str, str] = {}
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


class DeepSeekClient:
    def __init__(self, model: str | None = None) -> None:
        env = _load_env()
        self.api_key = env.get("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY 为空，请先在 .env 中填写")
        self.base_url = env.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
        self.model = model or env.get("DEEPSEEK_MODEL", "deepseek-chat")
        self.timeout = int(env.get("LLM_TIMEOUT_SECONDS", "60"))

    def chat_json(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 160,
        max_retries: int = 5,
    ) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
                if response.status_code == 429 or response.status_code >= 500:
                    raise RuntimeError(f"retryable status {response.status_code}")
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"].strip()
                if content.startswith("```"):
                    content = content.strip("`")
                    if content.startswith("json"):
                        content = content[4:]
                return json.loads(content)
            except Exception as exc:  # noqa: BLE001 - 统一重试
                last_error = exc
                if attempt == max_retries - 1:
                    break
                time.sleep(min(20, 2**attempt + random.random()))
        raise RuntimeError(f"DeepSeek call failed: {last_error}")

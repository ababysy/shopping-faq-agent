"""DeepSeek API 客户端（应用侧）：文本/JSON 两种调用，带重试。"""

from __future__ import annotations

import json
import logging
import random
import time

import httpx

from .config import get_settings

logger = logging.getLogger(__name__)


class DeepSeekClient:
    def __init__(self) -> None:
        settings = get_settings()
        self.api_key = settings.deepseek_api_key
        self.base_url = settings.deepseek_base_url.rstrip("/")
        self.model = settings.deepseek_model
        self.timeout = settings.llm_timeout_seconds
        self.retries = settings.llm_max_retries

    def _chat(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 400,
        json_mode: bool = False,
    ) -> str:
        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is empty")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json",
                        },
                    )
                if response.status_code == 429 or response.status_code >= 500:
                    raise RuntimeError(f"retryable status {response.status_code}")
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"].strip()
                return content
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt >= self.retries:
                    break
                time.sleep(min(8, 1.5**attempt + random.random()))
        raise RuntimeError(f"DeepSeek call failed: {last_error}")

    def chat_text(self, system: str, user: str, max_tokens: int = 400) -> str:
        return self._chat(system, user, temperature=0.2, max_tokens=max_tokens, json_mode=False)

    def chat_json(self, system: str, user: str, max_tokens: int = 500) -> dict:
        content = self._chat(system, user, temperature=0.0, max_tokens=max_tokens, json_mode=True)
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        return json.loads(content)

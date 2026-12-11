from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    session_id: str | None = None
    customer_id: int | None = None


class ChatResponse(BaseModel):
    reply: str
    route: str
    intent: str | None = None
    confidence: float | None = None
    sources: list[dict] = Field(default_factory=list)
    tool_calls: list[dict] = Field(default_factory=list)
    session_id: str = ""
    latency_ms: float


class FaqSearchResponse(BaseModel):
    query: str
    results: list[dict]

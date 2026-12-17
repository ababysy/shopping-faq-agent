from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


class Settings(BaseSettings):
    """所有配置来自环境变量 / .env；不在代码里硬编码密钥。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # 应用
    app_host: str = "0.0.0.0"
    app_port: int = Field(default=8000, validation_alias=AliasChoices("PORT", "APP_PORT"))
    log_level: str = "INFO"
    tz: str = "Asia/Shanghai"
    rate_limit_per_minute: int = 30

    # 数据服务（云端单容器可设为 sqlite:///./data/shop.db 与 REDIS_URL=memory）
    database_url: str = "postgresql+psycopg://shop:shop_dev_password@localhost:5432/shop_assistant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_mode: str = "local"  # 本机与单容器默认嵌入式；server 仅保留兼容
    qdrant_path: str = "./data/qdrant_local"
    qdrant_api_key: str | None = None
    redis_url: str = "redis://localhost:6379/0"

    # 会话
    session_ttl_seconds: int = 86400
    session_max_turns: int = 10

    # 大模型（D4 使用；D1 只保留配置）
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    llm_timeout_seconds: int = 30
    llm_max_retries: int = 2

    # 模型与检索（D3 使用）
    intent_model_path: str = "models/intent_rbt3_int8.onnx"
    intent_tokenizer_path: str = "models/intent_tokenizer"
    intent_confidence_threshold: float = 0.60
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_onnx_path: str = "models/bge-small-zh-int8.onnx"
    embedding_tokenizer_path: str = "models/bge_tokenizer"
    hf_endpoint: str = "https://hf-mirror.com"
    model_cache_dir: str = "./model_cache"
    faq_sim_threshold: float = 0.55
    faq_top_k: int = 5
    policy_top_k: int = 3


@lru_cache
def get_settings() -> Settings:
    return Settings()

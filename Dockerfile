FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    ORT_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    DATABASE_URL=sqlite:///./data/shop.db \
    REDIS_URL=memory \
    QDRANT_MODE=local \
    QDRANT_PATH=./data/qdrant_local \
    APP_HOST=0.0.0.0 \
    PORT=7860

WORKDIR /app

RUN useradd -m -u 1000 appuser

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data/seed ./data/seed
COPY data/processed/faq_cleaned.jsonl ./data/processed/faq_cleaned.jsonl
COPY models/intent_tokenizer ./models/intent_tokenizer
COPY models/bge_tokenizer ./models/bge_tokenizer
COPY scripts/download_models.py ./scripts/download_models.py

# 构建时下载两个 INT8 ONNX 模型（约 60MB）并预热本地 Qdrant 索引，降低运行时内存并加速冷启动
RUN python scripts/download_models.py \
    && python -c "from app.rag.vector_store import ingest_defaults, get_qdrant; print('preheated:', ingest_defaults()); get_qdrant().close()" \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips='*'"]

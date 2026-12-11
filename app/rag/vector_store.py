"""Qdrant FAQ 知识库：建集合、幂等入库、向量检索。"""

from __future__ import annotations

import json
import logging
import uuid
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient, models

from ..config import PROJECT_ROOT, get_settings, resolve_path
from .embeddings import get_embedder

logger = logging.getLogger(__name__)

COLLECTION = "kb_faq"
VECTOR_SIZE = 512


@lru_cache(maxsize=1)
def get_qdrant() -> QdrantClient:
    settings = get_settings()
    if settings.qdrant_mode.lower() == "local":
        path = resolve_path(settings.qdrant_path)
        path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(path))
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=5,
    )


def ensure_collection() -> None:
    client = get_qdrant()
    try:
        exists = client.collection_exists(COLLECTION)
    except AttributeError:
        exists = COLLECTION in {item.name for item in client.get_collections().collections}
    if not exists:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
        )
        logger.info("created qdrant collection %s", COLLECTION)


def _point_id(question: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, question))


def _load_rows() -> list[dict]:
    rows: dict[str, dict] = {}
    seed_path = PROJECT_ROOT / "data" / "seed" / "faq_seed.json"
    if seed_path.exists():
        for item in json.loads(seed_path.read_text(encoding="utf-8")):
            question = str(item["question"]).strip()
            rows.setdefault(
                question,
                {
                    "question": question,
                    "answer": str(item["answer"]).strip(),
                    "category": item.get("category", "其他"),
                    "source": "curated",
                    "priority": 1,
                    "aliases": item.get("aliases", []),
                },
            )
    cleaned_path = PROJECT_ROOT / "data" / "processed" / "faq_cleaned.jsonl"
    if cleaned_path.exists():
        for line in cleaned_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            question = str(item["question"]).strip()
            rows.setdefault(
                question,
                {
                    "question": question,
                    "answer": str(item["answer"]).strip(),
                    "category": item.get("category", "其他"),
                    "source": "public_dialogue",
                    "priority": 0,
                    "aliases": [],
                },
            )
    return list(rows.values())


def ingest_defaults() -> int:
    """幂等写入自建 FAQ + 清洗后的真实 FAQ；返回写入条数。"""
    ensure_collection()
    client = get_qdrant()
    rows = _load_rows()
    if not rows:
        return 0

    embedder = get_embedder()
    points = []
    for row in rows:
        embed_text = row["question"]
        if row.get("aliases"):
            embed_text += " " + " ".join(row["aliases"])
        vector = embedder.embed_one(embed_text).tolist()
        points.append(
            models.PointStruct(
                id=_point_id(row["question"]),
                vector=vector,
                payload=row,
            )
        )
    for start in range(0, len(points), 64):
        client.upsert(collection_name=COLLECTION, points=points[start : start + 64])
    logger.info("ingested %s faq points", len(points))
    return len(points)


def search(query_vector: list[float], top_k: int = 5) -> list[dict]:
    client = get_qdrant()
    if hasattr(client, "query_points"):
        response = client.query_points(
            collection_name=COLLECTION,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        hits = response.points
    else:
        hits = client.search(
            collection_name=COLLECTION,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
        )
    return [
        {
            "score": float(hit.score),
            "question": (hit.payload or {}).get("question", ""),
            "answer": (hit.payload or {}).get("answer", ""),
            "category": (hit.payload or {}).get("category", ""),
            "source": (hit.payload or {}).get("source", ""),
            "priority": (hit.payload or {}).get("priority", 0),
        }
        for hit in hits
    ]


def count() -> int:
    try:
        return get_qdrant().count(collection_name=COLLECTION, exact=True).count
    except Exception:  # noqa: BLE001
        return 0

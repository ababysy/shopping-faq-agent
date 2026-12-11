"""评估导出后的意图 ONNX 模型（fp32 / int8）在模板与真实测试集上的表现。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import PROCESSED, compute_metrics, load_jsonl

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
EXPANDED = ROOT / "data" / "processed_expanded"


def predict(session: ort.InferenceSession, tokenizer: Tokenizer, text: str) -> int:
    encoding = tokenizer.encode(text)
    logits = session.run(
        ["logits"],
        {
            "input_ids": np.asarray([encoding.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
            "token_type_ids": np.asarray([encoding.type_ids], dtype=np.int64),
        },
    )[0]
    return int(logits.argmax(axis=1)[0])


def evaluate(path: Path, test: list[dict], real: list[dict], tokenizer: Tokenizer) -> dict:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    test_pred = [predict(session, tokenizer, row["text"]) for row in test]
    real_pred = [predict(session, tokenizer, row["text"]) for row in real]
    samples = []
    for index in range(30):
        text = test[index % len(test)]["text"]
        start = time.perf_counter()
        predict(session, tokenizer, text)
        samples.append((time.perf_counter() - start) * 1000)
    return {
        "test": compute_metrics([row["label"] for row in test], test_pred),
        "real_test": compute_metrics([row["label"] for row in real], real_pred),
        "latency_ms": {
            "p50": float(np.percentile(samples, 50)),
            "p95": float(np.percentile(samples, 95)),
            "mean": float(np.mean(samples)),
        },
        "size_mb": round(path.stat().st_size / 1024 / 1024, 2),
    }


def main() -> None:
    tokenizer = Tokenizer.from_file(str(MODELS / "intent_tokenizer" / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=64)
    tokenizer.enable_padding(length=64)
    test = load_jsonl(PROCESSED / "intent_test.jsonl")
    real = load_jsonl(EXPANDED / "real_test.jsonl")

    results = {}
    for name, path in [
        ("fp32", MODELS / "intent_rbt3_fp32.onnx"),
        ("int8", MODELS / "intent_rbt3_int8.onnx"),
    ]:
        if not path.exists():
            print("missing", path)
            continue
        result = evaluate(path, test, real, tokenizer)
        results[name] = result
        print(
            f"{name}: test_acc={result['test']['accuracy']:.4f} test_f1={result['test']['macro_f1']:.4f} "
            f"real_acc={result['real_test']['accuracy']:.4f} real_f1={result['real_test']['macro_f1']:.4f} "
            f"p50={result['latency_ms']['p50']:.2f}ms size={result['size_mb']}MB"
        )

    (MODELS / "intent_onnx_eval.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

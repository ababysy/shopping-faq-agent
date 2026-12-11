"""同义改写扩充训练集（仅训练集，不碰 dev/test）。

输入：data/processed/intent_train.jsonl
输出：data/processed/paraphrase_train.jsonl

用法：
    python ml/augment_paraphrase.py --limit 20 --workers 4   # 试点
    python ml/augment_paraphrase.py --workers 8              # 全量
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_client import DeepSeekClient

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "intent_train.jsonl"
DEV = ROOT / "data" / "processed" / "intent_dev.jsonl"
TEST = ROOT / "data" / "processed" / "intent_test.jsonl"
OUTPUT = ROOT / "data" / "processed" / "paraphrase_train.jsonl"

PROMPT = """你是中文电商客服语料改写员。把用户问题改写成 2 条意思相同、说法不同的问题：
- 保持原意图不变，不添加新信息；
- 口语化，像真实用户提问，可以换同义词、调整语序；
- 两条之间也要有差异。
只输出 JSON：{"paraphrases": ["第一条", "第二条"]}"""


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def paraphrase_one(client: DeepSeekClient, row: dict) -> list[str]:
    data = client.chat_json(
        PROMPT,
        f"原问题：{row['text']}",
        temperature=0.7,
        max_tokens=160,
    )
    items = data.get("paraphrases") or []
    return [str(item).strip() for item in items if str(item).strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()

    rows = load_rows(INPUT)
    if args.limit:
        rows = rows[: args.limit]
    seen = {row["text"] for row in load_rows(INPUT) + load_rows(DEV) + load_rows(TEST)}
    seen |= {row["text"] for row in rows}
    client = DeepSeekClient()

    results: list[dict] = []
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(paraphrase_one, client, row): row for row in rows}
        for done, future in enumerate(as_completed(futures), start=1):
            row = futures[future]
            try:
                candidates = future.result()
            except Exception as exc:  # noqa: BLE001
                errors += 1
                candidates = []
                print(f"  error: {row['text'][:20]} -> {exc.__class__.__name__}")
            for text in candidates:
                if not (3 <= len(text) <= 80) or text in seen:
                    continue
                ratio = SequenceMatcher(None, row["text"], text).ratio()
                if ratio > 0.95 or ratio < 0.3:
                    continue
                seen.add(text)
                results.append(
                    {
                        "text": text,
                        "label": row["label"],
                        "label_name": row["label_name"],
                        "source": "paraphrase",
                        "parent": row["text"],
                        "similarity": round(ratio, 3),
                    }
                )
            if done % 50 == 0 or done == len(rows):
                print(f"  processed {done}/{len(rows)} generated={len(results)} errors={errors}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for item in results:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"saved {output} rows={len(results)} errors={errors}")
    print("distribution:", dict(Counter(item["label_name"] for item in results)))
    print("sample:", [item["text"] for item in results[:8]])


if __name__ == "__main__":
    main()

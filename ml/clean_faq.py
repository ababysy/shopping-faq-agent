"""把真实对话挖出的 FAQ 候选清洗成标准问答对。

输入：data/processed/faq_from_dialogues.jsonl
输出：data/processed/faq_cleaned.jsonl

用法：
    python ml/clean_faq.py --limit 50 --workers 4   # 试点
    python ml/clean_faq.py --workers 8              # 全量
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_client import DeepSeekClient

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "faq_from_dialogues.jsonl"
OUTPUT = ROOT / "data" / "processed" / "faq_cleaned.jsonl"

PROMPT = """你是电商客服知识库编辑。给定一条来自真实对话的问答对，判断它能否作为独立 FAQ：
- 问题必须不依赖上下文、能被单独理解；
- 答案必须明确、可复用，不含个人订单号、手机号、地址等隐私；
- 若可以，把答案改写成 1-3 句标准客服回答，保留原意，不编造新政策；
- 若不可以（问题依赖上下文、答案含糊、与电商无关），keep 设为 false。
类别只能是：发货时效、物流配送、退换货、退款、尺码材质、优惠活动、发票、账号订单、其他。
只输出 JSON：{"keep": true 或 false, "question": "标准化问题", "answer": "标准化答案", "category": "类别", "reason": "不超过20字"}"""


def clean_one(client: DeepSeekClient, row: dict) -> dict | None:
    payload = f"问题：{row['question']}\n原答案：{row['answer']}\n候选类别：{row['category']}"
    data = client.chat_json(PROMPT, payload, temperature=0.0, max_tokens=220)
    if not data.get("keep"):
        return None
    question = str(data.get("question", "")).strip()
    answer = str(data.get("answer", "")).strip()
    category = str(data.get("category", "其他")).strip()
    if not (4 <= len(question) <= 60) or not (8 <= len(answer) <= 200):
        return None
    return {
        "question": question,
        "answer": answer,
        "category": category,
        "source": row.get("source", ""),
        "source_type": "public_dialogue_cleaned",
        "reason": str(data.get("reason", ""))[:60],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in INPUT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]
    print(f"input={INPUT} rows={len(rows)} workers={args.workers}")

    client = DeepSeekClient()
    results: list[dict] = []
    seen: set[str] = set()
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(clean_one, client, row): row for row in rows}
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                item = future.result()
            except Exception as exc:  # noqa: BLE001
                errors += 1
                item = None
                if errors <= 5:
                    print(f"  error: {exc.__class__.__name__}")
            if item and item["question"] not in seen:
                seen.add(item["question"])
                results.append(item)
            if done % 50 == 0 or done == len(rows):
                print(f"  processed {done}/{len(rows)} kept={len(results)} errors={errors}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for index, item in enumerate(results, start=1):
            item["id"] = index
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"saved {output} rows={len(results)} errors={errors}")
    print("categories:", dict(Counter(item["category"] for item in results)))
    print("sample:", [(item["question"], item["answer"][:40]) for item in results[:5]])


if __name__ == "__main__":
    main()

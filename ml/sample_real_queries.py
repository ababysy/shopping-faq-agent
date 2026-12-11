"""从真实客服语料中采样可标注的用户问题。

输入：data/raw/dialogues/dev_clean_v2.jsonl、test_clean_v2.jsonl
输出：data/raw/real_queries_sample.jsonl（默认 4000 条，去重、过滤寒暄/号码）

用法：
    python ml/sample_real_queries.py --limit 4000
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIALOGUES = ROOT / "data" / "raw" / "dialogues"
OUT = ROOT / "data" / "raw" / "real_queries_sample.jsonl"

STOP_PATTERN = re.compile(
    r"^(你好|您好|在吗|在么|在不在|在的|谢谢|谢谢你|好的|好|嗯|嗯嗯|是|是的|对|对的|可以|行|收到|知道了|没事|麻烦了|不客气|拜拜|再见)[。！？!?，,~～]*$"
)
DIGITS_PATTERN = re.compile(r"\d{6,}")
URL_PATTERN = re.compile(r"(https?://|www\.)", re.I)


def normalize(text: str) -> str:
    return " ".join(str(text).strip().split())


def is_candidate(text: str) -> bool:
    if not (4 <= len(text) <= 60):
        return False
    if STOP_PATTERN.match(text):
        return False
    if DIGITS_PATTERN.search(text) or URL_PATTERN.search(text):
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seen: set[str] = set()
    candidates: list[str] = []
    total = 0
    for file_name in ("dev_clean_v2.jsonl", "test_clean_v2.jsonl"):
        path = DIALOGUES / file_name
        if not path.exists():
            print("missing:", path)
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            users = [
                normalize(message.get("content", ""))
                for message in row.get("messages", [])
                if message.get("role") == "user"
            ]
            if not users:
                continue
            text = users[-1]
            if not is_candidate(text) or text in seen:
                continue
            seen.add(text)
            candidates.append(text)

    random.Random(args.seed).shuffle(candidates)
    selected = candidates[: args.limit]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for index, text in enumerate(selected, start=1):
            handle.write(json.dumps({"id": index, "text": text}, ensure_ascii=False) + "\n")

    print(f"dialogues={total} candidates={len(candidates)} selected={len(selected)} -> {OUT}")
    print("sample:", selected[:8])


if __name__ == "__main__":
    main()

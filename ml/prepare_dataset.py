"""清洗、去重、分层划分意图分类数据。

输出：
    data/processed/intent_train.jsonl
    data/processed/intent_dev.jsonl
    data/processed/intent_test.jsonl
    data/processed/split.json
    data/processed/label_map.json
"""

from __future__ import annotations

import argparse
from collections import Counter

from sklearn.model_selection import train_test_split

from common import LABEL_NAMES, ROOT, load_jsonl, save_json, set_seed, write_jsonl

RAW = ROOT / "data" / "raw" / "intent"
PROCESSED = ROOT / "data" / "processed"


def normalize(text: str) -> str:
    return " ".join(str(text).strip().split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)

    raw_train = load_jsonl(RAW / "train_intent.jsonl")
    raw_test = load_jsonl(RAW / "eval_intent.jsonl")

    def dedupe(rows: list[dict], name: str) -> tuple[list[dict], int, int]:
        seen: dict[str, int] = {}
        conflicts = 0
        output = []
        for row in rows:
            text = normalize(row["text"])
            label = int(row["label"])
            if not text:
                continue
            if text in seen:
                if seen[text] != label:
                    conflicts += 1
                continue
            seen[text] = label
            output.append({"text": text, "label": label, "label_name": LABEL_NAMES[label]})
        print(f"{name}: {len(rows)} -> {len(output)} (conflicts={conflicts})")
        return output, len(rows) - len(output), conflicts

    train_rows, train_removed, train_conflicts = dedupe(raw_train, "train")
    test_rows, test_removed, test_conflicts = dedupe(raw_test, "test")

    # 原始 train 与 test 有大量重复文本；从 train 中移除，保留完整 test 作为独立评估集
    test_texts = {row["text"] for row in test_rows}
    overlap = [row for row in train_rows if row["text"] in test_texts]
    if overlap:
        print(f"removed {len(overlap)} train rows that also appear in test")
    train_rows = [row for row in train_rows if row["text"] not in test_texts]

    labels = [row["label"] for row in train_rows]
    train_part, dev_part = train_test_split(
        train_rows,
        test_size=args.dev_ratio,
        random_state=args.seed,
        stratify=labels,
    )

    PROCESSED.mkdir(parents=True, exist_ok=True)
    write_jsonl(PROCESSED / "intent_train.jsonl", train_part)
    write_jsonl(PROCESSED / "intent_dev.jsonl", dev_part)
    write_jsonl(PROCESSED / "intent_test.jsonl", test_rows)
    save_json(
        PROCESSED / "label_map.json",
        {str(key): value for key, value in LABEL_NAMES.items()},
    )

    def dist(rows: list[dict]) -> dict[str, int]:
        return {LABEL_NAMES[key]: value for key, value in sorted(Counter(row["label"] for row in rows).items())}

    split = {
        "raw_train": len(raw_train),
        "raw_test": len(raw_test),
        "train_removed_duplicates": train_removed,
        "train_conflicts": train_conflicts,
        "test_removed_duplicates": test_removed,
        "test_conflicts": test_conflicts,
        "train_removed_test_overlap": len(overlap),
        "train": len(train_part),
        "dev": len(dev_part),
        "test": len(test_rows),
        "train_distribution": dist(train_part),
        "dev_distribution": dist(dev_part),
        "test_distribution": dist(test_rows),
        "seed": args.seed,
        "dev_ratio": args.dev_ratio,
    }
    save_json(PROCESSED / "split.json", split)
    print("split:", {key: split[key] for key in ("train", "dev", "test")})
    print("train_distribution:", split["train_distribution"])
    print("test_distribution:", split["test_distribution"])


if __name__ == "__main__":
    main()

"""从高置信真实标注中分层抽 100 条，生成人工抽检 CSV。

用法：
    python ml/make_audit.py --n 100
输出：
    data/processed/real_label_audit.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "real_labeled.jsonl"
OUTPUT = ROOT / "data" / "processed" / "real_label_audit.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in INPUT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [row for row in rows if row.get("final_label", -1) >= 0]

    by_label: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_label[row["final_label"]].append(row)

    random.seed(args.seed)
    per_label = max(1, args.n // max(1, len(by_label)))
    selected: list[dict] = []
    for label, items in sorted(by_label.items()):
        random.shuffle(items)
        selected.extend(items[:per_label])
    selected_texts = {row["text"] for row in selected}
    remaining = [row for row in rows if row["text"] not in selected_texts]
    random.shuffle(remaining)
    selected.extend(remaining[: max(0, args.n - len(selected))])
    random.shuffle(selected)
    selected = selected[: args.n]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "id",
                "text",
                "final_label_name",
                "final_confidence",
                "label_a",
                "label_b",
                "reason_a",
                "reason_b",
                "human_label",
                "human_note",
            ]
        )
        for row in selected:
            writer.writerow(
                [
                    row.get("id", ""),
                    row["text"],
                    row.get("final_label_name", ""),
                    row.get("final_confidence", ""),
                    row.get("label_a", ""),
                    row.get("label_b", ""),
                    row.get("reason_a", ""),
                    row.get("reason_b", ""),
                    "",
                    "",
                ]
            )
    print(f"saved {OUTPUT} rows={len(selected)}; classes={sorted(by_label)}")


if __name__ == "__main__":
    main()

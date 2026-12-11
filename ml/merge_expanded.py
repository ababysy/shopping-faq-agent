"""合并原始训练集 + 真实标注 + 同义改写，并切出 300 条真实测试集。

输入：
    data/processed/intent_train.jsonl / intent_dev.jsonl / intent_test.jsonl
    data/processed/real_labeled.jsonl
    data/processed/paraphrase_train.jsonl
输出：
    data/processed_expanded/intent_train.jsonl
    data/processed_expanded/intent_dev.jsonl
    data/processed_expanded/intent_test.jsonl
    data/processed_expanded/real_test.jsonl
    data/processed_expanded/expand_stats.json
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "processed"
DST = ROOT / "data" / "processed_expanded"
LABEL_NAMES = {
    0: "商品咨询",
    1: "团购核销",
    2: "退款售后",
    3: "配送查询",
    4: "转人工",
    5: "账号问题",
}


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    original_train = load(SRC / "intent_train.jsonl")
    original_dev = load(SRC / "intent_dev.jsonl")
    original_test = load(SRC / "intent_test.jsonl")
    labeled = [row for row in load(SRC / "real_labeled.jsonl") if row.get("final_label", -1) in LABEL_NAMES]
    paraphrases = [
        row for row in load(SRC / "paraphrase_train.jsonl") if row.get("label") in LABEL_NAMES
    ]

    # 先切真实测试集，再合并训练，避免泄漏
    test_texts = {row["text"] for row in original_test}
    labeled = [row for row in labeled if row["text"] not in test_texts]
    labels = [row["final_label"] for row in labeled]
    counts = Counter(labels)
    test_size = min(300, max(1, int(len(labeled) * 0.2)))
    stratify = labels if counts and min(counts.values()) >= 2 else None
    real_train, real_test = train_test_split(
        labeled,
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )

    real_test_rows = [
        {
            "text": row["text"],
            "label": row["final_label"],
            "label_name": LABEL_NAMES[row["final_label"]],
            "source": "real",
        }
        for row in real_test
    ]
    real_test_texts = {row["text"] for row in real_test_rows}

    combined: dict[str, dict] = {}
    for row in original_train:
        combined[row["text"]] = {
            "text": row["text"],
            "label": row["label"],
            "label_name": row["label_name"],
            "source": "original",
        }
    for row in real_train:
        if row["text"] in real_test_texts:
            continue
        combined.setdefault(
            row["text"],
            {
                "text": row["text"],
                "label": row["final_label"],
                "label_name": LABEL_NAMES[row["final_label"]],
                "source": "real",
            },
        )
    for row in paraphrases:
        if row["text"] in real_test_texts or row["text"] in test_texts:
            continue
        combined.setdefault(
            row["text"],
            {
                "text": row["text"],
                "label": row["label"],
                "label_name": row["label_name"],
                "source": "paraphrase",
            },
        )

    train_rows = list(combined.values())
    write(DST / "intent_train.jsonl", train_rows)
    write(DST / "intent_dev.jsonl", original_dev)
    write(DST / "intent_test.jsonl", original_test)
    write(DST / "real_test.jsonl", real_test_rows)

    stats = {
        "original_train": len(original_train),
        "real_labeled_kept": len(labeled),
        "real_test": len(real_test_rows),
        "real_train_added": sum(1 for row in train_rows if row["source"] == "real"),
        "paraphrase_added": sum(1 for row in train_rows if row["source"] == "paraphrase"),
        "expanded_train": len(train_rows),
        "expanded_distribution": dict(Counter(row["label_name"] for row in train_rows)),
        "real_test_distribution": dict(Counter(row["label_name"] for row in real_test_rows)),
    }
    write(DST / "expand_stats.json", [stats])
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

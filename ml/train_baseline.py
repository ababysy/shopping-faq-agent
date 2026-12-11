"""TF-IDF + LogisticRegression 基线。

用法：
    python ml/train_baseline.py
"""

from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import (
    PROCESSED,
    compute_metrics,
    load_jsonl,
    make_run_dir,
    measure_latency,
    plot_confusion_matrix,
    save_json,
    set_seed,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--C", type=float, default=5.0)
    parser.add_argument("--max-features", type=int, default=30000)
    parser.add_argument("--data-dir", default=str(PROCESSED))
    parser.add_argument("--extra-test", default="")
    parser.add_argument("--name", default="tfidf-lr")
    parser.add_argument("--class-weights", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    data_dir = Path(args.data_dir)

    train = load_jsonl(data_dir / "intent_train.jsonl")
    dev = load_jsonl(data_dir / "intent_dev.jsonl")
    test = load_jsonl(data_dir / "intent_test.jsonl")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        min_df=2,
        max_features=args.max_features,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform([row["text"] for row in train])
    x_dev = vectorizer.transform([row["text"] for row in dev])
    x_test = vectorizer.transform([row["text"] for row in test])

    model = LogisticRegression(
        C=args.C,
        max_iter=3000,
        class_weight="balanced" if args.class_weights else None,
    )
    model.fit(x_train, [row["label"] for row in train])

    dev_pred = model.predict(x_dev).tolist()
    test_pred = model.predict(x_test).tolist()
    dev_metrics = compute_metrics([row["label"] for row in dev], dev_pred)
    test_metrics = compute_metrics([row["label"] for row in test], test_pred)

    extra_metrics = None
    extra_rows: list[dict] = []
    if args.extra_test and Path(args.extra_test).exists():
        extra_rows = load_jsonl(Path(args.extra_test))
        extra_pred = model.predict(vectorizer.transform([row["text"] for row in extra_rows])).tolist()
        extra_metrics = compute_metrics([row["label"] for row in extra_rows], extra_pred)

    run_dir = make_run_dir(args.name)
    config = {
        "model": "tfidf-logreg",
        "name": args.name,
        "data_dir": str(data_dir),
        "C": args.C,
        "class_weights": args.class_weights,
        "max_features": args.max_features,
        "ngram_range": [1, 3],
        "seed": args.seed,
        "train_size": len(train),
        "dev_size": len(dev),
        "test_size": len(test),
    }
    save_json(run_dir / "config.json", config)
    save_json(
        run_dir / "metrics.json",
        {"dev": dev_metrics, "test": test_metrics, "extra_test": extra_metrics},
    )

    (run_dir / "classification_report.txt").write_text(
        "=== DEV ===\n" + dev_metrics["classification_report"] + "\n=== TEST ===\n" + test_metrics["classification_report"],
        encoding="utf-8",
    )
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        test_metrics["label_names"],
        run_dir / "confusion_matrix.png",
        "TF-IDF + LogisticRegression · 测试集混淆矩阵",
    )
    if extra_metrics is not None:
        plot_confusion_matrix(
            extra_metrics["confusion_matrix"],
            extra_metrics["label_names"],
            run_dir / "confusion_matrix_real.png",
            "TF-IDF + LogisticRegression · 真实问法测试集",
        )

    with (run_dir / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "true_label", "pred_label", "correct"])
        for row, pred in zip(test, test_pred):
            writer.writerow([row["text"], row["label_name"], row["label"], int(row["label"] == pred)])

    predict_fn = lambda texts: model.predict(vectorizer.transform(texts)).tolist()
    latency = measure_latency(predict_fn, [row["text"] for row in test], repeats=100)
    model_size_mb = len(pickle.dumps((vectorizer, model))) / 1024 / 1024
    save_json(
        run_dir / "efficiency.json",
        {"latency": latency, "model_size_mb": round(model_size_mb, 2)},
    )

    print(f"run_dir: {run_dir}")
    print(f"dev  accuracy={dev_metrics['accuracy']:.4f} macro_f1={dev_metrics['macro_f1']:.4f}")
    print(f"test accuracy={test_metrics['accuracy']:.4f} macro_f1={test_metrics['macro_f1']:.4f}")
    if extra_metrics is not None:
        print(f"real accuracy={extra_metrics['accuracy']:.4f} macro_f1={extra_metrics['macro_f1']:.4f} n={len(extra_rows)}")
    print(f"latency p50={latency['p50_ms']:.2f}ms p95={latency['p95_ms']:.2f}ms size={model_size_mb:.2f}MB")


if __name__ == "__main__":
    main()

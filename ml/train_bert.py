"""rbt3 / BERT-base 中文意图分类微调。

用法：
    python ml/train_bert.py --model-path model_cache/modelscope/dienstag_rbt3 --name rbt3
    python ml/train_bert.py --model-path model_cache/modelscope/dienstag_chinese-roberta-wwm-ext --name roberta-wwm-ext
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "model_cache" / "hf"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    PROCESSED,
    compute_metrics,
    load_jsonl,
    make_run_dir,
    measure_latency,
    plot_confusion_matrix,
    plot_training_curves,
    save_json,
    set_seed,
)


class BertIntentDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.encodings = tokenizer(
            [row["text"] for row in rows],
            truncation=True,
            padding="max_length",
            max_length=max_len,
        )
        self.labels = [int(row.get("label", -1)) for row in rows]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        item = {key: torch.tensor(values[index]) for key, values in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


@torch.no_grad()
def predict(model, rows: list[dict], tokenizer, max_len: int, device: torch.device) -> list[int]:
    model.eval()
    loader = DataLoader(BertIntentDataset(rows, tokenizer, max_len), batch_size=64)
    predictions: list[int] = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items() if key != "labels"}
        logits = model(**batch).logits
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="model_cache/modelscope/dienstag_rbt3")
    parser.add_argument("--name", default="rbt3")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--data-dir", default=str(PROCESSED))
    parser.add_argument("--extra-test", default="")
    parser.add_argument("--class-weights", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    data_dir = Path(args.data_dir)

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise SystemExit(f"模型目录不存在：{model_path}\n先运行： python ml/download_models.py --model dienstag/...")

    train = load_jsonl(data_dir / "intent_train.jsonl")
    dev = load_jsonl(data_dir / "intent_dev.jsonl")
    test = load_jsonl(data_dir / "intent_test.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=6)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_dataset = BertIntentDataset(train, tokenizer, args.max_len)
    if args.class_weights:
        class_counts = Counter(row["label"] for row in train)
        sample_weights = [1.0 / max(1, class_counts[row["label"]]) for row in train]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train), replacement=True)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            pin_memory=device.type == "cuda",
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            pin_memory=device.type == "cuda",
        )
    dev_loader = DataLoader(
        BertIntentDataset(dev, tokenizer, args.max_len),
        batch_size=64,
        pin_memory=device.type == "cuda",
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    run_dir = make_run_dir(args.name)
    best_f1 = -1.0
    best_state = None
    stale = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * batch["labels"].size(0)
        train_loss = total_loss / len(train)

        model.eval()
        dev_loss = 0.0
        with torch.no_grad():
            for batch in dev_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                dev_loss += model(**batch).loss.item() * batch["labels"].size(0)
        dev_pred = predict(model, dev, tokenizer, args.max_len, device)
        dev_metrics = compute_metrics([row["label"] for row in dev], dev_pred)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "dev_loss": dev_loss / len(dev),
                "dev_acc": dev_metrics["accuracy"],
                "dev_f1": dev_metrics["macro_f1"],
            }
        )
        print(
            f"epoch {epoch:02d} train_loss={train_loss:.4f} dev_loss={history[-1]['dev_loss']:.4f} "
            f"dev_acc={dev_metrics['accuracy']:.4f} dev_f1={dev_metrics['macro_f1']:.4f}"
        )

        if dev_metrics["macro_f1"] > best_f1:
            best_f1 = dev_metrics["macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stop at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    dev_pred = predict(model, dev, tokenizer, args.max_len, device)
    test_pred = predict(model, test, tokenizer, args.max_len, device)
    dev_metrics = compute_metrics([row["label"] for row in dev], dev_pred)
    test_metrics = compute_metrics([row["label"] for row in test], test_pred)

    extra_metrics = None
    extra_rows: list[dict] = []
    if args.extra_test and Path(args.extra_test).exists():
        extra_rows = load_jsonl(Path(args.extra_test))
        extra_pred = predict(model, extra_rows, tokenizer, args.max_len, device)
        extra_metrics = compute_metrics([row["label"] for row in extra_rows], extra_pred)

    config = {
        "model": args.name,
        "model_path": str(model_path),
        "data_dir": str(data_dir),
        "num_labels": 6,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "class_weights": args.class_weights,
        "lr": args.lr,
        "epochs": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "train_size": len(train),
        "dev_size": len(dev),
        "test_size": len(test),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    save_json(run_dir / "config.json", config)
    save_json(
        run_dir / "metrics.json",
        {"dev": dev_metrics, "test": test_metrics, "extra_test": extra_metrics},
    )
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "classification_report.txt").write_text(
        "=== DEV ===\n" + dev_metrics["classification_report"] + "\n=== TEST ===\n" + test_metrics["classification_report"],
        encoding="utf-8",
    )
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        test_metrics["label_names"],
        run_dir / "confusion_matrix.png",
        f"{args.name} · 测试集混淆矩阵",
    )
    if extra_metrics is not None:
        plot_confusion_matrix(
            extra_metrics["confusion_matrix"],
            extra_metrics["label_names"],
            run_dir / "confusion_matrix_real.png",
            f"{args.name} · 真实问法测试集",
        )
    plot_training_curves(history, run_dir / "training_curves.png", f"{args.name} 训练过程")

    with (run_dir / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "true_label", "pred_label", "correct"])
        for row, pred in zip(test, test_pred):
            writer.writerow([row["text"], row["label_name"], row["label"], int(row["label"] == pred)])

    def predict_fn(texts: list[str]) -> list[int]:
        return predict(model, [{"text": text} for text in texts], tokenizer, args.max_len, device)

    latency = measure_latency(predict_fn, [row["text"] for row in test], repeats=30)
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024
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

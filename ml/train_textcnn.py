"""TextCNN 基线（jieba 分词 + 随机词向量）。

用法：
    python ml/train_textcnn.py
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import jieba
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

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

jieba.setLogLevel(logging.ERROR)


class IntentDataset(Dataset):
    def __init__(self, rows: list[dict], vocab: dict[str, int], max_len: int):
        self.rows = rows
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        tokens = jieba.lcut(row["text"])[: self.max_len]
        ids = [self.vocab.get(token, 1) for token in tokens]
        ids += [0] * (self.max_len - len(ids))
        label = int(row.get("label", -1))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 6,
        embed_dim: int = 128,
        filter_sizes: tuple[int, ...] = (2, 3, 4),
        num_filters: int = 100,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv2d(1, num_filters, (size, embed_dim)) for size in filter_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids).unsqueeze(1)  # B, 1, L, E
        features = [
            torch.relu(conv(embedded)).squeeze(3).max(dim=2).values for conv in self.convs
        ]
        return self.fc(self.dropout(torch.cat(features, dim=1)))


@torch.no_grad()
def predict(model: nn.Module, rows: list[dict], vocab: dict[str, int], max_len: int, device: torch.device) -> list[int]:
    model.eval()
    dataset = IntentDataset(rows, vocab, max_len)
    loader = DataLoader(dataset, batch_size=128)
    predictions: list[int] = []
    for input_ids, _ in loader:
        logits = model(input_ids.to(device))
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-len", type=int, default=32)
    parser.add_argument("--max-vocab", type=int, default=10000)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--data-dir", default=str(PROCESSED))
    parser.add_argument("--extra-test", default="")
    parser.add_argument("--name", default="textcnn")
    parser.add_argument("--class-weights", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    data_dir = Path(args.data_dir)

    train = load_jsonl(data_dir / "intent_train.jsonl")
    dev = load_jsonl(data_dir / "intent_dev.jsonl")
    test = load_jsonl(data_dir / "intent_test.jsonl")

    counter = Counter()
    for row in train:
        counter.update(jieba.lcut(row["text"]))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, _ in counter.most_common(args.max_vocab):
        vocab.setdefault(token, len(vocab))

    train_dataset = IntentDataset(train, vocab, args.max_len)
    if args.class_weights:
        class_counts = Counter(row["label"] for row in train)
        sample_weights = [1.0 / max(1, class_counts[row["label"]]) for row in train]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(IntentDataset(dev, vocab, args.max_len), batch_size=128)
    test_loader = DataLoader(IntentDataset(test, vocab, args.max_len), batch_size=128)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TextCNN(len(vocab)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    run_dir = make_run_dir(args.name)
    best_f1 = -1.0
    best_state = None
    stale = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for input_ids, labels in train_loader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(input_ids), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        train_loss = total_loss / len(train)

        model.eval()
        dev_loss = 0.0
        with torch.no_grad():
            for input_ids, labels in dev_loader:
                input_ids, labels = input_ids.to(device), labels.to(device)
                dev_loss += criterion(model(input_ids), labels).item() * len(labels)
        dev_pred = predict(model, dev, vocab, args.max_len, device)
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

    dev_pred = predict(model, dev, vocab, args.max_len, device)
    test_pred = predict(model, test, vocab, args.max_len, device)
    dev_metrics = compute_metrics([row["label"] for row in dev], dev_pred)
    test_metrics = compute_metrics([row["label"] for row in test], test_pred)

    extra_metrics = None
    extra_rows: list[dict] = []
    if args.extra_test and Path(args.extra_test).exists():
        extra_rows = load_jsonl(Path(args.extra_test))
        extra_pred = predict(model, extra_rows, vocab, args.max_len, device)
        extra_metrics = compute_metrics([row["label"] for row in extra_rows], extra_pred)

    config = {
        "model": "textcnn",
        "name": args.name,
        "data_dir": str(data_dir),
        "vocab_size": len(vocab),
        "embed_dim": 128,
        "filter_sizes": [2, 3, 4],
        "num_filters": 100,
        "dropout": 0.5,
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
    }
    save_json(run_dir / "config.json", config)
    save_json(
        run_dir / "metrics.json",
        {"dev": dev_metrics, "test": test_metrics, "extra_test": extra_metrics},
    )
    (run_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "classification_report.txt").write_text(
        "=== DEV ===\n" + dev_metrics["classification_report"] + "\n=== TEST ===\n" + test_metrics["classification_report"],
        encoding="utf-8",
    )
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        test_metrics["label_names"],
        run_dir / "confusion_matrix.png",
        "TextCNN · 测试集混淆矩阵",
    )
    if extra_metrics is not None:
        plot_confusion_matrix(
            extra_metrics["confusion_matrix"],
            extra_metrics["label_names"],
            run_dir / "confusion_matrix_real.png",
            "TextCNN · 真实问法测试集",
        )
    plot_training_curves(history, run_dir / "training_curves.png", "TextCNN 训练过程")

    with (run_dir / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "true_label", "pred_label", "correct"])
        for row, pred in zip(test, test_pred):
            writer.writerow([row["text"], row["label_name"], row["label"], int(row["label"] == pred)])

    def predict_fn(texts: list[str]) -> list[int]:
        return predict(model, [{"text": text} for text in texts], vocab, args.max_len, device)

    latency = measure_latency(predict_fn, [row["text"] for row in test], repeats=50)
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

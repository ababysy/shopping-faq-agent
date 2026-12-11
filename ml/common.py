"""D2 训练脚本共用：数据读写、指标、图表、时延测量。"""

from __future__ import annotations

import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RUNS_DIR = ROOT / "ml" / "runs"
SEED = 42

LABEL_NAMES = {
    0: "商品咨询",
    1: "团购核销",
    2: "退款售后",
    3: "配送查询",
    4: "转人工",
    5: "账号问题",
}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_run_dir(name: str) -> Path:
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + name
    path = RUNS_DIR / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    labels = sorted(set(y_true) | set(y_pred))
    names = [LABEL_NAMES.get(label, str(label)) for label in labels]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(names)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "per_class": per_class,
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=names, zero_division=0, digits=4
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "label_names": names,
    }


def plot_confusion_matrix(cm: list[list[int]], label_names: list[str], out_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    data = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    image = ax.imshow(data, cmap="Greys", vmin=0)
    ax.set_xticks(range(len(label_names)))
    ax.set_yticks(range(len(label_names)))
    ax.set_xticklabels(label_names, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(label_names, fontsize=9)
    ax.set_xlabel("预测", fontsize=10)
    ax.set_ylabel("真实", fontsize=10)
    ax.set_title(title, fontsize=12)
    threshold = data.max() / 2 if data.size else 0
    for row in range(data.shape[0]):
        for col in range(data.shape[1]):
            ax.text(
                col,
                row,
                str(int(data[row, col])),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if data[row, col] > threshold else "#111111",
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: list[dict], out_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    epochs = [item["epoch"] for item in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(epochs, [item["train_loss"] for item in history], marker="o", label="训练损失", color="#111111")
    axes[0].plot(epochs, [item["dev_loss"] for item in history], marker="s", label="验证损失", color="#888888")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("损失曲线")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, [item["dev_acc"] for item in history], marker="o", label="验证准确率", color="#111111")
    axes[1].plot(epochs, [item["dev_f1"] for item in history], marker="s", label="验证 Macro-F1", color="#888888")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("验证指标")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def measure_latency(predict_fn, texts: list[str], repeats: int = 50) -> dict:
    predict_fn([texts[0]])  # warmup
    samples = []
    for index in range(repeats):
        text = texts[index % len(texts)]
        start = time.perf_counter()
        predict_fn([text])
        samples.append((time.perf_counter() - start) * 1000)
    return {
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
        "mean_ms": float(np.mean(samples)),
        "repeats": repeats,
    }

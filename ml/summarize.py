"""汇总 ml/runs 下所有模型的结果，生成对比表与图。

用法：
    python ml/summarize.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "ml" / "runs"


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    rows = []
    for metrics_path in sorted(RUNS.glob("*/metrics.json")):
        run_dir = metrics_path.parent
        metrics = load_json(metrics_path, {})
        config = load_json(run_dir / "config.json", {})
        efficiency = load_json(run_dir / "efficiency.json", {})
        test = metrics.get("test", {})
        dev = metrics.get("dev", {})
        extra = metrics.get("extra_test") or {}
        rows.append(
            {
                "run": run_dir.name,
                "model": config.get("model", run_dir.name),
                "dev_accuracy": dev.get("accuracy"),
                "dev_macro_f1": dev.get("macro_f1"),
                "test_accuracy": test.get("accuracy"),
                "test_macro_f1": test.get("macro_f1"),
                "real_accuracy": extra.get("accuracy"),
                "real_macro_f1": extra.get("macro_f1"),
                "p50_ms": (efficiency.get("latency") or {}).get("p50_ms"),
                "p95_ms": (efficiency.get("latency") or {}).get("p95_ms"),
                "model_size_mb": efficiency.get("model_size_mb"),
            }
        )

    rows.sort(key=lambda row: row["test_macro_f1"] or 0, reverse=True)
    (RUNS / "summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"{'run':42s} {'model':16s} {'test_acc':>8s} {'test_f1':>8s} {'real_acc':>8s} {'real_f1':>8s} {'p50_ms':>8s} {'size_MB':>8s}")
    for row in rows:
        def fmt(value, digits=4):
            return "-" if value is None else f"{value:.{digits}f}"

        print(
            f"{row['run'][:42]:42s} {row['model'][:16]:16s} "
            f"{fmt(row['test_accuracy']):>8s} {fmt(row['test_macro_f1']):>8s} "
            f"{fmt(row['real_accuracy']):>8s} {fmt(row['real_macro_f1']):>8s} "
            f"{fmt(row['p50_ms'], 2):>8s} {fmt(row['model_size_mb'], 2):>8s}"
        )

    if not rows:
        print("no runs found")
        return

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    labels = [row["run"].split("-", 2)[-1] if "-" in row["run"] else row["run"] for row in rows]
    accuracy = [row["test_accuracy"] or 0 for row in rows]
    macro_f1 = [row["test_macro_f1"] or 0 for row in rows]
    positions = np.arange(len(rows))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(positions - width / 2, accuracy, width, label="Accuracy", color="#111111")
    ax.bar(positions + width / 2, macro_f1, width, label="Macro-F1", color="#999999")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title("意图分类模型测试集对比")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    for position, value in zip(positions, accuracy):
        ax.text(position - width / 2, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)
    for position, value in zip(positions, macro_f1):
        ax.text(position + width / 2, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(RUNS / "model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    expanded = [row for row in rows if row.get("real_accuracy") is not None]
    if expanded:
        exp_labels = [row["run"].split("-", 2)[-1] for row in expanded]
        exp_positions = np.arange(len(expanded))
        exp_width = 0.36
        fig, ax = plt.subplots(figsize=(8.6, 4.6))
        ax.bar(
            exp_positions - exp_width / 2,
            [row["test_accuracy"] or 0 for row in expanded],
            exp_width,
            label="模板测试集",
            color="#111111",
        )
        ax.bar(
            exp_positions + exp_width / 2,
            [row["real_accuracy"] or 0 for row in expanded],
            exp_width,
            label="真实测试集",
            color="#999999",
        )
        ax.set_xticks(exp_positions)
        ax.set_xticklabels(exp_labels, rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_title("扩充数据：模板测试集 vs 真实测试集")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        for position, row in zip(exp_positions, expanded):
            ax.text(position - exp_width / 2, (row["test_accuracy"] or 0) + 0.01, f"{row['test_accuracy']:.3f}", ha="center", fontsize=8)
            ax.text(position + exp_width / 2, (row["real_accuracy"] or 0) + 0.01, f"{row['real_accuracy']:.3f}", ha="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(RUNS / "expanded_comparison.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    scatter_rows = [row for row in rows if row["p50_ms"] is not None and row["test_accuracy"] is not None]
    if scatter_rows:
        fig, ax = plt.subplots(figsize=(6.6, 4.6))
        for row in scatter_rows:
            ax.scatter(row["p50_ms"], row["test_accuracy"], s=60, color="#111111")
            ax.annotate(row["model"], (row["p50_ms"], row["test_accuracy"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.set_xlabel("单条推理 p50 (ms, CPU)")
        ax.set_ylabel("测试准确率")
        ax.set_title("精度与延迟权衡")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(RUNS / "accuracy_latency.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    print("saved:", RUNS / "summary.json", RUNS / "model_comparison.png")


if __name__ == "__main__":
    main()

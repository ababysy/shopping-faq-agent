"""从 ModelScope 下载 D2 所需数据。

用法：
    python ml/download_data.py
    python ml/download_data.py --with-dialogue-train   # 额外下载 104MB 客服语料
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

INTENT_NS = "baseAi"
INTENT_NAME = "BERT-Customer-Service-Intent-Classification-Dataset"
DIALOGUE_NS = "modelscope_mp_677764216"
DIALOGUE_NAME = "E_commerce_Customer_Service"


def _download_dataset_file(ns: str, name: str, file_path: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://www.modelscope.cn/api/v1/datasets/{ns}/{name}/repo"
    with requests.get(
        url,
        params={"Revision": "master", "FilePath": file_path},
        stream=True,
        timeout=180,
    ) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        next_report = 10 * 1024 * 1024
        with dest.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=256 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                done += len(chunk)
                if done >= next_report:
                    mb = done / 1024 / 1024
                    total_mb = total / 1024 / 1024 if total else 0
                    print(f"  {dest.name}: {mb:.1f}/{total_mb:.1f} MB")
                    next_report += 10 * 1024 * 1024
    print(f"saved {dest} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")


def _count_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _write_sources() -> None:
    text = f"""# 数据来源

下载日期：{date.today().isoformat()}

## 意图分类数据集

- ModelScope：`{INTENT_NS}/{INTENT_NAME}`
- 许可证：Apache License 2.0
- 文件：`train_intent.jsonl`（1500 条，6 类各 250）、`eval_intent.jsonl`（338 条，去重后 272）
- URL：https://www.modelscope.cn/datasets/{INTENT_NS}/{INTENT_NAME}

## 电商客服单轮语料

- ModelScope：`{DIALOGUE_NS}/{DIALOGUE_NAME}`
- 许可证：Apache License 2.0
- 文件：`dev_clean_v2.jsonl`（约 7.4MB）、`test_clean_v2.jsonl`（约 1.5MB）
- 用途：FAQ 知识库挖掘、鲁棒性样例；`train_clean_v2_small.jsonl`（约 104MB）默认不下载
- URL：https://www.modelscope.cn/datasets/{DIALOGUE_NS}/{DIALOGUE_NAME}
"""
    (RAW / "SOURCES.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-dialogue-train", action="store_true")
    args = parser.parse_args()

    intent_dir = RAW / "intent"
    for name in ("train_intent.jsonl", "eval_intent.jsonl"):
        dest = intent_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"exists: {dest}")
            continue
        _download_dataset_file(INTENT_NS, INTENT_NAME, name, dest)

    dialogue_dir = RAW / "dialogues"
    for name in ("dev_clean_v2.jsonl", "test_clean_v2.jsonl"):
        dest = dialogue_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"exists: {dest}")
            continue
        _download_dataset_file(DIALOGUE_NS, DIALOGUE_NAME, name, dest)

    if args.with_dialogue_train:
        name = "train_clean_v2_small.jsonl"
        dest = dialogue_dir / name
        if not dest.exists():
            _download_dataset_file(DIALOGUE_NS, DIALOGUE_NAME, name, dest)

    _write_sources()
    print("intent lines:", {p.name: _count_lines(p) for p in intent_dir.glob("*.jsonl")})
    print("dialogue files:", {p.name: p.stat().st_size for p in dialogue_dir.glob("*.jsonl")})


if __name__ == "__main__":
    main()

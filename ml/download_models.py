"""从 ModelScope 下载中文预训练模型文件（无需 modelscope SDK）。

用法：
    python ml/download_models.py --model dienstag/rbt3
    python ml/download_models.py --model dienstag/chinese-roberta-wwm-ext
"""

from __future__ import annotations

import argparse
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "model_cache" / "modelscope"

NEEDED = [
    "config.json",
    "pytorch_model.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "special_tokens_map.json",
    "added_tokens.json",
]


def _list_files(ns: str, name: str) -> dict[str, int]:
    url = f"https://www.modelscope.cn/api/v1/models/{ns}/{name}/repo/files"
    response = requests.get(url, params={"Revision": "master"}, timeout=30)
    response.raise_for_status()
    files = (response.json().get("Data") or {}).get("Files") or []
    return {item["Path"]: int(item.get("Size") or 0) for item in files}


def _download(ns: str, name: str, file_path: str, dest: Path, expected_size: int) -> None:
    if dest.exists() and dest.stat().st_size == expected_size:
        print(f"exists: {dest} ({expected_size / 1024 / 1024:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)

    headers: dict[str, str] = {}
    mode = "wb"
    if dest.exists() and 0 < dest.stat().st_size < expected_size:
        headers["Range"] = f"bytes={dest.stat().st_size}-"
        mode = "ab"
        print(f"resume: {dest} from {dest.stat().st_size / 1024 / 1024:.1f} MB")

    url = f"https://www.modelscope.cn/api/v1/models/{ns}/{name}/repo"
    with requests.get(
        url,
        params={"Revision": "master", "FilePath": file_path},
        headers=headers,
        stream=True,
        timeout=300,
    ) as response:
        if response.status_code == 200 and mode == "ab":
            mode = "wb"
        response.raise_for_status()
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        next_report = 20 * 1024 * 1024
        with dest.open(mode) as handle:
            for chunk in response.iter_content(chunk_size=512 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                done += len(chunk)
                if done >= next_report:
                    print(f"  {file_path}: +{done / 1024 / 1024:.0f} MB")
                    next_report += 20 * 1024 * 1024
    size = dest.stat().st_size
    print(f"saved {dest} ({size / 1024 / 1024:.1f} MB)")
    if expected_size and size != expected_size:
        raise RuntimeError(f"size mismatch for {dest}: {size} != {expected_size}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="dienstag/rbt3")
    args = parser.parse_args()
    ns, name = args.model.split("/", 1)
    target = CACHE / f"{ns}_{name}"
    files = _list_files(ns, name)
    print(f"{args.model}: {len(files)} files -> {target}")
    for file_path in NEEDED:
        if file_path not in files:
            print(f"skip missing: {file_path}")
            continue
        _download(ns, name, file_path, target / file_path, files[file_path])
    print("done:", target)


if __name__ == "__main__":
    main()

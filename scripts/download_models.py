"""从 GitHub Release 下载并合并两个 ONNX 部署模型。

Release 资产按 4MB 分片；脚本下载后自动合并并校验 SHA-256。
用法：
    python scripts/download_models.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BASE = "https://github.com/ababysy/shopping-faq-agent/releases/latest/download"

ASSETS = {
    "intent_rbt3_int8.onnx": {
        "parts": 10,
        "size": 38609306,
        "sha256": "eebe5e02667e896c18034d6b32aa0b39340cb4873bf12077eeb8c8a47e2c2b11",
    },
    "bge-small-zh-int8.onnx": {
        "parts": 6,
        "size": 23810709,
        "sha256": "0b2f5bc6b864c54500862cb838541d10a43686b2dca01da73bb2246111e94232",
    },
}


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fetch(name: str, meta: dict) -> None:
    target = MODELS / name
    if target.exists() and target.stat().st_size == meta["size"] and digest(target) == meta["sha256"]:
        print(f"[skip] {name} already verified")
        return

    temp_dir = MODELS / ".download"
    temp_dir.mkdir(parents=True, exist_ok=True)
    pieces = []
    for index in range(meta["parts"]):
        part_name = f"{name}.part{index:02d}"
        part_path = temp_dir / part_name
        if not part_path.exists() or part_path.stat().st_size == 0:
            url = f"{BASE}/{part_name}"
            print(f"[get ] {part_name}")
            with urllib.request.urlopen(url, timeout=120) as response, part_path.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
        pieces.append(part_path)

    merged = MODELS / f"{name}.part"
    with merged.open("wb") as output:
        for part_path in pieces:
            output.write(part_path.read_bytes())
    if merged.stat().st_size != meta["size"] or digest(merged) != meta["sha256"]:
        merged.unlink(missing_ok=True)
        raise RuntimeError(f"{name} size/hash mismatch")
    merged.replace(target)
    for part_path in pieces:
        part_path.unlink(missing_ok=True)
    try:
        temp_dir.rmdir()
    except OSError:
        pass
    print(f"[ok  ] {name}")


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, meta in ASSETS.items():
        fetch(name, meta)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"download failed: {exc}", file=sys.stderr)
        raise SystemExit(1)

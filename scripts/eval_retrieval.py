"""FAQ 检索评估：Recall@1/3 + MRR（按类别判断命中）。

用法（应用需在运行）：
    python scripts/eval_retrieval.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests

CASES = [
    ("什么时候发货", "发货时效"),
    ("今天拍的能发货吗", "发货时效"),
    ("发什么快递", "物流配送"),
    ("可以指定快递吗", "物流配送"),
    ("偏远地区发什么快递", "物流配送"),
    ("可以改地址吗", "物流配送"),
    ("退款多久到账", "退款"),
    ("退款失败怎么办", "退款"),
    ("支持七天无理由吗", "退换货"),
    ("换货怎么操作", "退换货"),
    ("退货运费谁承担", "退换货"),
    ("尺码怎么选", "尺码材质"),
    ("会起球吗", "尺码材质"),
    ("优惠券怎么用", "优惠活动"),
    ("有价保吗", "优惠活动"),
    ("可以开发票吗", "发票"),
    ("怎么查订单", "账号订单"),
    ("优惠券能叠加吗", "优惠活动"),
    ("质量问题怎么办", "退换货"),
    ("多久能到", "物流配送"),
]

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    recall_1 = 0
    recall_3 = 0
    mrr = 0.0
    details = []
    for query, expected in CASES:
        response = requests.get(
            f"{args.base_url}/api/faq/search",
            params={"q": query, "top_k": 5},
            timeout=30,
        )
        response.raise_for_status()
        results = response.json()["results"]
        rank = None
        for index, item in enumerate(results, start=1):
            if item.get("category") == expected:
                rank = index
                break
        recall_1 += int(rank == 1)
        recall_3 += int(rank is not None and rank <= 3)
        mrr += (1.0 / rank) if rank else 0.0
        details.append(
            {
                "query": query,
                "expected_category": expected,
                "rank": rank,
                "top1": results[0] if results else None,
            }
        )
        print(f"{'OK ' if rank and rank <= 3 else 'MISS'} {query:16s} rank={rank} top1={results[0]['category'] if results else '-'}")

    total = len(CASES)
    summary = {
        "n": total,
        "recall@1": recall_1 / total,
        "recall@3": recall_3 / total,
        "mrr": mrr / total,
        "details": details,
    }
    out = ROOT / "ml" / "runs" / "faq_retrieval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRecall@1={summary['recall@1']:.3f} Recall@3={summary['recall@3']:.3f} MRR={summary['mrr']:.3f}")
    print("saved", out)


if __name__ == "__main__":
    main()

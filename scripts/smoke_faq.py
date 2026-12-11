"""D3 FAQ 验收：20 条查询，检查路由与答案关键词。

用法（应用需在运行）：
    python scripts/smoke_faq.py
"""

from __future__ import annotations

import argparse
import sys

import requests

CASES = [
    ("你好", "rule_greeting", []),
    ("谢谢", "rule_thanks", []),
    ("什么时候发货", "faq", ["发货"]),
    ("发什么快递", "faq", ["快递"]),
    ("可以指定快递吗", "faq", ["指定", "不支持"]),
    ("偏远地区发货吗", "faq", ["邮政", "偏远"]),
    ("可以改地址吗", "faq", ["未发货", "修改", "快递"]),
    ("退款多久到账", "faq", ["工作日", "退回"]),
    ("退款失败怎么办", "faq", ["支付", "客服", "账户"]),
    ("支持七天无理由吗", "faq", ["7天", "七天", "吊牌"]),
    ("换货怎么操作", "faq", ["换货", "售后"]),
    ("退货运费谁承担", "faq", ["质量", "买家", "运费险", "运费"]),
    ("尺码怎么选", "faq", ["尺码", "胸围"]),
    ("会起球吗", "faq", ["起球", "羊毛", "面料"]),
    ("优惠券怎么用", "faq", ["优惠券", "领取", "结算"]),
    ("有价保吗", "faq", ["价保", "7天", "差价"]),
    ("可以开发票吗", "faq", ["发票", "税号"]),
    ("怎么查订单", "faq", ["订单"]),
    ("转人工", "handoff", []),
    ("我要投诉", "handoff", []),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    correct = 0
    failures = []
    for query, expected_route, keywords in CASES:
        try:
            response = requests.post(
                f"{args.base_url}/api/chat/customer",
                json={"message": query},
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:  # noqa: BLE001
            failures.append((query, f"request failed: {exc}"))
            continue
        route = data.get("route", "")
        reply = data.get("reply", "")
        route_ok = route == expected_route
        keyword_ok = any(keyword in reply for keyword in keywords) if keywords else True
        ok = route_ok and keyword_ok
        correct += int(ok)
        status = "OK " if ok else "FAIL"
        print(
            f"[{status}] {query:14s} route={route:14s} intent={str(data.get('intent')):6s} "
            f"latency={data.get('latency_ms'):6.1f}ms reply={reply[:36]}"
        )
        if not ok:
            failures.append((query, f"route={route}, expected={expected_route}, reply={reply}"))

    print(f"\n{correct}/{len(CASES)} correct")
    if failures:
        print("failures:")
        for query, reason in failures:
            print(" -", query, "->", reason)
    sys.exit(0 if correct >= 17 else 1)


if __name__ == "__main__":
    main()

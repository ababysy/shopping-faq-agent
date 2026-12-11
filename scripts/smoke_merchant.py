"""D5 商家 Agent 验收：8 个场景。"""

from __future__ import annotations

import argparse
import re
import sys

import requests

CASES = [
    ("现在库存怎么样", {"merchant_answer"}, ["inventory_overview"], ["库存", "SKU"]),
    ("哪些要补货", {"merchant_answer"}, ["low_stock"], ["补货", "低库存"]),
    ("女装类库存明细", {"merchant_answer"}, ["category_inventory"], ["女装"]),
    ("看一下客户 138****0001 的画像", {"merchant_profile"}, ["customer_profile"], ["客户", "消费", "偏好"]),
    ("先看低库存，再看女装类的明细", {"merchant_answer"}, ["low_stock", "category_inventory"], ["补货", "女装"]),
    ("最近7天销售怎么样", {"merchant_answer"}, ["sales_summary"], ["GMV", "销售", "单"]),
    ("不存在的品类XYZ库存", {"merchant_answer"}, ["category_inventory"], ["没有", "未匹配", "未找到"]),
    ("看一下客户 999999 的画像", {"merchant_profile", "merchant_answer"}, ["customer_profile"], ["未找到", "没有找到"]),
]


def post(base: str, message: str) -> dict:
    response = requests.post(f"{base}/api/chat/merchant", json={"message": message}, timeout=90)
    response.raise_for_status()
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    correct = 0
    failures = []
    for message, routes, tools_expected, keywords in CASES:
        try:
            data = post(args.base_url, message)
        except Exception as exc:  # noqa: BLE001
            failures.append((message, f"request failed: {exc}"))
            continue
        route_ok = data.get("route") in routes
        tool_names = [item.get("tool") for item in data.get("tool_calls", [])]
        tools_ok = all(name in tool_names for name in tools_expected)
        keyword_ok = not keywords or any(keyword in data.get("reply", "") for keyword in keywords)
        reply = data.get("reply", "")
        phone_ok = not re.search(r"1\d{10}", reply)
        tone_ok = not re.search(r"宝宝|哟", reply)
        ok = route_ok and tools_ok and keyword_ok and phone_ok and tone_ok
        correct += int(ok)
        print(
            f"[{'OK ' if ok else 'FAIL'}] {message:22s} route={data.get('route'):16s} "
            f"tools={tool_names} latency={data.get('latency_ms'):7.1f}ms reply={data.get('reply','')[:40]}"
        )
        if not ok:
            failures.append((message, f"route={data.get('route')} tools={tool_names} reply={data.get('reply')}"))

    print(f"\n{correct}/{len(CASES)} correct")
    if failures:
        print("failures:")
        for message, reason in failures:
            print(" -", message, "->", reason)
    sys.exit(0 if correct >= 7 else 1)


if __name__ == "__main__":
    main()

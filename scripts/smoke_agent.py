"""D4 顾客 Agent 验收：10 个场景（含多轮补槽）。

用法（应用需在运行）：
    python scripts/smoke_agent.py
"""

from __future__ import annotations

import argparse
import sys

import requests

CASES = [
    ("你好", {"rule_greeting"}, [], []),
    ("什么时候发货", {"faq"}, [], ["发货"]),
    ("帮我查订单 SO2026000141", {"agent_answer"}, ["query_order"], ["SO2026000141"]),
    ("SO2026000141 到哪了", {"agent_answer"}, ["query_logistics"], ["圆通", "订单", "运输"]),
    ("我要退货，运费谁出", {"faq", "agent_policy"}, [], ["质量", "买家", "运费"]),
    ("我买的鞋子小了，尺码不合适，怎么办？", {"agent_policy"}, [], ["换货", "尺码", "订单"]),
    ("我下单买的鞋子小了，尺码不合适，怎么办？", {"agent_policy"}, [], ["换货", "尺码"]),
    ("推荐一款外套", {"agent_answer"}, ["search_product"], ["外套"]),
    ("小白鞋还有库存吗", {"agent_answer"}, ["search_product"], ["小白鞋", "库存"]),
    ("转人工", {"handoff"}, [], ["转人工"]),
    ("我要投诉客服", {"handoff"}, [], ["转人工"]),
]


def post(base: str, message: str, session_id: str | None = None) -> dict:
    response = requests.post(
        f"{base}/api/chat/customer",
        json={"message": message, "session_id": session_id},
        timeout=90,
    )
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
        ok = route_ok and tools_ok and keyword_ok
        correct += int(ok)
        print(
            f"[{'OK ' if ok else 'FAIL'}] {message:24s} route={data.get('route'):14s} "
            f"tools={tool_names} latency={data.get('latency_ms'):7.1f}ms reply={data.get('reply','')[:40]}"
        )
        if not ok:
            failures.append((message, f"route={data.get('route')} tools={tool_names} reply={data.get('reply')}"))

    # 多轮补槽
    try:
        first = post(args.base_url, "我的订单到哪了")
        second = post(args.base_url, "SO2026000001", session_id=first.get("session_id"))
        tool_names = [item.get("tool") for item in second.get("tool_calls", [])]
        ok = (
            first.get("route") in {"agent_clarify", "agent_policy", "faq"}
            and second.get("route") == "agent_answer"
            and any(name in tool_names for name in ("query_order", "query_logistics"))
        )
        correct += int(ok)
        print(f"[{'OK ' if ok else 'FAIL'}] 多轮补槽: {first.get('route')} -> {second.get('route')} tools={tool_names}")
        if not ok:
            failures.append(("多轮补槽", f"{first.get('route')} -> {second.get('route')} tools={tool_names}"))
    except Exception as exc:  # noqa: BLE001
        failures.append(("多轮补槽", f"request failed: {exc}"))

    # 顾客端语气：售后问题应带俏皮称呼/语气词
    try:
        tone_data = post(args.base_url, "我买的鞋子小了，怎么办？")
        tone_reply = tone_data.get("reply", "")
        tone_ok = tone_data.get("route") == "agent_policy" and (
            "宝宝" in tone_reply or "哟" in tone_reply
        )
        correct += int(tone_ok)
        print(f"[{'OK ' if tone_ok else 'FAIL'}] 顾客语气俏皮: {tone_data.get('route')} {tone_reply[:50]}")
        if not tone_ok:
            failures.append(("顾客语气", f"route={tone_data.get('route')} reply={tone_reply}"))
    except Exception as exc:  # noqa: BLE001
        failures.append(("顾客语气", f"request failed: {exc}"))

    total = len(CASES) + 2
    print(f"\n{correct}/{total} correct")
    if failures:
        print("failures:")
        for message, reason in failures:
            print(" -", message, "->", reason)
    sys.exit(0 if correct >= 9 else 1)


if __name__ == "__main__":
    main()

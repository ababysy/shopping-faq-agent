"""D7 错误注入：让 DeepSeek 客户端全部抛错，验证规则/工具/政策兜底。"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.agents.customer import CustomerAgent  # noqa: E402
from app.faq import FAQEngine  # noqa: E402


def boom(*args, **kwargs):
    raise RuntimeError("injected LLM failure")


def main() -> None:
    faq = FAQEngine()
    faq.initialize()
    agent = CustomerAgent(faq)
    agent.llm.chat_json = boom
    agent.llm.chat_text = boom

    cases = [
        ("帮我查订单 SO2026000141 到哪了", {"agent_answer"}, ["SO2026000141", "订单"]),
        ("我买的鞋子小了，尺码不合适，怎么办？", {"agent_policy"}, ["换货", "宝宝"]),
        ("我要退货，运费谁出", {"agent_policy"}, ["质量", "买家"]),
    ]
    results = []
    for message, routes, keywords in cases:
        result = agent.answer(message, str(uuid.uuid4()))
        reply = result["reply"]
        ok = result["route"] in routes and all(keyword in reply for keyword in keywords)
        results.append(
            {
                "message": message,
                "route": result["route"],
                "ok": ok,
                "reply": reply[:200],
                "tool_calls": [item.get("tool") for item in result.get("tool_calls", [])],
            }
        )
        print(f"[{'OK ' if ok else 'FAIL'}] {message} -> {result['route']} | {reply[:100]}")

    faq_result = faq.answer("什么时候发货")
    faq_ok = "发货" in faq_result["reply"] and faq_result["route"] == "faq"
    results.append({"message": "什么时候发货", "route": faq_result["route"], "ok": faq_ok, "reply": faq_result["reply"][:200]})
    print(f"[{'OK ' if faq_ok else 'FAIL'}] FAQ 快车道不受 LLM 故障影响")

    output = ROOT / "ml" / "runs" / "degradation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", output)


if __name__ == "__main__":
    main()

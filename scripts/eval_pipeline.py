"""D7 分层消融：规则 / 规则+意图分类+检索 / 完整系统（+Agent）。

应用需先停止（Qdrant 本地模式同一路径只允许一个进程）。
用法：
    python scripts/eval_pipeline.py
"""

from __future__ import annotations

import json
import re
import sys
import time
import uuid
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.agents.customer import CustomerAgent  # noqa: E402
from app.faq import FAQEngine  # noqa: E402

ORDER_RE = re.compile(r"SO\d{10}")
TOOL_HINTS = (
    "我的订单",
    "订单号",
    "物流",
    "到哪",
    "快递单号",
    "催发货",
    "推荐",
    "有没有货",
    "库存",
    "小了",
    "大了",
    "不合适",
    "不合身",
    "穿不下",
    "挤脚",
    "夹脚",
    "偏小",
    "偏大",
    "不合脚",
    "穿不上",
    "尺码不对",
)

CASES = [
    # 规则 6
    ("你好", ["您好"]),
    ("谢谢", ["不客气"]),
    ("再见", ["拜拜", "购物愉快"]),
    ("转人工", ["转人工"]),
    ("我要投诉", ["转人工"]),
    ("人工客服", ["转人工"]),
    # FAQ 22
    ("什么时候发货", ["发货"]),
    ("发什么快递", ["快递"]),
    ("可以指定快递吗", ["指定"]),
    ("偏远地区发货吗", ["邮政", "新疆"]),
    ("可以改地址吗", ["未发货", "修改"]),
    ("退款多久到账", ["工作日", "退回"]),
    ("退款失败怎么办", ["支付", "客服"]),
    ("支持七天无理由吗", ["7天", "吊牌"]),
    ("换货怎么操作", ["换货"]),
    ("退货运费谁承担", ["质量", "买家"]),
    ("尺码怎么选", ["尺码", "胸围"]),
    ("会起球吗", ["起球", "羊毛"]),
    ("优惠券怎么用", ["优惠券", "领取"]),
    ("有价保吗", ["价保", "差价"]),
    ("可以开发票吗", ["发票", "税号"]),
    ("怎么查订单", ["订单"]),
    ("优惠券能叠加吗", ["叠加", "结算"]),
    ("质量问题怎么办", ["拍照", "退换"]),
    ("多久能到", ["1-2天", "3-5天", "物流"]),
    ("怎么取消订单", ["取消", "订单"]),
    ("怎么绑定手机", ["绑定", "手机"]),
    ("积分怎么用", ["积分", "兑换"]),
    # Agent 12
    ("帮我查订单 SO2026000141", ["SO2026000141", "已发货"]),
    ("SO2026000141 到哪了", ["圆通", "运输", "订单"]),
    ("我买的鞋子小了，尺码不合适，怎么办？", ["换货", "宝宝"]),
    ("我下单买的鞋子小了，尺码不合适，怎么办？", ["换货"]),
    ("这双鞋挤脚，能换吗", ["换货"]),
    ("衣服偏小，穿不上怎么办", ["换货"]),
    ("推荐一款外套", ["外套"]),
    ("小白鞋还有库存吗", ["小白鞋", "库存"]),
    ("推荐一个通勤用的包", ["通勤", "包"]),
    ("我的订单到哪了", ["订单号", "提供"]),
    ("我要退货，运费谁出", ["质量", "买家"]),
    ("我想查一下物流", ["订单号", "物流"]),
]


def should_use_agent(message: str, faq_result: dict) -> bool:
    route = faq_result.get("route", "")
    if route in {"rule_greeting", "rule_thanks", "rule_bye", "handoff"}:
        return False
    if ORDER_RE.search(message) or any(keyword in message for keyword in TOOL_HINTS):
        return True
    if route == "faq":
        best_score = (faq_result.get("sources") or [{}])[0].get("score", 0)
        return best_score < 0.70
    return True


def score(reply: str, keywords: list[str]) -> bool:
    return all(keyword in reply for keyword in keywords)


def run() -> dict:
    faq = FAQEngine()
    faq.initialize()
    agent = CustomerAgent(faq)
    print("faq status:", faq.status())

    details = []
    modes = {
        "rule_only": {"correct": 0, "latencies": []},
        "faq_only": {"correct": 0, "latencies": []},
        "full": {"correct": 0, "latencies": []},
    }

    for index, (message, keywords) in enumerate(CASES, start=1):
        started = time.perf_counter()
        rule = faq._rule_reply(message)  # noqa: SLF001
        rule_reply = rule["reply"] if rule else ""
        rule_latency = (time.perf_counter() - started) * 1000
        rule_ok = bool(rule_reply) and score(rule_reply, keywords)

        started = time.perf_counter()
        faq_result = faq.answer(message)
        faq_latency = (time.perf_counter() - started) * 1000
        faq_ok = score(faq_result["reply"], keywords)

        started = time.perf_counter()
        if should_use_agent(message, faq_result):
            full_result = agent.answer(message, str(uuid.uuid4()))
        else:
            full_result = faq_result
        full_latency = (time.perf_counter() - started) * 1000
        full_ok = score(full_result["reply"], keywords)

        modes["rule_only"]["correct"] += int(rule_ok)
        modes["faq_only"]["correct"] += int(faq_ok)
        modes["full"]["correct"] += int(full_ok)
        modes["rule_only"]["latencies"].append(rule_latency)
        modes["faq_only"]["latencies"].append(faq_latency)
        modes["full"]["latencies"].append(full_latency)

        details.append(
            {
                "message": message,
                "keywords": keywords,
                "rule": {"ok": rule_ok, "reply": rule_reply[:80], "latency_ms": round(rule_latency, 2)},
                "faq": {"ok": faq_ok, "route": faq_result["route"], "reply": faq_result["reply"][:80], "latency_ms": round(faq_latency, 2)},
                "full": {"ok": full_ok, "route": full_result["route"], "reply": full_result["reply"][:80], "latency_ms": round(full_latency, 2)},
            }
        )
        if index % 10 == 0:
            print(f"  {index}/{len(CASES)}")

    total = len(CASES)
    summary = {"n": total, "modes": {}}
    for name, data in modes.items():
        latencies = data["latencies"]
        summary["modes"][name] = {
            "correct": data["correct"],
            "accuracy": round(data["correct"] / total, 4),
            "p50_ms": round(float(np.percentile(latencies, 50)), 2),
            "p95_ms": round(float(np.percentile(latencies, 95)), 2),
            "mean_ms": round(float(np.mean(latencies)), 2),
        }
    summary["details"] = details

    output = ROOT / "ml" / "runs" / "pipeline_ablation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    labels = ["规则", "规则+分类+检索", "完整系统"]
    values = [summary["modes"][key]["accuracy"] for key in ("rule_only", "faq_only", "full")]
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    bars = ax.bar(labels, values, color=["#d0d0ca", "#777772", "#0b0b0b"], width=0.55)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("答案正确率")
    ax.set_title(f"分层系统消融（n={total}）")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=10)
    fig.tight_layout()
    figures = ROOT / "docs" / "assets" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(summary["modes"], ensure_ascii=False, indent=2))
    print("saved", output, figures / "ablation.png")
    return summary


if __name__ == "__main__":
    run()

"""用 DeepSeek 两轮独立标注真实用户问题，保留高置信一致样本。

输入：data/raw/real_queries_sample.jsonl
输出：data/processed/real_labeled.jsonl

用法：
    python ml/label_real_queries.py --limit 20 --workers 4   # 试点
    python ml/label_real_queries.py --workers 8              # 全量
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_client import DeepSeekClient

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "raw" / "real_queries_sample.jsonl"
OUTPUT = ROOT / "data" / "processed" / "real_labeled.jsonl"

LABEL_NAMES = {
    0: "商品咨询",
    1: "团购核销",
    2: "退款售后",
    3: "配送查询",
    4: "转人工",
    5: "账号问题",
}

PROMPT_A = """你是电商客服意图分类标注员。把用户问题归入以下 6 类之一：
0 商品咨询：商品属性、材质、尺码、颜色、适用人群、正品、保质期、使用方法，以及价格、优惠、活动、发票、库存等售前问题。
1 团购核销：团购券、核销、券码、团购套餐使用。
2 退款售后：退款、退货、换货、售后、质量问题、补发、运费险。
3 配送查询：发货时间、物流、快递、到货、改地址、配送范围。
4 转人工：明确要求人工客服/找真人，或投诉客服、服务态度、差评威胁。
5 账号问题：账号、登录、绑定手机、积分、余额、订单账号、修改个人信息。
规则：
- 价格、优惠、发票、库存、尺码等售前问题归 0，不要因为没提商品名就输出 -1。
- 投诉商品质量归 2；投诉客服、要求人工、差评威胁归 4。
- 只有寒暄、确认、纯情绪、信息严重不足或与电商完全无关时，label 才设为 -1。
示例：
"价格上能优惠点吗" -> 0
"什么时候发货" -> 3
"退款多久到账" -> 2
"转人工" -> 4
"怎么绑定手机号" -> 5
"团购券怎么核销" -> 1
"你好" -> -1
"可以的谢谢" -> -1
只输出 JSON：{"label": 0到5 或 -1, "confidence": 0到1, "reason": "不超过20字"}"""

PROMPT_B = """你是一名资深电商客服主管。请按“用户最想解决的问题”归类，从以下 6 类中选最接近的一个：
0 商品咨询（含商品属性、尺码、材质、价格、优惠、发票、库存等售前问题）
1 团购核销（团购券、核销、券码、套餐）
2 退款售后（退款、退货、换货、质量问题、补发、运费险）
3 配送查询（发货、物流、快递、到货、改地址、配送范围）
4 转人工（找真人、投诉客服/服务态度、差评威胁）
5 账号问题（账号、登录、绑定手机、积分、余额、订单账号）
判断规则：
- 先看真实诉求，不要被单个关键词带偏；价格/优惠/发票/库存问题优先归 0。
- 投诉商品质量归 2；投诉客服或要求真人归 4。
- 只有寒暄、确认、纯情绪、信息严重不足或与电商无关时，label 才设为 -1。
参考判断：
"这个料子会起球吗" -> 0
"今天能发货吗" -> 3
"申请退款了多久到账" -> 2
"给我转人工" -> 4
"账号怎么换绑手机" -> 5
"团购券过期能退吗" -> 2
"在吗" -> -1
"好的谢谢" -> -1
只输出 JSON：{"label": 0到5 或 -1, "confidence": 0到1, "reason": "不超过20字"}"""


def _as_int(value, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def label_one(client: DeepSeekClient, text: str) -> dict:
    first = client.chat_json(PROMPT_A, f"用户问题：{text}", temperature=0.0, max_tokens=120)
    second = client.chat_json(PROMPT_B, f"用户问题：{text}", temperature=0.2, max_tokens=120)
    label_a = _as_int(first.get("label"))
    label_b = _as_int(second.get("label"))
    conf_a = _as_float(first.get("confidence"))
    conf_b = _as_float(second.get("confidence"))
    agree = label_a == label_b and (label_a == -1 or label_a in LABEL_NAMES)
    final_label = label_a if agree and min(conf_a, conf_b) >= 0.7 else -1
    return {
        "text": text,
        "label_a": label_a,
        "confidence_a": round(conf_a, 3),
        "reason_a": str(first.get("reason", ""))[:60],
        "label_b": label_b,
        "confidence_b": round(conf_b, 3),
        "reason_b": str(second.get("reason", ""))[:60],
        "agree": agree,
        "final_label": final_label,
        "final_label_name": LABEL_NAMES.get(final_label, "无法判断"),
        "final_confidence": round(min(conf_a, conf_b) if agree else 0.0, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in INPUT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]
    print(f"input={INPUT} rows={len(rows)} workers={args.workers}")

    client = DeepSeekClient()
    results: list[dict] = []
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(label_one, client, row["text"]): row for row in rows}
        for done, future in enumerate(as_completed(futures), start=1):
            row = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                errors += 1
                result = {
                    "text": row["text"],
                    "label_a": -1,
                    "confidence_a": 0.0,
                    "reason_a": "",
                    "label_b": -1,
                    "confidence_b": 0.0,
                    "reason_b": "",
                    "agree": False,
                    "final_label": -1,
                    "final_label_name": "无法判断",
                    "final_confidence": 0.0,
                    "error": f"{exc.__class__.__name__}: {str(exc)[:120]}",
                }
            result["id"] = row.get("id", done)
            results.append(result)
            if done % 25 == 0 or done == len(rows):
                print(f"  labeled {done}/{len(rows)} errors={errors}")

    results.sort(key=lambda item: item.get("id", 0))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for item in results:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    total = len(results)
    agree = sum(1 for item in results if item["agree"])
    kept = sum(1 for item in results if item["final_label"] >= 0)
    dist = Counter(item["final_label_name"] for item in results)
    print(f"saved {output}")
    print(f"total={total} agree={agree} ({agree / total:.1%}) kept={kept} ({kept / total:.1%}) errors={errors}")
    print("label distribution (all):", dict(dist))


if __name__ == "__main__":
    main()

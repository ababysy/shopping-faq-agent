"""从真实客服单轮语料中挖掘 FAQ 候选（用于 Qdrant 知识库）。

输入：data/raw/dialogues/dev_clean_v2.jsonl、test_clean_v2.jsonl
输出：data/processed/faq_from_dialogues.jsonl

用法：
    python ml/mine_faq.py --limit 800
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIALOGUES = ROOT / "data" / "raw" / "dialogues"
OUTPUT = ROOT / "data" / "processed" / "faq_from_dialogues.jsonl"

STOP_ANSWERS = {
    "在的", "在呢", "在的客官", "好的", "好", "是的", "是", "对的", "对", "嗯", "嗯嗯",
    "不客气", "客气", "谢谢", "稍等", "亲", "亲爱的", "可以", "行", "收到", "没有",
    "有", "不是", "不谢", "没事", "在", "稍等哦", "好的呢", "可以的", "是的哦", "可以的哦",
}
STOP_QUESTIONS = re.compile(
    r"^(你好|您好|在吗|在么|在不在|谢谢|好的|好|嗯|是|对|可以|行|收到|知道了|没事|辛苦了)[。！？!?，,~～]*$"
)
DIGITS = re.compile(r"\d{6,}")
URL = re.compile(r"(https?://|www\.)", re.I)
BAD_ANSWER = re.compile(r"^(亲[，,]?)?(在的|好的|是的|嗯|不客气|稍等|可以的|行的|收到)[哦呀啊呢。！？!?，,~～]*$")

CATEGORY_KEYWORDS = [
    ("发货时效", ["发货", "几天发", "什么时候发", "多久发", "当天发", "预售"]),
    ("物流配送", ["快递", "物流", "到货", "配送", "地址", "邮费", "运费", "包邮", "偏远", "邮政"]),
    ("退换货", ["退货", "换货", "退换", "七天", "无理由", "吊牌", "质量问题"]),
    ("退款", ["退款", "退钱", "到账", "退回"]),
    ("尺码材质", ["尺码", "大小", "尺寸", "材质", "面料", "纯棉", "起球", "颜色", "色差", "洗涤"]),
    ("优惠活动", ["优惠", "便宜", "折扣", "活动", "满减", "券", "赠品", "价格", "多少钱", "价保"]),
    ("发票", ["发票", "开票", "税号", "抬头"]),
    ("账号订单", ["订单", "账号", "登录", "绑定", "积分", "余额", "改地址", "取消订单"]),
]


def normalize(text: str) -> str:
    return " ".join(str(text).strip().split())


def category_of(text: str) -> str:
    for name, keywords in CATEGORY_KEYWORDS:
        if any(keyword in text for keyword in keywords):
            return name
    return "其他"


def is_good_pair(question: str, answer: str) -> bool:
    if not (4 <= len(question) <= 60):
        return False
    if not (8 <= len(answer) <= 150):
        return False
    if STOP_QUESTIONS.match(question) or BAD_ANSWER.match(answer):
        return False
    if answer in STOP_ANSWERS:
        return False
    if DIGITS.search(question) or DIGITS.search(answer) or URL.search(question):
        return False
    if question.startswith(("那", "这", "它", "他", "她")) and len(question) < 12:
        return False
    if any(word in question for word in ("这个", "那个", "刚才", "上面", "上面说的")) and len(question) < 12:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=800)
    args = parser.parse_args()

    seen: set[str] = set()
    rows: list[dict] = []
    total = 0
    for file_name in ("dev_clean_v2.jsonl", "test_clean_v2.jsonl"):
        path = DIALOGUES / file_name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            total += 1
            dialogue = json.loads(line)
            messages = dialogue.get("messages", [])
            user_index = None
            for index in range(len(messages) - 1, -1, -1):
                if messages[index].get("role") == "user":
                    user_index = index
                    break
            if user_index is None:
                continue
            question = normalize(messages[user_index].get("content", ""))
            answer = ""
            for message in messages[user_index + 1 :]:
                if message.get("role") == "assistant" and message.get("content", "").strip():
                    answer = normalize(message["content"])
                    break
            if not is_good_pair(question, answer) or question in seen:
                continue
            seen.add(question)
            rows.append(
                {
                    "question": question,
                    "answer": answer,
                    "category": category_of(question + " " + answer),
                    "source": f"dialogue:{file_name}",
                    "source_type": "public_dialogue",
                }
            )

    rows.sort(key=lambda item: (item["category"] == "其他", -len(item["answer"])))
    selected = rows[: args.limit]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as handle:
        for index, item in enumerate(selected, start=1):
            item["id"] = index
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"dialogues={total} candidates={len(rows)} selected={len(selected)} -> {OUTPUT}")
    print("categories:", dict(Counter(item["category"] for item in selected)))
    print("samples:")
    for item in selected[:10]:
        print(" -", item["category"], "|", item["question"], "=>", item["answer"][:50])


if __name__ == "__main__":
    main()

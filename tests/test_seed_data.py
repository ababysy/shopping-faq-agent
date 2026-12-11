"""不依赖数据库的种子数据自检；可直接 python 运行，也可用 pytest。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from seed_data import build_seed_data  # noqa: E402


def test_seed_data() -> None:
    first = build_seed_data()
    second = build_seed_data()
    assert first == second, "种子数据必须可复现"

    assert len(first["products"]) == 40
    assert len(first["inventory"]) == 120
    assert len(first["customers"]) == 200
    assert len(first["orders"]) == 500
    assert len(first["faq_seed"]) == 40

    skus = {item["sku"] for item in first["products"]}
    assert len(skus) == 40
    assert all(item["sku"] in skus for item in first["inventory"])

    phones = {item["phone_masked"] for item in first["customers"]}
    assert len(phones) == 200
    assert all(order["customer_phone_masked"] in phones for order in first["orders"])

    for order in first["orders"]:
        assert order["items"], f"订单 {order['order_no']} 没有明细"
        assert all(line["sku"] in skus for line in order["items"])
        total = round(sum(line["quantity"] * line["unit_price"] for line in order["items"]), 2)
        assert abs(total - order["total_amount"]) < 0.01

    low_stock = sum(1 for item in first["inventory"] if item["quantity"] < item["safety_stock"])
    assert low_stock >= 10, "至少要有 10 条低库存记录用于演示"

    faq_ids = {item["id"] for item in first["faq_seed"]}
    assert len(faq_ids) == 40
    assert len({item["category"] for item in first["faq_seed"]}) == 8


if __name__ == "__main__":
    test_seed_data()
    print("seed data checks passed")

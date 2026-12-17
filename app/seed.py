"""幂等种子数据导入：首次启动写入商品/库存/客户/订单/FAQ。"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select

from .db import (
    Customer,
    FaqEntry,
    Inventory,
    Order,
    OrderItem,
    Product,
    SessionLocal,
)

logger = logging.getLogger(__name__)

SEED_DIR = Path(__file__).resolve().parents[1] / "data" / "seed"


def _load(name: str) -> list[dict]:
    path = SEED_DIR / name
    if not path.exists():
        logger.warning("seed file missing: %s", path)
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _dt(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt


def seed_all() -> None:
    with SessionLocal() as session:
        existing = session.scalar(select(func.count()).select_from(Customer))
        if existing:
            logger.info("seed skipped: customers already exist (%s)", existing)
            return

        customers = _load("customers.json")
        products = _load("products.json")
        inventory = _load("inventory.json")
        orders = _load("orders.json")
        faqs = _load("faq_seed.json")

        if not (customers and products and inventory and orders and faqs):
            logger.warning("seed skipped: one or more seed files are empty")
            return

        customer_rows = [
            Customer(
                name=item["name"],
                phone_masked=item["phone_masked"],
                phone_tail=item["phone_tail"],
                member_level=item.get("member_level", "普通"),
                tags=item.get("tags", []),
                created_at=_dt(item.get("created_at")),
            )
            for item in customers
        ]
        session.add_all(customer_rows)
        session.flush()
        customer_by_phone = {row.phone_masked: row.id for row in customer_rows}

        product_rows = [
            Product(
                sku=item["sku"],
                name=item["name"],
                category=item["category"],
                price=item["price"],
                description=item.get("description", ""),
                status=item.get("status", "on_sale"),
            )
            for item in products
        ]
        session.add_all(product_rows)
        session.flush()
        product_by_sku = {row.sku: row.id for row in product_rows}

        inventory_rows = [
            Inventory(
                product_id=product_by_sku[item["sku"]],
                warehouse=item["warehouse"],
                quantity=item["quantity"],
                safety_stock=item["safety_stock"],
                updated_at=_dt(item.get("updated_at")),
            )
            for item in inventory
            if item["sku"] in product_by_sku
        ]
        session.add_all(inventory_rows)

        order_rows: list[Order] = []
        item_rows: list[OrderItem] = []
        for item in orders:
            customer_id = customer_by_phone.get(item["customer_phone_masked"])
            if customer_id is None:
                logger.warning("skip order %s: customer not found", item["order_no"])
                continue
            order = Order(
                order_no=item["order_no"],
                customer_id=customer_id,
                status=item["status"],
                total_amount=item["total_amount"],
                shipping_city=item["shipping_city"],
                created_at=_dt(item.get("created_at")),
            )
            session.add(order)
            session.flush()
            order_rows.append(order)
            for line in item.get("items", []):
                sku = line["sku"]
                if sku not in product_by_sku:
                    continue
                item_rows.append(
                    OrderItem(
                        order_id=order.id,
                        product_id=product_by_sku[sku],
                        quantity=line["quantity"],
                        unit_price=line["unit_price"],
                    )
                )
        session.add_all(item_rows)

        faq_rows = [
            FaqEntry(
                question=item["question"],
                answer=item["answer"],
                category=item["category"],
                aliases=item.get("aliases", []),
                source=item.get("source", "self_built"),
                vector_id=f"faq-{item['id']}",
            )
            for item in faqs
        ]
        session.add_all(faq_rows)

        session.commit()
        logger.info(
            "seed done: customers=%s products=%s inventory=%s orders=%s order_items=%s faqs=%s",
            len(customer_rows),
            len(product_rows),
            len(inventory_rows),
            len(order_rows),
            len(item_rows),
            len(faq_rows),
        )

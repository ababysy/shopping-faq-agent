"""商家 Agent 工具：库存、低库存、品类、客户画像、销售概览、商品详情。"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from sqlalchemy import desc, func, or_, select

from ..db import (
    ChatMessage,
    ChatSession,
    Customer,
    Inventory,
    Order,
    OrderItem,
    Product,
    SessionLocal,
)

logger = logging.getLogger(__name__)

TOOL_SPECS = """可用工具：
- inventory_overview()：库存总览：SKU 数、总库存、低库存记录、缺货 SKU、仓库数。
- low_stock(limit?)：低库存/补货清单，按缺口排序，含商品、仓库、库存、安全库存。
- category_inventory(category?, keyword?, limit?)：按品类或关键词查商品库存明细。
- customer_profile(identifier)：客户画像，identifier 可为客户 ID、脱敏手机号 138****0001、尾号或姓名。
- sales_summary(days?)：最近 N 天销售概览：订单数、GMV、热销品类、状态分布。
- product_detail(sku?, name?)：单个商品详情与分仓库存。"""

ALLOWED_TOOLS = {
    "inventory_overview",
    "low_stock",
    "category_inventory",
    "customer_profile",
    "sales_summary",
    "product_detail",
}


def _safe(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


class MerchantToolExecutor:
    def execute(self, name: str, args: dict) -> dict:
        started = time.perf_counter()
        if name not in ALLOWED_TOOLS:
            return {"tool": name, "args": args, "ok": False, "error": "未知工具", "latency_ms": 0.0}
        try:
            if name == "inventory_overview":
                result = self._inventory_overview()
            elif name == "low_stock":
                result = self._low_stock(args)
            elif name == "category_inventory":
                result = self._category_inventory(args)
            elif name == "customer_profile":
                result = self._customer_profile(args)
            elif name == "sales_summary":
                result = self._sales_summary(args)
            else:
                result = self._product_detail(args)
        except Exception as exc:  # noqa: BLE001
            logger.exception("merchant tool %s failed", name)
            result = {"ok": False, "error": f"{exc.__class__.__name__}: {str(exc)[:120]}"}
        result.update({"tool": name, "args": args, "latency_ms": round((time.perf_counter() - started) * 1000, 2)})
        result["summary"] = self._summary(name, result)
        return result

    def _inventory_overview(self) -> dict:
        with SessionLocal() as session:
            sku_count = session.scalar(select(func.count(Product.id)).where(Product.status == "on_sale"))
            total_stock = session.scalar(select(func.coalesce(func.sum(Inventory.quantity), 0)))
            low_records = session.scalar(
                select(func.count(Inventory.id)).where(Inventory.quantity < Inventory.safety_stock)
            )
            warehouse_count = session.scalar(select(func.count(func.distinct(Inventory.warehouse))))
            stock_sub = (
                select(Inventory.product_id, func.sum(Inventory.quantity).label("qty"))
                .group_by(Inventory.product_id)
                .subquery()
            )
            out_skus = session.scalar(
                select(func.count()).select_from(stock_sub).where(stock_sub.c.qty == 0)
            )
            return {
                "ok": True,
                "data": {
                    "sku_count": int(sku_count or 0),
                    "total_stock": int(total_stock or 0),
                    "low_stock_records": int(low_records or 0),
                    "out_of_stock_skus": int(out_skus or 0),
                    "warehouse_count": int(warehouse_count or 0),
                },
            }

    def _low_stock(self, args: dict) -> dict:
        limit = int(args.get("limit") or 10)
        with SessionLocal() as session:
            rows = session.execute(
                select(Product, Inventory)
                .join(Inventory, Inventory.product_id == Product.id)
                .where(Inventory.quantity < Inventory.safety_stock)
                .order_by((Inventory.safety_stock - Inventory.quantity).desc())
                .limit(max(1, min(limit, 30)))
            ).all()
            items = [
                {
                    "sku": product.sku,
                    "name": product.name,
                    "category": product.category,
                    "warehouse": inventory.warehouse,
                    "stock": inventory.quantity,
                    "safety_stock": inventory.safety_stock,
                    "gap": inventory.safety_stock - inventory.quantity,
                }
                for product, inventory in rows
            ]
            return {"ok": bool(items), "data": items, "error": None if items else "没有低库存记录"}

    def _category_inventory(self, args: dict) -> dict:
        category = str(args.get("category") or "").strip()
        keyword = str(args.get("keyword") or "").strip()
        limit = int(args.get("limit") or 20)
        with SessionLocal() as session:
            base_filters = [Product.status == "on_sale"]
            if category:
                base_filters.append(Product.category == category)
            products = []
            if keyword:
                like = f"%{keyword}%"
                products = session.scalars(
                    select(Product)
                    .where(*base_filters, or_(Product.name.like(like), Product.category.like(like)))
                    .limit(limit)
                ).all()
                if not products:
                    tokens = [keyword] + [keyword[i : i + 2] for i in range(len(keyword) - 1)]
                    tokens = [token for token in dict.fromkeys(tokens) if token]
                    conditions = [
                        or_(Product.name.like(f"%{token}%"), Product.category.like(f"%{token}%"))
                        for token in tokens
                    ]
                    if conditions:
                        products = session.scalars(
                            select(Product).where(*base_filters, or_(*conditions)).limit(limit)
                        ).all()
            else:
                products = session.scalars(
                    select(Product).where(*base_filters).limit(limit)
                ).all()

            items = []
            for product in products:
                inventory_rows = session.execute(
                    select(Inventory).where(Inventory.product_id == product.id)
                ).scalars().all()
                total = sum(row.quantity for row in inventory_rows)
                safety = max((row.safety_stock for row in inventory_rows), default=0)
                items.append(
                    {
                        "sku": product.sku,
                        "name": product.name,
                        "category": product.category,
                        "price": float(product.price),
                        "total_stock": total,
                        "safety_stock": safety,
                        "low": total < safety,
                        "warehouses": [
                            {
                                "warehouse": row.warehouse,
                                "stock": row.quantity,
                                "safety_stock": row.safety_stock,
                            }
                            for row in inventory_rows
                        ],
                    }
                )
            return {"ok": bool(items), "data": items, "error": None if items else "没有匹配商品"}

    def _resolve_customer(self, session, args: dict) -> Customer | None:
        customer_id = args.get("customer_id")
        phone_masked = str(args.get("phone_masked") or "").strip()
        phone_tail = str(args.get("phone_tail") or "").strip()
        name = str(args.get("name") or "").strip()
        identifier = str(args.get("identifier") or "").strip()

        if not any([customer_id, phone_masked, phone_tail, name, identifier]):
            return None
        statement = select(Customer)
        if customer_id not in (None, ""):
            statement = statement.where(Customer.id == int(customer_id))
        elif phone_masked:
            statement = statement.where(Customer.phone_masked == phone_masked)
        elif phone_tail:
            statement = statement.where(Customer.phone_tail == phone_tail)
        elif name:
            statement = statement.where(Customer.name.like(f"%{name}%"))
        else:
            masked_match = re.search(r"1\d{2}\*{4}\d{4}", identifier)
            id_match = re.search(r"客户\s*(\d+)", identifier)
            if masked_match:
                statement = statement.where(Customer.phone_masked == masked_match.group())
            elif id_match:
                statement = statement.where(Customer.id == int(id_match.group(1)))
            else:
                tail_match = re.search(r"(?:尾号|尾数)?\s*(\d{4})", identifier)
                if tail_match:
                    statement = statement.where(Customer.phone_tail == tail_match.group(1))
                elif identifier.isdigit():
                    statement = statement.where(Customer.id == int(identifier))
                else:
                    cleaned = re.sub(r"(看一下|查询|客户|画像|的|信息)", "", identifier).strip()
                    statement = statement.where(Customer.name.like(f"%{cleaned}%"))
        return session.scalars(statement.limit(1)).first()

    def _customer_profile(self, args: dict) -> dict:
        with SessionLocal() as session:
            customer = self._resolve_customer(session, args)
            if customer is None:
                return {"ok": False, "error": "未找到客户，请提供客户 ID、脱敏手机号或姓名"}
            orders = session.scalars(
                select(Order).where(Order.customer_id == customer.id).order_by(desc(Order.created_at))
            ).all()
            valid_orders = [order for order in orders if order.status != "已退款"]
            total_spend = sum(float(order.total_amount) for order in valid_orders)
            avg_order = total_spend / len(valid_orders) if valid_orders else 0
            category_rows = session.execute(
                select(Product.category, func.sum(OrderItem.quantity).label("quantity"))
                .join(OrderItem, OrderItem.product_id == Product.id)
                .join(Order, Order.id == OrderItem.order_id)
                .where(Order.customer_id == customer.id, Order.status != "已退款")
                .group_by(Product.category)
                .order_by(func.sum(OrderItem.quantity).desc())
                .limit(3)
            ).all()
            sessions = session.scalars(
                select(ChatSession)
                .where(ChatSession.customer_id == customer.id)
                .order_by(desc(ChatSession.created_at))
                .limit(3)
            ).all()
            messages = []
            if sessions:
                messages = session.scalars(
                    select(ChatMessage)
                    .where(ChatMessage.session_id.in_([item.id for item in sessions]))
                    .order_by(desc(ChatMessage.created_at))
                    .limit(5)
                ).all()
            status_counts: dict[str, int] = {}
            for order in orders:
                status_counts[order.status] = status_counts.get(order.status, 0) + 1
            return {
                "ok": True,
                "data": {
                    "customer": {
                        "id": customer.id,
                        "name": customer.name,
                        "phone_masked": customer.phone_masked,
                        "member_level": customer.member_level,
                        "tags": customer.tags,
                        "created_at": _safe(customer.created_at),
                    },
                    "order_count": len(orders),
                    "valid_order_count": len(valid_orders),
                    "total_spend": round(total_spend, 2),
                    "avg_order": round(avg_order, 2),
                    "last_order_at": _safe(orders[0].created_at) if orders else None,
                    "preferred_categories": [
                        {"category": category, "quantity": int(quantity)}
                        for category, quantity in category_rows
                    ],
                    "status_distribution": status_counts,
                    "recent_messages": [
                        {"role": message.role, "content": message.content[:80], "created_at": _safe(message.created_at)}
                        for message in messages
                    ],
                },
            }

    def _sales_summary(self, args: dict) -> dict:
        days = int(args.get("days") or 7)
        since = datetime.now(timezone.utc) - timedelta(days=max(1, min(days, 90)))
        with SessionLocal() as session:
            orders = session.scalars(
                select(Order).where(Order.created_at >= since)
            ).all()
            valid = [order for order in orders if order.status != "已退款"]
            gmv = sum(float(order.total_amount) for order in valid)
            status_counts: dict[str, int] = {}
            for order in orders:
                status_counts[order.status] = status_counts.get(order.status, 0) + 1
            category_rows = session.execute(
                select(Product.category, func.sum(OrderItem.quantity * OrderItem.unit_price).label("gmv"))
                .join(OrderItem, OrderItem.product_id == Product.id)
                .join(Order, Order.id == OrderItem.order_id)
                .where(Order.created_at >= since, Order.status != "已退款")
                .group_by(Product.category)
                .order_by(func.sum(OrderItem.quantity * OrderItem.unit_price).desc())
                .limit(3)
            ).all()
            return {
                "ok": True,
                "data": {
                    "days": days,
                    "order_count": len(orders),
                    "valid_order_count": len(valid),
                    "gmv": round(gmv, 2),
                    "avg_order_value": round(gmv / len(valid), 2) if valid else 0,
                    "status_distribution": status_counts,
                    "top_categories": [
                        {"category": category, "gmv": round(float(value), 2)}
                        for category, value in category_rows
                    ],
                },
            }

    def _product_detail(self, args: dict) -> dict:
        sku = str(args.get("sku") or "").strip()
        name = str(args.get("name") or "").strip()
        if not sku and not name:
            return {"ok": False, "error": "需要 SKU 或商品名"}
        with SessionLocal() as session:
            statement = select(Product)
            if sku:
                statement = statement.where(Product.sku == sku)
            else:
                statement = statement.where(Product.name.like(f"%{name}%"))
            product = session.scalars(statement.limit(1)).first()
            if product is None:
                return {"ok": False, "error": "未找到商品"}
            inventory_rows = session.scalars(
                select(Inventory).where(Inventory.product_id == product.id)
            ).all()
            return {
                "ok": True,
                "data": {
                    "sku": product.sku,
                    "name": product.name,
                    "category": product.category,
                    "price": float(product.price),
                    "description": product.description,
                    "warehouses": [
                        {
                            "warehouse": row.warehouse,
                            "stock": row.quantity,
                            "safety_stock": row.safety_stock,
                        }
                        for row in inventory_rows
                    ],
                },
            }

    def _summary(self, name: str, result: dict) -> str:
        if not result.get("ok"):
            return str(result.get("error") or "工具调用失败")
        data = result.get("data")
        if name == "inventory_overview":
            return (
                f"{data['sku_count']} 个 SKU，总库存 {data['total_stock']}，"
                f"低库存记录 {data['low_stock_records']}，缺货 SKU {data['out_of_stock_skus']}"
            )
        if name == "low_stock":
            return f"{len(data or [])} 条低库存记录"
        if name == "category_inventory":
            return f"{len(data or [])} 个商品"
        if name == "customer_profile":
            customer = data["customer"]
            return f"客户 {customer['name']}（{customer['phone_masked']}），订单 {data['order_count']} 笔"
        if name == "sales_summary":
            return f"近 {data['days']} 天 {data['order_count']} 单，GMV ¥{data['gmv']}"
        if name == "product_detail":
            return f"{data['name']}（{data['sku']}）"
        return json.dumps(data, ensure_ascii=False)[:120]

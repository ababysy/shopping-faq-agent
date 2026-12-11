"""顾客 Agent 工具：订单、物流、商品、政策、转人工。"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from datetime import timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from sqlalchemy import desc, func, or_, select

from ..db import HandoffTicket, Inventory, Order, OrderItem, Product, SessionLocal

if TYPE_CHECKING:
    from ..faq import FAQEngine

logger = logging.getLogger(__name__)

ORDER_RE = re.compile(r"SO\d{10}")
POLICY_CATEGORIES = {
    "发货时效",
    "物流配送",
    "退换货",
    "退款",
    "尺码材质",
    "优惠活动",
    "发票",
    "账号订单",
}

TOOL_SPECS = """可用工具：
- query_order(order_no?, customer_id?)：查询订单状态、金额、商品；order_no 形如 SO2026000001。
- query_logistics(order_no)：查询物流承运商、单号、状态、预计到达。
- search_product(keyword?, category?, max_price?)：按关键词/品类/最高价检索在售商品与库存。
- get_policy(topic)：检索发货、物流、退换、退款、优惠、发票、账号等政策知识。
- handoff(reason)：转人工，创建工单。"""

ALLOWED_TOOLS = {"query_order", "query_logistics", "search_product", "get_policy", "handoff"}


def _safe(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


class ToolExecutor:
    def __init__(self, faq_engine: "FAQEngine"):
        self.faq_engine = faq_engine

    def execute(self, name: str, args: dict, session_id: str) -> dict:
        started = time.perf_counter()
        if name not in ALLOWED_TOOLS:
            return {"tool": name, "args": args, "ok": False, "error": "未知工具", "latency_ms": 0.0}
        try:
            if name == "query_order":
                result = self._query_order(args)
            elif name == "query_logistics":
                result = self._query_logistics(args)
            elif name == "search_product":
                result = self._search_product(args)
            elif name == "get_policy":
                result = self._get_policy(args)
            else:
                result = self._handoff(args, session_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("tool %s failed", name)
            result = {"ok": False, "error": f"{exc.__class__.__name__}: {str(exc)[:120]}"}
        result.update(
            {
                "tool": name,
                "args": args,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        )
        result["summary"] = self._summary(name, result)
        return result

    def _query_order(self, args: dict) -> dict:
        order_no = str(args.get("order_no") or "").strip().upper()
        customer_id = args.get("customer_id")
        if not order_no and customer_id is None:
            return {"ok": False, "error": "需要订单号或客户 ID"}
        with SessionLocal() as session:
            statement = select(Order)
            if order_no:
                statement = statement.where(Order.order_no == order_no)
            else:
                statement = statement.where(Order.customer_id == int(customer_id)).order_by(
                    desc(Order.created_at)
                )
            order = session.scalars(statement.limit(1)).first()
            if order is None:
                return {"ok": False, "error": f"未找到订单 {order_no or customer_id}"}
            rows = session.execute(
                select(OrderItem, Product)
                .join(Product, OrderItem.product_id == Product.id)
                .where(OrderItem.order_id == order.id)
            ).all()
            items = [
                {
                    "name": product.name,
                    "sku": product.sku,
                    "quantity": item.quantity,
                    "unit_price": float(item.unit_price),
                }
                for item, product in rows
            ]
            return {
                "ok": True,
                "data": {
                    "order_no": order.order_no,
                    "status": order.status,
                    "total_amount": float(order.total_amount),
                    "shipping_city": order.shipping_city,
                    "created_at": _safe(order.created_at),
                    "items": items,
                },
            }

    def _query_logistics(self, args: dict) -> dict:
        order_no = str(args.get("order_no") or "").strip().upper()
        if not order_no:
            return {"ok": False, "error": "需要订单号"}
        order = self._query_order({"order_no": order_no})
        if not order.get("ok"):
            return order
        data = order["data"]
        if data["status"] in ("待付款", "待发货"):
            return {
                "ok": True,
                "data": {
                    "order_no": order_no,
                    "carrier": "",
                    "tracking_no": "",
                    "status": "尚未发货",
                    "eta": "发货后 3-5 天",
                    "note": "演示用模拟物流信息",
                },
            }
        if data["status"] == "已退款":
            return {
                "ok": True,
                "data": {
                    "order_no": order_no,
                    "carrier": "",
                    "tracking_no": "",
                    "status": "已退回",
                    "eta": "退款按原支付渠道处理",
                    "note": "演示用模拟物流信息",
                },
            }
        carriers = ["中通", "圆通", "韵达"]
        carrier = carriers[sum(ord(char) for char in order_no) % len(carriers)]
        prefix = {"中通": "ZT", "圆通": "YT", "韵达": "YD"}[carrier]
        tracking = f"{prefix}{order_no[-8:]}"
        status = "已签收" if data["status"] == "已完成" else "运输中"
        eta = "已签收"
        if status == "运输中":
            try:
                from datetime import datetime, timezone

                created = datetime.fromisoformat(data.get("created_at"))
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                eta_date = created + timedelta(days=3)
                eta = eta_date.strftime("%Y-%m-%d") if eta_date > datetime.now(timezone.utc) else "预计 1-3 天内送达"
            except Exception:  # noqa: BLE001
                eta = "预计 1-3 天内送达"
        return {
            "ok": True,
            "data": {
                "order_no": order_no,
                "carrier": carrier,
                "tracking_no": tracking,
                "status": status,
                "eta": eta,
                "note": "演示用模拟物流信息",
            },
        }

    def _search_product(self, args: dict) -> dict:
        keyword = str(args.get("keyword") or "").strip()
        category = str(args.get("category") or "").strip()
        max_price = args.get("max_price")
        with SessionLocal() as session:
            base_filters = [Product.status == "on_sale"]
            if category:
                base_filters.append(Product.category == category)
            if max_price not in (None, ""):
                base_filters.append(Product.price <= float(max_price))

            products = []
            if keyword:
                like = f"%{keyword}%"
                statement = select(Product).where(
                    *base_filters,
                    or_(
                        Product.name.like(like),
                        Product.category.like(like),
                        Product.description.like(like),
                    ),
                ).limit(8)
                products = session.scalars(statement).all()
                if not products:
                    # 整串没命中时用 2-gram 回退，例如“通勤用的包” -> “通勤”
                    tokens = [keyword] + [keyword[i : i + 2] for i in range(len(keyword) - 1)]
                    tokens = [token for token in dict.fromkeys(tokens) if token]
                    conditions = []
                    for token in tokens:
                        token_like = f"%{token}%"
                        conditions.append(
                            or_(
                                Product.name.like(token_like),
                                Product.category.like(token_like),
                                Product.description.like(token_like),
                            )
                        )
                    if conditions:
                        products = session.scalars(
                            select(Product).where(*base_filters, or_(*conditions)).limit(8)
                        ).all()
            else:
                products = session.scalars(select(Product).where(*base_filters).limit(8)).all()
            items = []
            for product in products:
                stock = session.scalar(
                    select(func.coalesce(func.sum(Inventory.quantity), 0)).where(
                        Inventory.product_id == product.id
                    )
                )
                items.append(
                    {
                        "sku": product.sku,
                        "name": product.name,
                        "category": product.category,
                        "price": float(product.price),
                        "stock": int(stock or 0),
                    }
                )
            return {"ok": bool(items), "data": items, "error": None if items else "没有找到匹配商品"}

    def _get_policy(self, args: dict) -> dict:
        topic = str(args.get("topic") or args.get("query") or "").strip() or "售后政策"
        results = self.faq_engine.search(topic, top_k=5)
        policy = [item for item in results if item.get("category") in POLICY_CATEGORIES]
        if not policy:
            policy = results
        return {
            "ok": bool(policy),
            "data": [
                {
                    "question": item["question"],
                    "answer": item["answer"],
                    "category": item["category"],
                    "source": item["source"],
                    "score": round(item["score"], 4),
                }
                for item in policy[:3]
            ],
            "error": None if policy else "知识库未找到相关政策",
        }

    def _handoff(self, args: dict, session_id: str) -> dict:
        reason = str(args.get("reason") or "用户要求转人工").strip()
        try:
            session_uuid = uuid.UUID(str(session_id))
        except (ValueError, TypeError):
            return {"ok": True, "data": {"ticket_id": None, "reason": reason}}
        with SessionLocal() as session:
            ticket = HandoffTicket(session_id=session_uuid, reason=reason)
            session.add(ticket)
            session.commit()
            session.refresh(ticket)
            ticket_id = ticket.id
        return {"ok": True, "data": {"ticket_id": ticket_id, "reason": reason}}

    def _summary(self, name: str, result: dict) -> str:
        if not result.get("ok"):
            return str(result.get("error") or "工具调用失败")
        data = result.get("data")
        if name == "query_order" and isinstance(data, dict):
            return f"订单 {data['order_no']}，状态 {data['status']}，金额 ¥{data['total_amount']}"
        if name == "query_logistics" and isinstance(data, dict):
            if not data.get("tracking_no"):
                return f"订单 {data['order_no']} 状态：{data['status']}"
            return f"{data['carrier']} {data['tracking_no']}，状态 {data['status']}"
        if name == "search_product":
            return f"找到 {len(data or [])} 个商品"
        if name == "get_policy":
            return f"检索到 {len(data or [])} 条政策"
        if name == "handoff":
            return "已创建转人工工单"
        return json.dumps(data, ensure_ascii=False)[:120]

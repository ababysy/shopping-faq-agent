"""商家端 LangGraph Agent：库存、低库存、品类、客户画像、销售概览。"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from ..llm import DeepSeekClient
from .. import memory
from .merchant_tools import MerchantToolExecutor, TOOL_SPECS

logger = logging.getLogger(__name__)

PLANNER_SYSTEM = """你是商家经营助手任务规划器。可用工具：
{tools}
规则：
1. 库存总览/整体库存 → inventory_overview。
2. 补货/低库存/告急 → low_stock。
3. 某品类或关键词库存 → category_inventory，给出 category 或 keyword。
4. 客户画像/会员/消费/偏好 → profile，identifier 为客户 ID、脱敏手机号 138****0001、尾号或姓名。
5. 最近 N 天销售/GMV/卖得怎么样 → sales_summary，days 默认 7。
6. 商品详情/SKU → product_detail。
7. 信息不足 → clarify，reply 要求补充。
8. 其他 → answer。
最多 3 轮工具；已有数据足够时不要再调用。
只输出 JSON：
{{"action":"tools|profile|answer|clarify","tools":[{{"name":"inventory_overview","args":{{}}}}],"identifier":"","reply":"","reason":""}}"""

COMPOSE_SYSTEM = """你是商家经营助手。根据工具数据回答，2-4 句中文，列出关键数字；不要编造。
语气专业、简洁；不要使用“宝宝/亲/哟～”等顾客端称呼。
数据为空就直说没有查到，并给出下一步建议。"""

PROFILE_SYSTEM = """你是商家客户画像助手。根据结构化数据总结客户，2-4 句中文：
会员等级、累计消费/订单数、偏好品类、最近咨询或售后风险；不要展示完整手机号；不要编造。
语气专业客观；不要使用顾客端称呼。"""


class MerchantState(TypedDict, total=False):
    message: str
    history: list[dict]
    session_id: str
    plan: dict
    route: str
    tool_results: list[dict]
    tool_rounds: int
    final_answer: str
    citations: list[dict]


class MerchantAgent:
    def __init__(self) -> None:
        self.tools = MerchantToolExecutor()
        self.llm = DeepSeekClient()
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(MerchantState)
        graph.add_node("load_context", self._load_context)
        graph.add_node("plan", self._plan)
        graph.add_node("tools", self._tools)
        graph.add_node("profile", self._profile)
        graph.add_node("compose", self._compose)
        graph.add_node("clarify", self._clarify)
        graph.add_edge(START, "load_context")
        graph.add_edge("load_context", "plan")
        graph.add_conditional_edges(
            "plan",
            self._route_after_plan,
            {"tools": "tools", "profile": "profile", "compose": "compose", "clarify": "clarify"},
        )
        graph.add_conditional_edges("tools", self._route_after_tools, {"plan": "plan", "compose": "compose"})
        graph.add_edge("profile", END)
        graph.add_edge("compose", END)
        graph.add_edge("clarify", END)
        return graph.compile()

    def answer(self, message: str, session_id: str) -> dict:
        started = time.perf_counter()
        try:
            result = self.graph.invoke(
                {"message": message, "session_id": session_id, "tool_results": [], "tool_rounds": 0}
            )
            reply = result.get("final_answer") or self._deterministic_answer(result.get("tool_results", []))
            route = f"merchant_{result.get('route', 'answer')}"
            citations = result.get("citations", [])
            tool_calls = result.get("tool_results", [])
        except Exception as exc:  # noqa: BLE001
            logger.exception("merchant agent failed")
            reply = "商家助手暂时不可用，请稍后重试。"
            route = "merchant_fallback"
            citations = []
            tool_calls = []
        return {
            "reply": reply,
            "route": route,
            "intent": None,
            "confidence": None,
            "sources": citations,
            "tool_calls": tool_calls,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    def _load_context(self, state: MerchantState) -> dict:
        return {"history": memory.load_history(state.get("session_id", ""), limit=10)}

    def _plan(self, state: MerchantState) -> dict:
        if state.get("tool_rounds", 0) >= 3:
            return {"route": "compose", "plan": {"action": "answer", "reason": "工具轮数上限"}}
        message = state.get("message", "")
        history = state.get("history", [])
        tool_results = state.get("tool_results", [])
        history_text = "\n".join(
            f"{item.get('role')}: {item.get('content')}" for item in history[-6:]
        )
        tool_lines = []
        for item in tool_results[-6:]:
            line = f"- {item.get('tool')} ok={item.get('ok')}: {item.get('summary')}"
            if item.get("ok") and item.get("data") is not None:
                line += "\n  数据: " + json.dumps(item["data"], ensure_ascii=False)[:600]
            tool_lines.append(line)
        tool_text = "\n".join(tool_lines)
        prompt = (
            f"商家消息：{message}\n"
            f"最近会话：\n{history_text or '（无）'}\n"
            f"已执行工具：\n{tool_text or '（无）'}"
        )
        try:
            plan = self.llm.chat_json(PLANNER_SYSTEM.format(tools=TOOL_SPECS), prompt, max_tokens=500)
        except Exception as exc:  # noqa: BLE001
            logger.warning("merchant planner failed: %s", exc)
            plan = self._fallback_plan(message)
        plan = self._validate_plan(plan, message)
        if plan.get("action") == "answer" and not state.get("tool_results"):
            fallback = self._fallback_plan(message)
            if fallback.get("action") != "answer":
                plan = fallback
        return {"plan": plan, "route": plan["action"]}

    def _tools(self, state: MerchantState) -> dict:
        calls = (state.get("plan") or {}).get("tools") or []
        results = list(state.get("tool_results", []))
        for call in calls[:3]:
            name = call.get("name")
            args = call.get("args") or {}
            if not isinstance(args, dict):
                args = {}
            results.append(self.tools.execute(name, args))
        return {
            "tool_results": results,
            "tool_rounds": state.get("tool_rounds", 0) + 1,
            "route": "tools",
        }

    def _profile(self, state: MerchantState) -> dict:
        plan = state.get("plan") or {}
        identifier = str(plan.get("identifier") or state.get("message") or "")
        result = self.tools.execute("customer_profile", {"identifier": identifier})
        if not result.get("ok"):
            return {
                "final_answer": result.get("error") or "没有找到该客户，请提供客户 ID、脱敏手机号或姓名。",
                "citations": [],
                "route": "profile",
                "tool_results": [result],
            }
        data = result["data"]
        prompt = "客户结构化数据：\n" + json.dumps(data, ensure_ascii=False, indent=2)[:2000]
        try:
            summary = self.llm.chat_text(PROFILE_SYSTEM, prompt, max_tokens=300)
        except Exception as exc:  # noqa: BLE001
            logger.warning("profile LLM failed: %s", exc)
            summary = self._profile_fallback(data)
        customer = data["customer"]
        citations = [
            {
                "type": "customer_profile",
                "customer_id": customer["id"],
                "name": customer["name"],
                "phone_masked": customer["phone_masked"],
            }
        ]
        return {
            "final_answer": summary,
            "citations": citations,
            "route": "profile",
            "tool_results": [result],
        }

    def _compose(self, state: MerchantState) -> dict:
        message = state.get("message", "")
        history = state.get("history", [])
        tool_results = state.get("tool_results", [])
        if not tool_results:
            plan = state.get("plan", {})
            if plan.get("reply"):
                return {"final_answer": plan["reply"], "citations": [], "route": "answer"}
        tool_lines = []
        for item in tool_results[-6:]:
            line = f"- {item.get('tool')}: {item.get('summary')}"
            if item.get("ok") and item.get("data") is not None:
                line += "\n  数据: " + json.dumps(item["data"], ensure_ascii=False)[:1200]
            tool_lines.append(line)
        tool_text = "\n".join(tool_lines)
        history_text = "\n".join(
            f"{item.get('role')}: {item.get('content')}" for item in history[-6:]
        )
        prompt = (
            f"商家消息：{message}\n"
            f"最近会话：\n{history_text or '（无）'}\n"
            f"工具结果：\n{tool_text or '（无）'}"
        )
        try:
            answer = self.llm.chat_text(COMPOSE_SYSTEM, prompt, max_tokens=350)
        except Exception as exc:  # noqa: BLE001
            logger.warning("merchant compose LLM failed: %s", exc)
            answer = self._deterministic_answer(tool_results)
        citations = []
        for item in tool_results:
            if item.get("tool") == "customer_profile" and item.get("ok"):
                customer = (item.get("data") or {}).get("customer") or {}
                citations = [
                    {
                        "type": "customer_profile",
                        "customer_id": customer.get("id"),
                        "name": customer.get("name"),
                        "phone_masked": customer.get("phone_masked"),
                    }
                ]
                break
        return {"final_answer": answer, "citations": citations, "route": "answer"}

    def _clarify(self, state: MerchantState) -> dict:
        reply = str((state.get("plan") or {}).get("reply") or "请补充客户 ID、脱敏手机号或姓名，我帮您查询。")
        return {"final_answer": reply, "citations": [], "route": "clarify"}

    def _route_after_plan(self, state: MerchantState) -> str:
        action = (state.get("plan") or {}).get("action", "answer")
        if action == "tools":
            return "tools"
        if action == "profile":
            return "profile"
        if action == "clarify":
            return "clarify"
        return "compose"

    def _route_after_tools(self, state: MerchantState) -> str:
        return "plan" if state.get("tool_rounds", 0) < 3 else "compose"

    def _validate_plan(self, plan: Any, message: str) -> dict:
        if not isinstance(plan, dict):
            return self._fallback_plan(message)
        action = str(plan.get("action") or "answer")
        if action not in {"tools", "profile", "answer", "clarify"}:
            action = "answer"
        plan["action"] = action
        if action == "tools":
            calls = plan.get("tools") or []
            valid = []
            for item in calls:
                if isinstance(item, dict) and item.get("name") in {
                    "inventory_overview",
                    "low_stock",
                    "category_inventory",
                    "customer_profile",
                    "sales_summary",
                    "product_detail",
                }:
                    valid.append({"name": item["name"], "args": item.get("args") or {}})
            plan["tools"] = valid
            if not valid:
                plan["action"] = "answer"
        if action == "profile" and not plan.get("identifier"):
            plan["identifier"] = message
        return plan

    def _fallback_plan(self, message: str) -> dict:
        text = message
        if "画像" in text or "客户" in text or "会员" in text:
            return {"action": "profile", "identifier": text, "reason": "规则兜底：客户画像"}
        if "低库存" in text or "补货" in text:
            tools = [{"name": "low_stock", "args": {}}]
            if "女装" in text:
                tools.append({"name": "category_inventory", "args": {"category": "女装"}})
            return {"action": "tools", "tools": tools, "reason": "规则兜底：低库存"}
        if any(keyword in text for keyword in ("销售", "GMV", "gmv", "卖得", "营业额")):
            return {"action": "tools", "tools": [{"name": "sales_summary", "args": {"days": 7}}], "reason": "规则兜底：销售"}
        if "库存" in text:
            for category in ("女装", "男装", "鞋靴", "箱包", "配饰"):
                if category in text:
                    return {
                        "action": "tools",
                        "tools": [{"name": "category_inventory", "args": {"category": category}}],
                        "reason": "规则兜底：品类库存",
                    }
            return {"action": "tools", "tools": [{"name": "inventory_overview", "args": {}}], "reason": "规则兜底：库存总览"}
        if any(keyword in text for keyword in ("详情", "SKU", "sku")):
            return {"action": "tools", "tools": [{"name": "product_detail", "args": {"name": text}}], "reason": "规则兜底：商品详情"}
        return {"action": "answer", "reason": "规则兜底：默认回答"}

    def _profile_fallback(self, data: dict) -> str:
        customer = data["customer"]
        categories = "、".join(item["category"] for item in data.get("preferred_categories", [])) or "暂无"
        return (
            f"客户 {customer['name']}（{customer['phone_masked']}），会员等级 {customer['member_level']}；"
            f"累计 {data['order_count']} 单、有效消费 ¥{data['total_spend']}，"
            f"偏好品类：{categories}；最近订单：{data.get('last_order_at') or '无'}。"
        )

    def _deterministic_answer(self, tool_results: list[dict]) -> str:
        for item in tool_results:
            if not item.get("ok"):
                continue
            data = item.get("data")
            if item.get("tool") == "inventory_overview":
                return (
                    f"当前 {data['sku_count']} 个 SKU，总库存 {data['total_stock']}；"
                    f"低库存记录 {data['low_stock_records']} 条，缺货 SKU {data['out_of_stock_skus']} 个，"
                    f"覆盖 {data['warehouse_count']} 个仓库。"
                )
            if item.get("tool") == "low_stock":
                rows = data[:5]
                text = "；".join(
                    f"{row['name']}（{row['warehouse']}）库存 {row['stock']}/安全 {row['safety_stock']}，缺 {row['gap']}"
                    for row in rows
                )
                return f"补货优先级：{text}。"
            if item.get("tool") == "category_inventory":
                rows = data[:5]
                text = "；".join(f"{row['name']}（{row['sku']}）库存 {row['total_stock']}" for row in rows)
                return f"该品类库存：{text}。"
            if item.get("tool") == "sales_summary":
                top = "、".join(item["category"] for item in data.get("top_categories", [])) or "暂无"
                return (
                    f"近 {data['days']} 天 {data['order_count']} 单，有效 GMV ¥{data['gmv']}，"
                    f"客单价 ¥{data['avg_order_value']}，热销品类：{top}。"
                )
            if item.get("tool") == "product_detail":
                warehouses = "；".join(
                    f"{row['warehouse']} {row['stock']}" for row in data.get("warehouses", [])
                )
                return f"{data['name']}（{data['sku']}）售价 ¥{data['price']}；分仓库存：{warehouses}。"
            if item.get("tool") == "customer_profile":
                return self._profile_fallback(data)
        return "我暂时没有查到足够数据，请换一个筛选条件，或补充客户/品类信息。"

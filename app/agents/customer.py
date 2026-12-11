"""顾客端 LangGraph Agent：规划 → 工具/政策/追问/转人工 → 汇总。"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from ..faq import FAQEngine
from ..llm import DeepSeekClient
from .. import memory
from .tools import ORDER_RE, POLICY_CATEGORIES, TOOL_SPECS, ToolExecutor

logger = logging.getLogger(__name__)

PLANNER_SYSTEM = """你是电商客服任务规划器。你可以决定直接回答、查知识库、调用工具、追问信息或转人工。
{tools}
规则：
1. 需要订单、物流、商品库存等实时数据 → action=tools，给出工具名与参数；订单号必须来自用户或历史，不要编造。
2. 发货、物流、退换、退款、优惠、发票、账号等政策问题 → action=policy，并给出 topic。
3. 用户明确要求人工、投诉、强烈不满 → action=handoff。
4. 缺少订单号等必要信息 → action=clarify，reply 要求用户补充。
5. 其他 → action=answer。
最多 3 轮工具；已有工具结果足够时不要再调用。
只输出 JSON：
{{"action":"tools|policy|answer|handoff|clarify","tools":[{{"name":"query_order","args":{{"order_no":"SO2026000001"}}}}],"topic":"","reply":"","reason":""}}"""

COMPOSE_SYSTEM = """你是电商客服助手。根据工具结果与政策引用回答用户，1-3 句中文。
称呼用“您”；语气亲切俏皮，可偶尔用“宝宝”或“哟～”，一句即可，不要每句都加，不要油腻；
先回应客户的问题再给做法；只使用给定事实，不编造订单、物流或政策；没有数据就说没查到，建议核对订单号或转人工。"""

POLICY_SYSTEM = """你是售后政策专员。称呼用“您”；先用一句俏皮、亲切的话安抚客户（如“不好意思宝宝，先别着急哟～”），
再根据知识库给出明确做法，2-3 句中文。只使用知识库事实，不编造；亲切但不油腻，不要每句都叫宝宝或堆叠感叹号。"""

AFTER_SALES_HINTS = (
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
    "换货",
    "退货",
    "退款",
    "质量问题",
    "坏了",
    "发错",
    "少发",
    "漏发",
)


class CustomerState(TypedDict, total=False):
    message: str
    history: list[dict]
    session_id: str
    customer_id: int | None
    plan: dict
    route: str
    tool_results: list[dict]
    tool_rounds: int
    final_answer: str
    citations: list[dict]


class CustomerAgent:
    def __init__(self, faq_engine: FAQEngine):
        self.faq_engine = faq_engine
        self.tools = ToolExecutor(faq_engine)
        self.llm = DeepSeekClient()
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(CustomerState)
        graph.add_node("load_context", self._load_context)
        graph.add_node("plan", self._plan)
        graph.add_node("tools", self._tools)
        graph.add_node("policy", self._policy)
        graph.add_node("compose", self._compose)
        graph.add_node("handoff", self._handoff)
        graph.add_node("clarify", self._clarify)

        graph.add_edge(START, "load_context")
        graph.add_edge("load_context", "plan")
        graph.add_conditional_edges(
            "plan",
            self._route_after_plan,
            {
                "tools": "tools",
                "policy": "policy",
                "compose": "compose",
                "handoff": "handoff",
                "clarify": "clarify",
            },
        )
        graph.add_conditional_edges(
            "tools",
            self._route_after_tools,
            {"plan": "plan", "compose": "compose"},
        )
        graph.add_edge("policy", END)
        graph.add_edge("compose", END)
        graph.add_edge("handoff", END)
        graph.add_edge("clarify", END)
        return graph.compile()

    def answer(self, message: str, session_id: str, customer_id: int | None = None) -> dict:
        started = time.perf_counter()
        try:
            result = self.graph.invoke(
                {
                    "message": message,
                    "session_id": session_id,
                    "customer_id": customer_id,
                    "tool_results": [],
                    "tool_rounds": 0,
                }
            )
            reply = result.get("final_answer") or self._deterministic_answer(result.get("tool_results", []))
            route = f"agent_{result.get('route', 'answer')}"
            citations = result.get("citations", [])
            tool_calls = result.get("tool_results", [])
        except Exception as exc:  # noqa: BLE001
            logger.exception("customer agent failed")
            fallback = self.faq_engine.answer(message)
            reply = fallback["reply"]
            route = "agent_fallback"
            citations = fallback.get("sources", [])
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

    # ---------- nodes ----------

    def _load_context(self, state: CustomerState) -> dict:
        return {"history": memory.load_history(state.get("session_id", ""), limit=10)}

    def _plan(self, state: CustomerState) -> dict:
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
            f"用户消息：{message}\n"
            f"最近会话：\n{history_text or '（无）'}\n"
            f"已执行工具：\n{tool_text or '（无）'}\n"
            f"客户ID：{state.get('customer_id')}"
        )
        try:
            plan = self.llm.chat_json(PLANNER_SYSTEM.format(tools=TOOL_SPECS), prompt, max_tokens=500)
        except Exception as exc:  # noqa: BLE001
            logger.warning("planner LLM failed: %s", exc)
            plan = self._fallback_plan(message, history)
        plan = self._validate_plan(plan, message)
        if any(keyword in message for keyword in ("小了", "大了", "不合适", "不合身", "穿不下", "挤脚", "夹脚", "偏小", "偏大", "不合脚", "穿不上", "尺码不对", "换货")) and plan.get("action") != "handoff":
            plan = {
                "action": "policy",
                "topic": "尺码不合适 换货 " + message,
                "reason": "尺码/换货兜底",
            }
        if (
            plan.get("action") == "answer"
            and not state.get("tool_results")
            and any(keyword in message for keyword in ("推荐", "库存", "有没有", "有货", "价格", "多少钱"))
        ):
            query = self._product_query(message)
            plan = {
                "action": "tools",
                "tools": [{"name": "search_product", "args": {"keyword": query}}],
                "reason": "商品查询兜底",
            }
        return {"plan": plan, "route": plan["action"]}

    def _tools(self, state: CustomerState) -> dict:
        plan = state.get("plan", {})
        session_id = state.get("session_id", "")
        calls = plan.get("tools") or []
        results = list(state.get("tool_results", []))
        for call in calls[:3]:
            name = call.get("name")
            args = call.get("args") or {}
            if not isinstance(args, dict):
                args = {}
            results.append(self.tools.execute(name, args, session_id))
        return {
            "tool_results": results,
            "tool_rounds": state.get("tool_rounds", 0) + 1,
            "route": "tools",
        }

    def _policy(self, state: CustomerState) -> dict:
        plan = state.get("plan", {})
        message = state.get("message", "")
        topic = str(plan.get("topic") or message).strip()
        results = self.faq_engine.search(topic, top_k=5)
        after_sales = any(keyword in message for keyword in AFTER_SALES_HINTS)
        curated = [item for item in results if item.get("source") == "curated"]
        if after_sales:
            after_sales_curated = [
                item for item in curated if item.get("category") in {"退换货", "退款"}
            ]
            if after_sales_curated:
                curated = after_sales_curated
        policy = curated[:3] if curated else [item for item in results if item.get("category") in POLICY_CATEGORIES]
        if not policy:
            policy = results
        citations = [
            {
                "question": item["question"],
                "category": item["category"],
                "score": round(item["score"], 4),
                "source": item["source"],
            }
            for item in policy[:3]
        ]
        if not policy:
            return {
                "final_answer": "知识库里暂时没有找到相关政策，建议您转人工客服进一步确认。",
                "citations": [],
                "route": "policy",
            }
        context = "\n".join(
            f"[{item['category']}] {item['question']}：{item['answer']}" for item in policy[:3]
        )
        prompt = f"用户问题：{message}\n知识库条目：\n{context}"
        try:
            answer = self.llm.chat_text(POLICY_SYSTEM, prompt, max_tokens=300)
        except Exception as exc:  # noqa: BLE001
            logger.warning("policy LLM failed: %s", exc)
            answer = policy[0]["answer"]
        empathy_markers = ("不好意思", "抱歉", "别着急", "费心", "理解", "宝宝", "哟")
        if after_sales and not any(marker in answer for marker in empathy_markers):
            answer = "不好意思宝宝，让您费心啦，先别着急哟～" + answer
        elif after_sales and "宝宝" not in answer and "哟" not in answer:
            answer = "宝宝，" + answer
        return {"final_answer": answer, "citations": citations, "route": "policy"}

    def _compose(self, state: CustomerState) -> dict:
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
            f"用户消息：{message}\n"
            f"最近会话：\n{history_text or '（无）'}\n"
            f"工具结果：\n{tool_text or '（无）'}"
        )
        try:
            answer = self.llm.chat_text(COMPOSE_SYSTEM, prompt, max_tokens=350)
        except Exception as exc:  # noqa: BLE001
            logger.warning("compose LLM failed: %s", exc)
            answer = self._deterministic_answer(tool_results)
        citations = []
        for item in tool_results:
            if item.get("tool") == "get_policy" and item.get("ok"):
                citations = [
                    {
                        "question": row.get("question"),
                        "category": row.get("category"),
                        "score": row.get("score"),
                        "source": row.get("source"),
                    }
                    for row in (item.get("data") or [])[:3]
                ]
                break
        return {"final_answer": answer, "citations": citations, "route": "answer"}

    def _handoff(self, state: CustomerState) -> dict:
        plan = state.get("plan", {})
        reason = str(plan.get("reply") or state.get("message") or "用户要求转人工")
        result = self.tools.execute("handoff", {"reason": reason}, state.get("session_id", ""))
        ticket = (result.get("data") or {}).get("ticket_id")
        reply = "已为您记录转人工请求，客服会尽快接入。"
        if ticket:
            reply += f"工单号：{ticket}。"
        return {"final_answer": reply, "citations": [], "route": "handoff", "tool_results": [result]}

    def _clarify(self, state: CustomerState) -> dict:
        plan = state.get("plan", {})
        reply = str(plan.get("reply") or "请补充订单号（形如 SO2026000001），我帮您查询。")
        return {"final_answer": reply, "citations": [], "route": "clarify"}

    # ---------- routing / fallbacks ----------

    def _route_after_plan(self, state: CustomerState) -> str:
        action = (state.get("plan") or {}).get("action", "answer")
        if action == "tools":
            return "tools"
        if action == "policy":
            return "policy"
        if action == "handoff":
            return "handoff"
        if action == "clarify":
            return "clarify"
        return "compose"

    def _route_after_tools(self, state: CustomerState) -> str:
        return "plan" if state.get("tool_rounds", 0) < 3 else "compose"

    def _validate_plan(self, plan: Any, message: str) -> dict:
        if not isinstance(plan, dict):
            return self._fallback_plan(message, [])
        action = str(plan.get("action") or "answer")
        if action not in {"tools", "policy", "answer", "handoff", "clarify"}:
            action = "answer"
        plan["action"] = action
        if action == "tools":
            tools = plan.get("tools") or []
            valid = []
            for item in tools:
                if isinstance(item, dict) and item.get("name") in {
                    "query_order",
                    "query_logistics",
                    "search_product",
                    "get_policy",
                    "handoff",
                }:
                    valid.append({"name": item["name"], "args": item.get("args") or {}})
            plan["tools"] = valid
            if not valid:
                plan["action"] = "answer"
        if action == "policy" and not plan.get("topic"):
            plan["topic"] = message
        return plan

    def _product_query(self, message: str) -> str:
        cleaned = message
        for token in (
            "推荐",
            "一个",
            "一款",
            "一双",
            "的",
            "吗",
            "呢",
            "还有",
            "库存",
            "有没有",
            "有货",
            "请问",
            "帮我",
            "用",
            "想买",
            "买",
            "件",
            "款",
        ):
            cleaned = cleaned.replace(token, "")
        return cleaned.strip() or message

    def _fallback_plan(self, message: str, history: list[dict]) -> dict:
        recent = " ".join(item.get("content", "") for item in history[-4:])
        text = f"{recent} {message}"
        order_match = ORDER_RE.search(text)
        if order_match:
            order_no = order_match.group()
            tools = [{"name": "query_order", "args": {"order_no": order_no}}]
            if any(keyword in message for keyword in ("物流", "到哪", "快递", "到货")):
                tools.append({"name": "query_logistics", "args": {"order_no": order_no}})
            return {"action": "tools", "tools": tools, "reason": "规则兜底：订单号"}
        if any(keyword in message for keyword in ("退货", "退款", "换货", "运费", "政策", "保修")):
            return {"action": "policy", "topic": message, "reason": "规则兜底：政策"}
        if "订单" in message:
            return {
                "action": "clarify",
                "reply": "请提供订单号（形如 SO2026000001），我帮您查询。",
                "reason": "规则兜底：缺少订单号",
            }
        if any(keyword in message for keyword in ("人工", "投诉", "差评")):
            return {"action": "handoff", "reason": "规则兜底：转人工"}
        return {"action": "answer", "reason": "规则兜底：默认回答"}

    def _deterministic_answer(self, tool_results: list[dict]) -> str:
        for item in tool_results:
            if not item.get("ok"):
                continue
            data = item.get("data")
            if item.get("tool") == "query_order" and isinstance(data, dict):
                return (
                    f"订单 {data['order_no']} 当前状态：{data['status']}，"
                    f"金额 ¥{data['total_amount']}，共 {len(data.get('items', []))} 件商品。"
                )
            if item.get("tool") == "query_logistics" and isinstance(data, dict):
                if not data.get("tracking_no"):
                    return f"订单 {data['order_no']} 当前状态：{data['status']}，{data['eta']}。"
                return (
                    f"物流：{data['carrier']}，单号 {data['tracking_no']}，"
                    f"状态 {data['status']}，预计 {data['eta']} 到达。"
                )
            if item.get("tool") == "search_product" and data:
                top = data[:3]
                text = "；".join(f"{row['name']} ¥{row['price']}（库存 {row['stock']}）" for row in top)
                return f"找到这些商品：{text}。"
            if item.get("tool") == "get_policy" and data:
                return str(data[0].get("answer") or "")
        return "我暂时没有查到足够信息。请提供订单号，或转人工客服进一步处理。"

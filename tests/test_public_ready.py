"""单容器/公网部署就绪自检：SQLite + 内存记忆 + 并发 Qdrant + 限流 + 核心接口。"""

from __future__ import annotations

import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="shop_public_check_") as tmpdir:
        db_file = Path(tmpdir) / "shop.db"
        os.environ["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
        os.environ["REDIS_URL"] = "memory"
        os.environ["RATE_LIMIT_PER_MINUTE"] = "3"
        os.environ["DEEPSEEK_API_KEY"] = ""  # 不消耗外部额度，验证本地与兜底链路

        from fastapi.testclient import TestClient

        from app import main as app_main
        from app import memory
        from app.agents.merchant_tools import MerchantToolExecutor
        from app.agents.tools import ToolExecutor

        with TestClient(app_main.app) as client:
            # 1. 健康检查（SQLite + 内存记忆 + Qdrant + ONNX 全绿）
            health = client.get("/health")
            assert health.status_code == 200, f"health failed: {health.status_code} {health.text}"
            body = health.json()
            assert all(v == "ok" for v in body.values()), f"unexpected health: {body}"

            # 2. 网页入口与静态资源
            assert client.get("/").status_code == 200
            assert client.get("/static/app.js").status_code == 200
            assert client.get("/static/styles.css").status_code == 200

            # 3. 顾客端 FAQ 与 SQLite 订单/物流工具
            r_faq = client.post(
                "/api/chat/customer",
                json={"message": "什么时候发货"},
                headers={"X-Forwarded-For": "10.0.0.1"},
            )
            assert r_faq.status_code == 200, r_faq.text
            assert r_faq.json()["route"] == "faq"

            r_order = client.post(
                "/api/chat/customer",
                json={"message": "帮我查订单 SO2026000141 到哪了"},
                headers={"X-Forwarded-For": "10.0.0.2"},
            )
            assert r_order.status_code == 200, r_order.text
            assert "SO2026000141" in r_order.json()["reply"]

            # 4. 商家端总览 & SQLite 聚合/日期查询
            ov = client.get("/api/merchant/overview")
            assert ov.status_code == 200 and ov.json()["ok"]
            assert ov.json()["data"]["sku_count"] == 40
            sales = MerchantToolExecutor().execute("sales_summary", {"days": 30})
            assert sales["ok"] and sales["data"]["order_count"] > 0

            # 5. 多线程并发 Qdrant 检索与健康检查（验证线程锁无冲突）
            def _probe(i: int) -> int:
                res = client.get("/api/faq/search", params={"q": f"退换货运费{i}", "top_k": 3})
                return res.status_code

            with ThreadPoolExecutor(max_workers=8) as pool:
                codes = list(pool.map(_probe, range(12)))
            assert all(code == 200 for code in codes), f"concurrent search failed: {codes}"

            # 6. 内存会话多轮记忆
            sid = "test-mem-session"
            memory.append_message(sid, "user", "订单 SO2026000141")
            memory.append_message(sid, "assistant", "正在为您查询")
            hist = memory.load_history(sid, limit=10)
            assert len(hist) == 2 and hist[0]["content"] == "订单 SO2026000141"

            # 7. IP 限流生效且不同 IP 隔离
            ip = "198.51.100.7"
            statuses = [
                client.post(
                    "/api/chat/customer",
                    json={"message": "你好"},
                    headers={"X-Forwarded-For": ip},
                ).status_code
                for _ in range(4)
            ]
            assert statuses == [200, 200, 200, 429], f"unexpected rate limit statuses: {statuses}"

            other_ip = client.post(
                "/api/chat/customer",
                json={"message": "你好"},
                headers={"X-Forwarded-For": "198.51.100.8"},
            )
            assert other_ip.status_code == 200

            # 8. 物流工具直测（SQLite + UTC 时间解析）
            logistics = ToolExecutor(app_main.faq_engine).execute(
                "query_logistics", {"order_no": "SO2026000141"}, sid
            )
            assert logistics["ok"] and logistics["data"]["order_no"] == "SO2026000141"

        # 显式释放 SQLite 连接以便 Windows 清理临时目录
        from app.db import engine

        engine.dispose()

    print("public-ready self-check passed")


if __name__ == "__main__":
    main()

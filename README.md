# 简易购物自动问答系统

《深度学习实践》大作业 · 进阶题 4 · 电商客服 FAQ 自动应答。

一个面向顾客与商家的电商客服问答系统：

- **顾客端**：寒暄秒回、常见 FAQ 检索、复杂问题由 LangGraph Agent 拆解并调用订单/物流/政策工具，必要时调用售后政策子 Agent。
- **商家端**：自然语言查询库存总览、低库存预警、品类库存、客户画像与销售概览。
- **深度学习**：中文意图分类（TF-IDF / TextCNN / BERT-base / rbt3 对比），rbt3 量化部署；FAQ 语义检索（BGE-small + Qdrant）。
- **工程**：FastAPI + LangGraph + PostgreSQL + Qdrant + Redis；Windows 本机原生服务。

本仓库只包含可运行代码、数据、实验脚本和技术文档；课程报告、演示视频、开发日志不在仓库中。

## 快速启动（Windows 本机原生服务）

前置：Windows 11、PostgreSQL 16、Redis、Python 3.13。详细安装见 [环境指南](docs/06-环境搭建与运行指南.md)。

```powershell
git clone https://github.com/ababysy/shopping-faq-agent.git
cd shopping-faq-agent
py -3.13 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python scripts\download_models.py
copy .env.example .env          # 填入 DEEPSEEK_API_KEY
```

首次运行前创建数据库（已存在则跳过）：

```powershell
psql -U postgres -c "CREATE USER shop WITH PASSWORD 'shop_dev_password';"
psql -U postgres -c "CREATE DATABASE shop_assistant OWNER shop;"
```

Redis 默认读取 `E:\Redis`，其他位置设置 `REDIS_HOME`。启动：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_dev.ps1
```

打开 `http://localhost:8000`；健康检查 `http://localhost:8000/health` 应五项全绿（`app/postgres/qdrant/redis/models`）。

> Qdrant 使用客户端本地模式（`data/qdrant_local`），不需要单独启动服务端。

## 模型与数据

两个 ONNX INT8 部署模型作为 Release 资产提供，按 4MB 分片；下载脚本会自动合并并校验 SHA-256：

```powershell
python scripts/download_models.py
```

模型说明与校验值见 [models/README.md](models/README.md)。不下载模型时，应用无法加载意图分类与向量检索。

数据来源：

- 意图分类：ModelScope `baseAi/BERT-Customer-Service-Intent-Classification-Dataset`（Apache-2.0）
- 客服语料：ModelScope `modelscope_mp_677764216/E_commerce_Customer_Service`（Apache-2.0）
- 预训练：`dienstag/rbt3`、`dienstag/chinese-roberta-wwm-ext`、`BAAI/bge-small-zh-v1.5`
- 业务数据：本项目脚本生成的合成数据，不含真实用户隐私

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/chat/customer` | 顾客端问答（规则 + FAQ + Agent） |
| POST | `/api/chat/customer/stream` | 顾客端 SSE 流式 |
| POST | `/api/chat/merchant` | 商家端问答（库存/画像/销售） |
| POST | `/api/chat/merchant/stream` | 商家端 SSE 流式 |
| GET | `/api/faq/search?q=发货` | FAQ 检索 |
| GET | `/api/merchant/overview` | 商家库存指标 |
| GET | `/health` | 五项健康检查 |

## 项目结构

```text
app/        FastAPI、LangGraph Agent、FAQ 引擎、RAG、静态前端
ml/         数据下载、预处理、训练、评估、ONNX 导出
data/       raw（git 忽略）/ processed / seed
models/     ONNX 下载说明、tokenizer；模型文件见 Release
scripts/    模型下载、种子数据、冒烟测试、评估
tests/      最小测试
docs/       架构、数据、UI、实验、环境文档
```

## 技术文档

| 文档 | 内容 |
|---|---|
| [系统架构](docs/01-系统架构与技术选型.md) | 总体架构、LangGraph 设计、技术选型 |
| [数据与知识库](docs/02-数据与知识库规范.md) | 数据集、预处理、表结构、向量集合 |
| [UI 设计](docs/03-UI设计规范.md) | 黑白圆润风格的令牌、布局、组件 |
| [实验规范](docs/05-深度学习实验规范.md) | 模型、超参、指标、对比/消融、ONNX |
| [环境指南](docs/06-环境搭建与运行指南.md) | 本机服务、模型与训练命令 |

## 复现训练

训练依赖与运行时分开：`requirements.txt` 用于应用，`requirements-train.txt` 用于训练。数据准备、训练与 ONNX 导出命令见 [ml/README.md](ml/README.md) 和 [实验规范](docs/05-深度学习实验规范.md)。

## 界面

### 顾客端

![顾客端：订单与物流查询](docs/assets/ui/customer-order-1440.png)

### 商家端

![商家端：库存总览与工具轨迹](docs/assets/ui/merchant-stock-1440.png)

## 说明

代码自主实现；引用的第三方代码、模型、数据集在技术文档与代码注释中注明来源。业务数据为合成数据。

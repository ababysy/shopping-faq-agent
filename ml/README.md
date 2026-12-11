# D2 训练与评估（2026-12-10 完成）

## 数据

- 意图分类：ModelScope `baseAi/BERT-Customer-Service-Intent-Classification-Dataset`（Apache-2.0）
  - 原始 train 1500、eval 338；eval 去重后 272。
  - train 与 test 有 240 条重复文本，**从 train 移除**，保留独立 test。
  - 最终：train 1134 / dev 126 / test 272，6 类均衡（train 每类 189）。
- 真实客服单轮语料：`modelscope_mp_677764216/E_commerce_Customer_Service`，dev 7.2MB / test 1.5MB（D3 FAQ 挖掘用）。

## 复现命令

```powershell
# 数据
python ml/download_data.py
python ml/prepare_dataset.py

# 预训练模型（rbt3 / BERT-base）
python ml/download_models.py --model dienstag/rbt3
python ml/download_models.py --model dienstag/chinese-roberta-wwm-ext

# 训练
python ml/train_baseline.py
python ml/train_textcnn.py
python ml/train_bert.py --model-path model_cache/modelscope/dienstag_rbt3 --name rbt3-lr2e5 --epochs 8 --lr 2e-5 --max-len 64 --batch-size 16
python ml/train_bert.py --model-path model_cache/modelscope/dienstag_chinese-roberta-wwm-ext --name roberta-wwm-ext --epochs 4 --lr 2e-5 --max-len 64 --batch-size 16

# 汇总
python ml/summarize.py
```

## 测试集结果（n=272，seed=42）

| 模型 | Accuracy | Macro-F1 | CPU p50 | 体积 |
|---|---|---|---|---|
| TF-IDF + LR | 0.9559 | 0.9568 | 0.28ms | 0.20MB |
| BERT-base（roberta-wwm-ext） | 0.9559 | 0.9561 | 7.58ms | 390MB |
| rbt3（lr=2e-5） | 0.9522 | 0.9532 | 2.92ms | 147MB |
| rbt3（lr=3e-5） | 0.9485 | 0.9498 | 2.73ms | 147MB |
| TextCNN | 0.9154 | 0.9153 | 0.59ms | 1.20MB |

## 产物

每个 run 目录：`config.json`、`metrics.json`、`classification_report.txt`、`predictions.csv`、`confusion_matrix.png`、`training_curves.png`、`efficiency.json`。

汇总：`ml/runs/summary.json`、`model_comparison.png`、`accuracy_latency.png`。

## 结论

- 该数据集模板化程度较高，TF-IDF 已很强；BERT-base 未显著超过它。
- rbt3 以约 1/3 的体积达到 0.952，CPU 延迟 2.92ms，是部署候选。
- TextCNN 在 1.2MB 下达到 0.915，适合作为轻量备选。
- 部署选择：**rbt3-lr2e5 → ONNX INT8**（D3 导出并验证精度/延迟）。

## 数据扩充（A+B+D，2026-12-10）

### A. 真实语料标注

- 19,525 条真实对话 → 过滤/去重 12,974 候选 → 抽 4,000 条。
- DeepSeek 两轮独立标注：一致 3,783（94.6%），高置信保留 2,816（70.4%）。
- 人工抽检 100 条：99 条一致（99%）；明细 `data/processed/real_label_audit.csv`。
- 保留分布：商品 1,632、配送 783、退款 327、转人工 61、账号 9、团购 4。
- 真实测试集：分层留 300 条（商品 174、配送 83、退款 35、转人工 7、账号 1、团购 0）。

### B. 同义改写

- 1,134 条训练问题 ×2 → 生成 2,160 条，标签保持，过滤重复/过相似。
- 仅训练集，不碰 dev/test。

### D. FAQ 挖掘与清洗

- 19,525 条对话 → 6,796 候选 → 选 800 条 → LLM 清洗保留 **299 条**。
- 类别：发货 111、物流 86、优惠 65、尺码 19、退换 10、发票 2、退款 2、账号 1、其他 3。
- 与自建 41 条 FAQ 合并后供 D3 入库。

### 扩充训练结果

训练集 5,810（原始 1,134 + 真实 2,516 + 改写 2,160），启用 class weights；模板测试集 272 不变，真实测试集 300 独立。

| 模型 | 模板 Acc | 模板 Macro-F1 | 真实 Acc | 真实 Macro-F1 |
|---|---|---|---|---|
| TF-IDF expanded | 0.9522 | 0.9535 | 0.8700 | 0.6159 |
| TextCNN expanded | 0.9338 | 0.9348 | 0.7867 | 0.4244 |
| rbt3 expanded | 0.9485 | 0.9490 | 0.8667 | 0.5490 |
| BERT-base expanded | 0.9485 | 0.9494 | **0.8967** | 0.6464 |

说明：真实测试集长尾严重（团购 0、账号 1、转人工 7），Macro-F1 不稳定；主对比看模板测试集，真实测试集看 Accuracy 与每类 support。部署候选改为 **rbt3-expanded → ONNX INT8**。

### 扩充命令

```powershell
python ml/sample_real_queries.py --limit 4000
python ml/label_real_queries.py --workers 8
python ml/augment_paraphrase.py --workers 8
python ml/mine_faq.py --limit 800
python ml/clean_faq.py --workers 8
python ml/make_audit.py --n 100
python ml/merge_expanded.py
powershell -ExecutionPolicy Bypass -File ml\run_expanded.ps1
```

## ONNX 部署模型（D3）

```powershell
python ml/export_onnx.py --run-dir ml/runs/20261210-223850-rbt3-expanded
python ml/eval_onnx_intent.py
```

| 模型 | 模板 Acc / F1 | 真实 Acc / F1 | CPU p50 | 体积 |
|---|---|---|---|---|
| rbt3 ONNX FP32 | 0.9485 / 0.9490 | 0.8667 / 0.5490 | 4.79ms | 147MB 外部权重 |
| rbt3 ONNX INT8 | 0.9449 / 0.9461 | 0.8500 / 0.4991 | 2.65ms | **36.82MB** |
| BGE-small ONNX INT8 | — | — | — | **23MB** |

- INT8 量化前需删除 ONNX 图里的中间 `value_info`，否则 shape inference 报 768 vs 6 冲突。
- BGE INT8 与 FP32 向量余弦 0.96–0.97；FAQ 检索 Recall@1=0.95、Recall@3=1.00、MRR=0.975。
- 端到端验收脚本：`python scripts/smoke_faq.py`（20/20）。

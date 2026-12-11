# 部署模型

两个 ONNX INT8 模型体积较大，作为 GitHub Release 资产按 4MB 分片提供，不直接进入 git 历史：

| 文件 | 大小 | 分片 | SHA-256 |
|---|---|---|---|
| `intent_rbt3_int8.onnx` | 38,609,306 B | 10 | `eebe5e02667e896c18034d6b32aa0b39340cb4873bf12077eeb8c8a47e2c2b11` |
| `bge-small-zh-int8.onnx` | 23,810,709 B | 6 | `0b2f5bc6b864c54500862cb838541d10a43686b2dca01da73bb2246111e94232` |

下载并自动合并：

```powershell
python scripts/download_models.py
```

或从 [Releases](https://github.com/ababysy/shopping-faq-agent/releases/tag/v1.0.0) 手动下载
`*.onnx.part00` 至 `*.onnx.partNN`，按序号拼接后重命名；推荐使用脚本，脚本会校验总大小与 SHA-256。

应用默认读取：

- `models/intent_rbt3_int8.onnx`
- `models/bge-small-zh-int8.onnx`
- `models/intent_tokenizer/`
- `models/bge_tokenizer/`

tokenizer 文件已在仓库中。模型来源与训练过程见 `docs/05-深度学习实验规范.md` 与报告。

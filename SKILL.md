---
name: ascend-operator-efficiency-analysis
description: 分析昇腾大模型 Prefill 和 Decode 整网热点、单算子实验、MBU、Cube MFU、通信带宽和跨 Rank 等待。适用于 msprof 的 kernel_details、Token 或 Batch 扫描、MegaMoe、GBSA、GDN、GMM 和多卡算子校准。
---

# 昇腾热点算子效率核算
V2.0。先读 [离线工作流与硬件校准](references/v2.md)。识别实际模型、阶段、分组及有效行。Decode 看 [Decode 案例](references/qwen-decode.md)，Prefill 与 MegaMoe 看 [Prefill 公式](references/qwen-prefill.md)。按实际数据选适配器，缺少证据保留未知。所有示例峰值均需替换。

## 快速验证
在本目录用 Python 3.10+ 执行。示例不需要 NPU，默认只用标准库。

```bash
python scripts/validate_cases.py
python scripts/test_v2.py
python scripts/calculate.py --input assets/prefill-demo.json --json-out out/p.json --csv-out out/p.csv
python scripts/report.py out/p.json out/report
```

按 references/v2.md 标注完整 forward 后用 scripts/profile_ops.py 统计 TopN、流水提示和跨卡时差。报告需区分算法 IO、内部 GM、物理 HBM 及单向通信。自动导出以原始核算 JSON 为准。

## 先选工作模式
- **只读离线**：从用户的profiling、代码和实验记录确认契约，逐项数bytes/FLOPs并计算，不因缺少远端工具而停止可完成的核算。
- **实验校准**：只有用户授权运行实验时才访问NPU。按[实验协议](references/experiments.md)先锚点验证，再扩范围。部署和机器管理不是本skill的隐含权限；如有可用的vllm-ascend-lab/mindie-agent，可复用其远端能力，不是离线计算的依赖。

## 工作流程
1. 从实际kernel而非家族名识别变体。记录模型/层、kernel名称、引擎、代码HEAD、二进制/包版本、dtype/format/stride、图模式、并行与batch定义、样本窗口。
2. 整网排名按模型结构统计：区分独立调用、重复层和MTP验证；并行重叠的共享专家不得简单累加到主路径。说明kernel总和、时间线并集或关键路径分别衡量什么；局部层样本外推需证明代表性。
3. 建立有效访问契约：有效行、counts/GLIST、索引及页表、可见长度、状态读写、量化scale和实际输出。分配容量不是有效工作量，alias/view不能按各自尾部容量重复计数。
4. 采用[统一口径](references/accounting.md)逐项列出逻辑字节与有效Cube FLOPs；数学、模型代码、实际模板/实现和硬件counter属于不同证据等级，不能互相冒充。
5. 与[Qwen Decode案例](references/qwen-decode.md)匹配后才使用对应适配器。参数不匹配就重建公式；不能从模型名自动填头数/MTP/TP/索引复用。
6. 核对完整设备Duration及统计范围，再计算理论时间和百分比。缺证据时保留可计算的bytes、FLOPs、有效GB/s/TFLOP/s，依赖缺失参数的项为N/A并说明原因。
7. 按[报告模板](assets/report-template.md)输出逐项算式、参数来源、理论/实测时间、统计量、适用边界、未知项和原始数据定位。效率高低不能单独证明唯一瓶颈。

## 工具入口
- `python scripts/calculate.py --input assets/batch32-cases.json --json-out result.json --csv-out result.csv`
- 输入schema及变体要求见[输入与输出](references/schema.md)。
- `python scripts/extract_duration.py --csv kernel_details.csv --kernel-substring ExactKernel --output samples.json` 只提取设备样本，不自动认定一个kernel等于完整复合操作。
- 完成的Batch32配置是算术回归实例，不是新机器默认硬件规格，也不是最新性能基线。替换duration前需确认工作量契约一致。
- `python scripts/validate_cases.py` 可运行离线算术与输入契约回归；仅使用Python标准库。
- 曲线按同协议/变体分组，使用显式batch_per_dp；N/A不填0，保留耗时分位数，见schema说明。
- 第一版脚本不含SSH、停服务、安装依赖或远端启动操作；实验脚本需按目标环境审查后构造，不能照搬历史IP/路径。

## 核心约束
- 逻辑MBU不是实测HBM利用率；超过100%保留、解释，禁止裁剪或为了压低百分比更换分母。
- Cube MFU仅统计实际Cube路径的有效矩阵乘加。纯Vector/通信记N/A，不记0%。不因公式里有矩阵就认定使用Cube。
- 峰值必须匹配设备、精度、稠密/稀疏和计算路径；条件值显式标注。不能默认486T是Cube，也不能仅凭FP4存储选FP4峰值。
- 不加Wait列，不以aic_mac_time代替完整Duration；Event与CPU区间单列。多kernel实现明确完整操作边界，不能挑最快子kernel。
- 不把profile流水活跃比例当MFU/MBU，不把流水时间相加当总耗时；Bound结论要有证据和不确定性。
- 保留全部尝试点、原始样本、输入构造、脚本与SHA256。重跑使用新目录，不覆盖旧数据。

## 使用示例
“按本机规格核算这个GBSA Batch32的理论搬运/计算时间，给出每个数字的来源。”
“GMM2逻辑MBU超过100%，先审查GLIST、缓存和计时，再设计对照。”
“按每DP Batch1～100测通信算子，区分有效payload带宽、相对参考与物理利用率。”

需要公式时读accounting与对应case；需要实验时再读experiments，不默认加载所有材料。


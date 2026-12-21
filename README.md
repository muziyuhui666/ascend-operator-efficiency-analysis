# Ascend Operator Efficiency Analysis

一个用于昇腾大模型推理分析的 Codex Skill，也可直接运行 Python 脚本。支持 Prefill 新增 Token 扫描、Decode 每 DP Batch 扫描、通信有效带宽和跨 Rank 等待分析。

**首次使用请先运行下方的合成示例。** 示例数据用来检查公式与绘图流程，不能用作任何设备的性能基线。

## 安装与更新

先确认 GitHub 账号有本仓库的读取权限。在未安装同名 Skill 的 Windows 电脑上打开 PowerShell。

~~~powershell
$skill = Join-Path $HOME ".codex/skills/ascend-operator-efficiency-analysis"
git clone https://github.com/muziyuhui666/ascend-operator-efficiency-analysis.git $skill
Set-Location $skill
~~~

macOS 和 Linux 可使用以下命令。

~~~bash
git clone https://github.com/muziyuhui666/ascend-operator-efficiency-analysis.git ~/.codex/skills/ascend-operator-efficiency-analysis
cd ~/.codex/skills/ascend-operator-efficiency-analysis
~~~

已有同名目录时先保存本地修改。用 Git 安装的版本可以在仓库中运行 git pull --ff-only 更新。也可以从 [Releases](https://github.com/muziyuhui666/ascend-operator-efficiency-analysis/releases) 下载独立安装包，解压到用户的 .codex/skills 目录，确认 SKILL.md 在同名文件夹的第一层。重新打开 Codex 会话。

## 在 Codex 中使用

> 使用 $ascend-operator-efficiency-analysis 检查本次纯 P 和纯 D 的 kernel_details.csv。结合模型代码确认有效 forward、实际 Shape 和路由，按模块统计 Top10。给出逻辑 MBU、条件 MFU 和单向通信带宽，标出缺失证据和下一步校准方法。先离线分析。

## 本地试跑

要求 Python 3.10 或以上。默认仅使用标准库，无需 NPU。Windows 下可直接用 python，其他系统可换成 python3。

~~~bash
python scripts/validate_cases.py
python scripts/test_v2.py
python scripts/calculate.py --input assets/prefill-demo.json --json-out out/p.json --csv-out out/p.csv
python scripts/report.py out/p.json out/prefill
python scripts/calculate.py --input assets/batch32-cases.json --json-out out/d.json --csv-out out/d.csv
python scripts/report.py out/d.json out/decode
~~~

打开 out/prefill 查看 SVG 曲线和 summary.csv。需要 Excel 时在自己的 Python 环境安装 openpyxl，再给 report.py 加 --xlsx。旧版算术用例和 V2 共 19 项测试。

## 哪份文档适合你

|任务|入口|
|---|---|
|分层标注整网数据、分析跨 Rank 时差、判断流水活跃度|[工作流程](references/v2.md)|
|理解分母、峰值和单位|[核算口径](references/accounting.md)|
|准备 JSON 和证据字段|[输入与输出](references/schema.md)|
|查看 GMM、GBSA、LI、GDN 和通信案例|[Decode](references/qwen-decode.md)|
|查看 MegaMoe、Union、C8、Chunk32 计算模型|[Prefill](references/qwen-prefill.md)|
|校准缓存、路由、有效行及设备耗时|[实验协议](references/experiments.md)|

## 解释结果

- 通用流程需要结合模型确定标签。profile_ops.py 处理已标注的完整 forward，原始 CSV 不含所有模型语义。
- 专用 Prefill 算式只适用于文档中的模型签名。换模型、通信拓扑或量化方式时需重新核对。未知值保留为空。
- 逻辑 IO、GM 读写情景、物理 HBM 和链路流量分别报告。通信有效带宽按每卡单向载荷折算。百分比列中的 15 表示 15%。
- 所有输入先在本地准备。提交改动时只附可公开给协作者的合成用例、公式依据和测试，避免上传凭据、部署配置、内部源码及原始 trace。

## 版本管理

main 保存已验证版本。新增适配器建议开独立分支，附一个正常用例和一个拒绝用例，运行两套测试后通过 PR 合并。需要固定分析方法时使用版本标签，例如 v2.0.0。

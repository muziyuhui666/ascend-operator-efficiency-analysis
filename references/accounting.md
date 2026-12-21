# 核算口径
## 定义
- 十进制GB/s=10^9 byte/s，TFLOPS=10^12 FLOP/s，微秒=10^-6秒。MiB/GiB另标。
- t_memory_us = logical_bytes / (HBM_GBps ×1000)。
- logical_MBU_pct = t_memory_us / duration_us ×100。
- t_cube_us = effective_cube_flops / (cube_TFLOPS ×10^6)。
- cube_MFU_pct = t_cube_us / duration_us ×100。
- effective_GBps = logical_bytes / (duration_us ×1000)；effective_TFLOPS = FLOPs/(duration_us ×10^6)。
- “有效矩阵FLOPs”是本案例单kernel口径，不是整模型MFU，也不是硬件执行padding/tile的全部指令工作。
- 理论内存/计算时间不能相加当预期耗时；可重叠。逻辑全量走HBM的时间在缓存场景不是物理下界。

## 字节计量
逐对象列shape、dtype、读取/写入次数、有效元素和公式。权重按所定义的一次逻辑读取，不乘每个token。FP4按实际packing、奇数维对齐确认，不能把物理NZ tensor shape直接当逻辑矩阵维度。scale、bias及实际写出的第二输出不能遗漏。
融合中间workspace如未计入主逻辑IO，应标为排除项/未知项，不声称必定驻留L2。若另外统计实现重复搬运或硬件HBM计数，另建列，不混改原逻辑定义。

缓存/跨query复用不能仅从shape推断。定义逐query累计、按请求共享还是物理访问counter；不同口径不能混合比较。逻辑MBU>100%排查：工作量/单位/峰值 → buffer复用/缓存 → 时间范围/采样 → 内核实现/硬件traffic；不反推精确命中率。

## Cube计算
GEMM=2MKN，GMM=Σ_e 2M_e K_e N_e。总M已经合计专家行时不再乘专家数。空专家权重是否访问依实现确认；主逻辑模型按非空专家一次读取，额外实际访问另列。
混合精度按执行路径选峰值：FP8激活×FP4权重不能直接按FP4位宽翻倍。源代码/文档只支持条件推断时明确条件，不冒充二进制指令验证。Vector的归一化、激活、TopK不计入本次Cube MFU，但耗时保留在完整融合kernel分母。

## 时间
默认报告完整目标设备Duration的P10/P50/P90/Max与样本数；预热、缓存干扰、输入拷贝、独立metadata操作按声明排除。排除必须由协议/窗口事先定义，不能按耗时删慢样本。
采集窗口首调用可能有瞬态。原始全窗口统计与预先定义的稳态分段分别保存；不能把只采一个active图的P90称严格稳态P90。

## 通信
remote_tx_bytes / (duration_us ×1000) = 有效远端发送GB/s。Tx/Rx单列；去掉本地分片，不按分配容量或全部HBM IO算跨卡字节。
匹配通信组、方向、拓扑的C_out已确认时：
t_payload_us = remote_tx_bytes/(C_out_GBps ×1000)，U_comm_pct=t_payload_us/duration_us×100。
若C_out未确认，仅给字节、GB/s、理论时间公式。不能使用HBM带宽、全芯片双向聚合或一个端口替代多peer聚合出口。
AG/RS的算法带宽与有效远端带宽不同，Size定义需核对当前工具源码。本案例TP2 AG以完整输出/RS完整输入为算法分子，远端Tx为它的一半。
隔离卡对时间/双组并行时间×100是相对参考效率，不是物理利用率；>100可来自试验差异，保留。普通AllToAllV与融合量化/路由/加权归约不等价，不能用二者相除伪造硬件利用率。

## 硬件参数
参数应带型号、SKU、dtype、dense/sparse、单卡/聚合、单向/双向、来源与confirmed/conditional状态。
本地历史“总486T按Cube:Vector=8:1推成432T”、GMM条件864T只可作注明来源的案例；不能在新设备上自动推算。若用户明确给出不同口径，应列为用户条件，与已核实规格分列，不静默替换。


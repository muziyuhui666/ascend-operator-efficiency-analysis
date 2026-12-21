# Qwen Prefill 专用模型与限制
只在逐项核实后使用 kind=prefill。assets/prefill-token4096-cases.json 提供合成耗时和条件峰值，替换 evidence、measurement、hardware、duration_us。计算器不从 kernel 名自动决定形状。签名 qwen-c8-tp2-dp2-ep4-balanced-v2 限定 TP2 DP2 EP4、A8W4、普通强制轮转、单长请求满块、前缀对齐。T=params.tokens 为 256、512、1024、2048、4096，h=T/2。其他结构另建参数或 generic。相同角色各 T 保留唯一 id。数据需核对以下约束。

|role|输入输出与模型|工作量解释|
|---|---|---|
|mega|X、Y BF16 [h,2560]，ID和权重 [h,10]，128个本地 FP4 专家，W1[1280,2560] W2[2560,640]|见下文|
|union|Q/O BF16 [T,12,256]，KV 单头256，按8行并集，组宽4|S=2048T+6T/4，F=4×12×256×S。访问 B=12288T+4096×U×T/8，U 为 union_groups_mean。未给 U 时留空。512、4104是高复用和满槽情景。未计索引和掩码，需用 union_count 和 tail 验证|
|qli|FP8 Q[T,4,128]，K单头128，输出INT32 [T,1,512]|前缀 L=prefix_tokens，B=2592T+132 floor((L+T)/4)+5232，按有效 K 一次。F=1024 Σ floor((L+j)/4)，j=1…T。TopK 长度不代表扫描量|
|moe_tgr、gdn_tgr|BF16 [1,h,10240] 到 [1,h,2560] 和 [1,h,4]|三投影 F=2h(2×10240×320+4×10240)，B=25608h+13230080。核对权重、反向空输出与 Cube 实现|
|chunk32|Q/K[1,8,T,128]，V/O[1,24,T,128]，状态BF16，三门控输入与一个FP32辅助输出|B=16720T+1572864+8(2+T/16)。F≈24T(6×128²+10×32×128)，假设三次状态矩阵与五次满块乘法，不含求逆和重算。Chunk64、其他辅助输出需重建|
|mxmm|M,N,K=T,8192,2560|F=2MNK，B=(MK+KN)×33/32+2MN|
|bfmm|M,N,K=T,2560,3072|F=2MNK，BF16输入输出各一次|
|conv|BF16 [T,5120]，宽4，输出[40,T,128]|历史读写各3行，B=10240(2T+10)+13。无已确认 Cube 工作量|
|rs|TP2 ReduceScatter，BF16 [T,2560]→[h,2560]|每卡单向 h×5120 字节，MFU 和 HBM MBU 留空|

## MegaMoe 融合计算与通信
普通轮转时每卡 M=10h 个有效专家行，全部本地专家激活。A=2560×1280+640×2560。F=2MA。逻辑 B=10320h+128A×17/32+25168，含 Scale 和特定版本元数据。分配容量绝不能代替路由计数。真实不均衡时由 GLIST 重建。
GM 情景附加 2M(2640+2560+660+5120) 字节，对应 FP8 GMM1 输入及 Scale、BF16 中间输出、量化 GMM2 输入及 Scale、BF16 结果，各读写一次。L2 命中、分块、权重转换和对称区流量仍然未知。物理 HBM 需同窗计数器。
单机 MTE BF16 返回时，提供 return_mode=MTE_BF16、weights_prefetch 布尔、dedup_mode 0/1/2/3（均关/仅Combine/仅Dispatch/双开）。按普通轮转各方向未去重 7.5h 行，去重 3h 行。Dispatch 每行2560+96，权重预取或 Combine 去重再加64。Combine 每行5120。单卡有效 Tx 按对端拉取和本卡写回统计，应用层载荷不含协议开销。未知开关时缺省不算，可用独立 series 列情景。运行时应读 tiling 的 dedupMode、combineQuantMode、topoType、isTopkWeightsPrefetch 和实际路由。检查 token_quant、dispatch_dedup、combine_dedup、wave_a8w4、gm_layout 对应版本。不能把源码支持视为实测启用。通信和计算可能交错，分母统一保留完整操作，禁止将各理论时间相加。

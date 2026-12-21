# 输入与输出
输入JSON含cases列表；每case：
- id、kind、params、engine、evidence（非空来源说明）；batch_per_dp可选正整数，只作显式曲线标签，不推断T/M。
- duration_us可选：必须是正有限完整设备kernel/操作耗时，传入时measurement须说明scope、statistic、protocol。没有耗时仍可给理论工作量。
- hardware可选：hbm_GBps、hbm_evidence、cube_TFLOPS、cube_path、cube_evidence、peak_status(confirmed/conditional)、communication_GBps、communication_evidence。只填有依据的峰值；缺峰值对应指标N/A。不自动拆分总算力。
- engine取cube/mixed/vector/communication；adapter要求匹配。generic由用户依据实际实现指定。
kind与params以assets/batch32-cases.json的可运行实例及脚本错误提示为准。主IO不含metadata/workspace的案例须在报告列排除项。
- generic：components列表，每项name、elements和bytes_per_element或bytes；次数accesses可选默认1。cube_flops显式输入。
- gmm：counts或cumsum（二选一），capacity,K,N,scale_group。当前固定A8W4/E8M0/BF16，对齐K/N，其他路径用generic或扩adapter。
- gbsa：T,Hq,Hkv,Dk,Dv,selected_lengths（逐query有效Li）；input_bytes,output_bytes。
- li：T,Hq,Hkv,D,request_k_lengths,query_request_ids（逐query归属的0起始request编号）,visible_lengths（逐query）,q_bytes,k_bytes,weight_bytes,index_bytes,topk；k_read_model必须request_shared_logical，另有reuse_evidence。不同复用口径用generic。
- recurrent：B,T,HK,HV,K,V,state_bytes,activation_bytes,gate_bytes。当前契约initial_reads_per_request=1、state_writes_per_token=1，必须明确输入；其他状态策略另用generic。
- tgr：M,C,H,R；当前BF16/BF16/FP32且need_backward=false，其他类型另算。
- dispatch/combine：route_slots方阵（source→destination的实际专家槽数）、rank、width；dispatch还需scale_bytes_per_slot和transport_model=per_expert_slot_verified；combine需同transport_model。
- allgather/reducescatter：tp=2、local_rows、width、element_bytes；当前对称TP2逻辑传输。
输出JSON保留源case、逐组件byte/FLOPs、适用的理论时间/效率、缺失原因与逻辑估算标签；CSV包含batch、完整params JSON、峰值、测量协议和证据列，便于比较，但不代替详细依据。
脚本只执行确定的公式，不负责从shape推断模板、检验原始NPU输出或确认硬件规格。


曲线必须按同一环境/协议/变体/索引或路由策略分系列；横轴用显式batch_per_dp，不从容量shape反推batch。建议给Duration P50与P10/P90、理论时间、适用的MBU/MFU或通信GB/s，N/A保留缺口并解释，不填0。流水活跃率只作Bound辅助证据。

V2 支持 kind=prefill，参数见 [Prefill 模型](qwen-prefill.md)。series 放在 case 顶层。原有输入向后兼容。

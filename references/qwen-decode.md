# Qwen3.8-Flash-Next Decode案例
## 适用签名
案例是TP2/DP2/EP4、每请求4个主模型验证query（主token+3 MTP），不是普遍默认：
- GBSA/LI/Recurrent位置T=4B；MoE/TGR及GDN通信的FlashComm本rank行数M=2B。
- hidden=2560，expert总512、EP4本地128、topk10。
- 不匹配的TP1、不同MTP、Prefill/chunk、ReplaySSM变体必须重建契约。
第一版脚本所有公式参数显式输入，B只作为标签，不自动猜M/T。以下对象需用实际代码和profiling核对。

## GBSA
Q/O [T,Hq,Dk/Dv]，案例Hq12/Hkv1、Dk=Dv256、BF16。
每query有效Li来自完整group与合法tail/mask。S=ΣLi：
bytes=Q+O+S Hkv(Dk+ Dv)×2；Cube FLOPs=2 Hq S(Dk+Dv)。
逐query累计KV，不假定四条query选集相同；单query内按逻辑KV头计一次，不按Q头复制KV。源码/模板可能另有重复搬运，另列；逻辑定义不是物理HBM。
案例B32：T128，每query512×4位置，32请求尾部(1,2,3,0)，S262336，bytes270204928，F3223584768。池分配32768×128×1×256不能整个计入。
这与先前TP1/双KV头等案例的28.91%不是同一契约，不能直接沿用百分比。

## LI V2
只有QK打分，没有PV；Top512是输出长度，不是扫描长度。
逻辑K按请求可见压缩长度与所属页表算；是否请求内query共享读取必须有实现依据。4条query/请求共享K的本案例定义不意味着GBSA也共享选集。
B32：Q128×4×128 BF16；每请求压缩长度32768，K头1、D128，weights128×4 FP32，indices128×512 INT32。
bytes268830720。矩形QK F4294967296；因果mask mode3有效query-key对4194208，F4294868992。有效与矩形口径单独标注，不混用。
脚本要求按请求给出K读取长度和逐query有效visible长度，并显式接受请求共享逻辑K定义；不据此声称实际HBM命中。

## GMM1/2
counts从实际group_list_type解释：type0累计需差分；type1计数不可误当cumsum。M=sum(counts)，E_active=count>0。
按有效M、非空权重计算；容量C只用于约束M<=C。
X=M K FP8；W=E_active K N FP4；Y=M N BF16；scaleX=M ceil(K/32) E8M0；scaleW=E_active N ceil(K/32)；GLIST本地专家128×8。
F=2 M K N，不再乘E_active。FP4/NZ奇数或未对齐需按真实packing适配，当前适配器拒绝未对齐K/N。
B32 M640/C3840/E128，GMM1 K2560 N1280；GMM2 K640 N2560。
bytes分别226151424/115111424，F4194304000/2097152000。
FP8×FP4的864T是历史执行路径的条件峰值，不能只按4bit选1728T。GMM2须保留来自真实GMM1+Swiglu输出的构造。

## Recurrent V2
实际AI_VECTOR_CORE/AIV_ONLY，数学矩阵向量/外积不代表Cube，Cube MFU=N/A。
初始状态每请求读一份，每个token写状态；不能初态重复读4次，也不能只计最终状态。
B32 T128 HK8/HV24 K=V128 BF16，初态32份、写回128份；Q/K/V及Y、g/beta BF16，A_log/dt_bias FP32。
主要逻辑bytes=3998080 B+192；B32为127938752。packed view共享底层存储，不能将其一维尾部容量重复相加。改FP32状态、仅末态写回、ReplaySSM路径需另算。

## TGR
不是纯Vector：以实际MIX_AIC及实现中三个矩阵乘为证据。
案例M=2B,C4,H2560,D10240,R320，BF16 X/W、FP32 gamma。mixed [1,M,H]和inject [1,M,C]都计输出。need_backward=false时反向缓存为空。
bytes=X+Wdown+Wup+Wgate+gamma+mixed+inject；F=2 M(DR+RD+DC)。
B32 bytes14868992、F844103680；漏掉gate GEMM或inject输出会错。中间workspace不在主要逻辑IO里，不假设一定片上。

## 通信四项
MoE按实际EP4路由矩阵，已核对的每专家槽发送路径：Dispatch FP8 2560+80 scale byte/槽，Combine BF16 5120 byte/槽。若内核去重/通信量化/算法变化须重建模型。
案例B32每源/目标160槽，去掉本地160后远端480：D_tx=1267200/2457600 byte。3840是容量，不是有效槽。
GDN TP2：AG local[64,2560]→full[128,2560]，RS相反；每rank Tx/Rx各327680 byte，算法分子655360 byte。
除以完整设备耗时得到有效payload GB/s，不等同wire counter。MPI工具缺失不阻塞离线核算；不未经授权安装依赖。


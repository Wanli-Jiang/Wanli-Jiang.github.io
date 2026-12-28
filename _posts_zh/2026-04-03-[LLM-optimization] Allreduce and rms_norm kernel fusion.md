---
title: "TensorRT-LLM 中的 AllReduce 与 AllReduce 融合详解"
date: 2026-04-03
categories: [LLM, optimization]
tags: [LLM]
description: 以 Nemotron-H 为贯穿示例，从集合通信基础讲到融合 kernel 内部实现，系统介绍 TensorRT-LLM 中的 AllReduce 与融合优化。
---

## 目录

1. [引言](#1-引言)
2. [背景：集合通信基础](#2-背景集合通信基础)
   - 2.1 [四大核心集合通信原语](#21-四大核心集合通信原语)
     - 2.1.1 [AllReduce](#211-allreduce)
     - 2.1.2 [AllGather](#212-allgather)
     - 2.1.3 [ReduceScatter](#213-reducescatter)
     - 2.1.4 [All-to-All](#214-all-to-all)
   - 2.2 [四种集合通信原语对比](#22-四种集合通信原语对比)
   - 2.3 [LLM 前向传播中各集合通信原语的位置](#23-llm-前向传播中各集合通信原语的位置)
   - 2.4 [经典 AllReduce 算法](#24-经典-allreduce-算法)
   - 2.5 [NCCL：NVIDIA 的集合通信库](#25-ncclnvidia-的集合通信库)
   - 2.6 [GPU 互联：NVLink 与 NVSwitch](#26-gpu-互联nvlink-与-nvswitch)
   - 2.7 [张量并行与 AllReduce 的位置](#27-张量并行与-allreduce-的位置)
3. [多 GPU LLM 推理中的通信优化机会](#3-多-gpu-llm-推理中的通信优化机会)
   - 3.1 [节点内：通过 NVLink/NVSwitch 互联的多块 GPU](#31-节点内通过-nvlinknvswitch-互联的多块-gpu)
   - 3.2 [跨节点：横跨多台服务器的 GPU](#32-跨节点横跨多台服务器的-gpu)
   - 3.3 [通用优化（节点内与跨节点均适用）](#33-通用优化节点内与跨节点均适用)
   - 3.4 [小结：优化全景](#34-小结优化全景)
4. [示例模型：Nemotron-H](#4-示例模型nemotron-h)
5. [TensorRT-LLM 中的 AllReduce 策略](#5-tensorrt-llm-中的-allreduce-策略)
   - 5.1 [策略概览](#51-策略概览)
   - 5.2 [自定义 IPC Kernel：ONESHOT 与 TWOSHOT](#52-自定义-ipc-kerneloneshot-与-twoshot)
   - 5.3 [基于 NCCL 的策略：NCCL、NCCL_SYMMETRIC、SYMM_MEM](#53-基于-nccl-的策略ncclnccl_symmetricsymm_mem)
   - 5.4 [多节点 NVLink：MNNVL](#54-多节点-nvlinkmnnvl)
   - 5.5 [User Buffers（UB）：从 GEMM 到 AllReduce 的零拷贝](#55-user-buffersub从-gemm-到-allreduce-的零拷贝)
   - 5.6 [策略对比总结](#56-策略对比总结)
6. [核心优化：AllReduce 与 RMSNorm 融合](#6-核心优化allreduce-与-rmsnorm-融合)
   - 6.1 [为什么融合有效：显存带宽视角](#61-为什么融合有效显存带宽视角)
   - 6.2 [在 Nemotron-H 中的工作方式](#62-在-nemotron-h-中的工作方式)
   - 6.3 [融合 Kernel 内部实现](#63-融合-kernel-内部实现)
   - 6.4 [显存流量分析](#64-显存流量分析)
   - 6.5 [NVFP4 量化融合](#65-nvfp4-量化融合)
7. [策略选择：从 AUTO 到合适的 Kernel](#7-策略选择从-auto-到合适的-kernel)
   - 7.1 [两层决策流程](#71-两层决策流程)
   - 7.2 [静态查找表](#72-静态查找表)
   - 7.3 [AutoTuner](#73-autotuner)
   - 7.4 [决策过程跟踪示例](#74-决策过程跟踪示例)
8. [平台拓扑：硬件如何决定策略](#8-平台拓扑硬件如何决定策略)
   - 8.1 [P2P、NVLink 与 MNNVL 的区别](#81-p2pnvlink-与-mnnvl-的区别)
   - 8.2 [拓扑总结：B200 DGX 与 NVL72 对比](#82-拓扑总结b200-dgx-与-nvl72-对比)
9. [性能分析结果：B200 实测表现](#9-性能分析结果b200-实测表现)
   - 9.1 [Decode 阶段：确认启用 ONESHOT 融合](#91-decode-阶段确认启用-oneshot-融合)
   - 9.2 [Prefill 阶段：AutoTuner 何时做出不同选择](#92-prefill-阶段autotuner-何时做出不同选择)
   - 9.3 [解读 NCCL Kernel 名称](#93-解读-nccl-kernel-名称)
10. [现有缺口、权衡与未来方向](#10-现有缺口权衡与未来方向)
11. [总结](#11-总结)
12. [参考文献](#12-参考文献)

---

## 1. 引言

在大规模 LLM 推理中，模型的前向传播并不只是计算受限的问题。当模型参数通过张量并行（Tensor Parallelism，TP）切分到多块 GPU 上时，每一层都必须在设备之间同步部分计算结果。这项同步操作就是 **AllReduce** 集合通信，它往往成为推理关键路径上最核心的算子之一。

以 108 层的 **Nemotron-H Ultra** 为例，当它运行在 4 块或 8 块 GPU 上时，*每生成一个 token 的前向传播*都要执行 108 次 AllReduce。每次 AllReduce 之后紧接着残差相加（residual addition）和 RMSNorm。如果不做融合，这三步是每一层里 3 个独立的 CUDA kernel，各自从 GPU HBM 读入数据再写回 HBM。这样算下来，每个 batch 的每一步推理就有 324 次 kernel 启动和 648 次 HBM 往返读写。

**AllReduce 融合**的核心思路在于：AllReduce、残差相加和 RMSNorm 都是显存带宽受限（memory-bandwidth-bound）的操作。把它们融合进同一个 CUDA kernel，让中间数据始终停留在 GPU 寄存器中，就能省去多余的 HBM 访问和 kernel 启动开销。在 NVIDIA Blackwell GPU（B200）上，这项优化在 decode 阶段带来了可观的延迟下降，因为 decode 阶段的执行时间主要由这类显存受限操作主导。

本文系统梳理以下五个方面的内容：

- **AllReduce 的工作原理**：从经典教材算法讲到 TensorRT-LLM 中的自定义 GPU kernel。
- **完整的策略版图**：涵盖 ONESHOT、TWOSHOT、NCCL、NCCL_SYMMETRIC、SYMM_MEM、MNNVL 以及 User Buffers。
- **融合 kernel 的内部实现**：包括 C++ 模板元编程、Lamport 同步协议以及编译期融合模式分发。
- **运行时的策略选择机制**：Python 与 C++ 两层决策流程、静态查找表以及 AutoTuner。
- **B200 实测性能分析**：基于 Nemotron-H 的真实 profiling 数据。

全文以 NVIDIA 的 [Nemotron-H](https://research.nvidia.com/labs/adlr/nemotronh/) 作为贯穿示例。这是一种混合 Mamba-Transformer-MoE 架构的模型，包含多种不同类型的网络层，非常适合用来观察 AllReduce 融合在不同计算模式下的表现。

---

## 2. 背景：集合通信基础

分布式 LLM 推理依赖一小组**集合通信原语（collective communication primitives）**，即所有参与计算的 GPU（称为 rank）协同完成数据交换或合并的操作。理解这些原语非常重要，因为它们各自对应并行策略中的不同环节，选错原语或实现不佳都会直接拖慢推理延迟。

本节介绍四种核心集合通信原语：AllReduce、AllGather、ReduceScatter 和 All-to-All，分别说明它们的语义、数据搬运模式以及在 LLM 推理中的具体使用场景。随后我们对四者做横向对比，再展开讲解经典算法与底层硬件。

### 2.1 四大核心集合通信原语

#### 2.1.1 AllReduce

AllReduce 对所有 `N` 个 rank 上的输入做逐元素归约（通常是求和），并将**完全相同、完整**的归约结果分发给每一个 rank。

```
Before AllReduce (N=4, sum):
  Rank 0: [a0, b0, c0, d0]        After:
  Rank 1: [a1, b1, c1, d1]    →   All ranks: [Σa, Σb, Σc, Σd]
  Rank 2: [a2, b2, c2, d2]        (identical full result everywhere)
  Rank 3: [a3, b3, c3, d3]

Input size per rank:  D
Output size per rank: D  (same shape, fully reduced)
```

**语义：** 每个 rank 提供一个形状相同的输入 tensor。AllReduce 对所有输入按元素施加二元算子（求和、取最小值、取最大值等），并把结果复制到所有 rank。最终每个 rank 都持有完全一致、已经完成归约的 tensor 副本。

**LLM 推理中的典型场景（张量并行中的行并行线性层）：** 在 Megatron-LM 的张量并行模式中 [[Shoeybi et al., 2019]](#12-参考文献)，行并行（row-parallel）线性层（例如 attention 之后的 `o_proj`，MLP 之后的 `down_proj`）产生的是部分和。每个 rank 计算 `output = input_shard @ weight_shard`，输出形状相同但数值不同。通过 AllReduce 把这些部分和累加起来，所有 rank 就能拿到正确的完整输出。

在 TensorRT-LLM 中，这一步实现于 `Linear` 模块（`tensorrt_llm/_torch/modules/linear.py`）：

```python
# Row-parallel: each rank has a partial sum → AllReduce to get the full result
if self.reduce_output:
    output = self.apply_linear(input, bias, lora_params, layer_idx)
    output = self.all_reduce(output, all_reduce_params=all_reduce_params)
```

底层的 C++ 分发逻辑（`allreduceOp.cpp`）会根据消息大小和硬件拓扑，将调用路由到不同的实现，包括自定义 ONESHOT/TWOSHOT kernel、NCCL 或 NCCL_SYMMETRIC（详见[第 5 节](#5-tensorrt-llm-中的-allreduce-策略)）。

**适用时机：** 只要每个 rank 都需要完整的归约结果，且后续计算会用到整个 tensor，就应当使用 AllReduce。它是基于张量并行的 LLM 推理中最常见的集合通信原语。

#### 2.1.2 AllGather

AllGather 从所有 `N` 个 rank 收集数据，并沿着指定维度将它们**拼接**起来。这个过程不做归约（求和），每个 rank 贡献的数据都会完整保留在输出中。

```
Before AllGather (N=4, along dim=0):
  Rank 0: [a0, b0]                After (all ranks):
  Rank 1: [a1, b1]            →   [a0, b0, a1, b1, a2, b2, a3, b3]
  Rank 2: [a2, b2]                (concatenation of all inputs)
  Rank 3: [a3, b3]

Input size per rank:  D/N  (each rank holds a shard)
Output size per rank: D    (full concatenated tensor)
```

**语义：** 每个 rank 贡献自己的本地 tensor。AllGather 按 rank 顺序沿聚合维度拼接全部数据，所有 rank 最终收到完全相同的拼接结果。整个过程不涉及数学运算，纯属数据装配。

在 TensorRT-LLM 中的接口位于 `tensorrt_llm/_torch/distributed/ops.py`：

```python
def allgather(input, mapping, dim=-1, sizes=None):
    '''
    Performs a collective all-gather across the TP group.
    Input tensors are concatenated at dimension 'dim' to produce the output.
    output.shape[dim] = input.shape[dim] * tp_group_size
    
    Implemented via NCCL all-gather or grouped NCCL broadcast.
    '''
```

C++ 实现（`allgatherOp.cpp`）对等长输入调用 `ncclAllGather`，遇到变长分片时则回退为按 root 逐一执行的 `ncclBroadcast`。

**LLM 推理中的典型场景：**

1. **列并行线性层（TP）：** 列并行（column-parallel）线性层（如 `qkv_proj`、`gate_up_proj`）沿输出维度切分权重，每个 rank 生成形状为 `[tokens, out_features/TP]` 的结果。当后续计算需要完整宽度（例如词表嵌入查表或最终 logits）时，用 AllGather 把分片拼回完整 tensor：

```python
# Column-parallel: each rank has an output shard → AllGather to reassemble
elif self.tp_mode == TensorParallelMode.COLUMN:
    output = self.apply_linear(input, self.bias, lora_params, layer_idx)
    if self.gather_output:
        output = allgather(output, self.mapping)
```

2. **MoE 分发阶段（专家并行）：** 在采用 attention-DP 的混合专家模型（MoE）中，每个 rank 只持有部分 token。在执行专家计算之前，AllGather 从所有 rank 收集全部 token，让每个 rank 都拿到完整的 token 集合，以便执行本地专家计算：

```python
# MoE dispatch: gather tokens from all DP ranks before expert computation
class AllGatherReduceScatter(Communication):
    def dispatch(self, hidden_states, ...):
        hidden_states, ... = allgather(
            [hidden_states, ...], self.mapping, dim=0, sizes=sizes)
```

3. **上下文并行（Helix）：** 当序列块分布在多个 CP rank 上时，某些需要全局上下文的操作（例如 LM head）在执行前会用 AllGather 把完整序列重新拼装起来。

**适用时机：** 当每个 rank 只持有 tensor 的一个**分片**（沿某个维度切开），而后续步骤要求每个 rank 都拿到**未切分的完整** tensor 时，使用 AllGather。它只做拼接，不做归约。

#### 2.1.3 ReduceScatter

ReduceScatter 先像 AllReduce 一样执行逐元素归约，再把结果**切分**，让每个 rank 只拿到属于自己的 `1/N` 分片。它可以理解为“AllReduce 后接 scatter”，也可以看作带有归约步骤的 AllGather 逆操作。

```
Before ReduceScatter (N=4, sum, partition along dim=0):
  Rank 0: [a0, b0, c0, d0, e0, f0, g0, h0]
  Rank 1: [a1, b1, c1, d1, e1, f1, g1, h1]
  Rank 2: [a2, b2, c2, d2, e2, f2, g2, h2]
  Rank 3: [a3, b3, c3, d3, e3, f3, g3, h3]

After ReduceScatter:
  Rank 0: [Σa, Σb]                 (1/4 of the reduced result)
  Rank 1: [Σc, Σd]                 (next 1/4)
  Rank 2: [Σe, Σf]                 (next 1/4)
  Rank 3: [Σg, Σh]                 (last 1/4)

Input size per rank:  D
Output size per rank: D/N  (only this rank's shard of the reduced result)
```

**语义：** 所有 rank 提供形状相同的输入。这些输入按元素归约（如求和），随后结果被平均切成 `N` 块，rank `i` 接收第 `i` 块。最终每个 rank 拿到的是完整归约结果中互不重叠的不同部分。

在 TensorRT-LLM 中的接口位于 `tensorrt_llm/_torch/distributed/ops.py`：

```python
def reducescatter(input, mapping, dim=-1, sizes=None):
    # Calls torch.ops.trtllm.reducescatter → ncclReduceScatter (uniform split)
    # or multiple ncclReduce calls (variable split)
```

**LLM 推理中的典型场景：**

1. **MoE 合并阶段（专家并行）：** 在基于 AllGather 的分发与本地专家计算完成后，每个 rank 都计算了*所有* token 在本地专家上的输出（跨 rank 重复）。ReduceScatter 把各 rank 的贡献累加起来再切分，使每个 rank 只收回属于自己的那份本地 token 分片，刚好与分发阶段的 AllGather 互为逆操作：

```python
# MoE combine: reduce expert outputs and scatter back to per-rank token shards
class AllGatherReduceScatter(Communication):
    def combine(self, final_hidden_states, **kwargs):
        outputs = reducescatter(
            final_hidden_states, self.mapping, dim=0,
            sizes=self._dispatch_state.get("sizes"))
        return outputs
```

2. **Helix CP 的 attention 输出：** 在 attention 输出投影之后，ReduceScatter 在 CP 组内累加部分和并切分结果，使每个 CP rank 在随后的 MLP 中只处理各自对应的 token 块：

```python
# Helix CP: reduce-scatter after o_proj so each CP rank gets its token chunk for MLP
def _helix_cp_output_projection(o_proj, attn_output, ...):
    attn_output = o_proj(attn_output, all_reduce_params=AllReduceParams(enable_allreduce=False))
    attn_output = reducescatter(attn_output, mapping_o, dim=0)
```

**适用时机：** 当紧接着的计算只需要归约结果的一个**分片**（而不是完整 tensor）时，使用 ReduceScatter。相比 AllReduce，它能节省显存带宽，因为每个 rank 只需写入并保存 `D/N` 而非 `D`。ReduceScatter 是 AllGather 的天然搭档：`AllGather → compute → ReduceScatter` 这一组合在效果上等价于 `compute → AllReduce`，但允许中间计算直接在聚合后的完整 tensor 上进行。

#### 2.1.4 All-to-All

All-to-All 是最通用的一种集合通信。每个 rank 向每一个对端 rank 发送**不同**的数据块，同时从每一个对端 rank 接收不同的数据块。它执行的是完整的数据重排：既不是归约，也不是拼接，而是把数据在各 rank 之间**重新分发**。

```
Before All-to-All (N=4):
  Rank 0: [a→0, a→1, a→2, a→3]     (4 chunks, one destined for each rank)
  Rank 1: [b→0, b→1, b→2, b→3]
  Rank 2: [c→0, c→1, c→2, c→3]
  Rank 3: [d→0, d→1, d→2, d→3]

After All-to-All:
  Rank 0: [a→0, b→0, c→0, d→0]     (received one chunk from each rank)
  Rank 1: [a→1, b→1, c→1, d→1]
  Rank 2: [a→2, b→2, c→2, d→2]
  Rank 3: [a→3, b→3, c→3, d→3]

Input size per rank:  D  (N chunks of D/N)
Output size per rank: D  (N chunks of D/N, from different sources)
```

**语义：** 每个 rank 提供 `N` 个数据块（每个目标 rank 对应一块），并接收 `N` 个数据块（每个源 rank 对应一块）。数据既不求和也不拼接，而是按目标**路由**：rank `i` 把它的第 `j` 块发给 rank `j`，同时接收 rank `j` 的第 `i` 块。

TensorRT-LLM 针对不同场景实现了多个 All-to-All 变体：

```python
# Ulysses-style sequence parallelism: switch between seq-sharded and head-sharded layouts
def all_to_all_4d(input, scatter_dim, gather_dim, process_group):
    """
    Redistributes a 4D tensor [batch, seq, heads, head_dim] using all-to-all.
    - Sequence sharding [B, S/P, H, D] → Head sharding [B, S, H/P, D]
    - Head sharding [B, S, H/P, D] → Sequence sharding [B, S/P, H, D]
    """

# Helix CP: exchange partial attention outputs and softmax stats across CP ranks
def alltoall_helix(inputs, group):
    """All-to-all across a given group using NCCL send/recv operations."""

# MoE Expert Parallelism: route tokens to the experts that own them
class MoeAlltoAll:
    """MoE all-to-all using NVLink one-sided, two-sided, or DeepEP backends."""
```

**LLM 推理中的典型场景：**

1. **MoE 专家并行中的 Token 路由：** 这是 All-to-All 在 LLM 推理中最核心的用途。当专家分布在多个 rank 上（专家并行，EP）时，每个 rank 上的 token 往往需要送到*不同* rank 上的专家去计算。All-to-All 把每个 token 路由到拥有对应专家的 rank，计算完成后再把结果路由回来。TensorRT-LLM 的 MoE 通信工厂会按优先级在多种 All-to-All 实现之间选择：

```python
# Communication strategy selection for MoE (communication_factory.py):
# Selection priority:
# 1. NVLinkOneSided  (highest priority for throughput)
# 2. NVLinkTwoSided  (high priority for latency)
# 3. DeepEP          (if enabled)
# 4. DeepEPLowLatency
# 5. AllGather + ReduceScatter  (fallback, always works)
```

   当 `enable_alltoall=True` 时，系统采用直接的 All-to-All token 路由，而不是回退到 AllGather + ReduceScatter。这种方式的带宽利用率更高，因为每个 token 只发送给真正需要它的那个 rank，而不必广播给所有 rank。

2. **Ulysses 序列并行中的布局转换：** 在 Ulysses 风格的序列并行中，attention 计算通过切分序列维度分布到多个 rank。进入 attention 之前，每个 rank 持有 `[B, S/P, H, D]`（一段序列分片，但包含所有 head）。All-to-All 将其转换为 `[B, S, H/P, D]`（完整序列，但只保留部分 head），让每个 rank 可以在完整序列上计算自己负责的那部分 head。attention 完成后，再通过一次反向 All-to-All 切回原布局。

3. **Helix CP 中的部分 Attention 信息交换：** 在 Helix 上下文并行方案中，All-to-All 用于在 CP rank 之间交换部分 attention 输出和 softmax 归一化统计量，从而把各块独立算出的结果正确还原成完整的 attention 输出。

**适用时机：** 当每个 rank 需要把**不同的数据发往不同的目标**时（数据重排而非归约或广播），应选用 All-to-All。最典型的场景就是 MoE 专家并行中将 token 路由至目标专家所在的 rank。

### 2.2 四种集合通信原语对比

下表汇总了这四种原语的主要差异：

| 属性 | **AllReduce** | **AllGather** | **ReduceScatter** | **All-to-All** |
|----------|:------------:|:------------:|:-----------------:|:-------------:|
| **核心操作** | 归约 + 复制 | 拼接 | 归约 + 切分 | 重排 / 路由 |
| **数学运算** | 求和（或 min/max） | 无 | 求和（或 min/max） | 无 |
| **每 rank 输入大小** | `D` | `D/N` | `D` | `D`（N 块） |
| **每 rank 输出大小** | `D`（完整且相同） | `D`（完整且相同） | `D/N`（分片） | `D`（N 块，来自不同源） |
| **各 rank 结果是否一致** | 是 | 是 | **否**（各拿一份分片） | **否**（各拿不同数据） |
| **总数据搬运量** | `~2D`（带宽最优） | `D × (N-1)/N` | `D × (N-1)/N` | `D × (N-1)/N` |
| **主要 LLM 场景** | TP 行并行同步 | TP 列并行拼接、MoE 分发 | MoE 合并、Helix CP | MoE EP 路由、Ulysses SP |

**原语之间的内在联系：**
- **AllReduce = ReduceScatter + AllGather。** 事实上，Ring AllReduce 在内部就是这样实现的。NCCL 库也可以将 AllReduce 拆分为这两个阶段来做流水线执行。
- **AllGather + ReduceScatter** 是 MoE 在没有 All-to-All 时的回退方案。当真正的 All-to-All 不可用时，MoE 分发阶段用 AllGather（把所有 token 广播给所有 rank），合并阶段用 ReduceScatter（累加专家输出后再切分回去）。这种方式能保证正确，但发送的数据比实际需要的多，因为即使只需要某一个 rank 的专家，每个 token 也会被发给全部 rank。

### 2.3 LLM 前向传播中各集合通信原语的位置

为了把上述概念落到具体执行流程上，下面列出一个带 MoE 层的张量并行 LLM 在单次前向传播中各个集合通信原语出现的位置：

```
Embedding Lookup
  ├── Column-parallel embedding → AllGather (reassemble full vocabulary shard)
  │
  ▼
Transformer / Hybrid Layer (repeated N times)
  │
  ├── Attention
  │   ├── qkv_proj (column-parallel) — no communication
  │   ├── attention computation
  │   │   └── [Ulysses SP: All-to-All before attention, All-to-All after]
  │   │   └── [Helix CP: All-to-All to exchange partial attention stats]
  │   └── o_proj (row-parallel) → AllReduce (sum partial sums across TP ranks)
  │       └── [Helix CP+DP: ReduceScatter instead of AllReduce]
  │
  ├── Residual Add + RMSNorm
  │   └── [With fusion: folded into the AllReduce kernel above]
  │
  ├── FFN / MoE
  │   ├── Dense MLP:
  │   │   ├── gate_up_proj (column-parallel) — no communication
  │   │   └── down_proj (row-parallel) → AllReduce
  │   │
  │   └── MoE (Expert Parallel):
  │       ├── Router → dispatch:
  │       │   └── All-to-All (route tokens to expert owners)
  │       │   └── [Fallback: AllGather (broadcast all tokens)]
  │       ├── Expert computation (local)
  │       └── Combine:
  │           └── All-to-All (route results back)
  │           └── [Fallback: ReduceScatter (sum + shard)]
  │       └── Optional: AllReduce (finalize combined expert output)
  │
  ▼
Final Norm → LM Head
  └── [CP: AllGather to reassemble full sequence for logits]
```

### 2.4 经典 AllReduce 算法

由于 AllReduce 是张量并行推理中对性能影响最大的集合通信原语，也是本文融合优化的核心对象，下面我们进一步看它的内部算法。

AllReduce 可以拆解为两个阶段：先做 **ReduceScatter**（每个 rank 得到完全归约好的 `1/N` 数据块），再做 **AllGather**（每个 rank 把自己手里的这块数据广播给其他所有 rank）。

#### Ring AllReduce

环形（Ring）算法把所有 rank 排列成一个逻辑环。在 ReduceScatter 阶段，每个 rank 向一侧邻居发送一块数据，同时从另一侧邻居接收一块并累加，共轮转 `N-1` 步。随后的 AllGather 阶段以同样方式把已经归约完成的数据块沿环传递，直到所有 rank 都集齐完整结果。

```
Ring AllReduce (N=4):
  Phase 1 — Reduce-Scatter: N-1 = 3 steps
    Step 1: Rank 0 → Rank 1, Rank 1 → Rank 2, Rank 2 → Rank 3, Rank 3 → Rank 0
    Step 2: rotated chunks accumulate...
    Step 3: each rank has 1/4 of the fully-reduced data

  Phase 2 — All-Gather: N-1 = 3 steps
    Fully-reduced chunks rotate around the ring until all ranks have the full result

  Total: 2×(N-1) communication steps
  Data per step: D/N  (D = total data size)
  Total traffic per rank: 2 × (N-1)/N × D ≈ 2D  (bandwidth-optimal)
```

Ring 算法是**带宽最优**的，每个 rank 收发的总数据量达到理论下界。但它需要 `2×(N-1)` 个串行步骤，在小消息场景下每步的固定延迟开销占主导，因此**延迟并非最优** [[Patarasuk & Yuan, 2009]](#12-参考文献)。

#### Tree AllReduce

树形（Tree）算法把各 rank 组织成二叉树，先自底向上执行 Reduce 汇聚到根节点，再从根节点自顶向下执行 Broadcast 分发结果。整个过程只需 `2×log₂(N)` 步，延迟更低，但每步的数据搬运量更大。实际应用中，NCCL 会结合 Tree 与 Ring 两种算法，根据消息大小动态挑选更合适的一种 [[NCCL Docs]](#12-参考文献)。

#### Butterfly（递归折半/倍增）

蝶形（Butterfly）算法通过 `log₂(N)` 轮两两交换完成通信。当进程数为 2 的幂时，它同时具备带宽最优和延迟最优的性质。不过在具有分层拓扑的集群中，它容易引发网络拥塞 [[Patarasuk & Yuan, 2009]](#12-参考文献)。近期也有研究表明，利用简单的循环图（circulant graph）模式，可以在 `⌈log₂(N)⌉` 轮通信内实现最优的非流水线 ReduceScatter [[Li et al., 2024]](#12-参考文献)。

### 2.5 NCCL：NVIDIA 的集合通信库

[NVIDIA Collective Communications Library（NCCL）](https://developer.nvidia.com/nccl)是多 GPU 和多节点集合通信的标准库。调用 `ncclAllReduce()` 时，NCCL 会依据消息大小、网络拓扑和 GPU 架构代际自动选择内部算法与通信协议：

- **Ring 算法**：将 Reduce-Scatter 与 AllGather 融合成单条流水线，更适合带宽占主导的大消息。
- **Tree 算法**：在每个 channel 上执行 Reduce + Broadcast，更适合延迟占主导的小消息。
- **通信协议**：NCCL 会在 Simple（直接拷贝）、LL（Low Latency，内联数据）和 LL128（128 字节低延迟）协议之间进行选择 [[NCCL GitHub Issues #256, #530]](#12-参考文献)。

NCCL 透明地管理内存暂存、channel 分配以及网卡利用。当自定义 kernel 无法使用时，它是通用的兜底方案。

### 2.6 GPU 互联：NVLink 与 NVSwitch

GPU 之间的物理互联从根本上决定了哪些 AllReduce 策略可行以及它们的运行速度。

**NVLink** 是 NVIDIA 的高带宽 GPU 间互联技术：
- **NVLink4（Hopper / H100）**：单卡双向带宽 900 GB/s
- **NVLink5（Blackwell / B200）**：单卡双向带宽 1.8 TB/s，提升至 2 倍

**NVSwitch** 是一种交叉开关（crossbar switch），在节点内（以及 NVL72 系统的跨节点域内）提供全互联的 NVLink 连接。与点对点连接不同，NVSwitch 允许任意 GPU 同时以满速 NVLink 带宽与任意其他 GPU 通信。

**MULTIMEM** 是 Hopper 及更新架构 GPU 搭配 NVSwitch 时支持的硬件级指令。单块 GPU 只需发出一条**组播读取（LDMC）**或**组播写入（STMC）**指令，NVSwitch 硬件就会在单次操作内自动扇出到所有对端 GPU。这让每块 GPU 的通信复杂度降为 O(1)，与 rank 数量无关，达到了集合通信的理论理想状态 [[NVIDIA NVLink Blog]](#12-参考文献)。

**GB200 NVL72**：NVIDIA 的机架级系统，通过 NVSwitch 互联网络将分布在 18 个节点（每节点 4 卡）中的 72 块 Blackwell GPU 连接在一起。NVLink 域覆盖整个机架，使跨节点 GPU 间也能以 NVLink 速率通信，这一能力称为**多节点 NVLink（Multi-Node NVLink，MNNVL）** [[NVIDIA GB200 Blog]](#12-参考文献)。

### 2.7 张量并行与 AllReduce 的位置

在张量并行（TP）中，模型的权重矩阵被切分到多块 GPU 上。Megatron-LM [[Shoeybi et al., 2019]](#12-参考文献) 确立的标准做法是在每个 Transformer 层内交替使用两种切分方式：

1. **列并行（Column-parallel）**：权重矩阵沿输出维度切分。每个 rank 独立算出输出的一个分片，不需要通信。
2. **行并行（Row-parallel）**：权重矩阵沿输入维度切分。每个 rank 算出完整输出的一个部分和，需要通过 **AllReduce** 将各 rank 的部分和累加起来。

```
Column-parallel (e.g., qkv_proj, gate_up_proj):
  Weight: [hidden, out/TP]  per rank
  Output: [tokens, out/TP]  ← sharded, no communication

Row-parallel (e.g., o_proj, down_proj):
  Weight: [hidden/TP, out]  per rank
  Output: [tokens, out]     ← full-size partial sum, needs AllReduce
```

这里有一个关键事实：AllReduce 的消息大小是 `total_tokens × hidden_size × dtype_size`，与 `tp_size` 无关。进入 AllReduce 时，tensor **并未**按 TP 切分，每个 rank 拿到的都是形状相同、数值不同的部分和。对于 `hidden_size=8192`、数据类型为 bf16 的 Nemotron-H，每次 AllReduce 搬运的数据量是 `total_tokens × 16 KB`。

标准的 Transformer 层包含**两个** AllReduce 点：一个在 attention 输出投影之后，一个在 MLP 的 down projection 之后。Nemotron-H 的混合架构引入了更多样化的层结构，其中的 Mamba 层、MoE 层和 Transformer 层都存在需要执行 AllReduce 的行并行投影。

---

## 3. 多 GPU LLM 推理中的通信优化机会

通信不只是一项必要开销，在分布式 LLM 推理中它往往是**最主要的瓶颈**。研究表明，在张量并行推理中，仅 AllReduce 一项就能占到端到端延迟的 30% 到 50% [[Meta Engineering Blog, 2025]](#12-参考文献)；同时，从 A100 到 B200，NVLink 带宽只提升了 3 倍，远落后于 Tensor Core 算力 7.2 倍的增幅 [[ParallelKittens, 2025]](#12-参考文献)。这一不断拉大的剪刀差让通信优化变得愈发紧迫。

本节按两种基本部署拓扑（节点内多卡与跨节点多机）系统梳理通信优化机会，分别讨论硬件约束、可用技术手段以及 TensorRT-LLM 的具体实现。

### 3.1 节点内：通过 NVLink/NVSwitch 互联的多块 GPU

在单台 DGX 或 HGX 节点内部，GPU 通过 NVSwitch 交叉开关经由 NVLink 通信。这是目前带宽最高、延迟最低的互联环境，但即便如此，通信耗时依然不可忽视，并且存在多条优化途径。

#### 3.1.1 优化 1：用直接 IPC Kernel 绕过 NCCL

**问题：** NCCL 是一个面向任意拓扑的通用库。在节点内 NVLink 通信场景下，通用性会带来额外代价：NCCL 需要通过内部缓冲区暂存数据、按多步 ring 或 tree 算法传输，还会引入库调用分发开销。

**优化方案：** TensorRT-LLM 的自定义 ONESHOT 和 TWOSHOT kernel 完全绕过 NCCL，利用 **CUDA IPC**（`cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle`）把每块 GPU 的显存映射到其他所有 GPU 的地址空间中。CUDA kernel 可以直接解引用指向远端 GPU 显存的指针，无需经过任何库中间层即可直接通过 NVLink 读写数据。

IPC 工作区在初始化阶段建立（`tensorrt_llm/_ipc_utils.py`）：

```python
# IPC is only available for intra-node GPUs
class IpcMemory:
    def open_ipc_memory(self):
        # cudaIpcGetMemHandle → share handle via MPI allgather → cudaIpcOpenMemHandle
        # Result: each GPU can directly access every other GPU's buffer
```

这一机制受拓扑检查保护：只要 TP 组内有任何对端位于另一台节点上，IPC 就会被禁用：

```cpp
// allreduceOp.cpp — inter-node forces P2P off
if (is_inter_node) {
    mIsP2PSupported = false;  // CUDA IPC requires same OS node
}
```

**实测效果：** 在 B200 的 decode 阶段（TP=4，64 个 token），自定义 IPC kernel 每次 AllReduce 仅耗时 7.9 到 12.7 µs，而同等消息大小下 NCCL 通常需要 20 到 50 µs。在单次调用延迟占主导的小消息场景（≤128 token）中，收益最为明显。

#### 3.1.2 优化 2：Kernel 融合（AllReduce + Residual + Norm + Quant）

**问题：** 即使 AllReduce 本身已经很快，紧随其后的残差相加、RMSNorm 以及可选的量化操作仍是独立的 CUDA kernel，每一个都会产生 HBM 读写往返和 kernel 启动开销。

**优化方案：** 把 AllReduce 之后的全部后处理操作融合进 AllReduce kernel 自身。数据从 NVLink IPC 缓冲区直接进入 GPU 寄存器，在寄存器内依次完成残差相加、RMSNorm 和 NVFP4 量化，最后一次性写回 HBM。这使得每层的 HBM 流量减少 50%（详见[第 6 节](#6-核心优化allreduce-与-rmsnorm-融合)）。

**实现方式：** 融合通过 C++ 模板元编程实现。七种融合模式被编译成各自独立的 kernel 实例化版本，在编译期用 `if constexpr` 静态选定，运行时零开销。融合算子以 float4（128 位）为单位处理数据：

```cpp
// allReduceFusionKernels.cu — fused operator applied to each data element
float4 sum_val = allreduce_sum<DType, NRanks>(vals);   // AllReduce (IPC reads)
fused_op(sum_val, tidx);                                // residual + norm + quant (registers)
```

**适用范围：** 该优化仅适用于节点内自定义 kernel（ONESHOT/TWOSHOT）。当 AllReduce 后端落到 NCCL（如大消息或跨节点场景）时，融合会退化为“伪融合（pseudo-fusion）”，即分别调用 `ncclAllReduce` 和 `residualRmsNorm` 两个独立 kernel。

#### 3.1.3 优化 3：NVSwitch 硬件组播（LDMC/STMC）

**问题：** 基于软件实现的 AllReduce（即便是自定义 IPC kernel）仍要求每块 GPU 显式向各对端发送数据：ONESHOT 在每个 rank 上产生 O(N) 的 NVLink 流量，TWOSHOT 虽然降到 O(1)，却需要两次显式软件 barrier。

**优化方案：** Hopper 及更新架构 GPU 搭配的 NVSwitch 支持硬件组播指令 **LDMC**（Load Multicast）和 **STMC**（Store Multicast）。单块 GPU 只需发射一条组播指令，NVSwitch 网络就会同时把操作扇出到所有对端 GPU，从而以**硬件级内存序保证**实现 O(1) 通信复杂度，无需软件 barrier。

TensorRT-LLM 通过两条路径使用该能力：

1. **NCCL_SYMMETRIC：** NCCL 的对称 kernel（`ncclSymkDevKernel_AllReduce_RSxLDMC_AGxSTMC`）在 reduce-scatter 阶段使用 LDMC，在 allgather 阶段使用 STMC。缓冲区通过 `ncclMemAlloc` + `ncclCommWindowRegister` 预先注册：

```cpp
// allreduceOp.cpp — empirically-tuned threshold for when registration is worthwhile
double const a = -4986.43478503;  // linear model fitted on GB200
double const b = 156716.52177552;
size_t minRegistrationThreshold = max(0, a * nRanks + b) * element_size;
```

2. **SYMM_MEM：** PyTorch 的对称内存 API 直接调用 `multimem_all_reduce_()`，这是离硬件最近的路径，但仅支持 `fusion_op=NONE`。

**权衡：** 硬件组播能提供最快的纯 AllReduce 速度，但无法顺带完成残差、归一化和量化等后处理。AutoTuner 会根据实际负载来决定取舍：在 decode（小消息）阶段 ONESHOT 融合胜出；在 prefill（大消息）阶段 NCCL_SYMMETRIC 组播胜出。具体拐点取决于工作负载，通过运行时基准测试确定。

#### 3.1.4 优化 4：GEMM-AllReduce 融合（消除 GEMM→AllReduce 拷贝）

**问题：** 在常规流水线中，GEMM（矩阵乘）先把输出写到 HBM，随后 AllReduce kernel 再把数据从 HBM 读出来发给对端。这个 `GEMM → HBM → AllReduce` 往返造成了不必要的带宽浪费。

**优化方案：** 把 GEMM 和 AllReduce 融合进同一个 kernel，使 GEMM 输出直接进入通信缓冲区，跳过 HBM 往返。TensorRT-LLM 在两个层面实现了这一思路：

1. **基于 CUTLASS 的 GEMM+AllReduce**（SM100+，Blackwell）：单个 CUTLASS kernel 完成矩阵乘后直接把输出写入 NVLS（NVLink SHARP）组播缓冲区。源码位于 `cpp/tensorrt_llm/kernels/cutlass_kernels/allreduce_gemm/`：

```python
# linear.py — fused GEMM+AllReduce requires SM≥100, NVFP4, row-parallel, NVLink
self.use_fused_gemm_allreduce = all([
    self.reduce_output, dtype_supported,
    in_features_aligned, out_features_aligned,
    device_supported,  # SM ≥ 100
    ipc_nvls_supported(),
])
```

2. **通过 torch.compile 启用的 User Buffers（UB）**：借助计算图模式匹配改写 `GEMM → AllReduce` 序列，让 GEMM 直接写入预先注册的 IPC 缓冲区。

**限制条件：** GEMM+AllReduce 融合需要显式开启 `TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED=1`，要求 SM100+（Blackwell）和 NVFP4 量化，并且与跨层的 AllReduce+norm 融合互斥（两者针对不同的优化维度）。

#### 3.1.5 优化 5：完成信号重叠

**问题：** 融合后的 AllReduce+norm kernel 执行完毕时，需要写入一个“完成信号（completion signal）”来更新用于下一轮迭代的三缓冲标志位。这次写入会与 kernel 的有效工作串行执行。

**优化方案：** `trigger_completion_at_end` 参数控制完成信号是在 kernel 结束时阻塞写入还是延后触发。设为 `False`（融合操作的默认值）时，完成信号的写入可以与下一层的计算重叠执行：

```cpp
// allReduceFusionKernels.cu — template parameter controls completion timing
if (trigger_completion_at_end)
    launch_oneshot_lamport<Pattern, DType, NRanks, Fp32Acc, true>(params, cfg);
else
    launch_oneshot_lamport<Pattern, DType, NRanks, Fp32Acc, false>(params, cfg);
```

此外，在 SM≥90（Hopper 及以上）架构上，TensorRT-LLM 还为融合 kernel 启用了**程序化流序列化**（`cudaLaunchAttributeProgrammaticStreamSerialization`），让相邻两次 kernel 启动之间能够实现更细粒度的重叠。

#### 3.1.6 优化 6：面向 PCIe 拓扑的低精度通信

**问题：** 并非所有多 GPU 系统都配备 NVLink。通过 PCIe 连接的 GPU（例如部分云端实例）互联带宽只有 NVLink 的 1/10 到 1/30（PCIe Gen5 约 64 GB/s，而 NVLink5 达 1.8 TB/s），标准 AllReduce 很快就会把 PCIe 带宽打满。

**优化方案：** LOWPRECISION 策略会在 P2P 通信前把数据量化为 FP8，归约完成后再反量化。这样能以极小的精度损失把互联流量砍掉约一半：

```cpp
// allreduceOp.cpp — LOWPRECISION activates only on PCIe-only topologies
bool isUsingLowPrecision(size_t message_size) const noexcept {
    return force_low_precision && !mIsNVLINKSupported && mIsP2PSupported
        && message_size >= 2 * 1024 * 1024;  // minimum 2 MB
}
```

位于 `customLowPrecisionAllReduceKernels.cu` 的专用 kernel 负责整条 `FP8 量化 → P2P 交换 → 反量化 → 归约` 流水线。

#### 3.1.7 优化 7：异构互联聚合

**问题：** 即使在配有 NVLink 的节点中，节点内集合通信执行期间，PCIe 和 RDMA 网卡的带宽仍处于闲置状态。

**优化方案：** 相关研究表明，把 NVLink、PCIe 和 RDMA 网卡聚合成统一的通信网络，并将 2% 到 22% 的流量卸载到未充分利用的互联通道上，可以在 8 卡 H800 系统上把 AllReduce 带宽提高 26% 到 27% [[FlexLink, 2025]](#12-参考文献)。TensorRT-LLM 目前尚未原生实现异构互联聚合，这是未来值得探索的优化方向。

### 3.2 跨节点：横跨多台服务器的 GPU

多节点推理面临截然不同的硬件约束。跨节点通信需要经过网络互联（InfiniBand、以太网，或 NVL72 上的 NVSwitch 网络），其延迟高于节点内 NVLink，带宽也更低。优化策略必须适配这种两级层次结构。

#### 3.2.1 拓扑检测基础

TensorRT-LLM 的策略选择始于拓扑检测。C++ 运行时会探测 TP 组内哪些 GPU 处于同一台物理节点，哪些跨越了节点边界：

```cpp
// allreduceOp.cpp — setGroupTopology()
std::set<int> local_group = getLocalGroup(mGroup);  // GPUs on same OS node
bool is_inter_node = (mGroup.size() != local_group.size());

if (is_inter_node) {
    // Probe NVLink within local subgroup
    // Probe MNNVL fabric across nodes
    mIsP2PSupported = false;    // CUDA IPC doesn't work across nodes
    mIsMNNVLSupported = mIsNVLINKSupported && allRanksMnnvlConnected;
}
```

Python 侧的 `Mapping` 类也提供了对应的判断：

```python
# mapping.py
def is_multi_node(self):
    return self.world_size > self.gpus_per_node
```

后续的每一项优化决策都以这份拓扑检测结果为基础。

#### 3.2.2 优化 1：MNNVL（多节点 NVLink AllReduce）

**问题：** 在 GB200 NVL72 系统上，TP 组经常跨越多个节点（例如 TP=8 跨越 2 个各含 4 块 GPU 的节点）。由于 CUDA IPC 无法跨节点工作，自定义的 ONESHOT/TWOSHOT kernel 无法启用；如果直接回退到标准 NCCL，又会错失节点间 NVSwitch 互联网络带来的优势。

**优化方案：** MNNVL（Multi-Node NVLink）策略使用 `ncclMemAlloc` 分配支持跨 NVSwitch 网络访问的组播内存，从而绕开 CUDA IPC 的单节点限制。MNNVL kernel 在这些由网络句柄管理的缓冲区上实现了类似 Lamport 协议的 one-shot/two-shot 流程：

```python
# ops.py — MNNVL activation conditions
@staticmethod
def is_mnnvl():
    return all([
        platform.machine() == "aarch64",          # GB200 Grace CPU
        mapping.is_multi_node(),                    # TP spans nodes
        MnnvlMemory.supports_mnnvl(),              # NVSwitch fabric available
        not mapping.has_cp(),                       # no context parallelism
    ])
```

MNNVL 对 `RESIDUAL_RMS_NORM` 支持真正的单 kernel 融合，但目前还不支持 NVFP4/FP8 量化融合（这属于代码实现缺口而非硬件限制，详见[第 10 节](#10-现有缺口权衡与未来方向)）。

**生效场景：** 仅在 TP 跨节点的 GB200 NVL72 系统上激活，这是目前唯一同时满足 aarch64、跨节点与 NVSwitch 互联网络条件的生产环境配置。

#### 3.2.3 优化 2：分层通信

**问题：** 如果跨节点采用扁平的 AllReduce，每块 GPU 都要与其他所有 GPU 通信，其中包括跨过较慢的机间网络，这会把宝贵的跨节点带宽浪费在原本可以先于节点内本地归约的数据上。

**优化方案：** 分层（多级）AllReduce 将整个操作拆成节点内和跨节点两个层面：

```
Hierarchical AllReduce:
  Phase 1: Intra-node reduce (fast NVLink, e.g., ONESHOT/TWOSHOT)
     Each node produces a single partially-reduced result

  Phase 2: Inter-node AllReduce (slower InfiniBand/NVSwitch fabric)
     One representative per node exchanges data across nodes

  Phase 3: Intra-node broadcast (fast NVLink)
     Result distributed within each node
```

NCCL 在检测到多节点拓扑时会自动在内部做分层拆解。NCCL 2.23 及以上版本引入的 PAT（Parallel Aggregated Trees）算法为多节点上的 ReduceScatter 和 AllGather 提供了对数级扩展能力 [[NCCL 2.23 Blog]](#12-参考文献)。TensorRT-LLM 没有自研分层方案，而是在多节点场景下交由 NCCL 内部的拓扑感知算法选择机制处理。

在 NCCL 之外的学术研究也展示了进一步的加速空间：**NVRAR**（基于 NVSHMEM 的递归倍增 AllReduce）在 128 KB 到 2 MB 的消息区间内把延迟降至 NCCL 的 1/3.6 到 1/1.9，在 Llama 3.1 405B 推理中实现了 1.72 倍的端到端 batch 延迟降低 [[NVRAR, 2025]](#12-参考文献)。

#### 3.2.4 优化 3：分离式服务（将 Prefill 与 Decode 拆分）

**问题：** Prefill（处理输入 prompt）与 decode（逐个生成 token）的计算特征截然不同。Prefill 是计算受限的（大尺寸 GEMM）；decode 是显存带宽受限的（每步计算量小，KV cache 访问占主导）。把两者混跑在同一批 GPU 上会导致硬件利用率偏低。

**优化方案：** 分离式服务（Disaggregated Serving）将 prefill 和 decode 部署到彼此独立的 GPU 池，通过高速 KV cache 传输机制衔接。Prefill 节点为 prompt 算完 KV cache 后，将其传输给负责生成的 decode 节点。

TensorRT-LLM 为分离式服务实现了多种传输后端：

```python
# tensorrt_llm/_torch/disaggregation/native/transfer.py
class TransferWorker:
    # Coordinates KV cache transfer between prefill and decode nodes
    # Backends: NIXL (default), UCX, MPI

# tensorrt_llm/_torch/disaggregation/nixl/agent.py
class NixlTransferAgent:
    # NIXL-based KV cache transfer
    # Supports push (prefill→decode) and pull (decode←prefill) modes
```

**NIXL**（NVIDIA Interconnect eXchange Library）是默认传输后端，同时支持 push 模式（prefill 主动推送 KV block）和 pull 模式（decode 按需拉取 KV block）。Push 模式能够将传输与计算重叠，相比 pull 模式将 TTFT 提升了 1.2 到 3.0 倍 [[NIXL, 2025]](#12-参考文献)。

由于 prefill 池和 decode 池通常部署在不同服务器上，KV cache 传输构成了主要的跨节点通信负载，这也使分离式服务成为一项关键的跨节点优化。传输过程可以按层流水化推进，不必等到整个 prefill 全部结束才开始发送。

#### 3.2.5 优化 4：网络层协议选择

**问题：** 不同网络架构（InfiniBand、RoCE、Slingshot、以太网）针对不同消息大小和通信模式有着各自最优的协议。

**优化方案：** NCCL 提供了多项网络层优化能力：

- **Direct NIC 支持**（NCCL 2.27）：允许 GPU 直接访问网络接口，无需经由 CPU 暂存即可打满网络带宽 [[NCCL 2.27 Blog]](#12-参考文献)。
- **GIN（GPU-Initiated Networking）**（NCCL 2.28）：允许 CUDA kernel 直接发起网络操作，消除由主机端发起同步带来的开销 [[NCCL 2.28 Blog]](#12-参考文献)。
- **UCX 传输层选择**：在分离式服务中，TensorRT-LLM 根据可用硬件选择 UCX 传输层（通过 `UCX_TLS` 配置）。

TensorRT-LLM 在这一层的主要职责是选出合适的 AllReduce 策略（经由 AutoTuner 或查找表），然后把网络层优化交给 NCCL 内部处理。唯一的例外是 MNNVL，它直接通过 `ncclMemAlloc` 和互联网络句柄在 NVSwitch 连接的多节点间绕开 NCCL 的通用网络路径。

### 3.3 通用优化（节点内与跨节点均适用）

#### 3.3.1 运行时 AutoTuning

**问题：** 最优的 AllReduce 策略取决于消息大小、硬件拓扑、GPU 架构代际，甚至具体的 NVLink/NVSwitch 固件版本。静态启发式规则很难覆盖所有变量。

**优化方案：** TensorRT-LLM 的 AutoTuner 会在运行时针对每一种输入形状对所有合法策略逐一测速，并缓存胜出的结果：

```python
# torch_custom_ops.py — AllReduceRunner enumerates and benchmarks tactics
def get_valid_tactics(self, ...):
    valid_strategies = [
        AllReduceStrategy.NCCL_SYMMETRIC.value,
        AllReduceStrategy.NCCL.value,
    ]
    if workspace_size <= max_workspace_size:
        valid_strategies.append(AllReduceStrategy.ONESHOT.value)
    if inputs[0].shape[0] >= self.tp_size:
        valid_strategies.append(AllReduceStrategy.TWOSHOT.value)
    return valid_strategies
```

AutoTuner 能够发现静态查找表遗漏的更优解。例如在 B200 TP=4、1024 token 的场景下，尽管 NCCL_SYMMETRIC 需要单独执行 norm kernel，但它的硬件组播仍然快过 TWOSHOT 融合。静态查找表会选 TWOSHOT，而 AutoTuner 能正确选出 NCCL_SYMMETRIC（这一点已在 nsys 实测中得到印证，见[第 9 节](#9-性能分析结果b200-实测表现)）。

**权衡：** 每种形状首次调用时会产生测速预热开销。若要获得确定性的 profiling 结果，可以通过设置 `TLLM_DISABLE_ALLREDUCE_AUTOTUNE=1` 关闭它。

#### 3.3.2 基于实测调优的策略查找表

当 AutoTuner 被关闭时，系统会查询按 SM 架构分代维护的静态查找表：

```cpp
// customAllReduceUtils.h — two tables, indexed by [TP][fusion_op][hidden_size][tokens]
AllReduceBestStrategyTableSM90   // H100 — profiled on H100 DGX
AllReduceBestStrategyTableSM100  // B200 — profiled on B200 DGX
```

核心结论是：完全相同的负载在不同硬件上对应的最优策略并不一样。H100 在 TP=8 时仅到 64 token 就会退回 NCCL（SM90 的 NVLink 扛不住 ONESHOT 的写放大），而 B200 在 TP=8 时直到 128 token 仍保持 ONESHOT（SM100 更快的 NVLink 明显推后了拐点）。

#### 3.3.3 作为策略边界的 Workspace 大小

默认 64 MiB 的 workspace（由 `TRTLLM_ALLREDUCE_FUSION_WORKSPACE_SIZE` 控制）在自定义 kernel 与 NCCL 之间划出了一条硬边界：

```
message_size = total_tokens × hidden_size × dtype_size

BF16, hidden=8192:
  4096 tokens: 4096 × 8192 × 2 = 64 MiB  → at the limit (custom kernel eligible)
  8192 tokens: 8192 × 8192 × 2 = 128 MiB → exceeds limit → NCCL fallback
```

在大并发 decode 场景（例如 8192 个并发请求）中，workspace 上限会迫使系统回退到 NCCL。通过环境变量调大 workspace 可以重新启用自定义 kernel，代价是占用更多 GPU 显存。

### 3.4 小结：优化全景

| 优化手段 | 适用范围 | 机制 | 收益 | TensorRT-LLM 状态 |
|-------------|-------|-----------|---------|----------------|
| **直接 IPC kernel** | 节点内 | 绕过 NCCL，直接解引用远端指针 | 小消息延迟降低 2 到 5 倍 | 已实现（ONESHOT/TWOSHOT） |
| **AllReduce + Norm 融合** | 节点内（自定义） | 单 kernel，数据留在寄存器 | HBM 流量减半，少 2 到 3 次启动 | 已实现 |
| **NVSwitch 组播** | 节点内 | LDMC/STMC 硬件指令 | O(1) 通信，最快纯 AllReduce | 已实现（NCCL_SYMMETRIC、SYMM_MEM） |
| **GEMM+AllReduce 融合** | 节点内 | GEMM 直接写入通信缓冲区 | 消除 GEMM→HBM→AR 拷贝 | 已实现（SM100+，需手动开启） |
| **完成信号重叠** | 节点内 | 延迟写入信号、流序列化 | 将信号写入与下一层计算重叠 | 已实现 |
| **低精度通信** | 节点内（PCIe） | FP8 量化后执行 P2P 交换 | PCIe 流量减半 | 已实现（LOWPRECISION） |
| **异构互联聚合** | 节点内 | 组合使用 NVLink + PCIe + NIC | 带宽提升 27% | 未实现（研究阶段） |
| **MNNVL** | 跨节点（NVL72） | 互联网络管理的组播缓冲区 | 无需 IPC 的跨节点原生 AllReduce | 已实现（仅 RESIDUAL_RMS_NORM） |
| **分层 AllReduce** | 跨节点 | 节点内先归约，再跨节点 AllReduce | 减少跨节点流量 | 由 NCCL 内部支持（PAT 算法） |
| **分离式服务** | 跨节点 | 拆分 prefill/decode 与 KV 传输 | GPU 利用率更高、流水线重叠 | 已实现（NIXL、UCX） |
| **网络层协议优化** | 跨节点 | Direct NIC、GPU 发起网络操作 | 跑满网络带宽 | 由 NCCL 2.27+/2.28+ 支持 |
| **运行时 AutoTuning** | 节点内与跨节点 | 按形状实测所有候选策略 | 自动找到硬件相关的最优解 | 已实现（默认开启） |
| **分 SM 静态查找表** | 节点内与跨节点 | 基于实测数据生成的静态表 | 回退快，无预热成本 | 已实现（SM90、SM100） |

---

## 4. 示例模型：Nemotron-H

[Nemotron-H](https://research.nvidia.com/labs/adlr/nemotronh/) 是 NVIDIA 推出的混合 Mamba-Transformer 模型家族，包含 8B、47B 和 56B 等参数规格。其核心设计在于用 Mamba 层替换了大部分自注意力层：Mamba 在生成阶段只需常量级状态内存（对比注意力机制随序列线性增长的 KV cache），在同等规模下实现了最高 3 倍于纯 Transformer 模型的推理速度 [[Nemotron-H Paper, 2025]](#12-参考文献)。

本文分析的最大版本 **Nemotron-H Ultra** 共有 108 层，由三种不同类型的层构成：

| 层类型 | 层数 | 子模块 | AllReduce 位置 |
|-----------|------:|---------------|-----------------|
| **Mamba** (M) | 48 | SSM mixer + MLP | 每层 1 次（MLP `down_proj` 之后） |
| **MoE** (E) | 48 | Attention + Mixture-of-Experts | 每层 1 次（MoE combine 之后） |
| **Transformer** (\*) | 12 | Attention + 稠密 MLP | 每层 2 次（`o_proj` 之后 + `down_proj` 之后） |

这意味着单次前向传播包含 **120 次以上的 AllReduce**，AllReduce 的优化效果直接左右整体推理延迟。

Nemotron-H 之所以特别适合用来演示 AllReduce 融合，是因为**全部三种层类型**都遵循同一套融合模式。尽管各自的计算 kernel 迥然不同（SSM 对比 attention、稠密 MLP 对比 MoE 路由），但它们在 mixer 之后接 residual 再接 norm 的结构完全一致。这种统一性让一套跨层融合策略就能覆盖整个模型。

---

## 5. TensorRT-LLM 中的 AllReduce 策略

TensorRT-LLM 内置了丰富的 AllReduce 策略，分别针对不同的消息大小、硬件拓扑和融合需求进行了优化。策略枚举同时定义在 Python（`tensorrt_llm/functional.py`）和 C++（`customAllReduceKernels.h`）两侧：

```cpp
enum class AllReduceStrategyType : int8_t {
    NCCL = 0, MIN_LATENCY = 1, UB = 2, AUTO = 3,
    ONESHOT = 4, TWOSHOT = 5, LOWPRECISION = 6, MNNVL = 7, NCCL_SYMMETRIC = 8,
};
// SYMM_MEM = 9 exists as a Python-level strategy
```

### 5.1 策略概览

| 策略 | 通信机制 | 真融合 | 硬件/软件前提 | 最佳适用场景 |
|----------|------------------------|:-----------:|----------|----------|
| **ONESHOT** | IPC 推送（Lamport 协议） | 是 | NVLink + P2P | Decode（≤128 token） |
| **TWOSHOT** | IPC reduce-scatter + allgather | 是 | NVLink + P2P | Decode/Prefill（129 到 4K token） |
| **MIN_LATENCY** | 自动选择 ONESHOT 或 TWOSHOT | 是 | NVLink + P2P | 通用自定义 kernel |
| **NCCL** | NCCL 库（ring/tree） | 否 | 任意拓扑 | 大消息、通用兜底 |
| **NCCL_SYMMETRIC** | NCCL + 窗口注册 | 否 | 优先 NVLink | NVLink 上的大消息 |
| **SYMM_MEM** | PyTorch MULTIMEM 指令 | 否 | SM ≥ 9.0，4 到 8 块 GPU | 纯 AllReduce（无融合） |
| **MNNVL** | NVLink 硬件组播 | 部分 | GB200 NVL72、跨节点 | 多节点 NVLink |
| **UB** | User Buffers（零拷贝） | 自带 kernel | torch.compile，SM ≥ 9.0 | GEMM→AllReduce 重叠 |
| **AUTO** | 运行时自动选优 | 视选中策略而定 | 无 | 默认项，推荐使用 |

下面逐一展开介绍这些策略。

### 5.2 自定义 IPC Kernel：ONESHOT 与 TWOSHOT

这是 TensorRT-LLM 自行编写的 CUDA kernel，彻底绕过 NCCL，借助 **IPC 映射的 GPU 显存**在 NVLink 上进行 GPU 间直接通信。它们也是唯一支持**真正单 kernel 融合**的策略，即在单次 `cudaLaunchKernelEx` 调用中一并完成 AllReduce、残差相加、RMSNorm 以及可选的量化操作。

#### 5.2.1 ONESHOT：Lamport 协议

ONESHOT kernel 采用了一种无 barrier 的同步机制，灵感来自 Lamport 在并发读写领域的经典论文 [[Lamport, 1977]](#12-参考文献)。其核心思想是：不用显式同步栅栏（barrier），而是用**哨兵值（sentinel value）**来判断数据是否已经到达。

**算法流程：**

```
ONE KERNEL LAUNCH
│
├── PHASE 1: Push (no barrier — just write)
│   Each rank writes its full tensor to ALL ranks' IPC buffers.
│   Rank 0 → buffer[0], buffer[1], ..., buffer[N-1]
│   Rank 1 → buffer[0], buffer[1], ..., buffer[N-1]
│   ... (all ranks in parallel)
│
│   After push, Rank 0's LOCAL buffer contains:
│   slot[0]: [data from Rank 0]  ← local write
│   slot[1]: [data from Rank 1]  ← arrived over NVLink
│   slot[2]: [data from Rank 2]  ← arrived over NVLink
│   slot[3]: [data from Rank 3]  ← arrived over NVLink
│
├── PHASE 2: Spin-wait + Sum + Fuse (no barrier)
│   Each thread polls its LOCAL buffer:
│     while (slot[r] == NEGATIVE_ZERO_SENTINEL) { }   // spin until data arrives
│   Sums all N slots (local reads only — no NVLink traffic)
│   Applies fused post-processing: residual add → RMSNorm → optional quant
│
└── Done (update triple-buffer flag)
```

**同步机制：** 工作区缓冲区预先填充了**负零**（IEEE 754 float32 下的 `0x80000000`）作为哨兵值。当某个 rank 把真实数据写入对端缓冲区时，哨兵值会被覆盖。接收端 rank 的线程通过 volatile load 自旋轮询每个槽位，直到哨兵值消失，说明真实数据已就位。全过程没有 barrier，没有原子操作，也不经过 NCCL。

**三缓冲（Triple-buffering）：** 为避免 ABA 问题（即新一轮的数据被误认成上一轮残留的数据），实现中轮换使用 3 组缓冲槽。每次 kernel 调用使用 `flag_value % 3`，并清理 `(flag_value + 2) % 3`。对应的 workspace 显存开销为 `3 × N × max_tokens × hidden_size × sizeof(dtype)`。

**NVLink 流量：** 每个 rank 都要把完整数据写到其余 `N-1` 个远端 rank 的缓冲区中。每个 rank 的总写入量为 `(N-1) × D`（其中 `D = total_tokens × hidden_size × dtype_size`）。这种 **O(N) 写放大**正是 ONESHOT 的根本权衡所在。

**为何在小消息上胜出：** 对于 1 个 decode token、`hidden_size=8192` 的 bf16 数据，`D = 16 KB`。在 900 GB/s 的 NVLink 带宽下，传输 16 KB 仅需约 18 ns。即便加上 TP=8 带来的 8 倍写放大，总量也只有 128 KB，耗时约 0.14 µs，与 kernel 启动开销相比几乎可以忽略。得益于无 barrier 设计，每个线程只要自己的数据一到就可以立刻开始后续计算，没有任何全局同步停顿。

#### 5.2.2 TWOSHOT：显式 Barrier 的 Reduce-Scatter + AllGather

TWOSHOT kernel 沿用经典的 `reduce-scatter → allgather` 两段式拆解，但全部放进**同一个 CUDA kernel** 中，并使用基于标志位的 barrier 完成同步。

**算法流程：**

```
ONE KERNEL LAUNCH
│
├── PHASE 1: Write own data to own buffer (local write, no NVLink)
│
├── ★ BARRIER 1 ★ (flag-based acquire/release, all ranks must reach)
│
├── PHASE 2: Reduce-scatter
│   Tokens partitioned: Rank 0 → tokens[0..T/N-1], Rank 1 → tokens[T/N..2T/N-1], ...
│   Each rank reads its assigned chunk from ALL N ranks' buffers (NVLink reads)
│   Sums them, writes partial results to ALL N ranks' buffers (NVLink writes)
│
├── ★ BARRIER 2 ★
│
├── PHASE 3: AllGather + Fuse
│   Each rank reads ALL reduced chunks from LOCAL buffer (no NVLink)
│   Applies fused post-processing: residual add → RMSNorm → optional quant
│
└── Done (update barrier flag)
```

**同步机制：** 两次显式 barrier 借助 PTX 的 `st.global.release.sys` 和 `ld.global.acquire.sys` 指令实现，为跨 GPU 的内存访问提供严格的内存序保证。

**与 ONESHOT 的 NVLink 流量对比：**

| 指标 | ONESHOT | TWOSHOT |
|--------|---------|---------|
| 每 rank 远端 NVLink 写流量 | `(N-1) × D` | `(N-1) × D/N` |
| 每 rank 远端 NVLink 读流量 | 0（读本地） | `(N-1) × D/N` |
| 全部 rank 总 NVLink 流量 | `N × (N-1) × D` | `2 × (N-1) × D` |
| 写放大倍数 | O(N) | O(1) |

以 TP=8、`D=2 MB` 为例：ONESHOT 产生的总 NVLink 流量高达 112 MB，而 TWOSHOT 只有 28 MB（少了 4 倍）。

**为何在大消息上胜出：** 当 token 数超过约 128 时，ONESHOT 的 O(N) 写放大会迅速逼近 NVLink 带宽上限。在 512 token、TP=8 的情况下（`D = 512 × 8192 × 2 = 8 MB`），ONESHOT 所有 rank 加起来要写 448 MB。此时 TWOSHOT 两次 barrier 同步的开销（总计约 2 到 10 µs）与省下的带宽时间相比微不足道。另外，ONESHOT 每个 rank 需要 `N × D` 的缓冲空间，会比 TWOSHOT 更快触及默认 64 MiB 的 workspace 上限。

**经验拐点**设定在 `kOneShotMaxToken = 128`：

```cpp
// allReduceFusionKernels.h
static constexpr int kOneShotMaxToken = 128;
```

元策略 `MIN_LATENCY` 会根据这一阈值在二者间自动切换：

```cpp
// allreduceOp.cpp
allreduce_fusion_params.use_oneshot = seq_len <= kOneShotMaxToken
    || hidden_size < static_cast<int64_t>(tp_size);
```

### 5.3 基于 NCCL 的策略：NCCL、NCCL_SYMMETRIC、SYMM_MEM

这三种策略都用到了 NVIDIA 的多 GPU 硬件能力，但位于不同的软件栈层级，抽象粒度也不同：

```
                     ┌──────────────────────────────────┐
  SYMM_MEM           │  PyTorch symmetric memory API     │ ← PyTorch manages buffers
                     │  multimem_all_reduce_() directly  │ ← calls MULTIMEM HW instruction
                     └──────────────────────────────────┘
                     ┌──────────────────────────────────┐
  NCCL_SYMMETRIC     │  NCCL library                     │ ← NCCL manages allreduce
                     │  ncclMemAlloc + Window Register   │ ← NCCL-managed symmetric buffers
                     │  ncclAllReduce() — may use MULTIMEM internally
                     └──────────────────────────────────┘
                     ┌──────────────────────────────────┐
  NCCL (plain)       │  NCCL library                     │ ← NCCL manages everything
                     │  Regular cudaMalloc buffers       │ ← NCCL stages through internal bufs
                     │  ncclAllReduce() — ring/tree algo │
                     └──────────────────────────────────┘
```

#### NCCL（标准模式）

通用兜底方案。直接对普通 GPU tensor 调用 `ncclAllReduce()`，由 NCCL 把数据拷贝进内部缓冲区并运行 ring 或 tree 算法。它适用于任何拓扑（NVLink、PCIe、InfiniBand、以太网），没有额外的初始化注册成本，但内部暂存会引入隐性延迟。

当请求了融合算子（例如 `RESIDUAL_RMS_NORM`）时，AllReduce 与 norm 会作为**两个独立的 kernel** 先后运行，这就是前文提到的“伪融合”：运行时先分发 `ncclAllReduce()`，再调用独立的 `residualRmsNorm` kernel。归约后的中间 tensor 必须在两次 kernel 之间经由 HBM 落盘再读出。

#### NCCL_SYMMETRIC

这是 [NCCL 2.27](https://developer.nvidia.com/blog/enabling-fast-inference-and-resilient-training-with-nccl-2-27) 引入的能力，核心是“窗口注册（window registration）”：缓冲区通过 `ncclMemAlloc` 分配并用 `ncclCommWindowRegister()` 注册。这相当于告知 NCCL，该缓冲区可由所有 rank 通过 NVSwitch 直接访问，使 NCCL 得以跳过内部暂存，并在条件允许时直接调用硬件组播（LDMC/STMC）。

代价在于需要一次显式 `memcpy`，把用户输入拷贝进已注册的窗口缓冲区。系统通过一条基于实测拟合的启发式阈值来判断这笔拷贝是否划算：

```cpp
// allreduceOp.cpp — linear model fitted on GB200
double const a = -4986.43478503;
double const b = 156716.52177552;
size_t minRegistrationThreshold = max(0, a * nRanks + b) * element_size;
// TP=2: ~293 KB, TP=4: ~273 KB, TP=8: ~234 KB
```

消息小于该阈值时，窗口拷贝和注册开销大于收益，行为与标准 NCCL 一致。

在 NVL8 系统上，NCCL_SYMMETRIC 最多可将**小消息延迟降低至原来的 1/9**，并将**中等消息的吞吐提高 2.5 倍** [[NCCL 2.27 Blog]](#12-参考文献)。

#### SYMM_MEM（PyTorch Symmetric Memory + MULTIMEM）

完全绕过 NCCL。通过 PyTorch 的 `torch.distributed._symmetric_memory` API 分配支持组播的内存，再调用 `torch.ops.symm_mem.multimem_all_reduce_()`，直接在 NVSwitch 网络上发射 MULTIMEM 硬件指令。

MULTIMEM 是最贴近硬件的方案。它在**单次硬件操作**中原子性地完成跨 GPU 读取、求和与写回，复杂度为 O(1)，既不需要 barrier，也不依赖软件通信算法：

| 策略 | 机制 | 复杂度 |
|----------|-----------|-----------|
| NCCL | Ring/tree 算法 | O(N) 步 |
| ONESHOT | 全量推送 + 自旋等待 | O(N) 写放大 |
| TWOSHOT | Reduce-scatter + allgather | O(1) 放大，2 次 barrier |
| **SYMM_MEM** | `multimem_all_reduce_()` | **O(1)，无 barrier，纯硬件** |

**关键局限：** SYMM_MEM 仅支持 `fusion_op=NONE`。MULTIMEM 是一条硬件归约指令，只能做数值累加，并不具备后处理的概念，因此无法顺带完成残差相加、RMSNorm 或 FP4 量化。当调用方要求融合操作时，SYMM_MEM 会被**直接跳过**：

```python
# AllReduce.forward()
if self.symm_mem_allreduce and all_reduce_params.fusion_op == AllReduceFusionOp.NONE:
    return self.symm_mem_allreduce(input)       # ← used for plain allreduce
elif self.symm_mem_allreduce and all_reduce_params.fusion_op != AllReduceFusionOp.NONE:
    pass  # ← SKIPPED, falls through to NCCL/custom kernel path
```

在开启 `fuse_allreduce_norm=True` 的 Nemotron-H 中，每一层的 AllReduce 都带有 `fusion_op=RESIDUAL_RMS_NORM` 或某种量化变体，因此模型各层完全不会走到 SYMM_MEM。也就是说，当 AllReduce+norm 融合处于开启状态时，启用 SYMM_MEM 并不会带来收益。

### 5.4 多节点 NVLink：MNNVL

MNNVL（Multi-Node NVLink）面向 GB200 NVL72 这类系统，此时一个 TP 组会横跨多个经 NVSwitch 网络互联的操作系统节点。在这种环境下，ONESHOT/TWOSHOT 所依赖的 CUDA IPC 无法跨节点生效，因为不同节点上的 GPU 之间不存在共享虚拟地址空间。

MNNVL 改用 `ncclMemAlloc` 配合 NVSwitch 互联网络句柄来替代 CUDA IPC。它的 kernel 采用了与自定义 IPC kernel 类似的 Lamport 风格 one-shot/two-shot 结构：

- 支持 `RESIDUAL_RMS_NORM` 的真正融合；
- **不支持** NVFP4 或 FP8 量化融合（实现缺口，见[第 10 节](#10-现有缺口权衡与未来方向)）；
- 仅在配备 NVSwitch 互联网络的跨节点 aarch64（Grace CPU）平台上启用。

在生产环境中，MNNVL 的典型激活配置就是跨 2 个节点运行 TP=8 的 GB200 NVL72。

### 5.5 User Buffers（UB）：从 GEMM 到 AllReduce 的零拷贝

UB 走了另一条思路：它不把重心放在优化 AllReduce kernel 自身，而是消除 GEMM 输出到通信缓冲区之间的那次拷贝。

标准 ONESHOT/TWOSHOT 的数据路径是：

```
GEMM output → HBM → read into kernel → push to IPC buffers
```

采用 UB 之后变为：

```
GEMM output → directly written to pre-registered IPC buffer → AllReduce from there
```

这一优化依靠 `torch.compile` 的计算图模式匹配实现：编译器在计算图中识别 `GEMM → AllReduce` 序列，并将其改写为让 GEMM 直接写入 User Buffer。UB 拥有自带的融合 kernel，支持残差相加、RMSNorm 以及 NVFP4 量化。

**UB 要求开启 torch.compile** 且 `pp_size==1`，并且与本文重点分析的跨层融合方案**互斥**。跨层融合会关闭每层自带的 AllReduce（`enable_allreduce=False`），这会破坏 `torch.compile` 需要匹配的 `GEMM → AllReduce` 图模式。两种路线分别适合不同的部署形态：

| 部署场景 | 推荐方案 |
|-----------|---------------------|
| Eager 模式（不用 torch.compile） | 跨层融合路径 |
| torch.compile + PP=1 | 非跨层融合路径 + UB |
| PP > 1 | 跨层融合路径（唯一可行方案） |

### 5.6 策略对比总结

针对最常见的 `RESIDUAL_RMS_NORM` 融合模式，各策略的实际执行行为对比如下：

| 策略 | 实际执行行为 | Kernel 启动次数 | 数据路径 |
|----------|-------------|:--------------:|-----------|
| **ONESHOT** | 单个融合 kernel | **1** | IPC 推送 → 寄存器求和 → 残差 → norm → 写回 |
| **TWOSHOT** | 单个融合 kernel | **1** | Reduce-scatter → barrier → allgather → 残差 → norm → 写回 |
| **MNNVL** | 单个融合 kernel | **1** | 组播推送 → 寄存器求和 → 残差 → norm → 写回 |
| **UB** | 自带融合 kernel | **1** | GEMM → UB → allreduce + 残差 + norm → 写回 |
| **NCCL** | 先 AllReduce 再 norm | **2 到 3** | `ncclAllReduce` → HBM → `residualRmsNorm` → HBM |
| **NCCL_SYMMETRIC** | 更快的 AllReduce 再 norm | **2 到 3** | Symmetric allreduce → HBM → `residualRmsNorm` → HBM |
| **SYMM_MEM** | 融合场景下被跳过 | **N/A** | 仅处理 `fusion_op=NONE` |

---

## 6. 核心优化：AllReduce 与 RMSNorm 融合

### 6.1 为什么融合有效：显存带宽视角

AllReduce、残差相加和 RMSNorm 在 GPU 上都是典型的**显存带宽受限**算子，每搬运 1 字节数据只做很少的算术运算。如果拆成独立的 CUDA kernel 运行，每个 kernel 都要把完整 tensor 从 HBM 读入一遍，做一点点计算，再写回 HBM。

**未融合时（3 到 4 个独立 kernel）：**

```
HBM → [AllReduce kernel] → HBM → [Residual Add kernel] → HBM → [RMSNorm kernel] → HBM
       ↑ read    ↓ write    ↑ read        ↓ write         ↑ read       ↓ write
                          6 HBM transactions total
```

**融合后（1 个 kernel）：**

```
HBM → [AllReduce + Residual + RMSNorm + optional Quant] → HBM
       ↑ read                                     ↓ write
                     2 HBM transactions total
```

融合 kernel 在整条处理流程中把中间数据留在 **GPU 寄存器**里。数据从 IPC 通信缓冲区直接载入寄存器，依次做完残差相加、RMSNorm 和可选的量化，最后只向 HBM 写回一次。

收益来自三个方面：

1. **省去多余的 HBM 往返。** 当 `hidden_size=8192`、数据类型为 bf16 时，省掉一次往返意味着每个 token 节省 `8192 × 2 = 16 KB` × 2（一读一写）= 32 KB。融合 kernel 直接省去了 2 到 3 次这样的往返。

2. **减少 kernel 启动开销。** 每次 CUDA kernel 启动大约有 5 到 10 µs 开销。在 108 层模型上，每层减少 2 到 3 次启动，单次前向传播就能省下 216 到 324 µs。

3. **Kernel 内部的通信与计算重叠。** 在 ONESHOT Lamport kernel 中，残差相加和 RMSNorm 会*随着对端 GPU 数据到达而立即执行*，让通信与后处理在同一个 kernel 内自然重叠。

### 6.2 在 Nemotron-H 中的工作方式

这里的融合采用了一种**跨层（cross-layer）**结构：不再让每一层自己做完 AllReduce 再接本层 norm，而是由下一层的 `pre_allreduce` 负责把**上一层** mixer 的输出做 AllReduce，并直接与当前层的 norm 融合成一个 kernel。

**融合前（逐层模式）：**

```
Layer N:
  mixer forward → AllReduce → residual add → RMSNorm → output

Layer N+1:
  mixer forward → AllReduce → residual add → RMSNorm → output
```

**融合后（跨层模式）：**

```
Layer N:
  mixer forward → (unreduced partial sum, skip AllReduce)

Layer N+1:
  pre_allreduce [AllReduce(Layer N output) + residual + RMSNorm] → mixer forward → ...
```

第 0 层跳过 `pre_allreduce`（embedding 输出本来就已是完整归约好的状态）。最后一层之后配有 `final_allreduce`，负责把最后一层的输出与最终 norm 融合处理。

所有类型的 mixer 都按同一套约定接入：
- **Mamba / MLP 层**：在初始化阶段关闭自带的 AllReduce（`reduce_output=False`）；
- **Transformer / MoE 层**：在前向阶段关闭自带的 AllReduce（`AllReduceParams(enable_allreduce=False)`）。

该逻辑实现在 Nemotron-H 模型类（`modeling_nemotron_h.py`）中：

```python
# At init time:
if self.fuse_allreduce_norm and layer_idx > 0:
    self.pre_allreduce = AllReduce(mapping, strategy)

# At forward time:
if hasattr(self, 'pre_allreduce'):
    if norm.is_nvfp4:
        fusion_op = AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4
    else:
        fusion_op = AllReduceFusionOp.RESIDUAL_RMS_NORM

    all_reduce_params = AllReduceParams(
        fusion_op=fusion_op,
        residual=residual,
        norm_weight=norm.weight,
        eps=norm.variance_epsilon,
    )
    result = self.pre_allreduce(hidden_states, all_reduce_params=all_reduce_params)

# Tell mixer to skip its own AllReduce:
mixer_kwargs['all_reduce_params'] = AllReduceParams(enable_allreduce=False)
```

### 6.3 融合 Kernel 内部实现

这里的融合 kernel 并不是把两个独立 kernel 简单“粘在一起”，而是由 C++ 编译器借助模板元编程生成的**单个整体 CUDA kernel**，同时包含 AllReduce 通信和全部后处理计算。

#### 启动路径

```
Python: AllReduce.forward(fusion_op=RESIDUAL_RMS_NORM)
  → C++: allreduceOp.run()
    → selectImplementation() → ONESHOT
    → runFusionAllReduce():
        1. Allocate output tensors (norm_out, residual_out)
        2. Fill AllReduceFusionParams with ALL pointers
        3. Set params.pattern = kARResidualRMSNorm
        4. Call allreduce_fusion_op(params)
          → Macro dispatch: DISPATCH_RANKS(4) → DISPATCH_DTYPE(bf16) → DISPATCH_PATTERN
          → allreduce_fusion_kernel_launcher<kARResidualRMSNorm, bf16, 4, false>(params)
            → cudaLaunchKernelEx(&cfg, allreduce_fusion_kernel_oneshot_lamport<...>, params)
                                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                                       ONE cudaLaunchKernelEx — ONE __global__ function
```

#### 基于模板的融合：`FusedOp<Pattern, DType>`

模板参数 `Pattern`（例如 `kARResidualRMSNorm`）通过 `if constexpr` 控制哪些操作会被编译进 kernel。这些条件全部在编译期求值，运行时没有任何分支开销：

```cpp
__device__ __forceinline__ void operator()(float4 val, int token_id) {
    // Step 1: Residual add (compiled-in if Pattern requires it)
    if constexpr (HasResidual<Pattern>) {
        val = add128(val, residual);
        if constexpr (HasResidualOut<Pattern>)
            store(residual_out, val);
    }

    // Step 2: RMSNorm (compiled-in if Pattern requires it)
    if constexpr (HasRMSNorm<Pattern>) {
        val = rms_norm(val, gamma);
        if constexpr (HasNormOut<Pattern>)
            store(norm_out, val);
    }

    // Step 3: Quantize (compiled-in if Pattern requires it)
    if constexpr (GetQuantType<Pattern> == QuantType::kFP4)
        quantize_and_store_fp4(val);
    else if constexpr (GetQuantType<Pattern> == QuantType::kFP8)
        quantize_and_store_fp8(val);
}
```

对于 `kARResidualRMSNorm`，编译期 trait 为 `{HasResidual=true, HasResidualOut=true, HasRMSNorm=true, HasNormOut=true, QuantType=kNone}`。编译器最终生成的代码就是顺序执行的 `残差相加 → 写出残差 → RMSNorm → 写出 norm 结果`，量化相关分支会被完全裁掉。

在 kernel 主循环中，做完 AllReduce 求和之后立刻调用这个 `FusedOp`：

```cpp
// Inside the ONESHOT kernel
float4 sum_val = allreduce_sum<DType, NRanks>(vals);   // AllReduce sum
fused_op(sum_val, tidx);                                // residual + norm + quant
```

代码库中共有七种融合模式被编译成独立的 kernel 实例：

| 模式 | 包含的操作 | 使用场景 |
|---------|-----------|----------|
| `kAllReduce` | 仅 AllReduce | 普通归约，无融合 |
| `kARResidualRMSNorm` | AR + Residual + Norm | 标准融合路径 |
| `kARResidualRMSNormFP8Quant` | AR + Residual + Norm + FP8 | FP8 量化模型 |
| `kARResidualRMSNormFP4Quant` | AR + Residual + Norm + NVFP4 | NVFP4 量化模型 |
| `kARResidualRMSNormOutFP8Quant` | AR + Residual + Norm（输出）+ FP8 | 同时输出 norm 结果与 FP8 |
| `kARResidualRMSNormOutFP4Quant` | AR + Residual + Norm（输出）+ NVFP4 | MoE 层（路由需要 bf16 norm 输出） |
| `kARRMSNorm` | AR + Norm（无残差） | 特殊场景 |

### 6.4 显存流量分析

以 `hidden_size=8192`、bf16（单 token 数据量 `8192 × 2 = 16 KB`）为例给出具体数字：

**未融合路径（NCCL + 独立 kernel）：**

| Kernel | HBM 读取 | HBM 写入 |
|--------|-----------|------------|
| `ncclAllReduce` | 16 KB（partial_sum） | 16 KB（reduced） |
| `residualRmsNorm` | 16 KB（reduced）+ 16 KB（residual） | 16 KB（norm_out）+ 16 KB（new_residual） |
| **单 token 合计** | **48 KB** | **48 KB** |
| **HBM 总流量** | | **96 KB** |

**融合路径（ONESHOT，数据保留在寄存器）：**

| Kernel | HBM 读取 | HBM 写入 |
|--------|-----------|------------|
| `oneshot_lamport<kARResidualRMSNorm>` | 16 KB（residual） | 16 KB（new_residual）+ 16 KB（norm_out） |
| **单 token 合计** | **16 KB** | **32 KB** |
| **HBM 总流量** | | **48 KB** |

*（`partial_sum` 和归约后的 `reduced` tensor 全程不落盘 HBM，只在 IPC 缓冲区与寄存器之间流转。）*

**节省幅度：每个 token 的 HBM 流量从 96 KB 降到 48 KB，减少 50%。**

在一个 batch=64、108 层的 decode 前向传播中：
- 单次前向节省显存流量：`(96 - 48) × 64 × 108 = 331,776 KB ≈ 324 MB`；
- 同时减少 `108 × 2 = 216` 次 kernel 启动（按每次约 5 到 10 µs 计，省下约 1 到 2 ms）。

### 6.5 NVFP4 量化融合

在 Blackwell GPU 上推理时经常会开启 NVFP4 量化，此时融合还可以再往前推一步。原本未融合的路径需要 3 个独立 kernel：

```
ncclAllReduce → residualRmsNorm → fp4_quantize   (3 kernels, 3 HBM round-trips)
```

融合 kernel 则一次性完成：

```
allreduce → residual add → RMSNorm → NVFP4 quant   (1 kernel, data in registers)
```

量化步骤（`kARResidualRMSNormFP4Quant`）直接在寄存器里把 bf16 的 norm 结果转成 NVFP4 格式再写入 HBM，相比 `RESIDUAL_RMS_NORM` 模式又多省掉一次 kernel 启动和一次 HBM 往返。

在开启 NVFP4 的 Nemotron-H 中，不同层按需求选用不同模式：
- **Mamba / MLP 层**（Pattern 3）：`kARResidualRMSNormFP4Quant`，norm 输出直接以 NVFP4 格式喂给下一层；
- **MoE 层**（Pattern 5）：`kARResidualRMSNormOutFP4Quant`，因为 MoE 路由器还需要 bf16 精度的 norm 输出，所以同时产出 bf16 和 NVFP4 两份输出；
- **Transformer 层**（Pattern 1）：`kARResidualRMSNorm`，对接非 NVFP4 路径。

---

## 7. 策略选择：从 AUTO 到合适的 Kernel

### 7.1 两层决策流程

当 `allreduce_strategy=AUTO`（默认配置）时，策略选择分为**两层**：先由 Python 侧做高优先级分发，再由 C++ 侧做出最终决定。

**第一层：Python（`ops.py` 中的 `AllReduce.forward()`）**

```python
# Priority 1: Try SYMM_MEM (only if fusion_op is NONE)
if self.symm_mem_allreduce and fusion_op == NONE:
    return self.symm_mem_allreduce(input)            # MULTIMEM hardware

# Priority 2: Try MNNVL (only if multi-node NVLink)
if self.mnnvl_allreduce:
    result = self.mnnvl_allreduce(input, all_reduce_params)
    if result is not None:
        return result                                 # handles NONE and RESIDUAL_RMS_NORM

# Priority 3: Fall through to C++ allreduceOp
output = torch.ops.trtllm.tunable_allreduce(input, ..., strategy=AUTO, ...)
```

**第二层：C++（`allreduceOp.cpp`）**

C++ 层会通过 **AutoTuner**（默认）或**静态查找表**选定最终执行的策略。

### 7.2 静态查找表

代码库中维护了两张基于实测数据整理的查找表：`AllReduceBestStrategyTableSM90`（H100）和 `AllReduceBestStrategyTableSM100`（B200/GB200），按以下四个维度索引：

```cpp
tp_index         = log2(tp_size) - 1         // TP=2→0, TP=4→1, TP=8→2
fusion_op_index  = mapFusionOpToIndex[op]     // NONE→0, RMS_NORM→1, FP8→2, NVFP4→3
hidden_size_index = log2(hidden_size) - 7     // 128→0, 256→1, ..., 8192→6
num_token_index  = log2(num_tokens)           // 1→0, 2→1, 4→2, ..., 8192→13
```

表中的每个条目对应 `4=ONESHOT`、`5=TWOSHOT` 或 `0=NCCL`。

**示例：SM100（B200），RESIDUAL_RMS_NORM，bf16，hidden=8192：**

| Token 数 | TP=2 | TP=4 | TP=8 |
|-------:|:----:|:----:|:----:|
| 1 | ONESHOT | ONESHOT | ONESHOT |
| 16 | ONESHOT | ONESHOT | ONESHOT |
| 64 | ONESHOT | ONESHOT | ONESHOT |
| 128 | ONESHOT | ONESHOT | ONESHOT |
| 256 | ONESHOT | **TWOSHOT** | **TWOSHOT** |
| 512 | ONESHOT | **TWOSHOT** | **TWOSHOT** |
| 1K | ONESHOT | **TWOSHOT** | **TWOSHOT** |
| 4K | **NCCL** | **NCCL** | **TWOSHOT** |
| 8K | **NCCL** | **NCCL** | **NCCL** |

从中可以看出一个清晰的现象：B200（SM100）对自定义融合 kernel 的使用区间比 H100（SM90）宽得多。在 H100 TP=8 上，查找表在 64 token 时就回退到了 NCCL，因为 ONESHOT 的 8 倍写放大在 SM90 较低的 NVLink 带宽下失去竞争力；而 B200 的 NVLink 带宽翻倍（1.8 TB/s 对比 0.9 TB/s），大幅推后了这一拐点。

### 7.3 AutoTuner

开启 AutoTuner（默认行为）时，它会**完全绕过静态查找表**。`tunable_allreduce` 会创建一个 `AllReduceRunner`，在运行时按输入形状对所有合法策略进行基准测速：

1. 枚举候选策略：始终包含 `NCCL` 和 `NCCL_SYMMETRIC`；如果消息大小不超过 workspace 上限，加入 `ONESHOT`；如果 `tokens ≥ tp_size`，加入 `TWOSHOT`。
2. 调用 `AutoTuner.choose_one()` 实测各个候选策略，并按输入形状缓存最优者。
3. 把胜出策略**直接**传给 C++ kernel，跳过 `selectImplementation()`。

与静态查找表不同，AutoTuner 的候选集合里包含 `NCCL_SYMMETRIC`。这一点很关键，因为在中大消息场景下，借助 NVSwitch 硬件组播的 NCCL_SYMMETRIC 往往能跑赢自定义融合 kernel。

**权衡：** 每种形状首次执行时都需要一段测速预热时间。在调试或性能分析阶段，可以设置 `TLLM_DISABLE_ALLREDUCE_AUTOTUNE=1` 强制走静态查找表。

### 7.4 决策过程跟踪示例

下面通过四组真实硬件与负载组合的端到端跟踪，直观呈现策略选择的过程：

#### 示例 1：B200 DGX，TP=4，decode batch=64，RESIDUAL_RMS_NORM

```
Python: SYMM_MEM → fusion_op=RESIDUAL_RMS_NORM ≠ NONE → skipped
Python: MNNVL → is_mnnvl()=false (single-node DGX) → skipped
Python: → C++ allreduceOp with strategy=AUTO

C++ selectImplementation(seq_len=64, hidden=8192):
  NCCL fallback? msg=64×8192×2=1 MB < 64 MiB, P2P=true, NVLink=true → No
  Lookup: SM100, TP=4, RESIDUAL_RMS_NORM, hidden=8192, tokens=64
    → ONESHOT (4)

★ Result: ONESHOT — true single-kernel fusion ★
```

#### 示例 2：H100 DGX，TP=8，decode batch=64，RESIDUAL_RMS_NORM

```
C++ selectImplementation(seq_len=64, hidden=8192):
  Lookup: SM90, TP=8, RESIDUAL_RMS_NORM, hidden=8192, tokens=64
    → NCCL (0)

★ Result: NCCL — no fusion (fallback) ★
  Why: On H100 TP=8, 8× write amplification makes NCCL faster even at 64 tokens.
```

#### 示例 3：B200 DGX，TP=8，与示例 2 相同的负载

```
C++ selectImplementation(seq_len=64, hidden=8192):
  Lookup: SM100, TP=8, RESIDUAL_RMS_NORM, hidden=8192, tokens=64
    → ONESHOT (4)

★ Result: ONESHOT — true fusion ★
  B200's faster NVLink shifts the crossover. Same workload that fell to NCCL on H100 
  gets true fusion on B200.
```

#### 示例 4：GB200 NVL72，TP=8（跨节点），RESIDUAL_RMS_NORM_QUANT_NVFP4

```
Python: MNNVL → mnnvl_allreduce.forward(fusion_op=NVFP4)
  → MNNVL can't handle NVFP4 → return None
Python: → C++ with strategy=AUTO

C++ selectImplementation:
  NCCL fallback? Inter-node → P2P=false → yes

★ Result: NCCL — no fusion ★
  MNNVL lacks NVFP4 fusion, and inter-node means no P2P for custom kernels.
  This is the NVL72 + NVFP4 gap.
```

这四个例子说明了一个重要事实：**相同的负载跑在不同硬件上，可能走上完全不同的 AllReduce 路径**。策略选择系统通过分 SM 静态查找表与运行时 AutoTuner 来应对这种差异。

---

## 8. 平台拓扑：硬件如何决定策略

### 8.1 P2P、NVLink 与 MNNVL 的区别

这三个概念经常被混为一谈，但它们代表的是三种截然不同的能力：

| 能力 | 含义 | 作用范围 | 使用方 |
|-----------|------|-------|---------|
| **P2P** | CUDA API 能力：一块 GPU 直接解引用另一块 GPU 的显存指针 | 仅限同一操作系统节点内 | 自定义 ONESHOT/TWOSHOT kernel（IPC 缓冲区） |
| **NVLink** | GPU 间的物理高带宽互联通道 | 节点内（直连或经由 NVSwitch） | 支撑 P2P 传输与 NCCL 优化 |
| **MNNVL** | 跨操作系统节点连接 GPU 的 NVSwitch 互联网络 | 经 NVSwitch 跨节点 | MNNVL AllReduce kernel（组播缓冲区） |

**为什么跨节点时 P2P 为 false：** 自定义 ONESHOT/TWOSHOT kernel 会在 CUDA `__global__` 函数内直接解引用指向其他 GPU 显存的指针（例如 `reinterpret_cast<float4*>(comm.data_bufs[r])[idx]`）。这依赖于 `cudaIpcOpenMemHandle` 将远端 GPU 显存映射到本机地址空间，而 CUDA 仅在处于同一操作系统节点的 GPU 之间支持该操作。一旦跨过节点边界，即便物理上仍有 NVLink 相连，也不存在共享的虚拟地址空间。

```cpp
// allreduceOp.cpp — hardcoded
if (is_inter_node) {
    mIsMNNVLSupported = mIsNVLINKSupported && allRanksMnnvlConnected;
    mIsP2PSupported = false;  // P2P doesn't work across nodes
}
```

**为什么 MNNVL 在没有 P2P 时依然可用：** MNNVL 采用了一套完全不同的底层机制。它不依赖 CUDA IPC 共享内存，而是通过 `ncclMemAlloc` 分配支持组播的内存，并借助 NVSwitch 互联网络句柄通信，kernel 本身从不直接解引用另一块 GPU 的本地显存指针。

### 8.2 拓扑总结：B200 DGX 与 NVL72 对比

**B200 DGX（每节点 8 块 GPU）：**

| TP | 拓扑 | P2P | NVLink | MNNVL | 最佳融合策略 |
|---:|----------|:---:|:------:|:-----:|---------------------|
| 2 | 节点内 | 是 | 是 | N/A | ONESHOT/TWOSHOT |
| 4 | 节点内 | 是 | 是 | N/A | ONESHOT/TWOSHOT |
| 8 | 节点内 | 是 | 是 | N/A | ONESHOT/TWOSHOT |

所有 TP 规格都能装进单台节点，P2P 始终可用，因此自定义融合 kernel 始终在候选范围内。

**GB200 NVL72（每节点 4 块 GPU，共 18 个节点）：**

| TP | 拓扑 | P2P | NVLink | MNNVL | 最佳融合策略 |
|---:|----------|:---:|:------:|:-----:|---------------------|
| 2 | 节点内 | 是 | 是 | N/A | ONESHOT/TWOSHOT |
| 4 | 节点内 | 是 | 是 | N/A | ONESHOT/TWOSHOT |
| 8 | **跨节点** | **否** | 仅节点内 | **是** | RESIDUAL_RMS_NORM 用 MNNVL；**NVFP4 回退到 NCCL** |

TP=8 跨越 2 个节点（每节点 4 块 GPU），P2P 不可用导致自定义 kernel 被禁用；能支持的场景由 MNNVL 接管，其余场景则落入 NCCL。

---

## 9. 性能分析结果：B200 实测表现

以下 profiling 数据采集自 8× B200（SM100），运行启用 NVFP4 量化的 **Nemotron-H Ultra**（共 108 层：48 层 Mamba + 48 层 MoE + 12 层 Transformer，`hidden_size=8192`）。

### 9.1 Decode 阶段：确认启用 ONESHOT 融合

**测试配置：** `ISL=1, OSL=1024, concurrency=64, max_batch_size=64`（TP=4）

| Kernel | 融合模式 | 调用次数 | 总耗时 | 单次耗时 |
|--------|----------------|------:|----------:|--------:|
| `oneshot_lamport<Pattern=3, bf16, NRanks=4>` | kARResidualRMSNormFP4Quant | 1128 | 14.3 ms | 12.7 µs |
| `oneshot_lamport<Pattern=5, bf16, NRanks=4>` | kARResidualRMSNormOutFP4Quant | 1152 | 9.1 ms | 7.9 µs |
| `oneshot_lamport<Pattern=1, bf16, NRanks=4>` | kARResidualRMSNorm | 312 | 2.5 ms | 8.1 µs |
| `oneshot_lamport<Pattern=0, bf16, NRanks=4>` | kAllReduce（Transformer 层） | 24 | 10.8 ms | 450 µs |

核心观察：
- **`rms_norm_kernel` 调用次数为 0**，归一化已经完全融进 ONESHOT kernel；
- **`ncclAllReduce` 调用次数为 0**，所有 AllReduce 均走了自定义融合 kernel；
- Pattern=3 对应 Mamba/MLP 层（NVFP4 量化，不需要额外输出 bf16 norm）；
- Pattern=5 对应 MoE 层（NVFP4 量化 + 供路由使用的 bf16 norm 输出）；
- 单次 7.9 到 12.7 µs 的延迟印证了小消息、延迟敏感区间正是融合发挥最大作用的舞台。

### 9.2 Prefill 阶段：AutoTuner 何时做出不同选择

**测试配置：** `ISL=1024, OSL=1, concurrency=1, max_batch_size=64`（TP=4）

**开启 AutoTuner（默认）：**

| Kernel | 调用次数 | 总耗时 | GPU 占比 |
|--------|------:|----------:|--------:|
| `ncclSymkDevKernel_AllReduce_RSxLDMC_AGxSTMC_sum_bf16` | 2616 | 1161 ms | 59.1% |
| `rms_norm_kernel<bf16, Residual=true>` | 2592 | 39 ms | 2.0% |

全部 `pre_allreduce` 调用都选用了 **NCCL_SYMMETRIC** 搭配独立的 `rms_norm_kernel`，没有做单 kernel 融合。

**关闭 AutoTuner（`TLLM_DISABLE_ALLREDUCE_AUTOTUNE=1`）：**

| Kernel | 融合模式 | 调用次数 | 总耗时 | GPU 占比 |
|--------|----------------|------:|----------:|--------:|
| `twoshot_sync<Pattern=5, bf16, NRanks=4>` | kARResidualRMSNormOutFP4Quant | 1152 | 643 ms | 34.9% |
| `twoshot_sync<Pattern=3, bf16, NRanks=4>` | kARResidualRMSNormFP4Quant | 1128 | 258 ms | 14.0% |
| `twoshot_sync<Pattern=1, bf16, NRanks=4>` | kARResidualRMSNorm | 312 | 202 ms | 11.0% |

此时 `rms_norm_kernel` 调用次数归零，实现了完整的 TWOSHOT 融合。

**为什么 AutoTuner 在 prefill 阶段偏爱 NCCL_SYMMETRIC：** 在 TP=4、1024 token 的场景下，单次消息大小为 `1024 × 8192 × 2 = 16 MiB`。NCCL_SYMMETRIC 的 `ncclSymkDevKernel` 使用 NVSwitch 硬件组播（LDMC/STMC），通信复杂度为 O(1)。虽然它需要把 norm 和量化拆成独立 kernel（共 3 次启动），但 AllReduce 本身快得多。自定义 TWOSHOT kernel 尽管把一切合进了 1 次启动，但在这个消息规模下，带显式 barrier 的 P2P 软件通信比硬件组播慢。

AutoTuner 测量的是**包含所有 kernel 启动在内的端到端总耗时**，因此准确判断出：NCCL_SYMMETRIC 在通信速度上的优势超过了 TWOSHOT 省下的 kernel 启动开销。

这清楚展示了不同阶段的取舍：
- **Decode（≤128 token）：** ONESHOT 融合胜出，因为通信本身开销极小，省下 kernel 启动的占比收益很大。
- **Prefill（1024+ token）：** NCCL_SYMMETRIC 胜出，因为通信占主导，硬件组播快于自定义 P2P。

### 9.3 解读 NCCL Kernel 名称

`ncclSymkDevKernel_AllReduce_RSxLDMC_AGxSTMC_sum_bf16` 这个名字把它的完整算法直接写在了字面上：

```
nccl Symk DevKernel _ AllReduce _ RS x LDMC _ AG x STMC _ sum _ bf16
│    │               │            │   │        │   │       │     │
│    │               │            │   │        │   │       │     └─ bfloat16
│    │               │            │   │        │   │       └─ reduction: sum
│    │               │            │   │        │   └─ Store Multicast
│    │               │            │   │        └─ Phase 2: All-Gather
│    │               │            │   └─ Load Multicast
│    │               │            └─ Phase 1: Reduce-Scatter
│    │               └─ AllReduce collective
│    └─ Symmetric kernel (ncclMemAlloc pre-registered buffers)
└─ NCCL library
```

**基于 NVSwitch 硬件组播的两阶段算法：**

- **阶段 1（基于 LDMC 的 Reduce-Scatter）：** 每块 GPU 负责一个 `1/N` 数据块，只需发出一条**组播读取**指令，即可经由 NVSwitch 同时从**所有**对端读取对应位置的数据。一条读指令取回 N 个源的数据，随后 GPU 在本地完成归约。

- **阶段 2（基于 STMC 的 AllGather）：** 每块 GPU 拿到归约好的 `1/N` 数据块后，发出一条**组播写入**指令，同时写往**所有**对端。NVSwitch 在单次操作中把这次写入复制到 N 个目标位置。

| 指标 | 自定义 TWOSHOT | NCCL Symmetric（LDMC/STMC） |
|--------|---------------|---------------------------|
| 通信方式 | P2P 写 + 2 次 barrier + P2P 读 | 1 次组播读 + 1 次组播写 |
| 单卡 NVLink 流量 | `2 × D` | `2 × D/N`（组播） |
| 同步方式 | 显式软件 barrier | NVSwitch 硬件保序 |
| Kernel 启动次数 | 1（融合） | 3（allreduce + norm + quant） |

在 16 MiB 的消息尺寸下，组播带来的 4 倍 NVLink 流量缩减足以抵消多出来的 2 次 kernel 启动开销。

---

## 10. 现有缺口、权衡与未来方向

### 当前缺口

| 缺口 | 受影响配置 | 根本原因 |
|-----|----------------------|------------|
| **NVL72 TP=8 + NVFP4** | 所有跨节点 TP 负载 | MNNVL kernel 缺少 NVFP4 融合（代码实现缺口）；P2P=false 阻止了自定义 kernel，最终退回无融合的 NCCL |
| **开启 AutoTuner 时的 Prefill** | B200 TP=4，1024+ token | AutoTuner 选择了 NCCL_SYMMETRIC 而非 TWOSHOT（更快的通信收益超过了融合收益） |
| **超大 Batch（8K+ token）** | B200/NVL72 TP=8 | 消息大小超出 64 MiB workspace 上限，或查找表直接返回 NCCL |
| **SYMM_MEM + 融合** | 所有开启 SYMM_MEM 的配置 | MULTIMEM 硬件指令无法执行后处理，遇到融合算子时 SYMM_MEM 总是被跳过 |

### MNNVL + NVFP4 缺口

这一项缺口影响尤其突出，因为 GB200 NVL72 恰好同时是 MNNVL 和 NVFP4 的主力平台。造成这一缺口的纯粹是**代码实现限制**，而不是硬件能力不足。

对比两份 kernel 源码可以一目了然：

- **自定义 P2P kernel**（`allReduceFusionKernels.cu`）：拥有包含 7 种模式的 `AllReduceFusionPattern` 枚举、模板化的 `FusionPatternTraits`，以及完整的 NVFP4 支持。
- **MNNVL kernel**（`mnnvlAllreduceKernels.cu`）：只有一个 `bool rmsNormFusion` 开关，没有量化相关字段，也没有量化模板参数。

MNNVL kernel 的整体结构和 P2P kernel 如出一辙：组播写入 → Lamport 同步 → 寄存器累加 → 残差 → norm → 写回。补上 FP4 量化本质上只是在 norm 与最终写回之间增加一段寄存器级计算，这正是 P2P kernel 已经实现好的扩展。

### 权衡：Kernel 融合与硬件加速

纵观整个策略体系，核心矛盾在于 **kernel 融合**（更少的启动次数、更低的 HBM 流量）与**硬件加速通信**（MULTIMEM、LDMC/STMC）之间的取舍。目前两者无法兼得：

- **融合路线（ONESHOT/TWOSHOT）：** 单 kernel 完成全部计算，数据全程驻留寄存器，但通信部分采用的是软件 P2P 协议。
- **硬件加速路线（NCCL_SYMMETRIC、SYMM_MEM）：** 借助 NVSwitch 组播拿到最快的通信速度，但 norm 和量化必须单独起 kernel 执行。

理想方案是把二者结合起来，即在硬件加速的 AllReduce 中直接融合后处理。实现路径大致有两种：
- 扩展 MULTIMEM 指令，支持回调式的后处理（需要硬件改动）；
- 编写混合 kernel，在 reduce-scatter 阶段使用 LDMC，在 allgather 阶段把 norm 和量化融进去（纯软件方案）。

### 潜在改进方向

1. **为 MNNVL kernel 补齐 NVFP4 融合**：收益最高，能直接为 NVL72 TP=8 解锁真融合。
2. **让 AutoTuner 更准确地权衡融合收益**：当前它测量端到端总时间，但在 GEMM 主导的 prefill 中，NCCL_SYMMETRIC 额外拆出来的 norm/quant 延迟可能被低估。
3. **面向大并发 decode 调大默认 workspace**：虽然已有 `TRTLLM_ALLREDUCE_FUSION_WORKSPACE_SIZE` 环境变量，但默认值仍停留在 64 MiB。
4. **开发“硬件组播 + 融合 norm”的混合 kernel**：用 LDMC/STMC 完成通信，并在同一个 kernel 里直接对归约结果做 norm 与量化。

---

## 11. 总结

TensorRT-LLM 中的 AllReduce 融合是一项贯穿软硬件多层栈的优化，涉及 CUDA kernel 模板元编程、Python 侧策略分发、NVLink 硬件特性以及模型架构设计。

核心要点如下：

1. **融合主要服务于 decode 阶段。** 在小 batch 逐 token 生成场景下，AllReduce + norm 纯粹受限于显存带宽。将它们融合进单个 kernel 并让中间结果留在寄存器，可减少约 50% 的 HBM 流量，并让每层少执行 2 到 3 次 kernel 启动。

2. **策略体系丰富且高度依赖硬件。** 九种策略各自对应不同的消息大小、GPU 代际、拓扑与融合需求。同样的负载在 B200 上可以跑通 ONESHOT 融合，换到 H100 上就可能回退到未融合的 NCCL。

3. **选择机制分两层且具备自适应能力。** Python 层优先处理 SYMM_MEM 和 MNNVL，C++ 层则在运行时 AutoTuner 与分 SM 静态查找表之间切换。AutoTuner 能够在 prefill 大消息下自动识别出 NCCL_SYMMETRIC 硬件组播快于自定义融合 kernel。

4. **跨层融合实现了全模型统一覆盖。** 把 AllReduce 从本层输出挪到下一层输入后，Nemotron-H 里的 Mamba、Transformer 和 MoE 三种层得以复用同一套残差 + norm 融合模式。

5. **特性交汇处仍存在缺口。** 影响最大的是 NVL72 TP=8 + NVFP4：MNNVL 尚未支持 NVFP4 融合，自定义 kernel 又因跨节点无 P2P 而无法启用。填补这一缺口只需要补全 kernel 实现，并无硬件障碍。

对在多卡 NVIDIA 系统上部署 LLM 的工程团队而言，可直接落地的建议有四条：
- 保持 `allreduce_strategy=AUTO`（默认设置），它能在绝大多数场景下选出最优解；
- 对 decode 延迟敏感的负载，确认 `fuse_allreduce_norm=True` 已开启（TP>1 模型通常默认开启）；
- 做性能分析与排障时，设置 `TLLM_DISABLE_ALLREDUCE_AUTOTUNE=1` 以获得确定性的策略选择；
- 在 nsys trace 中观察是否出现 `oneshot_lamport` 或 `twoshot_sync`，以此确认真融合确实生效。

---

## 12. 参考文献

1. **NCCL Documentation**：Collective Operations.
   NVIDIA. [https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

2. **NCCL GitHub Issues #256, #530**：AllReduce 算法内部实现。
   [https://github.com/NVIDIA/nccl/issues/256](https://github.com/NVIDIA/nccl/issues/256), [https://github.com/NVIDIA/nccl/issues/530](https://github.com/NVIDIA/nccl/issues/530)

3. **Patarasuk, P. & Yuan, X. (2009)**："Bandwidth optimal all-reduce algorithms for clusters of workstations." *Journal of Parallel and Distributed Computing*, 69(2), 117-124.
   [https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf](https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf)

4. **Li, H. et al. (2024)**："Optimal, Non-pipelined Reduce-scatter and Allreduce Algorithms." *arXiv:2410.14234*.
   [https://arxiv.org/abs/2410.14234](https://arxiv.org/abs/2410.14234)

5. **Lamport, L. (1977)**："Concurrent Reading and Writing." *Communications of the ACM*, 20(11), 806-811.
   [https://lamport.azurewebsites.net/pubs/rd-wr.pdf](https://lamport.azurewebsites.net/pubs/rd-wr.pdf)

6. **Shoeybi, M. et al. (2019)**："Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism." *arXiv:1909.08053*.
   [https://arxiv.org/abs/1909.08053](https://arxiv.org/abs/1909.08053)

7. **NVIDIA NVLink Blog**："NVIDIA NVLink and NVIDIA NVSwitch Supercharge Large Language Model Inference."
   [https://developer.nvidia.com/blog/nvidia-nvlink-and-nvidia-nvswitch-supercharge-large-language-model-inference/](https://developer.nvidia.com/blog/nvidia-nvlink-and-nvidia-nvswitch-supercharge-large-language-model-inference/)

8. **NVIDIA GB200 NVL72 Blog**："NVIDIA GB200 NVL72 Delivers Trillion-Parameter LLM Training and Real-Time Inference."
   [https://developer.nvidia.com/blog/upgrading-multi-gpu-interconnectivity-with-the-third-generation-nvidia-nvswitch/](https://developer.nvidia.com/blog/upgrading-multi-gpu-interconnectivity-with-the-third-generation-nvidia-nvswitch/)

9. **NCCL 2.27 Blog**："Enabling Fast Inference and Resilient Training with NCCL 2.27."
   [https://developer.nvidia.com/blog/enabling-fast-inference-and-resilient-training-with-nccl-2-27](https://developer.nvidia.com/blog/enabling-fast-inference-and-resilient-training-with-nccl-2-27)

10. **TensorRT-LLM NCCL_SYMMETRIC PR**：Pull Request #4500.
    [https://github.com/NVIDIA/TensorRT-LLM/pull/4500](https://github.com/NVIDIA/TensorRT-LLM/pull/4500)

11. **Nemotron-H Paper (2025)**："Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models."
    [https://arxiv.org/abs/2504.03624](https://arxiv.org/abs/2504.03624)

12. **NVIDIA Nemotron-H Research Page**.
    [https://research.nvidia.com/labs/adlr/nemotronh/](https://research.nvidia.com/labs/adlr/nemotronh/)

13. **Megatron-LM Tensor Parallelism**：交互式列/行并行通信模式说明。
    [https://mbrenndoerfer.com/writing/tensor-parallelism-column-row-megatron-communication-patterns](https://mbrenndoerfer.com/writing/tensor-parallelism-column-row-megatron-communication-patterns)

14. **Meta Engineering Blog (2025)**："Scaling LLM Inference: Innovations in Tensor Parallelism, Context Parallelism, and Expert Parallelism."
    [https://engineering.fb.com/2025/10/17/ai-research/scaling-llm-inference-innovations-tensor-parallelism-context-parallelism-expert-parallelism/](https://engineering.fb.com/2025/10/17/ai-research/scaling-llm-inference-innovations-tensor-parallelism-context-parallelism-expert-parallelism/)

15. **Gibiansky, A. (2017)**："Bringing HPC Techniques to Deep Learning." Baidu Research.
    [https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce)

16. **Horovod Concepts**：分布式深度学习中的集合通信操作说明。
    [https://horovod.readthedocs.io/en/stable/concepts_include.html](https://horovod.readthedocs.io/en/stable/concepts_include.html)

17. **Flux (2024)**："Flux: Fast Software-based Communication Overlap on GPUs through Kernel Fusion." *arXiv:2406.06858*.
    [https://arxiv.org/abs/2406.06858](https://arxiv.org/abs/2406.06858)

18. **FlexLink (2025)**："FlexLink: Boosting your NVLink Bandwidth by 27% without accuracy concern." *arXiv:2510.15882*.
    [https://arxiv.org/abs/2510.15882](https://arxiv.org/abs/2510.15882)

19. **ParallelKittens (2025)**："ParallelKittens: A minimal CUDA framework for multi-GPU kernel design." Stanford HAI.
    [https://hazyresearch.stanford.edu/static/posts/2025-11-17-pk/ParallelKittens.pdf](https://hazyresearch.stanford.edu/static/posts/2025-11-17-pk/ParallelKittens.pdf)

20. **NVRAR (2025)**："LLM Inference Beyond a Single Node: From Bottlenecks to Mitigations with Fast All-Reduce Communication." *arXiv:2511.09557*.
    [https://arxiv.org/abs/2511.09557](https://arxiv.org/abs/2511.09557)

21. **NCCL 2.23 Blog**："New Scaling Algorithm and Initialization with NVIDIA NCCL 2.23."
    [https://developer.nvidia.com/blog/new-scaling-algorithm-and-initialization-with-nvidia-collective-communications-library-2-23/](https://developer.nvidia.com/blog/new-scaling-algorithm-and-initialization-with-nvidia-collective-communications-library-2-23/)

22. **NCCL 2.28 Blog**："Fusing Communication and Compute with New Device API and Copy Engine Collectives in NVIDIA NCCL 2.28."
    [https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/](https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/)

23. **NIXL (2025)**：面向分离式服务 KV cache 传输的 NVIDIA Interconnect eXchange Library。
    [https://blog.lmcache.ai/en/2025/04/11/shaping-nixl-based-pd-disaggregation-in-vllm-v1/](https://blog.lmcache.ai/en/2025/04/11/shaping-nixl-based-pd-disaggregation-in-vllm-v1/)

24. **TensorRT-LLM MultiShot Blog (2024)**："3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot."
    [https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/](https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/)

25. **CUDA IPC Documentation**："Interprocess Communication." CUDA Programming Guide.
    [https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/inter-process-communication.html](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/inter-process-communication.html)

26. **TensorRT-LLM 源码**：集合通信相关实现。
    [https://github.com/NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)
    - `cpp/tensorrt_llm/thop/allreduceOp.cpp`：C++ AllReduce 策略分发与拓扑检测
    - `cpp/tensorrt_llm/thop/allgatherOp.cpp`：C++ AllGather（NCCL / broadcast）
    - `cpp/tensorrt_llm/thop/reducescatterOp.cpp`：C++ ReduceScatter
    - `cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu`：融合 CUDA kernel
    - `cpp/tensorrt_llm/kernels/communicationKernels/customLowPrecisionAllReduceKernels.cu`：面向 PCIe 的 FP8 低精度 AllReduce
    - `cpp/tensorrt_llm/kernels/cutlass_kernels/allreduce_gemm/`：GEMM+AllReduce 融合 kernel（SM100+）
    - `tensorrt_llm/_torch/distributed/ops.py`：Python 侧集合通信算子（AllReduce、AllGather、ReduceScatter、All-to-All）
    - `tensorrt_llm/_torch/modules/linear.py`：GEMM+AllReduce 融合门控与分发
    - `tensorrt_llm/_torch/modules/fused_moe/communication/`：MoE 通信策略
    - `tensorrt_llm/_torch/disaggregation/`：分离式服务（NIXL、UCX、原生传输）
    - `tensorrt_llm/_torch/models/modeling_nemotron_h.py`：Nemotron-H 模型实现
    - `tensorrt_llm/_ipc_utils.py`：CUDA IPC 显存管理与拓扑保护
    - `cpp/tensorrt_llm/common/customAllReduceUtils.h`：查找表与工具函数

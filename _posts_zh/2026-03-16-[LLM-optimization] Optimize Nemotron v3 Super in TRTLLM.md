---
title: 在 TensorRT-LLM 中优化 Nemotron v3 Super
date: 2026-03-16
categories: [LLM, optimization]
tags: [LLM]
description: 记录在 TRTLLM 中优化 Nemotron v3 Super 的工作日志。
---

# 1. 简介

## 1.1 什么是 Nemotron v3 Super？

Nemotron 3 Super 是 NVIDIA 开发的一款总参数量 1200 亿（激活参数量 120 亿）的 Mixture-of-Experts (MoE) 混合 Mamba-Attention 模型。它面向智能体、推理和对话场景设计，针对多智能体协作与高并发工作负载进行了优化，最高支持 1M 上下文长度。

该模型架构建立在以下几项关键创新之上：

1. **混合 Mamba-Attention 架构**：88 层堆叠采用周期性交错模式，将 Mamba-2 模块与 MoE 层配对排列。为了支持全 token 交互与长距离信息路由，模型在关键位置插入了少量 self-attention 层作为全局“锚点”。这种设计将大部分计算卸载到高效的线性时间 Mamba 模块与稀疏 MoE 组件上，同时保留了全局依赖建模能力。
2. **LatentMoE**：一种面向硬件特性的新型 MoE 架构，将 token 投影到更小的潜空间维度（latent dimension）中完成路由和专家计算。这大幅降低了显存带宽开销和 all-to-all 通信开销，使模型能够在不增加推理成本的前提下，提高专家总数以及每个 token 激活的专家数量。
3. **Multi-Token Prediction (MTP)**：模型引入了多个预测头共享权重的 MTP 层。这种设计既提高了整体模型质量，又原生支持 speculative decoding，无需单独部署 draft model 即可大幅加快推理速度。
4. **NVFP4 量化**：这是 Nemotron 3 系列中首个采用 NVFP4 量化进行预训练的模型，能够在 Blackwell GPU 等新一代硬件上最大化计算效率。


## 1.2 为什么选择 TensorRT-LLM？

TensorRT-LLM (TRTLLM) 是 NVIDIA 开源的大语言模型编译与高性能推理优化库。对于 Nemotron v3 Super 这样结构复杂的前沿模型，TRTLLM 是理想选择，原因主要有以下几点：

1. **对新硬件与低精度数据类型的原生支持：** Nemotron v3 Super 高度依赖 NVFP4 量化来在 Blackwell 等新架构上最大化吞吐量。TRTLLM 提供了完整的基础支持和底层 API，能够高效利用这些新一代数据类型。
2. **自定义 Kernel 的可扩展性：** 混合 Mamba-Attention 与 LatentMoE 架构需要高度定制的 kernel 才能高效运行。TRTLLM 的架构允许我们将自定义 CUDA 和 Triton kernel（例如优化后的 MoE、router 和 SSU decode kernel）直接集成到执行图中。
3. **激进的 Kernel 融合：** 为了尽量压缩延迟并缓解显存带宽瓶颈，我们需要将多个操作（如量化、激活和归一化）融合在一起。TRTLLM 的插件系统和图重写能力让我们能够方便地实现并注入这些融合 kernel。
4. **先进的解码特性：** Nemotron v3 Super 利用 Multi-Token Prediction (MTP) 进行 speculative decoding。TRTLLM 已经具备成熟的 speculative decoding 基础设施，使 MTP 的集成直接得多。

# 2. Nemotron v3 Super 的功能支持

将 Nemotron v3 Super 引入 TRTLLM 需要在模型支持、分布式执行、MoE kernel 和数值稳定性等方面完成一系列基础改动。关键 PR 包括：

1. [NVIDIA/TensorRT-LLM#9261](https://github.com/NVIDIA/TensorRT-LLM/pull/9261)：在 PyTorch 后端中添加了 Nemotron v3 Super 的初始支持。
2. [NVIDIA/TensorRT-LLM#10118](https://github.com/NVIDIA/TensorRT-LLM/pull/10118)：为 Nemotron v3 Super 启用了多 GPU 执行支持。
3. [NVIDIA/TensorRT-LLM#9358](https://github.com/NVIDIA/TensorRT-LLM/pull/9358)：为 CUTLASS MoE 后端添加了 `NVFP4_quant` 支持。
4. [NVIDIA/TensorRT-LLM#11470](https://github.com/NVIDIA/TensorRT-LLM/pull/11470)：将多 GPU 支持扩展到 TRTLLM MoE 后端。
5. [NVIDIA/TensorRT-LLM#11972](https://github.com/NVIDIA/TensorRT-LLM/pull/11972)：为 Mamba cache 引入了随机舍入（stochastic rounding）。

这些基础工作就绪之后，我们就可以使用 `nsys` 采集 API 与 kernel launch trace，然后对比仿真结果与真机运行结果，定位剩余的性能差距。


# 3. 开发方法：仿真与真机运行

在针对 Blackwell 这类新架构优化模型时，我们同时采用内部仿真工具与实际真机（Silicon）运行两条路线。这种方式能够将功能正确性验证、微架构级优化与宏观层面的系统性能分析解耦开来。

## 3.1 内部仿真工具

在物理硬件广泛可用之前，我们依靠内部仿真和性能分析工具提前开展 kernel 开发。这些工具让我们能够在可控环境中验证正确性，并完成初步的性能调优。

使用仿真的主要优势包括：
* **提前开发：** 可以在物理芯片广泛到位之前，面向下一代硬件编写、测试并验证 CUDA、PTX 和 Triton kernel。
* **确定性调试：** 仿真提供完全确定的执行环境，在排查 NVFP4 等激进低精度格式引入的复杂数值问题时非常关键。

仿真的主要缺点是速度，它比真实硬件慢得多。因此，我们通常只用它来对单个 kernel（如自定义 MoE 或 CausalConv1d kernel）做单元测试，而不是运行完整的端到端模型推理。

## 3.2 真机运行

一旦 kernel 在 DLSIM 中通过功能验证并完成微架构优化，我们就会切换到物理 GPU（如 B200/GB200）上进行真机运行。

真机运行在以下方面不可或缺：
* **宏观层面性能分析：** 使用 Nsight Systems (nsys) 和 Nsight Compute (NCU) 等工具，我们可以分析端到端执行图，定位 kernel launch 开销、CPU 瓶颈以及 PCIe/NVLink 通信延迟。
* **端到端基准测试：** 只有在真实硬件上才能测出真实的每秒生成 token 吞吐量（tokens/s）和首 token 延迟（TTFT），同时把散热动态、频率调节和系统级交互都考虑进去。
* **验证仿真假设：** 我们会持续将真机产出的 NCU 报告与仿真 trace 进行对比，确保仿真中做出的优化能够转化为真实硬件上的加速。

通过在仿真环境里做精细的 kernel 优化、在真机环境里做全局系统剖析并反复迭代，我们系统性地消除了 Nemotron v3 Super 在 TRTLLM 推理流程中的各项瓶颈。

# 4. 优化步骤 1：优化 MoE Kernel

**问题：** 
在分析 Nemotron v3 Super 的执行 trace 时，我们发现 Mixture-of-Experts (MoE) 层占据了绝大部分执行时间。具体来说，使用默认的 CUTLASS kernel 运行 `routed_experts`（为每个 token 动态选出的稀疏专家）时，执行速度低于预期。其中一个主要瓶颈是 kernel 执行过程中将数据量化为 `NVFP4` 格式带来的开销。

**方案：** 
为了降低延迟并进一步推高最大吞吐量，我们将默认实现替换为由 `trtllm-gen`（TensorRT-LLM 内部的 kernel 生成器）生成的定制优化 MoE kernel。相关集成见 PR：[NVIDIA/TensorRT-LLM#10791](https://github.com/NVIDIA/TensorRT-LLM/pull/10791)。

**底层原理：** 
`trtllm-gen` MoE kernel 以预编译、面向特定硬件的 `.cubin` 二进制文件形式提供，内部包含专为 MoE 工作负载设计的 Blackwell 优化批量 GEMM 实现（内置 token routing）。

核心改进是**带逐元素激活的 epilogue 融合**。在基线实现中，批量矩阵乘法（每个专家一次 GEMM）完成后，累加器结果必须先写回全局显存，再读回来执行 `ReLU2` 激活（即 `relu(x)^2`），接着再次写回并读出以完成 `NVFP4` 量化，每一次往返都在浪费宝贵的显存带宽。新 kernel 将这一系列操作全部融合进 GEMM 的 epilogue 阶段，整条计算流程全部在 GPU 寄存器内完成：

1. **反量化缩放（Dequant scaling）**：将原始累加器数值乘以反量化缩放因子，将其恢复到非线性激活所需的正确数值范围。
2. **激活**（`ReLU2`）：在寄存器中直接计算 `relu(x)`，并对结果求平方。
3. **块缩放 + NVFP4 量化**：计算 `NVFP4` 的块级缩放因子，并将激活后的数值量化。
4. **写回全局显存**：最终的量化输出与缩放因子只需写出一次。

这里有一个容易忽略但很关键的设计细节：**缩放因子分离**。在没有激活函数的情况下，kernel 会将反量化与量化合并为一个缩放因子（`dequantScale * quantScale`）。但存在 `ReLU2` 这类非线性激活时，反量化必须发生在激活*之前*（否则 `relu(x)` 作用的数值缩放比例不对），因此必须将缩放因子拆分：一个承载反量化因子（在激活前应用），另一个只承载量化因子（在激活后应用）。这种拆分使得任何受支持的逐元素激活（GELU、ReLU2、SiLU）都能在 epilogue 中保持数值正确地完成融合。


# 5. 优化步骤 2：优化 Router Kernel

**问题：** 
在 Mixture-of-Experts 模型中，“router”充当流量调度器，决定每个输入 token 应该由哪些专家处理。Nemotron v3 Super 拥有 512 个专家，router 需要为每一个 token 计算得分并选出 top-22 专家。依赖原生 PyTorch 算子来计算概率、排序并提取 top-22 的效率非常低。PyTorch 会将多个通用算子串联起来完成这一任务，产生可观的显存访问开销，拖慢 prefill 和 decode 阶段。

**方案：** 
我们将原生 PyTorch 路由逻辑替换为专门面向该 Top-K 路由任务设计的定制优化 CUDA kernel（[`noAuxTcKernels.cu`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/tensorrt_llm/kernels/noAuxTcKernels.cu)）。支持 512 专家与 top-22 配置的初始集成见 PR：[NVIDIA/TensorRT-LLM#9792](https://github.com/NVIDIA/TensorRT-LLM/pull/9792)。

**底层原理：** 

## 5.1 原生 PyTorch 基线

查看 [`routing.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/modules/fused_moe/routing.py) 中的非融合路径（`Deepseekv3RoutingImpl.noaux_tc` 且 `is_fused=False`），Nemotron v3 Super 走的是简化的单分组路径（`n_group=1`、`topk_group=1`）。操作序列如下：

```python
# Step 1: Sigmoid scoring — launches a CUDA kernel to apply sigmoid to all 512 logits
scores = F.sigmoid(logits)  # shape: [num_tokens, 512]

# Step 2: Bias addition — launches another kernel for elementwise add
scores_with_bias = scores + e_score_correction_bias

# Step 3: Top-K selection — PyTorch's generic topk, which internally launches
#         multiple kernels (partial sort + selection)
_, topk_indices = torch.topk(scores_with_bias, k=22, dim=1)

# Step 4: Gather original scores — launches a gather kernel
topk_values = torch.gather(scores, dim=1, index=topk_indices)

# Step 5: Normalize — launches a reduce-sum kernel
topk_values_sum = torch.sum(topk_values, dim=-1, keepdim=True) + 1e-20

# Step 6: Scale — launches a division + multiply kernel
topk_values = topk_values / topk_values_sum * routed_scaling_factor
```

这套流程每个 batch 至少串联了 **6 次独立的 CUDA kernel launch**。每次 launch 都会产生 CPU 到 GPU 的调度开销，而且每一个中间结果（`scores`、`scores_with_bias`、`topk_indices`、`topk_values`、`topk_values_sum`）都必须写入 GPU 全局显存，再由下一个 kernel 读回。

## 5.2 融合 CUDA Kernel

自定义 kernel [`deepseek_v3_topk_kernel`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/tensorrt_llm/kernels/noAuxTcKernels.cu) 用**单次 kernel launch** 取代了整条流程。针对 Nemotron 特有的配置（512 个专家、top-22），它通过专用的模板特化进行实例化：

```cpp
// Nemotron: 512 experts, max top-22, single group, 4 candidates per thread
deepseek_v3_topk_kernel<InputT, OutputT, IdxT, BiasT,
    /*MaxNumExperts=*/512, /*MaxNumTopExperts=*/22,
    /*UseGroups=*/false, /*MaxNumTopGroups=*/4>
```

该 kernel 为**每个 token 启动一个 thread block**，每个 block 包含 **512 个线程**（每个专家对应一个线程）。其逐步执行流程如下：

**第 1 步：加载与打分（寄存器 + 共享内存）：**
每个线程从全局显存加载对应专家的原始 logit，计算 `sigmoid_accurate(score)`（通过 `0.5 * tanh(0.5 * x) + 0.5` 实现数值稳定的 sigmoid），加上路由偏置，然后将 sigmoid 得分与加偏置后的得分写入共享内存。这一步用每个线程一次合并全局显存读取，替代了原先三个独立的 PyTorch kernel（sigmoid、add、topk 输入）。

**第 2 步：分层 Top-K 选择（纯寄存器操作）：**
由于 512 个专家超过了 warp 的 32 线程大小，kernel 采用多 warp 分层归约：
- **局部归约：** 512 个线程组织为 16 个 warp。每个 warp 中的每个线程从共享内存加载 4 个候选值到寄存器（共覆盖 128 个专家）。在每个 warp 内部，调用 `reduceTopK`，通过迭代式 warp 级最大值归约找出局部 top-22。
- **合并：** 每个 warp 选出的局部 top-22 结果（4 个 warp × 22 = 88 个中间候选）写入共享内存。随后单个 warp 加载这些候选值，执行最后一次 `reduceTopK` 提取全局 top-22。

`reduceTopK` 算法本身是整个优化的核心（[`moeTopKFuncs.cuh`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/tensorrt_llm/kernels/moeTopKFuncs.cuh)）。它利用 CUB 的 `TwiddleIn` 位操作将每个 `(score, expert_index)` 二元组打包进单个 64 位整数，使标准整数 `max` 指令能够正确比较浮点数值。16 位索引以反转形式（`65535 - idx`）存放在低位，以在得分相等时确定性地打破平局。在 Blackwell（SM100+）上，warp 级最大值归约使用硬件 `redux.sync.max.u32` PTX 指令实现单周期归约，替代了原先多周期的 cooperative groups 路径。

**第 3 步：归一化与写回（warp 级归约）：**
胜出的 warp 从共享内存收集所选 22 个专家的原始 sigmoid 得分，通过 `cg::reduce(warp, score, cg::plus{})` 计算 warp 级求和，并完成归一化：`finalScore = sigmoidScore * routedScalingFactor / (sum + 1e-20)`。最终的 `topkValues` 和 `topkIndices` 通过单次合并写入写回全局显存。

## 5.3 小结：为什么更快

| 维度 | 原生 PyTorch | 融合 Kernel |
|------|-------------|-------------|
| Kernel launch 次数 | 每个 batch 6 次以上 | **1 次** |
| 全局显存往返 | 5 个以上中间张量 | **1 次读，1 次写** |
| Top-K 算法 | 基于通用排序的 `torch.topk` | 配合 `redux.sync.max` 的 warp 级迭代求最大值 |
| Sigmoid 计算 | 独立 kernel | 寄存器内联计算 `sigmoid_accurate()` |
| 归一化 | 独立的求和 + 除法 kernel | Warp 级 `cg::reduce` + 融合缩放 |
| 共享内存占用 | 无（全部走全局显存） | 约 4 KB（用于存放 512 个 float 得分） |
| Blackwell 优化 | 无 | 支持 PDL + 硬件 `redux.sync.max.u32` |

# 6. 优化步骤 3：优化 SSU Decode Kernel

**问题：** 
在 decode 阶段（逐个生成 token），Mamba-2 模块内部的 State Space Update (SSU) kernel 成了关键路径。只要这个 kernel 慢，整个 token 生成过程就会受阻。TRTLLM 中默认的 Triton 实现在这一特定负载上效率不够理想。

**方案：** 
我们实现了一套深度优化的 SSU decode kernel。我们没有将其局限于 TRTLLM 内部，而是贡献给了 [FlashInfer](https://github.com/flashinfer-ai/flashinfer)（一个常用的 LLM 服务 kernel 库），然后再集成到 TRTLLM 中。
- FlashInfer PR：[flashinfer-ai/flashinfer#2301](https://github.com/flashinfer-ai/flashinfer/pull/2301)
- TRTLLM 集成 PR：[NVIDIA/TensorRT-LLM#10757](https://github.com/NVIDIA/TensorRT-LLM/pull/10757)

## 6.1 SSU 数学公式

Mamba-2 的 Selective State Update 是每个 decode 步的核心递推关系。对单个 head 而言，给定形状为 `(dim, dstate)` 的当前隐藏状态 `state[d][n]`，其数学公式为：

```
dA          = exp(A * dt)                          # scalar discretization
new_state   = state * dA + (B * dt) * x            # (dim, dstate) recurrence
out         = sum(new_state * C, axis=dstate) + D*x # (dim,) output projection
if z: out   = out * silu(z)                         # optional gating
```

对于 Nemotron v3 Super（`nheads=128`、`dim=64`、`dstate=128`、`ngroups=8`），该公式针对每个 head 和每个 batch 元素独立计算，因此每个 decode 步的总工作量为 `batch × 128 heads × 64 × 128` 次状态元素更新。

## 6.2 PyTorch 参考实现：定位瓶颈

标准的 PyTorch 参考实现位于 `mamba_ssm.ops.triton.selective_state_update_ref`（[源码](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/triton/selective_state_update.py)）。其核心循环如下：

```python
dt = dt + dt_bias
dt = F.softplus(dt) if dt_softplus else dt
dA = torch.exp(dt.unsqueeze(-1) * A)            # (batch, nheads, dim, dstate)
B  = repeat(B, "b g n -> b (g h) n", h=nheads // ngroups)  # broadcast groups
C  = repeat(C, "b g n -> b (g h) n", h=nheads // ngroups)
dB = dt.unsqueeze(-1) * B.unsqueeze(-2)          # (batch, nheads, dim, dstate)
state.copy_(state * dA + dB * x.unsqueeze(-1))   # in-place state update
out = torch.einsum("bhdn,bhn->bhd", state.to(C.dtype), C)
if D is not None: out += (x * D).to(out.dtype)
out = (out if z is None else out * F.silu(z)).to(x.dtype)
```

这段代码看着简洁，但用于 decode 步（每条序列 batch=1 token）时，效率极低：

| 操作 | 执行内容 | 显存开销 |
|------|---------|---------|
| `dt.unsqueeze(-1) * A` | 将标量 `dt` 广播到整个 `(dim, dstate)` 的 `A` 矩阵 | 在全局显存中分配完整的 `(batch, nheads, dim, dstate)` 临时张量 |
| `torch.exp(...)` | 逐元素求指数 | 又一次完整的 `(batch, nheads, dim, dstate)` 读 + 写 |
| `repeat(B, ...)` | 按分组将 `B` 复制到各个 head | 从 `(batch, ngroups, dstate)` 物化出 `(batch, nheads, dstate)` |
| `state * dA + dB * x` | 实际的状态更新 | 从全局显存读取 `state`、`dA`、`dB`、`x`，并写回新状态 |
| `torch.einsum(...)` | 输出投影 | 再次读取完整的新状态并执行张量缩并 |

按照 Nemotron v3 Super 的维度，**单次 decode 步**就会引发至少 5 次独立的全局显存往返，并分配多个形状为 `(batch, 128, 64, 128)` 的中间张量。每次向 HBM 写入中间结果再读出，在 B200 上大约消耗 1.5 TB/s 的带宽；而在 decode 期间 batch size 通常只有 1 到 4，GPU 大部分时间都在空等显存。

## 6.3 Triton Kernel：有所改善，但仍有局限

同一文件中的 Triton kernel（`_selective_scan_update_kernel`）相比 PyTorch 参考实现有所改进，它将整个 SSU 融合进了单次 kernel launch：

```python
state = tl.load(state_ptrs, mask=...)
x = tl.load(x_ptrs, mask=...).to(tl.float32)
dt = tl.load(dt_ptrs, mask=...).to(tl.float32)
if HAS_DT_BIAS: dt += tl.load(dt_bias_ptrs, mask=...).to(tl.float32)
if DT_SOFTPLUS: dt = tl.where(dt <= 20.0, softplus(dt), dt)
A = tl.load(A_ptrs, mask=...).to(tl.float32)
dA = tl.exp(A * dt[:, None])
B = tl.load(B_ptrs, mask=...).to(tl.float32)
C = tl.load(C_ptrs, mask=...).to(tl.float32)
dB = B[None, :] * dt[:, None]
state = state * dA + dB * x[:, None]
tl.store(state_ptrs, state, mask=...)
out = tl.sum(state * C[None, :], axis=1)
```

其网格为 `(cdiv(dim, BLOCK_SIZE_M), batch, nheads)`，使用手工调优的块大小：在 `dstate=128` 时取 `BLOCK_SIZE_M=4`。每个 program 实例加载一小块 `dim` 行以及完整的 `dstate` 维度。尽管这消除了中间张量，但它仍存在几个明显局限：

1. **不支持 TMA。** Triton 无法调用 Hopper 及以上架构的 Tensor Memory Accelerator，所有加载只能走标准 L2 路径。
2. **缺少 producer-consumer 重叠。** 所有加载与计算都在同一个 thread block 内按顺序执行，无法在计算当前状态分块的同时预取下一个分块。
3. **固定块大小调优。** 针对 `dstate=128` 硬编码的 `(BLOCK_SIZE_M=4, num_warps=4)` 是一种一刀切的折中方案，无法随 batch size 或 GPU 占用率自适应调整。

## 6.4 FlashInfer CUDA Kernel：三种面向特定架构的设计

我们在 FlashInfer 中的实现（`include/flashinfer/mamba/kernel_selective_state_update_stp.cuh`）提供了**三种**不同的 kernel 算法，依据 GPU 架构与工作负载规模自动分发：

### 6.4.1 Simple Kernel（Hopper 之前架构 / 小 Batch）

Simple kernel（`selective_state_update_kernel_simple`）使用 4 个协作 warp 并行完成数据加载，随后每个 warp 独立处理 `dim` 维度的一个子集：

**协作式 warp 加载。** 与其让每个线程依次加载全部输入，4 个 warp 分工协作：
- **Warp 0**：通过向量化访存事务加载 `x[dim]` 和 `state_scale[dim]`
- **Warp 1**：通过 128-bit 对齐的向量加载（`PackedAligned`）读取 `B[dstate]`
- **Warp 2**：加载 `z[dim]`（若未启用门控则置零）
- **Warp 3**：使用相同的对齐模式加载 `C[dstate]`

在 `__syncthreads()` 之后，每个 warp 处理状态矩阵中的 `rowsPerWarp = DIM / numWarps` 行。

**向量化状态访问。** 在最内层循环中，kernel 使用 `PackedAligned<state_t, stateLoadSize>` 加载状态值，其中 `stateLoadSize` 在编译期通过 `getVectorLoadSizeForFullUtilization<state_t, DSTATE>()` 计算得到，在不让 warp lane 空闲的前提下最大化 128-bit 访存事务：

```cpp
constexpr unsigned maxHardwareLoadSize = sizeof(float4) / sizeof(T);
constexpr unsigned maxLogicalLoadSize = (unsigned)DSTATE / warpSize;
return min(maxHardwareLoadSize, maxLogicalLoadSize);
```

**Warp 级归约。** 输出 `sum(state * C)` 先在每个线程内累加，再通过 `warpReduceSum` 完成归约：

```cpp
__device__ __forceinline__ float warpReduceSum(float val) {
    for (int s = warpSize / 2; s > 0; s /= 2) {
        val += __shfl_down_sync(UINT32_MAX, val, s);
    }
    return val;
}
```

整个过程全部留在寄存器中，归约不涉及任何共享内存原子操作或全局显存写入。

**自适应 dim 分块。** 当 `batch * nheads < 2 * num_SMs`（GPU 占用不足）时，kernel 会从 `(batch, nheads)` 二维网格切换到 `(batch, nheads, dim_tiles)` 三维网格，将 `dim` 维度拆分到多个 block 上以获得更高的 SM 占用率：

```cpp
if (total_blocks < num_sms * 2) {
    int const dim_tiles = (DIM + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    dim3 grid(params.batch, params.nheads, dim_tiles);
    // kernel with ROWS_PER_BLOCK=4
} else {
    dim3 grid(params.batch, params.nheads);
    // kernel with ROWS_PER_BLOCK=DIM (no tiling)
}
```

### 6.4.2 纵向 Producer-Consumer Kernel（Hopper / SM90+）

纵向 kernel（`selective_state_update_kernel_producer_consumer_vertical`）是 Hopper 及更新架构上的主力性能实现。它采用了完全不同的执行模型：**结合 TMA 的异步 producer-consumer 流水线**。

**Thread block 结构：** 共 5 个 warp = 1 个 producer warp + 4 个 consumer warp。producer 和 consumer 在不同的数据分块上并发工作，通过 `cuda::barrier` 同步：

```cpp
struct SharedStorageVertical {
    alignas(128) state_t state[numStages][rowsPerStage * dstate];  // multi-buffered state
    input_t x[dim], z[dim], B[dstate], C[dstate];
    float out[dim];
    barrier_t bar_empty[numStages];  // producer waits on these
    barrier_t bar_full[numStages];   // consumers wait on these
    barrier_t bar_consumers;
};
```

**Producer warp（warp 4）。** producer 运行在单个 lane 上（`cooperative_groups::invoke_one`），唯一职责是通过三阶段流水线编排 TMA 数据搬运：

1. **阶段 1：只读（填充流水线）：** 使用 `cp_async_bulk_tensor_4d_global_to_shared` 从全局显存加载前 `numStages=3` 个状态分块。第一个 stage 还会顺带把 `x`、`B`、`C`、`z` 和 `state_scale` 输入向量挂载到 `bar_full[0]` 上，让 consumer 在第一个计算阶段开始前拿到所有输入：

   ```cpp
   // Stage 0: load all inputs + first state tile
   sram.bar_empty[0].wait(sram.bar_empty[0].arrive());
   cuda::device::memcpy_async_tx(&sram.x[0], x_global_ptr, aligned_size_t<16>(bytesX), sram.bar_full[0]);
   cuda::device::memcpy_async_tx(&sram.B[0], B_global_ptr, aligned_size_t<16>(bytesB), sram.bar_full[0]);
   // ... C, z, state_scale similarly ...
   cde::cp_async_bulk_tensor_4d_global_to_shared(&sram.state[0][0], &tensorState,
       0, d, head, batch, sram.bar_full[0]);
   auto _ = barrier_arrive_tx(sram.bar_full[0], 1, bytesState + bytesInputs);
   ```

2. **阶段 2：稳态（读 + 写）：** 对每个分块，producer 通过 TMA（`cp_async_bulk_tensor_4d_shared_to_global`）写回此前算完的状态分块，并同时加载下一个分块：

   ```cpp
   cde::fence_proxy_async_shared_cta();  // unblock async proxy for writeback
   cde::cp_async_bulk_tensor_4d_shared_to_global(&tensorState, 0, d_write, head, batch,
       &sram.state[stage][0]);
   cde::cp_async_bulk_commit_group();
   cde::cp_async_bulk_wait_group_read<0>();
   // Then load next:
   cde::cp_async_bulk_tensor_4d_global_to_shared(&sram.state[stage][0], &tensorState, 0,
       d_read, head, batch, sram.bar_full[stage]);
   ```

3. **阶段 3：只写（排空流水线）：** 最后的 `numStages` 个分块只需执行写回。

**Consumer warp（warp 0 到 3）。** 4 个 consumer warp 按 stage 迭代，每个 warp 在每个分块中处理 `rowsPerStage / consumerWarps` 行 `dim`。同步结构非常简洁：

```cpp
for (auto dBegin = 0, stage = 0; dBegin < DIM; dBegin += rowsPerStage, stage = (stage+1) % numStages) {
    sram.bar_full[stage].wait(sram.bar_full[stage].arrive());  // wait for producer

    for (auto dd = warp; dd < rowsPerStage; dd += consumerWarps) {
        // ... load state from sram.state[stage][dd * DSTATE + i] ...
        // ... compute new_state = state * dA + dB * x ...
        // ... accumulate out_value += new_state * C ...
        // ... write new state back to sram.state[stage] ...
    }

    cde::fence_proxy_async_shared_cta();
    auto _ = sram.bar_empty[stage].arrive();  // signal producer: buffer is free
}
```

核心思路在于：当 consumer 正在计算 stage `k` 时，producer 已经在通过 TMA 加载 stage `k+1` 并写回 stage `k-1`。**这种三重缓冲将全部全局显存延迟隐藏在了计算背后**。

**TMA Tensor Map。** 状态张量由通过 `cuTensorMapEncodeTiled` 构建的 `CUtensorMap` 描述，定义了 4D 布局 `(dstate, dim, nheads, batch)` 以及分块形状 `(dstate, rowsPerStage, 1, 1)`。硬件由此能够自主搬运整个状态分块，无需 CPU 介入。

### 6.4.3 横向 Producer-Consumer Kernel（Blackwell / SM100+）

在 Blackwell GPU 上，当状态类型为 `fp16`/`bf16` 时，kernel 会自动分发到横向分块策略。它不再沿 `dim` 轴分块（纵向），而是沿 `dstate` 轴分块（横向），每个 stage 加载 `stageCols = 2 * 32 / sizeof(state_t)` 列。

主要区别在于线程到任务的映射：`consumerWarps * warpSize` 个线程分布在 `DIM` 行上，每个线程处理 `colsPerStage / lanesPerRow` 个状态列。对于较窄的状态类型，这种布局能将更多计算留在寄存器里，效果更好。

**无 bank conflict 的共享内存。** 其中一个关键细节是 `conflict_free_column` 置换函数，用来避免共享内存 bank conflict：

```cpp
template <int stateValuesPerBank, int numBanks, int colsPerStage>
__device__ __forceinline__ int conflict_free_column(int group, int baseCol) {
    auto const seq_index = group * colsPerStage + baseCol;
    auto const bankCycle = (seq_index / stateValuesPerBank) / numBanks;
    return (baseCol + stateValuesPerBank * bankCycle) % colsPerStage;
}
```

如果没有这个置换，按步长访问的线程会撞在同一个共享内存 bank 上。该函数让每 32 个 bank 的每一“轮”偏移一个槽位，彻底消除了串行化。

## 6.5 额外特性：量化状态与随机舍入

对于采用 NVFP4 量化的 Nemotron v3 Super，SSU 状态缓存可以按 `dim` 维度做块缩放（`state_scale`），以 `int16` 格式存储。FlashInfer kernel 在 warp 内实现了两遍扫描（2-pass）量化：

1. **前向遍：** 计算 `new_state` 数值，同时通过 `warpReduceMax` 跟踪 `new_state_max`。
2. **量化遍：** 计算 `encode_scale = max_representable / new_state_max`，将所有数值乘以该系数并转为 int16，同时一并写回 `decode_scale = 1/encode_scale`。

此外，当状态以 `fp16` 存储时，kernel 支持通过 Philox-4x32 PRNG（`PHILOX_ROUNDS > 0`）实现**随机舍入（stochastic rounding）**。它不再采用确定性的就近舍入，而是按概率对每个状态元素进行舍入，从而减小长序列中的系统性偏差：

```cpp
philox_randint4x<PHILOX_ROUNDS>(rand_seed, state_ptr_offset + d * DSTATE + i,
    rand_ints[0], rand_ints[1], rand_ints[2], rand_ints[3]);
rState_ptr[e] = cvt_rs_f16_f32(new_state, rand_ints[e % 4] & 0x1FFFu);
```

## 6.6 自动分发逻辑

`invokeSelectiveStateUpdate` 函数会根据 GPU 能力与工作负载自动选择最合适的 kernel：

| 条件 | 算法 | 原因 |
|------|------|------|
| Hopper 之前（SM < 9.0） | Simple | 没有 TMA 硬件 |
| Hopper/Blackwell + 小 batch（`batch*nheads < 2*num_SMs`） | Simple（分块版） | 低并行度下，按 `dim` 分块比 producer-consumer 提供更高的占用率 |
| Hopper（SM 9.x） | Vertical | TMA + producer-consumer 流水线 |
| Blackwell（SM 10.x）+ 缩放状态（`int16`） | Vertical | 横向 kernel 无法执行两遍量化（分块处理完即丢弃） |
| Blackwell（SM 10.x）+ `fp16`/`bf16` 状态 | Horizontal | 针对较小状态类型拥有更高的寄存器利用率 |
| Blackwell（SM 10.x）+ `fp32` 状态 | Vertical | 针对较大状态元素，纵向版本略快 |

通过将这套实现贡献给 FlashInfer，我们一次解决了问题，同时让多个推理框架（vLLM、SGLang 和 TRTLLM）共同受益。

# 7. 优化步骤 4：激进的 Kernel 融合

**问题：** 
在 prefill 阶段（处理初始 prompt），由于输入 batch size 和序列长度时刻在变化，我们通常无法使用 CUDA Graph。这意味着每一个单独的 PyTorch 算子都会产生一次 CPU 到 GPU 的“kernel launch”开销。当存在数百个小算子时，这些 launch 开销以及频繁读写全局显存的时间累积起来，就会造成可观的延迟。

**方案：** 
我们将级联的逐元素操作与量化步骤激进地融合进单个 kernel。这部分融合改动大多在 [NVIDIA/TensorRT-LLM#11273](https://github.com/NVIDIA/TensorRT-LLM/pull/11273) 中完成。

**底层原理：** 
将多个操作合并成一个之后，我们只需承担一次 kernel launch 开销，同时把数据保留在 GPU 高速寄存器中，而不必先写回全局显存再立刻读出。对比 PR #11273 前后的性能分析数据可以发现，仅仅移除冗余的内存拷贝 kernel（例如 `elementwise_kernel (direct_copy)`）和独立的激活 kernel，就彻底消除了超过 1,400ms 的开销。我们主要在两个方向实施了融合：

## 7.1 逐元素 Kernel 融合

在 Mamba-2 mixer 中，为 1D 卷积准备输入需要对张量进行切片和形状变换。在原生 PyTorch 中，这会强制触发一次显式且代价高昂的 `.contiguous()` 内存拷贝。我们编写了自定义 Triton kernel（如 `fuse_elementwise_ops.py` 和 `fused_split_rearrange_after_conv1d`），在执行计算的同时直接将元素按天然连续的内存布局放置。
* **结果：** 在 50K 序列长度下，这部分操作的耗时从约 2.0ms 降到了仅 0.3ms！

## 7.2 NVFP4 量化融合

要获得 NVFP4 矩阵乘法（GEMM）带来的大幅加速，模型中以 `bf16` 流转的输入数据必须先量化为 `NVFP4`。如果把量化作为单独一步来执行，就会浪费时间。我们的解决办法是把量化吸收到紧贴 GEMM 之前的操作中：

### 7.2.1 RMSNorm + NVFP4_quant 融合
Nemotron v3 Super 的层模式为 `RMSNorm -> Mixer -> MoE/MLP`。我们将 RMSNorm 和 NVFP4 量化融合进单个 CUDA kernel（`FusedAddRMSNormKernel`）。归一化计算完成后，结果在写回显存之前就立刻完成量化。这彻底消除了独立的 `flashinfer RMSNormKernel`（在我们的 profile 中节省了约 162ms）。

### 7.2.2 Relu2 + NVFP4_quant 融合
MoE 模块的共享专家路径由 `GEMM1 -> ReLU2 -> GEMM2` 组成。我们引入了 `fusedRelu2QuantizeKernel`，将 `ReLU2` 激活与供 GEMM2 使用的 `NVFP4` 量化合并为一步。这消除了独立的 `bias_bf16_relu` kernel，额外节省了约 164ms。

### 7.2.3 Gated_LayerNorm + NVFP4_quant 融合
沿用同样的模式，我们为 Mamba-2 mixer 中使用的非标准 Gated LayerNorm 实现了自定义 CUDA 版本，并直接与 NVFP4 量化融合（[PR #11473](https://github.com/NVIDIA/TensorRT-LLM/pull/11473)）。


# 8. 优化步骤 5：CausalConv1d 优化

**问题：** 
使用 Nsight Compute (NCU) 分析性能时，我们发现 `causal_conv1d_fwd_kernel` 存在严重的共享内存 bank conflict。当多个 GPU 线程同时访问映射到同一个 memory bank 的不同地址时，硬件不得不将这些请求串行化。原版 kernel 在滑动窗口卷积期间完全依赖共享内存（`smem_exchange`）完成线程间数据交换，在每个 chunk 边界处都形成了串行化瓶颈。

**方案：** 
我们重写了 `causalConv1d.cu` 中的核心数据交换路径，用硬件内建指令替换了标准数学函数，通过 2 路循环展开引入 ILP（指令级并行），并新增了两个融合 Triton kernel 以消除独立的转置操作（见 [PR #11273](https://github.com/NVIDIA/TensorRT-LLM/pull/11273)）。

**底层原理：**

### 8.1 用 Warp Shuffle 替代共享内存交换

要理解这项优化，先要看清楚该 kernel 的数据流。`causal_conv1d_fwd_kernel` 以 `kChunkSize = kNThreads * kNElts` 个元素为一个 chunk 处理输入序列。每个线程从全局显存加载一个 16 字节向量（`vec_t`，包含 `kNElts` 个元素）。由于因果卷积需要跨越线程边界的滑动窗口，每个线程都依赖其左侧相邻线程的数据，具体来说是前一个线程向量的上半部分（高半段）。

在**原版 kernel** 中，这种邻居交换完全通过共享内存完成：每个线程把自己的上半部分写入 `smem_exchange[tidx]`，调用 `__syncthreads()`，然后每个线程再从 `smem_exchange[tidx - 1]` 读取。问题在于，NVIDIA GPU 上的共享内存被划分为 32 个 bank。当连续线程读取连续的 `smem_exchange` 槽位，且这些槽位恰好映射到同一个 bank 时（16 字节宽的 `vec_t` 访问经常触发这种情况），硬件必须将读取串行化。NCU 证实，这种访问模式引发了严重的多路 bank conflict，部分访存被串行化了 4 到 8 倍。

我们的**重写方案**利用了这样一个事实：在同一个 warp（32 个连续线程）内，“从左侧相邻线程读取”的模式正好契合 `__shfl_up_sync`。这是一条 warp shuffle 指令，能够在单周期内将寄存器值从 lane `N-1` 传送到 lane `N`，完全在寄存器堆内部完成，零共享内存参与。这里的关键细节是：`__shfl_up_sync` 操作的是 32 位值，而我们的 `vec_t` 是 128 位（16 字节，由 `static_assert(sizeof(vec_t) == 16)` 强制约束）。因此我们将 `vec_t` 重新解释为 4 个 `uint32_t` 字，发射 4 条独立的 shuffle 指令。这只消耗 4 次寄存器间传输（每条都是单周期指令），远优于旧路径中的“共享内存写 → `__syncthreads()` 栅栏 → 共享内存读”（叠加 bank conflict 后需要数十个周期）。

唯一无法使用 warp shuffle 的线程是每个 warp 的 lane 0，因为它的左侧邻居位于上一个 warp，而 warp shuffle 不能跨越 warp 边界。对于每个 warp 中这唯一一个线程，我们回退到共享内存；但现在 32 个线程里只有 1 个会读取 `smem_exchange`，bank conflict 压力大约降低了 32 倍。共享内存写入仍由所有线程完成（供那些 lane 0 读取），但写操作本身比读操作更不易冲突，因为硬件可以对其进行缓冲。

### 8.2 使用只读数据缓存加载权重

卷积权重数组（`weight[kWidth]`，在 `kWidth = 4` 时通常只有 4 个值）在整个 kernel 执行期间保持不变，并会被每个线程在相同偏移处广播读取。原始代码通过普通的全局显存解引用加载权重，走的是 L1 cache。问题在于，NVIDIA GPU 上的 L1 cache 与共享内存是统一的（共享同一块片上 SRAM，按可配置比例划分）。在邻居交换带来繁重共享内存流量期间，L1 部分本就承受压力，再把权重加载放到同一路径上，只会引入额外的缓存行驱逐与竞争。

我们将权重加载改为使用 `__ldg()`（通过只读数据缓存加载），让内存获取走一条完全独立的硬件路径，即 texture/constant cache。该缓存在物理上与 L1/共享内存分区隔离，并且专门针对多线程加载同一地址的广播读模式做了优化。由于一个 block 内的所有线程加载的都是那 4 个相同的权重值，这与只读缓存的设计完美契合：一次缓存行获取就能满足所有线程，且不干扰共享内存流量。对这个 kernel 而言，这是纯粹的正收益，没有副作用，还把 L1 容量留给了对延迟更敏感的 `x_vals` 加载。

### 8.3 通过 2 路循环展开与 `__fmaf_rn` 提升 ILP

原始卷积内层循环一次只计算一个输出元素：对每个元素 `i`，遍历 `kWidth` 个滤波器抽头，用标准的 `+=`（编译器会将其实现为分开的乘法和加法）把 `weight_vals[w] * x_vals[...]` 累加到 `out_vals[i]`。这形成了一条很长的依赖链，每次 FMA 都依赖上一次的结果，GPU 在累加器就绪之前无法发射下一条指令（现代 NVIDIA SM 上的算术延迟通常为 4 到 8 个周期）。

我们的重写同时改变了两件事：

第一，**用 `__fmaf_rn` 替换 `+=`**（融合乘加，就近舍入）。在 NVIDIA GPU 上，普通的 `a * b + c` 会编译为两条指令（FMUL + FADD），并且中间乘积在相加前会被舍入，引入微小的舍入误差。`__fmaf_rn` 编译为单条 FFMA 指令，计算 `a * b + c` 时只在最后做一次舍入，同时带来更高的吞吐（1 条指令代替 2 条）和更高的数值精度（无中间舍入）。

第二，**将循环按因子 2 展开**，每次迭代计算两个独立的输出（`acc0`、`acc1`）。这对指令级并行（ILP）很关键。只有单个累加器时，warp 调度器必须等待 FFMA 结果（假设 4 个周期）才能发射下一条 FFMA，功能单元在这几个周期里只能空转。有了两个独立累加器后，调度器发射 `acc0` 的 FFMA，下一周期就能立即发射 `acc1` 的 FFMA（因为 `acc1` 对 `acc0` 没有数据依赖）。当两者都执行完时，`acc0` 的结果已经就绪，可直接进入下一轮迭代。这有效隐藏了算术延迟，让 FMA 单元接近满负荷运转。我们刻意选择因子 2（而不是 4 或 8），是因为更高的展开因子会增加寄存器压力，在受寄存器限制的 kernel 上可能降低占用率、反而损害性能。

### 8.4 Fast-math SiLU 激活

CausalConv1d kernel 可选地对每个输出元素应用 SiLU 激活（`silu(x) = x * sigmoid(x) = x / (1 + exp(-x))`）。原始实现使用了符合 IEEE-754 标准的指数函数 `expf()`。在 NVIDIA GPU 上，`expf` 是由多条指令构成的软件序列，它虽然会调用 SFU（Special Function Unit），但随后还要执行范围缩减、多项式校正与舍入修补，才能达到完整的单精度精度（约 1 ULP 误差）。这一序列通常消耗 8 到 12 条指令。

我们将其替换为两条硬件内建指令：
- **`__expf()`**：直接映射到单条 SFU 指令，不做软件校正。其误差约 2 ULP（对比 `expf` 的约 1 ULP），即结果在尾数最低位最多相差 2 个单位，对于随后立即被下游层使用的推理激活值来说完全可以忽略。由于指令数从 8 到 12 条降到了实质上 1 次 SFU 操作加少量开销，吞吐提升大约 4 倍。
- **`__frcp_rn()`**：把除法 `x / (1 + exp(-x))` 替换为乘法 `x * (1 / (1 + exp(-x)))`。GPU 内部本就是用“倒数 + 乘法”来实现除法的，但编译器的通用除法出于精度考虑可能会额外插入 Newton-Raphson 精炼步骤。`__frcp_rn` 显式调用 SFU 的单指令就近舍入倒数，避免了任何精炼开销。

第 8.3 节中的 2 路展开也同样应用在这里，每次迭代同时计算两个元素的 SiLU，让 SFU 流水线保持繁忙。由于 SFU 与 FMA 单元属于不同的功能单元，SiLU 计算不会与前一个循环中的卷积算术争用资源，进一步提升了整体吞吐。

# 9. 优化步骤 6：调优 Triton 配置

**问题：** 
在 Mamba SSM prefill 阶段，模型需要处理超长输入序列（我们的目标是 50K tokens），这带来了巨大的显存访问压力。Nsight Systems (nsys) 的剖析结果显示，State Space Duality (SSD) Triton kernel 表现偏慢，原因是它们的块大小和线程数并没有针对这一特定负载做调优。

具体来说，SSD 前向传播中最重的两个 kernel 是：
- `_chunk_scan_fwd_kernel`：执行 chunk 内递推扫描，遍历每个 chunk 中的时间步生成输出状态。这是计算最密集的 kernel，因为它为每个 head 显式物化了完整的 `(chunk_size, chunk_size)` 类注意力矩阵。
- `_chunk_state_fwd_kernel`：通过在每个 chunk 的所有时间步上累加 `B * x` 外积，计算 chunk 间的隐藏状态转移。它相当于在连续 chunk 之间传递状态信息的“桥梁”。

Mamba-2 参考实现自带的原始 Triton autotune 配置是面向旧架构（A100/H100）调优的。例如，`_chunk_scan_fwd_kernel` 的默认配置如下：

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64},
                       num_stages=3, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 64,  'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32},
                       num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32},
                       num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64,  'BLOCK_SIZE_K': 32},
                       num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64,  'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32},
                       num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64,  'BLOCK_SIZE_N': 64,  'BLOCK_SIZE_K': 32},
                       num_stages=4, num_warps=4),
    ],
    key=['chunk_size', 'nheads', 'dim'],
)
@triton.jit
def _chunk_scan_fwd_kernel(...):
    ...
```

这些配置偏向较大的 `BLOCK_SIZE_N`（256）和相对较小的 `BLOCK_SIZE_K`（32 到 64），这是针对 H100 的 L2 cache 和共享内存布局优化出来的模式。到了 Blackwell 上，这些配置导致了占用率不佳与寄存器压力过大。

**方案：** 
我没有靠人工盲猜最佳配置，而是构建了一个独立的基准测试工具，将每个 SSD kernel 单独拆出来并扫描整个配置空间。该工具会生成与 50K-token prefill 负载形状完全一致的代表性输入张量，随后剖析每一个候选配置：

```python
def benchmark_chunk_scan_configs(
    batch_size: int,
    seqlen: int,
    chunk_size: int,
    nheads: int,
    dim: int,
    dtype: torch.dtype = torch.bfloat16,
):
    """Profile _chunk_scan_fwd_kernel across all candidate autotune configs."""

    cb, x, dt, dA_cumsum, C, prev_states = generate_ssd_inputs(
        batch_size, seqlen, chunk_size, nheads, dim, dtype
    )

    nchunks = seqlen // chunk_size

    CANDIDATE_CONFIGS = [
        # Blackwell-oriented: smaller tiles, higher warp counts
        {'BLOCK_SIZE_M': 32,  'BLOCK_SIZE_N': 64,  'BLOCK_SIZE_K': 64, 'num_warps': 4, 'num_stages': 3},
        {'BLOCK_SIZE_M': 32,  'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64, 'num_warps': 4, 'num_stages': 4},
        {'BLOCK_SIZE_M': 64,  'BLOCK_SIZE_N': 64,  'BLOCK_SIZE_K': 64, 'num_warps': 8, 'num_stages': 3},
        {'BLOCK_SIZE_M': 64,  'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64, 'num_warps': 8, 'num_stages': 4},
        {'BLOCK_SIZE_M': 64,  'BLOCK_SIZE_N': 64,  'BLOCK_SIZE_K': 32, 'num_warps': 4, 'num_stages': 5},
        # Reference configs from upstream
        {'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'num_warps': 8, 'num_stages': 3},
        {'BLOCK_SIZE_M': 64,  'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32, 'num_warps': 4, 'num_stages': 4},
        {'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'num_warps': 4, 'num_stages': 4},
    ]

    results = []
    for cfg in CANDIDATE_CONFIGS:
        grid = (triton.cdiv(chunk_size, cfg['BLOCK_SIZE_M']) *
                triton.cdiv(dim, cfg['BLOCK_SIZE_N']),
                nchunks, batch_size * nheads)

        try:
            latency_ms = triton.testing.do_bench(
                lambda: _chunk_scan_fwd_kernel[grid](
                    cb, x, dt, dA_cumsum, C, prev_states,
                    chunk_size=chunk_size, dim=dim, nheads=nheads,
                    BLOCK_SIZE_M=cfg['BLOCK_SIZE_M'],
                    BLOCK_SIZE_N=cfg['BLOCK_SIZE_N'],
                    BLOCK_SIZE_K=cfg['BLOCK_SIZE_K'],
                    num_warps=cfg['num_warps'],
                    num_stages=cfg['num_stages'],
                ),
                warmup=50, rep=200,
            )
        except triton.OutOfResources:
            latency_ms = float('inf')

        output = _chunk_scan_fwd_kernel[grid](...)
        max_abs_err = (output - reference_output).abs().max().item()

        results.append({**cfg, 'latency_ms': latency_ms, 'max_abs_err': max_abs_err})

    return sorted(results, key=lambda r: r['latency_ms'])
```

我用循环对两个 kernel 分别运行了这套测试，筛掉了数值误差超出容忍阈值的配置（bf16 下要求 `max_abs_err < 1e-2`），选出帕累托最优配置：在保证精度的前提下延迟最低。

**底层原理：** 
在 Blackwell 上，`_chunk_scan_fwd_kernel` 胜出的配置是：

```python
triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64},
               num_stages=3, num_warps=8)
```

而上游默认选中的是 `BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=64`。更小的分块在 Blackwell 上胜出，原因有三点：

1. **寄存器压力与占用率的权衡。** 每个 thread block 必须把完整的 `BLOCK_SIZE_M × BLOCK_SIZE_N` 累加器分块存放在寄存器中。`128 × 256 = 32,768` 个元素几乎占满了每个 SM 的寄存器堆，将占用率限制在每 SM 1 到 2 个 block。缩小到 `64 × 64 = 4,096` 个元素后，释放出大量寄存器，使每个 SM 可以并发运行 4 个以上的 block。在具备 256 KB 寄存器堆、SM 更宽的 Blackwell 上，更高占用率直接带来更强的延迟隐藏能力，尤其有助于显存密集型的 `dA_cumsum` 和 `C` 加载。

2. **软件流水线深度（`num_stages`）。** `num_stages` 参数决定 kernel 通过 `cp.async`（或 SM90+ 上的 TMA）异步预取多少个分块。累加器消耗的寄存器减少后，我们可以采用 3 级软件流水线而不触发向 local memory 的溢出。这让显存流水线保持满载：当一个分块正在计算时，后续两个分块已经在从全局显存搬往共享内存的途中。

3. **Warp 级并行度（`num_warps=8`）。** 每个 block 有 8 个 warp（256 个线程），调度器拥有更充分的 warp 级并行度来隐藏指令延迟。结合较小的分块，每个 warp 处理 M 维度上 `64/8 = 8` 行的切片，非常契合 Blackwell 每个周期可从 4 个就绪 warp 发射指令的 warp 调度器。

总体效果上，`_chunk_scan_fwd_kernel` 在 320 个 kernel 实例（每层每个 chunk 一个）上的总墙钟时间**减少了 29%**。对 `_chunk_state_fwd_kernel` 而言，收益相对温和（3.6%），因为该 kernel 更偏显存受限（主要由外积累加主导），调整分块大小的杠杆有限。

| Kernel | 优化前 (ms) | 优化后 (ms) | 变化 (ms) | 变化比例 | 实例数 |
|--------|------------|------------|-----------|----------|--------|
| **_chunk_scan_fwd_kernel** | 670.56 | 476.10 | -194.46 | -29.0% | 320 |
| **_chunk_state_fwd_kernel** | 323.61 | 312.06 | -11.55 | -3.6% | 320 |

还有一个重要细节：Triton 内置的 `@triton.autotune` 只在 kernel 首次调用时执行扫描并缓存最优项。在生产推理服务中，序列长度会动态变化（例如 1K 与 50K），单一缓存配置在某些形状下可能不是最优的。我们通过按 `chunk_size` 和 `dim` 划分 autotune key 解决了这个问题，让 Triton 为每一种独立的问题形状分别缓存胜出配置。这样 kernel 每次都能以当前负载的最佳配置运行，同时不会重复付出自动调优开销。


# 10. 优化步骤 7：Multi-Token Prediction (MTP) 支持

**问题：** 
在标准的自回归解码中，模型每次只生成一个 token。对于延迟敏感的应用，这种逐个生成的模式往往太慢，因为 GPU 大部分时间在等待读取显存，而不是执行算术计算（处于显存带宽受限状态）。

**方案：** 
我们在 TRTLLM 中为 Nemotron v3 Super 实现了 Multi-Token Prediction (MTP) speculative decoding 支持。相关集成见 PR：[NVIDIA/TensorRT-LLM#10754](https://github.com/NVIDIA/TensorRT-LLM/pull/10754)。

**底层原理：** 
MTP 允许模型同时预测多个未来 token。模型自己充当自己的“draft”模型：轻量级 MTP 层（共享主干网络的权重）在单次前向传播中猜出接下来几个 token，随后通过验证步骤检查哪些猜测正确，并一次性接受它们。因为验证多个 token 的耗时与生成单个 token 大致相当，这大幅提高了每秒生成的 token 吞吐量，并降低了终端用户的延迟。

让这项实现格外具有挑战性的地方在于，Nemotron v3 Super 是一个**混合 Mamba-Attention** 模型。纯 Transformer 模型做 speculative decoding 只需要管理 KV cache，而我们的模型拥有**有状态的 SSM（状态空间模型）递推**和**卷积状态窗口**，在每一个投机草稿生成与验证周期中都必须正确跟踪、分支与回滚。这需要横跨 17 个文件、约 2,500 行代码的改动，覆盖模型架构、Mamba mixer、状态更新 kernel、Triton 卷积 kernel 和缓存管理。

## 10.1 架构：One-Engine MTP 设计

Nemotron v3 Super 没有在主模型旁额外部署一个独立的、更小的“draft model”（two-engine speculative decoding），而是采用 **one-engine** 设计。MTP 预测层直接追加到主干网络之后，共享同一张执行图：

```python
class NemotronHForCausalLM(SpecDecOneEngineForCausalLM):
    def __init__(self, model_config):
        super().__init__(
            model=NemotronHModel(model_config),
            model_config=model_config,
        )
        if model_config.spec_config.spec_dec_mode.is_mtp_one_model():
            # Append MTP layers directly to the backbone's layer list
            self.model.layers.extend(self.draft_model.mtp_layers)
            self.epilogue.extend(self.draft_model.mtp_layers)
            self.epilogue.append(self.spec_worker)
```

基类从标准的 causal LM 变更为 `SpecDecOneEngineForCausalLM`，由它提供投机调度、验证和 token 接受基础设施。主干网络的前向传播只覆盖前 `num_hidden_layers` 层，追加的 MTP 层仅在生成投机草稿时运行。

## 10.2 MTP 层结构：`NemotronHMTP` 与 `NemotronHMTPDecoderLayer`

每个 MTP 预测头都遵循配置中 `mtp_hybrid_override_pattern` 定义的混合模式，该模式指定了单个 MTP 步骤中 Mamba 与 attention 模块的交错排布。[`NemotronHMTP`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/models/modeling_nemotron_h.py) 模块按该模式构建各层，并挂载一个共享预测头：

```python
class NemotronHMTP(nn.Module):
    def __init__(self, model_config, layer_idx, aux_stream_dict, ...):
        super().__init__()
        self.pattern_str = config.mtp_hybrid_override_pattern
        self.layers = nn.ModuleDict()

        for step_rel_idx in range(self.pattern_len):
            char = self.pattern_str[step_rel_idx]
            is_start_of_step = step_rel_idx == 0
            is_end_of_step = step_rel_idx == self.pattern_len - 1

            # MTP layers are always unquantized (NVFP4 checkpoint stores them in bf16)
            sublayer_quant_config = self._get_mtp_sublayer_quant_config(...)
            sublayer_model_config = replace(model_config,
                                            quant_config=sublayer_quant_config,
                                            spec_config=None)

            self.layers[str(step_rel_idx)] = NemotronHMTPDecoderLayer(
                model_config=sublayer_model_config,
                layer_idx=self.layer_idx,
                has_start_projections=is_start_of_step,
                has_end_norm=is_end_of_step,
                layer_type=char,  # 'M' for Mamba, 'A' for Attention, etc.
            )
        # Reuse DeepseekV3's MTP head for the final token prediction
        self.shared_head = DeepseekV3MTPHead(model_config)
```

一个关键的设计细节是**起始投影（start projection）**：每个 MTP 步骤的第一个子层通过 `enorm`、`hnorm` 以及线性投影 `eh_proj`，将前一个预测 token 的 embedding 与主干网络的隐藏状态融合起来：

```python
class NemotronHMTPDecoderLayer(NemotronHLayer):
    def forward(self, inputs_embeds, hidden_states, residual, attn_metadata, **kwargs):
        if self.has_start_projections:
            inputs_embeds_normed = self.enorm(inputs_embeds)
            previous_hidden_states_normed = self.hnorm(hidden_states)
            fused = torch.cat([inputs_embeds_normed, previous_hidden_states_normed], dim=-1)
            if mapping.tp_size > 1:
                fused = torch.chunk(fused, mapping.tp_size, dim=-1)[mapping.tp_rank]
            hidden_states = self.eh_proj(fused)
            residual = None  # Start fresh after fusion

        # Proceed through Mamba/Attention mixer...
        hidden_states = self.mixer(hidden_states=hidden_states, attn_metadata=attn_metadata, **kwargs)

        if self.has_end_norm:
            hidden_states, residual = self.final_layernorm(hidden_states, residual)
        return hidden_states, residual
```

NVFP4 checkpoint 中的 MTP 层以未量化格式（bf16）保存。由于 TRTLLM 的 MoE 后端只支持 FP8/FP4 量化，`_get_mtp_sublayer_quant_config` 方法显式地为 MTP 子层覆写了 `quant_algo=None`，同时保留 KV cache 的量化配置。

## 10.3 难点所在：面向 Speculative Decoding 的有状态 SSM 缓存

在标准 Transformer 中，speculative decoding 相对简单：往 KV cache 中追加 draft token，完成验证，然后截断被拒绝的条目。但 Nemotron v3 Super 的 Mamba-2 层维护着**两种随每个 token 演化的可变状态**：

1. **SSM 时序状态（SSM temporal state）** `(batch, nheads, dim, dstate)`：来自 Selective State Update 的递推隐藏状态。
2. **卷积窗口状态（Conv window state）** `(batch, conv_dim, d_conv)`：因果 1D 卷积所使用的滑动窗口。

在 speculative decoding 期间，模型会生成 `k` 个 draft token。如果只有前 `j < k` 个被接受，我们就必须将 SSM 和卷积状态**回滚**到处理完第 `j` 个 token 后的数值。但递推是顺序进行的，如果不从头重放，就无法直接“撤销”状态更新。

解决办法是**中间状态缓存**。我们引入了 `SpeculativeState` 容器，在基础 `State` 上扩展出对应每个草稿步的缓冲区：

```python
@dataclass(frozen=True, kw_only=True)
class State:
    """Base state container for Mamba cache."""
    conv: torch.Tensor     # shape: (num_layers, max_batch, conv_dim, d_conv)
    temporal: torch.Tensor  # shape: (num_layers, max_batch, nheads, dim, dstate)

@dataclass(frozen=True, kw_only=True)
class SpeculativeState(State):
    """Speculative state with intermediate states for draft tokens."""
    intermediate_ssm: torch.Tensor       # (num_layers, max_batch, draft_len, nheads, dim, dstate)
    intermediate_conv_window: torch.Tensor  # (num_layers, max_batch, draft_len, conv_dim, d_conv)
```

缓存管理器的 `mamba_layer_cache()` 方法通过单次调用即可按层返回全部四个张量，避免了多次张量查找带来的开销：

```python
def mamba_layer_cache(self, layer_idx: int):
    """Get the Mamba cache state for a specific layer."""
    return self.state.at_layer_idx(layer_idx)
```

## 10.4 多 Token 状态更新 Kernel

第 6 节介绍的 Triton SSU kernel 被扩展为在单次 launch 中处理多个时间步（`T` 维度），并在每一步缓存中间状态：

```python
# In the Triton kernel: iterate over T draft tokens per sequence
current_step_idx = 0
for _ in range(T):
    # EAGLE-tree custom attention: retrieve parent state if needed
    if HAS_EAGLE_TREE_CUSTOM_ATTN_MASK:
        if current_step_idx != 0 and cache_idx >= 0:
            parent_step_idx = tl.load(retrieve_parent_token_ptr + ...)
            if parent_step_idx >= 0 and parent_step_idx < T:
                # Load state from the intermediate buffer at the parent's step
                cache_ptr = (intermediate_states_buffer
                             + cache_idx * cache_steps * nheads * dim * dstate
                             + parent_step_idx * nheads * dim * dstate + ...)
                state = tl.load(cache_ptr, mask=mask, other=0.0).to(tl.float32)

    # Standard SSU math: state = state * dA + dB * x
    dA = tl.exp(A * dt[:, None])
    dB = B[None, :] * dt[:, None]
    state = state * dA + dB * x[:, None]

    # Cache intermediate state for this draft step
    if CACHE_INTERMEDIATE_STATES:
        if state_batch_idx != pad_slot_id:
            cache_ptr_base = (intermediate_states_buffer
                              + cache_idx * cache_steps * nheads * dim * dstate
                              + current_step_idx * nheads * dim * dstate + ...)
            tl.store(cache_ptrs, state.to(cache_ptrs.dtype.element_ty), mask=mask)

    out = tl.sum(state * C[None, :], axis=1)
    # ... apply D and z gating, write output ...

    current_step_idx += 1
    # Advance pointers for next time step
    x_ptr += stride_x_T; dt_ptr += stride_dt_T; B_ptr += stride_B_T; ...

# Crucially: disable_state_update=True during verification
# so we DON'T corrupt the main state with speculative draft states
if not DISABLE_STATE_UPDATE:
    tl.store(state_ptrs, state.to(state_ptrs.dtype.element_ty), mask=mask)
```

最关键的标志是 `DISABLE_STATE_UPDATE`。在目标模型的验证前向传播过程中，主 SSM 状态**不能**被 draft token 的状态覆盖；中间缓冲区保存了每一步的快照，只有最终通过验证的步骤才会在之后提升进主缓存。

## 10.5 面向投机路径的 Triton Causal Conv1d

标准的 `causal_conv1d_update` 每次只处理一个 token。为了适配 MTP，我们需要为每条序列处理 `draft_token_num` 个 token，同时保留用于回滚的中间卷积窗口状态。该 PR 引入了新的基于 Triton 的 [`causal_conv1d_update`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/modules/mamba/causal_conv1d_triton.py)，支持带中间状态缓存的多 token 批量更新：

```python
# In Mamba2Mixer.forward() — speculative decode path:
if is_target_verify:
    draft_token_num = spec_metadata.max_draft_len + 1
    intermediate_conv_states = layer_cache.intermediate_conv_window

    # Reshape: (num_decode_tokens, conv_dim) -> (num_decodes, conv_dim, draft_token_num)
    xbc_d_reshaped = xbc_d.view(num_decodes, draft_token_num, -1).transpose(1, 2)

    xbc_d_processed = causal_conv1d_update_triton(
        xbc_d_reshaped,
        conv_states,
        self.conv1d.weight,
        self.conv1d.bias,
        activation="silu",
        conv_state_indices=state_indices_d[:num_decodes],
        intermediate_conv_window=intermediate_conv_states,
        intermediate_state_indices=self.intermediate_state_indices,
    )
```

这个 Triton 卷积 kernel 在单次 launch 中处理全部 draft token，逐 token 更新卷积窗口状态并在每一步保存中间快照。这既省掉了 `draft_token_num` 次独立 kernel launch 的开销，又确保卷积状态始终可恢复。

## 10.6 缓存提升：接受通过验证的 Draft Token

目标模型完成 draft token 验证后，缓存管理器的 `update_resources` 方法会将已接受 token 的中间状态提升到主缓存中：

```python
def update_resources(self, scheduled_batch, attn_metadata=None, 
                     num_accepted_draft_tokens=None, ...):
    if not self._is_speculative:
        return
    
    for req in scheduled_batch.generation_requests:
        req_id = req.py_request_id
        slot = self._slot_mapping[req_id]
        num_accepted = req.num_accepted_tokens  # How many draft tokens passed verification
        
        if num_accepted > 0:
            for layer_idx in range(self._num_layers):
                layer_state = self.state.at_layer_idx(layer_idx)
                # Copy the accepted step's intermediate SSM state -> main temporal state
                layer_state.temporal[slot] = layer_state.intermediate_ssm[slot, num_accepted - 1]
                # Copy the accepted step's intermediate conv window -> main conv state
                layer_state.conv[slot] = layer_state.intermediate_conv_window[slot, num_accepted - 1]
```

这一提升步骤是保证正确性的关键：如果 5 个 draft token 中有 3 个通过验证，主 SSM 和卷积状态会被精准更新为处理完第 3 个已接受 token 后的状态，第 4 和第 5 个 token 对应的投机状态则直接丢弃。

## 10.7 完整的 Speculative Decode 流程

汇总上述环节，单层 Mamba 的完整 speculative decode 流程如下：

1. **草稿阶段（Draft phase）**：MTP 层生成 `k` 个 draft token。每个 token 的 SSM 状态更新缓存在 `intermediate_ssm[step]` 中，每个卷积窗口缓存在 `intermediate_conv_window[step]` 中。主 SSM 与卷积状态**不被修改**（`disable_state_update=True`）。

2. **验证阶段（Verify phase）**：目标模型在单次前向传播中同时处理全部 `k` 个 draft token。多 token SSU kernel 在一次 launch 中跑完所有 token，利用中间状态缓冲区正确串联顺序递推（第 `i+1` 个 token 读取第 `i` 个 token 产生的状态）。

3. **接受阶段（Accept phase）**：运行时判定前 `j` 个 token 匹配。`update_resources` 将 `intermediate_ssm[:, j-1]` 和 `intermediate_conv_window[:, j-1]` 复制到主缓存中，下一个 decode 步便从正确的状态开始。

4. **拒绝恢复（Reject recovery）**：第 `j+1` 到第 `k` 个 token 会被静默丢弃，它们的中间状态将在下一个投机周期被直接覆盖。因为主状态从未遭到破坏，所以不需要显式的“回滚”操作。

这套设计为有状态的混合 Mamba-Attention 模型实现了 speculative decoding，在被拒绝的 token 上不会浪费任何显存带宽，而 one-engine 方案也避免了维护独立 draft model 带来的延迟与显存开销。


# 11. 核心经验与最佳实践

在整个 Nemotron v3 Super 的优化过程中，我积累了几条核心经验与最佳实践，希望能对其他从事 LLM 推理优化的同行有所帮助：

* **使用代理负载快速迭代：** 跑完所有可能 batch size 和序列长度的完整性能扫描极其耗时。为了加快迭代，可以选用代理负载（proxy workload），例如输入序列长度（ISL）= 1K、输出序列长度（OSL）= 1K。这能在投入全量扫描之前，快速给出方向性判断，确认某项优化是否奏效。
* **借助 AI 进行 Profile 分析：** 量化某项优化效果的好方法，是在修改前后分别跑一次 Nsight Systems (nsys) profile。之后可以把原始的 kernel 执行日志交给 AI 助手，自动比对差异并计算精确的加速比，省下数小时手工处理电子表格的时间。
* **警惕 CUDA 边界情况：** 实现自定义 CUDA kernel 时，很容易只关注“理想路径”（标准使用场景）。但实际推理中充斥着各种边界情况：未对齐的内存地址、特殊的张量 stride 和意料之外的内存布局。一定要加入严格的内存保护与回退处理，防止自定义 kernel 引发崩溃或 GPU 卡死（处理未对齐内存的示例见[这个 commit](https://github.com/NVIDIA/TensorRT-LLM/pull/11273/changes/66f64d0a9ba3ec19362fb220238dd3ebbfac8568)）。
* **注意 Triton 中的整数溢出：** 虽然 Triton 帮你抽象掉了许多底层 CUDA 内存填充的麻烦，但它也有自身的坑。我遇到的一个严重问题是整数溢出。当超长输入序列碰上大 batch size 时，总元素数很容易超过 `INT32_MAX`（21.4 亿）。如果 Triton kernel 用 32 位整数计算内存偏移，就会静默溢出并读写垃圾数据。在大型 LLM 负载中计算指针时，务必将元素索引转换为 `INT64`（修复示例见[这个改动](https://github.com/NVIDIA/TensorRT-LLM/pull/12194/changes#diff-5b2be53600df6ffe0ef82b351ae968a7389599f475df038fa92f82e78ecedfe7R45)）。

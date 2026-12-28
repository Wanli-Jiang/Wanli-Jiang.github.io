---
title: "LLM 推理中的 Piecewise CUDA Graph 与 Breakable CUDA Graph"
date: 2026-07-06
categories: [LLM, optimization]
tags: [LLM, CUDA, CUDA Graph, inference]
description: 面向现代 LLM 与 VLM 推理系统的技术笔记，梳理 Full、Piecewise 与 Breakable CUDA Graph 的机制、约束及框架实现。
---

# 1. 问题背景

大语言模型推理中有大量重复工作。在 decode 阶段，服务器会反复让 GPU 为当前活跃请求生成下一个 token。请求 ID 和 token 数值每次都在变，但计算模式往往相似：归一化、线性投影、attention、MLP、logits 计算，以及采样前的准备工作。

CUDA Graph 之所以有吸引力，是因为它可以录制一段 GPU 操作序列，并通过一次 `cudaGraphLaunch` 完成重放。这样能大幅减少 CPU 侧逐个启动大量小 kernel 的开销。

难点在于 LLM 在线服务并不是静态的。现代推理服务的一次迭代，可能同时包含 decode 请求、prefill 请求、prefix cache 命中、KV cache 更新、LoRA 适配器、MoE 路由、speculative decoding、图像 token，或者流水线并行的中间 tensor。单一整图不可能覆盖所有这些场景。

这篇笔记讨论的核心问题是：

> 推理框架如何在支持动态 LLM 和 VLM 服务负载的同时，尽量保留 CUDA Graph 的性能收益？

答案是：现代系统不再把 CUDA Graph 当成一个“非开即关”的开关，而是组合使用几种执行模式：

```text
Full CUDA Graph:
    录制完整前向路径，最适合形状稳定的 decode

Piecewise CUDA Graph:
    录制规则的可建图区域，动态区域以 eager 模式运行

Breakable CUDA Graph:
    启动单次录制流程，在指定算子周围插入运行时图断点

Eager 回退（fallback）:
    处理罕见、超大、不支持或高度动态的情况
```

为了保持术语清晰，本文只使用少量缩写。**KV cache** 指 attention 使用的键值缓存。**MLP** 指 Transformer 层中的前馈网络模块。**VLM** 指视觉语言模型。章节标题中会写全 **Piecewise CUDA Graph** 和 **Breakable CUDA Graph**；后文简写为“piecewise”或“breakable”时，均指这两种机制。

# 2. 为什么 CUDA Graph 能加速 Decode

decode 阶段很容易受限于 kernel 启动开销。每个活跃请求通常只贡献一个新的 query token，很多 kernel 的计算量很小，尤其是层归一化、残差加、量化、激活函数，以及小型或融合的线性投影 kernel。如果 CPU 需要逐个启动这些 kernel，CPU 侧开销就会明显体现在单 token 生成延迟上。

continuous batching 会让这种计算模式不断重复。它并不是说每次迭代处理的都是同一批请求，而是说服务器会在不断变化的活跃 batch 上反复执行同一类 decode 步骤。

```text
step 100:
    active requests = 29
    选择图分桶 = 32
    重放 graph_32

step 101:
    active requests = 31
    选择图分桶 = 32
    重放 graph_32

step 102:
    active requests = 28
    选择图分桶 = 32
    重放 graph_32
```

CUDA Graph 不关心请求身份，它只关心 tensor 地址、形状、kernel 启动参数以及元数据路径是否兼容。运行时会把当前请求的数据拷贝到静态缓冲区，padding 到已录制的分桶大小，重放对应的图，再切掉占位输出行。

```text
实际 batch size = 27
已录制分桶 = 32

将 27 个真实请求拷贝到静态缓冲区
补齐 5 行占位数据（padding）
重放 batch=32 的 CUDA Graph
取前 27 行输出作为真实结果
```

# 3. CUDA Graph 的核心约束

CUDA Graph 重放是用灵活性换取低启动开销，其中有四条约束最为关键。

第一，tensor 地址必须保持稳定。如果录制时某个 kernel 从地址 `0x1000` 读取数据，重放时它依然只会从 `0x1000` 读取。后续迭代如果新分配了一个位于 `0x3000` 的 tensor，已录制的图不会自动跟随这个新地址。

```text
录制阶段:
    输入 tensor 地址 = 0x1000
    输出 tensor 地址 = 0x2000

错误重放:
    新输入 tensor 地址 = 0x3000
    CUDA Graph 仍然从 0x1000 读取
```

推理框架通常通过静态缓冲区来解决这个问题：

```text
每次迭代:
    拷贝真实输入 -> static_input_buffer
    重放 CUDA Graph
    读取并切片 static_output_buffer
```

第二，已录制图的形状和启动参数是固定的。针对 `[256, 4096]` 录制的图不会自动适配 `[173, 4096]`。运行时要么切换另一张图，要么通过 padding 补齐到已录制的形状。

```text
实际 num_tokens = 173
已录制分桶 = [128, 256, 512, 1024]
选择分桶 = 256
将输入从 173 个 token padding 到 256 个 token
重放针对 256 个 token 录制的图
将输出切片回 173 个 token
```

第三，首次 JIT 编译、autotune、主机侧同步、动态显存分配以及动态控制流都不应发生在录制过程中。Triton autotune 或 Inductor 性能测试为了计时可能会调用同步接口，这在 stream capture 期间是非法的。

```text
错误做法:
    开启 CUDA Graph 录制
    首次调用 Triton kernel
    Triton 在录制期间编译或 autotune
    录制可能直接失败

正确做法:
    先对 Triton kernel 做预热（warmup）
    再开启 CUDA Graph 录制
    只录制稳定的 kernel 启动序列
```

第四，当每次服务迭代的 token 数量或 batch 结构都在变化时，单一整图无法满足需求。decode、prefill、混合 prefill/decode、多模态、LoRA 和 MoE 路径并不共享同一种稳定的执行模式。

# 4. 如何应对动态服务形状

解决思路并不是让一张图覆盖所有可能的迭代，而是把无限变化的动态负载映射到有限个稳定的重放路径上。

```text
1. 形状分桶（bucketing）+ padding
2. Full CUDA Graph 处理稳定的 decode
3. Piecewise CUDA Graph 处理 prefill 与混合迭代
4. Breakable CUDA Graph 提供动态算子的逃逸出口
5. 调度器侧主动规整 batch 形状
6. 对罕见场景保留 eager 回退
```

形状分桶把无限多种 token 数量收敛到一个有限列表：

```text
已录制分桶 = [32, 64, 128, 256, 512, 1024, 2048, 4096]

运行时 token 数:
    129  -> 分桶 256
    2066 -> 分桶 4096
    32   -> 分桶 32
    173  -> 分桶 256
```

Full CUDA Graph 负责稳定的 decode 路径：

```text
active requests = 29 -> full graph 分桶 32
active requests = 31 -> full graph 分桶 32
active requests = 35 -> full graph 分桶 64
```

Piecewise CUDA Graph 通过录制规则计算、把动态操作留在图外，来覆盖 prefill 和混合迭代：

```text
图分段 0:
    在 padding 后的 token 分桶上执行 norm + QKV 投影

eager 分段:
    使用真实元数据执行 attention 与 KV cache 更新

图分段 1:
    在 padding 后的 token 分桶上执行输出投影 + MLP
```

Breakable CUDA Graph 则在运行时插入图断点：

```text
graph_segment_0.replay()
attention_or_kv_transfer_eager()
graph_segment_1.replay()
```

调度器也可以通过规整 batch 形状来提高图命中率。例如，如果 4096 个 token 的 prefill 与已录制分桶匹配不佳，可以将其切分成四个 1024 token 的 chunk。

# 5. 预热、录制与重放

推理服务系统通常把 CUDA Graph 生命周期划分为三个阶段：

```text
1. warmup（预热）
2. capture（录制）
3. replay（重放）
```

预热阶段会真正执行前向传播，但不服务用户流量。它的目的是把所有首次运行的副作用提前到录制之前完成：Triton 编译、autotune、自定义 kernel 初始化、attention 元数据初始化、显存分配器预热，以及工作区（workspace）分配。

录制阶段只记录稳定的 GPU 执行过程：

```text
capture:
    开启 CUDA Graph 录制
    使用静态缓冲区运行前向传播
    启动已编译好的 kernel
    启动已选定的 Triton / CUDA / CUTLASS kernel
    结束 CUDA Graph 录制
```

重放阶段则是线上稳态执行路径：

```text
replay:
    将真实输入拷贝到静态缓冲区
    选择对应的已录制图分桶
    执行 cudaGraphLaunch(graph)
    切片或拷贝输出得到真实结果
```

## 5.1 选择预热形状

选择预热形状，本质上是在决定哪些运行时形状值得提前完成 JIT 编译、autotune、元数据初始化和图录制。

vLLM 采用描述符（descriptor）驱动的方式：

```text
vLLM descriptor 维度:
    graph mode: FULL / PIECEWISE
    num_tokens
    num_reqs
    uniform_token_count
    num_active_loras
```

普通 decode 与 speculative decoding 的形状描述符并不相同：

```text
普通 decode:
    num_reqs = 32
    uniform_token_count = 1
    num_tokens = 32

speculative decode:
    num_reqs = 32
    num_speculative_tokens = 4
    uniform_token_count = 5
    num_tokens = 160
```

SGLang 采用 runner 与分桶驱动的方式：

```text
SGLang decode 形状校验:
    capture_bs 来自 server_args.cuda_graph_bs 或默认值
    bs <= max_running_requests
    bs * num_tokens_per_bs 必须满足 attention TP/CP 倍数约束
    compile_bs = 按 torch_compile_max_bs 过滤后的 capture_bs
```

TensorRT-LLM 更偏向配置驱动：

```yaml
cuda_graph_config:
  enable_padding: true
  max_batch_size: 1024
```

对于 TensorRT-LLM 的 piecewise graph，关键配置项是：

```text
torch_compile_config.capture_num_tokens
```

合理的形状集合应该基于线上流量的分位数直方图来确定：

```text
decode batch P50 = 24
decode batch P90 = 56
decode batch P99 = 120

合理的 decode 分桶:
    [1, 2, 4, 8, 16, 32, 64, 128]

prefill token P50 = 200
prefill token P90 = 900
prefill token P99 = 1800

合理的 token 分桶:
    [128, 256, 512, 1024, 2048]
```

# 6. JIT Kernel、FlashInfer 与 CUDA Graph

Triton 和 FlashInfer 表面上看起来很动态，但推理框架会把动态准备阶段与静态图录制拆分开。

```text
动态准备阶段:
    Triton JIT 编译 / autotune
    FlashInfer plan
    torch.compile / Inductor 代码生成
    attention 元数据初始化

静态执行阶段:
    已编译好的 Triton kernel
    FlashInfer run()
    固定地址的元数据缓冲区
    固定地址的输入/输出缓冲区
```

对于 Triton，首次调用可能会触发编译和 autotune，因此必须在录制前完成预热。

```python
# 错误：首次调用 Triton 可能在录制期间触发 JIT 编译或 autotune
with torch.cuda.graph(graph):
    y = triton_kernel(x)

# 正确：先在图外预热
for _ in range(3):
    y = triton_kernel(x)
torch.cuda.synchronize()

with torch.cuda.graph(graph):
    y_static = triton_kernel(x_static)
```

对于 FlashInfer，`plan()` 是动态规划阶段，需要在图外运行；`run()` 则是稳定的 GPU 执行阶段，可以纳入图录制。

```python
wrapper.plan(
    kv_indptr_buf,
    kv_indices_buf,
    kv_last_page_len_buf,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    page_size,
)

out.copy_(wrapper.run(q, kv_cache))
torch.cuda.synchronize()

with torch.cuda.graph(graph):
    out.copy_(wrapper.run(q, kv_cache))
```

vLLM 会为纯 decode 的 full graph 按不同 batch size 分别准备 FlashInfer decode wrapper。SGLang 在预热阶段执行 FlashInfer autotune，并精确限定只在真正的 kernel 执行区间开启 autotune。TensorRT-LLM 在录制前创建 CUDA Graph 元数据，并明确要求预热后不得重新分配 attention 元数据内部持有的 tensor。

# 7. 占位请求与 Padding

CUDA Graph 分桶在两个环节需要用到占位数据：

```text
1. 录制期占位请求（capture-time dummy request）:
       构造有代表性的假 batch 用于图录制

2. 运行时 padding:
       将较小的真实 batch 补齐到已录制的分桶形状
```

录制期的占位请求必须保证形状正确且元数据安全。它不需要具备真实文本语义，但绝不能触发 kernel 断言、非法显存访问，或向真实请求的 KV cache 槽位写入数据。

运行时 padding 会补齐多余的请求行或 token：

```python
def prepare_decode_replay(real_batch, padded_bs):
    raw_bs = real_batch.bs

    input_ids.fill_(pad_token_id)
    positions.zero_()
    seq_lens.fill_(1)
    is_padding.fill_(True)

    input_ids[:raw_bs].copy_(real_batch.input_ids)
    positions[:raw_bs].copy_(real_batch.positions)
    seq_lens[:raw_bs].copy_(real_batch.seq_lens)
    slot_mapping[:raw_bs].copy_(real_batch.slot_mapping)
    req_pool_indices[:raw_bs].copy_(real_batch.req_pool_indices)

    is_padding[:raw_bs] = False
```

padding 填入的值必须是安全的。比如，如果 KV cache 的 0 号槽位属于某个真实请求，直接填 `slot_mapping = 0` 就会污染真实数据。正确做法是使用专用的占位 KV 槽位，或者配合 padding mask 让算子跳过这些行。

# 8. 显存模型

CUDA Graph 带来的显存开销远不止图句柄本身：

```text
CUDA Graph 额外显存开销 =
    静态输入缓冲区
  + 静态输出缓冲区
  + graph pool 预留显存
  + 可执行图元数据
  + 图内录制的中间缓冲区
  + 分段之间的交接缓冲区
  + eager 算子输出缓冲区
  + padding 引入的冗余显存
  + 后端 / autotune / workspace 缓存
```

PyTorch 的 CUDA caching allocator 会让 `nvidia-smi` 显示的数字容易引起误解。删除一个 tensor 时，显存块通常只是归还给 PyTorch 内部缓存，并不会立刻归还给 CUDA 驱动。

```text
删除 tensor:
    Python 对象消失
    显存块可能继续留在 PyTorch 缓存中

新建 tensor:
    PyTorch 直接复用缓存中的显存块
```

`torch.cuda.empty_cache()` 可以释放当前未使用的缓存块，但它无法释放存活的 tensor、模型权重、KV cache，以及仍被活跃 CUDA Graph 引用的 graph pool。

对于显存碎片严重的负载，PyTorch 提供了可扩展段选项：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

它改变了分配器的内存段管理方式，使未使用的物理显存页更容易被回收。它与 `empty_cache()` 本质不同：`expandable_segments` 改变的是显存组织方式，而 `empty_cache()` 只是一次手动释放动作。

常见显存占用的粗略量级如下：

```text
模型权重:
    8B bf16  ~= 总计 16 GB
    70B bf16 ~= 总计 140 GB，TP=8 时约 17.5 GB/GPU

KV cache:
    GQA 8B 示例 ~= 128 KB/token
    MHA 8B 示例 ~= 512 KB/token

hidden 缓冲区:
    256 个 decode token，hidden 8192，fp16  ~= 4 MB
    2048 个 prefill token，hidden 8192      ~= 32 MB

MLP 中间结果:
    2048 个 token，intermediate 28672，fp16 ~= 117 MB

logits:
    256 个 decode token，vocab 128k，fp16   ~= 62.5 MB
    2048 个 prefill token，vocab 128k，fp16 ~= 500 MB
```

Full CUDA Graph 通常额外消耗数百 MB 到数 GB 显存。Piecewise CUDA Graph 的开销可能更高，因为图的数量会随 token 分桶数和分段数成倍增长。Breakable CUDA Graph 的显存开销则取决于图断点的数量。

# 9. 哪些算子适合纳入 CUDA Graph？

判断标准并不是算子或网络层的名称，而是它的输入输出形状、tensor 地址、元数据以及副作用是否稳定。

通常适合建图的算子：

```text
RMSNorm / LayerNorm
Linear / GEMM
MLP
activation
residual add
简单量化 / 反量化（quant / dequant）
固定形状 RoPE
固定分辨率 ViT block
视觉投影层（vision projector）
```

通常不适合建图的算子：

```text
paged attention
prefill attention
混合 prefill/decode attention
动态 KV cache 更新
KV 卸载 / 加载 / 传输（offload / load / transfer）
调度器 / continuous batching 逻辑
采样 / logits processor
prefix cache 查找与插入
动态多模态打包（multimodal packing）
动态 MoE 分发 / all-to-all
```

在特定条件下可以建图的算子：

```text
MoE 专家计算
LoRA
Mamba / SSM
linear attention
RoPE / MRoPE
量化 / 反量化
ViT 图像编码器
speculative decoding 验证路径
```

由此形成了一种常见的 piecewise 划分方式：

```text
纳入图录制:
    规则稠密 tensor 计算
    norm / linear / MLP / projector / 固定形状视觉模块

留在 eager 或作为切分点:
    attention 元数据
    KV cache 布局管理
    动态路由
    运行时通信
    调度器 / 采样
    多模态打包
```

# 10. Full CUDA Graph

Full CUDA Graph 会录制整个前向传播路径，最适合形状高度稳定的 decode 阶段。

vLLM 的 full graph 是描述符驱动的，描述符涵盖 token 数量、请求数量、是否统一 token 长度以及 LoRA 状态。FlashInfer 的 full graph 支持主要面向纯 decode 场景，混合 prefill/decode 往往会回退到其他模式。

TensorRT-LLM 将对应的路径称为 generation-only CUDA Graph。它通过 `cuda_graph_config.batch_sizes` 或 `max_batch_size` 配置，运行时可自动 padding 到最接近的已录制 batch size。

SGLang 的标准 decode CUDA Graph 思路类似：针对一组 batch size 录制完整的 decode 前向图，运行时通过二分查找选中最接近的已录制分桶。

# 11. Piecewise CUDA Graph

Piecewise CUDA Graph 之所以出现，是因为 full graph 对 prefill 和混合迭代来说过于僵硬。

TensorRT-LLM 借助 `torch.compile` 实现 piecewise graph，并假定 attention 是主要的不可录制算子。attention 以 eager 模式执行，并将结果 in-place 写入由前序图分段分配的输出缓冲区。

SGLang 在 `torch.compile` 之上接入了自定义后端。编译器会在已注册的切分算子（split ops）处切开 FX graph：切分算子以 eager 模式运行，可建图的子模块则被替换为 CUDA piecewise 后端。

vLLM 早期同样使用 `torch.compile` 与 FX 图切分，并用 `CUDAGraphWrapper` 封装各个分段。较新的 BCG 工作则试图减少对编译器图切分的依赖。

# 12. Breakable CUDA Graph

Breakable CUDA Graph 不再预先切分 FX graph，而是在实际录制过程中动态插入图断点。

vLLM 的核心流程如下：

```text
开启当前图分段
执行可录制算子
遇到 eager 断点
结束当前图分段
执行 eager 函数
开启下一个图分段
```

最终录制出的可执行序列形如：

```text
[
    graph0.replay,
    eager_fn0,
    graph1.replay,
    eager_fn1,
    graph2.replay,
]
```

SGLang 通过 `@eager_on_graph` 和 `break_graph()` 提供了类似能力，既可以用于排错调试，也可以在生产环境中作为动态算子的逃逸出口。

TensorRT-LLM 目前尚未公开类似 vLLM 或 SGLang 的 BCG 机制。其公开方案仍然是 generation-only full graph 加上基于 `torch.compile` 的 piecewise graph。

# 13. 静态地址稳定性

在所有正确性要求中，最关键的不变量是图分段与 eager 边界之间的地址稳定性。

TensorRT-LLM 要求 attention 将输出写入前一个图分段分配的 tensor 中；vLLM 的 BCG 装饰器要求 eager 算子写入调用方传入的输出 tensor；SGLang 的 BCG 文档同样强调了输出写回机制。

```text
图分段 0:
    持有位于地址 A 的输出缓冲区

eager attention:
    将计算结果写回地址 A
    不能新分配并返回位于地址 B 的 tensor

图分段 1:
    继续从地址 A 读取输入
```

# 14. 主流框架实现概览

vLLM 强调描述符驱动的运行时分发，以及在 full graph 录制前创建全新的 attention 状态。它同时支持 full、piecewise 以及实验性的 breakable 路径，其中 FlashInfer 的 full graph 支持主要集中在纯 decode。

SGLang 强调 runner 与 backend 的职责分层。decode graph、piecewise graph 和 breakable graph 分别由对应阶段的 runner 和 backend 承载，并在图录制前显式执行 FlashInfer autotune 预热。

TensorRT-LLM 强调配置驱动的 generation-only full graph 以及基于 `torch.compile` 的 piecewise graph，并公开了 CUDA Graph padding 与 batch size 调优的实测性能数据。

# 15. 开放问题

## 15.1 Piecewise CUDA Graph 何时不再划算？

SGLang 报告的 prefill 加速区间跨度很大，vLLM 公开 PR 数据也显示部分 model-runner 场景收益可观。真正需要回答的是拐点在哪里：对于特定模型和硬件，计算本身何时已经完全占主导，以至于引入图切分复杂度的收益不再划算？

## 15.2 分段切到多细就算过头？

按 Transformer 层切分通常比较合理，而细到单算子级别切分往往得不偿失。评估指标不能只看吞吐量，还必须同时衡量图数量、图显存占用、启动录制耗时，以及 `cudaGraphLaunch` 本身的时间占比。

## 15.3 形状分桶应该如何调优？

TensorRT-LLM 的数据表明，更细密的 batch size 覆盖可以提升吞吐，但会增加显存占用和启动时间。SGLang 的做法是对小 token 数采用细粒度分桶，对大 token 数采用粗粒度分桶。通用原则是：高频形状用细桶，罕见的超大形状直接回退 eager。

## 15.4 Breakable CUDA Graph 能否取代基于编译器的 Piecewise Graph？

BCG 摆脱了对 `torch.compile` 的强依赖，但把复杂度转移到了运行时录制管理上。它需要细致处理图断点、eager 可调用对象重放、多 stream 汇合（stream join）、弱引用生命周期以及输出写回等问题。

## 15.5 如何强制保证静态地址不变量？

这条不变量本身很直白：下游图分段必须读取录制阶段固定的那批地址。悬而未决的工程问题是，如何借助带类型的输出缓冲区 API、调试期地址校验、自定义算子 schema 以及录制期断言，把这条隐式约定变成可见且可强制检查的约束。

# 16. 工程细节深潜

这一节保留了精简正文中容易遗漏的工程细节，写法上有意更直接，并配以具体例子与实现分析。

## 16.1 CUDA Graph 约束与典型失败模式

CUDA Graph 录制的是一份具体的 GPU 执行脚本，其中固化了 kernel 顺序、启动参数、tensor 地址以及 stream 依赖关系。重放之所以快，是因为它跳过了逐个 kernel 的 Python 解释、C++ 分发器以及驱动侧准备工作。

最常见的失败模式是地址不稳定。假设录制阶段记录了如下地址：

```text
输入 tensor 地址 = 0x1000
输出 tensor 地址 = 0x2000
```

如果重放时传入一个位于 `0x3000` 的新 tensor，图仍然会去读 `0x1000`。解决方式不是把新 tensor 传给重放接口，而是把新数据拷贝进原本的静态缓冲区。

```text
static_input_buffer  = 固定地址
static_output_buffer = 固定地址

每次迭代:
    拷贝真实输入 -> static_input_buffer
    重放 CUDA Graph
    读取 static_output_buffer
```

第二类常见失败模式是形状不稳定。针对 `[256, 4096]` 录制的图会保留由 256 个 token 算出的 grid/block 参数，它不会在运行时自动变成 173 个 token 的图。

```text
录制时:
    输入形状 = [256, 4096]
    grid = 根据 256 x 4096 计算得出

运行时:
    真实输入形状 = [173, 4096]

处理方式:
    将 173 padding 到 256
    重放 graph_256
    将输出切片回 173
```

第三类常见失败模式是在录制期间触发首次动态初始化。Triton 或 Inductor kernel 在首次调用时可能执行编译或 autotune，而 autotune 测试多个候选配置时会为了计时触发同步，这在 stream capture 期间会直接报错。

```python
# 错误：首次调用可能在录制期间触发编译或 autotune
with torch.cuda.graph(graph):
    y = triton_kernel(x)

# 正确：在图外先做预热
for _ in range(3):
    y = triton_kernel(x)
torch.cuda.synchronize()

with torch.cuda.graph(graph):
    y_static = triton_kernel(x_static)
```

第四类常见失败模式是隐藏的主机侧行为，例如 `.item()`、`.tolist()`、CPU 侧规划、动态显存分配、文件读取、`cuModuleLoadData`，以及任何会改变启动 kernel 集合的条件逻辑。

```python
score = score_tensor.item()  # 触发 GPU -> CPU 同步
if score > threshold:
    run_kernel_a()
else:
    run_kernel_b()
```

这类控制流必须移出 CUDA Graph 录制范围，或者改写成与图兼容的固定执行路径。

## 16.2 主流框架中的预热、录制与重放

三大框架在高层生命周期上基本一致，但在保护的不变量上各有侧重。

```text
warmup:
    触发首次 JIT / autotune / 延迟初始化
    分配稳定的缓冲区与 workspace
    准备元数据对象

capture:
    在 torch.cuda.graph(...) 上下文中执行代表性前向传播
    录制稳定的 kernel 启动序列

replay:
    将真实数据拷贝到静态缓冲区
    in-place 更新元数据内容
    启动已录制的图
```

vLLM 采用描述符驱动设计。每个图描述符包含图模式、token 数、请求数、统一 query 长度以及 LoRA 状态。Full CUDA Graph 的描述符更严格，因为 attention 位于图内；piecewise graph 由于 attention 留在图外，通常可以放宽对请求数的限制。

```text
vLLM descriptor:
    cg_mode = FULL or PIECEWISE
    num_tokens
    num_reqs
    uniform_token_count
    num_active_loras
```

在录制 full graph 时，vLLM 会先执行一次预热前向，再为正式录制创建全新的 attention 状态。这对包含延迟元数据初始化的后端非常重要：如果预热和录制共用同一个元数据对象，预热可能会把初始化标志置位，导致正式录制时跳过本应被录进图里的初始化 kernel。

```text
vLLM full graph:
    create_forward_fn(desc, warmup=True)
    forward_fn(NONE)          # eager 预热

    create_forward_fn(desc, warmup=False)
    with torch.cuda.graph(...):
        forward_fn(NONE)      # 录制完整前向
```

SGLang 明确拆分了 runner 和 backend 的职责。runner 负责选择分桶、构造 `ForwardBatch`、填充静态缓冲区并初始化 attention 元数据；backend 负责执行预热与实际的图录制。

```text
SGLang decode runner:
    self.warmup()
    恢复 seq_lens / seq_lens_cpu 的填充值
    按从大到小的顺序录制各 batch size

针对每个形状:
    init_forward_metadata_out_graph(...)
    run_once():
        init_forward_metadata_in_graph(...)
        model.forward(...)
    backend.capture_one(run_once, post_warmup_hook)
```

这里的 `post_warmup_hook`（通常为 `on_after_cuda_graph_warmup`）很关键，它负责清理仅在预热阶段产生的状态修改，确保正式录制从干净状态开始。

TensorRT-LLM 对何时允许录制管控得更严格。它的 CUDA Graph runner 默认禁止运行时即时录制（on-the-fly capture），而是限定在 `allow_capture()` 阶段集中完成。这样可以防止运行中途重新分配 workspace tensor，避免把已录制图中固化的地址写坏。

```text
TensorRT-LLM generation graph:
    key = (batch_size, draft_len, is_first_draft)
    WARMUP_STEPS = 2
    with torch.cuda.graph(graph, pool=memory_pool):
        forward_fn(capture_inputs)
```

## 16.3 形状选择细节

预热形状必须与录制键（capture key）精确对应，只随便跑一个占位形状是不够的。

在 vLLM 中，speculative decoding 会改变每个请求的 query 长度：

```text
普通 decode:
    num_reqs = 32
    uniform_token_count = 1
    num_tokens = 32

speculative decode:
    num_reqs = 32
    num_speculative_tokens = 4
    uniform_token_count = 5
    num_tokens = 160
```

在 SGLang 中，`num_tokens_per_bs` 会改变录制的 token 总数。同时，attention 的张量并行（TP）或上下文并行（CP）约束可能会过滤掉无法整除所需倍数的 batch size。

```text
普通 decode:
    bs = 32
    num_tokens_per_bs = 1
    num_tokens = 32

target verify:
    bs = 32
    num_tokens_per_bs = 5
    num_tokens = 160
```

在 TensorRT-LLM 中，generation-only 图的形状取自 `cuda_graph_config.batch_sizes` 或由 `max_batch_size` 自动生成，而 piecewise 图的形状则来自 `torch_compile_config.capture_num_tokens`。

```text
generation-only:
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, ...]

piecewise:
    capture_num_tokens = [1, 2, 4, 8, ..., 128, 256, 512, ...]
```

合理的分桶列表应当来自真实流量分布直方图：

```text
decode batch P50 = 24
decode batch P90 = 56
decode batch P99 = 120

合理的 decode 分桶:
    [1, 2, 4, 8, 16, 32, 64, 128]

prefill token P50 = 200
prefill token P90 = 900
prefill token P99 = 1800

合理的 token 分桶:
    [128, 256, 512, 1024, 2048]
```

## 16.4 占位请求与 Padding 细节

占位数据分为两类：

```text
录制期占位请求:
    用于预热与图录制的假 batch

运行时 padding:
    为让真实 batch 落入已录制分桶而补齐的占位行或占位 token
```

decode 阶段的 padding 示例：

```python
def prepare_decode_replay(real_batch, padded_bs):
    raw_bs = real_batch.bs

    input_ids.fill_(pad_token_id)
    positions.zero_()
    seq_lens.fill_(1)
    is_padding.fill_(True)

    input_ids[:raw_bs].copy_(real_batch.input_ids)
    positions[:raw_bs].copy_(real_batch.positions)
    seq_lens[:raw_bs].copy_(real_batch.seq_lens)
    slot_mapping[:raw_bs].copy_(real_batch.slot_mapping)
    req_pool_indices[:raw_bs].copy_(real_batch.req_pool_indices)

    is_padding[:raw_bs] = False
```

padding 值必须保证安全。`slot_mapping = 0` 并不天然安全，因为 KV cache 的 0 号槽位可能正被真实请求占用。应当分配专用的占位 KV 槽位，或确保 attention 和 logits 逻辑显式跳过 padding 行。

对于 piecewise graph，padding 通常按 token 总数对齐：

```text
real_num_tokens = 173
captured bucket = 256

hidden_states[0:173]   = 真实 token
hidden_states[173:256] = 全零或占位填充
```

如果 attention 在两个图分段之间以 eager 模式执行，它可以只计算真实 token，但结果必须写入下一个图分段已知的静态输出缓冲区。

```python
attn_out.zero_()
attention_eager(
    hidden_states[:raw_tokens],
    metadata_for_raw_tokens,
    out=attn_out[:raw_tokens],
)
graph1.replay()  # 读取 attn_out[0:bucket]
```

## 16.5 Triton 与 FlashInfer 细节

Triton 的 JIT 编译和 autotune 必须放在图录制之前完成。

```python
# 错误：首次调用可能在录制期间触发编译或 autotune
with torch.cuda.graph(graph):
    y = triton_kernel(x)

# 正确：先预热
for _ in range(3):
    y = triton_kernel(x)
torch.cuda.synchronize()

with torch.cuda.graph(graph):
    y_static = triton_kernel(x_static)
```

FlashInfer 将 `plan()` 与 `run()` 拆分为两步：

```text
plan():
    动态元数据规划，运行在图外

run():
    GPU kernel 执行，可被录制进图
```

正确用法如下：

```python
wrapper.plan(...)
out.copy_(wrapper.run(q, kv_cache))
torch.cuda.synchronize()

with torch.cuda.graph(graph):
    out.copy_(wrapper.run(q, kv_cache))
```

vLLM 为纯 decode full graph 按每个图 batch size 准备 FlashInfer decode wrapper；SGLang 在 CUDA Graph 录制前运行 FlashInfer autotune，并把范围严格限制在实际的 kernel 执行上；TensorRT-LLM 在录制前创建 CUDA Graph attention 元数据，并要求元数据 tensor 只能 in-place 更新而不能重新分配。

## 16.6 显存开销细节

显存占用大头通常是模型权重和 KV cache，但 CUDA Graph 的额外显存占用仍然可能直接决定服务器是否还有余量容纳大容量 KV cache。

```text
显存占用排序:
    1. 模型权重
    2. KV cache
    3. CUDA Graph pools / 静态缓冲区 / workspaces
    4. logits 与大尺寸中间缓冲区
    5. 可执行图元数据
    6. 分配器缓存与显存碎片
```

单卡每个 token 的 KV cache 字节数计算方式为：

```text
KV bytes =
    2                         # K 和 V
  * num_layers
  * local_num_kv_heads
  * head_dim
  * bytes_per_element
```

以一个 GQA 8B 模型为例：

```text
2 * 32 * 8 * 128 * 2 bytes
= 128 KB/token

100k tokens ~= 12.8 GB
```

如果是带有 32 个 KV head 的 MHA 模型：

```text
512 KB/token
100k tokens ~= 51.2 GB
```

几个常见缓冲区的估算量级：

```text
hidden 缓冲区:
    2048 tokens * 8192 hidden * 2 bytes ~= 32 MB

QKV 缓冲区（MHA 近似）:
    3 * 2048 * 8192 * 2 ~= 96 MB

MLP 中间结果:
    2048 * 28672 * 2 ~= 117 MB

prefill logits:
    2048 * 128000 * 2 ~= 500 MB
```

按图模式粗略估算 CUDA Graph 开销：

```text
Full CUDA Graph:
    约 100 MB 到数 GB，取决于 batch 大小、logits 与 workspace

Piecewise CUDA Graph:
    数百 MB 到数 GB，取决于 token 分桶数量与分段数

Breakable CUDA Graph:
    断点很少时接近 Full CUDA Graph
    按层设置大量断点时接近 Piecewise CUDA Graph
```

PyTorch caching allocator 同样会保留已申请的显存。`expandable_segments:True` 可以缓解动态形状负载下的显存碎片，`empty_cache()` 则是手动释放当前未使用的缓存块。但两者都无法释放存活的 tensor、KV cache，以及仍被活跃图引用的 graph pool。

## 16.7 算子分类细节

通常适合建图的算子：

```text
RMSNorm / LayerNorm
Linear / GEMM
MLP
activation
residual add
简单量化 / 反量化（quant / dequant）
固定形状 RoPE
固定分辨率 ViT block
视觉投影层（vision projector）
```

通常不适合建图的算子：

```text
paged attention
prefill attention
混合 prefill/decode attention
动态 KV cache 更新
KV 卸载 / 加载 / 传输（offload / load / transfer）
调度器逻辑
采样 / logits processor
prefix cache 查找与插入
动态多模态打包（multimodal packing）
动态 MoE 分发 / all-to-all
```

条件性可建图的算子：

```text
MoE 专家计算
LoRA
Mamba / SSM
linear attention
RoPE / MRoPE
量化 / 反量化
ViT 图像编码器
speculative decoding 验证路径
```

决定算子能否建图的从来不是层的名字，而是形状、地址、元数据以及副作用是否稳定。

## 16.8 各框架实现要点

vLLM 同时具备 full、piecewise 和 breakable 三条路径，由 dispatcher 在运行时决定执行模式。full 路径最适合规格统一的 decode；piecewise 路径依托编译后的图结构与 CUDA Graph wrapper；breakable 路径则记录由图重放可调用对象与 eager 可调用对象交替组成的执行序列。

SGLang 具备标准 decode CUDA Graph、piecewise CUDA Graph 和 breakable CUDA Graph。它的 runner 与 backend 分层设计，使分桶选择、静态缓冲区填充、元数据初始化以及后端录制这几步的职责边界非常清晰。

TensorRT-LLM 提供 generation-only CUDA Graph 以及基于 `torch.compile` 的 piecewise CUDA Graph。在公开设计中，它没有暴露类似 vLLM 或 SGLang 的 breakable graph 机制；其 piecewise 方案依赖 attention 将结果写回图所管理的缓冲区。

三个框架背后共通的核心模式可以归纳为：

```text
把动态工作全部前置到录制之前
只录制稳定不变的执行路径
保持 tensor 地址全程稳定
对元数据采用 in-place 更新
遇到不支持的形状或元数据路径时及时回退
```

# 参考资料

1. [TensorRT-LLM: Torch Compile & Piecewise CUDA Graph](https://nvidia.github.io/TensorRT-LLM/latest/features/torch_compile_and_piecewise_cuda_graph.html)
2. [SGLang: Piecewise CUDA Graph](https://docs.sglang.io/docs/advanced_features/piecewise_cuda_graph)
3. [SGLang: Breakable CUDA Graph](https://docs.sglang.io/docs/advanced_features/breakable_cuda_graph)
4. [vLLM API: `vllm.compilation.breakable_cudagraph`](https://docs.vllm.ai/en/latest/api/vllm/compilation/breakable_cudagraph/)
5. [vLLM PR: Experimental Breakable CUDA Graph](https://github.com/vllm-project/vllm/pull/42304)
6. [PyTorch Blog: Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)
7. [Fireworks.ai: Speed, Python: Pick Two. How CUDA Graphs Enable Fast Python Code for Deep Learning](https://fireworks.ai/blog/speed-python-pick-two-how-cuda-graphs-enable-fast-python-code-for-deep-learning)
8. [PyTorch Blog: Compile to Speed Up Inference on Llama 2](https://pytorch.org/blog/pytorch-compile-to-speed-up-inference/)
9. [vLLM source: `vllm/v1/cudagraph_dispatcher.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/cudagraph_dispatcher.py)
10. [vLLM source: `vllm/v1/worker/gpu/cudagraph_utils.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/cudagraph_utils.py)
11. [vLLM source: `vllm/compilation/cuda_graph.py`](https://github.com/vllm-project/vllm/blob/main/vllm/compilation/cuda_graph.py)
12. [TensorRT-LLM source: `tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py)
13. [TensorRT-LLM blog: Tuning CUDA Graph Batch Sizes for Higher Output Throughput](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog20_Tuning_CUDA_Graph_Batch_Sizes_for_Higher_Output_Throughput.md)
14. [TensorRT-LLM runtime examples: CUDA Graph configuration](https://nvidia.github.io/TensorRT-LLM/latest/examples/llm_runtime.html)
15. [SGLang source: `python/sglang/srt/model_executor/cuda_graph_runner.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/cuda_graph_runner.py)
16. [SGLang source: `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py)
17. [SGLang PR: Cuda Graph Runner/Backend Refactor](https://github.com/sgl-project/sglang/pull/23906)
18. [vLLM PR: Enable piecewise and full CUDA graphs for pipeline parallelism](https://github.com/vllm-project/vllm/pull/35162)
19. [vLLM PR: Change default CUDA graph mode to FULL_AND_PIECEWISE](https://github.com/vllm-project/vllm/pull/25444)
20. [TensorRT-LLM Architecture Overview: CUDA Graph padding](https://nvidia.github.io/TensorRT-LLM/architecture/overview.html)
21. [SGLang CUDA Graph docs: performance impact and PCG schedule](https://sgl-project-sglang-93.mintlify.app/optimization/cuda-graph)
22. [SGLang PR: Experimental Breakable Piecewise CUDA Graph](https://github.com/sgl-project/sglang/pull/22218)

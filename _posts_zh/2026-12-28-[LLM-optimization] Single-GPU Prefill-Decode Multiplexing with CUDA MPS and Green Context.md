---
title: "同一张 GPU 上拆分 Prefill 和 Decode：CUDA MPS、Green Context 与 SGLang PD-Multiplexing 详解"
date: 2026-12-28
categories: [LLM, optimization]
tags: [CUDA, MPS, Green-Context, PD-Disaggregation, PD-Multiplexing, Blackwell, B300, sglang, LLM-Serving, MoE, Roofline, CUDA-Graph, VMM]
description: "写给做 LLM 推理系统和 GPU 性能优化的开发者。从单卡资源守恒讲起，在单张 B300（152 SM，1400 W）上实测 CUDA Context 时间片轮转、Roofline 与 0.58x 混批权重复用、1400 W 功耗墙频率回升、CUDA MPS 限额与优先级、6 步 Green Context Driver API 以及用 128 KiB 动态共享内存验证跨进程 %smid 虚拟化；结合 SGLang PD-Multiplexing（ASPLOS '26 MuxWise）源码与合成 MoE 复现数据，说明单卡空间复用的适用边界与选型规则。"
---

这篇文章写给做 LLM 推理系统和 GPU 性能优化的开发者。在多卡部署里，把 Prefill 和 Decode 分到不同的 GPU 上，往往能让每卡平均吞吐和解码延迟同时优于混跑。于是经常有人问：如果只有一张 GPU，或者不想付跨卡传 KV cache 的网络开销，能不能把 Prefill 和 Decode 拆成两个进程放到同一张卡上，用 CUDA MPS 或 Green Context 并行跑，再用 CUDA VMM 共享模型权重？

读完之后，你应该能回答五个问题：

1. 不开 MPS、开 MPS、同进程多 Stream 和 Green Context 在 GPU 硬件调度上各有什么区别；
2. 为什么只给 Decode 设 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 会让 Decode 更慢，而不是保护它；
3. 为什么 50% 的 SM 单独跑大矩阵乘能达到全卡的 69%，两半同时跑却只有 98%；
4. SGLang PD-Multiplexing（MuxWise）是怎么用 Green Context 和按层预填在紧 TBT SLO 下赢过 Chunked Prefill 的，以及它在 MoE 负载上的 HBM/L2 争用有多大；
5. 在单卡和多卡的真实在线推理里，什么时候该用聚合混批，什么时候适合单卡复用，什么时候应该用多卡 P/D 分离。

按阅读目的可以跳读：只看结论和架构选型，读第 0、1、7、8 节；看底层 CUDA 调度、MPS 和 Green Context 编程，读第 2、3、4 节；看 SGLang PD-Multiplexing 源码和 MoE 复现，读第 5、6 节。

**资料来源与测试环境**

| 来源 | 版本与说明 |
| --- | --- |
| NVIDIA 官方文档 | CUDA MPS Documentation（*When to Use MPS*、*Appendix: Environment Variables*）、CUDA Driver API（Green Context、Virtual Memory Management） |
| 开源实现与论文 | SGLang `v0.5.23`（`a63ea5442b`），MuxWise（ASPLOS '26，[arXiv:2504.14489](https://arxiv.org/abs/2504.14489)），LMSYS PD-Multiplexing 博客（2025-09-28），Bullet（[arXiv:2504.19516](https://arxiv.org/abs/2504.19516)） |
| 实测硬件与软件 | 单张 NVIDIA Blackwell Ultra GPU（B300 / GB300 级，`sm_103`，152 个 SM，最大 SM 频率 2070 MHz，功耗上限 1400 W，实测 HBM 带宽约 6.9 TB/s），CUDA 13，PyTorch 2.x，`cuda-python` |

- 第 2、3、4、6 节的微基准全部用标准 PyTorch（`torch.mm`、`torch.bmm`、`torch.add`、`torch.cuda.CUDAGraph`）和 `cuda-python` 编写，不依赖特定模型权重，文中附有矩阵形状和核心代码，可在任意 Hopper 或 Blackwell GPU 上复现。
- 第 7 节讨论稀疏 MoE 在线推理服务（长上下文多轮对话、投机解码、高前缀缓存命中）的端到端规律，只使用归一化后的相对比例。

---

# 0. 先给结论

如果时间有限，读这一节就够了。

1. **同一张卡上，MPS 不会增加算力或 HBM 带宽。** 两个 MPS 客户端不设限额（100/100）时，吞吐行为和单进程开两条 CUDA Stream 基本一致（8 组负载里 7 组的差值 ≤ 0.002）。MPS 解决的是不开 MPS 时两进程做硬件时间片轮转的问题，时间片切换会把归一化总吞吐（Weighted Speedup）拉低到串行的 0.81 到 0.95。
2. **`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 是每个进程自己的上限，不是独占预留。** 给 Prefill 设 100%、给 Decode 设 30% 时，Prefill 依然可以用满全部 152 个 SM；在 30 ms 对齐任务测试里，Decode 前半段照样要等 Prefill，后半段独自收尾时又被自己限制在 44 个 SM 内，耗时倍率反而从 2.04× 变差到 2.85×。在 MPS 下保护 Decode，只能限制 Prefill 或调优先级。
3. **MPS 客户端优先级和 CUDA Stream 优先级对应同一套硬件调度机制。** 两者在 6 组非极小核负载里的相对吞吐差值不超过 0.005。优先级只影响调度器挑选下一个就绪线程块的顺序，不会抢占已经在 SM 上运行的线程块。
4. **只有两个负载的瓶颈错开时，空间复用才能做出大于 1.0 的归一化总吞吐。** 计算密集的 Prefill GEMM 搭配 16 行 Decode GEMM 或纯 HBM 拷贝，在 50/50 限额下归一化总吞吐可达 1.23 和 1.18。Decode 批涨到 256 行或 1024 行后，Decode 自己也会大量占用 Tensor Core 和功耗，所有 MPS 设置下的归一化总吞吐都落回 0.91 到 1.06。
5. **1400 W 功耗墙让 SM 缩容不呈线性。** 在 B300 上，152 SM 满载跑大矩阵乘会触及 1400 W 软件功耗上限，SM 频率降到 1672 MHz。限制到 76 SM（50%）后，频率回升到 2000 MHz 以上，单跑速度为全卡的 0.69。但两个 76 SM 同时跑会再次触发 1400 W 功耗上限，频率降回 1665 MHz，归一化总吞吐只有 0.98。
6. **聚合混批能省一次权重读取。** 把 256 行 Decode 并进 4096 行 Prefill GEMM，多出来的 256 行只增加 30.8 µs，是单独跑一次 256 行 GEMM（53.3 µs）的 0.58 倍，因为 256 MiB 权重只需从 HBM 读一次。拆成两个独立进程后，即便用 CUDA VMM 共享物理显存省下容量，两边的 kernel 每一步仍要各自读一遍权重。
7. **跨进程验证 SM 隔离时不能直接比较 `%smid`。** 每个 MPS 客户端看到的 `%smid` 都是独立从 0 开始虚拟化编号的。用 128 KiB 动态共享内存（使驱动保证每 SM 最多驻留 1 个 CTA）配合 `%globaltimer` 扫描线实测：互补 Green Context（72/80 SM）12 轮全部达到 152 个物理 SM 同时满载；纯 MPS 47%/53%（70/80 SM，和为 150 ≤ 152）每轮都会在 6 到 8 个 SM 上发生重叠。
8. **SGLang PD-Multiplexing（MuxWise）优化的是严格 TBT SLO 下的 Goodput，不是无约束峰值吞吐。** 在 B300 合成 MoE 负载上，要求 Decode 步 P90 不超过独占的 1.25× 到 1.50× 时，Green Context 加按层预填的预填吞吐是聚合混批的 2.2 到 2.5 倍（更大批下可达 3.7 倍）。但 Green Context 不隔离 HBM 和 L2，两边同时运行会让 Decode 变慢 24% 到 58%；放开步长上限后，最好分区的总吞吐（1.21）与大块混批（1.22）持平。
9. **选型规则**：单卡追总吞吐，用大块 Chunked Prefill 聚合服务；两张及以上 GPU 追总吞吐，用多卡 P/D 分离（如 1P1D）；只有一张卡、处于中低并发且看重低 ITL / 长输出或严格 TBT SLO 时，才考虑单卡 MPS 或单进程 Green Context。

---

# 1. 问题背景

## 1.1 Prefill 和 Decode 的硬件瓶颈差异

一条 LLM 推理请求包含两个阶段：

- **Prefill（决定 TTFT）**：一次处理几千到上万个输入 token。矩阵乘行数大，权重从 HBM 读进片上后被复算几千次，主要受限于 Tensor Core 算力和整卡功耗。
- **Decode（决定 ITL / TBT）**：逐个 token 生成。即使用 Continuous Batching 攒批，每条活跃请求每步也只贡献 1 行（启用 MTP-3 投机解码时为 4 个验证位置）。在中低并发下，每步都要把几十 GiB 的模型权重和 KV cache 从 HBM 搬进芯片，计算量却不大，主要受限于 HBM 带宽。

把这两个阶段部署到 GPU 上，常见的做法有四种。

![四种 Prefill-Decode 服务架构与每卡资源守恒边界](/assets/img/posts/single-gpu-pdmux/zh/fig1-four-paradigms.png)
_图 1：四种 Prefill-Decode 服务架构与每卡资源守恒边界。_

| 架构方式 | 进程与调度 | KV cache 存放方式 | 主要优点 | 主要代价 |
| --- | --- | --- | --- | --- |
| **单卡聚合（Chunked Prefill）** | 1 进程，1 调度器 | 单个共享池，零拷贝 | 全局调度视野；混批时 Decode 复用 Prefill 读进来的权重；无交接开销 | 大块 Prefill 会拉长同一步里的 Decode 延迟；小块会降低 GPU 利用率 |
| **多卡 P/D 分离（如 1P1D）** | 多进程，分占不同 GPU | 跨卡传输（NVLink / RDMA） | 两类负载物理隔离，显存、批大小和 CUDA Graph 可分别调优 | 至少需要 2 张卡；输入输出比例变化时，静态配比可能出现一侧空闲 |
| **单卡双进程 MPS P/D** | 2 进程共占 1 张卡 | 各自维护做卡内拷贝，或经 CUDA VMM / IPC 共享物理池（第 5.4 节） | Decode 不再被大混批步打断，中低并发下尾部 ITL 更稳定；模型前向与图捕获基本无需大改 | 两个调度器各自决策；权重各读一遍；共享 SM、HBM 带宽与功耗；零拷贝需跨进程 KV 元数据协调 |
| **单进程 PD-Multiplexing** | 1 进程，1 调度器 | 单个共享池，零拷贝 | 保留统一 KV 池零交接；Green Context 硬隔 SM，紧 TBT SLO 下预填吞吐高 | 共享 HBM 和 L2 带宽；多套分区 CUDA Graph 占显存；框架功能兼容性受限 |

## 1.2 三行资源不等式：显存容量和算力带宽是两笔账

把吞吐除以服务 GPU 数量（`tokens/s/GPU`），三种部署方式的资源边界可以写成三行：

```text
单卡聚合 (Chunked Prefill):    Prefill + Decode                                    <= 1 张卡  （单调度器 + 混批权重读 1 遍）
单卡空间复用 (MPS / GC P/D):   Prefill + Decode + SM/HBM/功耗干扰 + 交接开销        <= 1 张卡  （权重读 2 遍；双进程拆分调度）
多卡 P/D 分离 (例如 1P1D):     Prefill <= 1 张卡，  Decode <= 1 张卡                          （无共置干扰 + 按单一角色调优）
```

用 CUDA VMM 共享只读模型权重、甚至借用 KV 页，能省下几十到上百 GiB 显存，解决的是"两个进程能不能装进一张卡"的容量问题，不会增加一瓦功耗、一个 SM 或一字节每秒的 HBM 带宽。

多卡 1P1D 每卡吞吐能超过单卡聚合，前提是每张卡只跑一种负载时的效率高于混跑。把两个进程放回同一张卡，既拿不到物理隔离，又失去了聚合混批的权重复用和全局调度，所以在高吞吐饱和区很难超过聚合。

下面几节在单张 B300 上逐项测出这三行不等式里的具体数字。

---

# 2. GPU 硬件调度与资源账

## 2.1 Context、Stream 与时间片轮转

在单张 152 SM 的 B300 上同时跑两个 bf16 矩阵乘（后文第 2、3 节统一用行数区分微基准里的具体内核，避免和"Prefill/Decode 阶段"或"SM 分区数"混淆）：
- `P4096`：`[4096, 2048] × [2048, 65536]`，模拟 Prefill 大矩阵乘。
- `D256`：`[256, 2048] × [2048, 65536]`，模拟中等批量 Decode 矩阵乘（其余还有 `D16`、`D1024`、`Fused4352`、`KV`、`tiny`，见第 2.3 节）。

在同一个 Python 进程里，用两条 `torch.cuda.Stream()` 提交：

```python
s_left = torch.cuda.Stream()
s_right = torch.cuda.Stream()

with torch.cuda.stream(s_left):
    torch.mm(x_p4096, w, out=out_p4096)
with torch.cuda.stream(s_right):
    torch.mm(x_d256, w, out=out_d256)
```

从 Python 调用到 SM 执行经过四层：
1. **CUDA Context**：进程第一次使用 GPU 时由驱动创建，保存虚拟地址页表、硬件状态和队列资源。
2. **硬件工作队列（Hardware Work Queue）**：同一 Context 内的多条 Stream 映射到不同的硬件环形队列，CPU 写入命令描述符并通知 GPU 取指令后立即返回。
3. **CTA 调度器（GigaThread Engine）**：把每个 kernel 拆成若干 **CTA（Thread Block，线程块）**。只要某个 SM 上有足够的寄存器、共享内存和 Warp 槽位，调度器就派发下一个就绪 CTA。CTA 上 SM 后默认一直运行到结束，不会被普通调度抢占。
4. **SM 槽位与波次（Wave）**：`P4096` 拆出的 CTA 会占满全部 152 个 SM。此时 `D256` 虽已在自己的队列中就绪，但没有空槽位，只能等 `P4096` 进入未填满整卡的尾波（Tail Wave）或两个 `P4096` 内核之间的切换间隙。

把两段代码拆成两个独立进程、并且不开 MPS 时，情况发生变化：
- 两个进程各自持有一个独立的 CUDA Context（Context A 和 Context B）。
- 未启用 MPS 或 MIG 时，GPU 硬件同一时刻只能挂载一个 CUDA Context 到调度器上。
- 两边持续提交任务时，驱动和硬件只能做**时间片轮转（Time-Slicing）**：交替暂停、保存上下文、切换页表再恢复执行。每次切换都会引入保存恢复开销并降低缓存命中率，且时间片内部无法空间重叠。

## 2.2 微基准的两个标准测试与读法

第 2、3 节用同一套微基准对比 8 组双任务并发组合（按"左侧任务 + 右侧任务"排列，例如 `P4096 + D256`、`D256 + D256`、`P4096 + P4096`、`tiny + tiny`）。每个内核都预先把固定数量的算子录成一张 CUDA Graph（`P4096` 和 `Fused4352` 每次重放包含 2 个 GEMM，`D16`/`D256`/`D1024`/`KV` 包含 8 次操作，`tiny` 包含 256 个小核）。测试前先在 `solo` 模式（不开 MPS，独占整张 152 SM GPU）下测出单次图重放的中位设备耗时 `replay_ms`（如 `P4096 = 0.971 ms`，`D256 = 0.426 ms`），再跑两套测试：

1. **测试 A：稳态持续并发吞吐（1 秒连续运行）**
   - 左侧任务和右侧任务同时不停循环重放 CUDA Graph 满 1 秒（每次提交约 4 ms 的小块，通过 `Event.query()` 保持 2 个事件在途，防止 CPU 阻塞造成空档），测出各自在并发下的实际重放速率，再除以各自 `solo` 独占整张卡时的速率：
     ```text
     左侧相对吞吐 = 左侧并发速率 / 左侧独占速率
     右侧相对吞吐 = 右侧并发速率 / 右侧独占速率
     归一化总吞吐 (Weighted Speedup) = 左侧相对吞吐 + 右侧相对吞吐
     ```
   - `左侧相对吞吐 + 右侧相对吞吐` 即体系结构里的 **Weighted Speedup**：`1.00` 表示两边只是把一张卡平分（零和），`> 1.00` 表示利用了对方空置的硬件部件，`< 1.00` 表示并发损耗导致总产出低于串行。
2. **测试 B：30 ms 同步起跑延迟测试（各跑固定 30 ms 工作量）**
   - 按 `solo` 校准结果给每个内核固定一个重放次数 `n = round(30 ms / replay_ms)`（例如 `P4096` 固定跑 31 次重放、`D256` 固定跑 70 次重放）。无论切到哪种并发模式，每一轮测试里两侧各自做的都是**独占全卡时正好耗时 30 ms 的相同工作量**。
   - 每一轮测试，左侧和右侧在主机端 `Barrier` 对齐后**同一时刻启动**，各自把 `n` 次图重放提交到自己的 Stream 上，并用一对 CUDA Event（`a.record()` 到 `b.record()`）分别记录**从自己启动到自己把 `n` 次重放全部跑完所花的设备耗时** `T_left_pair` 和 `T_right_pair`（重复 8 轮取中位数）。谁先跑完谁就停下，慢的一方把剩下的工作独自跑完。
   - 除以各自在 `solo` 独占跑这 `n` 次重放的耗时（均约 30 ms），得到两侧的**耗时倍率（Slowdown）**：
     ```text
     左侧耗时倍率 = T_left_pair  / T_left_solo    （左侧完成 30 ms 工作花了独占时的几倍时间）
     右侧耗时倍率 = T_right_pair / T_right_solo   （右侧完成 30 ms 工作花了独占时的几倍时间）
     ```
   - **怎样读懂 `左 / 右 耗时倍率`**：
     - **理想完全并行（零争用）**：两边各花 30 ms 同时结束，记为 **`1.00× / 1.00×`**。
     - **无切换损耗的排队串行（先跑左侧再跑右侧）**：左侧花 30 ms 跑完（`1.00×`），右侧等 30 ms 再跑 30 ms、总共花 60 ms（`2.00×`），记为 **`1.00× / 2.00×`**。
     - **两进程不开 MPS（硬件时间片轮转）**：硬件在 Context A 和 Context B 之间来回切时间片，两边推进速度几乎一样慢，直到约 **72 ms** 才几乎同时跑完，所以记为 **`2.39× / 2.42×`**。两侧耗时都超过了 `2.00×`，说明整对任务比排队串行（60 ms）还慢了约 12 ms（损耗来自上下文切换）。

下面把**两进程不开 MPS**、**同进程两 Stream** 和 **双进程 MPS 100/100** 三种模式用相同口径摆在同一张表里对比（表中所有 `(左 / 右)` 严格对应第一列 `左侧 + 右侧` 的顺序）：

| 负载组合（左 + 右） | 不开 MPS：总吞吐 (左 / 右) | 不开 MPS：30 ms 耗时倍率 (左 / 右) | 同进程两 Stream：总吞吐 (左 / 右) | 同进程两 Stream：30 ms 耗时倍率 (左 / 右) | MPS 100/100：总吞吐 (左 / 右) | MPS 100/100：30 ms 耗时倍率 (左 / 右) |
| --- | --- | --- | --- | --- | --- | --- |
| P4096 + D16 | **0.84** (0.44 / 0.40) | **2.41× / 2.44×** | 1.02 (0.94 / 0.08) | 1.08× / 2.01× | 1.02 (0.94 / 0.08) | 1.08× / 2.02× |
| P4096 + D256 | **0.84** (0.44 / 0.40) | **2.39× / 2.42×** | 1.02 (0.92 / 0.10) | 1.12× / 2.04× | 1.01 (0.92 / 0.10) | 1.12× / 2.04× |
| P4096 + D1024 | **0.85** (0.43 / 0.42) | **2.37× / 2.37×** | 1.00 (0.79 / 0.21) | 1.24× / 1.99× | 1.00 (0.79 / 0.21) | 1.24× / 2.00× |
| P4096 + KV | **0.90** (0.44 / 0.46) | **2.24× / 2.13×** | 1.03 (0.89 / 0.14) | 1.18× / 2.05× | 1.03 (0.89 / 0.14) | 1.18× / 2.05× |
| P4096 + tiny | **0.91** (0.45 / 0.47) | **2.26× / 2.13×** | 1.02 (1.00 / 0.02) | 1.03× / 2.04× | 1.02 (1.00 / 0.02) | 1.06× / 2.23× |
| D256 + D256 | **0.81** (0.41 / 0.40) | **2.40× / 2.44×** | 1.09 (0.55 / 0.54) | 1.82× / 1.83× | 1.09 (0.55 / 0.54) | 1.83× / 1.83× |
| P4096 + P4096 | **0.85** (0.43 / 0.43) | **2.32× / 2.31×** | 0.99 (0.50 / 0.49) | 1.95× / 1.94× | 0.99 (0.49 / 0.49) | 1.95× / 1.95× |
| tiny + tiny | **0.95** (0.48 / 0.47) | **2.02× / 2.08×** | **1.64** (0.82 / 0.82) | 1.21× / 1.22× | **1.47** (0.74 / 0.73) | 1.35× / 1.36× |

对比三组模式可以直接看到两个事实：

- **开 MPS 100/100 消除了时间片切换损耗，结果几乎完全等于同进程两 Stream。** 在 `P4096 + D256` 上，不开 MPS 时两侧各自都要跑 **2.39× / 2.42×**（约 72 ms），总吞吐跌到 **0.84**；打开 MPS 100/100 后，`P4096` 只需 **1.12×**（约 33 ms）就跑完退出，`D256` 用剩下时间独自收尾、总耗时 **2.04×**（约 60 ms），和同进程两 Stream 的 **1.12× / 2.04×** 一致。即便两个几乎不占 SM 的 `tiny` 核，不开 MPS 时也要 **2.02× / 2.08×**，开了 MPS 100/100 降到 **1.35× / 1.36×**（同进程两 Stream 为 **1.21× / 1.22×**）。单卡多进程部署必须开 MPS。
- **不加限额时，大矩阵乘 `P4096` 会在硬件里挤占掉小核。** 在 MPS 100/100 和同进程两 Stream 下，`P4096+D16`、`P4096+D256`、`P4096+D1024` 里右侧解码核的 1 秒稳态相对吞吐分别是 `0.08`、`0.10` 和 `0.21`。用单核耗时（`P4096 = 485 µs`、`D16 = 40 µs`、`D256 = 53 µs`、`D1024 = 129 µs`）计算 `T_right / (T_left + T_right)`，得到 `0.076`、`0.099` 和 `0.210`，与实测接近。这说明不加限制时，大矩阵乘和小核大多在内核切换间隙里交替拿到 SM（精确的 cuBLAS 网格维度和尾波分布需另用 `nsys` 确认）。

## 2.3 Roofline 与混批权重复用

上述矩阵乘共用同一块 `2048 × 65536` 的 bf16 权重 `W`，大小 `256 MiB`，超过片上约 135 MiB 的 L2 缓存，因此每次单独的 GEMM 都要从 HBM 重读整块权重。

对 `m` 行的 bf16 矩阵乘 `[m, 2048] × [2048, 65536]`：
- `FLOPs = 2 × m × 2048 × 65536`
- `Bytes = 2 × (2048×65536 + m×2048 + m×65536)`
- 算术强度 `AI = FLOPs / Bytes`（单位：FLOP/Byte）

6 个校准核（全部捕获进 CUDA Graph 重放，排除主机发射耗时）的实测结果如下：

| 内核名称 | 形状或操作 | 计算量 | 最小 HBM 流量 | 算术强度 AI | 单核实测耗时 | 有效算力 | 有效带宽 | 主要瓶颈 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `KV` | 256 MiB int32 读 + 写 | 0 | 536.9 MB | 0 | 77.7 µs | 无 | **6.91 TB/s** | 纯 HBM 带宽 |
| `D16` | 16 行 GEMM（小批解码） | 4.29 GFLOP | 270.6 MB | **15.9** | 40.4 µs | 106.2 TFLOPS | **6.69 TB/s** | HBM 带宽 |
| `D256` | 256 行 GEMM（中批解码） | 68.72 GFLOP | 303.0 MB | **226.8** | 53.3 µs | 1290.1 TFLOPS | **5.69 TB/s** | 带宽与算力过渡区 |
| `D1024` | 1024 行 GEMM（大批解码） | 274.88 GFLOP | 406.9 MB | **675.6** | 129.3 µs | **2125.7 TFLOPS** | 3.15 TB/s | Tensor Core 算力 |
| `P4096` | 4096 行 GEMM（预填） | 1099.51 GFLOP | 822.1 MB | **1337.5** | 485.4 µs | **2265.2 TFLOPS** | 1.69 TB/s | 算力 + 功耗上限 |
| `Fused4352` | 4352 行 GEMM（`P4096 + D256` 混批） | 1168.23 GFLOP | 856.7 MB | **1363.7** | 516.2 µs | **2263.0 TFLOPS** | 1.66 TB/s | 算力 + 功耗上限 |

实测 bf16 平衡点约为 `2265 / 6.91 = 328 FLOP/Byte`。对比分开执行和混批融合：
- 分开算一次 `P4096`（485.4 µs）和一次 `D256`（53.3 µs），总耗时 **538.7 µs**，256 MiB 权重被读了两次。
- 合并成一次 4352 行 GEMM `Fused4352`，256 MiB 权重只读一次，多出的 256 行只增加 34.6 MB 激活读写和 68.72 GFLOP 计算。按 2265 TFLOPS 算，理论增量是 `68.72 / 2265 = 30.3 µs`；实测 `516.24 - 485.39 = 30.85 µs`，为单独算 `D256` 的 **0.58 倍**。

这是聚合 Chunked Prefill 混批的一个结构优势：Decode 行复用了 Prefill 读进来的权重。拆成两个独立进程后，两边每步都要各自从 HBM 读一遍权重（在稀疏 MoE 模型里，混批能省多少取决于同一批中 Prefill 和 Decode 命中的专家重叠度）。

## 2.4 1400 W 功耗墙与频率回升

在 1400 W 功耗上限的 GPU 上，减少 SM 数量后速度不会按 SM 比例线性下降。实验期间每 200 ms 采样一次 `nvidia-smi`（`clocks_event_reasons.active` 中的 `0x4` 表示触及软件功耗上限）：

| 模式（客户端读回的 SM 数） | SM 占比 | `P4096` 单跑吞吐（相对全卡） | 实测功耗（搭配几乎不耗电的 `tiny`） | SM 频率 | 是否触及功耗墙 (`0x4`) |
| --- | ---: | ---: | ---: | ---: | --- |
| 全卡 100%（152 SM） | 100.0% | **1.00** | 1372 到 1379 W | **1668 到 1672 MHz** | 是（`0x4`） |
| MPS 70%（106 SM） | 69.7% | **0.81** | 1371 到 1386 W | **1995 到 2040 MHz** | 边缘 |
| MPS 50%（76 SM） | 50.0% | **0.69** | 1300 到 1361 W | **1987 到 2070 MHz** | 偶发 |
| MPS 30%（44 SM） | 28.9% | **0.27** | 689 到 692 W | **2070 MHz（满频）** | 否（`0x0`） |

（说明：`nvidia-smi` 功耗和频率日志在并发窗口采集；`tiny` 几乎不占 SM 和功耗，所以 `P4096 + tiny` 下的功耗和频率直接反映了各 SM 上限下 `P4096` 的真实状态。）

![Blackwell Ultra 实测 Roofline、混批权重复用与功耗墙频率回升](/assets/img/posts/single-gpu-pdmux/zh/fig2-roofline-and-power.png)
_图 2：B300（152 SM）实测 bf16 Roofline、混批权重复用（左）与 1400 W 功耗墙下减少 SM 带来的频率回升（右）。_

152 个 SM 满载跑大 GEMM 时，功耗顶到 1400 W，硬件把 SM 频率从 2070 MHz 降到 1672 MHz。把 SM 减半到 76 个后，功耗留出余量，频率回升超过 20%，因此 50% 的 SM 单跑能拿到全卡 69% 的吞吐。减到 44 SM 时频率已到 2070 MHz 上限，吞吐按 SM 比例降到 27%。

但两个 76 SM 的 `P4096` 同时跑时，152 个 SM 再次同时发热，频率重新被 1400 W 压回 1665 MHz，实测归一化总吞吐是 **0.98**，不是 `0.69 × 2 = 1.38`。

## 2.5 微基准里的分母陷阱

评测 GPU 空间共享时，如果把**限额后的单跑时间之和**当分母来算加速比，会得到失真的结论。

例如两个进程分别绑在 72 SM 和 80 SM 的 Green Context 上同跑两个 4096×4096 矩阵乘：两边在各自半区单跑耗时分别为 13.22 ms 和 11.65 ms（和为 24.87 ms），同跑墙钟耗时 14.23 ms。用 `24.87 / 14.23` 会算出 **"1.75 倍加速"**。可同一对矩阵乘在全卡不切分时单跑只需 6.59 ms，普通双流并发墙钟只要 **12.34 ms**。这个方案实际比普通双流**慢了 15.3%**。

本文所有微基准按四条规则控制口径：
1. 所有相对吞吐和耗时倍率均以**不开 MPS 时的全卡独占成绩（`solo`）**为分母。
2. 输入张量在 CPU 侧用固定随机种子生成。
3. 每次 CUDA Graph 重放计数并逐位校验输出。
4. 整套实验开头跑 `solo`、末尾再跑 `solo-back` 检查热漂移（实测首尾比在 `0.994` 到 `1.008`）。

---

# 3. CUDA MPS 机制与实测

## 3.1 Volta 及以后架构下的 MPS 结构

执行 `nvidia-cuda-mps-control -d` 后包含三层组件：

- **Control Daemon（`nvidia-cuda-mps-control`）**：监听 `CUDA_MPS_PIPE_DIRECTORY`，负责拉起 Server、响应查询和退出，不碰计算数据流。
- **MPS Server（`nvidia-cuda-mps-server`）**：持有共享的硬件调度上下文，为接入的客户端分配直接通往 GPU 的硬件工作队列。从 Volta 起（包括 Hopper 和 Blackwell），NVIDIA 官方文档（*When to Use MPS*）说明每个 MPS 客户端仍拥有独立的 GPU 虚拟地址空间，CPU 侧 CUDA API 报错只发给调用进程。
- **Client Runtime**：位于客户端加载的 `libcuda.so` 中。进程初始化 CUDA 时若环境变量包含 `CUDA_MPS_PIPE_DIRECTORY`，便接入该守护进程并通过硬件队列直接提交 kernel，不再经 Server 软件转发。

在容器环境（Docker、Enroot / Pyxis）里启动私有 MPS 有四个常见坑：
1. 启动 Daemon 前先 **unset `CUDA_VISIBLE_DEVICES`**，让它看到所有物理卡；客户端进程再设 `CUDA_VISIBLE_DEVICES=0`，否则卡号映射会错。
2. 容器内若缺少与宿主机驱动版本匹配的 `nvidia-cuda-mps-control` 和 `nvidia-cuda-mps-server`，把宿主机 `/usr/bin/` 下的这两个文件只读挂进容器。
3. `CUDA_MPS_PIPE_DIRECTORY` 路径保持简短（例如 `/tmp/mps-<id>`，40 字符以内），避开 POSIX Unix Socket `sun_path` 的 107 字节上限。
4. 客户端启动后，向 `nvidia-cuda-mps-control` 发 `get_server_list` 和 `get_client_list <server>` 核对在线 PID。环境变量漏传时，客户端会静默退回第 2 节的无 MPS 时间片轮转，不会报错。

## 3.2 单客户端开销与 `MPS 100/100` 对照

只跑单个进程时，开 MPS 与不开 MPS 的吞吐比：
- `P4096`、`D16`、`D256`、`D1024`、`KV`（几十到几百微秒算子）：**0.994 到 1.010**，在热漂移范围内，几乎无开销。
- `tiny`（一张图里连放 256 个约 1 µs 极小核）：**0.888 到 0.898**，慢约 **10%**。

双进程 `MPS 100/100` 对比同进程两 Stream：
- 8 组负载中除 `tiny + tiny`（1.47 对 1.64）外，其余 7 组的归一化总吞吐差值均 **≤ 0.002**。

MPS 的额外开销主要出现在微秒级小核的发射路径上。对常规 LLM 算子，`MPS 100/100` 在硬件调度上等价于单进程两条 CUDA Stream。

## 3.3 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 的实测行为

NVIDIA 官方 MPS 文档对 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 有三条说明：
- `"Setting the limit does not reserve dedicated resources for any MPS client context."`
- `"Kernels launched from different MPS client contexts may execute on the same SM, depending on load-balancing."`
- `"the limit will be internally rounded down to the nearest hardware supported thread count limit."`

在 152 SM 的 B300 上，各百分比档位实际读回的 `multi_processor_count` 为：**100% → 152 SM，70% → 106 SM，60% → 90 SM，50% → 76 SM，30% → 44 SM**。

![CUDA MPS 实测归一化总吞吐热力图与 P4096+D256 拆解](/assets/img/posts/single-gpu-pdmux/zh/fig3-mps-mechanics.png)
_图 3：CUDA MPS 实测全矩阵。左为 9 种模式 × 8 种组合的归一化总吞吐（Weighted Speedup），右为 P4096+D256 的相对吞吐与 D256 耗时倍率。_

下表第一列的配额和优先级均按"左侧任务 / 右侧任务"顺序标注（与各列标题 `左侧 + 右侧` 一一对应）：

| 模式（左侧 / 右侧实际可用 SM） | P4096+D256 | P4096+D1024 | P4096+D16 | P4096+KV | P4096+tiny | D256+D256 | P4096+P4096 | tiny+tiny |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 两进程，不开 MPS (152/152) | 0.84 | 0.85 | 0.84 | 0.90 | 0.91 | 0.81 | 0.85 | 0.95 |
| 同进程两 Stream (152) | 1.02 | 1.00 | 1.02 | 1.03 | 1.02 | 1.09 | 0.99 | 1.64 |
| MPS 100/100 (152/152) | 1.01 | 1.00 | 1.02 | 1.03 | 1.02 | 1.09 | 0.99 | 1.47 |
| MPS 50/50 (76/76) | 1.06 | 0.99 | **1.23** | **1.18** | **1.50** | 1.04 | 0.98 | 1.45 |
| MPS 70/30 (106/44) | 1.05 | 0.98 | **1.20** | **1.17** | **1.59** | 1.04 | 0.90 | 1.46 |
| MPS 30/70 (44/106) | 0.94 | 0.91 | 1.03 | 1.05 | 0.84 | 1.04 | 0.90 | 1.45 |
| MPS 100/30 (152/44) | 1.03 | 0.99 | 1.03 | 1.05 | 1.02 | 1.07 | 0.92 | 1.44 |
| 左侧客户端低优先级 (`CLIENT_PRIORITY=1`) | 1.05 | 1.00 | 1.06 | 0.95 | 1.31 | 1.07 | 1.00 | 1.49 |
| 同进程右侧高优先级 (`Stream(priority=-1)`) | 1.05 | 1.00 | 1.07 | 0.95 | 1.38 | 1.07 | 1.00 | 1.64 |

展开 `P4096 + D256` 这一列，同时列出 1 秒稳态相对吞吐和 30 ms 同步起跑的两边耗时倍率：

| 模式（P4096 / D256 配额） | P4096 相对吞吐 (1s) | D256 相对吞吐 (1s) | 归一化总吞吐 | 30 ms 耗时倍率 (P4096 / D256) | 行为说明 |
| --- | ---: | ---: | ---: | --- | --- |
| 两进程，不开 MPS | 0.44 | 0.40 | 0.84 | 2.39× / 2.42× | 时间片轮转，两边同时拖到 ~72 ms |
| 同进程两 Stream / MPS 100/100 | 0.92 | 0.10 | 1.01 到 1.02 | 1.12× / 2.04× | P4096 占满 152 SM 先跑完（~33 ms），D256 再满速收尾（~60 ms） |
| **MPS 100/60（只限 D256）** | 0.91 | 0.10 | 1.01 | 1.12× / 2.21× | P4096 仍占满 152 SM，D256 独自收尾阶段变慢 |
| **MPS 100/30（只限 D256）** | 0.93 | 0.10 | 1.03 | 1.10× / **2.85×** | P4096 速率不变，D256 收尾阶段被限制在 44 SM（~85 ms） |
| MPS 70/30 | 0.72 | 0.33 | 1.05 | 1.39× / 2.44× | 限住 P4096 腾出 46 SM，但 D256 自己也被锁在 44 SM |
| MPS 50/50（限住 P4096） | 0.60 | 0.46 | 1.06 | 1.65× / 1.96× | P4096 最多用 76 SM，腾出 SM 给 D256 并行 |
| MPS 30/70（重限 P4096） | 0.27 | **0.67** | 0.94 | **3.94×** / **1.46×** | D256 变快，但 P4096 限在 44 SM 后收尾拉长到 ~118 ms |
| P4096 客户端低优先级 (`CLIENT_PRIORITY=1`) | 0.30 | **0.75** | 1.05 | 1.96× / **1.31×** | 空槽优先分给 D256，D256 约 39 ms 结束、P4096 约 59 ms 结束 |
| 同进程 D256 高优先级 (`Stream(priority=-1)`) | 0.30 | **0.75** | 1.05 | 1.95× / **1.30×** | 6 组非 tiny 负载与上行差值 ≤ 0.005 |

为什么在 `MPS 100/100` 里，1 秒稳态 `D256 相对吞吐 = 0.10`，30 ms 对齐任务里 `D256 耗时倍率` 却是 `2.04×`，到 `100/30` 又变成 `2.85×`？

- 在 **1 秒稳态测试**里，`P4096` 从头到尾不停发射，全程占掉 92% 的 GPU，`D256` 只能断断续续拿到 10% 的吞吐。
- 在 **30 ms 对齐任务测试**里，`P4096` 和 `D256` 在 `t = 0` 同时启动一段独占耗时 30 ms 的工作。前约 33 ms 里，`P4096` 几乎独占 GPU 并完成自己的 30 ms 任务后停下，期间 `D256` 只推进了约 3 ms，还剩约 27 ms：
  - `100/100` 下，`D256` 用全部 152 SM 满速跑完剩下的 27 ms，总耗时约 `33 + 27 = 60 ms`，即独占的 **2.04×**。
  - `100/30` 下，30% 上限不会替 `D256` 预留 44 SM，前 33 ms `P4096` 照旧铺满全卡；等 `P4096` 停下后，`D256` 独自跑剩下 27 ms 时却被限制在 44 SM（`D256` 在 44 SM 上只有全卡速度的 52%），收尾耗时拉长到 `27 / 0.52 ≈ 52 ms`，总耗时 `33 + 52 = 85 ms`，即 **2.85×**。

从热力图也可以看到重叠收益的边界：`P4096+D16`（1.23）和 `P4096+KV`（1.18）中，`P4096` 主要用 Tensor Core（只用 1.69 TB/s 带宽），`D16` 和 `KV` 主要用 HBM 带宽，在 50/50 限住 `P4096` 后两边能够互补。到 `P4096+D256` 时，`D256` 自己需要 1290 TFLOPS 和 5.69 TB/s，与 `P4096` 争抢同一套算力和功耗上限，归一化总吞吐回落到 1.06。

## 3.4 MPS 客户端优先级与 Stream 优先级

`CUDA_MPS_CLIENT_PRIORITY` 只有两档：`0`（Normal）和 `1`（Below Normal）。把左侧客户端设为 `1`，与在同一进程里把右侧的 Stream 设为高优（`priority=-1`），在 6 组非 tiny 负载中的相对吞吐差值均 **≤ 0.005**。

两者走同一套硬件队列优先级：SM 空出槽位时优先从高优队列取线程块。但它不会抢占已经在 SM 上运行的 `P4096` 线程块，也不隔离 HBM 带宽，所以右侧负载仍比独占慢 1.10 到 1.43 倍，且 `P4096+KV` 的归一化总吞吐会降到 0.95。

---

# 4. CUDA Green Context 与跨进程 SM 隔离验证

MPS 有两个限制：SM 上限不是互斥分区，且启动后不能动态改配比。CUDA 12.4 引入的 **Green Context** 允许在单进程地址空间内把物理 SM 切成互不重叠的组，并把不同 Stream 绑到对应组。

## 4.1 四种 GPU 共享机制对比

| 机制 | SM 是否互斥隔离 | L2 / HBM 带宽是否隔离 | 显存地址空间 | 运行时改配比成本 |
| --- | --- | --- | --- | --- |
| 同进程多 Stream | 否 | 否 | 同一进程共享 | 随时 |
| CUDA MPS | 否（单侧上限） | 否 | 各进程独立（可 VMM 共享） | 需重启客户端 |
| **CUDA Green Context** | **是（物理 SM 不重叠）** | **否** | **同一进程共享** | **微秒级（一次 Stream 同步）** |
| MIG | 是 | 是（独立内存控制器与 L2） | 各实例独立 | 需销毁重建 MIG 实例 |

Green Context 只切分 SM，不切分 L2 缓存、HBM 带宽和 1400 W 功耗预算。

## 4.2 用 6 个 Driver API 创建 Green Context

PyTorch 目前没有高层封装，可以通过 `cuda-python`（`cuda.bindings.driver`）调用 6 个 Driver API，再包成 `torch.cuda.ExternalStream`：

```python
import torch
from cuda.bindings import driver as d

def ck(res, what):
    err = res[0] if isinstance(res, tuple) else res
    if int(err) != 0:
        raise RuntimeError(f"{what} failed: {err}")
    return (res[1] if len(res) == 2 else res[1:]) if isinstance(res, tuple) else None

def create_green_streams(decode_sms: int, coscheduled: int = 8):
    ck(d.cuInit(0), "cuInit")
    dev = ck(d.cuDeviceGet(0), "cuDeviceGet")
    sm_type = d.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM

    # 1. 获取整张卡的 SM 资源（B300 为 152 SM）
    full = ck(d.cuDeviceGetDevResource(dev, sm_type), "cuDeviceGetDevResource")

    # 2. 按协同调度粒度切分出主分区 res[0] 和剩余分区 rem
    params = d.CU_DEV_SM_RESOURCE_GROUP_PARAMS()
    params.smCount = decode_sms
    for attr in ("coscheduledSmCount", "coscheduledSMCount"):
        if hasattr(params, attr):
            setattr(params, attr, coscheduled)
    res, rem = ck(d.cuDevSmResourceSplit(1, full, 0, [params]), "cuDevSmResourceSplit")

    keep, streams, widths = [], [], []
    for part in (res[0], rem):
        # 3. 打包 SM 资源描述符
        desc = ck(d.cuDevResourceGenerateDesc([part], 1), "cuDevResourceGenerateDesc")
        # 4. 创建轻量 Green Context（额外显存开销仅数 MB）
        green = ck(
            d.cuGreenCtxCreate(desc, dev, d.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM),
            "cuGreenCtxCreate",
        )
        # 5. 创建非阻塞 Stream，读回实际生效的 SM 数量
        raw = ck(d.cuGreenCtxStreamCreate(green, d.CUstream_flags.CU_STREAM_NON_BLOCKING, 0), "stream")
        got = ck(d.cuStreamGetDevResource(raw, sm_type), "cuStreamGetDevResource")
        widths.append(int(got.sm.smCount))
        # 6. 保活底层句柄，桥接给 PyTorch
        keep.append((green, raw))
        streams.append(torch.cuda.ExternalStream(int(raw), device="cuda:0"))

    return streams[0], streams[1], widths, keep  # 调用方必须持续持有 keep
```

把真实模型接进 Green Context 时要注意四件事：
1. **保活句柄**：`torch.cuda.ExternalStream(int(raw))` 只包了一层整数指针，不管理生命周期。`keep` 被垃圾回收后，Stream 会失效。
2. **`coscheduledSmCount` 对齐**：从 Hopper（SM90）起，为了支持 Thread Block Cluster，SM 分区要按协同组对齐（SM90 为 8 的倍数；B300 SM103 上 `coscheduledSmCount = 4` 或 `8`、切分 16 到 104 步长 8 均生效）。
3. **查询可用 SM 数**：即使在 48 SM 的 Green Context 流上，`torch.cuda.get_device_properties(0).multi_processor_count` 仍返回 152，必须查 `cuStreamGetDevResource`。
4. **CUDA Graph 捕获与 Cluster 报错**：Green Context 必须在 `torch.cuda.graph` 捕获前建好，捕获期间模型内部派生的所有辅助流（MoE、投机解码、异步拷贝）都要绑在同一分区。如果某个算子使用 Cooperative Launch 或大尺寸 Thread Block Cluster（如在某个 batch 档位切 16 个 K 分片并请求 16-CTA Cluster），在 80 SM 的 Green Context 内录图会触发 **`cudaErrorInvalidClusterSize (912)`**。另外不要把 split-K 注意力算子内部的 SM 估算改小去匹配分区 SM 数，我们测过那样会让单跑耗时增加超过 60%。

## 4.3 跨进程 `%smid` 虚拟化问题与 128 KiB 共享内存验证

在单进程内切 72/80 Green Context，读 PTX 寄存器 `%smid` 可以看到两边编号交集为 0、并集为 152。

但换成**两个 MPS 进程**各自切 72/80（进程 A 取前 72 SM，进程 B 取剩余 80 SM）时，`cuStreamGetDevResource` 返回 72 和 80，两进程读出的 `%smid` 却是 **`0..71` 和 `0..79`，交集为 72**。

为了确认这是物理重叠还是跨客户端 `%smid` 虚拟化，我们绕开 `%smid`，用 **128 KiB 动态共享内存 + 全卡统一时钟 `%globaltimer`** 做占用率探测：

```cuda
extern "C" __global__ void smid_probe(unsigned long long *out) {
    extern __shared__ int pad[];  // 启动时申请 128 KiB 动态共享内存
    if (threadIdx.x) return;
    unsigned sm, last;
    unsigned long long t, u;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));  // 全卡统一物理时钟 (ns)
    #pragma unroll 1
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(u));
    } while (u - t < 2000000ULL);                          // 在当前 SM 上自旋 2 ms
    asm volatile("mov.u32 %0, %%smid;" : "=r"(last));
    out += 4 * blockIdx.x;
    out[0] = sm; out[1] = last; out[2] = t; out[3] = u;
}
```

验证步骤：
1. 设置 `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 131072`，并用 `cuOccupancyMaxActiveBlocksPerMultiprocessor(fn, 32, 131072)` 断言返回值严格等于 **`1`**。这样每个物理 SM 同一纳秒最多只能运行 1 个 CTA。
2. 两进程用 `Barrier` 对齐发射 12 轮，把所有 CTA 的 `(t_start, +1)` 和 `(t_end, -1)` 合并做扫描线，统计任意纳秒的同时活跃 CTA 峰值 `peak` 及全部 CTA 同时运行的时长。
3. 加入一组故意重叠的对照：两进程都选第一半区（72+72 SM 或 48+48 SM）。

12 轮实测结果如下：

![跨进程 %smid 虚拟化陷阱与 128 KiB 共享内存物理并发实证](/assets/img/posts/single-gpu-pdmux/zh/fig4-occupancy-proof.png)
_图 4：128 KiB 动态共享内存 1-CTA/SM 探针在四种双进程模式下的 12 轮实测并发峰值。_

| 模式（均为双 MPS 进程） | 可用 SM 数 (进程 A / 进程 B) | `%smid` 交集 | 12 轮同时活跃 CTA 峰值 `peak` | 全部 CTA 同跑时长（自旋 2 ms） | GEMM + 注意力核：注意力耗时 / 总墙钟 |
| --- | --- | ---: | --- | --- | --- |
| **互补 Green Context（72 / 80 SM）** | 72 / 80（和 152） | 72（虚拟） | **12/12 轮全为 152** | **中位 1.993 ms** | **5.12 ms** / 13.39 ms |
| **互补 Green Context（48 / 104 SM）** | 48 / 104（和 152） | 48（虚拟） | **12/12 轮全为 152** | **中位 1.993 ms** | **4.33 ms** / 18.59 ms |
| **重叠 Green Context 对照（72 / 72 SM）** | 72 / 72（和 144） | 72（真实） | **12/12 轮全为 72** | **0 ms** | 17.70 ms / 17.73 ms |
| **重叠 Green Context 对照（48 / 48 SM）** | 48 / 48（和 96） | 48（真实） | **12/12 轮全为 48** | **0 ms** | 23.86 ms / 23.89 ms |
| **纯 MPS 47% / 53%（70 / 80 SM）** | 70 / 80（和 150） | **92** | **142 到 144（重叠 6 到 8 SM）** | **0 ms** | 7.34 ms / 10.23 ms |
| **纯 MPS 32% / 68%（48 / 102 SM）** | 48 / 102（和 150） | 56 | **5 轮 150，7 轮 146** | 5 轮 1.99 ms，7 轮 0 | 5.16 ms / 23.41 ms |
| **纯 MPS 50% / 100%（76 / 152 SM）** | 76 / 152 | 92 到 96 | 152 | 0 ms | 5.51 ms / **10.19 ms** |

从表里可以确认三点：
1. **跨进程 `%smid` 不能直接用来判断物理隔离**：互补 72/80 SM 和重叠 72/72 SM 打印出的 `%smid` 交集都是 72，但硬件并发峰值一个是 152（全部同时运行 1.993 ms），一个是 72。
2. **纯 MPS 即使配额和小于 100%，也不能保证 SM 互斥**：纯 MPS 47%/53% 两边可用 SM 为 70 和 80（和为 150 ≤ 152），12 轮中每轮都只到 142 到 144；`%smid` 交集达到 92 也说明 70 SM 客户端在不同波次间漂移覆盖了超过 70 个 SM。
3. **SM 隔离不等于整卡更快**：最后一列跑的是 GEMM 加分页注意力打分核。互补 72/80 SM 把并发注意力核从 `5.51 ms` 降到 `5.12 ms`，但 GEMM 侧缩到 72 SM 后变慢，整体墙钟从 `10.19 ms` 拉长到 `13.39 ms`（慢 31.4%）。

---

# 5. SGLang PD-Multiplexing（MuxWise）源码剖析

与基于多进程 MPS 的 Bullet（[arXiv:2504.19516](https://arxiv.org/abs/2504.19516)）和 Semi-PD 不同，SGLang PD-Multiplexing（ASPLOS '26 MuxWise，[arXiv:2504.14489](https://arxiv.org/abs/2504.14489)）选择留在单进程内使用 Green Context，省掉跨进程 KV 传输，且可以微秒级切换 SM 分区。

## 5.1 优化目标：紧 TBT SLO 下的 Goodput

MuxWise 的主要指标是 **Goodput**：在满足严格 P99 TBT（每 token 间隔）SLO 的条件下能承受的最高请求速率，而不是放开延迟后的峰值总吞吐。

论文用 8×A100 跑 Llama-70B 说明了 Chunked Prefill 在 100 ms TBT SLO 下的限制：
- 为守住 100 ms，每步预填预算要降到约 256 token，GPU 利用率掉到约 64%。
- 把预算放大到 4096 喂满 GPU 时，单步延迟升到 505 ms，同一批正在解码的请求全部超标。

MuxWise 的做法是在同一个进程和 KV 池里，用 Green Context 划出刚好守住 Decode SLO 的 SM 给 Decode，其余 SM 全给 Prefill 跑大块计算。

## 5.2 消除单线程集成里的两类 GPU Bubble

为避开 Python GIL，SGLang 用一个主线程驱动 Decode 和 Prefill 两条 Green Context Stream。如果按顺序写"发 Decode CUDA Graph -> 逐层发完 80 层 eager Prefill -> `prefill_stream.synchronize()` 后合批"，时间线上会出现两类 **GPU Bubble**：

![朴素单线程 GPU Bubble vs SGLang PD-Multiplexing 时间线对比](/assets/img/posts/single-gpu-pdmux/zh/fig5-pdmux-bubbles.png)
_图 5（机制示意图）：朴素单线程集成的两类 GPU Bubble 与 SGLang PD-Multiplexing（按层预填 + `query()` 非阻塞轮询）对比。_

- **Bubble 1（Prefill 发射阻塞 Decode）**：Decode 用 CUDA Graph，主机发射只需几十微秒；Prefill 按 eager 逐层发射，80 层循环在 CPU 上可能耗约 10 ms，期间 Decode 分区的 SM 跑完当前步后只能空转。
- **Bubble 2（合批前阻塞同步）**：Prefill 和 Decode 很少同时结束，调用 `prefill_stream.synchronize()` 等待合批会让 Decode 分区停摆。

在 SGLang `v0.5.23`（`a63ea5442b`）源码中，三个设计解决了这两个问题：

1. **按层切分预填（`SPLIT_PREFILL`）**：
   - `model_runner.py:1821` 和 `models/qwen3_moe.py:1099` 实现 `forward_split_prefill`，每次只跑 `[start, end)` 一段层，中间激活保存在 `forward_batch.hidden_states`，最后一段才算 `final_norm` 和 `lm_head`。
   - 论文对齐步长的公式是 `N_PL = ceil(T_d × N_T / T_P)`（额外发射开销 < 1.5%）；源码 `srt/multiplex/multiplexing_mixin.py:168` 用的是 token 预算近似 `split_forward_token_budget // extend_num_tokens`（默认 65536）。
2. **非阻塞事件轮询（`query()`）**：
   - `srt/multiplex/multiplexing_mixin.py:184-219`：Prefill 最后一层发出后只调用 `prefill_exe_done = prefill_stream.record_event()`，不阻塞。每轮 Decode 同步完成后调用 `prefill_exe_done.query()`（多卡 TP 下经 `tp_cpu_group.allreduce(flags, SUM)` 确认全部 rank 都完成再 `merge_batch()`）。未完成时直接发下一轮 Decode。
3. **多分区 Decode CUDA Graph 与争用保护（Contention Guard）**：
   - `decode_cuda_graph_runner.py:1339` 启动时为每组 Green Context 分区各录一套 Decode CUDA Graph（论文报告 6 组分区多占 **6.2%** 显存）。
   - 源码 `multiplexing_mixin.py:49` 当前按 `decode_bs` 线性选档；论文完整方案配有离线单跑预测器和五维网格测得的 Contention Guard（论文在 A100/H100 Llama 稠密模型上报告最大约 20% 争用减速）。

## 5.3 当前开源实现的五条限制

查看 `srt/arg_groups/validation_hook.py:265-290`、`pd_disaggregation_hook.py:211` 和 `srt/multiplex/pdmux_context.py:55`：
1. 不兼容 Chunked Prefill（`chunked_prefill_size == -1`）；
2. 不兼容多卡 P/D 分离（`disaggregation_mode == "null"`）；
3. 不兼容 Overlap Schedule（必须设置 `disable_overlap_schedule`）；
4. 不兼容流水线并行（`pp_size > 1`）和投机解码 / MTP，且在 PyTorch ≥ 2.7 上有 CUDA Graph 性能警告；
5. `get_arch_constraints()` 只写到 SM 9.x，在 Blackwell（`sm_100` / `sm_103`）上默认抛 `ValueError`，需传 `manual_divisions` 或补齐 `major >= 10` 分支。

## 5.4 单进程 PD-Multiplexing vs 单卡双进程 MPS（含共享 KV 池）

读到这里容易产生一个疑问：单进程 PD-Multiplexing 能做到"统一 KV 池、零拷贝交接"，是不是靠重写了大量 KV cache 代码换来的？反过来，单卡双进程 MPS P/D 能不能也做成统一 KV 池、零拷贝交接？

先说结论：单进程方案的统一 KV 池几乎不用改 KV 管理代码，它真正的改动量在执行引擎和调度循环；单卡双进程 MPS 本质上也能做到零拷贝共享 KV 池，只是复杂度转移到了跨进程 KV 元数据协调上。

### 单进程方案为什么天然零交接，改动量到底在哪

单进程推理引擎原本就只有一个 CUDA 地址空间、一套 KV Cache Manager 和一棵前缀树。Prefill 算完后把请求转入 Decode 批，只需要在进程内存里传递块 ID 列表并更新引用计数，KV 管理层基本不用动。

单进程方案真正要大改的是执行与调度层：
- 引入并管理多组 Green Context SM 分区；
- 把模型 `forward()` 拆成按层执行的 `forward_split_prefill([start, end))`，在层段之间暂存中间 `hidden_states`；
- 为每组分区各捕获一套 Decode CUDA Graph，并把模型内部派生的辅助流统一绑到对应分区；
- 改写主循环以同时推进 `running_batch` 和在途的 `split_prefill_batch`，用 `record_event()`、`query()` 和 TP CPU `allreduce` 替代阻塞同步。第 5.3 节列出的 5 条功能限制都来自这一层改动。

### 双进程 MPS 怎么做零拷贝共享 KV 池：数据面容易，控制面复杂

同一张 GPU 上的两个 MPS 进程虽然各自持有独立的虚拟地址空间，但映射同一块物理 HBM 并不难。整个实现可以拆成数据面和控制面两部分：

1. **数据面（显存共享与写后可见同步）**：
   - 用 **CUDA VMM**（`cuMemCreate` → `cuMemExportToShareableHandle(POSIX_FILE_DESCRIPTOR)` → Unix socket `SCM_RIGHTS` 传 fd → `cuMemImportFromShareableHandle` → `cuMemMap`，两侧均设 `PROT_READ | PROT_WRITE`），或者用 `cudaIpcGetMemHandle` / `cuMemPoolExportToShareableHandle`，把同一块 KV 物理池同时映射到 Prefill 和 Decode 进程。
   - Prefill 写完请求对应的 KV 块后，不做任何 HBM 拷贝，只把**块 ID 列表**和一个 **CUDA IPC Event** 句柄（`cudaEventCreateWithFlags(..., cudaEventInterprocess | cudaEventDisableTiming)` + `cudaIpcGetEventHandle` / `cudaIpcOpenEventHandle`）发给 Decode。
   - Decode 收到后在自己的 Stream 上执行 `cudaStreamWaitEvent(decode_stream, ipc_event, 0)`，然后直接把这些块 ID 挂进本进程的 block table 即可读取。写后可见性完全在 GPU 侧完成，既不阻塞 CPU，也零字节拷贝。
   - 工程上需要注意：`cudaEventInterprocess` 句柄有每进程数量上限和创建开销，通常不会按请求动态创建销毁，而是预先分配一个固定大小的 IPC Event 环形槽位池复用，或者在共享映射内存里用设备侧原子完成标志配合 `cuStreamWaitValue32` 同步。
2. **控制面（真正增加复杂度的地方）**：
   - **并发块分配**：两个进程都要往同一块物理池里分配新块（Prefill 分配提示词块，Decode 随生成增长分配新块）。需要把空闲块表抽到共享内存（POSIX `shm` + 锁/原子操作）或独立协调进程里，或者做分片分配加跨进程所有权转移，避免同一块被双分配。
   - **跨进程引用计数与淘汰安全**：Prefill 写入并进入前缀缓存的块，可能正在被 Decode 读取，同时又落入 Prefill 的 LRU 淘汰候选。引用计数和 pin 状态必须跨进程可见，保证 Prefill 绝不会覆写 Decode 仍在使用的块。
   - **统一前缀树**：如果两个进程各自维护前缀缓存视图，命中率会分裂或陈旧；要做到完全统一，需要跨进程同步前缀树元数据。
   - **异常与崩溃恢复**：MPS 下一个进程崩溃、卡死或重启时，原属于该 PID 的块和引用计数不会自动释放，需要租约超时或 PID 存活检查来回收孤儿块。

### 两种单卡路线逐项对比

| 对比维度 | 单进程 PD-Multiplexing（Green Context） | 单卡双进程 MPS + 共享 KV 池 |
| --- | --- | --- |
| KV 数据面 | 同地址空间直接访问，零拷贝 | VMM / CUDA IPC 映射同物理页 + IPC Event 同步，同样可零拷贝 |
| KV 控制面（分配、引用计数、前缀树、崩溃回收） | 进程内原生数据结构，基本不改 | 需改造成跨进程共享协议（`shm` / 协调服务 + 孤儿块回收） |
| 模型 `forward()` 与按层切分 | 需拆出 `forward_split_prefill` 与中间激活暂存 | 不需要按层切分，两个进程各自跑完整标准前向 |
| CUDA Graph、MTP、Overlap Schedule 兼容 | 需按分区录多套图并绑定所有辅助流，目前与 MTP / Overlap 互斥 | 两个进程沿用各自原生图捕获、MTP 和 Overlap Schedule，改造小 |
| SM 隔离强度 | 硬隔离（物理 SM 互不重叠） | 纯 MPS 仅单侧上限（可重叠）；若跨进程叠互补 Green Context 才硬隔 SM |
| 动态调整 SM 配比 | 微秒级（一次 Stream 同步切换预建分区） | 纯 MPS 需重启客户端，运行期无法动态改配比 |
| CPU 调度并行度 | 单线程事件循环（避开 Python GIL，但受限于按层发射粒度） | 两个独立 OS 进程，CPU 调度和 Python 预处理天然并行 |
| HBM / L2 / 1400 W 功耗与权重读取 | 仍共享 HBM / L2 / 功耗；Prefill 与 Decode 分开算，权重仍各读一遍 | 同样共享 HBM / L2 / 功耗；即使权重 VMM 共享，仍各读一遍 |

### 双进程零拷贝共享 KV 池能改变什么、改变不了什么

把双进程从"各建各的 KV 池 + 卡内拷贝"升级到"统一共享 KV 池 + 零拷贝"：
- **能改善的部分**：消除静态切分两池的比例失衡（不会再出现 Prefill 池满触发准入重试而 Decode 池还剩大量空闲显存）；省下几十到上百 GiB 显存容量；去掉交接路径上的软件排队和拷贝延迟，有利于压低 TTFT 和长尾延迟，并统一前缀缓存。
- **改变不了的部分**：第 7.1 节提到，在 Blackwell 级 HBM 带宽下，单卡内全拷贝 KV 的总读写流量只占整卡带宽的千分之几（不到 0.2%），因此零拷贝本身不会提高整卡峰值总吞吐。两个进程仍要各自读一遍模型权重、争用同一套 HBM 控制器、L2 和 1400 W 功耗墙，也仍由两个独立调度器分别决策。

两种方案的区别在于工程复杂度落在哪一层：前者保住了单进程 KV 池和动态硬切 SM，代价是大改前向与调度循环；后者保住了原生前向、MTP 和 Overlap Schedule，代价是实现一套跨进程 KV 元数据协议并接受静态 SM 切分。

---

# 6. 在 B300 上用合成 MoE 复现 PD-Multiplexing

为了验证上述机制在 Blackwell Ultra 和稀疏 MoE 权重下的真实表现，我写了一个单线程事件循环的合成 MoE 基准：

- **合成 MoE 层**：8 层，每层 256 个专家、权重 `[256, 2048, 512]` bf16 = **512 MiB/层**（8 层共 4 GiB，所有策略共享同一份权重）。按 top-8 均匀路由，输入 `N_tok` 个 token 时每个专家分 `N_tok / 32` 行，用 `torch.bmm` 执行；Prefill 每层再加一个 `[N_tok, 2048] × [2048, 12288]` GEMM 模拟注意力层计算。576 个输出张量全部逐位核对通过。
- **单跑校准**（Decode 批大小 `B = 256` token）：
  - `decode`（`B = 256`，8 层捕为 1 张 CUDA Graph）：单步 P50 **0.628 ms**（78.5 µs/层），单读专家权重达 **6.84 TB/s**（891 W，2070 MHz，HBM 带宽主导）。
  - `prefill`（每层 8192 token）：独占全卡 **3.08 M tok/s**（3 次极差 0.6%，1379 W，1957 MHz，触发 `0x4` 功耗墙）。
- **对比 4 种策略**：`fused`（聚合混批，`chunk ∈ {256, 512, 1024, 2048, 4096, 8192}` token）、`streams`（普通双流，等价于 MPS 100/100）、`priority`（Decode 流设最高优先级 `-3`）、`green`（Green Context 给 Decode 切 `16` 到 `104` 个 SM，其余 SM 按层跑 Prefill，保持 2 层在途并 `query()` 轮询）。

## 6.1 紧 SLO 下的预填吞吐优势（2.2× 到 3.7×）

![Blackwell Ultra 合成 MoE 复现：紧 SLO 前沿与 HBM/L2 带宽争用](/assets/img/posts/single-gpu-pdmux/zh/fig6-pdmux-frontier-contention.png)
_图 6：B300 合成 MoE 复现结果（B=256）。左为四种策略的 Decode 步 P90 与 Prefill 吞吐前沿，右为各分区无争用单跑之和与实测并发总吞吐的 HBM/L2 争用对比。_

在 Decode 批大小 `B = 256`（独占 Decode 步 P90 = **0.631 ms**；`B = 64、128、512` 排序一致）下，限定不同 Decode 步 P90 上限时的最大 Prefill 吞吐（单位：**M tok/s**）：

| Decode 步 P90 上限（模拟 TBT SLO） | `fused`（聚合混批） | `streams`（普通双流） | `priority`（高优双流） | `green`（PD-Multiplexing） | `green` / `fused` |
| --- | ---: | ---: | ---: | ---: | ---: |
| ≤ 1.25×（0.79 ms） | 0.32（chunk 256） | 不满足 | 不满足 | **0.70**（Decode 104 SM） | **2.20×** |
| ≤ 1.50×（0.95 ms） | 0.59（chunk 512） | 不满足 | 1.08 | **1.49**（Decode 64 SM） | **2.53×** |
| ≤ 2.00×（1.26 ms） | 1.64（chunk 2048） | 不满足 | 1.08 | **1.89**（Decode 48 SM） | **1.15×** |
| ≤ 3.00×（1.89 ms） | 2.34（chunk 4096） | 2.16 | 1.08 | **2.49**（Decode 24 SM） | **1.06×** |

在 `B = 512`、≤ 1.25× 时，`Decode 80 SM` 分区达到 1.156 M tok/s，是 `fused chunk 256`（0.310 M tok/s）的 **3.73 倍**。按相同 Prefill 吞吐插值对比，从 `Decode 104 SM` 到 `Decode 24 SM`，`green` 的 Decode 步 P90 比 `fused` 短 **8.6% 到 23.2%**（仅切到 `Decode 16 SM` 时因 16 个 SM 发不出足够访存请求而慢 6.2%）。

原因在于 Decode 是带宽主导，**64 到 80 SM 就能跑到全卡 94% 到 100% 的步速**；而 `fused` 每多拼 1K Prefill token，步时间线性增加约 **0.24 ms**（从 chunk 256 的 0.755 ms 涨到 chunk 8192 的 2.678 ms）。普通双流会把 Decode 步拉到 1.855 ms（2.9×），流优先级则把 Prefill 压在独占的 35%（1.08 M tok/s）。

## 6.2 HBM/L2 争用幅度与无约束总吞吐守恒

图 6 右侧对应的完整分区数据（Decode 批大小 `B = 256`，相对吞吐均除以全卡独占）：

| Decode / Prefill SM | 单跑：Decode 相对吞吐 | 单跑：Prefill 相对吞吐 | **无争用单跑之和** | **实测并发总吞吐（Decode + Prefill）** | Decode 并发相对同分区单跑变慢 | 并发功耗 / SM 频率 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 104 / 48 SM | 1.00 | 0.42 | 1.42 | 0.81 + 0.23 = **1.04** | **+24.2%** | 1079 W / 2070 MHz |
| 80 / 72 SM | 1.00 | 0.61 | 1.61 | 0.76 + 0.38 = **1.14** | **+26.2%** | 无限频 |
| 64 / 88 SM | 0.94 | 0.72 | 1.67 | 0.69 + 0.48 = **1.17** | **+43.8%** | 1105 W / 2070 MHz |
| **48 / 104 SM** | **0.87** | **0.82** | **1.69** | **0.59 + 0.61 = 1.21** | **+49.1%** | **1382 W / 2017 MHz (`0x4`)** |
| 32 / 120 SM | 0.72 | 0.88 | 1.60 | 0.47 + 0.73 = **1.20** | **+53.9%** | 1380 W / 1957 MHz (`0x4`) |
| 24 / 128 SM | 0.59 | 0.92 | 1.52 | 0.38 + 0.81 = **1.19** | **+55.3%** | 1380 W (`0x4`) |
| 16 / 136 SM | 0.41 | 0.96 | 1.37 | 0.27 + 0.88 = **1.16** | **+54.1%** | 1380 W / 1890 MHz (`0x4`) |
| 对照：`fused chunk 8192` | 无 | 无 | 无 | 0.24 + 0.97 = **1.22** | 无 | **1377 W / 1942 MHz (`0x4`)** |

两点结论：
1. **带宽争用幅度远大于论文的 ~20%**：在 `48 / 104 SM` 分区上，无争用单跑之和为 **1.69**，实际同跑只有 **1.21**，Decode 相对同分区单跑慢了 **49.1%**（跨 `B = 64` 到 `512` 为 **+24% 到 +58%**）。MoE 模型里 Prefill 每层也要从 HBM 读取全部 512 MiB 专家权重，与 Decode 在内存控制器和 L2 上的冲突比稠密 Llama 更重。
2. **放开 SLO 限制后，峰值总吞吐守恒**：最好分区 `48 / 104 SM` 为 **1.21**，大块混批 `fused chunk 8192` 为 **1.22**，两者都撞上了约 1380 W 的功耗墙（`0x4`）。Green Context 抬高的是左上角紧 SLO 前沿，不提高右上角峰值吞吐。

---

# 7. 放到真实 MoE 推理服务里的表现

把上述硬件规律对照到稀疏 MoE 在线服务（例如 ~35B 总参 / ~3B 激活参数的 FP8 MoE 模型，长上下文多轮对话、MTP-3 投机解码和高前缀缓存命中），端到端行为都能和微基准对应起来。

## 7.1 CUDA VMM 跨进程共享权重：省显存容量，不省 HBM 带宽

单卡双进程部署时，可以用 **CUDA VMM** 在两个进程间共享只读模型权重，避免两份权重占满 HBM：

```python
# 1. Writer（Prefill 进程）：申请可导出为 POSIX fd 的设备物理内存
prop = cu.CUmemAllocationProp()
prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
prop.location.id = device_id
prop.requestedHandleTypes = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

# 2. 按 cuMemGetAllocationGranularity 对齐后，依次 cuMemCreate -> cuMemAddressReserve -> cuMemMap
# 3. 拷入只读权重并校验布局哈希，再调用 cuMemSetAccess 降权为 PROT_READ
# 4. 用 cuMemExportToShareableHandle 导出 POSIX fd，经 Unix socket (SCM_RIGHTS) 传给 Decode 进程
# 5. Importer（Decode 进程）：cuMemImportFromShareableHandle -> cuMemMap -> PROT_READ，释放私有副本
```

加上共享主机卸载表和 KV 页借用，稳态可省几十到上百 GiB 显存。但显存余量不等于吞吐：
- 当算力和 HBM 带宽已经饱和时，即使把 Prefill KV 池扩大 40% 或把 KV 发送线程从 1 个加到 4 个，使 KV 池准入重试率从 >30% 降到 <0.5%、单步 Prefill batch 增大 20% 以上，总吞吐变化仍不到 1%：大块预填早已处在 Roofline 的算力/功耗平台区，单步变大只是步数变少、单步时间等比例变长。
- 单卡内 KV 拷贝读写流量合计仅占 Blackwell HBM 带宽的千分之几，不是吞吐瓶颈。

## 7.2 中低并发和高并发饱和区的不同表现

- **中低并发区（每步约 15 到 20 条活跃解码请求）**：聚合服务的纯解码步只有几毫秒，但每隔几十步插入一次 60 到 70 ms 的大块混批步，拉高了 **P90 ITL**。改用单卡 MPS P/D（如 Prefill 50% / Decode 100%）后，Decode 每步约 60 行（含 MTP-3），处于小解码互补区，P90 解码交互速率（`1000 / P90 ITL`）提高 **约 18% 到 27%**，总吞吐基本持平。代价是 Prefill 被限在半数 SM 且与 Decode 争带宽，每千 token 预填耗时和 P90 TTFT 拉长 **约 3 到 4 倍**。按请求长度看，长输出（≥ 1024 token）多数更早完成，短输出（≤ 256 token）多数更晚完成。
- **高吞吐饱和区（每步 > 100 条活跃解码请求）**：加上 MTP-3，每步 Decode 达 **400 到 600 行**，落入 `D256` 到 `D1024` 的无重叠区（归一化总吞吐 0.91 到 1.06）。同时聚合服务的 8K 到 16K 混批本来就站在高吞吐满载点，并保留统一调度和混批权重复用。因此高吞吐区里，单卡 MPS 最多和聚合打平，还会增加首包排队；若把百路级 Decode CUDA Graph 固定锁进约 80 SM 的 Green Context 分区，叠加 24% 到 58% 的带宽争用后，总吞吐反而**下降约 8% 到 10%**。

## 7.3 在线流水线里的配额联动

在 Prefill → Decode 流水线里，限制 Decode 的影响取决于 Prefill 是否也受限：
- **Prefill 已限在 50% 时**：把 Decode 从 50% 放到 100% 会让 Decode 抢占 Prefill 算力，导致首包队列积压、Decode 有效批缩水近 40%，总吞吐反而**下降超 6%**。此时把 Decode 降回 50%，作用是避免 Decode 饿死 Prefill。
- **Prefill 不受限（100%）时**：把 Decode 限到 70% 会重现第 3 节 `100/30` 的问题，总吞吐最低；设在 85% 左右能把 TTFT 降超 60% 并保住高吞吐，代价是解码交互速率降超 20%。

## 7.4 两张 GPU 时，独立 1P1D 与双卡同卡 MPS 的对比

有两张 GPU 时，1 张专做 Prefill + 1 张专做 Decode（1P1D）相比每张卡各跑一对同卡 MPS：后者每卡总吞吐低 **9% 到 18%**，解码交互速率约低一半。原因有三点：流量拆给两个独立 Prefill 进程导致前缀缓存分裂，每条请求多算 10% 到 16% 的预填；每个 Prefill 进程的批更小；同卡共置使每千 token 预填耗时从独占卡的 ~13 ms 慢到 ~24 到 27 ms。

---

# 8. 选型建议、检查清单与未验证问题

## 8.1 按场景选型

| 硬件与目标 | 建议方案 | 原因与代价 |
| --- | --- | --- |
| 1 张卡，追求最高总吞吐 | 聚合服务（大块 Chunked Prefill，8K 到 16K） | 峰值总吞吐守恒，保留单调度器和混批权重复用 |
| ≥ 2 张 GPU，追求高吞吐与高交互 | 多卡独立 P/D 分离（如 1P1D） | 无共置干扰、角色特化、前缀缓存不分裂 |
| 1 张卡，中低并发，看重低 ITL 和长输出 | 单卡 MPS P/D（如 Prefill 50% / Decode 100%） | 小解码批可空间重叠，P90 解码速度高约 18% 到 27%；TTFT 慢 3 到 4 倍 |
| 1 张卡，看重低 TTFT 或短回答 | 聚合服务 | 同卡分离会让单步预填慢 3 到 4 倍并增加首包排队 |
| 1 张卡，有严格 TBT SLO（追求 Goodput） | 单进程 Green Context PD-Multiplexing（或 MPS 50/100 过渡） | 紧 SLO 下预填吞吐高 2.2 到 3.7 倍，单 KV 池零交接；需解决 SM10x、MTP 与 Cluster 算子兼容 |
| 调整单卡 MPS 配额 | 保 Decode 需限 Prefill 或调优先级；防饿死 Prefill 才限 Decode | 只限 Decode 无法预留专属 SM |

## 8.2 工程检查清单

1. **防客户端静默退回时间片轮转**：Daemon 启动前 unset `CUDA_VISIBLE_DEVICES`，核对容器 MPS 二进制与宿主机驱动版本一致，`CUDA_MPS_PIPE_DIRECTORY` 路径短于 107 字节，客户端启动后用 `get_client_list` 断言在线 PID 数。
2. **不要把 `ACTIVE_THREAD_PERCENTAGE` 当预留**：`100/30` 会把 30 ms 任务下的 Decode 耗时倍率从 2.04× 拖到 2.85×。
3. **统一微基准分母**：全部以不开 MPS 的全卡独占成绩为基准，不要拿限额后的单跑之和算加速比。
4. **跨进程隔离测试不要比较 `%smid`**：改用 128 KiB 动态共享内存（断言 `active == 1`）加 `%globaltimer` 扫描线，并加一组重叠分区对照。
5. **Green Context 录制 CUDA Graph**：保活 `CUgreenCtx` 句柄，绑定所有派生辅助流，处理 Blackwell `sm_10x` 对齐，排查 Cooperative Launch 和大 Cluster 算子（防 `cudaErrorInvalidClusterSize`）。
6. **预留 HBM/L2 争用余量**：Green Context 不隔离 L2、HBM 和功耗；MoE 负载下同跑带宽争用可让 Decode 变慢 24% 到 58%。

## 8.3 尚未验证的四件事

1. 用 `nsys` 抓内核级波次轨迹，直接验证 `100/100` 下大 GEMM `P4096` 堵住小核的确切网格尺寸与尾波行为。
2. 在真实 Grouped GEMM 加分页稀疏注意力下测量 Green Context 带宽争用，合成 `torch.bmm` 未覆盖分页 KV 随机访存，真实争用幅度可能更高。
3. 单进程 PD-Multiplexing 与 MTP 投机解码、Overlap Schedule 在主流推理引擎里的低开销结合方式。
4. 完整在线服务在 batch=1 下的纯单客户端 MPS 发射开销（关 MPS / 单客户端开 MPS 100% / 关 MPS 对照）。

---

# 9. 参考资料

- NVIDIA CUDA MPS 官方文档：[When to Use MPS](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html) · [Appendix: Environment Variables](https://docs.nvidia.com/deploy/mps/latest/appendix-environment-variables.html)
- CUDA Driver API 文档（Green Context 与 Virtual Memory Management）：[CUDA Driver API Reference](https://docs.nvidia.com/cuda/cuda-driver-api/index.html)
- MuxWise（ASPLOS '26）：*Towards High-Goodput LLM Serving with Prefill-decode Multiplexing*，[arXiv:2504.14489](https://arxiv.org/abs/2504.14489)
- SGLang PD-Multiplexing 博客与源码：[LMSYS Blog (2025-09-28)](https://www.lmsys.org/blog/2025-09-28-pdmux/) · [sgl-project/sglang#10813](https://github.com/sgl-project/sglang/issues/10813) · `python/sglang/srt/multiplex/{pdmux_context,multiplexing_mixin}.py`
- Bullet（基于 MPS 的时空编排）：*Bullet: Boosting GPU Utilization for LLM Serving via Dynamic Spatial-Temporal Orchestration*，[arXiv:2504.19516](https://arxiv.org/abs/2504.19516)
- Chunked Prefill 与多卡 P/D 分离相关论文：Sarathi-Serve（[arXiv:2403.02310](https://arxiv.org/abs/2403.02310)）、Splitwise（[arXiv:2311.18677](https://arxiv.org/abs/2311.18677)）、DistServe（[arXiv:2401.09670](https://arxiv.org/abs/2401.09670)）

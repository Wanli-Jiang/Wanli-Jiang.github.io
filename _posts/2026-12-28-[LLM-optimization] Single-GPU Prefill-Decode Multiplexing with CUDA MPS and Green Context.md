---
title: "Splitting Prefill and Decode on One GPU: CUDA MPS, Green Context, and SGLang PD-Multiplexing Explained"
date: 2026-12-28
categories: [LLM, optimization]
tags: [CUDA, MPS, Green-Context, PD-Disaggregation, PD-Multiplexing, Blackwell, B300, sglang, LLM-Serving, MoE, Roofline, CUDA-Graph, VMM]
description: "Written for LLM inference systems and GPU performance engineers. Starting from single-GPU resource conservation, this post measures CUDA context time-slicing, roofline and 0.58x fused-batch weight reuse, 1400 W power-wall clock rebound, MPS caps and priorities, a 6-step Green Context Driver API setup, and a 128 KiB dynamic shared-memory check exposing cross-process %smid virtualization on one B300 (152 SMs, 1400 W), then walks through SGLang PD-Multiplexing (ASPLOS '26 MuxWise) source code, synthetic MoE measurements, and serving trade-offs."
---

This post is written for engineers working on LLM serving systems and GPU performance. In multi-GPU deployments, splitting Prefill and Decode across separate GPUs often improves both throughput per GPU and decode latency over running them together. That leads to a recurring question: if you only have one GPU, or want to avoid cross-GPU KV cache transfers, can you split Prefill and Decode into two processes on the same GPU with CUDA MPS or Green Context, and share read-only weights via CUDA VMM?

After reading, you should be able to answer five questions:

1. How hardware scheduling differs across non-MPS multi-process, CUDA MPS, multiple streams in one process, and Green Context;
2. Why setting `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` on Decode alone slows Decode down instead of protecting it;
3. Why 50% of the SMs deliver 69% of full-GPU GEMM throughput solo, yet two 50% halves running together deliver only 98%;
4. How SGLang PD-Multiplexing (MuxWise) beats Chunked Prefill under tight TBT SLOs, and how large HBM/L2 contention is on MoE layers;
5. When to choose aggregated chunked prefill, single-GPU multiplexing, or multi-GPU P/D disaggregation in production.

Reading order by goal: Sections 0, 1, 7, and 8 cover the summary and deployment trade-offs; Sections 2, 3, and 4 cover CUDA scheduling, MPS, and Green Context internals; Sections 5 and 6 cover SGLang PD-Multiplexing source code and MoE reproduction data.

**Sources and Test Environment**

| Source | Version and Notes |
| --- | --- |
| NVIDIA documentation | CUDA MPS Documentation (*When to Use MPS*, *Appendix: Environment Variables*), CUDA Driver API (Green Context, Virtual Memory Management) |
| Open-source code and papers | SGLang `v0.5.23` (`a63ea5442b`), MuxWise (ASPLOS '26, [arXiv:2504.14489](https://arxiv.org/abs/2504.14489)), LMSYS PD-Multiplexing blog (2025-09-28), Bullet ([arXiv:2504.19516](https://arxiv.org/abs/2504.19516)) |
| Hardware and software | Single NVIDIA Blackwell Ultra GPU (B300 / GB300 class, `sm_103`, 152 SMs, 2070 MHz max SM clock, 1400 W power cap, ~6.9 TB/s measured HBM bandwidth), CUDA 13, PyTorch 2.x, `cuda-python` |

- The microbenchmarks in Sections 2, 3, 4, and 6 use standard PyTorch (`torch.mm`, `torch.bmm`, `torch.add`, `torch.cuda.CUDAGraph`) and `cuda-python`, with no dependency on model checkpoints. Tensor shapes and core code snippets are included so you can run them on any Hopper or Blackwell GPU.
- Section 7 relates these measurements to sparse MoE online serving (long-context multi-turn traffic, speculative decoding, high prefix-cache hit rates) using relative percentages.

---

# 0. Summary First

If you only have five minutes, this section covers the main points.

1. **MPS does not add compute or HBM bandwidth on a single GPU.** Two uncapped MPS clients (100/100) match two CUDA streams in one process within 0.002 on 7 of 8 workload pairs. MPS fixes the non-MPS case, where hardware time-slicing between two contexts drops normalized total throughput (Weighted Speedup) to 0.81 to 0.95 of serial execution.
2. **`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` is a per-client cap, not a reservation.** Setting Prefill to 100% and Decode to 30% still lets Prefill use all 152 SMs. On a paired 30 ms burst task, Decode still waits while Prefill runs and is then restricted to 44 SMs while finishing alone, raising Decode slowdown from 2.04x to 2.85x. Protecting Decode under MPS requires capping Prefill or adjusting priority.
3. **MPS client priority and CUDA stream priority use the same hardware mechanism.** Normalized throughputs agree within 0.005 on all 6 non-tiny workload pairs. Priority only biases which ready thread block the scheduler picks next; it does not preempt running blocks.
4. **Spatial overlap yields normalized total throughput above 1.0 only when bottlenecks differ.** Pairing a compute-bound Prefill GEMM with a 16-row Decode GEMM or a raw HBM copy reaches 1.23 and 1.18 under a 50/50 cap. At 256 or 1024 Decode rows, Decode itself consumes heavy Tensor Core and power budgets, and normalized total throughput drops back to 0.91 to 1.06 under every MPS setting.
5. **A 1400 W power wall makes SM scaling non-linear.** On B300, a full 152-SM Prefill GEMM hits the 1400 W software power cap and drops SM clocks to 1672 MHz. Capping at 76 SMs (50%) frees power headroom, raising clocks above 2000 MHz so 50% of SMs reach 69% of full-GPU throughput solo. Running two 76-SM Prefill GEMMs together hits 1400 W again (1665 MHz), yielding 0.98 total throughput.
6. **Aggregated mixed batching saves one weight read.** Appending 256 Decode rows onto a 4096-row Prefill GEMM adds 30.8 us, which is 0.58x the solo 256-row GEMM time (53.3 us), because the 256 MiB weight matrix is read from HBM once. Separate processes read weights twice even when CUDA VMM shares the physical pages.
7. **Do not compare `%smid` across processes to verify SM isolation.** Each MPS client sees virtualized `%smid` values starting from 0. Using a 128 KiB dynamic shared-memory probe (`cuOccupancyMaxActiveBlocksPerMultiprocessor == 1`) with `%globaltimer` sweep-line timestamps, complementary Green Contexts (72/80 SMs) reach 152 active physical CTAs on 12/12 waves, while plain MPS 47%/53% (70/80 SMs, sum 150 <= 152) overlaps on 6 to 8 SMs every wave.
8. **SGLang PD-Multiplexing (MuxWise) improves goodput under tight TBT SLOs, not unconstrained peak throughput.** On our B300 synthetic MoE workload, holding Decode step P90 within 1.25x to 1.50x of solo lets Green Context plus layer-wise prefill reach 2.2x to 2.5x higher prefill throughput than fused chunked prefill (3.7x at larger batch size). Because Green Context does not isolate HBM or L2, concurrent prefill slows Decode by 24% to 58%, and without a latency ceiling the best partition (1.21) ties large-chunk fused serving (1.22).
9. **Deployment rule**: for maximum throughput on one GPU, use large-chunk aggregated serving; for maximum throughput on two or more GPUs, use multi-GPU P/D disaggregation (such as 1P1D); use single-GPU MPS or single-process Green Context only when constrained to one GPU at low-to-mid concurrency with strict ITL / TBT SLOs or long outputs.

---

# 1. Background

## 1.1 Hardware Bottlenecks of Prefill vs Decode

An LLM inference request passes through two stages:

- **Prefill (sets TTFT)**: processes thousands of prompt tokens in parallel. Large GEMM row counts reuse each weight byte across thousands of operations, hitting Tensor Core compute and GPU power limits.
- **Decode (sets ITL / TBT)**: generates tokens one step at a time. Under continuous batching, each active request adds 1 row per step (4 verification positions with MTP-3 speculative decoding). At low-to-mid concurrency, every step streams tens of GiB of weights and KV cache from HBM for small compute, making execution HBM-bandwidth-bound.

Four deployment layouts are commonly used to run these two stages.

![Four Prefill-Decode Serving Architectures and Per-GPU Resource Conservation](/assets/img/posts/single-gpu-pdmux/en/fig1-four-paradigms.png)
_Figure 1: Four Prefill-Decode serving architectures and per-GPU resource conservation bounds._

| Deployment Layout | Processes and Scheduling | KV Cache Placement | Main Advantage | Main Cost |
| --- | --- | --- | --- | --- |
| **Aggregated (Chunked Prefill)** | 1 process, 1 scheduler | One shared pool, zero copy | Global scheduler view; Decode reuses Prefill weights in mixed steps; zero handoff cost | Large chunks inflate Decode latency on mixed steps; small chunks underutilize compute |
| **Multi-GPU P/D (e.g. 1P1D)** | Separate processes on separate GPUs | Cross-GPU transfer (NVLink / RDMA) | Physical isolation; memory pools, batch sizes, and CUDA Graphs tuned per role | Needs >= 2 GPUs; fixed P:D ratios go idle on one side when traffic ratios shift |
| **Single-GPU Dual-Process MPS P/D** | 2 processes on 1 GPU | Separate pools with intra-GPU copy, or shared physical pool via CUDA VMM / IPC (Section 5.4) | Decode avoids long mixed steps; steadier tail ITL at low-to-mid concurrency; minimal model forward/graph changes | Two independent schedulers; weights read twice; shared SMs, HBM bandwidth, and power; zero-copy requires cross-process KV metadata coordination |
| **Single-Process PD-Multiplexing** | 1 process, 1 scheduler | One shared pool, zero copy | Keeps unified KV pool with zero transfer; hard SM isolation raises tight-SLO prefill throughput | Shared HBM and L2 bandwidth; extra memory for per-partition CUDA Graphs; feature restrictions |

## 1.2 Three Resource Inequalities: Memory Capacity Is Not Bandwidth

Normalizing throughput by GPU count (`tokens/s/GPU`), the three classes of layouts obey:

```text
Aggregated (Chunked Prefill):     Prefill + Decode                                    <= 1 GPU  (1 scheduler + weights read 1x per mixed step)
Single-GPU Multiplexing (MPS/GC): Prefill + Decode + SM/HBM/power contention + xfer   <= 1 GPU  (weights read 2x; dual-process splits scheduling)
Multi-GPU P/D (e.g. 1P1D):        Prefill <= 1 GPU,   Decode <= 1 GPU                           (no co-location interference + role-tuned GPUs)
```

Sharing read-only weights via CUDA VMM (or borrowing KV pages) saves tens to hundreds of GiB of HBM capacity, allowing two processes to fit on one card. It adds zero watts, zero SMs, and zero GB/s of HBM bandwidth.

Multi-GPU 1P1D beats single-GPU aggregated serving per GPU only when dedicated per-role execution is more efficient than mixing both stages on one card. Placing both processes back on one GPU loses physical isolation while also giving up mixed-batch weight reuse and unified scheduling, which is why single-GPU multiplexing rarely wins at high throughput.

The next sections measure each term on one B300 GPU.

---

# 2. GPU Scheduling and Resource Accounting

## 2.1 Contexts, Streams, and Time-Slicing

Consider two bf16 GEMMs on a 152-SM B300 (Sections 2 and 3 name each microbenchmark kernel by its row count to avoid confusing kernels with Prefill/Decode stages or SM partition counts):
- `P4096`: `[4096, 2048] x [2048, 65536]`, modeling a Prefill GEMM.
- `D256`: `[256, 2048] x [2048, 65536]`, modeling a mid-batch Decode GEMM (alongside `D16`, `D1024`, `Fused4352`, `KV`, and `tiny` in Section 2.3).

Inside one Python process using two `torch.cuda.Stream()` objects:

```python
s_left = torch.cuda.Stream()
s_right = torch.cuda.Stream()

with torch.cuda.stream(s_left):
    torch.mm(x_p4096, w, out=out_p4096)
with torch.cuda.stream(s_right):
    torch.mm(x_d256, w, out=out_d256)
```

Four layers sit between Python and the SMs:
1. **CUDA Context**: created per process on first GPU use, storing virtual memory page tables, hardware state, and queue resources.
2. **Hardware Work Queues**: multiple streams in one context map to hardware ring buffers; the CPU writes launch descriptors and signals the GPU without blocking.
3. **CTA Scheduler (GigaThread Engine)**: splits each kernel into **CTAs (Thread Blocks)** and dispatches ready CTAs whenever an SM has enough registers, shared memory, and warp slots. Resident CTAs run to completion without ordinary preemption.
4. **SM Slots and Waves**: `P4096` generates enough CTAs to occupy all 152 SMs. Even when `D256` is ready in its queue, it waits for an underfilled tail wave of `P4096` or a brief gap between consecutive `P4096` kernels.

Splitting those two loops into two separate processes without MPS changes the hardware path:
- Each process owns a separate CUDA Context (Context A and Context B).
- Without MPS or MIG, the GPU mounts only one CUDA Context at a time.
- Under continuous load from both processes, the hardware falls back to **time-slicing**: pausing one context, saving state, swapping page tables, and resuming the other. Context switches add latency, lower cache hit rates, and allow no spatial overlap within a slice.

## 2.2 Two Standard Benchmark Tests and How to Read Them

Sections 2 and 3 evaluate every concurrency mode across 8 paired workloads written as `Left + Right` (such as `P4096 + D256`, `D256 + D256`, `P4096 + P4096`, and `tiny + tiny`). Each kernel captures a fixed sequence of operations into a CUDA Graph (`P4096` and `Fused4352`: 2 GEMMs per replay; `D16`/`D256`/`D1024`/`KV`: 8 ops; `tiny`: 256 small kernels). First, we calibrate each kernel in `solo` mode (no MPS, full 152-SM GPU) to measure its median single-replay device time `replay_ms` (`P4096 = 0.971 ms`, `D256 = 0.426 ms`), then run two tests:

1. **Test A: Sustained Throughput (1-second steady state)**
   - Both Left and Right loop continuously for 1 second (queuing ~4 ms chunks and polling `Event.query()` to keep 2 events in flight without blocking the host). We divide each side's concurrent replay rate by its `solo` full-GPU rate:
     ```text
     Left norm. throughput  = concurrent rate of Left  / solo full-GPU rate of Left  (no MPS)
     Right norm. throughput = concurrent rate of Right / solo full-GPU rate of Right (no MPS)
     Normalized Total Throughput (Weighted Speedup) = Left norm. throughput + Right norm. throughput
     ```
   - This sum is the standard **Weighted Speedup** metric: `1.00` means zero-sum sharing, `> 1.00` means genuine overlap of idle hardware units, and `< 1.00` means slower than serial execution.
2. **Test B: Synchronized 30 ms Paired-Task Latency (fixed 30 ms solo work each)**
   - Using the `solo` calibration, each kernel is assigned a fixed replay count `n = round(30 ms / replay_ms)` (31 replays for `P4096`, 70 for `D256`). Across every concurrency mode, both sides always execute the exact same amount of work that takes **30 ms solo on the full GPU**.
   - On each round, both sides synchronize at a host `Barrier` and launch their `n` replays at the same time on their own streams. Each side brackets its own `n` replays with CUDA Events (`a.record()` to `b.record()`) to measure its end-to-end device time `T_left_pair` and `T_right_pair` (median of 8 rounds). Whichever finishes first stops while the slower side completes its remaining replays alone.
   - Dividing by each side's solo duration for those `n` replays (~30 ms) yields **Slowdown** for both sides:
     ```text
     Left Slowdown  = T_left_pair  / T_left_solo    (how many times slower Left finishes its 30 ms work)
     Right Slowdown = T_right_pair / T_right_solo   (how many times slower Right finishes its 30 ms work)
     ```
   - **How to read `Left / Right Slowdown`** using three reference points:
     - **Ideal zero-contention overlap**: both finish in 30 ms together -> **`1.00x / 1.00x`**.
     - **Zero-overhead serial queueing (Left first, then Right)**: Left takes 30 ms (`1.00x`), Right waits 30 ms and runs 30 ms = 60 ms (`2.00x`) -> **`1.00x / 2.00x`**.
     - **Two processes without MPS (time-slicing)**: hardware alternates contexts so both advance at roughly half speed minus switch overhead, finishing together around **72 ms** -> **`2.39x / 2.42x`**. Both exceed `2.00x`, so total wall time is ~12 ms slower than serial queueing (60 ms).

Putting **two processes without MPS**, **same-process two streams**, and **dual-process MPS 100/100** side by side with identical columns (every `L / R` pair matches the `Left + Right` order in column 1):

| Workload Pair (Left + Right) | No MPS: Total (L / R) | No MPS: 30 ms Slowdown (L / R) | 2 Streams: Total (L / R) | 2 Streams: 30 ms Slowdown (L / R) | MPS 100/100: Total (L / R) | MPS 100/100: 30 ms Slowdown (L / R) |
| --- | --- | --- | --- | --- | --- | --- |
| P4096 + D16 | **0.84** (0.44 / 0.40) | **2.41x / 2.44x** | 1.02 (0.94 / 0.08) | 1.08x / 2.01x | 1.02 (0.94 / 0.08) | 1.08x / 2.02x |
| P4096 + D256 | **0.84** (0.44 / 0.40) | **2.39x / 2.42x** | 1.02 (0.92 / 0.10) | 1.12x / 2.04x | 1.01 (0.92 / 0.10) | 1.12x / 2.04x |
| P4096 + D1024 | **0.85** (0.43 / 0.42) | **2.37x / 2.37x** | 1.00 (0.79 / 0.21) | 1.24x / 1.99x | 1.00 (0.79 / 0.21) | 1.24x / 2.00x |
| P4096 + KV | **0.90** (0.44 / 0.46) | **2.24x / 2.13x** | 1.03 (0.89 / 0.14) | 1.18x / 2.05x | 1.03 (0.89 / 0.14) | 1.18x / 2.05x |
| P4096 + tiny | **0.91** (0.45 / 0.47) | **2.26x / 2.13x** | 1.02 (1.00 / 0.02) | 1.03x / 2.04x | 1.02 (1.00 / 0.02) | 1.06x / 2.23x |
| D256 + D256 | **0.81** (0.41 / 0.40) | **2.40x / 2.44x** | 1.09 (0.55 / 0.54) | 1.82x / 1.83x | 1.09 (0.55 / 0.54) | 1.83x / 1.83x |
| P4096 + P4096 | **0.85** (0.43 / 0.43) | **2.32x / 2.31x** | 0.99 (0.50 / 0.49) | 1.95x / 1.94x | 0.99 (0.49 / 0.49) | 1.95x / 1.95x |
| tiny + tiny | **0.95** (0.48 / 0.47) | **2.02x / 2.08x** | **1.64** (0.82 / 0.82) | 1.21x / 1.22x | **1.47** (0.74 / 0.73) | 1.35x / 1.36x |

Two observations follow from placing all three columns side by side:

- **Enabling MPS 100/100 removes time-slicing overhead and matches same-process two streams.** On `P4096 + D256`, no-MPS pushes both sides to **2.39x / 2.42x** (~72 ms) and drops total throughput to **0.84**. With MPS 100/100, `P4096` finishes in **1.12x** (~33 ms) and `D256` finishes its remaining work alone at **2.04x** (~60 ms), matching two streams (**1.12x / 2.04x**). Even two tiny kernels drop from **2.02x / 2.08x** without MPS to **1.35x / 1.36x** under MPS 100/100 (**1.21x / 1.22x** on two streams).
- **When uncapped, the large GEMM `P4096` crowds out the smaller kernel.** Under both MPS 100/100 and two streams, the right-side decode kernel's 1-second normalized throughput in `P4096+D16`, `P4096+D256`, and `P4096+D1024` is `0.08`, `0.10`, and `0.21`. Evaluating `T_right / (T_left + T_right)` with solo kernel times (`P4096 = 485 us`, `D16 = 40 us`, `D256 = 53 us`, `D1024 = 129 us`) gives `0.076`, `0.099`, and `0.210`, indicating alternation mainly at kernel boundaries (confirming exact cuBLAS grid shapes and tail waves still requires an `nsys` trace).

## 2.3 Roofline and Fused-Batch Weight Reuse

All GEMMs above multiply by one shared `2048 x 65536` bf16 weight matrix `W` (`256 MiB`, larger than the ~135 MiB L2 cache), so each separate GEMM streams `W` from HBM.

For an `m`-row bf16 GEMM `[m, 2048] x [2048, 65536]`:
- `FLOPs = 2 * m * 2048 * 65536`
- `Bytes = 2 * (2048 * 65536 + m * 2048 + m * 65536)`
- Arithmetic intensity `AI = FLOPs / Bytes` (FLOP/Byte)

Measured durations for the 6 calibration kernels (captured in CUDA Graphs to exclude CPU launch overhead):

| Kernel | Shape or Operation | FLOPs | Min HBM Bytes | AI (FLOP/B) | Measured Time | Effective TFLOPS | Effective HBM BW | Primary Bottleneck |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `KV` | 256 MiB int32 read + write | 0 | 536.9 MB | 0 | 77.7 us | n/a | **6.91 TB/s** | Pure HBM bandwidth |
| `D16` | 16-row GEMM (small decode) | 4.29 GFLOP | 270.6 MB | **15.9** | 40.4 us | 106.2 TFLOPS | **6.69 TB/s** | HBM bandwidth |
| `D256` | 256-row GEMM (mid decode) | 68.72 GFLOP | 303.0 MB | **226.8** | 53.3 us | 1290.1 TFLOPS | **5.69 TB/s** | Transition regime |
| `D1024` | 1024-row GEMM (large decode) | 274.88 GFLOP | 406.9 MB | **675.6** | 129.3 us | **2125.7 TFLOPS** | 3.15 TB/s | Tensor Core compute |
| `P4096` | 4096-row GEMM (prefill) | 1099.51 GFLOP | 822.1 MB | **1337.5** | 485.4 us | **2265.2 TFLOPS** | 1.69 TB/s | Compute + power cap |
| `Fused4352` | 4352-row GEMM (`P4096 + D256` fused) | 1168.23 GFLOP | 856.7 MB | **1363.7** | 516.2 us | **2263.0 TFLOPS** | 1.66 TB/s | Compute + power cap |

The measured bf16 ridge point is `2265 / 6.91 = 328 FLOP/Byte`. Comparing separate execution against fused batching:
- Running `P4096` (485.4 us) and `D256` (53.3 us) separately takes **538.7 us**, reading the 256 MiB weight matrix twice.
- Fusing them into a 4352-row GEMM `Fused4352` reads the 256 MiB weight matrix once and adds only 34.6 MB of activation traffic plus 68.72 GFLOP. At 2265 TFLOPS, the theoretical increment is `68.72 / 2265 = 30.3 us`; measured `516.24 - 485.39 = 30.85 us`, or **0.58x** solo `D256`.

Splitting Prefill and Decode into two processes forces both sides to stream weights independently on each step (for sparse MoE models, the fused-batch savings depend on expert-routing overlap between Prefill and Decode tokens in the same step).

## 2.4 1400 W Power Wall and Clock Rebound

Under a 1400 W power cap, cutting active SMs does not reduce throughput linearly. Sampling `nvidia-smi` every 200 ms (`clocks_event_reasons.active` bit `0x4` marks the software power cap):

| Mode (Client Reported SMs) | SM Share | Solo `P4096` Throughput (vs Full GPU) | Measured Power (paired with near-idle `tiny`) | SM Clock | Power Cap (`0x4`) |
| --- | ---: | ---: | ---: | ---: | --- |
| Full GPU 100% (152 SMs) | 100.0% | **1.00** | 1372 to 1379 W | **1668 to 1672 MHz** | Active (`0x4`) |
| MPS 70% (106 SMs) | 69.7% | **0.81** | 1371 to 1386 W | **1995 to 2040 MHz** | Borderline |
| MPS 50% (76 SMs) | 50.0% | **0.69** | 1300 to 1361 W | **1987 to 2070 MHz** | Occasional |
| MPS 30% (44 SMs) | 28.9% | **0.27** | 689 to 692 W | **2070 MHz (max)** | Inactive (`0x0`) |

(Note: `nvidia-smi` telemetry was collected during concurrent blocks; because `tiny` consumes negligible SM and power, `P4096 + tiny` reflects `P4096`'s live power and clock under each SM cap.)

![Measured Blackwell Ultra Roofline, Fused Weight Reuse, and 1400 W Power-Wall Clock Rebound](/assets/img/posts/single-gpu-pdmux/en/fig2-roofline-and-power.png)
_Figure 2: Measured B300 (152 SMs) bf16 roofline and fused-batch weight reuse (left), and 1400 W power-wall clock rebound under SM scaling (right)._

Running `P4096` on 152 SMs hits 1400 W and pulls clocks down from 2070 MHz to 1672 MHz. Halving active SMs to 76 frees power headroom so clocks climb above 2000 MHz, giving 69% of full-GPU throughput. At 44 SMs clocks are already at the 2070 MHz ceiling, so throughput drops to 27%.

Running two 76-SM `P4096` GEMMs concurrently puts all 152 SMs back under load, drops clocks back to 1665 MHz, and yields **0.98** normalized total throughput rather than `0.69 * 2 = 1.38`.

## 2.5 The Benchmark Denominator Trap

Dividing concurrent wall time by the sum of partitioned solo times produces misleading speedups.

Running two `4096 x 4096` GEMMs on complementary 72-SM and 80-SM Green Contexts took 13.22 ms and 11.65 ms solo inside their halves (24.87 ms summed) and 14.23 ms concurrently, which computes to **"1.75x speedup"**. On two plain unpartitioned streams, the same GEMM takes 6.59 ms solo on the full GPU and **12.34 ms** concurrently. The partitioned run was **15.3% slower** than plain two-stream execution.

Every benchmark below enforces four rules:
1. Normalize all rates and slowdowns to **full-GPU solo without MPS (`solo`)**.
2. Generate input tensors on CPU with fixed seeds.
3. Count every CUDA Graph replay and verify bitwise output equality.
4. Run `solo` at the start and `solo-back` at the end to bound thermal drift (measured `0.994` to `1.008`).

---

# 3. CUDA MPS Internals and Measurements

## 3.1 Modern MPS Architecture (Volta Through Blackwell)

Running `nvidia-cuda-mps-control -d` creates three components:

- **Control Daemon (`nvidia-cuda-mps-control`)**: listens on `CUDA_MPS_PIPE_DIRECTORY`, spawns servers, answers status queries, and handles shutdown. It is not on the kernel data path.
- **MPS Server (`nvidia-cuda-mps-server`)**: holds the shared hardware scheduling context with the driver and assigns direct hardware work queues to clients. From Volta onward (Hopper, Blackwell), NVIDIA's *When to Use MPS* guide notes that each MPS client retains an isolated GPU virtual address space and receives its own CPU-side CUDA API errors.
- **Client Runtime**: inside each process's `libcuda.so`. If `CUDA_MPS_PIPE_DIRECTORY` is set at CUDA initialization, the client connects to that daemon and submits directly to its hardware work queues rather than proxying through a server process.

Four container pitfalls to watch for (Docker, Enroot / Pyxis):
1. **Unset `CUDA_VISIBLE_DEVICES` before starting the daemon** so it sees all physical GPUs; set `CUDA_VISIBLE_DEVICES=0` only in client processes.
2. If the container lacks `nvidia-cuda-mps-control` and `nvidia-cuda-mps-server` matching the host driver, bind-mount them read-only from the host `/usr/bin/`.
3. Keep `CUDA_MPS_PIPE_DIRECTORY` short (e.g. `/tmp/mps-<id>`, under 40 characters) to avoid the 107-byte POSIX Unix socket `sun_path` limit.
4. After starting clients, query `get_server_list` and `get_client_list <server>` against `nvidia-cuda-mps-control` and check the live PIDs. Missing environment variables cause silent fallback to non-MPS time-slicing without error.

## 3.2 Single-Client Overhead and `MPS 100/100` Equivalence

Single-process throughput ratio with MPS enabled vs disabled:
- `P4096`, `D16`, `D256`, `D1024`, `KV` (tens to hundreds of microseconds): **0.994 to 1.010**, within thermal drift.
- `tiny` (256 back-to-back ~1 us kernels in a graph): **0.888 to 0.898** (~10% slower).

Comparing dual-process `MPS 100/100` against two streams in one process:
- Across 7 of 8 workload pairs (all except `tiny + tiny`, `1.47` vs `1.64`), normalized total throughput agrees within **0.002**.

MPS launch overhead shows up on microsecond kernels; for normal LLM operators, `MPS 100/100` behaves like two CUDA streams inside one process.

## 3.3 Measured Behavior of `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`

NVIDIA's MPS documentation lists three rules for `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`:
- `"Setting the limit does not reserve dedicated resources for any MPS client context."`
- `"Kernels launched from different MPS client contexts may execute on the same SM, depending on load-balancing."`
- `"the limit will be internally rounded down to the nearest hardware supported thread count limit."`

On the 152-SM B300, client-reported `multi_processor_count` rounds down to: **100% -> 152 SMs, 70% -> 106 SMs, 60% -> 90 SMs, 50% -> 76 SMs, 30% -> 44 SMs**.

![CUDA MPS Measured Normalized Total Throughput Heatmap and P4096+D256 Breakdown](/assets/img/posts/single-gpu-pdmux/en/fig3-mps-mechanics.png)
_Figure 3: Full CUDA MPS matrix on B300. Left: normalized total throughput (Weighted Speedup) across 9 modes and 8 workload pairs. Right: P4096+D256 normalized throughput split and 30 ms paired-task D256 slowdown._

Caps and priorities in column 1 follow `Left / Right` order matching each `Left + Right` column header:

| Mode (Effective SMs Left / Right) | P4096+D256 | P4096+D1024 | P4096+D16 | P4096+KV | P4096+tiny | D256+D256 | P4096+P4096 | tiny+tiny |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two procs, no MPS (152/152) | 0.84 | 0.85 | 0.84 | 0.90 | 0.91 | 0.81 | 0.85 | 0.95 |
| Same-proc two streams (152) | 1.02 | 1.00 | 1.02 | 1.03 | 1.02 | 1.09 | 0.99 | 1.64 |
| MPS 100/100 (152/152) | 1.01 | 1.00 | 1.02 | 1.03 | 1.02 | 1.09 | 0.99 | 1.47 |
| MPS 50/50 (76/76) | 1.06 | 0.99 | **1.23** | **1.18** | **1.50** | 1.04 | 0.98 | 1.45 |
| MPS 70/30 (106/44) | 1.05 | 0.98 | **1.20** | **1.17** | **1.59** | 1.04 | 0.90 | 1.46 |
| MPS 30/70 (44/106) | 0.94 | 0.91 | 1.03 | 1.05 | 0.84 | 1.04 | 0.90 | 1.45 |
| MPS 100/30 (152/44) | 1.03 | 0.99 | 1.03 | 1.05 | 1.02 | 1.07 | 0.92 | 1.44 |
| Left low priority (`CLIENT_PRIORITY=1`) | 1.05 | 1.00 | 1.06 | 0.95 | 1.31 | 1.07 | 1.00 | 1.49 |
| Same-proc Right high priority (`Stream(priority=-1)`) | 1.05 | 1.00 | 1.07 | 0.95 | 1.38 | 1.07 | 1.00 | 1.64 |

Breaking down `P4096 + D256` across both the 1-second sustained test and both sides' 30 ms paired-task slowdowns:

| Mode (P4096 / D256 Cap) | P4096 Norm. Tput (1s) | D256 Norm. Tput (1s) | Norm. Total | 30 ms Slowdown (P4096 / D256) | Observed Behavior |
| --- | ---: | ---: | ---: | --- | --- |
| Two procs, no MPS | 0.44 | 0.40 | 0.84 | 2.39x / 2.42x | Hardware time-slicing stretches both sides to ~72 ms |
| Two streams / MPS 100/100 | 0.92 | 0.10 | 1.01 to 1.02 | 1.12x / 2.04x | P4096 fills 152 SMs (~33 ms); D256 finishes alone at full speed (~60 ms) |
| **MPS 100/60 (cap D256 only)** | 0.91 | 0.10 | 1.01 | 1.12x / 2.21x | P4096 still fills 152 SMs; D256 finishes its solo remainder slower |
| **MPS 100/30 (cap D256 only)** | 0.93 | 0.10 | 1.03 | 1.10x / **2.85x** | P4096 unaffected; D256's solo remainder restricted to 44 SMs (~85 ms) |
| MPS 70/30 | 0.72 | 0.33 | 1.05 | 1.39x / 2.44x | Capping P4096 frees 46 SMs, while D256 is still capped at 44 SMs |
| MPS 50/50 (cap P4096) | 0.60 | 0.46 | 1.06 | 1.65x / 1.96x | P4096 capped at 76 SMs, leaving SMs for D256 |
| MPS 30/70 (cap P4096 hard) | 0.27 | **0.67** | 0.94 | **3.94x** / **1.46x** | D256 speeds up, while P4096 capped at 44 SMs stretches to ~118 ms |
| P4096 low priority (`CLIENT_PRIORITY=1`) | 0.30 | **0.75** | 1.05 | 1.96x / **1.31x** | Free SM slots go to D256 first (D256 ~39 ms, P4096 ~59 ms) |
| Same-proc D256 high priority (`Stream(priority=-1)`) | 0.30 | **0.75** | 1.05 | 1.95x / **1.30x** | Matches client priority within 0.005 on 6 non-tiny pairs |

Why is `D256`'s 1-second sustained throughput `0.10` under `MPS 100/100` while its 30 ms paired-task slowdown is `2.04x`, rising to `2.85x` under `100/30`?

- In the **1-second sustained test**, `P4096` never stops, taking 92% of the GPU for the entire second so `D256` averages 10% of its solo rate.
- In the **30 ms paired-task test**, both `P4096` and `D256` start 30 ms of work at `t = 0`. During the first ~33 ms, `P4096` fills the GPU and completes its 30 ms job while `D256` makes only ~3 ms of progress, leaving ~27 ms of work for `D256` to run alone:
  - Under `100/100`, `D256` finishes those 27 ms using all 152 SMs: `33 + 27 = 60 ms`, or **2.04x**.
  - Under `100/30`, `D256`'s 30% cap does not reserve 44 SMs, so `P4096` still fills the GPU for the first ~33 ms. Once `P4096` exits, `D256`'s cap restricts its remaining 27 ms to 44 SMs (where `D256` runs at 52% of full-GPU speed), taking `27 / 0.52 = 52 ms` to finish: `33 + 52 = 85 ms`, or **2.85x**.

The heatmap also defines the overlap boundary: `P4096+D16` (1.23) and `P4096+KV` (1.18) gain net throughput when `P4096` is capped at 50% because `P4096` is compute-bound (1.69 TB/s HBM) while `D16` and `KV` are HBM-bound. At `P4096+D256`, `D256` itself requires 1290 TFLOPS and 5.69 TB/s, colliding on compute and power limits so total throughput falls back to 1.06.

## 3.4 MPS Client Priority vs CUDA Stream Priority

`CUDA_MPS_CLIENT_PRIORITY` supports `0` (Normal) and `1` (Below Normal). Setting `CLIENT_PRIORITY=1` on the Left client matches setting `torch.cuda.Stream(priority=-1)` on the Right stream within **0.005** on all 6 non-tiny pairs.

Both control the same hardware queue priority: when an SM slot frees up, the CTA scheduler dispatches from the higher-priority queue first. It does not preempt running `P4096` blocks and does not isolate HBM bandwidth, so the Right workload still slows by 1.10x to 1.43x relative to solo, and `P4096+KV` drops to 0.95 normalized total throughput.

---

# 4. CUDA Green Context and Cross-Process SM Isolation

MPS caps are non-exclusive and fixed at process start. Introduced in CUDA 12.4, **Green Context** partitions physical SMs into disjoint hardware groups within one process address space and binds CUDA streams to those groups.

## 4.1 Four GPU Sharing Mechanisms Compared

| Mechanism | Disjoint SM Isolation | L2 / HBM BW Isolation | Memory Address Space | Cost to Change Partition |
| --- | --- | --- | --- | --- |
| Multiple CUDA Streams | No | No | Shared in one process | Instant |
| CUDA MPS | No (per-client cap) | No | Per-process (VMM sharable) | Client restart |
| **CUDA Green Context** | **Yes (hard physical split)** | **No** | **Shared in one process** | **Microseconds (stream sync)** |
| MIG | Yes | Yes (dedicated memory controllers + L2) | Separate per instance | Destroy and recreate MIG instances |

Green Context splits SMs only; L2 cache, HBM bandwidth, and the 1400 W power cap remain shared.

## 4.2 Creating Green Context Streams with 6 Driver API Calls

PyTorch has no high-level Green Context API yet. Using `cuda-python` (`cuda.bindings.driver`), six Driver API calls create two disjoint Green Context streams and wrap them as `torch.cuda.ExternalStream`:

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

    # 1. Query full-device SM resources (152 SMs on B300)
    full = ck(d.cuDeviceGetDevResource(dev, sm_type), "cuDeviceGetDevResource")

    # 2. Split into primary group res[0] and disjoint remainder rem
    params = d.CU_DEV_SM_RESOURCE_GROUP_PARAMS()
    params.smCount = decode_sms
    for attr in ("coscheduledSmCount", "coscheduledSMCount"):
        if hasattr(params, attr):
            setattr(params, attr, coscheduled)
    res, rem = ck(d.cuDevSmResourceSplit(1, full, 0, [params]), "cuDevSmResourceSplit")

    keep, streams, widths = [], [], []
    for part in (res[0], rem):
        # 3. Package the SM resource into a descriptor
        desc = ck(d.cuDevResourceGenerateDesc([part], 1), "cuDevResourceGenerateDesc")
        # 4. Create the lightweight Green Context (a few MB overhead)
        green = ck(
            d.cuGreenCtxCreate(desc, dev, d.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM),
            "cuGreenCtxCreate",
        )
        # 5. Create a non-blocking stream on it and query its effective SM count
        raw = ck(d.cuGreenCtxStreamCreate(green, d.CUstream_flags.CU_STREAM_NON_BLOCKING, 0), "stream")
        got = ck(d.cuStreamGetDevResource(raw, sm_type), "cuStreamGetDevResource")
        widths.append(int(got.sm.smCount))
        # 6. Keep raw handles alive; wrap for PyTorch
        keep.append((green, raw))
        streams.append(torch.cuda.ExternalStream(int(raw), device="cuda:0"))

    return streams[0], streams[1], widths, keep  # Caller must keep `keep` alive
```

Four integration details to handle:
1. **Keep raw handles alive**: `torch.cuda.ExternalStream(int(raw))` wraps only an integer handle and does not own the Green Context. If `keep` is garbage-collected, the stream breaks.
2. **Alignment (`coscheduledSmCount`)**: starting on Hopper (SM90), Thread Block Cluster hardware requires SM splits to align to coscheduled groups (multiples of 8 on SM90; on B300 SM103, `coscheduledSmCount = 4` or `8` and splits 16 to 104 in steps of 8 succeed).
3. **Querying effective SMs**: `torch.cuda.get_device_properties(0).multi_processor_count` still returns 152 inside a 48-SM Green Context; call `cuStreamGetDevResource` instead.
4. **CUDA Graph capture and cluster errors**: create the Green Context before `torch.cuda.graph` capture and bind all auxiliary streams forked inside the model (MoE routing, speculative verify, async copy) to the same partition. Custom kernels using Cooperative Launch or large clusters (e.g. requesting a 16-CTA cluster at a specific batch size) fail graph capture inside an 80-SM Green Context with **`cudaErrorInvalidClusterSize (912)`**. Avoid shrinking split-K attention heuristics to match the partition SM count, which slowed solo kernel execution by over 60% in our tests.

## 4.3 Cross-Process `%smid` Virtualization and the 128 KiB Occupancy Check

Inside one process, reading PTX `%smid` on a 72/80 Green Context split returns two disjoint sets covering all 152 SMs.

Across **two MPS processes** taking complementary 72-SM and 80-SM Green Contexts, `cuStreamGetDevResource` reports 72 and 80, yet the two processes read back `%smid` values **`0..71` and `0..79` (overlap = 72)**.

To distinguish real SM collisions from per-client `%smid` virtualization without relying on `%smid`, we use a **128 KiB dynamic shared-memory occupancy probe + `%globaltimer`**:

```cuda
extern "C" __global__ void smid_probe(unsigned long long *out) {
    extern __shared__ int pad[];  // 128 KiB dynamic shared memory per CTA
    if (threadIdx.x) return;
    unsigned sm, last;
    unsigned long long t, u;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));  // GPU-wide monotonic clock (ns)
    #pragma unroll 1
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(u));
    } while (u - t < 2000000ULL);                          // Spin on this physical SM for 2 ms
    asm volatile("mov.u32 %0, %%smid;" : "=r"(last));
    out += 4 * blockIdx.x;
    out[0] = sm; out[1] = last; out[2] = t; out[3] = u;
}
```

Test procedure:
1. Set `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 131072` and assert `cuOccupancyMaxActiveBlocksPerMultiprocessor(fn, 32, 131072) == 1`, guaranteeing at most one active CTA per physical SM at any nanosecond.
2. Synchronize both processes at a host `Barrier` for 12 waves and run a sweep-line over `(t_start, +1)` and `(t_end, -1)` timestamps to measure peak concurrent active CTAs (`peak`) and full-occupancy duration.
3. Include overlapping negative controls where both processes pick the first half (72+72 SMs or 48+48 SMs).

Results across 12 waves on B300:

![Cross-Process %smid Virtualization Trap and 128 KiB Occupancy Proof](/assets/img/posts/single-gpu-pdmux/en/fig4-occupancy-proof.png)
_Figure 4: 128 KiB 1-CTA/SM occupancy probe across 12 waves in four dual-process modes._

| Mode (All Dual-Process MPS) | Effective SMs (Proc A / Proc B) | `%smid` Overlap | Peak Active CTAs (12 Waves) | Full-Occupancy Duration (2 ms Spin) | GEMM + Attn Kernel: Attn Time / Pair Wall |
| --- | --- | ---: | --- | --- | --- |
| **Complementary GC (72 / 80 SMs)** | 72 / 80 (sum 152) | 72 (virtual) | **152 on 12/12 waves** | **median 1.993 ms** | **5.12 ms** / 13.39 ms |
| **Complementary GC (48 / 104 SMs)** | 48 / 104 (sum 152) | 48 (virtual) | **152 on 12/12 waves** | **median 1.993 ms** | **4.33 ms** / 18.59 ms |
| **Overlapping GC control (72 / 72 SMs)** | 72 / 72 (sum 144) | 72 (real) | **72 on 12/12 waves** | **0 ms** | 17.70 ms / 17.73 ms |
| **Overlapping GC control (48 / 48 SMs)** | 48 / 48 (sum 96) | 48 (real) | **48 on 12/12 waves** | **0 ms** | 23.86 ms / 23.89 ms |
| **Plain MPS 47% / 53% (70 / 80 SMs)** | 70 / 80 (sum 150) | **92** | **142 to 144 (6 to 8 SM overlaps)** | **0 ms** | 7.34 ms / 10.23 ms |
| **Plain MPS 32% / 68% (48 / 102 SMs)** | 48 / 102 (sum 150) | 56 | **5 waves 150, 7 waves 146** | 5 waves 1.99 ms, 7 waves 0 | 5.16 ms / 23.41 ms |
| **Plain MPS 50% / 100% (76 / 152 SMs)** | 76 / 152 | 92 to 96 | 152 | 0 ms | 5.51 ms / **10.19 ms** |

Three conclusions from the table:
1. **Cross-process `%smid` cannot verify physical isolation**: complementary 72/80 SMs and overlapping 72/72 SMs both print an overlap of 72, yet complementary 72/80 holds 152 active physical CTAs for 1.993 ms while overlapping 72/72 is capped at 72.
2. **Plain MPS overlaps even when caps sum below 100%**: plain MPS 47%/53% has 70 and 80 effective SMs (sum 150 <= 152), yet overlaps on 6 to 8 SMs on every wave; `%smid` overlap reaching 92 shows the 70-SM client drifts across more than 70 SM IDs across launches.
3. **Disjoint SMs do not guarantee faster combined wall time**: on GEMM plus a paged-attention scoring kernel, complementary 72/80 SMs reduced attention time from `5.51 ms` to `5.12 ms`, while slowing the GEMM half enough to increase pair wall time by 31.4% (`10.19 ms` -> `13.39 ms`).

---

# 5. SGLang PD-Multiplexing (MuxWise) Source Walkthrough

Unlike multi-process MPS systems such as Bullet ([arXiv:2504.19516](https://arxiv.org/abs/2504.19516)) and Semi-PD, SGLang PD-Multiplexing (ASPLOS '26 MuxWise, [arXiv:2504.14489](https://arxiv.org/abs/2504.14489)) runs in one process with Green Context, avoiding cross-process KV transfer and allowing microsecond partition switching.

## 5.1 Optimization Target: Goodput Under Tight TBT SLOs

MuxWise targets **Goodput**: maximum request rate under a strict P99 TBT SLO, rather than unconstrained peak throughput.

On 8x A100 serving Llama-70B under a 100 ms TBT SLO, Chunked Prefill must restrict the per-step prefill budget to ~256 tokens, dropping GPU utilization to ~64%. Raising the chunk size to 4096 saturates the GPU, but step latency hits 505 ms and every active decode request misses the 100 ms SLO.

MuxWise keeps one process and one KV pool, assigns the minimum Green Context SMs needed for Decode to stay within its TBT SLO, and gives the rest to Prefill.

## 5.2 Removing Two Single-Threaded GPU Bubbles

To avoid Python GIL contention, SGLang drives both Decode and Prefill Green Context streams from one scheduler thread. A naive loop ("launch Decode CUDA Graph -> launch all 80 eager Prefill layers -> `prefill_stream.synchronize()` before merging") creates two **GPU Bubbles**:

![Naive Single-Threaded GPU Bubbles vs SGLang PD-Multiplexing Timeline](/assets/img/posts/single-gpu-pdmux/en/fig5-pdmux-bubbles.png)
_Figure 5 (conceptual diagram): Two GPU bubbles in naive single-threaded integration versus SGLang PD-Multiplexing (layer-wise split prefill plus non-blocking `query()` polling)._

- **Bubble 1 (Prefill launch stalls Decode)**: Decode replays a CUDA Graph in tens of microseconds on CPU, while eager 80-layer Prefill launch can take ~10 ms on CPU, leaving the Decode SM partition idle after its step finishes.
- **Bubble 2 (Blocking sync before merge)**: calling `prefill_stream.synchronize()` stalls the Decode partition until Prefill finishes.

In SGLang `v0.5.23` (`a63ea5442b`), three mechanisms eliminate both bubbles:

1. **Layer-wise `SPLIT_PREFILL`**:
   - `model_runner.py:1821` and `models/qwen3_moe.py:1099` implement `forward_split_prefill`, executing only layers `[start, end)` per call, keeping activations in `forward_batch.hidden_states`, and running `final_norm` + `lm_head` only on the final chunk.
   - The paper sets chunk depth via `N_PL = ceil(T_d * N_T / T_P)` (<1.5% launch overhead). Open-source `srt/multiplex/multiplexing_mixin.py:168` uses a token-budget approximation: `split_forward_token_budget // extend_num_tokens` (default 65536).
2. **Non-blocking event polling (`query()`)**:
   - `srt/multiplex/multiplexing_mixin.py:184-219`: after queueing the final Prefill layer chunk, it calls `prefill_exe_done = prefill_stream.record_event()` without blocking. After each Decode sync, it checks `prefill_exe_done.query()` (across TP ranks, `tp_cpu_group.allreduce(flags, SUM)` ensures all ranks finish before `merge_batch()`). If not done, the loop immediately launches the next Decode step.
3. **Per-partition Decode CUDA Graphs and Contention Guard**:
   - `decode_cuda_graph_runner.py:1339` captures a Decode CUDA Graph per Green Context partition at startup (6 partitions add **6.2%** memory in the paper).
   - Open-source `multiplexing_mixin.py:49` selects partitions linearly by `decode_bs`; the full paper adds an offline solo predictor and a 5D empirical Contention Guard (reporting up to ~20% slowdown on dense A100/H100 Llama).

## 5.3 Five Constraints in the Open-Source Code

Checking `srt/arg_groups/validation_hook.py:265-290`, `pd_disaggregation_hook.py:211`, and `srt/multiplex/pdmux_context.py:55`:
1. Incompatible with Chunked Prefill (`chunked_prefill_size == -1`);
2. Incompatible with multi-GPU P/D disaggregation (`disaggregation_mode == "null"`);
3. Incompatible with Overlap Schedule (`disable_overlap_schedule` required);
4. Incompatible with pipeline parallelism (`pp_size > 1`) and speculative decoding / MTP, plus a PyTorch >= 2.7 CUDA Graph warning;
5. `get_arch_constraints()` only covers SM 6 to 9 and raises `ValueError` on Blackwell (`sm_100` / `sm_103`) unless patched or bypassed via `manual_divisions`.

## 5.4 Single-Process PD-Multiplexing vs Dual-Process MPS with a Shared KV Pool

A common question here is whether single-process PD-Multiplexing gets its unified zero-copy KV pool by heavily rewriting the KV cache manager, and whether dual-process MPS on one GPU can also share one KV pool with zero copies.

Single-process PD-Multiplexing gets its unified KV pool for free and pays its engineering cost in the execution engine and scheduler loop. Dual-process MPS on one GPU can also share a single physical KV pool with zero HBM copies, shifting the complexity into cross-process KV metadata coordination instead.

### Why Single-Process Gets Zero-Copy KV for Free (and Where Its Changes Actually Live)

A single-process inference server already has one CUDA virtual address space, one KV cache manager, and one prefix tree. Handing a finished prefill request over to decode is just passing block IDs and updating reference counts in memory; the KV cache layer barely changes.

Its real engineering work sits in execution and scheduling:
- Managing multiple Green Context SM partitions;
- Splitting model `forward()` into layer-wise `forward_split_prefill([start, end))` with intermediate `hidden_states` stashed between chunks;
- Capturing a Decode CUDA Graph per partition and binding every internal auxiliary stream to that partition;
- Rewriting the main loop to interleave `running_batch` and an in-flight `split_prefill_batch` via `record_event()`, `query()`, and TP CPU `allreduce`. The five feature exclusions in Section 5.3 (MTP, overlap schedule, PP, chunked prefill) come from this execution-loop rewrite.

### How Dual-Process MPS Can Share One Zero-Copy KV Pool: Simple Data Plane, Hard Control Plane

Although two MPS processes on one GPU have isolated virtual address spaces, mapping the same physical HBM pages into both is well supported. The work splits into data plane and control plane:

1. **Data plane (shared physical HBM + GPU-side ordering)**:
   - Allocate the physical KV pool via **CUDA VMM** (`cuMemCreate` -> `cuMemExportToShareableHandle(POSIX_FILE_DESCRIPTOR)` -> send fd over Unix socket via `SCM_RIGHTS` -> `cuMemImportFromShareableHandle` -> `cuMemMap`, mapped `PROT_READ | PROT_WRITE` on both sides), or via `cudaIpcGetMemHandle` / `cuMemPoolExportToShareableHandle`.
   - Once Prefill finishes writing a request's KV blocks, it copies zero bytes. It records a **CUDA IPC Event** (`cudaEventCreateWithFlags(..., cudaEventInterprocess | cudaEventDisableTiming)` + `cudaIpcGetEventHandle` / `cudaIpcOpenEventHandle`) on the Prefill stream and sends `(block_ids, ipc_event_handle)` to Decode.
   - Decode calls `cudaStreamWaitEvent(decode_stream, ipc_event, 0)` on its decode stream and inserts those `block_ids` directly into its block table. Read-after-write (RAW) ordering happens entirely on the GPU without host synchronization or an HBM copy.
   - Practical note: `cudaEventInterprocess` handles have per-process limits and creation cost, so production code reuses a pre-allocated ring of IPC events (or uses device-visible atomic completion flags synchronized via `cuStreamWaitValue32`) rather than allocating a fresh IPC event per request.
2. **Control plane (where complexity moves)**:
   - **Concurrent block allocation**: both processes allocate blocks from the same physical pool (Prefill for prompts, Decode as outputs grow). Preventing double allocation requires moving the free list into POSIX shared memory (`shm` + locks/atomics) or a coordinator process, or sharding allocation ranges with cross-process ownership transfer.
   - **Cross-process refcounts and eviction safety**: a prefix-cached block written by Prefill may still be read by Decode when Prefill's LRU evictor considers reclaiming it. Reference counts and eviction pins must be visible across processes so Prefill never overwrites live Decode blocks.
   - **Unified prefix tree**: separate per-process prefix trees fragment cache hits or go stale; sharing one prefix cache requires cross-process metadata updates.
   - **Crash and orphan recovery**: if either MPS process crashes or restarts, blocks pinned by the dead PID stay leaked until reclaimed via lease timeouts or PID liveness checks.

### Side-by-Side Architectural Comparison

| Dimension | Single-Process PD-Multiplexing (Green Context) | Dual-Process MPS + Shared KV Pool |
| --- | --- | --- |
| KV data plane | Direct access in one address space, zero copy | VMM / CUDA IPC shared physical pages + IPC Event sync, also zero copy |
| KV control plane (allocator, refcount, prefix tree, crash recovery) | Native in-process objects, almost unchanged | Requires cross-process metadata protocol (`shm` / coordinator + orphan reclamation) |
| Model `forward()` and layer splitting | Must implement `forward_split_prefill` and activation stashing | Unchanged standard full-model forward in each process |
| CUDA Graph, MTP, Overlap Schedule | Must capture per-partition graphs and bind auxiliary streams; currently incompatible with MTP and Overlap | Each process keeps native CUDA Graphs, MTP, and Overlap Schedule |
| SM isolation | Hard physical SM split (disjoint) | Plain MPS is a non-exclusive cap; hard isolation requires adding complementary cross-process Green Contexts |
| Dynamic SM rebalancing | Microseconds (stream sync to switch pre-built partitions) | Plain MPS requires client restart to change caps |
| CPU scheduling parallelism | Single-threaded loop (avoids Python GIL, bounded by layer-chunk launch granularity) | Two independent OS processes with native multi-core CPU overlap |
| HBM / L2 / 1400 W power and weight reads | Shared HBM / L2 / power; Prefill and Decode run separately so weights are still read twice | Same shared HBM / L2 / power; VMM weight sharing saves capacity, not HBM reads |

### What Zero-Copy Shared KV Changes (and What It Does Not)

Upgrading dual-process MPS from separate copied KV pools to a shared zero-copy KV pool:
- **Changes**: eliminates static Prefill/Decode pool-size mismatches (no more admission retries on one full pool while the other sits half-empty), saves tens to hundreds of GiB of HBM capacity, removes handoff queueing and copy latency from TTFT, and unifies the prefix cache.
- **Does not change**: as Section 7.1 notes, intra-GPU KV copy traffic is only a fraction of a percent (<0.2%) of Blackwell HBM bandwidth, so zero-copy does not lift peak total throughput. Both processes still stream weights separately from HBM, still contend for the same HBM controllers, L2, and 1400 W power wall, and still schedule independently.

Both designs trade complexity across different layers: single-process PD-Multiplexing keeps native in-process KV management and microsecond SM rebalancing while rewriting model execution and the scheduler loop; dual-process MPS with a shared KV pool keeps standard execution, MTP, and overlap scheduling while building a cross-process KV metadata protocol and accepting static SM limits.

---

# 6. Synthetic MoE Reproduction on B300

To test these mechanics on Blackwell Ultra with sparse MoE weights, I built a standalone single-threaded event-loop benchmark:

- **Synthetic MoE layers**: 8 layers, 256 experts/layer, `[256, 2048, 512]` bf16 weights = **512 MiB/layer** (4 GiB total, shared across all strategies). Uniform top-8 routing gives each expert `N_tok / 32` rows via `torch.bmm`; Prefill adds a `[N_tok, 2048] x [2048, 12288]` GEMM per layer modeling attention compute. All 576 output tensors passed bitwise verification.
- **Solo calibration** (Decode batch size `B = 256` tokens):
  - `decode` (`B = 256`, 8 layers in one CUDA Graph): **0.628 ms** P50 (78.5 us/layer), streaming weights at **6.84 TB/s** (891 W, 2070 MHz, HBM-bound).
  - `prefill` (8192 tokens/layer): **3.08 M tok/s** solo (0.6% spread across 3 runs, 1379 W, 1957 MHz, hitting `0x4` power cap).
- **Four strategies**: `fused` (chunked prefill, `chunk in {256, 512, 1024, 2048, 4096, 8192}` tokens), `streams` (two plain streams, equivalent to MPS 100/100), `priority` (Decode stream priority `-3`), and `green` (Green Context giving Decode `16` to `104` SMs, remaining SMs running layer-wise Prefill with 2 layers in flight and `query()` polling).

## 6.1 Tight-SLO Prefill Throughput (2.2x to 3.7x)

![Blackwell Ultra Synthetic MoE Reproduction: Tight-SLO Frontier and HBM/L2 Contention](/assets/img/posts/single-gpu-pdmux/en/fig6-pdmux-frontier-contention.png)
_Figure 6: Synthetic MoE reproduction on B300 (B=256). Left: Decode step P90 vs Prefill throughput frontier across four strategies. Right: no-contention solo sum vs measured concurrent total throughput showing HBM/L2 contention._

At Decode batch size `B = 256` (solo Decode P90 = **0.631 ms**; `B = 64, 128, 512` show the same ranking), maximum Prefill throughput (**M tok/s**) under each Decode P90 ceiling:

| Decode Step P90 Ceiling (Proxy TBT SLO) | `fused` (Chunked Prefill) | `streams` (Plain) | `priority` (High-Prio Decode) | `green` (PD-Multiplexing) | `green` / `fused` |
| --- | ---: | ---: | ---: | ---: | ---: |
| <= 1.25x (0.79 ms) | 0.32 (chunk 256) | misses | misses | **0.70** (Decode 104 SM) | **2.20x** |
| <= 1.50x (0.95 ms) | 0.59 (chunk 512) | misses | 1.08 | **1.49** (Decode 64 SM) | **2.53x** |
| <= 2.00x (1.26 ms) | 1.64 (chunk 2048) | misses | 1.08 | **1.89** (Decode 48 SM) | **1.15x** |
| <= 3.00x (1.89 ms) | 2.34 (chunk 4096) | 2.16 | 1.08 | **2.49** (Decode 24 SM) | **1.06x** |

At `B = 512` and `<= 1.25x`, the `Decode 80 SM` partition reaches 1.156 M tok/s vs `fused chunk 256` at 0.310 M tok/s (**3.73x**). At matched Prefill throughput, `green` reduces Decode step P90 by **8.6% to 23.2%** across `Decode 104 SM` down to `Decode 24 SM` (only shrinking to `Decode 16 SM` regresses by +6.2% because 16 SMs cannot issue enough memory requests to saturate HBM).

Decode is HBM-bound, so **64 to 80 SMs already achieve 94% to 100% of full-GPU Decode speed**. Meanwhile, every extra 1K prefill tokens in a `fused` step adds ~**0.24 ms** linearly to Decode latency (from 0.755 ms at chunk 256 to 2.678 ms at chunk 8192). Plain streams push Decode to 1.855 ms (2.9x), and stream priority holds Prefill at 35% of solo (1.08 M tok/s).

## 6.2 HBM/L2 Contention and Peak Throughput Conservation

Full partition breakdown behind Figure 6 right (Decode batch size `B = 256`, throughputs normalized to full-GPU solo):

| Decode / Prefill SMs | Solo Decode Norm. Tput | Solo Prefill Norm. Tput | **No-Contention Sum** | **Measured Concurrent Total (Decode + Prefill)** | Concurrent Decode Slowdown vs Own-Partition Solo | Power / SM Clock |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 104 / 48 SMs | 1.00 | 0.42 | 1.42 | 0.81 + 0.23 = **1.04** | **+24.2%** | 1079 W / 2070 MHz |
| 80 / 72 SMs | 1.00 | 0.61 | 1.61 | 0.76 + 0.38 = **1.14** | **+26.2%** | Unthrottled |
| 64 / 88 SMs | 0.94 | 0.72 | 1.67 | 0.69 + 0.48 = **1.17** | **+43.8%** | 1105 W / 2070 MHz |
| **48 / 104 SMs** | **0.87** | **0.82** | **1.69** | **0.59 + 0.61 = 1.21** | **+49.1%** | **1382 W / 2017 MHz (`0x4`)** |
| 32 / 120 SMs | 0.72 | 0.88 | 1.60 | 0.47 + 0.73 = **1.20** | **+53.9%** | 1380 W / 1957 MHz (`0x4`) |
| 24 / 128 SMs | 0.59 | 0.92 | 1.52 | 0.38 + 0.81 = **1.19** | **+55.3%** | 1380 W (`0x4`) |
| 16 / 136 SMs | 0.41 | 0.96 | 1.37 | 0.27 + 0.88 = **1.16** | **+54.1%** | 1380 W / 1890 MHz (`0x4`) |
| Reference: `fused chunk 8192` | n/a | n/a | n/a | 0.24 + 0.97 = **1.22** | n/a | **1377 W / 1942 MHz (`0x4`)** |

Two points from the table:
1. **Shared HBM/L2 contention is much larger than ~20%**: on `48 / 104 SMs`, solo rates sum to **1.69**, yet concurrent execution yields **1.21**, slowing Decode by **49.1%** relative to its 48-SM solo speed (**+24% to +58%** across `B = 64..512`). MoE Prefill also reads 512 MiB of expert weights per layer from HBM, creating heavier memory-controller and L2 contention than dense Llama.
2. **Unconstrained peak throughput is conserved**: the best Green Context split (`48 / 104 SMs`, **1.21**) matches `fused chunk 8192` (**1.22**), and both hit the ~1380 W `0x4` power cap. Green Context lifts the tight-SLO upper-left frontier, not the unconstrained upper-right peak.

---

# 7. Behavior in Real MoE Serving

Applying these hardware limits to sparse MoE online serving (such as a ~35B-total / ~3B-active FP8 MoE model under long-context multi-turn traffic with MTP-3 speculative decoding and high prefix-cache reuse) aligns directly with the microbenchmarks.

## 7.1 Cross-Process Read-Only Weight Sharing via CUDA VMM

For dual-process single-GPU serving, **CUDA VMM** avoids duplicating tens of GiB of weights:

```python
# 1. Writer (Prefill proc): request physical device allocation exportable as a POSIX fd
prop = cu.CUmemAllocationProp()
prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
prop.location.id = device_id
prop.requestedHandleTypes = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

# 2. Align to cuMemGetAllocationGranularity; call cuMemCreate -> cuMemAddressReserve -> cuMemMap
# 3. Copy weights, verify layout hash, then downgrade access to PROT_READ via cuMemSetAccess
# 4. Export POSIX fd via cuMemExportToShareableHandle and send over Unix socket (SCM_RIGHTS)
# 5. Importer (Decode proc): cuMemImportFromShareableHandle -> cuMemMap -> PROT_READ; free private copy
```

Combined with shared host offload tables and KV page borrowing, this frees tens to hundreds of GiB of HBM. Freed capacity does not raise saturated throughput:
- Once compute and HBM are saturated, enlarging the Prefill KV pool by 40% or scaling KV transfer workers from 1 to 4 drops KV-pool admission retries from >30% to <0.5% and grows per-step prefill batches by >20%, while total throughput moves by **<1%**: large prefill steps already sit on the flat compute/power roofline, so fewer larger steps take proportionally longer each.
- Counting both read and write bytes, intra-GPU KV copy traffic uses only a fraction of a percent of Blackwell HBM bandwidth.

## 7.2 Low-to-Mid Concurrency vs High-Throughput Saturation

- **Low-to-mid concurrency (~15 to 20 active decode sequences)**: under aggregated serving, pure decode steps take a few milliseconds, while periodic large chunked-prefill steps take 60 to 70 ms and raise **P90 ITL**. Switching to single-GPU MPS P/D (e.g. Prefill 50% / Decode 100%) keeps each Decode step near ~60 rows (with MTP-3), inside the small-decode overlap zone, raising P90 decode interactivity (`1000 / P90 ITL`) by **~18% to 27%** at flat total throughput. The cost is **~3x to 4x** longer prefill time per 1K tokens and P90 TTFT. Long outputs (>= 1024 tokens) usually finish earlier; short outputs (<= 256 tokens) usually finish later.
- **High-throughput saturation (>100 active decode sequences)**: with MTP-3, each Decode step carries **400 to 600 rows**, falling inside the zero-overlap `D256` to `D1024` regime (normalized total throughput 0.91 to 1.06). Aggregated serving with 8K to 16K chunks already sits at the upper-right saturation peak with unified scheduling and fused weight reuse. Here single-GPU MPS at best ties aggregated throughput while increasing TTFT queues, and fixing a 100+-sequence Decode CUDA Graph inside an ~80-SM Green Context partition **reduces total throughput by ~8% to 10%** due to SM constriction plus 24% to 58% HBM/L2 contention.

## 7.3 Pipeline Coupling Between Prefill and Decode Caps

In a Prefill -> Decode pipeline, capping Decode behaves differently depending on Prefill's cap:
- **When Prefill is capped at 50%**: raising Decode from 50% to 100% lets Decode starve Prefill, inflating TTFT queues and shrinking effective Decode batch size by nearly 40%, which **cuts total throughput by >6%**. Capping Decode back to 50% keeps Decode from starving Prefill.
- **When Prefill is uncapped (100%)**: capping Decode to 70% repeats the Section 3 `100/30` issue and gives the lowest total throughput; ~85% reduces TTFT by >60% while keeping high throughput, at >20% lower Decode interactivity.

## 7.4 Two GPUs: Dedicated 1P1D vs Two Same-GPU MPS Pairs

With two GPUs, dedicated 1P1D (one Prefill GPU, one Decode GPU) beats running a same-GPU MPS pair on each card: **dual same-GPU MPS produces 9% to 18% lower throughput per GPU and about half the decode interactivity**. Three effects add up: splitting traffic across two Prefill processes fragments the prefix cache (10% to 16% more uncached prefill per request), each Prefill process sees smaller batches, and co-location stretches prefill cost per 1K tokens from ~13 ms on a dedicated GPU to ~24 to 27 ms.

---

# 8. Decision Guide, Checklist, and Open Questions

## 8.1 Deployment Selection

| Hardware and Goal | Recommended Setup | Rationale and Trade-Off |
| --- | --- | --- |
| 1 GPU, maximum total throughput | Aggregated serving (large Chunked Prefill, 8K to 16K) | Peak throughput is conserved; keeps one scheduler and fused weight reuse |
| >= 2 GPUs, high throughput and interactivity | Multi-GPU P/D disaggregation (e.g. 1P1D) | Zero co-location interference, role specialization, unified prefix cache |
| 1 GPU, low-to-mid concurrency, low ITL / long outputs | Single-GPU MPS P/D (e.g. Prefill 50% / Decode 100%) | Small decode batches overlap; ~18% to 27% better P90 decode rate; 3x to 4x higher TTFT |
| 1 GPU, low TTFT or short answers | Aggregated serving | Co-located splitting slows prefill 3x to 4x and adds TTFT queueing |
| 1 GPU, strict TBT SLO (Goodput) | Single-process Green Context PD-Multiplexing (or MPS 50/100 interim) | 2.2x to 3.7x higher prefill throughput under tight SLOs, unified KV pool; needs SM10x, MTP, and cluster-kernel fixes |
| Tuning single-GPU MPS caps | Cap Prefill or adjust priority to protect Decode; cap Decode only to avoid starving Prefill | Capping Decode alone does not reserve SMs |

## 8.2 Engineering Checklist

1. **Prevent silent fallback to non-MPS time-slicing**: unset `CUDA_VISIBLE_DEVICES` for the daemon, match container MPS binaries to the host driver, keep `CUDA_MPS_PIPE_DIRECTORY` under 107 bytes, and check `get_client_list` PIDs after startup.
2. **Do not treat `ACTIVE_THREAD_PERCENTAGE` as a reservation**: `100/30` increases 30 ms paired-task Decode slowdown from 2.04x to 2.85x.
3. **Keep the benchmark denominator fixed**: normalize against full-GPU solo without MPS, never against partitioned solo sums.
4. **Do not test cross-process SM isolation with `%smid`**: use the 128 KiB dynamic shared-memory (`active == 1`) + `%globaltimer` sweep-line probe with an overlapping control.
5. **Capturing CUDA Graphs in Green Context**: keep raw `CUgreenCtx` handles alive, bind all forked auxiliary streams, handle Blackwell `sm_10x` alignment, and audit Cooperative Launch and large-cluster kernels (`cudaErrorInvalidClusterSize`).
6. **Budget for HBM/L2 contention**: Green Context does not isolate L2, HBM bandwidth, or power; expect 24% to 58% concurrent Decode slowdown on MoE workloads.

## 8.3 Four Open Questions

1. Collect kernel-level `nsys` wave traces to confirm exact cuBLAS grid sizes and tail-wave behavior under uncapped `100/100`.
2. Measure Green Context HBM/L2 contention with real Grouped GEMM and paged sparse attention, which add irregular KV gathers absent from synthetic `torch.bmm`.
3. Combine single-process PD-Multiplexing with MTP speculative decoding and overlap scheduling in production engines.
4. Measure pure single-client MPS overhead (`no MPS` / `single-client MPS 100%` / `no MPS`) in a full serving engine at batch=1.

---

# 9. References

- NVIDIA CUDA MPS Documentation: [When to Use MPS](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html) · [Appendix: Environment Variables](https://docs.nvidia.com/deploy/mps/latest/appendix-environment-variables.html)
- CUDA Driver API Reference (Green Context and Virtual Memory Management): [CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/index.html)
- MuxWise (ASPLOS '26): *Towards High-Goodput LLM Serving with Prefill-decode Multiplexing*, [arXiv:2504.14489](https://arxiv.org/abs/2504.14489)
- SGLang PD-Multiplexing Blog and Source: [LMSYS Blog (2025-09-28)](https://www.lmsys.org/blog/2025-09-28-pdmux/) · [sgl-project/sglang#10813](https://github.com/sgl-project/sglang/issues/10813) · `python/sglang/srt/multiplex/{pdmux_context,multiplexing_mixin}.py`
- Bullet (MPS-based spatial-temporal orchestration): *Bullet: Boosting GPU Utilization for LLM Serving via Dynamic Spatial-Temporal Orchestration*, [arXiv:2504.19516](https://arxiv.org/abs/2504.19516)
- Chunked Prefill and Multi-GPU P/D Disaggregation: Sarathi-Serve ([arXiv:2403.02310](https://arxiv.org/abs/2403.02310)), Splitwise ([arXiv:2311.18677](https://arxiv.org/abs/2311.18677)), DistServe ([arXiv:2401.09670](https://arxiv.org/abs/2401.09670))

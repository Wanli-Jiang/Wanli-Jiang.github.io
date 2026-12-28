---
title: "PDL Explained: Overlapping Adjacent GPU Kernels (Mechanics, Usage, Framework Practices, and Pitfalls)"
date: 2026-11-03
categories: [LLM, optimization]
tags: [PDL, CUDA, Hopper, Blackwell, B300, CUDA-Graph, kernel, pytorch, triton, cute-dsl, tensorrt-llm, flashinfer, vllm, sglang, cutlass, cccl, llama.cpp, xla]
description: "Written for inference framework developers new to Programmatic Dependent Launch (PDL). Starting from inter-kernel gaps during decode, this guide explains exact PDL semantics, benchmarks each feature on an NVIDIA B300 (trigger placement, wait semantics, chains, cross-stream events, the three CUDA Graph ports, and resource limits), provides runnable examples and data for CUDA C++, PyTorch, Triton, and CuTe DSL, walks through official CUDA documentation, CuTe DSL tutorials, and CUTLASS patterns, surveys over twenty inference frameworks and libraries, and distills real bugs into practical rules and a checklist."
mermaid: true
---

This post is written for LLM inference framework and GPU kernel developers, especially anyone encountering PDL for the first time. By the end, you should be able to answer five questions:

1. What problem PDL solves, and roughly how much speedup to expect;
2. What the "wait" and "trigger" calls actually guarantee, and what they do not;
3. How to add PDL to a kernel correctly, and how to confirm it is actually active;
4. How to write PDL kernels in CUDA C++, PyTorch, Triton, and CuTe DSL, and what pitfalls each has;
5. How major frameworks and compute libraries use PDL, and what bugs they have run into.

**Sources and Versions**

| Source | Version |
| --- | --- |
| Official CUDA documentation | CUDA 13.4 Programming Guide, PTX ISA 9.4 |
| CUTLASS | `main`, 4.8.1 (`e13f5cd4`, 2026-10-28) |
| TensorRT-LLM | `73ee6b0b19` (2026-08-31) |
| vLLM / SGLang / PyTorch | `8e92248f79` / `8bb776dc48` / `66bec7c1d3b` (2026-08-30 to 31) |
| llama.cpp / TokenSpeed | `458681e1d` / `1271aad8` (2026-08-31) |
| FlashInfer | 0.6.18 (pip package), some parts from GitHub `main` |
| CCCL, XLA, DeepGEMM, etc. | GitHub `main`, 2026-10 to 11 |
| Benchmark software environment | NGC container `nvcr.io/nvidia/pytorch:26.10-py3`: CUDA 13.4, PyTorch 2.15 preview (`2.15.0a0+875d815502`), Triton 3.8.0, CUTLASS DSL (`nvidia-cutlass-dsl`) 4.8.0 |

**Scope of Measurements**:

- **Hardware benchmarks** were run on a single **NVIDIA B300** (Blackwell Ultra, compute capability 10.3), using software entirely from the public NGC container listed above. All numbers in Sections 4 and 5 were measured on this machine, and the core code is included so you can reproduce them directly.
- Compilation behavior and older-GPU behavior were verified on an RTX 3090 Ti (`sm_86`).
- All other performance numbers come from the cited PRs or official blogs rather than my own runs.
- My measurements come from small, intentionally constructed kernels meant to isolate each feature clearly. Real-model speedups should always be judged by end-to-end tests.

---

# 0. Summary First

If you only have five minutes, this section is enough.

1. **PDL targets the gap between two adjacent short kernels**: GPU-side launch latency, the tail of the previous kernel, and the prologue setup of the next kernel. It helps decode and small batches, and does almost nothing for large kernels like prefill.
2. **It requires three pieces working together**: a launch attribute on the next kernel; a "wait" call inside the next kernel; and an optional "trigger" call inside the previous kernel.
3. **"Wait" waits for the previous kernel to finish completely and flush its writes to global memory**, not for it to emit the trigger signal. Verified on B300: when the previous kernel triggers immediately and only writes its output 20 μs later, reading after wait succeeds every time, while reading before wait reads stale values 100% of the time.
4. **"Trigger" only controls when the next kernel can begin scheduling**; it provides no memory visibility guarantee on its own. One thread per block calling trigger is enough to trigger that block, but **every** block (including blocks not yet scheduled onto an SM) must trigger before the next kernel can launch.
5. **Before wait, only do work independent of the previous kernel's outputs.** Reading the previous kernel's output before wait is the single most common PDL bug across frameworks.
6. **Every kernel launched with PDL must call wait**, even if it does not read the previous kernel's outputs. Otherwise, in a chain A → B → C, C can start while A is still running; if C touches A's data before its own wait, it reads stale values (100% reproducible on B300, and the exact failure mode of PyTorch #199166).
7. **Compilers reorder code.** `__restrict__`, `__ldg`, inline assembly without a memory clobber, and Triton software pipelining can all change the order of loads relative to wait compared to the source code. Verify with disassembly. In Triton, place wait before the loop rather than inside it.
8. **Speedup pattern: each kernel boundary saves a roughly fixed amount of time.** Measured on B300 with CUDA Graphs, each boundary saves about 0.3 μs: 1 μs kernels run 20% to 30% faster, while 100 μs kernels gain less than 1%. In public benchmarks, end-to-end decode usually improves by 1% to 5%.
9. **PDL works best with CUDA Graphs.** Without CUDA Graphs, small kernels are bottlenecked by CPU launch rate, so PDL delivers almost no gain. Inserting a non-PDL kernel or a memset in the middle breaks overlap at that boundary.
10. **Doing more work before wait is not always better.** Measured on B300: prefetching an entire layer's weights into L2 before wait speeds up small GEMV layers by 31%, but slows down large layers by 16% to 28%. Cap prefetch volume and tune trigger timing with measurements.
11. **Cross-stream "programmatic events" and CUDA Graph "launch completion ports" extend the same mechanism**, but their semantics differ sharply: some are visible to wait and some are not (Sections 4.6 and 4.7). Check the exact rules before using them.
12. **Enable by default, but keep a kill switch and size thresholds**, and add dedicated "late-write" tests in CI to catch reads placed before wait.

---

# 1. What Problem Does PDL Solve

## 1.1 Decode Phase: Many Very Short Kernels

During decode, each step generates only one token per request. At small batch sizes, each kernel runs for just a few to a few tens of microseconds. A single decoder layer typically runs over a dozen kernels in sequence: RMSNorm, QKV projection, RoPE, attention, output projection, AllReduce, MoE routing, expert GEMMs, and so on. For a model with dozens of layers, one decode step runs hundreds to thousands of kernels.

Between every pair of adjacent kernels, three kinds of time are wasted:

1. **Launch gap.** On the same stream, the GPU waits by default until the previous kernel finishes completely (all blocks exit and writes become visible to subsequent work) before starting the next kernel. That adds a fixed gap.
2. **The tail of the previous kernel.** A kernel's thread blocks are dispatched to SMs in waves. The final wave rarely fills every SM, leaving the remaining SMs idle.
3. **The prologue of the next kernel.** Every kernel starts with setup work that does not depend on the previous kernel's outputs: computing indices, initializing shared memory and barriers, prefetching TMA descriptors, loading model weights, and similar tasks. All of this could start earlier.

NVIDIA's [Llama 4 Maverick blog post](https://developer.nvidia.com/blog/blackwell-breaks-the-1000-tps-user-barrier-with-metas-llama-4-maverick/) describes the first two points as tiny gaps between consecutive kernels where the GPU sits idle, and the tail of the first kernel where only a subset of SMs are still running remaining blocks while the rest sit empty.

For a 3 μs kernel, a 1 μs fixed overhead is a third of runtime; for a 300 μs prefill GEMM, that overhead is negligible. That is why PDL is primarily a decode optimization.

## 1.2 An Analogy: The Relay Handoff Zone

Think of two adjacent kernels as two legs of a relay race:

- **Default rule**: the next runner must wait until the previous runner crosses the line and hands over the baton before starting to warm up and accelerate from the starting line.
- **With PDL**: when the previous runner is approaching (**trigger**), the next runner can enter the handoff zone early and get up to speed (**prologue work**), but still cannot start sprinting with the baton (**reading the previous kernel's output**) until actually receiving it (**wait** returns).

You cannot grab the baton while warming up: you cannot read the previous kernel's output before wait. This is the most important rule in the entire post.

## 1.3 Timeline

```
time ─────────────────────────────────────────────────────────────►

Without PDL
  A  [##########################~~~~]
                                     | A done, memory flushed
  B                                   ..[pppp][##################]
                                     gap prologue   main

With PDL
  A  [##########################~~~~]
                      | every block of A has triggered
  B                    [pppp].......[##################]
                     prologue  wait      main
                                    | wait returns: A done, memory flushed
```

- `#`: main body of the kernel; `~`: tail (only a few SMs still busy); `p`: prologue work; `..`: gap or wait.
- With PDL, B's prologue overlaps with A's tail, and the launch gap is hidden inside A's execution time.
- B's main body still starts only after A has completely finished. **PDL does not change data dependencies; it only pulls forward the parts that do not depend on A's data.**

CUTLASS's official CuTe DSL tutorial ([`programmatic_dependent_launch.py`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/dsl_tutorials/programmatic_dependent_launch.py)) draws the same idea in three phases: P0 prologue, P1 main compute, P2 epilogue.

```
      # P0: Prologue, P1: Main compute, P2: Epilogue

         P0    P1    P2
  K1: |=====|+++++|-----|

                  <-----> K2 can start early
                         (K1's P2 overlaps with K2's P0)

                     P0        P1    P2
  K2:             |=====|   |+++++|-----|
                          ^
                          |
                          wait for K1 to complete
```

The tutorial also makes an important point: overlap works best when the prologue and epilogue are bounded by different resources (for example, one memory-bandwidth-bound and the other compute-bound).

## 1.4 Relationship with CUDA Graphs and Kernel Fusion

| Technique | What It Solves | Relationship to PDL |
| --- | --- | --- |
| CUDA Graphs | **CPU-side** launch overhead: batches hundreds of kernel launches into one submission | Complementary. Inside a graph, kernels still wait for the previous one to finish before starting the next; PDL reduces that GPU-side wait. Official documentation explicitly supports PDL inside graphs (Section 2.7). |
| Kernel fusion | Eliminates the kernel boundary altogether | Complementary. Fuse where possible; soften the remaining boundaries with PDL. NVIDIA's Llama 4 blog lists fusion and PDL as two separate optimizations. |
| Multi-stream concurrency | Runs two **independent** kernels at the same time | Different problem. PDL handles **dependent** adjacent kernels. |

llama.cpp's PR adding PDL ([PR #22522](https://github.com/ggml-org/llama.cpp/pull/22522)) sums up the interaction with CUDA Graphs plainly: the gains stack (`PDL + CG > CG > PDL`).

## 1.5 How Much Faster Is It: Public Data

| Source | Scenario | Result |
| --- | --- | --- |
| **B300 measurements in this post** (Sections 4 and 5) | Chains of small kernels under CUDA Graphs | Saves ~0.3 μs per kernel boundary; ~27% faster on 1 μs kernels; 8% to 11% faster on a small PyTorch Inductor decode module |
| [TRT-LLM tech blog 1](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog01_Pushing_Latency_Boundaries_Optimizing_DeepSeek-R1_Performance_on_NVIDIA_B200_GPUs.md) | DeepSeek-R1, 8×B200, concurrency 1 | Enabling PDL alone: 168 → 173 tokens/s/user (+3.0%) |
| [vLLM #64494](https://github.com/vllm-project/vllm/pull/64494) | Qwen3.8-27B-NVFP4, B300 | Concurrency 1 per-token latency 5.424 → 5.169 ms (−4.7%); within noise at concurrency 64 |
| [vLLM #59737](https://github.com/vllm-project/vllm/pull/59737) | MiniMax-M3 routing → gating pair, GB200 | This pair: 5.330 → 4.844 μs (−9.1%); end-to-end per-token latency only −0.6% to −1.2% |
| [FlashInfer #8032](https://github.com/flashinfer-ai/flashinfer/pull/8032) | `mm_bf16`, GB300 | Very small GEMM: 1.70 → 1.19 μs; 53 μs GEMM: only 0.9% faster |
| [llama.cpp #22522](https://github.com/ggml-org/llama.cpp/pull/22522) | RTX PRO 6000 | Generation: 1.03x to 1.22x; prefill: ~1.0x |
| CCCL [#3114](https://github.com/NVIDIA/cccl/pull/3114) / [#6639](https://github.com/NVIDIA/cccl/pull/6639) | 2^16 elements | Merge sort −16% (H200), scan −19.5% (B200); ~0% at 2^28 elements |
| [XLA #38544](https://github.com/openxla/xla/pull/38544) | `gemma3_1b` | B200 1.33x, H100 1.08x; most other models 1.00x to 1.01x |
| [LMDeploy #4861](https://github.com/InternLM/lmdeploy/pull/4861) | split-K paged attention, H200, CUDA Graph | Batch 1: −4.8%; batch 32: −0.4% |
| CuTe DSL tutorial `fp16_gemm_6.py` | Dequant → GEMM, `--mnk 256,8192,128` | Comment notes: "up to 1.16x" |

A few notes on these numbers:

- **The pattern is clear: shorter kernels benefit more.** FlashInfer and CCCL show this best: the exact same change speeds up small problems by 15% to 40% and barely moves large ones.
- **Single-kernel speedups get diluted end to end.** In vLLM #59737, a 9% speedup on one pair of kernels translated to roughly 1% end to end.
- **Official NVIDIA blogs do not isolate PDL alone.** The "4x" in the Llama 4 blog and "up to 2.8x" in the MoE blog combine PDL with many other optimizations and should not be credited to PDL alone.
- Most rows above come from PR authors' own measurements rather than a single unified reproduction.

---

# 2. PDL Mechanics and Exact Semantics

## 2.1 Three Components

| Role | Where It Lives | CUDA C++ | PTX Instruction | `sm_90` / `sm_100` SASS |
| --- | --- | --- | --- | --- |
| Launch attribute | Host code, **on the next (secondary) kernel's launch** | `cudaLaunchKernelEx` + `cudaLaunchAttributeProgrammaticStreamSerialization` (field `programmaticStreamSerializationAllowed = 1`) | N/A | N/A |
| Wait | Inside the next kernel | `cudaGridDependencySynchronize()` | `griddepcontrol.wait` | `ACQBULK` |
| Trigger | Inside the previous kernel (optional) | `cudaTriggerProgrammaticLaunchCompletion()` | `griddepcontrol.launch_dependents` | `PREEXIT` |

The last column comes from compiling locally and inspecting the binary with `cuobjdump -sass` (Section 3).

One point beginners often get backwards: **the launch attribute goes on the next (secondary) kernel**. It tells the driver, "allow me to partially overlap with the kernel ahead of me on the same stream."

## 2.2 Wait: Waiting for the Previous Kernel to Finish Completely

The comment in the CUDA Programming Guide ([PDL chapter](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)) sample code states:

> Will block until all primary kernels the secondary kernel is dependent on have completed and flushed results to global memory

PTX ISA is even stricter: `griddepcontrol.wait` waits until all prerequisite grids have completed and all their memory operations have completed and become visible to the current grid.

In plain terms: **when wait returns, the previous kernel has completely finished, and every byte it wrote (including data written after it triggered) is visible to you.**

## 2.3 Trigger: Only Controlling When the Next Kernel Can Start

From the Programming Guide:

> The CUDA driver can launch the secondary kernel when all primary thread blocks have launched and executed cudaTriggerProgrammaticLaunchCompletion. If the primary kernel doesn't execute the trigger, it implicitly occurs after all thread blocks in the primary kernel exit.

This means:

- **Every block in the previous kernel must execute trigger (or exit) before the next kernel can begin launching.** Having only a subset of blocks trigger is not enough.
- **Omitting trigger is completely valid.** It is equivalent to triggering when each block exits, which just leaves less room for overlap. DeepGEMM does exactly this: its kernels call wait, and never explicitly call trigger.
- Calling trigger multiple times in the same block has the same effect as calling it once. PTX specifies that repeated executions by threads in the same CTA have no additional effect beyond the first.

The CUDA headers state that trigger itself provides no memory visibility guarantee. **Trigger does not mean "my data is ready"; it only means "you may start setting up."**

I verified each of these points on B300 (Section 4.2): having only thread 0 in each block call trigger behaves identically to having all threads call it; if even half the blocks do not trigger, the next kernel waits until those blocks exit before starting.

> Advanced note: PTX ISA 9.4 adds a rule where placing a release fence before trigger establishes a synchronization relationship with the start of the next grid. This is a newer advanced pattern and is barely used by mainstream frameworks. Every rule in this post assumes "read only after wait," which is the safest convention.

## 2.4 No Implicit Wait: The Chain Problem

The Programming Guide is explicit: thread blocks of the secondary kernel may start executing before the primary kernel's data is visible, so you must always use `cudaGridDependencySynchronize` or another mechanism to guarantee data availability. In other words, **a kernel launched with PDL that does not call wait will not wait at all.**

This creates a subtle failure mode. Consider three adjacent kernels:

```
A (computes activations, triggers early)
  → B (launched with PDL, only zeroes another buffer, does not read A, so omits wait)
  → C (launched with PDL, reads A's output)
```

- Because B does not wait, B can finish while A is still running. As soon as B exits, it implicitly triggers, allowing C to launch.
- Therefore **C can start executing while A is still computing**.

I tested this exact scenario on B300 (Section 4.4):

- C started roughly 17 μs before A finished, confirming that C ran concurrently with A;
- When C read A's output **before its own wait**, it read stale values 100% of the time;
- When C read **after wait**, every value was correct, and wait returned only after A had finished. Putting three consecutive non-waiting kernels between A and C produced the exact same result.

That last point matches the PTX specification: `griddepcontrol.wait` waits on "all prerequisite grids in flight." Put more precisely, **what breaks is not C's wait itself, but the assumption that "by the time C starts, A must already be done."** If C does anything before wait that depends on A, it breaks.

PyTorch Inductor issue [#199166](https://github.com/pytorch/pytorch/issues/199166) failed for this exact reason. To increase overlap, Inductor only inserted wait before reads of buffers written by the **immediately preceding** kernel, placing reads of outputs from earlier kernels before wait. It assumed the preceding kernel had already waited on kernels before it. When an intermediate kernel that only zeroed memory had no wait, that assumption broke.

- The fixes were #199445 and #199812, merged into PyTorch `main` in October 2026.
- I ran the reproducer from the issue on B300 inside the NGC 26.10 PyTorch container (built from upstream 2026-09-09, without those two fixes): 18 out of 20 invocations produced wrong outputs (Section 5.2).
- Issue [#201585](https://github.com/pytorch/pytorch/issues/201585) (still open during this investigation) is a variant of the same bug where the middle kernel is skipped because its size is zero.

CUTLASS's [PDL documentation](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/dependent_kernel_launch.md) states this contract explicitly: every PDL-enabled CUTLASS kernel waits for the previous kernel's output to be flushed to memory and signals the next kernel to start. It also warns that when mixing CUTLASS kernels with other PDL kernels, the other kernels must follow the same convention.

**There are two rules:**

1. **Whenever a kernel is launched with PDL, it must call wait**, even if it does not read the previous kernel's outputs (call wait before exiting);
2. **Before wait, only read data that remains constant throughout inference.** Never assume a buffer is ready just because the immediately preceding kernel did not write to it.

## 2.5 A Common Misconception

Comments in several framework codebases describe wait as "returning as soon as the previous kernel calls trigger." In SGLang's `gemm_ar.cuh`, two comments in the very same file even contradict each other. Similarly, TRT-LLM #15729 and FlashInfer #3835 attributed their bugs to "triggering too early caused wait to return early."

That contradicts both the official documentation and the PTX specification: **wait always waits until the previous kernel finishes completely.** Triggering too early affects performance (the next kernel occupies SM resources early and contends with the previous kernel), but it never makes wait return early. When reading code or PR descriptions that make that claim, stay skeptical: the observed symptom may be real, but the root cause is usually a read happening somewhere before wait.

## 2.6 Hardware and Version Requirements

| Item | Requirement |
| --- | --- |
| Actual overlapped execution | Compute capability 9.0 or higher (Hopper, Blackwell). The docs state that these APIs require compute capability 9.0 or higher to provide overlapped execution. |
| `cudaLaunchKernelEx` + PDL launch attribute | CUDA 11.8 |
| Device-side `cudaGridDependencySynchronize()` / `cudaTriggerProgrammaticLaunchCompletion()` | CUDA 12.0 (CUDA 11.8 requires inline PTX) |
| PDL dependency edges in CUDA Graphs | CUDA 12.3 |
| PTX `griddepcontrol` | PTX ISA 7.8, `sm_90` or higher |
| Cross-stream programmatic events (`cudaLaunchAttributeProgrammaticEvent`) | Compute capability 9.0 or higher; the event must be created with `cudaEventDisableTiming` |
| Launch completion events (`cudaLaunchAttributeLaunchCompletionEvent`) | **Any compute capability** (not part of the dependency chain seen by wait; see Section 2.8) |

Version numbers were determined by comparing NVIDIA runtime headers across CUDA releases.

Also note that PDL overlap is opportunistic. The official docs warn that concurrent execution is not guaranteed and that relying on it is unsafe and can deadlock. Therefore, **never write logic where the previous kernel waits on the next kernel**, such as spinning on a flag written by the secondary kernel.

## 2.7 Inside CUDA Graphs

- **During stream capture, PDL relationships are automatically converted into programmatic dependency edges in the graph.** Official documentation describes this mapping, and I verified it on both RTX 3090 Ti and B300: the captured edge has type `cudaGraphDependencyTypeProgrammatic` and outgoing port `cudaGraphKernelNodePortProgrammatic`.
- **When building a graph manually**, specify the edge type and port with `cudaGraphEdgeData`. Official docs note that PDL is currently the only use for non-default edge data.
- **Programmatic edges can only connect two kernel nodes.** When the preceding node is a memset or memcpy, stream capture produces a regular default edge (verified locally).
- On B300, the same PDL pair runs slightly faster inside a CUDA Graph than directly on a stream: the secondary kernel's wait returns earlier (Section 4.7).
- Kernel nodes have three outgoing ports. Cross-stream programmatic events captured into a graph also become programmatic edges. Details are in the next section.

## 2.8 Complete Overview of PDL APIs

Most articles only cover "one launch attribute plus two device functions." In reality, CUDA exposes a wider set of PDL-related interfaces. I tested every one of them on B300:

| API | Where It Is Set | Behavior | Visible to Next Kernel's Wait? | B300 Measurement |
| --- | --- | --- | --- | --- |
| `cudaLaunchAttributeProgrammaticStreamSerialization` | **Next** kernel's launch | Allows overlap with the preceding kernel on the same stream | Yes | Section 4.2 |
| `cudaGridDependencySynchronize()` / `griddepcontrol.wait` | Inside kernel | Wait: prerequisite grids finish completely and writes are visible | N/A | Section 4.3 |
| `cudaTriggerProgrammaticLaunchCompletion()` / `griddepcontrol.launch_dependents` | Inside kernel | Trigger: only affects when the next kernel can start | N/A | Section 4.2 |
| `cudaLaunchAttributeProgrammaticEvent` (`triggerAtBlockStart` = 0 or 1) | **Previous** kernel's launch; another stream calls `cudaStreamWaitEvent` | Cross-stream PDL. At 0, fires once all blocks trigger (or exit); at 1, each block auto-triggers as soon as it starts executing | Yes | Direct on streams: no overlap; captured in CUDA Graph: overlaps (Section 4.6) |
| `cudaLaunchAttributeLaunchCompletionEvent` | Previous kernel's launch | Fires once all blocks have **begun executing**; works on older GPUs too | **No** | Next kernel's wait returns immediately; 100% stale reads (Section 4.6) |
| Graph edge: `Programmatic` port + `Programmatic` type | Manual graph construction | Equivalent to stream-based PDL | Yes | Section 4.7 |
| Graph edge: `LaunchCompletion` port + `Programmatic` type | Manual graph construction | Triggers once all blocks of the previous kernel start executing; **previous kernel does not need to call trigger** | Yes | Data correct, maximum overlap (Section 4.7) |
| Graph edge: `LaunchCompletion` port + `Default` type | Manual graph construction | Same launch timing, but launch order only | **No** | 100% stale reads (Section 4.7) |

A simple rule of thumb: **dependencies carrying the word "programmatic" are visible to the next kernel's wait; plain "launch completion" (as an event or a default-type edge) is not.** The CUDA header notes that launch completion events are nominally similar to programmatic events with `triggerAtBlockStart = 1`, except they are invisible to `cudaGridDependencySynchronize()` and work on GPUs below compute capability 9.0. CuTe DSL's official tutorial `launch_completion_and_programmatic_events.py` says the same thing.

---

# 3. Minimal Runnable Example

## 3.1 Code

Two kernels: the first computes `y = x * 2`, and the second computes `z = y + w`. Here `w` is a constant independent of the first kernel, so it can be loaded before wait.

```cpp
#include <cstdio>
#include <cuda_runtime.h>

// Previous kernel (primary): y = x * 2
__global__ void producer(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * 2.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Trigger: the next kernel may begin launching.
    // Note: this does NOT mean the write to y above is already visible to the next kernel.
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Next kernel (secondary): z = y + w
__global__ void consumer(const float* y, const float* w, float* z, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Prologue work: read only data independent of producer.
    float wi = (i < n) ? w[i] : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Wait: returns only after producer finishes completely and flushes global memory.
    cudaGridDependencySynchronize();
#endif
    // Reading producer's output must happen after wait.
    if (i < n) z[i] = y[i] + wi;
}

int main() {
    const int n = 1 << 20;
    float *x, *y, *w, *z;
    cudaMalloc(&x, n * sizeof(float)); cudaMalloc(&y, n * sizeof(float));
    cudaMalloc(&w, n * sizeof(float)); cudaMalloc(&z, n * sizeof(float));
    cudaStream_t s; cudaStreamCreate(&s);
    dim3 block(256), grid((n + 255) / 256);

    // Launch primary kernel normally
    producer<<<grid, block, 0, s>>>(x, y, n);

    // Launch secondary kernel with the PDL attribute
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = 0; cfg.stream = s;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, consumer, (const float*)y, (const float*)w, z, n);

    cudaStreamSynchronize(s);
    return 0;
}
```

Real frameworks wrap the launch setup in a helper. TensorRT-LLM uses `launchWithPdlWhenEnabled` (`cpp/tensorrt_llm/common/envUtils.h`), setting the attribute value to 0 or 1 based on an environment variable.

## 3.2 Compilation: Guarding Older Architectures

If you remove `#if __CUDA_ARCH__ >= 900` and compile for both `sm_86` and `sm_90`, `ptxas` fails immediately:

```
error : Instruction 'griddepcontrol' requires .target sm_90 or higher
```

**The device-side wait and trigger functions do not check the architecture themselves, so multi-architecture builds must guard them explicitly.** TensorRT-LLM hit a build failure on SM89 after enabling PDL by default and had to land a dedicated fix ([#16332](https://github.com/NVIDIA/TensorRT-LLM/pull/16332)).

## 3.3 How to Verify PDL Is Actually in the Kernel: Inspecting SASS

```bash
cuobjdump -sass -arch sm_90 pdl_demo | grep -E "Function|LDG|ACQBULK|PREEXIT|STG"
```

Local disassembly of `consumer`:

```
LDG.E R0, desc[UR4][R2.64]      // load w: before wait, overlaps with producer
ACQBULK                         // griddepcontrol.wait
...                             // load y, store z: after wait
```

`producer` contains `PREEXIT` (trigger). The same two instructions appear in `sm_100` and `sm_103` (B300) SASS, and this program runs and passes on B300.

This check is very useful in practice: **many "enabled PDL with zero effect" cases happen because wait and trigger were never compiled into the kernel at all** (for example, a missing CUTLASS compile macro; see Section 7.4). Checking that critical kernels contain `ACQBULK` in their SASS is an easy CI assertion.

## 3.4 What Happens on Older GPUs

Running the program above on an RTX 3090 Ti (`sm_86`): `cudaLaunchKernelEx` succeeds, the results are correct, and the two kernels execute in normal sequential order. **The attribute is silently ignored.**

Functionally it works, but there is a performance trap: during CUDA Graph capture, that PDL relationship is still recorded as a programmatic dependency edge (verified locally). vLLM [#65059](https://github.com/vllm-project/vllm/pull/65059) measured that on A100 this extra edge adds 0.6 to 1.1 μs per replay; gating the PDL attribute to SM90 and above sped up A100 decode by 6.5% to 13.6%. **Always check the GPU architecture on the host side instead of attaching the attribute unconditionally.**

---

# 4. Feature-by-Feature Benchmarks on B300

Everything up to here was what the documentation says. In this section, I test each PDL feature one by one on an NVIDIA B300. All programs are compiled with `nvcc -O3 -arch=sm_103`.

## 4.1 Methodology: Timestamping Every Block

The setup is simple: two kernels where every block reads the GPU global clock `%globaltimer` (in nanoseconds, shared across all SMs) at start and finish, and stores the timestamps in global memory.

- **Primary kernel** (hereafter P): one block per SM, so it fits in exactly one wave. Each block optionally calls trigger first, busy-waits for 20 μs, and **writes its output only at the very end**. This is the "late-write" pattern used in FlashInfer's tests: if the secondary kernel reads too early, it is guaranteed to read the old value.
- **Secondary kernel** (hereafter S): records its start time, calls wait, records when wait returns, reads P's output, compares against the expected value, and counts mismatches.

```cpp
__device__ __forceinline__ uint64_t now() {
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}

__global__ void primary(int trigger_early, uint64_t spin_ns, int val, int* data, uint64_t* t_end) {
    if (trigger_early) cudaTriggerProgrammaticLaunchCompletion();  // trigger right at the start
    uint64_t t0 = now(); while (now() - t0 < spin_ns) {}          // then spin for 20 μs
    data[blockIdx.x * blockDim.x + threadIdx.x] = val;           // write output only at the end
    __syncthreads();
    if (threadIdx.x == 0) t_end[blockIdx.x] = now();
}

__global__ void secondary(int read_before_wait, int val, const int* data, int* bad,
                          uint64_t* t_start, uint64_t* t_wait) {
    if (threadIdx.x == 0) t_start[blockIdx.x] = now();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int early = read_before_wait ? data[i] : 0;                  // bad pattern: read before wait
    cudaGridDependencySynchronize();
    if (threadIdx.x == 0) t_wait[blockIdx.x] = now();
    int v = read_before_wait ? early : data[i];
    if (v != val) atomicAdd(bad, 1);
}
```

(Because this is compiled only for `sm_103`, the `__CUDA_ARCH__` guards are omitted here; add them for multi-arch builds as in Section 3.2.)

The tables below report two intervals:

- **S start − P end**: the earliest block start time in S minus the latest block end time in P. **Negative numbers mean the two kernels overlapped**, and more negative means more overlap.
- **S wait return − P end**: the earliest time S's wait returns minus P's end time. This should always be positive, and smaller is better.

Each configuration runs 15 times and reports the median. Run-to-run jitter is 0.1 to 0.3 μs.

**Always warm up before timing.** CUDA uses lazy kernel loading by default. On the very first launch, the secondary kernel is not loaded yet and you will see zero overlap: once when I forgot to warm up, S started 6.6 μs after P finished. Both microbenchmarks and framework comparisons need warmup iterations before measuring.

## 4.2 Where to Place the Trigger and When the Next Kernel Starts

| Configuration | S start − P end | S wait return − P end |
| --- | --- | --- |
| No PDL attribute (control) | +0.99 μs | +1.15 μs |
| With PDL attribute, P never triggers (implicit trigger on exit) | +0.48 μs | +0.74 μs |
| With PDL attribute, P triggers at the end | +0.38 μs | +0.67 μs |
| With PDL attribute, P triggers at the start (all threads call it) | **−18.8 μs** | +0.67 μs |
| With PDL attribute, P triggers at the start (only thread 0 per block calls it) | −19.1 μs | +0.74 μs |
| With PDL attribute, only half of P's blocks trigger (the other half spin 2x longer) | +0.48 μs | +0.74 μs |
| PDL attribute value set to 0, P triggers at the start | +0.93 μs | +1.12 μs |

Five conclusions stand out:

1. **Even without an explicit trigger, PDL still helps.** Wait return drops from 1.15 μs to 0.74 μs, saving about 0.4 μs by hiding the launch gap. DeepGEMM's "wait only, never trigger" approach is therefore genuinely useful.
2. **No matter how early P triggers, wait never returns early.** When P triggers immediately, S launches less than 2 μs after P starts (roughly 19 μs before P finishes), yet S's wait still returns 0.67 μs after P finishes. This directly disproves the misconception from Section 2.5.
3. **One thread per block calling trigger is enough.** Having only thread 0 trigger matches having all threads trigger.
4. **Every single block must trigger.** When only half of the blocks trigger, S waits for the other half to exit before launching, indistinguishable from not triggering at all.
5. **Setting the attribute value to 0 disables PDL completely.** That is how frameworks implement global toggles (such as TRT-LLM's `launchWithPdlWhenEnabled`).

Multi-wave kernels deserve a separate note. Changing P to 4 waves (150 KB shared memory per block so only one block fits per SM, with `grid = 4 * num_SMs`) and triggering right at the start still makes S wait until roughly 62 μs, when the 4th wave begins executing. Total time is ~81.6 μs, ~20 μs per wave.

**"All blocks have triggered" includes blocks not yet scheduled onto an SM.** For a large multi-wave kernel, triggering right at the start only takes effect on the final wave.

## 4.3 What Wait Actually Guarantees

With P triggering at the start and writing at the end:

| How S Is Written | Stale Read Rate |
| --- | --- |
| Read after wait | **0** |
| Read before wait | **100%** (every value stale) |
| Never call wait | **100%** |
| (Control) P does not trigger, S does not call wait | 0, **correct by luck, never rely on this** |

The first three rows are the direct evidence behind points 3 and 5 in Section 0.

The last row needs clarification: when P does not trigger, each block implicitly triggers on exit, after issuing its stores, and S happens to start ~0.45 μs after P finishes, so all reads happen to see the new values. However, PTX is explicit that only wait guarantees all memory operations of prerequisite grids have completed and are visible to the current grid. **Getting the right answer without wait is pure luck.**

## 4.4 Chains: Does A → B → C Actually Break

A triggers at the start and writes at the end; B is a small kernel that only writes a different buffer; C reads A's output. Both B and C launch with PDL.

| Configuration | C start − A end | C wait return − A end | C reading A: stale reads |
| --- | --- | --- | --- |
| B does not wait; C reads after wait | −17.1 μs | +0.74 μs | 0 |
| B does not wait; **C reads before wait** | −17.2 μs | +0.74 μs | **100%** |
| B waits; C reads before wait | +1.3 μs | +1.5 μs | 0 |
| B launched normally (without PDL) | +1.6 μs | +1.8 μs | 0 |
| A → B1 → B2 → B3 (none wait) → C, C reads after wait | −13.7 μs | +0.77 μs | 0 |
| A 4-byte `cudaMemsetAsync` between A and C | +4.5 μs | +4.7 μs | 0 |

1. **When B does not wait, C launches while A is still running** (rows 1 and 2, with C starting 17 μs before A ends). If C touches A's data before wait, every read is wrong. This is PyTorch #199166.
2. **C's own wait is not broken.** Reading after wait is 100% correct, even across three intermediate non-waiting kernels. This matches PTX ("all prerequisite grids in flight").
3. **Once B waits, C can no longer start before A finishes** (row 3). B's wait protects whatever downstream kernels do before their own wait. That is why the rule requires every PDL kernel to wait: it keeps the assumption "earlier kernels have already finished when I launch" intact.
4. **A stream memset is expensive.** Even a 4-byte `cudaMemsetAsync` widens the gap to 4.5 μs, far longer than a regular kernel boundary (~1 μs). If you need to zero a buffer on the hot path, a small PDL-participating kernel is usually cheaper. (Note: this was measured on a stream; re-measure inside CUDA Graphs.)

## 4.5 Resources: What Happens When the Next Kernel Cannot Fit

PDL overlap requires a physical precondition: blocks of S must be able to co-reside on an SM alongside blocks of P.

| Configuration (P triggers at start) | S start − P end | S wait return − P end |
| --- | --- | --- |
| Neither P nor S uses shared memory | −18.9 μs | +0.67 μs |
| Both P and S use 150 KB shared memory (cannot fit two blocks per SM) | **+0.03 μs** | +0.67 μs |
| Same as above, without PDL | +0.99 μs | +1.12 μs |

- When S cannot fit, early launch and early prologue execution disappear: S can only start the instant a block of P exits and frees the SM slot.
- Yet PDL still helps: S's wait return moves up from 1.12 μs to 0.67 μs because the launch is already queued and S slots in the moment P vacates.

This also explains the observation by CUTLASS maintainers in [#2778](https://github.com/NVIDIA/cutlass/issues/2778): back-to-back GEMMs usually cannot overlap because of shared memory limits.

## 4.6 Cross-Stream: Programmatic Events and Launch Completion Events

Usage (showing a programmatic event):

```cpp
cudaEvent_t ev;
cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);       // timing must be disabled or launch fails

cudaLaunchAttribute a;
a.id = cudaLaunchAttributeProgrammaticEvent;
a.val.programmaticEvent.event = ev;
a.val.programmaticEvent.flags = 0;
a.val.programmaticEvent.triggerAtBlockStart = 0;  // 0: wait for all blocks to trigger; 1: auto-trigger when each block starts
cfg.stream = s1; cfg.attrs = &a; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, primary, /* args */);

cudaStreamWaitEvent(s2, ev, 0);
secondary<<<grid, block, 0, s2>>>(/* args */);   // still must wait before reading

// Launch completion event: replace id with cudaLaunchAttributeLaunchCompletionEvent,
// and use fields a.val.launchCompletionEvent.event / .flags
```

Measured results:

| Configuration | S start − P end | S wait return − P end | Stale Reads |
| --- | --- | --- | --- |
| Regular event (`cudaEventRecord` + `cudaStreamWaitEvent`, control) | +3.1 μs | +3.2 μs | 0 |
| Programmatic event directly on streams (all 4 combos: `triggerAtBlockStart` 0/1, S with/without PDL attr) | +3.0 to +3.2 μs | +3.1 to +3.3 μs | 0 |
| Launch completion event, S calls wait | −18.7 μs | **−18.6 μs** | **100%** |
| Programmatic event **captured into a CUDA Graph** | −19.6 μs | +0.54 μs | 0 |
| Launch completion event captured into a CUDA Graph | −19.9 μs | −19.7 μs | 100% |

This set of results is somewhat surprising and worth examining closely:

1. **Directly on streams, programmatic events showed zero overlap in my tests.** Behavior matched a regular event, with S starting ~3 μs after P finished. The CUDA header itself says it "allows, but does not guarantee, concurrent execution." Do not expect speedups from it in eager mode.
2. **Captured into a CUDA Graph, programmatic events do work.** Capture produces an edge of type `Programmatic` with outgoing port `Programmatic`, identical to same-stream PDL in both overlap and correctness. CuTe DSL's official tutorial also demonstrates programmatic events inside `torch.cuda.graph`.
3. **Launch completion events only govern launch order, not data.** They fire once all blocks of P have started executing, so S launches immediately, but S's wait does not wait on P at all, resulting in 100% stale reads. Captured into a graph, it becomes a **Default-type** edge from the `LaunchCompletion` port with the same semantics. Its valid use case is ensuring all blocks of A are resident on SMs before launching B (for instance, two co-resident communicating kernels). **Never use it to pass data.**

## 4.7 Three Outgoing Ports in CUDA Graphs

When constructing a graph manually, you can set the edge's outgoing port and dependency type:

```cpp
cudaGraphEdgeData e = {};
e.from_port = cudaGraphKernelNodePortProgrammatic;   // or cudaGraphKernelNodePortLaunchCompletion / Default
e.to_port   = 0;
e.type      = cudaGraphDependencyTypeProgrammatic;   // or cudaGraphDependencyTypeDefault
cudaGraphAddDependencies(graph, &node_p, &node_s, &e, 1);
```

(In CUDA 12.3 to 12.x, the variant taking `edgeData` is named `cudaGraphAddDependencies_v2`; in the CUDA 13.4 headers used here, `cudaGraphAddDependencies` takes it directly.)

| Edge | Does P Call Trigger? | S start − P end | S wait return − P end | Stale Reads |
| --- | --- | --- | --- | --- |
| Edge captured from stream PDL | Triggers at start | −19.6 μs | +0.54 μs | 0 |
| Manual: `Programmatic` port + `Programmatic` type | Triggers at start | −19.6 μs | +0.54 μs | 0 |
| Manual: `LaunchCompletion` port + `Programmatic` type | **No trigger** | −19.9 μs | +0.58 μs | 0 |
| Manual: default port + default type (control) | Triggers at start | +0.74 μs | +0.86 μs | 0 |
| Manual: `LaunchCompletion` port + `Default` type | No trigger | −19.7 μs | **−19.6 μs** | **100%** |

1. **PDL inside a CUDA Graph is slightly faster than on a stream.** Wait return drops from 0.67 μs to 0.54 μs, and even the non-PDL control boundary drops from 0.99 μs to 0.74 μs.
2. **`LaunchCompletion` port + `Programmatic` type is notable: the previous kernel needs no trigger code at all, yet the next kernel launches at the earliest point and data stays correct.** This fits cases where the previous kernel comes from a closed-source library you cannot edit. The trade-off is the same as triggering at the start: the next kernel's blocks claim SM resources early and can slow down the previous kernel, so benchmark it.
3. **`LaunchCompletion` port + `Default` type returns no API error, yet gives zero data guarantee.** This is the most dangerous combination; watch for it during code review.

## 4.8 How Much Time It Saves: End-to-End Kernel Chain Benchmarks

The sections above used artificially slowed kernels. Now let us test more realistic setups: chaining 200 mutually dependent kernels and measuring average time per kernel.

**Test 1: Elementwise kernel chain.** Each kernel computes `y = x * w + 0.001`, where `x` is the previous kernel's output and `w` is a constant (standing in for weights, loaded before wait):

```cpp
__global__ void ew_k(const float4* x, const float4* w, float4* y, int n4, int trig) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool ok = i < n4;
    float4 wv = ok ? w[i] : make_float4(0.f, 0.f, 0.f, 0.f);  // weights: load before wait
    if (trig == 1) cudaTriggerProgrammaticLaunchCompletion();  // option 1: trigger at start
    cudaGridDependencySynchronize();
    float4 xv = ok ? x[i] : make_float4(0.f, 0.f, 0.f, 0.f);  // previous kernel's output
    float4 r = make_float4(xv.x * wv.x + 1e-3f, xv.y * wv.y + 1e-3f,
                           xv.z * wv.z + 1e-3f, xv.w * wv.w + 1e-3f);
    if (trig == 2) cudaTriggerProgrammaticLaunchCompletion();  // option 2: trigger before store
    if (ok) y[i] = r;
}
```

Units: μs / kernel, median of 20 runs.

| Elements | Traffic per Kernel | Stream | Stream + PDL | CUDA Graph | Graph + PDL (no trigger) | Graph + PDL (trigger at start) | Graph + PDL (trigger before store) | Best Savings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4K | 0.05 MB | 2.07 | 1.97 | 1.12 | **0.82** | 0.90 | **0.82** | 0.31 μs (27%) |
| 64K | 0.8 MB | 1.97 | 1.96 | 1.15 | **0.84** | 1.10 | **0.84** | 0.32 μs (27%) |
| 1M | 12.6 MB | 2.32 | 1.97 | 1.85 | **1.50** | 1.65 | 1.70 | 0.35 μs (19%) |
| 4M | 50 MB | 4.87 | 4.87 | 4.35 | **4.01** | 4.61 | 4.86 | 0.34 μs (8%) |
| 16M | 201 MB | 30.22 | 28.95 | 29.58 | 29.38 | **28.61** | 28.72 | 0.96 μs (3%) |
| 64M | 805 MB | 115.08 | 114.03 | 114.44 | 114.22 | 113.80 | **113.66** | 0.78 μs (0.7%) |

1. **Under CUDA Graphs, each kernel boundary saves roughly 0.3 μs.** 1 μs kernels speed up by 27%, while 100 μs kernels gain 0.7%. That is the fixed-time savings rule in action.
2. **Without CUDA Graphs, small kernels gain almost nothing.** At 4K and 64K, stream execution stays around 2 μs per kernel with or without PDL: the bottleneck is CPU launch rate, so the GPU is constantly waiting on the CPU and there is no gap to hide. This agrees with LMDeploy #4861.
3. **There is no universal best trigger placement.** At 4M elements, triggering at the start (4.61 μs) is **slower than turning PDL off** (4.35 μs), while not triggering at all is fastest. At that size the kernel runs multiple waves, and the next kernel reading `w` before wait competes for memory bandwidth with the previous kernel's last wave. By 16M, triggering at the start becomes fastest again. This matches vLLM #64494's decision to choose trigger timing based on problem size.

**Test 2: Decode-style GEMV chain, and prefetching weights before wait.** Each layer computes `y = W_l · x` (fp32, `W` is D×D), one warp per row. Optionally, before wait, lane 0 issues `cp.async.bulk.prefetch.L2` to prefetch that warp's weight row into L2 (the idea from CUTLASS example 63; see Section 6.4):

```cpp
const float* wr = W + (size_t)row * K;
if (prefetch_bytes > 0 && row < M && lane == 0)       // weights are constant, safe to prefetch before wait
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                 :: "l"(wr), "r"(prefetch_bytes) : "memory");
if (trig) cudaTriggerProgrammaticLaunchCompletion();
cudaGridDependencySynchronize();
// ... then load x and W and compute the dot product as usual
```

Each layer has distinct weights, grouped in 32 layers (`D ≤ 2048`) or 8 layers (`D ≥ 4096`), repeated 4 times inside a CUDA Graph. Units: μs / layer.

| D | Weights per Layer | No PDL | PDL no trigger | PDL trigger at start | + Prefetch 1/8 row | + Prefetch 1/2 row | + Prefetch full row | + Prefetch full row, no trigger |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 4.2 MB | 5.31 | 5.14 | 4.98 | 4.95 | 4.60 | **3.64** | 4.20 |
| 2048 | 16.8 MB | 8.45 | 8.32 | 8.16 | **8.10** | 8.16 | 8.54 | 8.14 |
| 4096 | 67 MB | 17.01 | **16.67** | 16.92 | 17.62 | 19.33 | 20.69 | 19.75 |
| 8192 | 268 MB | 61.67 | **61.30** | 61.37 | 62.22 | 64.86 | 79.16 | 73.22 |

This table is the most instructive result of the entire benchmark suite:

- **Small layers (4 MB): prefetching the full row speeds up each layer by 31%** (5.31 → 3.64 μs), far beyond plain PDL (6%). The previous layer's GEMV is short enough that memory bandwidth has spare headroom to bring the next layer's weights into L2.
- **Large layers (67 MB, 268 MB): prefetching the full row slows each layer down by 16% to 28%.** While I did not break this down with Nsight Compute, two causes are clear:
  - The previous layer's GEMV is already saturating memory bandwidth loading its own weights, so prefetching the next layer fights for the exact same bandwidth;
  - Prefetching tens to hundreds of megabytes at once exceeds L2 capacity, evicting prefetched lines before they are used and turning them into wasted reads.
- **Both prefetch volume and trigger timing must be tuned.** That is exactly why CUTLASS example 63 exposes `prefetch_ratio` and `overlap_ratio` and recommends tuning them against end-to-end runtime.

## 4.9 Benchmark Takeaways

1. No matter how early the primary triggers, wait waits for the primary kernel to finish completely; trigger only controls when the secondary can launch.
2. One thread per block calling trigger is enough, but every block (including blocks not yet on an SM) must trigger.
3. Skipping trigger still saves ~0.4 μs of launch gap; under CUDA Graphs, each boundary saves ~0.3 μs.
4. What breaks in a chain is the launch-time assumption, not wait itself. Before wait, touch only immutable data.
5. When the secondary kernel cannot fit on an SM alongside the primary, only the hidden launch-gap savings remain.
6. Cross-stream programmatic events need CUDA Graphs to overlap; launch completion events and default-type `LaunchCompletion` ports provide no data guarantee.
7. More work before wait is not always better: over-prefetching fights the previous kernel for bandwidth and L2 space and can make runtime worse.

---

# 5. Practical Guides: PyTorch, Triton, and CuTe DSL

This section provides code, correctness tests, and benchmark data for three tools in the same environment (B300, NGC PyTorch 26.10 container).

## 5.1 Triton

**Usage.** Inside the kernel, call `tl.extra.cuda.gdc_wait()` and `tl.extra.cuda.gdc_launch_dependents()`; at launch time, pass `launch_pdl=True`. `launch_pdl` is a **compile-time option**: the same kernel compiles into two separate binaries with `launch_pdl=True` versus `False`. Check `kernel.metadata.launch_pdl` to verify it took effect.

**Correctness test (late write).** The producer triggers immediately, spins for 20 μs using `%globaltimer`, and writes its output last:

```python
import triton
import triton.language as tl

@triton.jit
def _now():
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l", [],
                                     dtype=tl.int64, is_pure=False, pack=1)

@triton.jit
def producer_late(out_ptr, val, spin_ns, N, BLOCK: tl.constexpr):
    tl.extra.cuda.gdc_launch_dependents()          # intentionally trigger right at the start
    t0 = _now()
    t = t0
    while t - t0 < spin_ns:                        # then spin for a while
        t = _now()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.full([BLOCK], 0, tl.int32) + val, mask=offs < N)  # write only at the end

@triton.jit
def consumer(in_ptr, out_ptr, N, READ_BEFORE_WAIT: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    if READ_BEFORE_WAIT:
        x = tl.load(in_ptr + offs, mask=mask)       # bad pattern
        tl.extra.cuda.gdc_wait()
    else:
        tl.extra.cuda.gdc_wait()
        x = tl.load(in_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)

producer_late[grid](buf, it, 20000, N, BLOCK=1024)
consumer[grid](buf, out, N, READ_BEFORE_WAIT=False, BLOCK=1024, launch_pdl=True)
```

Over 50 iterations: reading after wait produced 0 mismatched elements; reading before wait produced **96%** stale elements. The remaining 4% happened to match, likely because those few blocks launched late after the producer had already written.

**Inspecting SASS.** For a Triton kernel that loads `w` → waits → loads `x` → triggers → stores, running `cuobjdump -sass` on `kernel.asm["cubin"]` for `sm_103` matches the source order:

```
LDG.E.128 ...      // load w (before wait)
ACQBULK            // gdc_wait
LDG.E.128 ...      // load x (after wait)
PREEXIT            // gdc_launch_dependents
STG.E.128 ...      // store output
```

**Software pipelining: keep wait outside the loop.** I tested the pattern from Triton [#11905](https://github.com/triton-lang/triton/issues/11905) (inside the K loop: load weights, call `gdc_wait()`, load activations, then `tl.dot`) on B300 with Triton 3.8.0:

| Pattern | Result |
| --- | --- |
| Wait inside the loop, `num_stages=2` or `3` | **Compile error**: `pipeliner doesn't know how to predicate this op` |
| Wait inside the loop, `num_stages=1` (no pipelining) | Compiles, 20/20 correct |
| Wait **placed once before the loop**, `num_stages=2` or `3` | Compiles, loop pipelines normally (6 to 8 async copies in TTGIR, all after wait), 20/20 correct |

On SM90 with Triton 3.7.1, the same in-loop pattern **silently computed wrong answers** (#11905). Fix [#11906](https://github.com/triton-lang/triton/pull/11906) disabled pipelining on loops containing wait. On B300 with Triton 3.8.0, it fails at compile time. Behavior varies across hardware and versions, but the takeaway is identical: **in Triton, put `gdc_wait()` before the loop.** Every iteration reads the previous kernel's output anyway, so waiting once is enough.

**Performance.** A chain of 100 RMSNorm kernels (bf16, `H = 4096`): weight `g` is loaded before wait, and trigger fires right after loading `x`. Under CUDA Graphs, units are μs / kernel:

| Rows | No GDC | With GDC, PDL Off | With GDC, PDL On | Savings |
| --- | --- | --- | --- | --- |
| 1 | 1.41 | 1.46 | **1.18** | 0.23 μs (16%) |
| 16 | 1.45 | 1.49 | **1.37** | 0.08 μs (6%) |
| 128 | 1.53 | 1.58 | **1.43** | 0.10 μs (7%) |
| 1024 | 3.36 | 3.20 | **2.99** | 0.37 μs (11%) |
| 8192 | 22.02 | 21.92 | **21.70** | 0.32 μs (1.5%) |

The "With GDC, PDL Off" column shows that having wait and trigger instructions in the kernel without passing the launch attribute costs at most 0.05 μs, so one compiled kernel can safely support both on and off modes.

## 5.2 PyTorch

### Custom CUDA Operators: Adding PDL with `load_inline`

PyTorch's own elementwise ops do not launch with PDL (confirmed by the graph check below), but custom CUDA extensions can. There is one requirement: **always launch on PyTorch's current stream**, or CUDA Graph capture will miss it and ordering with surrounding PyTorch ops will break.

```python
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void scale_k(const float* x, const float* w, float* y, int n, int trig) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float wi = i < n ? w[i] : 0.f;                         // weights: load before wait
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  float xi = i < n ? x[i] : 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (trig) cudaTriggerProgrammaticLaunchCompletion();   // trigger once input is loaded
#endif
  if (i < n) y[i] = xi * wi + 1e-3f;
}

void scale(torch::Tensor x, torch::Tensor w, torch::Tensor y, bool pdl, bool trig) {
  int n = x.numel();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((n + 255) / 256); cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();         // required: PyTorch's current stream
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = a; cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, scale_k, (const float*)x.data_ptr<float>(),
      (const float*)w.data_ptr<float>(), y.data_ptr<float>(), n, (int)trig));
}
"""
ext = load_inline(name="pdl_scale_ext", functions=["scale"], cuda_sources=cuda_src,
                  cpp_sources="void scale(torch::Tensor x, torch::Tensor w, torch::Tensor y, bool pdl, bool trig);")
```

Chaining 100 of these ops (4096 floats each), captured and replayed via `torch.cuda.graph`, in μs / op:

| Configuration | Time |
| --- | --- |
| PDL off | 1.10 |
| PDL on, no trigger | 0.81 |
| PDL on, trigger after loading input | **0.79** |
| PDL off, with a PyTorch `add_` inserted between every pair of custom ops | 1.67 |
| PDL on, with a PyTorch `add_` inserted between every pair of custom ops | 1.40 |

With PyTorch's `add_` interleaved, PDL savings per custom op drop from 0.31 μs to 0.27 μs. Because PyTorch's elementwise kernel is not launched with PDL, **of the two boundaries around it, only "PyTorch op → your kernel" gets PDL**.

### Who Is Already Using PDL: Inspecting CUDA Graph Edges

Here is a practical diagnostic trick: capture a code region into a CUDA Graph and check whether the edges between adjacent kernels have type `programmatic`. PyTorch's `CUDAGraph(keep_graph=True)` exposes the underlying `cudaGraph_t`:

```python
import cuda.bindings.runtime as rt

g = torch.cuda.CUDAGraph(keep_graph=True)          # retain raw graph so raw_cuda_graph() works
with torch.cuda.graph(g):
    f()                                             # code to inspect
raw = rt.cudaGraph_t(g.raw_cuda_graph())
_, frm, to, edges, n = rt.cudaGraphGetEdges(raw, 0)   # first call queries edge count
_, frm, to, edges, n = rt.cudaGraphGetEdges(raw, n)
for a, b, e in zip(frm, to, edges):
    print("PROGRAMMATIC" if e.type == 1 else "default", "port", e.from_port)
# Kernel names: cuGraphKernelNodeGetParams + cuFuncGetName from cuda.bindings.driver
```

I inspected the sequence "custom PDL op → `A @ W` (bf16, via cuBLAS) → custom PDL op → PyTorch `add_` → custom PDL op":

| Edge | Type |
| --- | --- |
| Custom op → cuBLAS GEMM | **programmatic** |
| cuBLAS GEMM → custom op | programmatic |
| Custom op → PyTorch elementwise kernel | default |
| PyTorch elementwise kernel → custom op | programmatic |

The first row reveals something important: **on B300 with CUDA 13.4, cuBLAS GEMM kernels are themselves launched with PDL.** This matches the cuBLAS release notes stating that selected kernels support PDL on `sm_90` and above. Two immediate consequences follow:

- If a cuBLAS GEMM immediately follows your kernel, the GEMM can launch while your kernel is still running. That is safe as long as cuBLAS waits before reading your output. cuBLAS once had a bug here (reading `alpha`/`beta` before wait; Section 7.1), so keep cuBLAS patch versions up to date.
- Conversely, when your PDL kernel follows cuBLAS, cuBLAS may trigger early, **so your kernel must wait before reading the GEMM's output**.

### PyTorch Inductor: `triton.enable_pdl`

You can enable it with the environment variable `TORCHINDUCTOR_ENABLE_PDL=1` or via `torch.compile(fn, options={"triton.enable_pdl": True})`; it is off by default. When enabled, Inductor-generated Triton kernels automatically include wait and trigger and launch with `launch_pdl=True`.

Excerpt of the generated kernel for `rms_norm → silu → multiply by w`:

```python
tl.extra.cuda.gdc_wait()                     # waits before the first load
for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
    tmp0 = tl.load(in_ptr0 + ...)            # x
    ...
for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
    tmp6 = tl.load(in_ptr0 + ...)            # x
    tmp14 = tl.load(in_ptr1 + ...)           # rms_norm gamma
    tmp25 = tl.load(in_ptr2 + ...)           # w
    ...
    tl.store(out_ptr1 + ..., tmp26, ...)
tl.extra.cuda.gdc_launch_dependents()        # triggers after all loads finish
```

Notice that both `gamma` and `w` are loaded after wait. **Inductor does not know which inputs are constant weights**, so it will not hoist them before wait. Its gains come mainly from hiding launch gaps rather than preloading weights.

Tested on a small decode-style module: 16 layers of `rms_norm → mm → silu → mm → residual add`, `H = 2048`, bf16, with `mm` going to cuBLAS, captured and replayed via `torch.cuda.graph`:

| Batch | PDL Off | PDL On | Speedup |
| --- | --- | --- | --- |
| 1 | 238.8 μs | 218.6 μs | 8.4% |
| 8 | 210.0 μs | 190.1 μs | 9.5% |
| 64 | 208.0 μs | 185.0 μs | 11.0% |

That works out to roughly 0.25 to 0.3 μs saved per kernel boundary, consistent with the earlier tests. Achieving that much depends on cuBLAS GEMMs already launching with PDL (as seen above), so turning on Inductor PDL gives PDL edges in both directions between Triton kernels and cuBLAS GEMMs.

**Check your PyTorch version before turning this on.** Running the reproducer from PyTorch [#199166](https://github.com/pytorch/pytorch/issues/199166) on the container's PyTorch (based on upstream 2026-09-09) produced **wrong results on 18 out of 20 calls**, with errors compounding on each call. Fixes #199445 and #199812 landed in `main` on 2026-10-12 and 2026-10-30. In short, **enabling `triton.enable_pdl` in NGC 26.10 PyTorch on B300 hits this bug.** Inductor keeping PDL off by default is justified.

## 5.3 CuTe DSL

**APIs** (`nvidia-cutlass-dsl` 4.8.0):

- Inside kernels: `cute.arch.griddepcontrol_wait()` and `cute.arch.griddepcontrol_launch_dependents()`. Checking the 4.8.0 source confirms both emit inline assembly with a `~{memory}` clobber and side-effect flags, so they do **not** suffer from Pitfall 2 in Section 7.4 (compiler hoisting loads above wait).
- At launch: `.launch(..., use_pdl=True)`. In 4.8.0, `launch` also directly accepts `programmatic_event=`, `programmatic_event_flags=`, `programmatic_event_trigger_at_block_start=`, `launch_completion_event=`, and `launch_completion_event_flags=`, covering every launch attribute in Section 2.8.

**Writing a late-write test**:

```python
import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

@cute.kernel
def producer(buf: cute.Tensor, value: cutlass.Int32, spin: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()       # trigger right at the start
    acc = cutlass.Float32(0.0)
    for _ in cutlass.range(spin):                      # spin for a while
        acc = acc * cutlass.Float32(0.5) + cutlass.Float32(1.0)
    if acc > cutlass.Float32(-1.0):                    # always true; keeps the loop from being optimized away
        buf[tidx, bidx] = value                        # write only at the end

@cute.kernel
def consumer(buf: cute.Tensor, out: cute.Tensor, read_before_wait: cutlass.Constexpr[bool]):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    if cutlass.const_expr(read_before_wait):
        v = buf[tidx, bidx]                            # bad pattern
        cute.arch.griddepcontrol_wait()
        out[tidx, bidx] = v
    else:
        cute.arch.griddepcontrol_wait()                # correctness boundary
        out[tidx, bidx] = buf[tidx, bidx]

@cute.jit
def pair(buf: cute.Tensor, out: cute.Tensor, value: cutlass.Int32, spin: cutlass.Int32,
         stream: cuda.CUstream, read_before_wait: cutlass.Constexpr[bool]):
    grid = (cute.size(buf, mode=[1]), 1, 1)
    block = (cute.size(buf, mode=[0]), 1, 1)
    producer(buf, value, spin).launch(grid=grid, block=block, stream=stream)
    consumer(buf, out, read_before_wait).launch(grid=grid, block=block, stream=stream, use_pdl=True)
```

Compiled with `cute.compile` and run both directly (30 iterations) and via `torch.cuda.graph` replay (30 iterations): reading after wait gave 0 errors in both modes; reading before wait gave 100% stale reads in both modes.

**Official tutorial results on B300.** CUTLASS v4.8.0's `examples/python/CuTeDSL/dsl_tutorials/programmatic_dependent_launch.py` runs two kernels (`w = u + v` then `y = w + x`) with a built-in CUDA Graph benchmark:

| Size | PDL Off | PDL On (`--use_pdl`) | Speedup |
| --- | --- | --- | --- |
| 256 × 256 | 5.41 μs | 4.76 μs | 12% |
| 1024 × 1024 | 10.36 μs | 9.72 μs | 6% |
| 4096 × 4096 | 86.54 μs | 85.40 μs | 1.3% |

`launch_completion_and_programmatic_events.py` in the same directory also ran cleanly on B300 across both runtime and driver event types and with `trigger_at_block_start` set to both 0 and 1.

One detail to watch when reading the PDL tutorial: **the first kernel (`w = u + v`) also launches with `use_pdl=True`, yet does not call wait.** Inside the tutorial benchmark that happens to be fine because each iteration uses separate buffers with no dependency on the prior iteration. If you copy that pattern into a real framework, you do not know which kernel ran before yours or whether it is still touching those buffers. Follow the rule in this post and add wait.

## 5.4 Side-by-Side Comparison of the Four Approaches

| | CUDA C++ | Triton | CuTe DSL | PyTorch Inductor |
| --- | --- | --- | --- | --- |
| Wait | `cudaGridDependencySynchronize()` | `tl.extra.cuda.gdc_wait()` | `cute.arch.griddepcontrol_wait()` | Inserted automatically |
| Trigger | `cudaTriggerProgrammaticLaunchCompletion()` | `tl.extra.cuda.gdc_launch_dependents()` | `cute.arch.griddepcontrol_launch_dependents()` | Inserted automatically |
| Launch | `cudaLaunchKernelEx` + launch attribute | `kernel[grid](..., launch_pdl=True)` | `.launch(..., use_pdl=True)` | `triton.enable_pdl` / `TORCHINDUCTOR_ENABLE_PDL=1` |
| Cross-stream events | Launch attributes | Not supported | `programmatic_event=`, `launch_completion_event=` | Not supported |
| Biggest pitfall | `__restrict__`, `__ldg`, inline asm without memory clobber | Putting wait inside a pipelined loop | Copying the tutorial and omitting wait in the first kernel | Older versions hit #199166; weights are not hoisted before wait |
| B300 benchmark (CUDA Graph) | Saves ~0.3 μs per boundary | RMSNorm chain 1.5% to 16% faster | Official tutorial 1% to 12% faster | Decode module 8% to 11% faster |

---

# 6. Reading the Official Examples

NVIDIA's `cuda-samples` (v13.4) has no PDL sample; searching for every PDL API returns zero hits. The official examples worth studying live in the CUDA Programming Guide and CUTLASS.

## 6.1 CUDA Programming Guide

The [PDL chapter](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html) uses the same structure as Section 3: the primary kernel triggers after its main work; the secondary kernel performs setup work, calls wait, and then reads the primary kernel's output. Its examples of setup work are zeroing a buffer or loading constants. The full launch configuration API is documented in [Section 3.1.4](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-host-programming.html).

## 6.2 CuTe DSL Tutorials

[`programmatic_dependent_launch.py`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/dsl_tutorials/programmatic_dependent_launch.py) in the CUTLASS repo is the best beginner-friendly official resource:

- Two kernels: `w = u + v`, then `y = w + x`;
- The second kernel loads the independent input `x` first, calls `cute.arch.griddepcontrol_wait()`, and then loads `w` from the first kernel;
- Launches with `use_pdl=True`;
- Notes that without CUDA Graphs, host-side overhead masks the overlap.

The CuTe DSL documentation (`media/docs/pythonDSL/ts_general/ts_pdl.rst`) calls wait a "correctness boundary," which is an accurate phrase.

A newer tutorial in the same directory, [`launch_completion_and_programmatic_events.py`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/dsl_tutorials/launch_completion_and_programmatic_events.py), demonstrates both event attributes from Section 2.8:

- Launch completion events: fire once all blocks start executing; work on any compute capability;
- Programmatic events: with `trigger_at_block_start=0`, each block calls trigger explicitly; with `1`, each block auto-triggers on start, and the event is visible to the next kernel's `griddepcontrol_wait()`.

I ran both tutorials on B300; see Section 5.3 for results and caveats.

## 6.3 CUTLASS GEMM: Where Experts Place Wait and Trigger

CUTLASS Hopper GEMMs use warp specialization, splitting work across dedicated warp roles (TMA data movement, MMA compute, epilogue store). Taking `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp` (`main` branch) as an example:

| Location | Action | Relation to PDL |
| --- | --- | --- |
| Around lines 413-414 | Prefetch TMA descriptors | Before wait: descriptors depend only on kernel arguments |
| Around line 558 | Wait for cluster barrier / pipeline initialization | Before wait: depends only on this kernel itself |
| Line 570 | Scheduler warp calls `wait_on_dependent_grids()` | Scheduler may read data written by the previous kernel |
| Line 605 | Producer (load) warp calls wait before calling `load()` | Each role waits **just before its own first dependent read** |
| Line 722 | Epilogue load warp calls wait | Same principle |
| Line 830 | Math warp calls `launch_dependent_grids()` after the final tile's MMA finishes and before epilogue writeback | Trigger sits right after main compute finishes and before storing results |

The comment on line 828 is worth remembering:

> The timing of calling this function only influences performance, not functional correctness.

This echoes Section 2.3: **trigger placement only affects performance; correctness is guaranteed solely by the secondary kernel's wait.**

Blackwell's `sm100_gemm_tma_warpspecialized.hpp` follows the same blueprint: wait for pipeline init, have each warp role that reads dependent data call wait individually, and have the MMA warp call trigger at the end.

CUTLASS APIs:

- Device side: `cutlass::arch::wait_on_dependent_grids()` / `launch_dependent_grids()` (`include/cutlass/arch/grid_dependency_control.h`);
- Compile macros: `-DCUTLASS_ENABLE_GDC_FOR_SM90=1` or `CUTLASS_ENABLE_GDC_FOR_SM100`;
- Host side: `gemm.run(stream, nullptr, /*launch_with_pdl=*/true)`.

## 6.4 CUTLASS Example 63: Prefetching Weights into L2 While Waiting

[Example 63](https://github.com/NVIDIA/cutlass/tree/main/examples/63_hopper_gemm_with_weight_prefetch) is the clearest example of what to do before wait. From its README:

> The kernel can optionally prefetch a portion of weights (operand `A`) into L2 cache while the rest of the warps are waiting on the previous kernel to finish writing and flush its memory. An example of this is normalization or reduction kernels that are immediately followed by a GEMM.

Here `A` holds model weights (constant during inference) and `B` holds activations (just computed by the previous kernel). While other warps wait on the previous kernel, dedicated warps prefetch part of `A` into L2.

Three comments in `collective/sm90_mma_tma_gmma_ss_warpspecialized_with_prefetch.hpp` spell out the logic:

- Line 422: `"We have to wait on dependent grids because of B."`
- Line 515: `"we assume A (weights) are static."` (so loading `A` skips wait)
- Line 599: `"...unflushed global memory prior to this instruction"` (loading `B` must wait so it never reads unflushed memory)

Two tuning knobs:

- `overlap_ratio` (default `0.5`): how early to trigger; `0.5` triggers roughly halfway through loading the K tiles;
- `prefetch_ratio` (default `−1.0`): how much weight data to prefetch; `−1.0` stops prefetching as soon as the other load warps pass wait.

The README recommends tuning both parameters against end-to-end runtime (one or several transformer layers). It also uses `EvictFirst` cache hints for weights and `EvictLast` for activations. The README gives no standalone benchmark numbers, noting that gains are expected mainly in end-to-end applications.

**One critical assumption: example 63 assumes `A` is static.** If what you treat as a "weight" is actually a freshly created tensor every step, that assumption fails. SGLang [#38290](https://github.com/sgl-project/sglang/pull/38290) hit this exact bug: a router bias was treated as a fixed weight and loaded before wait, but callers passed a newly allocated tensor each step, turning output into a string of `!` characters; instrumented captures and disassembly traced it to NaNs.

## 6.5 CUTLASS Example 93: Low-Latency GQA Decode

`examples/93_blackwell_low_latency_gqa` applies the same idea to attention (`tgv_gqa.cuh`):

- Around line 560: `"only do griddepcontrol.wait on Q loading, Q is dependent on previous kernel"` (only Q loads wait because Q comes from the previous kernel);
- Around line 606: K and V loads do **not** wait (in this pipeline, the KV cache was not written by the previous kernel);
- Trigger sits at the end of the KV load warp.

Be careful before copying this: whether the KV cache is safe to read before wait depends on what the immediately preceding kernel in your framework does. If the previous kernel writes the new token's K and V into the cache, you cannot skip wait on K and V.

## 6.6 Common Pattern Across Official Examples

| Phase | What Goes Here |
| --- | --- |
| Before wait | Index math; initializing shared memory, barriers, pipelines, and TMEM; prefetching TMA descriptors; loading data **that never changes during inference** (weights) |
| Wait | Each warp role waits **just before its own first dependent read**; all threads do not have to block together at the top |
| Trigger | After main compute completes and before writeback, or tuned by problem size (`overlap_ratio` in example 63) |

---

# 7. How to Write PDL Kernels: Rules and Patterns

## 7.1 What Can and Cannot Go Before Wait

**Safe before wait**:

- Index calculations and kernel parameters (scalars passed by value);
- Initializing shared memory and barriers;
- Prefetching TMA descriptors;
- Reading data **that is never modified during inference**, such as model weights or RMSNorm `gamma`.

**Unsafe before wait**:

- Reading outputs of the previous kernel (activations, residuals, quantization scales, routing outputs);
- Reading tensors that "look like weights" but are freshly constructed each step (SGLang #38290);
- **Scalars read through pointers.** NVIDIA's own cuBLAS hit this: certain GEMM kernels dereferenced the `alpha` and `beta` pointers before wait, so if a preceding PDL kernel wrote those values after triggering, cuBLAS read stale values. This was fixed in cuBLAS patch 13.6.1 ([patch release notes](https://docs.nvidia.com/cuda/cublas-patch-release-notes/index.html), ID CUB-10409);
- **Writing to a buffer the previous kernel may still be reading.** For example, zeroing a shared workspace before wait while the previous kernel is still using it. That is a write-after-read hazard, the reverse direction of the cases above, and equally dangerous.

**There is only one test: could this memory be written or read by the previous kernel while it is still running?** If yes, move the access after wait.

## 7.2 Where to Place the Trigger

| Placement | Examples | Pros | Risks |
| --- | --- | --- | --- |
| At the start of the kernel | ONNX Runtime FP4 GEMV; some TRT-LLM / vLLM Triton kernels | Maximum overlap | Next kernel's blocks grab SM resources early and may slow down the current kernel |
| Immediately after wait | One mode of TRT-LLM's fused AllReduce kernel | Lets the following GEMM run its prologue during the entire AllReduce | Same SM contention risk |
| After main compute, before writeback | CUTLASS GEMMs; TRT-LLM MoE kernels (comment: launch dependents while epilogue store is in flight) | Main compute of the primary kernel is undisturbed | Less overlap |
| At the end of the kernel | FlashInfer RMSNorm | Most conservative | Least overlap |
| No trigger (implicit on exit) | DeepGEMM | Simplest | Only saves the launch gap (~0.4 μs on B300, Section 4.2) |

There is no single answer:

- Section 4.8's B300 benchmark: for the exact same elementwise kernel, triggering at the start is 6% slower than no PDL at 4M elements, yet becomes the fastest option at 16M elements.
- CUTLASS maintainers noted in [#2778](https://github.com/NVIDIA/cutlass/issues/2778) that triggering too early disrupts the running kernel, and back-to-back GEMMs rarely overlap anyway due to shared memory limits.
- The llama.cpp PR author noted that trigger placement came from trial and error: putting it at the bottom of a kernel almost never helped, and adding trigger to `mul_mat_vec_q` actually slowed it down.
- vLLM [#64494](https://github.com/vllm-project/vllm/pull/64494) found that triggering early at large `M` added up to 22 μs at `M=8192`, so it chooses trigger timing based on problem size.

**Practical advice: start by placing trigger after main compute and before writeback, then tune against end-to-end decode latency.**

## 7.3 Quick Reference Across Tools

| Tool | Host / Launch Side | Inside Kernel |
| --- | --- | --- |
| CUDA C++ | `cudaLaunchKernelEx` + `cudaLaunchAttributeProgrammaticStreamSerialization` | `cudaGridDependencySynchronize()` / `cudaTriggerProgrammaticLaunchCompletion()` |
| CUTLASS C++ | Compile macro `CUTLASS_ENABLE_GDC_FOR_SM90/SM100`; `gemm.run(..., launch_with_pdl)` | `cutlass::arch::wait_on_dependent_grids()` / `launch_dependent_grids()` |
| CuTe DSL | `.launch(..., use_pdl=True)` | `cute.arch.griddepcontrol_wait()` / `griddepcontrol_launch_dependents()` |
| Triton | `kernel[grid](..., launch_pdl=True)` | `tl.extra.cuda.gdc_wait()` / `gdc_launch_dependents()` |
| TileLang | Compiler adds launch attribute automatically | `T.pdl_sync()` / `T.pdl_trigger()` |
| ThunderKittens | `Config::USE_PDL` | `kittens::pdl::wait()` / `arrive()` |
| JAX Pallas (Mosaic GPU) | Automatic | `plgpu.griddepcontrol_wait()` / `launch_dependents()` |
| CCCL (inside CUB) | Automatic | `_CCCL_PDL_GRID_DEPENDENCY_SYNC()` / `_CCCL_PDL_TRIGGER_NEXT_LAUNCH()` |
| llama.cpp (internal) | `ggml_cuda_kernel_launch` | `ggml_cuda_pdl_sync()` / `ggml_cuda_pdl_lc()` |

A minimal Triton example:

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, w_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    w = tl.load(w_ptr + offs, mask=mask)      # constant: safe to load before wait
    tl.extra.cuda.gdc_wait()                  # wait for previous kernel to finish
    x = tl.load(x_ptr + offs, mask=mask)      # output of previous kernel
    tl.extra.cuda.gdc_launch_dependents()     # trigger next kernel
    tl.store(out_ptr + offs, x + w, mask=mask)

add_kernel[grid](x, w, out, n, BLOCK=1024, launch_pdl=True)
```

Triton's documentation notes that calling `gdc_wait` and `gdc_launch_dependents` is safe even when PDL is disabled. Both APIs landed in Triton in April 2025.

For fuller Triton, PyTorch, and CuTe DSL examples tested on B300, see Section 5.

## 7.4 Four Compiler Pitfalls

**Pitfall 1: Missing compile macro turns wait and trigger into no-ops.** CUTLASS's `wait_on_dependent_grids()` compiles to nothing unless `CUTLASS_ENABLE_GDC_FOR_SM90` or `CUTLASS_ENABLE_GDC_FOR_SM100` is defined. The host still attaches the PDL launch attribute, the kernel has no wait, and reads see stale memory. When TRT-LLM fixed [#9530](https://github.com/NVIDIA/TensorRT-LLM/pull/9530) (Qwen3-235B accuracy drop), in addition to adding wait and trigger to a routing kernel, it explicitly turned on those two compile macros.

**Pitfall 2: Inline assembly without a memory clobber.** Writing `asm volatile("griddepcontrol.wait;");` without `::: "memory"` leaves the compiler unaware that memory state changed, so it can hoist subsequent loads above the instruction. TRT-LLM [#9799](https://github.com/NVIDIA/TensorRT-LLM/pull/9799) (DeepSeek-V3 MoE producing empty logits) had this exact cause and switched to `cudaGridDependencySynchronize()`. CUTLASS fixed the same thing in its own headers: version 3.6.0 had `asm volatile("griddepcontrol.wait;")`, while `main` now has `asm volatile("griddepcontrol.wait;" ::: "memory")`.

**Pitfall 3: `__restrict__` and `__ldg`.** Both tell the compiler that the pointed-to memory will not change during the lifetime of the kernel, letting it emit non-coherent read-only loads (`ld.global.nc` in PTX, `LDG.E.CONSTANT` in SASS). Under PDL, the previous kernel may still be writing that memory when the secondary kernel begins executing, breaking that assumption and allowing the compiler to hoist loads above wait. At least five projects hit this independently:

- llama.cpp [#24030](https://github.com/ggml-org/llama.cpp/pull/24030): `"Avoid PDL race conditions by disabling __restrict__ when PDL is used"`;
- DeepEP source comment: `"PDL is used, please do not use __ldg"`;
- FlashMLA has a similar comment in its source;
- TileLang refuses to compile if `__ldg` and `pdl_sync` appear together;
- XLA disables invariant-load optimization after a kernel that triggers early.

I compared SASS on `sm_90` (`nvcc -O3 -arch=sm_90`) across four versions of the same "load `w` → wait → load `y`" kernel:

| Variant | Order in SASS |
| --- | --- |
| Plain pointers | Load `w` (`LDG.E`) → `ACQBULK` → load `y` → store `z` |
| `__restrict__` on all pointers | `ACQBULK` → load `w`, load `y` (both `LDG.E.CONSTANT`) → store `z` |
| `__ldg(&y[i])` after wait | Load `w` → `ACQBULK` → load `y` (`LDG.E.CONSTANT`) |
| Inline asm without memory clobber | Same as plain pointers |

In this tiny example, the compiler did not hoist any load above wait, but adding `__restrict__` **sank our intentional pre-wait load of `w` down below wait**, wiping out the overlap. This shows two things: **the compiler really does move loads across `ACQBULK`, not always in the direction you expect, so source order cannot be trusted; check SASS.** In larger kernels, those five projects ran into the opposite direction where the compiler hoisted dependent loads above wait.

**Pitfall 4: Triton software pipelining.** When `gdc_wait` sat inside a loop, Triton's software pipeliner hoisted `cp.async` loads before wait ([Triton #11905](https://github.com/triton-lang/triton/issues/11905)); the fix disabled pipelining on loops containing wait ([#11906](https://github.com/triton-lang/triton/pull/11906)). Several TRT-LLM Triton kernels also worked around similar reordering with memory-clobbered waits. On B300 with Triton 3.8.0, putting wait inside a pipelined loop fails to compile outright, whereas putting wait once before the loop preserves pipelining and passes every run (Section 5.1). **Rule: place wait before the loop in Triton.**

---

# 8. Taxonomy of Real Bugs

Grouping PDL bugs seen across projects by root cause:

| Category | Example | Symptom |
| --- | --- | --- |
| **Reading previous kernel's output before wait** | TRT-LLM [#14668](https://github.com/NVIDIA/TensorRT-LLM/pull/14668) + CUTLASS [#3279](https://github.com/NVIDIA/cutlass/pull/3279): the warp loading scale factors in an `sm_103` GEMM never called wait | DeepSeek-R1 NVFP4 on GB300 scored 91.93 on GSM8K (95.34 after fix); instrumentation caught 2.31% of scale factors reading garbage |
| | SGLang [#38290](https://github.com/sgl-project/sglang/pull/38290): router bias loaded before wait | Output collapsed to repeated `!` (NaNs) |
| | cuBLAS CUB-10409: `alpha`/`beta` pointers read before wait | Possible stale values |
| | FlashInfer [#5081](https://github.com/flashinfer-ai/flashinfer/pull/5081): fused AllReduce kernel constructed objects reading residual and `gamma` before wait | Fixed by moving construction after wait and adding a dedicated test |
| **Kernel launched with PDL has no wait** | TRT-LLM [#9530](https://github.com/NVIDIA/TensorRT-LLM/pull/9530): routing kernel launched with PDL never waited | Qwen3-235B accuracy drop |
| | FlashAttention [#2481](https://github.com/Dao-AILab/flash-attention/pull/2481): missing wait | Failed within a few steps on GB200, took >3000 steps to appear on H100; silently corrupted dQ/dK |
| **Broken chain** | PyTorch [#199166](https://github.com/pytorch/pytorch/issues/199166): an intermediate zero-filling kernel omitted wait | Third kernel read data while the first was still computing |
| **Compiler reordered loads** | TRT-LLM #9799 (inline asm), llama.cpp #24030 (`__restrict__`), Triton #11905 (software pipelining) | Accuracy drops, NaNs |
| **Missing compile macro** | TRT-LLM #9530 | Host launched with PDL, kernel compiled without wait |
| **Cross-library interaction** | TransformerEngine [#2489](https://github.com/NVIDIA/TransformerEngine/issues/2489): cuBLAS GEMM followed by cuDNN RMSNorm | NaNs; cuDNN confirmed missing PDL syncs in a few kernels, fixed in cuDNN 9.18 |
| | TransformerEngine [#2001](https://github.com/NVIDIA/TransformerEngine/pull/2001) added PDL to 8 consecutive quantization kernels (1.22x faster), later reverted for wrong outputs ([#2114](https://github.com/NVIDIA/TransformerEngine/pull/2114)) | Wrong outputs |
| **Communication kernels** | vLLM fused AllReduce+RMSNorm: one-shot Lamport AllReduce triggered early at `tokens ≤ 16` (code comment records NaNs) | NaNs |
| | FlashInfer #3835, #4172: hangs in MoE epilogue and FP4 MoE | Hangs (root cause unconfirmed, fixes unmerged) |

Three lessons from this table:

1. **Newer hardware exposes latent bugs much faster.** FlashAttention #2481 was nearly invisible on H100 and failed within steps on GB200. "Ran fine for months on an older GPU" does not prove the code is correct.
2. **You do not know what the previous kernel is.** In TransformerEngine #2489, the producer came from cuBLAS and the consumer from cuDNN, and each library looked fine on its own. **Every kernel launched with PDL must wait before its first dependent read**, never assuming cooperation from whatever ran before it.
3. **These bugs do not crash; they surface as accuracy drops, sporadic NaNs, or garbled text.** Dedicated tests are required to catch them (Section 12).

---

# 9. When PDL Helps and When It Does Not

## 9.1 When It Helps

- Decode and small batches, where kernels run for a few to a few tens of microseconds;
- Inside CUDA Graphs (host overhead is gone, so GPU-side gaps dominate);
- The next kernel has meaningful prologue work: loading weights, prefetching TMA descriptors, initializing barriers;
- The previous kernel has a noticeable tail (its last wave does not fill all SMs).

## 9.2 When It Does Not Help or Slows Things Down

| Situation | Evidence |
| --- | --- |
| Large kernels (prefill, large GEMMs) | CCCL ~0% at 2^28 elements; FlashInfer 53 μs GEMM only 0.9% faster; llama.cpp prefill ~1.0x |
| Triggering too early on large problems | vLLM #64494: up to +22 μs at `M=8192`, so gated by size |
| Outside CUDA Graphs (eager mode) | LMDeploy #4861: eager batch 1 regressed from 14.5 μs to 16.4 μs; vLLM #64981: TTFT +3%; Section 4.8: small kernels stay CPU-launch-bound at ~2 μs with or without PDL |
| Non-PDL kernel or memset in the middle | CUTLASS #2963; vLLM #31777 (regular GEMM sitting between two LoRA kernels); CCCL made "all kernels launch with PDL or..." a performance review rule |
| Setting the attribute on older GPUs | vLLM #65059: extra CUDA Graph edge on A100 adds 0.6 to 1.1 μs per replay |
| Medium batches, certain models | vLLM #64981: FP8 models slowed by 0.9% to 1.4% at concurrency 8 |
| Over-prefetching before wait | Section 4.8: at 67 to 268 MB weights per GEMV layer, full-row prefetch slowed layers by 16% to 28% |
| Next kernel cannot fit on SM (shared memory full) | Section 4.5: only the launch-gap hiding remains (~0.45 μs) |
| `cudaMemsetAsync` on the stream | Section 4.4: gap jumps to 4.5 μs, far larger than a regular kernel boundary (~1 μs) |
| Cross-stream programmatic events directly on streams | Section 4.6: no overlap measured in eager mode; needs CUDA Graph capture |
| Interference with multi-stream overlap | SGLang #39941 disabled PDL on a small router on SM103 for +3.6%; that exact rule later slowed DeepSeek-V4-Pro by 4.5% to 5.1% (#42074) |

The last row carries a warning: **hardcoding toggles by "(architecture, specific kernel)" is brittle and can flip sign on the next model.** Prefer explainable thresholds like problem size over ad-hoc special cases.

Examples of size-based thresholds: CCCL radix sort uses PDL only for `≤ 2^24` elements; FlashAttention 3 enables it for `batch ≤ 992`; SGLang's MoE defaults to enabling PDL for `≤ 8192` tokens (`SGLANG_TRTLLM_MOE_PDL_MAX_TOKENS`).

## 9.3 How to Verify PDL Is Working

NVIDIA's Nsight Systems docs do not have a dedicated PDL section; the CuTe DSL tutorial only notes in passing that overlapped execution can be observed in `nsys`. Five methods work well in practice, with the first two being the most reliable:

1. **Inspect SASS**: run `cuobjdump -sass` and confirm `ACQBULK` is present in the secondary kernel and `PREEXIT` in the primary. This rules out missing macros where wait was never compiled in.
2. **Toggle comparison**: disable PDL via the framework's flag (e.g., `TRTLLM_ENABLE_PDL=0`) and compare decode per-token latency under CUDA Graphs.
3. **Inspect the timeline**: in Nsight Systems, check that the secondary kernel's bar on the same stream begins before the primary kernel's bar ends.
4. **Inspect graph edges**: check via `cudaGraphGetEdges` that edges have type `programmatic`. In PyTorch, `CUDAGraph(keep_graph=True)` exposes the raw graph so you can audit every boundary in one pass (Section 5.2).
5. **Add timestamps**: read `%globaltimer` inside kernels to measure directly how early the secondary kernel starts and when wait returns (Section 4.1). This is the clearest way to verify trigger placement and SM co-residency.

---

# 10. How Frameworks and Compute Libraries Use PDL

## 10.1 Inference Frameworks

| Project | Toggle | Default | Notes |
| --- | --- | --- | --- |
| **TensorRT-LLM** | Env var `TRTLLM_ENABLE_PDL`, set to `0` to disable | On for SM90+ ([#9695](https://github.com/NVIDIA/TensorRT-LLM/pull/9695), Dec 2025) | C++ standardizes on `launchWithPdlWhenEnabled`; ~41 kernel files support it across comm, norm, quantization, MoE, GEMM, attention, and top-k |
| **FlashInfer** | Per-API `enable_pdl` parameter | Mostly `None` for auto (`device_support_pdl()`: on for SM90+); off by default on `mm_bf16`, quantized RoPE, etc. | Started with an env var; switched to explicit parameters in [#1446](https://github.com/flashinfer-ai/flashinfer/pull/1446) |
| **vLLM** | No global toggle | Follows FlashInfer's auto check when calling FlashInfer; 13 built-in CUDA kernels always on; LoRA off by default | Disable LoRA PDL with `VLLM_LORA_DISABLE_PDL` |
| **SGLang** | `is_arch_support_pdl()` | On for SM90+ | `SGLANG_DEEPGEMM_PDL`; `SGLANG_TRTLLM_MOE_PDL_MAX_TOKENS=8192` |
| **PyTorch Inductor** | `TORCHINDUCTOR_ENABLE_PDL`, or `torch.compile(options={"triton.enable_pdl": True})` | Off | Auto-inserts wait and trigger during codegen (below); 8% to 11% faster on a B300 decode module, but requires a version containing fixes #199445 and #199812 (Section 5.2) |
| **TokenSpeed** | `--disable-pdl` | On for Hopper+ | When on, also sets `TORCHINDUCTOR_ENABLE_PDL=1` and `TRTLLM_ENABLE_PDL=1` if unset by the user |
| **llama.cpp** | `GGML_CUDA_PDL=0` to disable | On | ~25 kernel files; checks compiled PTX version ≥ 90 per kernel at runtime; strips `__restrict__` when PDL is on |
| **LMDeploy** | None | Always on for some TurboMind SM90 kernels; on for SM90+ in the PyTorch engine | Also calls DeepGEMM's `set_pdl(True)` |
| **ONNX Runtime** | Multiple env vars such as `ORT_ENABLE_PDL` | MoE ported from TRT-LLM off by default; some FP4 GEMVs on by default | CUDA contrib ops |
| **XLA / JAX** | `--xla_gpu_enable_pdl`, `--xla_gpu_enable_pdl_launch` | Both on | Every generated kernel waits at entry; Triton GEMM triggers between the main loop and epilogue |
| **unsloth** | None | Actively disables vLLM LoRA PDL under specific conditions | Works around vLLM [#30872](https://github.com/vllm-project/vllm/issues/30872) (`gdc_wait` interfering with CUDA Graph capture) |
| **Dynamo, Megatron-LM** | None | Not used in the inspected codebase | - |

Three designs worth highlighting:

**PyTorch Inductor: automatic insertion.** When generating a Triton kernel, Inductor analyzes the buffers it reads and writes, inserts wait before the first load or store that could conflict with the previous kernel, inserts trigger after inputs are read, and keeps only the first wait and last trigger (`torch/_inductor/codegen/triton.py`). Letting the compiler enforce correctness is far more reliable than relying on humans to remember every rule.

**TensorRT-LLM: `pdlSafe`.** `trtllm-gen` GEMMs let you specify wait per input (`mGridWaitForPrimaryA/B`). At launch, the PDL attribute is attached only if the kernel waits on at least one input (`GemmInterface.h`), preventing "launched with PDL, never waits" mismatches.

**FlashInfer: two gating styles.** Norm ops write `if enable_pdl is None or enable_pdl:`, re-checking GPU architecture even when the caller explicitly passes `True`; activation and sampling ops only auto-check when `enable_pdl is None`. Small inconsistencies like this are common in large repos, so check the call site.

## 10.2 Compute Libraries and Kernel DSLs

| Project | Uses PDL? | Toggle and Default | Notes |
| --- | --- | --- | --- |
| **CUTLASS** | Yes | Compile macro + `launch_with_pdl` arg | See Section 6 |
| **CCCL (CUB / Thrust)** | Yes | On by default for CC ≥ 9.0; `CCCL_DISABLE_PDL` to disable | Scan, merge sort, radix sort, transform, etc.; radix sort enables it only for ≤ 2^24 elements |
| **cuBLAS** | Yes | No user-facing toggle | Since CUDA 13.0 Update 1: selected cuBLAS kernels support PDL on `sm_90`+. Confirmed via graph capture on B300 + CUDA 13.4: bf16 GEMM launches with PDL (Section 5.2) |
| **NCCL** | Yes | No toggle | Since 2.27.3, symmetric-memory collectives automatically launch with PDL on CC ≥ 9.0 and driver ≥ 12.3 |
| **cuDNN frontend** | Yes | `use_pdl` on open-source CuTe DSL kernels, mostly off by default | [#1961](https://github.com/NVIDIA/cudnn-frontend/pull/1961): +0.6% to +3.5% under CUDA Graphs, bitwise identical outputs |
| **DeepGEMM** | Yes | `deep_gemm.set_pdl(True)`, off by default | ~27 kernels that only wait and never explicitly trigger |
| **DeepEP** | Yes | Always on in epilogue kernel | Initializes mbarrier before wait; comment warns against `__ldg` |
| **FlashMLA** | Yes | Always on in split-KV combine kernel | Decode kernel itself does not launch with PDL; comment notes avoiding PDL due to potential compiler bugs |
| **FlashAttention 3 / 4** | Yes (partial) | FA3 via CUTLASS compile macro; FA4 via `use_pdl` | FA3: varlen scheduler → attention, split-KV → combine |
| **quack** | Yes | GEMM defaults to `use_pdl=True` | Wait and trigger placement matches CUTLASS C++ |
| **ThunderKittens** | Yes | `Config::USE_PDL`, off by default | B200/B300 mxfp8/nvfp4 GEMMs |
| **TileLang** | Yes | Compiler attaches launch attribute only to kernels containing `T.pdl_sync()` | Prevents "attribute without wait" by design |
| **Mirage MPK** | Partial | Static megakernel has hooks, generated launch code omits the attribute | Persistent MPK: does not support PDL |
| **TransformerEngine** | No | Added then reverted | See Section 8 |
| **TensorRT (standalone), MSCCL++, NVSHMEM, Liger-Kernel** | Not found | - | No evidence of PDL usage found in public code or docs |

**CCCL's numbers are the clearest demonstration.** The same PDL change speeds up 2^16-element merge sort by 16%, scan by 19.5%, and radix sort by 16%, while showing near-zero difference at 2^28 elements. It illustrates the fixed-overhead-savings property cleanly.

**NCCL and cuBLAS are already using PDL behind the scenes.** Your kernel may sit immediately before or after a PDL kernel with no knob to turn it off. That reinforces the core rule: **if your kernel launches with PDL, it must call wait.**

## 10.3 End-to-End Example: GEMM Preloading Weights After AllReduce

TRT-LLM's low-latency DeepSeek-R1 [tech blog](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog01_Pushing_Latency_Boundaries_Optimizing_DeepSeek-R1_Performance_on_NVIDIA_B200_GPUs.md) describes a clean real-world pairing:

- The fused AllReduce kernel has a template parameter `TriggerCompletionAtEnd` choosing whether to trigger at the end or immediately after wait;
- Multiple TRT-LLM models (such as `modeling_gpt_oss.py` and `modeling_nemotron_h.py`) deliberately pass `trigger_completion_at_end=False`. A comment in AutoDeploy explains why: `"PDL early trigger: fire launch-completion before the reduce loop so the next projection GEMM's weight-load prologue overlaps the AR tail"` ([`trtllm_dist.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/73ee6b0b197a/tensorrt_llm/_torch/auto_deploy/custom_ops/distributed/trtllm_dist.py), at the version inspected; the file moved in later `main`);
- The blog notes that the following `Fuse_A_GEMM` prefetches most of its weights into shared memory via PDL, overlapping with the one-shot AllReduce.

Breaking down why this works:

1. AllReduce is communication-bound while GEMM weight loading is memory-bandwidth-bound, so they contend less and overlap cleanly;
2. Weights are constant during inference, so loading them before wait is safe;
3. The GEMM calls wait before reading the AllReduce output (activations), preserving correctness.

This maps directly onto the official pattern from Section 6: **load immutable data before wait, read dependent data after wait, and have the primary kernel trigger early.**

---

# 11. Other Hardware Vendors and Alternatives

## 11.1 Do Other Vendors Have Something Similar

| Vendor | Conclusion | Evidence |
| --- | --- | --- |
| AMD (ROCm / HIP) | **No device-side equivalent** | HIPIFY's CUDA-to-HIP mapping table marks `cudaLaunchAttributeProgrammaticStreamSerialization` and `cudaLaunchAttributeProgrammaticEvent` as unsupported; device functions like `cudaGridDependencySynchronize` have no mapping; HIP's launch attribute enum does not include them. HIP defines a programmatic graph edge enum, but using it during capture returns "unsupported," making it an API placeholder only. |
| Intel (Level Zero) | Not found | No related APIs in `ze_api.h` (v1.35.0) |
| Google TPU / XLA | No equivalent mechanism found | XLA on TPU compiles and fuses computation into whole programs instead |
| Huawei Ascend, Apple Metal | Unverified | No reliable official documentation obtained; no conclusion drawn |

AMD does have a related but distinct feature: the launch attribute `hipLaunchAttributeExtDynDataPrefetch`, which prefetches data into L2 before a kernel runs. Its goal resembles CUTLASS example 63's weight prefetch, but it is host-initiated and involves no cross-kernel overlap, so it is not an AMD equivalent of PDL.

**Implication for framework design**: if your framework supports both NVIDIA and AMD, PDL code must be cleanly removable as a unit, and correctness must never depend on it being enabled.

## 11.2 Alternatives

| Approach | How It Addresses the Same Problem | Relationship to PDL |
| --- | --- | --- |
| Kernel fusion | Removes the boundary entirely | Complementary; fuse first where feasible |
| Persistent GPU megakernel | Launches one kernel for the entire forward pass and schedules tasks internally | More thorough, much higher engineering cost |
| Stream-K | Fixes the final partial wave **inside a single GEMM** | Different level: Stream-K addresses intra-kernel tails, PDL addresses inter-kernel boundaries |
| CUDA Graphs | Removes host-side launch overhead | Complementary; officially supported together |

Two megakernel projects evaluate PDL directly:

- Hazy Research's [No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) (May 2025) notes that PDL still introduces unnecessary stalls because `cudaGridDependencySynchronize` is very coarse: attention must wait until all Q, K, and V finish rather than starting each head as soon as it is ready. On H100 they measured ~2.1 μs per stream launch and ~1.3 μs under CUDA Graphs.
- [Mirage Persistent Kernel (MPK)](https://arxiv.org/abs/2512.22219) notes that adopting PDL requires heavy engineering effort because it fundamentally alters kernel structure and control flow.

## 11.3 Limitations of PDL and What Comes Next

Both papers point to the same limitation: **PDL's wait is grid-wide.** The secondary kernel must wait for every block of the primary kernel to finish, even when each block only needs a small tile of the output.

NVIDIA is working in that direction as well. The [Rubin architecture blog](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/) includes a diagram contrasting Blackwell's "bulk triggering" with Rubin's "tile-level triggering." At the time of writing, no public programming API for tile-level triggering has been published, so I only note the direction here without speculating further.

---

# 12. Advice for Framework Designers

If you design or maintain an inference framework, here are the practices distilled from the projects above.

**1. Structure toggles in three layers.**

- Global switch: one environment variable or CLI flag to turn PDL off everywhere (`TRTLLM_ENABLE_PDL=0`, `GGML_CUDA_PDL=0`, `--disable-pdl`, `CCCL_DISABLE_PDL`);
- Architecture check: attach the launch attribute only when compute capability ≥ 9.0 (avoiding the extra CUDA Graph edge on older GPUs); an even stricter approach checks the kernel's actual compiled PTX version (as llama.cpp does);
- Per-kernel check: whether this kernel is "PDL-safe" and whether the problem size falls in the range where PDL helps.

**2. Bind the launch attribute to the presence of wait in the kernel instead of configuring them separately.** This is the single most important design rule. Three proven approaches:

- TileLang: the compiler attaches the launch attribute only if the kernel contains `pdl_sync`;
- TRT-LLM `trtllm-gen`: launches with PDL only if the kernel waits on at least one input (`pdlSafe`);
- PyTorch Inductor: inserts wait automatically based on read/write analysis.

The anti-pattern is letting the caller control the launch attribute while someone else (or a separate compile macro) controls whether wait is inside the kernel. The moment the two drift out of sync, you get bugs like TRT-LLM #9530.

**3. Document three things at the top of every PDL kernel**: which data is read before wait and why it is immutable while the previous kernel runs; where trigger is placed and why; and whether `__restrict__` or `__ldg` is used anywhere. None of these are obvious from reading the body, and they are the first things to check when debugging.

**4. Write dedicated correctness tests.** FlashInfer's `tests/test_helpers/pdl.py` on `main` shows a strong pattern: write a "late-write" producer kernel that triggers right at entry, spins for a while, and writes its output at the very end. Any consumer that reads before wait is guaranteed to see stale data. Combined with NaN sentinel values (prefilling the output buffer with NaN), this reliably catches pre-wait reads. PyTorch's `test_pdl_mutation` uses a similar idea. Sections 4.1, 5.1, and 5.3 give CUDA C++, Triton, and CuTe DSL versions of this test; on B300, pre-wait read bugs reproduce 96% to 100% of the time. **Be sure to include the A → B → C chain case where B does not read A**: PyTorch #199166 only surfaces under that pattern.

**5. Put SASS checks in CI.** Run `cuobjdump -sass` on critical kernels to confirm `ACQBULK` is present and dependent `LDG` instructions appear after it.

**6. Judge performance end to end.** Compare decode per-token latency with PDL on versus off under CUDA Graphs across low, medium, and high concurrency. Single-kernel speedups do not guarantee end-to-end gains, and medium batches can regress.

**7. Gate by problem size, not by "(architecture, specific kernel)" exceptions.** Ad-hoc exceptions can invert on a different model (SGLang #39941 → #42074).

**8. Audit "PDL coverage" using CUDA Graph edges.** Capture one decode step as a graph, measure the share of kernel-to-kernel edges that are programmatic, and list the kernel names on both ends of every default edge. Default edges show exactly where the PDL chain breaks (memsets, library calls, or non-PDL kernels), making this the fastest way to see what to optimize next (Section 5.2).

**9. Cap and tune pre-wait prefetching.** Follow CUTLASS example 63 by exposing prefetch volume and trigger timing as tunable parameters and fitting them to end-to-end runtime. On B300, the exact same prefetch strategy sped up small layers by 31% and slowed large layers down by 28% (Section 4.8).

**10. Check semantics before using cross-stream or advanced graph features.** Programmatic events may not overlap in eager mode; launch completion events and default-type `LaunchCompletion` ports provide no data guarantee (Sections 4.6 and 4.7). If your framework wraps these, expose an interface that only allows the `Programmatic` dependency type for data edges.

```mermaid
flowchart TD
    A{"GPU compute capability >= 9.0?"} -- No --> X["Do not add PDL attribute<br/>No speedup, adds an extra edge in CUDA Graphs"]
    A -- Yes --> B{"Short kernel surrounded by short kernels?<br/>(a few to tens of μs, e.g. decode)"}
    B -- No --> Y["Gains are usually small<br/>Measure end-to-end first; consider a size threshold"]
    B -- Yes --> C{"Worthwhile work before wait?<br/>(weights, TMA descriptors, barrier init)"}
    C -- No --> D["Still worth enabling: hides part of the launch gap"]
    C -- Yes --> E["Enable"]
    D --> F["Check: kernel calls wait; dependent reads are after wait;<br/>no __restrict__ or __ldg on dependent data; ACQBULK present in SASS"]
    E --> F
```

---

# 13. Checklist

**Inside the Kernel**

- [ ] Every kernel launched with PDL calls wait, even if it does not read the previous kernel's outputs
- [ ] Every read of the previous kernel's outputs (including scalars read through pointers) happens after wait
- [ ] Data read before wait is genuinely immutable throughout inference (not freshly allocated each step)
- [ ] No buffer that the previous kernel may still be reading is written before wait
- [ ] In warp-specialized kernels, every warp role that reads dependent data calls wait
- [ ] Neither `__restrict__` nor `__ldg` is used when loading dependent data
- [ ] Hand-written inline assembly includes `::: "memory"`
- [ ] No logic makes the primary kernel wait on the secondary kernel
- [ ] Pre-wait prefetching is capped and backed by measurements
- [ ] In Triton kernels, wait sits before the loop, not inside a pipelined loop

**Compilation and Launch**

- [ ] Device-side calls are guarded with `__CUDA_ARCH__ >= 900` in multi-arch builds
- [ ] CUTLASS builds define `CUTLASS_ENABLE_GDC_FOR_SM90` / `CUTLASS_ENABLE_GDC_FOR_SM100`
- [ ] Launch attribute is attached only when compute capability ≥ 9.0
- [ ] A global disable switch exists
- [ ] Custom PyTorch extensions launch on `at::cuda::getCurrentCUDAStream()`
- [ ] Launch completion events and default-type `LaunchCompletion` ports are never relied on for data visibility
- [ ] When using Inductor's `triton.enable_pdl`, the PyTorch build includes fixes #199445 and #199812

**Verification**

- [ ] SASS contains `ACQBULK` (wait) and `PREEXIT` (trigger)
- [ ] Late-write correctness tests pass, including A → B → C where B does not read A
- [ ] CUDA Graph edges have been inspected so you know where the chain breaks
- [ ] End-to-end CUDA Graph comparisons (PDL on vs. off) cover small, medium, and large concurrency
- [ ] When adjacent to another library's kernels, both sides follow "wait before read"

---

# 14. FAQ

**Q: Which kernel gets the launch attribute?**

The next (secondary) kernel. It means "allow me to overlap with the kernel ahead of me."

**Q: If the previous kernel writes data after calling trigger, will the next kernel see it after wait?**

Yes. Wait waits until the previous kernel finishes completely and all its writes are visible. Trigger placement affects only performance.

**Q: Is it okay to skip calling trigger?**

Yes, correctness is unaffected. It is equivalent to triggering when each block exits, leaving less overlap. DeepGEMM does this, and on B300 it still saves ~0.4 μs of launch gap (Section 4.2).

**Q: Does every kernel need to support PDL?**

No, though longer unbroken chains help more. Putting a regular kernel between two PDL kernels removes overlap at that boundary. Conversely, any kernel launched with PDL must call wait.

**Q: Does every thread have to call trigger?**

No. One thread per block calling trigger is enough to trigger that block (verified on B300, Section 4.2), but every block must trigger.

**Q: What if the previous kernel is in a closed-source library I cannot edit, so it never triggers? Can I still overlap?**

Yes, in two ways. First, not triggering still acts like triggering on exit, which hides the launch gap. Second, if you build the CUDA Graph manually, you can connect them with a `LaunchCompletion` port + `Programmatic` type edge: the next kernel can launch as soon as all blocks of the previous kernel start executing, while wait remains valid (Section 4.7). Your secondary kernel still has to call wait itself, and watch for early SM contention.

**Q: Can PDL work across streams?**

Yes, via `cudaLaunchAttributeProgrammaticEvent`. On B300, however, I measured zero overlap when used directly on streams; overlap only appeared once captured into a CUDA Graph (Section 4.6). Do not confuse it with `cudaLaunchAttributeLaunchCompletionEvent`, which is invisible to wait.

**Q: How is PDL different from multi-stream concurrency?**

Multi-stream concurrency runs two **independent** kernels simultaneously. PDL pulls forward the data-independent parts of two **dependent** adjacent kernels on the same stream.

**Q: Is there any harm in leaving PDL enabled on older GPUs?**

Functionally no, because the attribute is silently ignored (verified locally). However, CUDA Graphs still record an extra dependency edge costing ~1 μs per replay (vLLM #65059), so check the architecture before attaching the attribute.

**Q: Why do some code comments claim "wait returns as soon as trigger is called"?**

That is a widespread misconception that contradicts both the official documentation and the PTX specification. See Section 2.5.

**Q: Can PDL let attention start as soon as some Q, K, V heads finish computing?**

No. PDL wait operates at grid granularity, waiting for every block of the previous kernel to finish. That is why megakernel papers criticize it as too coarse, and why NVIDIA's Rubin architecture moves toward tile-level triggering (Section 11.3).

---

# References

**Official Documentation**

- CUDA Programming Guide, PDL chapter: <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html>
- CUDA Programming Guide, launch configuration: <https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-host-programming.html>
- CUDA Graphs (edge data): <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html>
- PTX ISA, `griddepcontrol`: <https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol>
- CUDA Runtime API types (launch attributes): <https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html>
- cuBLAS patch release notes: <https://docs.nvidia.com/cuda/cublas-patch-release-notes/index.html>
- Triton `gdc_wait`: <https://triton-lang.org/main/python-api/generated/triton.language.extra.cuda.gdc_wait.html>
- Benchmark environment NGC PyTorch container: <https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch> (`26.10-py3`)

**Official CUTLASS Examples**

- PDL documentation: <https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/dependent_kernel_launch.md>
- `include/cutlass/arch/grid_dependency_control.h`
- `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp`, `sm100_gemm_tma_warpspecialized.hpp`
- Example 63 (weight prefetch): <https://github.com/NVIDIA/cutlass/tree/main/examples/63_hopper_gemm_with_weight_prefetch>
- Example 93 (low-latency GQA): `examples/93_blackwell_low_latency_gqa/`
- CuTe DSL tutorial: <https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/dsl_tutorials/programmatic_dependent_launch.py>
- CuTe DSL events tutorial: <https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/dsl_tutorials/launch_completion_and_programmatic_events.py>

**NVIDIA Blogs**

- Llama 4 Maverick: <https://developer.nvidia.com/blog/blackwell-breaks-the-1000-tps-user-barrier-with-metas-llama-4-maverick/>
- MoE inference on Blackwell: <https://developer.nvidia.com/blog/delivering-massive-performance-leaps-for-mixture-of-experts-inference-on-nvidia-blackwell/>
- Rubin architecture: <https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/>
- TRT-LLM tech blog 1 (DeepSeek-R1 low latency): <https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog01_Pushing_Latency_Boundaries_Optimizing_DeepSeek-R1_Performance_on_NVIDIA_B200_GPUs.md>

**Framework Source Code**

- TensorRT-LLM: `cpp/tensorrt_llm/common/envUtils.h` (`launchWithPdlWhenEnabled`), `envUtils.cpp` (`getEnvEnablePDL`)
- FlashInfer: `flashinfer/utils.py` (`device_support_pdl`), `include/flashinfer/norm.cuh`, `tests/test_helpers/pdl.py` (`main`)
- SGLang: `python/sglang/kernels/jit/include/sgl_kernel/utils.cuh` (`LaunchKernel::enable_pdl`), `python/sglang/srt/environ.py`
- PyTorch: `torch/_inductor/config.py` (`TORCHINDUCTOR_ENABLE_PDL`), `torch/_inductor/codegen/triton.py`; issue [#199166](https://github.com/pytorch/pytorch/issues/199166), fixes [#199445](https://github.com/pytorch/pytorch/pull/199445), [#199812](https://github.com/pytorch/pytorch/pull/199812)
- Triton: [#11905](https://github.com/triton-lang/triton/issues/11905), [#11906](https://github.com/triton-lang/triton/pull/11906); `python/triton/language/extra/cuda/gdc.py`
- llama.cpp: `ggml/src/ggml-cuda/common.cuh`
- CCCL: <https://github.com/NVIDIA/cccl> (`_CCCL_PDL_GRID_DEPENDENCY_SYNC`, `CCCL_DISABLE_PDL`)
- XLA: `xla/debug_options_flags.cc` (`xla_gpu_enable_pdl`)
- DeepGEMM: <https://github.com/deepseek-ai/DeepGEMM>; DeepEP: <https://github.com/deepseek-ai/DeepEP>; FlashMLA: <https://github.com/deepseek-ai/FlashMLA>
- TileLang: `tilelang/cuda/language/pdl.py`
- HIPIFY: <https://github.com/ROCm/HIPIFY>

**Alternatives and Papers**

- Hazy Research, No Bubbles: <https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>
- Mirage Persistent Kernel: <https://arxiv.org/abs/2512.22219>
- Stream-K: <https://arxiv.org/abs/2301.03598>

---
title: "Autotune Design Guide for LLM Inference Frameworks: Best Practices and Practical Design Decisions"
date: 2026-11-02
categories: [LLM, optimization]
tags: [autotune, kernel, GEMM, MoE, AllReduce, CUDA-Graph, tensorrt-llm, flashinfer, vllm, sglang, pytorch, triton, helion, tensorrt, xla, nccl]
description: "A practical guide for inference framework developers comparing autotune designs across TensorRT-LLM, FlashInfer, vLLM, SGLang, PyTorch, Triton, Helion, TensorRT, XLA, TVM, DeepGEMM, and NCCL. Organizes the design space into ten decisions (when to tune, bucketing, accurate timing, correctness, multi-GPU consistency, persistence, and more), with step-by-step guides for adding tunable operators and strategies plus a launch checklist."
mermaid: true
---

This guide is written for developers designing or maintaining LLM inference frameworks, especially those new to kernel tuning. After reading it, you should be able to answer three questions:

1. How mainstream inference frameworks and compilers implement autotune today.
2. What decisions you must make when designing an autotune system, and what pitfalls come with each one.
3. How to add a new tunable operator or a new tuning strategy to a framework in practice.

Whenever a claim about a framework maps to source code or official documentation, this guide cites the file path or link. Code versions surveyed:

| Project | Version | Date |
| --- | --- | --- |
| TensorRT-LLM | `73ee6b0b19` | 2026-08-31 |
| vLLM | `8e92248f79` | 2026-08-31 |
| SGLang | `8bb776dc48` | 2026-08-30 |
| PyTorch | `66bec7c1d3b` | 2026-08-31 |
| FlashInfer | 0.6.18 (pip package) | N/A |
| Triton / Helion / TileLang / DeepGEMM | GitHub `main` | 2026-10 to 2026-11 |

These projects move fast. Specific defaults, function names, and environment variables may have changed by the time you read this. **The design principles matter more than the exact numbers.**

---

# 0. Summary First: Ten Key Takeaways

If you only have five minutes, read this section. Every point is expanded below.

1. **Pay the tuning cost before serving starts.** Either tune offline and ship the results with the code, or finish tuning during server startup. Never make the first real request absorb tuning latency.
2. **Finish tuning before CUDA Graph capture.** CUDA Graph freezes whichever kernel was selected at capture time. Changing the selection afterward will not update the captured graph.
3. **"At tuning time" and "at serving time" must land in the same shape bucket.** Writing to the table and looking up from it must share the same mapping function. This is the most subtle and common source of bugs.
4. **The fastest candidate is not always correct.** Autotune compares speed only and does not check outputs. Either filter out known bad candidates ahead of time or run numerical checks during tuning.
5. **If a candidate crashes, record it as "infinitely slow" and continue.** Never let tuning prevent the server from starting.
6. **All GPUs must pick the same result.** Measurement is noisy, so independent per-GPU tuning can pick different kernels. At best this causes performance jitter; at worst communication mismatches hang the entire service.
7. **Put everything that affects the result into the cache key**: GPU model, library versions, data type, quantization scheme, and parallelism configuration. Verify metadata on load and discard mismatches.
8. **Input data distribution affects timing results.** All-zero or uniform random inputs produce wrong conclusions for MoE, sparse, and early-exit operators.
9. **Not everything is worth benchmarking.** Where rules or cost models compute near-optimal answers (DeepGEMM, MLC-LLM's DLight), rules are simpler and more stable.
10. **Make tuning results visible, reproducible, and toggleable.** Log them, support exporting and pinning them, and provide a single switch to turn autotune off and fall back to defaults.

---

# 1. What Problem Autotune Solves

## 1.1 A Concrete Example

Suppose a model has a linear layer with weight shape `[7168, 2048]` and `M` input tokens.

- During decode, `M` may be only 1 to 64. Compute is small, and the bottleneck is reading weights from GPU memory. Small tiles work better, or even splitting the K dimension across multiple blocks in parallel (split-K) so more SMs read weights at the same time.
- During prefill, `M` may be 8192. Compute is heavy, so large tiles and multi-stage pipelines work better to keep Tensor Cores saturated.

Libraries such as CUTLASS, cuBLASLt, and Triton generate dozens to hundreds of differently configured kernels for the same matrix multiplication. **Which one is fastest depends on the shape, data type, GPU model, and even the data left in L2 by surrounding kernels.** You can build an analytical model in theory, but models rarely stay accurate everywhere.

The naive approach is a chain of `if` statements:

```python
if m <= 16:
    kernel = small_tile_splitk
elif m <= 256:
    kernel = medium_tile
else:
    kernel = large_tile
```

The problem is that these thresholds were guessed on one GPU and one software version. Swap the GPU, upgrade CUDA, or change the model dimensions, and the thresholds can go wrong without anyone noticing.

Autotune takes a direct approach: **run the candidates on real hardware, record which one is fastest for each shape, and look it up later.**

## 1.2 Terminology

Different frameworks name the same concepts differently. This guide uses the following terms consistently:

| Term in this guide | Meaning | Names across frameworks |
| --- | --- | --- |
| **Candidate** | A concrete implementation or configuration that can be chosen | tactic (TRT-LLM / FlashInfer / TensorRT), config (Triton / Helion), algo (cuBLASLt), solution (TunableOp), choice (Inductor) |
| **Runner** | An object that can execute a family of candidates | runner (TRT-LLM / FlashInfer), ChoiceCaller (Inductor) |
| **Search space** | The set of all candidates | valid tactics, configs |
| **Shape bucket** | Mapping infinitely many real shapes to a finite set of representative values | bucket, profile, `key` (Triton) |
| **Cache key** | The index used to look up which candidate won last time | cache key, file key |
| **Measurement** | Actually timing execution on the GPU | profiling, benchmark, timing |
| **Fallback** | The default implementation used on a cache miss | fallback, `tactic=-1`, default config |

## 1.3 What Autotune Actually Selects

Selections fall into four categories of increasing difficulty and impact:

| Category | Examples | Representative systems |
| --- | --- | --- |
| (1) Intra-kernel parameters | tile size, pipeline stages, warp count, cluster shape | Triton config, CUTLASS tactic, Helion config |
| (2) Different implementations of the same operator | cuBLAS vs. CUTLASS vs. Triton; trtllm-gen vs. XQA for MLA decode | Inductor template selection, FlashInfer multi-runner, TRT-LLM multi-runner |
| (3) Algorithm variants | split-K on/off, swap-AB on/off, one-shot vs. two-shot AllReduce | FlashInfer low-M GEMM, TRT-LLM AllReduce |
| (4) System-level parameters | TP/EP partitioning, batch size caps, prefill/decode disaggregation | vLLM `auto_tune`, NVIDIA AIConfigurator |

This guide focuses on categories (1) through (3), which make up operator-level autotune. Category (4) is covered briefly in Section 3.6; its nature is very different because a single measurement is a full load test measured in minutes.

---

# 2. Where Autotune Happens in an Inference Framework

A modern inference framework usually runs several autotune layers at the same time, independently of one another:

```mermaid
flowchart TB
    A["Serving parameter layer<br/>TP / EP / batch limits / P-D disaggregation<br/>vLLM auto_tune, AIConfigurator"] --> B
    B["Framework dispatch layer<br/>Choose attention / MoE / GEMM backend<br/>TRT-LLM AutoTuner, FlashInfer AutoTuner"] --> C
    C["Kernel library layer<br/>CUTLASS tactic / cuBLASLt algo / Triton config<br/>Triton autotune, TunableOp, Inductor"] --> D
    D["Communication library layer<br/>NCCL algorithm / protocol<br/>NCCL internal cost model + tuner plugin"]
    E["Compiler layer<br/>TensorRT builder, XLA, Inductor, TVM"] -.-> C
```

A few notes on this stack:

- **Layers barely coordinate with each other.** For example, Triton configs tuned at compile time by Inductor and GEMM tactics tuned at startup by FlashInfer each manage their own scope with no joint optimization.
- **Higher layers cost more per measurement.** A kernel-level measurement takes microseconds to milliseconds, while a serving-parameter measurement is a multi-minute load test. Higher layers therefore rely much more on offline search and cost models.
- **Every layer should be independently toggleable.** When something breaks or slows down, you need a clean way to verify whether autotune picked poorly.

---

# 3. Survey of Industry Approaches

Below, existing designs are grouped into five categories by **when** selection happens. Grouping by timing is more useful than grouping by framework because systems in the same category face the same problems and pitfalls.

## 3.1 Tune Offline and Ship Results with the Code

**Approach**: Developers run tuning scripts on target GPUs (for hours to days) and commit the results as JSON or CSV files into the repository. Users simply look up the table after installing the package.

**Examples**:

- **Triton fused MoE in vLLM / SGLang**. The filename itself is the cache key, such as `E=256,N=128,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128,128].json`, and the file stores `{M: config}`. The main vLLM directory contains 332 such files (`vllm/model_executor/layers/fused_moe/configs/`), generated by `benchmarks/kernels/benchmark_moe.py`.
- **SGLang separates directories by Triton version**: 8 directories from `configs/triton_3_1_0/` to `configs/triton_3_7_1/`. Different Triton versions can emit very different machine code for the same config, changing which config wins. The trade-off is diluted coverage in each version directory; uncovered shapes fall back to heuristic defaults.
- **Helion kernels in vLLM**. Pre-tuned configs live under `vllm/kernels/helion/configs/<kernel>/<platform>.json` (for example `nvidia_h100.json`). At runtime, `PresetConfigSearch` replaces Helion's searcher and directly returns the pre-tuned config. Shape buckets align with CUDA Graph capture sizes.
- **PyTorch TunableOp offline mode**: The first pass only records encountered GEMMs (`PYTORCH_TUNABLEOP_RECORD_UNTUNED=1`), and a second offline pass tunes them to produce `tunableop_results*.csv`.
- **AMD AITER and hipBLASLt**. AITER ([ROCm/aiter](https://github.com/ROCm/aiter)) manages results with paired CSVs: set `AITER_TUNE_GEMM=1` to record seen shapes into `*_untuned_*.csv`, then run the tuning script to produce `*_tuned_*.csv`. For example, `bf16_tuned_gemm.csv` keys on `gfx`, CU count, and `M/N/K`, recording the library (`libtype`), solution, and split-K choice. hipBLASLt has its own "record shapes -> offline bench -> runtime override with `HIPBLASLT_TUNING_OVERRIDE_FILE`" flow, and explicitly notes that solution IDs cannot be reused across library versions or GPU architectures ([docs](https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/how-to/how-to-use-hipblaslt-offline-tuning.html)).
- **AllReduce threshold tables**. vLLM and SGLang do not benchmark AllReduce implementations at runtime; they use fixed thresholds measured offline. For example, vLLM's `CUSTOM_ALL_REDUCE_MAX_SIZES` (`vllm/distributed/device_communicators/all_reduce_utils.py`) sets the maximum message size for custom AllReduce by SM version and TP size: on SM90, TP2/4/6/8 are 64MiB / 32MiB / 512KiB / 256KiB; on SM100, they are 2 / 2 / 1 / 1 MiB. SGLang uses a single `_MAX_CAR_SIZE` (8MiB on CUDA). On the C++ side, TRT-LLM keeps an `AllReduceBestStrategyTable` (indexed by SM × TP × fusion type × hidden size × token count), code-generated from offline measurements by `tests/scripts/allreduce_perf/allreduce_heuristic_code_gen.py`.

**Pros**: Zero startup overhead for users; results can be reviewed and diffed; offline tuning can afford long, thorough searches.

**Cons**: Covers only the (model, GPU, version) combinations developers tuned. Uncovered cases silently fall back to defaults, often with a large performance drop that users never notice.

**Watch out for lookup rules**: vLLM and SGLang look up `M` by nearest neighbor (`min(configs.keys(), key=lambda x: abs(x - M))`, `fused_moe.py:1447`), whereas TRT-LLM and FlashInfer floor to the lower bucket. For `M=200` with buckets `{128, 256}`, the former selects `256` and the latter selects `128`. Both rules are reasonable, but your framework must pick one explicitly and your tuning scripts must emit data under the exact same rule.

## 3.2 Benchmark Live at Server Startup

**Approach**: After loading the model, the server runs several dummy forward passes. During those passes, each tunable operator benchmarks its candidates and writes the winners to an in-process cache (optionally persisted to disk). Real requests afterward only perform table lookups.

**Examples**:

- **TensorRT-LLM `AutoTuner`** (`tensorrt_llm/_torch/autotuner.py`, 2079 lines). Runs warmup inside `with self.no_cuda_graph(), autotune(cache_path=...)` at startup (`pyexecutor/model_engine.py:2042`), with the cache path set by `TLLM_AUTOTUNER_CACHE_PATH`. On an inference cache miss, it returns `(runners[0], -1)`, where `-1` tells the underlying library to pick its own default.
- **FlashInfer `AutoTuner`**: Originally forked from TRT-LLM with a nearly identical interface (`TunableRunner` / `TuningConfig` / `choose_one`), and later extended with several practical features covered in Section 4.
- **vLLM and SGLang invoking FlashInfer's autotuner**: vLLM calls `flashinfer_autotune()` in `vllm/model_executor/warmup/kernel_warmup.py`; SGLang calls `python/sglang/srt/model_executor/runner/flashinfer_autotune.py`. Both add wrapper logic for multi-GPU consistency, cache paths, and enable/disable policies.

**Pros**: Automatically adapts to the active GPU, model, and parallelism setup without having to pre-cover every combination.

**Cons**: Slower startup (tens of seconds to several minutes); dummy inputs may not resemble real traffic; requires extra work for multi-GPU consistency.

## 3.3 Benchmark at Compile Time

**Approach**: When a model is compiled into an execution plan, the compiler benchmarks candidates for each operator or fused block and stores the winners in the compiled artifact or a separate cache file.

**Examples**:

- **TensorRT builder**. While building an engine, TensorRT times the available tactics for each layer, picks the fastest, and stores results in a timing cache. `builderOptimizationLevel` ranges from 0 to 5 (default 3): level 0 takes the first working tactic and skips the timing cache; levels 1 and 2 rank candidates with heuristics and time only the top few; levels 4 and 5 compile dynamic kernels and compare them against static ones. Timing cache rules are strict: the header records CUDA device properties and rejects mismatches unless explicitly ignored; merging two caches requires the exact same TensorRT version; official guidance recommends treating cache files as executable build inputs and keeping `ignore_mismatch=False` ([NvInfer.h](https://raw.githubusercontent.com/NVIDIA/TensorRT/main/include/NvInfer.h), [Optimization Guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)). `kERROR_ON_TIMING_CACHE_MISS` fails the build on any cache miss to guarantee that online builds strictly reuse offline results. `IAlgorithmSelector`, formerly used for manual overrides, was deprecated in 10.8 in favor of an editable timing cache (`kEDITABLE_TIMING_CACHE`) so users can edit cache entries directly to pin a layer's tactic. TensorRT 11's `trtexec` also adds global build-route tuning (`--tuneBuildRoutes`), searching over builder-internal option combinations above per-layer tactics, with accuracy gating via `--loadRefOutputs` and `--accuracyThreshold` ([trtexec README](https://raw.githubusercontent.com/NVIDIA/TensorRT/main/samples/trtexec/README.md)).
- **XLA GPU** (JAX's backend). `xla_gpu_autotune_level` defaults to 4, with help text `"0 = off; 1 = on; 2 = on+init; 3 = on+init+reinit; 4 = on+init+reinit+check"`, where level 4 validates outputs. The cache key combines the device description string, normalized HLO, and a version number; the device description includes compute capability, SM count, GPU clock, memory bandwidth, L2 size, and cuDNN version ([autotune_cache_key.cc](https://github.com/openxla/xla/blob/main/xla/service/gpu/autotuning/autotune_cache_key.h)). Results can be exported and imported via `xla_gpu_dump_autotune_results_to` and `xla_gpu_load_autotune_results_from`. When JAX's persistent compilation cache is enabled, autotune results are stored alongside it by default.
- **PyTorch Inductor** (`torch.compile(mode="max-autotune")`). For `mm`, `bmm`, `conv`, and similar ops, compares ATen (cuBLAS), Triton templates, and CUTLASS templates. The default Triton GEMM search space is roughly twenty hand-picked configs, while `EXHAUSTIVE` expands to thousands and pushes compile time into hours. Timing uses `InductorBenchmarker`, returning the minimum by default (`return_mode="min"`, `torch/_inductor/runtime/benchmarking.py`). Because CUTLASS candidates can corrupt the CUDA context, they are benchmarked in a subprocess, falling back to ATen if all fail.
- **TVM MetaSchedule**: Combines evolutionary search with an XGBoost cost model to cut down real hardware measurements. Official docs suggest 200 to 500 trials per task, saving results to a JSON database.

**Pros**: Compile once, run many times; can optimize jointly with operator fusion (since fusion changes the optimal tile).

**Cons**: Long compile times; shapes must be roughly known at compile time, and dynamic shapes require extra handling.

## 3.4 Benchmark on First Invocation

**Approach**: The first time a given shape appears, benchmark all candidates on the spot and cache the winner.

**Examples**:

- **Triton `@triton.autotune`**. The cache key consists of the parameter values listed in `key=[...]` plus the dtypes of all tensor arguments. Results live in process memory by default; setting `cache_results=True` or `TRITON_CACHE_AUTOTUNING=1` enables disk caching (keyed by Triton version, target hardware, kernel source, and all candidate configs). Note: if any config attaches a `pre_hook`, disk caching is disabled because hook functions cannot be serialized.
- **`torch.backends.cudnn.benchmark = True`**: Tries all cuDNN algorithms the first time a convolution sees a new shape.
- **TunableOp online mode**: `PYTORCH_TUNABLEOP_ENABLED=1` with `TUNING=1`.

**Pros**: Simplest to implement; only benchmarks shapes that actually occur.

**Cons**: **An anti-pattern for online serving.** Batch sizes in inference servers change continuously, so every newly encountered shape stalls a live request for tens to hundreds of milliseconds. For this reason, vLLM offers `VLLM_TRITON_FORCE_FIRST_CONFIG=1`, which picks the first config and skips benchmarking to keep startup fast and deterministic.

## 3.5 Skip Benchmarking: Compute Directly with Rules or Cost Models

**Approach**: Given hardware parameters (SM count, shared memory size, L2 bandwidth) and the problem shape, compute the configuration directly with formulas or rules.

**Examples**:

- **DeepGEMM**: Performs zero runtime benchmarking. `get_best_config` enumerates candidate layouts and ranks them with a cost model. On SM90, the model is roughly `num_cycles = max(L1_cycles, L2_cycles) / wave_efficiency`, where `wave_efficiency = num_blocks / (num_waves * num_sms)`; source comments explain that HBM bandwidth and total compute are identical across candidates, so only L1/L2 are modeled. On SM100, it uses an ordered list of rules: single wave is always better -> multicast is better -> fewer waves -> higher utilization in the last wave -> smaller tile ([heuristics/sm90.hpp](https://github.com/deepseek-ai/DeepGEMM/blob/main/csrc/jit_kernels/heuristics/sm90.hpp), [sm100.hpp](https://github.com/deepseek-ai/DeepGEMM/blob/main/csrc/jit_kernels/heuristics/sm100.hpp)).
- **MLC-LLM switching from a tuning database to rule-based scheduling**. Early MLC-LLM stored a MetaSchedule tuning database (`log_db/`) per model. In August 2023, [PR #670](https://github.com/mlc-ai/mlc-llm/pull/670) deleted all databases and moved to TVM's DLight rule-based schedules. The PR notes no performance regressions on Llama2-7B and RedPajama-3B across RTX 4090 and M1 Max, and RedPajama-3B actually got faster because some database entries were suboptimal. TVM docs describe DLight as compiling in seconds with strong performance on common LLM GEMM and GEMV workloads, and average results elsewhere.
- **PyTorch AutoHeuristic**: Trains a decision tree on autotune data and emits generated Python code shipped with the compiler (`torch/_inductor/autoheuristic/artifacts/`). Used to decide whether to pad matrices and to prune Triton candidates down to top-10 before max-autotune. Falls back to default behavior when model confidence is low. Collecting training data can take a full day.
- **cuBLASLt heuristics**: `cublasLtMatmulAlgoGetHeuristic` returns candidates sorted by estimated runtime in ascending order, and most callers simply take the first one. NVIDIA's official autotuning sample requests 8 candidates, times each 5 times, and picks the lowest median ([sample](https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuBLASLt/LtSgemmSimpleAutoTuning/sample_cublasLt_LtSgemmSimpleAutoTuning.cu)): rank with heuristics first, then measure the top few. CUTLASS does the same with `nvMatmulHeuristics`, ranking kernels with an analytical model so only a subset needs compiling and timing ([heuristics.md](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/heuristics.md)).
- **cuDNN heuristics**: `HEUR_MODE_A` uses a decision tree; `HEUR_MODE_B` uses a small neural network with 10 to 100x higher CPU cost; `FALLBACK` only guarantees executability, not speed ([docs](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html)).
- **NCCL**: Picks collective algorithms (Ring / Tree / NVLS / CollNet / PAT) and protocols (LL / LL128 / Simple) for AllReduce and other collectives using an internal cost model rather than live timing. Each candidate's estimated time is roughly `latency * steps + bytes / bandwidth`, and the smallest wins ([`src/tuning/`](https://github.com/NVIDIA/nccl/tree/master/src/tuning)). NCCL supports a **tuner plugin** (`NCCL_TUNER_PLUGIN`, interface in [`plugins/tuner/`](https://github.com/NVIDIA/nccl/tree/master/plugins/tuner)) to override this cost table: the plugin receives the estimated cost for each `(algorithm, protocol)` pair and can modify values or mark pairs unavailable. This is a clean example of "built-in cost model + external override," letting cluster operators inject real network measurements without modifying NCCL itself. NCCL docs also caution against manually setting `NCCL_PROTO` except to temporarily disable a suspected broken protocol, warning that forcing LL128 on unsupported platforms can cause data corruption.
- **llama.cpp**: The repository has no runtime autotune at all. Its CUDA backend picks kernels purely via rules, such as `ggml_cuda_should_use_mmq` (`ggml/src/ggml-cuda/mmq.cu`), which checks GPU architecture, int8 Tensor Core support, and batch size (with a cutoff at 64) to choose between its custom quantized matmul and cuBLAS; tile width is computed by a formula that minimizes tile count.

**Pros**: Zero tuning time, completely deterministic results, reproducible across machines.

**Cons**: Rules only excel on known patterns; they can fall noticeably short on new hardware or uncovered shapes.

**When to choose this path**: When kernel performance is governed by a few computable quantities (wave count, shared memory occupancy, single-wave fit) and you can tolerate losing a few percent occasionally. MLC-LLM's experience shows that **a good rule system can outperform a stale tuning database**.

## 3.6 System-Level Parameter Search

This layer selects deployment configuration rather than kernels: TP/EP split, batch size caps, whether to disaggregate prefill and decode, and how many GPUs each stage gets. Because one measurement is a full load test, the methods look very different from kernel-level tuning.

- **vLLM `benchmarks/auto_tune/auto_tune.sh`**: Searches only two parameters (`max-num-seqs` × `max-num-batched-tokens`), with optional constraints on P99 end-to-end latency ceiling and prefix cache hit rate floor. `gpu-memory-utilization` is outside the search grid; the script starts at 0.98 and decrements by 0.01 until the server starts without OOM. Its more general successor is `vllm bench sweep`.
- **NVIDIA AIConfigurator** ([ai-dynamo/aiconfigurator](https://github.com/ai-dynamo/aiconfigurator)): First benchmarks GEMM, attention, communication, and other operators on real hardware into a database, then interpolates and composes those operator times into end-to-end latency, searching thousands of deployment configs (including P/D disaggregation) and outputting startup configs for frameworks like Dynamo. In short: operator-level measurements paired with system-level modeled search.
- **Dynamo profiler**: Offers two modes: `rapid` simulates with AIConfigurator in roughly 30 seconds without needing GPUs; `thorough` actually deploys candidate configs and load-tests them over 2 to 4 hours.

The lesson for kernel-level autotune is clear: **when each measurement is expensive, use a "measure parts, compose the whole" cost model to narrow the space, and only run live timing on the final handful of candidates.**

## 3.7 Comparison Table

| System | When it selects | What it selects | Where results live | Best idea to borrow |
| --- | --- | --- | --- | --- |
| TensorRT-LLM | Server startup | CUTLASS tactic, backend, AllReduce strategy | In-process + optional JSON | Multi-GPU strategy exposed as 4 enum values; op authors choose rather than write comms |
| FlashInfer | Server startup (called by upper layer) | GEMM / MoE / attention tactic | JSON, verified against environment on load | Cache metadata records CUDA/cuBLAS/cuDNN versions and rejects mismatches |
| vLLM | Offline JSON + startup FlashInfer tuning | Triton config, FlashInfer tactic | Repo JSON + cache directories keyed by full config hash | Rank 0 reads cache and broadcasts to all GPUs |
| SGLang | Same as vLLM | Same as vLLM | Directories per Triton version; cache path encodes TP/PP/EP | Drops all caches and re-tunes if ranks diverge; disables autotune in deterministic mode |
| PyTorch Inductor | Compile time | ATen / Triton / CUTLASS | Local + remote cache | Runs CUTLASS in subprocesses; falls back to ATen if all fail |
| TunableOp | First call or offline | cuBLASLt / hipBLASLt solution | CSV with version validator header | Optional numerical check; human-readable and hand-editable output |
| Triton | First call | kernel config | In-memory; optional disk cache | Resets inputs before each run for in-place mutating kernels |
| Helion | Offline during development | kernel config | Written back to code or JSON | Accuracy check enabled by default; re-times finalists with long windows |
| DeepGEMM | No benchmarking | tile / stage / multicast | None (JIT caches compiled binaries) | Cost model + ordered rules |
| MLC-LLM / DLight | No benchmarking | schedule | None | Replacing tuning DB with rule-based schedules improved performance |
| TensorRT | Engine build time | Per-layer tactic | Timing cache file | Rejects cache mismatches by default; supports failing builds on cache miss |
| XLA | Compile time | GEMM / fusion implementation and config | Exportable results file | Out-of-bounds write check + comparison against a trusted implementation |
| cuDNN frontend | Caller decides | Execution plan | Managed by caller | Errata denylist blocks plans by version and shape |
| NCCL | Every collective | Algorithm and protocol | None (cost model) | Plugin can rewrite the cost table |
| llama.cpp | No benchmarking | Quantized matmul vs. cuBLAS | None | Pure rules, simple and predictable |

---

# 4. Ten Questions to Answer When Designing an Autotuner

This section is the core of the guide. Each question covers what you need to decide, how existing systems handle it, and concrete recommendations.

## 4.1 Search Space: What to Choose From

**Decision**: What are the candidates, and how do you prune obviously bad ones early?

**Common practices**:

1. **Filter out illegal candidates first.** Remove candidates with non-divisible tile sizes, insufficient shared memory, or unmet alignment constraints before timing. Triton's `prune_configs_by={'early_config_prune': fn}` does this, and FlashInfer's `get_valid_tactics()` requires each runner to return only candidates that can run for the given shape.
2. **Remove known broken candidates.** FlashInfer maintains `tactics_blocklist.py` to list CUTLASS tactics known to crash or produce wrong answers, filtering them out before measurement.
3. **Prune cheaply with coarse metrics.** Inductor marks any config whose register spilling exceeds a threshold as infinitely slow without timing it (skipping this pruning for user-written Triton kernels because real-world counterexamples exist). Triton's `perf_model` + `top_k` pre-ranks configs with an analytical model; AutoHeuristic uses a trained decision tree to pick the top 10 first.
4. **Split large joint spaces into stages.** MoE has two GEMM stages, so taking the Cartesian product of `(tactic1, tactic2)` can yield hundreds or thousands of pairs. FlashInfer ranks each GEMM stage separately, keeps the top K for each, and only benchmarks the `K × K` combinations (`rank_tactics()`).
5. **Switch search algorithms when the space grows too large.** Inductor uses coordinate descent (changing one parameter at a time, doubling or halving block sizes). Helion defaults to LFBO (a classifier-based Bayesian optimization method) that learns even from timed-out or accuracy-failing candidates. TVM uses evolutionary search paired with a cost model.

**Recommendations**:

- Keep search space definitions next to the operator implementation, owned by the operator author. The framework should not guess.
- Stay mindful of candidate count caps. For online (startup) tuning, keep it to a few dozen candidates per shape; hundreds or thousands belong offline.
- **Always retain an "unspecified" fallback candidate** (`tactic = -1` in TRT-LLM and FlashInfer) that is guaranteed to run on every shape.

## 4.2 Timing: When to Choose

| Timing | Good fit for | Poor fit for |
| --- | --- | --- |
| Offline, shipped in repo | Fixed model/hardware combos, zero startup overhead | Too many combinations, rapid iteration |
| Server startup | Default choice for general frameworks | Extreme cold-start sensitivity (e.g., elastic autoscaling) |
| Compile time | Compiler stacks with static or predictable shapes | Strongly dynamic shapes |
| First invocation | Offline scripts, training | **Online inference serving** |
| No benchmarking (rules) | Kernels whose speed is explained by a few quantities | New hardware, shapes outside rule coverage |

**One hard constraint: tuning must finish before CUDA Graph capture.**

CUDA Graph freezes the exact kernels and parameters launched during capture. If the autotuner is still in tuning mode during capture, the graph can end up recording a probing candidate; if the cache is still empty, the graph records the fallback. No subsequent cache update will change what is inside the captured graph.

All three major frameworks enforce this order:

| Framework | Sequence | Location |
| --- | --- | --- |
| vLLM | Compile-size dummy run -> `kernel_warmup()` (comment: "Warmup and tune the kernels ... before cuda graph capture") -> `capture_model()` | `compile_or_warm_up_model` in `vllm/v1/worker/gpu_worker.py` |
| SGLang | Runs `BaseRunner.warmup()` before every `capture()`, with FlashInfer autotune inside | `python/sglang/srt/model_executor/runner/base_runner.py` |
| TRT-LLM | Attention warmup -> regular / `torch.compile` warmup -> `_run_autotuner_warmup` (`with self.no_cuda_graph(), autotune(...)`) -> two CUDA Graph warmup passes (first grows workspace to max, second captures) | `warmup` in `tensorrt_llm/_torch/pyexecutor/model_engine.py` |

Libraries share this constraint: cuBLAS's experimental `CUBLAS_GEMM_AUTOTUNE` cannot benchmark during stream capture, and its docs advise tuning before capturing graphs.

**Recommendations**:

- Default to "tune at startup + write disk cache" so subsequent restarts reuse the cache immediately.
- Add offline pre-tuned tables for high-frequency deployment combinations.
- Fix the startup sequence to: **load model -> load and verify cache -> tuning warmup -> save cache -> capture CUDA Graphs -> start serving**.

## 4.3 Bucketing: How to Group Shapes

Real requests can arrive with any token count, and you cannot benchmark every integer. Bucketing groups them into a small set of representative values.

**Three decisions to make**:

1. **Bucket spacing.** At small `M` (decode), performance is very sensitive to `M`, so buckets should be dense. At large `M` (prefill), execution is already compute-bound, so coarser spacing is fine. FlashInfer MoE uses three tiers: powers of 2 in `[1, 256]`, step 256 in `(256, 2048]`, and step 512 in `(2048, 4096]`. Pure powers of 2 leave a wide gap between 2048 and 4096.
2. **Mapping real values to buckets.** Three common rules: floor, ceil, and nearest neighbor:
   - Floor (default in TRT-LLM and FlashInfer): a config tuned for a slightly smaller shape usually works well on a slightly larger one too.
   - Ceil (FlashInfer `make_bucket_mapper(..., round_map=True)`): fits kernels where the tile must cover the entire shape.
   - Nearest neighbor (vLLM and SGLang MoE JSONs): intuitive, but the tuning script and lookup code must match.
3. **Out-of-range values.** Shapes below the smallest bucket or above the largest must clamp to the boundary buckets rather than missing the cache.

**The easiest mistake to make: different rules for writing and reading the table.** During tuning, you benchmark representative bucket values and write them to the cache; during inference, you map the real shape to a bucket and query the cache. Both paths must call the exact same mapping function. Otherwise you either tune entries that are never hit, or silently read the wrong bucket. There is usually no error message, only worse-than-expected performance.

**Two LLM-specific details**:

- **Real per-GPU shape after parallelism sharding.** When attention DP is enabled, TRT-LLM's trtllm-gen MoE divides the global token count by EP size before mapping to a bucket. Miss this step and every shape gets systematically mapped to an oversized bucket.
- **Alignment with CUDA Graph batch sizes.** CUDA Graphs are only captured at a fixed set of batch sizes. Setting tuning buckets to match those exact sizes (as vLLM's Helion configs do) guarantees every captured graph runs a config tuned specifically for it.

**Recommendations**:

- Build bucketing into a shared utility (`make_bucket_mapper` in FlashInfer is a good pattern) instead of letting each operator hand-roll it.
- Unit-test the mapper: for every bucket representative `b`, verify `map(b) == b`, and check intermediate values between buckets against expected targets.

## 4.4 Measurement: How to Time Accurately

This step demands the most care. Shorter kernels have a higher error ratio and are much easier to mis-rank.

**(1) Warmup.** Early launches pay JIT compilation, memory allocation, and cold-cache costs and must not be timed. TRT-LLM defaults to 2 warmup runs and 10 timed runs; FlashInfer uses 3 and 10; Triton `do_bench` uses wall-time budgets of 25 ms warmup and 100 ms timing.

**(2) Remove CPU launch overhead.** For microsecond-scale kernels, CPU launch latency can exceed the kernel runtime itself. Two solutions:

- **Delay kernel**: enqueue a spin-wait kernel on the stream before timing starts (TRT-LLM defaults to 1000 μs, FlashInfer to 5000 μs) so the CPU queues all following kernels while the delay runs. Start and end events then measure pure GPU time.
- **CUDA Graph**: capture N runs into one graph and replay it once. Enabled by default in TRT-LLM, disabled by default in FlashInfer. Note that it must be "capture N runs, replay once," not "capture once, replay N times."

**(3) Cold vs. warm L2 cache.** Running the same kernel back to back leaves its inputs in L2 from the second iteration onward, making measurements artificially fast. Two choices:

- **Cold L2**: flush L2 before every run (Triton `do_bench` clears a 256 MB buffer; Inductor flushes according to actual L2 size), or rotate through multiple copies of the inputs (TRT-LLM's `use_cold_l2_cache`, TunableOp's `PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE`).
- **Warm L2**: do not flush. TRT-LLM and FlashInfer default to this, partly because cold L2 consumes extra GPU memory.

These two choices pick different winners: cold L2 favors larger tiles with better data reuse, while warm L2 favors smaller tiles. **Which one to pick depends on what runs immediately before the operator in the real model.** During decode, weights are usually much larger than L2 and are effectively cold, whereas activations may have just been written to L2 by the previous kernel and are warm. There is no universal answer, so your framework should let operator authors choose and clearly document the default.

**(4) Aggregating multiple runs.**

| System | Aggregation method |
| --- | --- |
| Triton autotune | Median (0.5 quantile when calling `do_bench`) |
| Inductor | Minimum |
| TRT-LLM / FlashInfer | Mean |
| TensorRT builder | Minimum across multiple group averages |
| cuDNN frontend `autotune()` | Minimum; stops early if a run does not beat the current minimum by more than 5% |
| cuBLASLt official sample | Median |
| XLA | Single timed run per candidate |
| NVBench (NVIDIA's benchmarking library) | Mean, stopping once relative standard deviation drops below 0.5% (at least 10 samples and 0.5 seconds by default) |

Clearly there is no consensus. Minimum is least sensitive to occasional interference (other processes, clock jitter) but skews optimistic; median is steady; mean is easily pulled off by a single outlier. **When two candidates are within 2% of each other, the winner is mostly noise.** Break ties with a non-speed criterion:

- Inductor uses `min_speedup_threshold`: a non-default candidate must beat ATen by a required margin to replace it.
- XLA chooses the candidate using the least scratchpad memory among those within 2 μs of the fastest.

**(5) GPU clocks and thermals.** GPUs scale frequencies dynamically with power and temperature. Helion's docs note that on power-limited GPUs such as B200, short 50-200 ms timing windows mis-rank final candidates by 3% to 6%. Helion therefore runs a 5-second thermal warmup before final selection, followed by 4 rounds of alternating 500+500 ms windows.

TensorRT's optimization guide suggests another route: lock GPU clocks (`sudo nvidia-smi -lgc <freq>`, reset afterward with `-rgc`) and raise the iteration count for more stable tactic selection. NVBench detects throttling and drops samples whose measured clock falls below 75% of the default clock. Clock locking works well for offline tuning and benchmarks; online serving normally leaves clocks unlocked, so keep in mind that offline and online clock regimes can differ and introduce bias.

**(6) Keep measurement short.** Total startup tuning time directly delays serving readiness. TRT-LLM probes with 2 runs first and skips the remaining 8 runs if a single iteration exceeds 1 ms (slow kernels have low relative noise, so extra runs add little value; disable with `TLLM_AUTOTUNER_DISABLE_SHORT_PROFILE=1`). Inductor estimates one run first and computes the iteration count to keep each candidate around 25 ms. TileLang's `early_stop` skips a candidate when its estimated time already exceeds a multiple of the current best.

**(7) Make dummy inputs resemble real inputs.** Real requests have not arrived during startup tuning, so you must synthesize inputs. Most GEMMs are insensitive to data values, but several operator classes are not:

- **MoE**: uniform random routing sends roughly equal tokens to every expert, whereas real routing is heavily skewed. Different load distributions call for different optimal tiles. FlashInfer's `TuningConfig` provides `inputs_pre_hook` and `tensor_initializers` so authors can inject realistic distributions, plus `value_aware_input_indices` to mark inputs whose contents affect performance.
- **All-zero inputs**: some kernels take fast paths on zeros and produce misleading timings. TRT-LLM source comments explicitly forbid all-zero tensors.
- **Routing under EP**: vLLM deliberately randomizes inputs during autotune warmup; the code comment notes that if every token picks the same experts, some EP ranks receive zero tokens, skip the MoE kernel, and deadlock against other ranks waiting to synchronize timings.

**Recommendations**:

- Put timing into one shared utility used by every operator. Do not let individual operators write their own timing loops.
- Good defaults: warmup >= 2 runs, either a delay kernel or CUDA Graph to strip CPU launch overhead, at least 10 timed runs, and median or minimum aggregation.
- Let operator authors choose cold vs. warm L2 and input generation per operator, and require explicit input hooks for data-sensitive operators.

## 4.5 Correctness: Fastest Is Not Always Right

Autotune optimizes only for speed and does not check whether outputs are right. This breaks in real systems:

- A CUTLASS tactic has a bug on a specific shape and produces wrong numbers.
- An AllReduce strategy reads stale data at a specific buffer size, running fast while returning garbage (FlashInfer's PCIe IPC AllReduce runs a correctness check before returning its candidate list for exactly this reason).
- An in-place kernel runs repeatedly during timing, corrupting its own inputs for later iterations.

**Industry practices**:

| Technique | Examples |
| --- | --- |
| Numerical checks during tuning | TunableOp `PYTORCH_TUNABLEOP_NUMERICAL_CHECK="1e-5_1e-5"` (off by default); Helion `autotune_accuracy_check=True` (on by default, `atol/rtol=1e-2`); TileLang validates before timing when `ref_prog` is provided |
| Pre-emptive blocklist | FlashInfer `tactics_blocklist.py` |
| Crash isolation | Inductor CUTLASS candidates and Helion benchmarks run in subprocesses |
| Mark failures as infinitely slow | TRT-LLM, FlashInfer, and Triton record exceptions or resource exhaustion as `inf` and move on |
| Reset mutated inputs | Triton's `reset_to_zero` / `restore_value` |
| Out-of-bounds write check | XLA reserves "red zones" (default 8 MiB) before and after output buffers and disqualifies any candidate that touches them |
| Compare against a trusted reference | XLA clusters candidate outputs within tolerance, requires the largest cluster to contain a trusted implementation (such as cuBLAS), and marks outliers as `WRONG_RESULTS`; `cutlass_profiler` can verify against cuBLAS or cuDNN |
| Versioned denylist | cuDNN frontend errata files (`CUDNN_ERRATA_JSON_FILE`) block execution plans by operator, engine, cuDNN version range, and shape |
| Accuracy gate | TensorRT 11 `trtexec` `--loadRefOutputs` + `--accuracyThreshold` |

XLA's approach is worth highlighting: instead of treating "the first implementation" as ground truth, it requires the reference itself to be trusted. If your fallback implementation can also have bugs, using it as the reference will certify wrong answers as right.

**An easy-to-miss detail: CUDA "sticky errors."** Some failures (such as illegal memory access) put the entire CUDA context into an unrecoverable error state where every later call fails. Timing an out-of-bounds candidate in the main process can take down all remaining candidates and the server itself. That is why Inductor isolates CUTLASS in subprocesses. If subprocess isolation is impractical in your framework, at minimum synchronize immediately after a candidate fails, check whether the context is still healthy, and abort tuning to the fallback if not.

**Recommendations**:

- Provide an optional "numerical check during tuning" switch that compares outputs against the fallback reference. Turn it on when adding new kernels and in CI.
- Track known bad candidates in a checked-in blocklist with comments explaining why each entry is blocked.
- For communication and in-place operators, require the operator author to enforce correctness inside `get_valid_tactics` or measurement hooks.

## 4.6 Multi-GPU Consistency: Every GPU Must Pick the Same Winner

**Why divergence happens**: Each GPU times candidates independently, and timing is noisy. When two candidates are close, GPU 0 may pick A while GPU 1 picks B.

**Consequences of divergence**:

- For purely local operators (standard GEMM), usually just minor speed differences across GPUs.
- For communication operators (AllReduce), GPUs running different communication algorithms can produce wrong results or hang.
- A FlashInfer source comment gives a subtler example: inconsistent tactics misalign NCCL symmetric memory allocations and cause deadlocks.

**Three solutions, usually combined**:

1. **Aggregate timings across GPUs before selecting.** FlashInfer's `set_autotune_process_group(group)` averages each candidate's runtime across the group so every GPU picks the minimum from the same numbers. TRT-LLM's `DistributedTuningStrategy.MERGE` also merges timings across ranks. Both vLLM and SGLang use a CPU (gloo) process group for this so it never interferes with GPU NCCL collectives.
2. **One rank benchmarks and broadcasts to all** (TRT-LLM `BROADCAST`), or **shard candidates across GPUs in parallel and merge** (TRT-LLM `PARALLEL`), which shortens tuning when candidate counts are high.
3. **Sync caches before entering tuning.** vLLM has rank 0 read the cache file and `broadcast_object` it to all ranks. SGLang computes cache digests on every rank and runs `all_gather`; if even one rank differs, every rank drops its cache and re-tunes from scratch (`_drop_diverged_autotune_cache`).

**Strict contract for cross-GPU aggregation** (stated clearly in FlashInfer's `set_autotune_process_group` comments): every GPU must enter the measurement function in **the exact same order and the exact same number of times**. This implies:

- Candidate lists, shape buckets, and skipped operators must be identical on every GPU.
- Every GPU must start tuning with the exact same cache (if one rank hits the cache and skips timing while others wait for its collective, the job hangs).
- **Error paths must still join the collective**: if a candidate crashes on one GPU, it cannot just `continue`; it must participate in that round with `inf`.
- Do not branch on local timings (such as "run fewer iterations if this kernel is slow"). TRT-LLM explicitly disables short profiling under `MERGE` (`and strategy != MERGE` in the code) so ranks never diverge onto different branches.

**Mean vs. minimum vs. maximum**: A collective operator's true latency is determined by the slowest GPU. Mean is safer than minimum; maximum matches real latency best but is sensitive to noise. When interconnects are asymmetric (across NUMA nodes or across hosts), this choice changes the winner.

**Recommendations**:

- Expose a small enum of multi-GPU strategies for operator authors to choose from rather than letting them hand-write communication (TRT-LLM's pattern).
- Aggregate timings across ranks by default for all operators using a CPU process group. The cost is tiny and it eliminates an entire class of bugs.
- Add a startup assertion: once tuning finishes, hash each rank's cache selections and verify they match across all ranks, raising an error on any mismatch.

## 4.7 Persistence: How to Store Results

**What belongs in the cache key**. Rule of thumb: **include anything that can change either which candidate is fastest or what a candidate ID means.**

| Category | Fields | What goes wrong if omitted |
| --- | --- | --- |
| Operator identity | Operator name, runner class name, key runner attributes (dtype, gated flag, quantization layout) | Different operator configurations collide on the same cache entry |
| Shape | Mapped bucket, not raw shape | Very low cache hit rate |
| Hardware | GPU model or SM version | H100 results get applied on B200 |
| Software versions | Framework, CUDA, cuBLAS, cuDNN, and Triton versions | Candidate IDs shift meaning after upgrades, launching the wrong kernel |
| Parallelism config | TP / PP / EP / DP sizes | Per-GPU GEMM shapes and expert counts differ |
| Model and quantization | Model path or architecture, quantization scheme | Same operator name maps to different underlying math |

Strong implementations to study:

- **FlashInfer** stores `_metadata` inside the cache file recording FlashInfer, CUDA, cuBLAS, cuDNN, cuDNN frontend versions, and GPU name. Source comments explain why cuDNN frontend version matters: tactics store indices into cuDNN's plan list, and upgrading the frontend alone can change list ordering. `load_configs` refuses to load on any mismatch.
- **SGLang** builds cache paths as `<cache>/flashinfer/autotune/<flashinfer-version>/<sm-arch>/<hash>/rank_tp{}_pp{}_dp{}.json`, where the hash covers model path, dtype, quantization, MoE backend, TP/PP/attention-DP/EP sizes, model class name, and skipped operators.
- **vLLM** uses the full vLLM configuration's compilation hash (`aot_compile_hash_factors`) as the directory name, so any config change cleanly switches directories.
- **Triton** hashes Triton version, target hardware, kernel source, relevant environment variables, tuning keys, and all candidates when writing to disk.
- **TunableOp** prefixes CSV files with `Validator` lines listing PyTorch, ROCm, hipBLASLt, and related versions; if any changes, the whole file is invalidated.
- **TensorRT** documentation states that timing caches are tied to device, CUDA version, TensorRT version, and `BuilderConfig` parameters.
- **XLA** includes SM count, GPU clock, memory bandwidth, and L2 size inside its device description, distinguishing even power- or clock-binned variants of the same GPU model.

One counterexample: TRT-LLM writes `device_name`, `device_capability`, and `lib_version` into its cache file, but `_deserialize_metadata` simply reads them back and overwrites its own fields without comparing them. Copying a cache built on H200 onto B200 will load and run without warning.

**Safe file writes**:

- **Atomic writes**: write to a temporary file first, then rename with `os.replace` (as in vLLM's `write_flashinfer_autotune_cache`). Even if the process is killed mid-write, no half-written file is left behind.
- **Lock shared files across processes**: TRT-LLM uses `fcntl` file locks and performs read -> merge -> write back instead of blind overwrites.
- **Or split files per rank** (SGLang's approach) to avoid concurrent writes altogether.

**Layered lookup**. FlashInfer's `search_cache` checks sources in order:

1. In-process cache (from the current tuning run).
2. Explicitly loaded user file (`load_configs()` or `autotune(cache=...)`).
3. Pre-tuned results bundled with the package (enabled via `FLASHINFER_AUTOTUNER_LOAD_FROM_FILE=1`, off by default).
4. Fallback (`tactic=-1`).

**Recommendations**:

- Err on the side of putting too much into the cache key rather than too little. Extra fields only cause a few extra cache misses; missing fields cause silent wrong selections.
- Always verify metadata on load. On mismatch, default to discarding the cache and logging a warning rather than crashing startup.
- Use human-readable cache formats (JSON or CSV) to make debugging and manual edits straightforward.

## 4.8 Cost: How to Control Tuning Time

Slow startup tuning directly hurts cold starts and autoscaling latency. Standard controls:

| Technique | Examples |
| --- | --- |
| Cache reuse | Every framework supports disk caching so later starts load immediately |
| Tune only needed shapes | TRT-LLM `skip_dynamic_tuning_buckets` tunes only shapes actually seen during warmup |
| Fewer runs for slow kernels | TRT-LLM runs only 2 iterations when a single run exceeds 1 ms |
| Set iterations by time budget | Inductor targets ~25 ms per candidate; TunableOp `PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS` defaults to 30 ms |
| Drop clearly slow candidates early | TileLang `early_stop` |
| Skip specific operators | FlashInfer `autotune(skip_ops=...)`; vLLM skips `fp4_gemm` by default when using CuTe-DSL FP4 GEMM because each candidate triggers a JIT compile while its fallback is already heuristic-driven |
| Parallel candidate compilation | Inductor compiles in worker processes; TileLang compiles across 90% of CPU cores |
| Shard across GPUs | TRT-LLM `PARALLEL` splits candidates across ranks |
| Tiered tuning effort | Helion `autotune_effort`: `none` / `quick` (docs say ~3 seconds for simple kernels) / `full` (docs say typically ~10 minutes) |

**Recommendations**:

- Log per-operator tuning duration and total duration so you know where time goes first.
- Set a total budget for startup tuning (for example 120 seconds); any operator that runs out of budget uses its fallback and logs the timeout clearly.
- Be extra cautious with candidates that require JIT compilation: compile time often dwarfs measurement time.

## 4.9 Determinism and Reproducibility

**The problem**: Because autotune depends on noisy measurements, starting the same model twice on the same machine can select different kernels. Different kernels accumulate floating-point values in different orders, producing small output differences. For workloads requiring bit-for-bit reproducibility (regression checks, debugging, certain evaluations), this is unacceptable.

**SGLang's approach**: Turning on deterministic inference (`enable_deterministic_inference`) directly disables FlashInfer autotune. The source comment is blunt: tuned configs depend on problem shape, so accumulation order shifts with batch shape.

**PyTorch's approach**: AutoHeuristic's `pad_mm` check uses the learned rule when `config.deterministic` is enabled instead of taking the timing-based path.

**XLA's approach** ([determinism docs](https://openxla.org/xla/determinism)): Tune once, save the results, then enable `--xla_gpu_require_complete_aot_autotune_results` so any cache miss fails loudly instead of re-tuning live. Every run is then guaranteed to draw kernels from the same file.

**TensorRT's caveat**: Even with the same timing cache, certain modes can still pick different tactics and formats. The TensorRT 11 global tuning README also states explicitly that builds are not bit-for-bit deterministic and recommends shipping the built engine rather than expecting rebuilds to match. In other words, **the artifact is reproducible, not the build process**.

**Recommendations**:

- Offer a deterministic mode that disables online tuning and uses only a pinned cache file or deterministic rules.
- Support pinning results: export one tuning run and pass that file to future startups without re-tuning.
- Log the final winning candidate for every operator so issues can be matched during reproduction.

## 4.10 Observability and Debuggability

A bad autotune choice rarely throws an error; it just shows up as "slower than expected." Good observability matters:

| Capability | Examples |
| --- | --- |
| Print chosen configs | `TRITON_PRINT_AUTOTUNING=1`; DeepGEMM `DG_PRINT_CONFIGS=1` |
| Hit/miss counters | How many cache misses happen during serving and on which shapes |
| One-switch disable | TRT-LLM `enable_autotuner=False`; SGLang `--disable-flashinfer-autotune`; vLLM `VLLM_TRITON_FORCE_FIRST_CONFIG=1` |
| Force a specific candidate | Bypass tuning during debugging to force a given tactic and isolate bad selections |
| Record and replay | TRT-LLM capture/replay logs every `(op, shape, candidate)` seen during tuning so they can be replayed individually for correctness testing |
| Listener callbacks | Triton `knobs.autotuning.listener` |

**Recommendations**: Implement at least the first three. Tracking inference-time cache misses is especially helpful because misses usually signal that your bucket range did not cover production traffic.

---

# 5. Practical Guide: Adding a Tunable Operator to a Framework

Using a generic runner interface (similar in style to TRT-LLM and FlashInfer), here are the steps to add a new tunable operator.

## Step 1: Implement the Runner

```python
class MyGemmRunner(TunableRunner):
    def __init__(self, dtype, use_bias):
        self.dtype = dtype
        self.use_bias = use_bias

    def get_valid_tactics(self, inputs, profile):
        """Return only candidates that are legal for this shape and not blocklisted."""
        m, k = inputs[0].shape
        n = inputs[1].shape[0]
        tactics = [t for t in ALL_TACTICS
                   if t.fits_smem() and n % t.tile_n == 0]
        tactics = [t for t in tactics if t.id not in BLOCKLIST]
        return tactics + [-1]          # -1 fallback, must always work

    def forward(self, inputs, tactic=-1):
        if tactic == -1:
            return default_gemm(*inputs)
        return launch_gemm(*inputs, config=tactic)

    def cache_key_extras(self, inputs):
        """All fields affecting kernel selection that are not captured by shapes."""
        return (str(self.dtype), self.use_bias)
```

Key points:

- Keep `get_valid_tactics` to cheap static checks; do not launch kernels here (except correctness filtering for communication ops).
- The `-1` fallback must work on every shape.
- **Explicitly list the runner identity fields in the cache key.** Do not dump every attribute of the object: fields like rank IDs or object memory addresses will cause keys to mismatch across GPUs and across restarts. FlashInfer's `ProfilingCacheKey` explicitly excludes `runner_hash` from the on-disk key for this reason.

## Step 2: Define the Tuning Config

```python
GEMM_TUNING = TuningConfig(
    dynamic_tensor_specs=(
        # Dimension 0 (token count) of input 0 is dynamic
        DynamicTensorSpec(
            input_idx=0, dim_idx=0,
            buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192),
            map_to_bucket=floor_to_bucket,     # shared by cache writes and lookups
        ),
    ),
    use_cold_l2_cache=False,     # think carefully about what precedes this op in the real model
    inputs_pre_hook=None,        # required for data-sensitive operators
    distributed_strategy="merge_time",
)
```

Key points:

- Bucket upper bounds must cover `max_num_tokens`, and the lower bound should be 1.
- If the operator's runtime depends on input values, you must provide `inputs_pre_hook`.
- If parallelism sharding changes the per-GPU shape, encode that sharding logic inside the mapping function.

## Step 3: Wire It Into the Operator Call Site

```python
def my_gemm(a, b, bias=None):
    runner = MyGemmRunner(a.dtype, bias is not None)
    runner, tactic = AutoTuner.get().choose_one(
        "mylib::gemm", [runner], GEMM_TUNING, [a, b])
    return runner.forward([a, b], tactic=tactic)
```

During inference, `choose_one` is a single table lookup; actual benchmarking only runs in tuning mode.

## Step 4: Verify Warmup Reaches the Operator

Startup tuning only tunes operators that warmup forward passes actually execute. Confirm that:

- Warmup dummy inputs reach this operator (including MoE branches and speculative decoding draft models).
- Warmup shapes trigger every bucket (or the tuning framework synthesizes bucket shapes automatically).

## Step 5: Write Tests

| Test | What to verify |
| --- | --- |
| Candidate correctness | Compare every candidate on every bucket against the fallback reference |
| Bucketing consistency | `map(b) == b` for every bucket representative `b`; keys written during tuning match lookup keys during inference |
| Cache round-trip | Save to disk -> load in a fresh process -> identical selections |
| Multi-GPU consistency | Every GPU selects the same winner after multi-GPU tuning |
| Fallback health | Correct outputs when autotune is disabled |
| End-to-end performance | End-to-end throughput and latency comparison with autotune on vs. off |

## Step 6: Document the Choices

Next to the operator, document where the search space comes from, why you chose floor or ceil, whether L2 is cold or warm, whether the op is data-sensitive, and what multi-GPU strategy it uses. These decisions are hard to infer from code alone, and they are the first thing anyone checks when investigating a regression.

---

# 6. Practical Guide: Adding a New Tuning Strategy

A "strategy" is a framework-level capability: a new search algorithm, a new bucketing scheme, a new multi-GPU sync method, or a new timing method. Walk through the questions below when adding one.

## 6.1 New Search Algorithm

For example, moving from exhaustive timing to coordinate descent, evolutionary search, or Bayesian optimization.

- **What problem size does it target?** Under 100 candidates, exhaustive timing is usually best; a different algorithm pays off once you reach hundreds or thousands.
- **What is the per-measurement cost?** If each measurement requires JIT compilation (Helion, TileLang, CuTe DSL), cutting measurement count yields big savings.
- **How stable are the results?** Stochastic search can return different answers across runs. Fix random seeds, or re-benchmark the top finalists at the end.
- **Can it learn from failures?** One reason Helion chose LFBO is that it acts as a classifier and learns from timed-out and accuracy-failing candidates.
- **How does it behave on multiple GPUs?** Because the search path depends on measured times, ranks can diverge onto different paths. Either search on one rank and broadcast, or synchronize measurements at every step.

## 6.2 New Bucketing Scheme

- Do cache writes and lookups call the exact same function?
- Where do out-of-range values land?
- Does it align with CUDA Graph capture sizes?
- Are per-GPU shapes after parallelism sharding handled accurately?
- Should existing caches be invalidated? (If bucketing changes, cache keys change meaning too, so record a bucketing version in the metadata.)

## 6.3 New Multi-GPU Strategy

- On exception paths, do all GPUs still join the exact same number of collectives?
- Are there branches driven by local timing results (such as running fewer iterations for slow kernels)? If so, disable them in multi-GPU mode.
- CPU group or GPU group for communication? Startup normally uses a CPU (gloo) group to avoid colliding with the model's own NCCL collectives.
- Mean, minimum, or maximum for aggregation? Think carefully about collective operators.

## 6.4 New Measurement Method

- Cold L2 or warm L2?
- How is CPU launch overhead removed?
- What aggregation method is used?
- Compared to the old method, how much do selections differ across a representative set of operators? Where selections differ materially, manually check which one tracks end-to-end performance better.

**End-to-end performance is always the final acceptance bar**, never single-operator timing alone. A strategy that looks more accurate on isolated microbenchmarks does not automatically make the whole server faster.

---

# 7. Minimal Reference Implementation

The ~120-line skeleton below ties the preceding ideas together to show how the pieces connect. It omits many engineering details and is not production-ready as-is.

```python
import os, json, tempfile, torch, torch.distributed as dist

INF = float("inf")

class AutoTuner:
    def __init__(self, warmup=3, repeat=10):
        self.warmup, self.repeat = warmup, repeat
        self.cache = {}                 # key -> (runner_idx, tactic)
        self.tuning = False
        self.group = None               # CPU group for cross-GPU time aggregation
        self.stats = {"hit": 0, "miss": 0}

    # ---------- Cache key ----------
    def _key(self, op, runner, inputs, cfg):
        bucketed = tuple(cfg.bucketize(inputs))           # shared by write and lookup
        return (op, type(runner).__name__,
                runner.cache_key_extras(inputs), bucketed)

    # ---------- Single entry point ----------
    def choose_one(self, op, runners, cfg, inputs):
        keys = [self._key(op, r, inputs, cfg) for r in runners]
        for i, k in enumerate(keys):
            if k in self.cache:
                self.stats["hit"] += 1
                r_idx, tactic = self.cache[k]
                return runners[r_idx], tactic
        if not self.tuning:
            self.stats["miss"] += 1
            return runners[0], -1                         # fallback
        return self._tune(op, runners, cfg, inputs, keys)

    # ---------- Tuning ----------
    def _tune(self, op, runners, cfg, inputs, keys):
        best = (INF, 0, -1)
        for profile_inputs in cfg.make_inputs_for_buckets(inputs):
            for r_idx, r in enumerate(runners):
                for tactic in r.get_valid_tactics(profile_inputs):
                    t = self._measure(r, tactic, profile_inputs, cfg)
                    t = self._sync_time(t)                # failed inf still participates
                    if t < best[0]:
                        best = (t, r_idx, tactic)
            k = self._key(op, runners[best[1]], profile_inputs, cfg)
            self.cache[k] = (best[1], best[2])
        r_idx, tactic = self.cache.get(keys[0], (0, -1))
        return runners[r_idx], tactic

    def _measure(self, runner, tactic, inputs, cfg):
        try:
            if cfg.check_numerics:
                ref = runner.forward(inputs, tactic=-1)
                out = runner.forward(inputs, tactic=tactic)
                if not torch.allclose(out, ref, atol=cfg.atol, rtol=cfg.rtol):
                    return INF
            for _ in range(self.warmup):
                runner.forward(inputs, tactic=tactic)
            batches = cfg.rotate_inputs(inputs) if cfg.cold_l2 else [inputs]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            times = []
            for i in range(self.repeat):
                delay_kernel(1000)                         # let CPU queue kernels ahead
                start.record()
                runner.forward(batches[i % len(batches)], tactic=tactic)
                end.record()
                times.append((start, end))
            torch.cuda.synchronize()
            ts = sorted(s.elapsed_time(e) for s, e in times)
            return ts[len(ts) // 2]                       # median
        except Exception as e:
            torch.cuda.synchronize()                      # clear error state
            log_warning(f"tactic {tactic} failed: {e}")
            return INF

    def _sync_time(self, t):
        if self.group is None:
            return t
        x = torch.tensor([t], dtype=torch.float64)
        dist.all_reduce(x, op=dist.ReduceOp.MAX, group=self.group)
        return x.item()

    # ---------- Persistence ----------
    def save(self, path, metadata):
        data = {"_metadata": metadata,
                "entries": [[list(k), v] for k, v in self.cache.items()]}
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path))
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, default=str)
        os.replace(tmp, path)                             # atomic write

    def load(self, path, metadata):
        with open(path) as f:
            data = json.load(f)
        if data.get("_metadata") != metadata:
            log_warning("autotune cache metadata mismatch, ignored")
            return
        self.cache.update({tuple(k): tuple(v) for k, v in data["entries"]})
```

Server startup flow:

```python
def start_server(model, cfg):
    tuner = AutoTuner.get()
    meta = collect_metadata()          # GPU, framework/CUDA/cuBLAS versions, TP/EP, quant...

    # 1. Rank 0 reads cache and broadcasts so all ranks enter tuning with the same cache
    blob = read_file(cfg.cache_path) if rank == 0 else None
    blob = broadcast_object(blob, src=0)
    if blob:
        tuner.load_from_bytes(blob, meta)

    # 2. Tune (must happen before CUDA Graph capture, with CUDA Graphs disabled)
    if cfg.enable_autotune and not cfg.deterministic:
        tuner.group = cpu_world_group()
        tuner.tuning = True
        with no_cuda_graph(), torch.inference_mode():
            model.dummy_forward(num_tokens=cfg.max_num_tokens, randomize=True)
        tuner.tuning = False
        tuner.group = None
        assert_same_across_ranks(hash(tuple(sorted(tuner.cache.items()))))
        if rank == 0:
            tuner.save(cfg.cache_path, meta)

    # 3. Capture CUDA Graphs
    model.capture_cuda_graphs(cfg.graph_batch_sizes)

    # 4. Start serving; periodically report tuner.stats["miss"]
    serve(model)
```

Multi-GPU aggregation uses `MAX` here (matching the slowest GPU) simply to highlight that the reduction operator is a conscious design choice. FlashInfer uses the mean, and TRT-LLM's `MERGE` uses its own merging logic; each has solid reasons behind it.

---

# 8. Pre-Launch Checklist

Walk through these items whenever adding or changing autotune code:

**Timing**

- [ ] Tuning finishes before CUDA Graph capture, and CUDA Graphs are disabled during tuning
- [ ] No "benchmark live on first unseen shape" logic exists on the inference path
- [ ] Warmup forward passes reach every tunable operator (including draft models and all MoE branches)

**Bucketing**

- [ ] Cache writes and cache lookups use the exact same mapping function
- [ ] Buckets cover `[1, max_num_tokens]`, and out-of-range values have explicit destinations
- [ ] Real per-GPU shapes after parallelism sharding (EP/DP) are computed accurately
- [ ] The relationship between buckets and CUDA Graph capture sizes is explicit

**Measurement**

- [ ] Warmup is enabled; CPU launch overhead is removed via delay kernel or CUDA Graph
- [ ] Cold vs. warm L2 choice has a clear rationale documented in comments
- [ ] Data-sensitive operators supply realistic inputs
- [ ] All-zero inputs are never used

**Correctness**

- [ ] Correctness tests pass for all candidates across all buckets (with numerical checks enabled in CI)
- [ ] Failing candidates are recorded as `inf` and do not abort tuning
- [ ] Operators that mutate inputs in place reset those inputs before every timed run

**Multi-GPU**

- [ ] All GPUs start tuning with identical caches
- [ ] Timings are aggregated across GPUs, including on exception paths
- [ ] No branch depends on local per-GPU measurement outcomes
- [ ] Cache selections are checked for cross-GPU consistency once tuning finishes

**Persistence**

- [ ] Cache keys cover: operator, runner identity, bucket, GPU, software versions, parallelism config, quantization
- [ ] Metadata is checked on load and mismatches are discarded
- [ ] Writes are atomic; multi-process writes to shared files use locks or per-rank files

**Operability**

- [ ] Autotune can be disabled with one switch to fall back to defaults
- [ ] A deterministic mode is available
- [ ] Logs show which candidate each operator picked and how long tuning took
- [ ] Inference-time cache misses are tracked

---

# 9. Frequently Asked Questions

**Q: Turning on autotune made performance worse. Why?**

First turn autotune off to confirm the delta. Common causes: (1) write and lookup bucketing disagree, so serving silently falls back to defaults; (2) measurement used warm L2 while production sees cold L2 (or vice versa); (3) dummy inputs differ too much from real distributions (most common in MoE); (4) a cache built on another GPU or software version was loaded.

**Q: Multi-GPU startup hangs during autotune?**

Almost always caused by GPUs entering collectives a different number of times. Check whether initial caches match across ranks, whether skipped operators match, whether a candidate threw an exception on one rank and skipped the collective, or whether some EP rank received zero tokens and skipped the kernel.

**Q: Every restart picks a different kernel?**

Normal when two candidates are close in speed. If you need stability, pin a saved cache file or add a threshold requiring a new winner to beat the default by at least X%.

**Q: Should tuning results be committed to the repository?**

Worth doing for a small set of high-frequency combinations (flagship models × flagship GPUs), with versions clearly recorded in filenames or metadata. For everything else, use startup tuning plus local disk caching. Keep SGLang's lesson in mind: per-version directories guarantee correctness, but every upgrade demands re-tuning, leaving wide coverage gaps if maintenance falls behind.

**Q: How should I choose between rules and benchmarking?**

First ask whether you can write a roughly accurate rule. If performance is driven mostly by computable quantities like wave count, shared memory, and single-wave fit, rules are usually enough (DeepGEMM, DLight). Benchmarking fits cases where rules fall short: comparing multiple backends, choosing communication algorithms, or targeting new hardware before intuition exists. You can also combine both: use rules to narrow candidates down to a handful, then benchmark the finalists (Inductor + AutoHeuristic, cuBLASLt heuristics + timing top candidates).

**Q: How do autotune and CUDA Graph relate?**

CUDA Graph freezes kernel selection. Tuning therefore must finish before graph capture; tuning after capture has no effect on the captured graphs. Separately, autotune itself can use CUDA Graphs to improve timing accuracy, which is an unrelated mechanism.

---

# References

**Source Code**

- TensorRT-LLM AutoTuner: `tensorrt_llm/_torch/autotuner.py`; warmup trigger `tensorrt_llm/_torch/pyexecutor/model_engine.py`
- FlashInfer AutoTuner: `flashinfer/autotuner/autotuner.py`; `flashinfer/tactics_blocklist.py`
- vLLM: `vllm/model_executor/warmup/kernel_warmup.py`, `vllm/model_executor/warmup/flashinfer_autotune_cache.py`, `vllm/model_executor/layers/fused_moe/fused_moe.py`, `benchmarks/kernels/benchmark_moe.py`, [`vllm/kernels/helion/`](https://github.com/vllm-project/vllm/tree/main/vllm/kernels/helion)
- SGLang: `python/sglang/srt/model_executor/runner/flashinfer_autotune.py`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/`
- PyTorch Inductor: `torch/_inductor/select_algorithm.py`, `torch/_inductor/runtime/benchmarking.py`, `torch/_inductor/runtime/coordinate_descent_tuner.py`
- PyTorch TunableOp: [`aten/src/ATen/cuda/tunable/README.md`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/tunable/README.md)
- PyTorch AutoHeuristic: [`torchgen/_autoheuristic/README.md`](https://github.com/pytorch/pytorch/blob/main/torchgen/_autoheuristic/README.md)
- Triton: [`python/triton/runtime/autotuner.py`](https://github.com/triton-lang/triton/blob/main/python/triton/runtime/autotuner.py), [`python/triton/testing.py`](https://github.com/triton-lang/triton/blob/main/python/triton/testing.py)
- Helion: [`helion/autotuner/`](https://github.com/pytorch/helion/tree/main/helion/autotuner), [`docs/deployment_autotuning.md`](https://github.com/pytorch/helion/blob/main/docs/deployment_autotuning.md)
- TileLang: [`tilelang/autotuner/tuner.py`](https://github.com/tile-ai/tilelang/blob/main/tilelang/autotuner/tuner.py)
- DeepGEMM: [`csrc/jit_kernels/heuristics/`](https://github.com/deepseek-ai/DeepGEMM/tree/main/csrc/jit_kernels/heuristics)
- TensorRT: [`include/NvInfer.h`](https://raw.githubusercontent.com/NVIDIA/TensorRT/main/include/NvInfer.h), [`samples/trtexec/README.md`](https://raw.githubusercontent.com/NVIDIA/TensorRT/main/samples/trtexec/README.md)
- XLA: [`xla/debug_options_flags.cc`](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc), [`autotune_cache_key.h`](https://github.com/openxla/xla/blob/main/xla/service/gpu/autotuning/autotune_cache_key.h)
- cuDNN frontend: [`graph_interface.h`](https://github.com/NVIDIA/cudnn-frontend/blob/main/include/cudnn_frontend/graph_interface.h), [`cudnn_frontend_Errata.h`](https://github.com/NVIDIA/cudnn-frontend/blob/main/include/cudnn_frontend_Errata.h)
- NCCL: [`src/tuning/`](https://github.com/NVIDIA/nccl/tree/master/src/tuning), [`plugins/tuner/`](https://github.com/NVIDIA/nccl/tree/master/plugins/tuner)
- CUTLASS: [`heuristics.md`](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/heuristics.md), [`profiler.md`](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/profiler.md)
- AITER: <https://github.com/ROCm/aiter>
- AIConfigurator: <https://github.com/ai-dynamo/aiconfigurator>
- llama.cpp: `ggml/src/ggml-cuda/mmq.cu`
- NVBench: [`docs/cli_help.md`](https://github.com/NVIDIA/nvbench/blob/main/docs/cli_help.md)

**Documentation and Discussions**

- TVM MetaSchedule: <https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html>
- TVM DLight: <https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/dlight_gpu_scheduling.html>
- MLC-LLM removing MetaSchedule databases: <https://github.com/mlc-ai/mlc-llm/pull/670>
- Triton autotune disk caching: <https://github.com/triton-lang/triton/pull/6261>

**Papers**

- AutoTVM: <https://arxiv.org/abs/1805.08166>
- Ansor: <https://arxiv.org/abs/2006.06762>
- MetaSchedule: <https://arxiv.org/abs/2205.13603>
- LFBO (basis for Helion's default search algorithm): <https://arxiv.org/abs/2206.13035>
- KernelBench: <https://arxiv.org/abs/2502.10517>

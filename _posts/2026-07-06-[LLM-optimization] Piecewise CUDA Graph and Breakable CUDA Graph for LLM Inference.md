---
title: "Piecewise CUDA Graph and Breakable CUDA Graph for LLM Inference"
date: 2026-07-06
categories: [LLM, optimization]
tags: [LLM, CUDA, CUDA Graph, inference]
description: A technical note on full, piecewise, and breakable CUDA Graphs in modern LLM and VLM inference systems.
---

# 1. The Problem

Large language model inference is full of repeated work. During decode, a server repeatedly asks the GPU to run one more token for the active requests. The request IDs and token values change, but the compute pattern is often similar: normalization, linear projections, attention, MLP, logits, and sampling preparation.

CUDA Graph is attractive because it can record a sequence of GPU operations and replay it with a single `cudaGraphLaunch`. This removes much of the CPU-side overhead from launching many small kernels one by one.

The difficulty is that LLM serving is not static. A modern serving iteration may contain decode requests, prefill requests, prefix-cache hits, KV cache updates, LoRA adapters, MoE routing, speculative decoding, image tokens, or pipeline-parallel intermediate tensors. One monolithic graph cannot cover all of that.

The core question of this note is:

> How can inference frameworks keep most CUDA Graph performance benefits while still supporting dynamic LLM and VLM serving workloads?

The answer is that modern systems no longer treat CUDA Graph as all-or-nothing. They combine several modes:

```text
Full CUDA Graph:
    capture the whole forward path, best for stable decode

Piecewise CUDA Graph:
    capture regular graphable regions, run dynamic regions eagerly

Breakable CUDA Graph:
    start one capture flow, insert runtime graph breaks around selected ops

Eager fallback:
    handle rare, large, unsupported, or highly dynamic cases
```

To keep the terminology precise, this note uses only a few abbreviations. **KV cache** means the key/value cache used by attention. **MLP** means the feed-forward block inside a transformer layer. **VLM** means a vision-language model. I spell out **Piecewise CUDA Graph** and **Breakable CUDA Graph** in section titles; when I use "piecewise" or "breakable" later, they refer to those mechanisms.

# 2. Why CUDA Graph Helps Decode

Decode can be launch-overhead heavy. Each active request usually contributes one new query token. Many kernels are small, especially layer normalization, residual operations, quantization, activation, and small or fused projection kernels. If the CPU has to launch all of them one by one, CPU overhead becomes visible in time per output token.

Continuous batching makes this pattern repeat. It does not mean every iteration contains the same requests. It means the server repeatedly runs the same kind of decode step over a changing active batch.

```text
step 100:
    active requests = 29
    choose graph bucket = 32
    replay graph_32

step 101:
    active requests = 31
    choose graph bucket = 32
    replay graph_32

step 102:
    active requests = 28
    choose graph bucket = 32
    replay graph_32
```

CUDA Graph does not care about request identity. It cares about tensor addresses, shapes, launch parameters, and compatible metadata paths. The runtime copies current request data into static buffers, pads to a captured bucket, replays the graph, and slices away dummy output rows.

```text
real batch size = 27
captured bucket = 32

copy 27 real requests into static buffers
pad 5 dummy rows
replay 32-batch CUDA Graph
use first 27 outputs
```

# 3. CUDA Graph Requirements

CUDA Graph replay trades flexibility for low overhead. Four requirements matter most.

First, tensor addresses must remain stable. If a kernel was captured reading from address `0x1000`, replay still reads from `0x1000`. If a later iteration creates a new tensor at `0x3000`, the graph does not automatically follow that new tensor.

```text
capture time:
    input tensor address  = 0x1000
    output tensor address = 0x2000

bad replay:
    new input tensor address = 0x3000
    CUDA Graph still reads from 0x1000
```

Frameworks solve this with static buffers:

```text
each iteration:
    copy real input -> static_input_buffer
    replay CUDA Graph
    read/slice static_output_buffer
```

Second, shapes and launch parameters are fixed for a captured graph. A graph captured for `[256, 4096]` does not automatically become a graph for `[173, 4096]`. Runtime must either use a different graph or pad to the captured shape.

```text
real num_tokens = 173
captured buckets = [128, 256, 512, 1024]
choose bucket = 256
pad input from 173 tokens to 256 tokens
replay graph captured for 256 tokens
slice output back to 173 tokens
```

Third, first-time JIT compilation, autotuning, host synchronization, dynamic allocation, and dynamic control flow should not happen inside capture. Triton autotuning or Inductor benchmarking may call synchronization for timing, which is illegal during stream capture.

```text
bad:
    begin CUDA Graph capture
    first call to a Triton kernel
    Triton compiles or autotunes inside capture
    capture may fail

good:
    warm up Triton kernel first
    begin CUDA Graph capture
    capture only stable kernel launch
```

Fourth, one monolithic graph is not enough when every serving iteration has a different token count or batch structure. Decode, prefill, mixed prefill/decode, multimodal, LoRA, and MoE paths do not all share one stable execution pattern.

# 4. Solving Dynamic Serving Shapes

The solution is not to make one graph handle every possible iteration. The solution is to map an unbounded dynamic workload into a finite set of stable replay paths.

```text
1. shape bucketing + padding
2. full CUDA Graph for stable decode
3. piecewise CUDA Graph for prefill and mixed iterations
4. breakable CUDA Graph for dynamic escape hatches
5. scheduler-side shape control
6. eager fallback for rare cases
```

Shape bucketing reduces infinitely many token counts to a finite list:

```text
capture buckets = [32, 64, 128, 256, 512, 1024, 2048, 4096]

runtime tokens:
    129  -> bucket 256
    2066 -> bucket 4096
    32   -> bucket 32
    173  -> bucket 256
```

Full graph handles the stable decode path:

```text
active requests = 29 -> full graph bucket 32
active requests = 31 -> full graph bucket 32
active requests = 35 -> full graph bucket 64
```

Piecewise graph handles prefill and mixed iterations by capturing regular compute and leaving dynamic operations outside the graph:

```text
graph segment 0:
    norm + qkv projection on padded token bucket

eager segment:
    attention and KV cache update with real metadata

graph segment 1:
    output projection + MLP on padded token bucket
```

Breakable graph inserts runtime breaks:

```text
graph_segment_0.replay()
attention_or_kv_transfer_eager()
graph_segment_1.replay()
```

Schedulers can improve graph hit rate by shaping batches. For example, a 4096-token prefill can be chunked into four 1024-token chunks if that matches captured buckets better.

# 5. Warmup, Capture, Replay

Serving systems usually follow three phases:

```text
1. warmup
2. capture
3. replay
```

Warmup runs real forward passes, but not for user traffic. Its job is to make first-run behavior happen before capture: Triton compilation, autotune, custom kernel initialization, attention metadata setup, allocator warmup, and workspace allocation.

Capture records stable GPU work:

```text
capture:
    begin CUDA Graph capture
    run forward with static buffers
    launch already-compiled kernels
    launch already-selected Triton / CUDA / CUTLASS kernels
    end CUDA Graph capture
```

Replay is the steady state:

```text
replay:
    copy real input -> static buffer
    choose captured graph bucket
    cudaGraphLaunch(graph)
    slice or copy output -> real output
```

## 5.1 Choosing Warmup Shapes

Choosing warmup shapes means choosing which runtime shapes deserve ahead-of-time JIT, autotune, metadata initialization, and graph capture.

vLLM is descriptor-driven:

```text
vLLM descriptor dimensions:
    graph mode: FULL / PIECEWISE
    num_tokens
    num_reqs
    uniform_token_count
    num_active_loras
```

Normal decode and speculative decode differ:

```text
normal decode:
    num_reqs = 32
    uniform_token_count = 1
    num_tokens = 32

speculative decode:
    num_reqs = 32
    num_speculative_tokens = 4
    uniform_token_count = 5
    num_tokens = 160
```

SGLang is runner and bucket driven:

```text
SGLang decode shape checks:
    capture_bs from server_args.cuda_graph_bs or defaults
    bs <= max_running_requests
    bs * num_tokens_per_bs must satisfy attention TP/CP multiple
    compile_bs = capture_bs filtered by torch_compile_max_bs
```

TensorRT-LLM is config driven:

```yaml
cuda_graph_config:
  enable_padding: true
  max_batch_size: 1024
```

For TensorRT-LLM piecewise graph, the important list is:

```text
torch_compile_config.capture_num_tokens
```

A good shape set should be chosen from traffic histograms:

```text
decode batch P50 = 24
decode batch P90 = 56
decode batch P99 = 120

reasonable decode buckets:
    [1, 2, 4, 8, 16, 32, 64, 128]

prefill token P50 = 200
prefill token P90 = 900
prefill token P99 = 1800

reasonable token buckets:
    [128, 256, 512, 1024, 2048]
```

# 6. JIT Kernels, FlashInfer, and CUDA Graph

Triton and FlashInfer look dynamic, but frameworks separate dynamic preparation from graph capture.

```text
dynamic preparation:
    Triton JIT / autotune
    FlashInfer plan
    torch.compile / Inductor codegen
    attention metadata initialization

static execution:
    already-compiled Triton kernels
    FlashInfer run()
    fixed metadata buffers
    fixed input/output addresses
```

For Triton, the first call may compile and autotune. That must happen before capture.

```python
# Bad: first Triton call may JIT/autotune inside capture.
with torch.cuda.graph(graph):
    y = triton_kernel(x)

# Good: warmup first.
for _ in range(3):
    y = triton_kernel(x)
torch.cuda.synchronize()

with torch.cuda.graph(graph):
    y_static = triton_kernel(x_static)
```

For FlashInfer, `plan()` is dynamic and runs outside graph. `run()` is the stable GPU execution that can be captured.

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

vLLM prepares FlashInfer decode wrappers per CUDA Graph batch size for pure decode full graphs. SGLang runs FlashInfer autotune during warmup and carefully scopes autotune around actual kernel execution. TensorRT-LLM creates CUDA graph metadata before capture and warns not to reallocate tensors stored inside attention metadata after warmup.

# 7. Dummy Requests and Padding

CUDA Graph buckets need dummy data in two places:

```text
1. capture-time dummy request:
       build a representative fake batch for graph capture

2. runtime padding:
       pad a smaller real batch to an already captured shape
```

Capture-time dummy requests must be shape-correct and metadata-safe. They do not need semantic meaning, but they must not trigger kernel assertions, illegal memory access, or writes into real KV cache slots.

Runtime padding fills dummy rows or dummy tokens:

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

Padding values must be safe. For example, `slot_mapping = 0` is unsafe if KV cache slot zero belongs to a real request. Use dedicated dummy KV slots or padding masks.

# 8. Memory Model

CUDA Graph has memory costs beyond the graph handle itself:

```text
extra CUDA Graph memory =
    static input buffers
  + static output buffers
  + graph pool reserved memory
  + graph executable metadata
  + captured intermediate buffers
  + inter-segment buffers
  + eager-op output buffers
  + padding overhead
  + backend/autotune/workspace caches
```

PyTorch's CUDA caching allocator can make memory hard to read from `nvidia-smi`. Deleting a tensor usually returns its block to PyTorch's cache, not immediately to the CUDA driver.

```text
delete tensor:
    tensor object is gone
    memory block may stay in PyTorch cache

new tensor:
    PyTorch reuses cached block
```

`torch.cuda.empty_cache()` releases unused cached blocks, but it cannot release live tensors, model weights, KV cache, or graph pools still referenced by active graphs.

For fragmentation-heavy workloads, PyTorch has:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

This changes allocator segment management so unused physical pages are easier to reclaim. It is different from `empty_cache()`: `expandable_segments` changes how memory is organized; `empty_cache()` is a manual release action.

Rough memory sizes:

```text
weights:
    8B bf16  ~= 16 GB total
    70B bf16 ~= 140 GB total, ~17.5 GB/GPU with TP=8

KV cache:
    GQA 8B example ~= 128 KB/token
    MHA 8B example ~= 512 KB/token

hidden buffer:
    256 decode tokens, hidden 8192, fp16  ~= 4 MB
    2048 prefill tokens, hidden 8192      ~= 32 MB

MLP intermediate:
    2048 tokens, intermediate 28672, fp16 ~= 117 MB

logits:
    256 decode tokens, vocab 128k, fp16   ~= 62.5 MB
    2048 prefill tokens, vocab 128k, fp16 ~= 500 MB
```

Full CUDA Graph often costs hundreds of MB to a few GB. Piecewise CUDA Graph can cost more because graph count grows with token buckets and segments. Breakable CUDA Graph cost depends on the number of graph breaks.

# 9. Which Operators Are Graph-Friendly?

The rule is not based on the layer name alone. It depends on whether shape, addresses, metadata, and side effects are stable.

Usually graph-friendly:

```text
RMSNorm / LayerNorm
Linear / GEMM
MLP
activation
residual add
simple quant / dequant
fixed-shape RoPE
fixed-resolution ViT block
vision projector
```

Usually graph-unfriendly:

```text
paged attention
prefill attention
mixed prefill/decode attention
dynamic KV cache update
KV offload / load / transfer
scheduler / continuous batching logic
sampling / logits processor
prefix cache lookup / insert
dynamic multimodal packing
dynamic MoE dispatch / all-to-all
```

Conditionally graphable:

```text
MoE expert compute
LoRA
Mamba / SSM
linear attention
RoPE / MRoPE
quantization / dequantization
ViT image encoder
speculative decoding verify path
```

The common piecewise pattern is:

```text
capture:
    regular dense tensor compute
    norm / linear / MLP / projector / fixed-shape vision blocks

eager or split point:
    attention metadata
    KV cache layout
    dynamic routing
    runtime communication
    scheduler / sampling
    multimodal packing
```

# 10. Full CUDA Graph

Full CUDA Graph captures the entire forward path. It is most natural for decode, where shapes are stable.

vLLM's full graph is descriptor-driven. The descriptor includes token count, request count, uniform token count, and LoRA state. FlashInfer full graph support is mainly pure decode; mixed prefill/decode often falls back.

TensorRT-LLM calls the equivalent path generation-only CUDA Graph. It is configured through `cuda_graph_config.batch_sizes` or `max_batch_size`, and runtime can pad to the nearest captured batch size.

SGLang's standard decode CUDA Graph similarly captures whole decode forward for a set of batch sizes and uses binary search to select the nearest captured bucket.

# 11. Piecewise CUDA Graph

Piecewise CUDA Graph exists because full graph is too rigid for prefill and mixed serving iterations.

TensorRT-LLM uses `torch.compile` and assumes attention is the main non-capturable component. Attention runs eagerly and writes in-place into a graph-allocated output buffer.

SGLang uses `torch.compile` with a custom backend. The FX graph is split at registered split ops, split ops run eagerly, and graphable submodules are replaced with CUDA piecewise backends.

vLLM historically used `torch.compile` / FX splitting and `CUDAGraphWrapper` for pieces. Newer BCG work tries to reduce dependence on compiler partitioning.

# 12. Breakable CUDA Graph

Breakable CUDA Graph inserts graph breaks during capture instead of pre-splitting the FX graph.

vLLM's core idea is:

```text
begin graph segment
graphable ops
encounter eager break
end segment
run eager function
begin next segment
```

The captured artifact is:

```text
[
    graph0.replay,
    eager_fn0,
    graph1.replay,
    eager_fn1,
    graph2.replay,
]
```

SGLang exposes similar concepts through `@eager_on_graph` and `break_graph()`. It can be used for debugging or production escape hatches.

TensorRT-LLM does not currently expose a public BCG mechanism comparable to vLLM or SGLang. Its public design is generation-only full graph plus `torch.compile`-based piecewise graph.

# 13. Static Address Stability

The most important correctness invariant is address stability across graph/eager boundaries.

TensorRT-LLM requires attention to write into a tensor allocated by the preceding graph segment. vLLM's BCG decorator requires eager ops to write into caller-provided output tensors. SGLang's BCG docs similarly describe output writeback.

```text
graph segment 0:
    owns output buffer at address A

eager attention:
    writes result into address A
    does not return fresh tensor at address B

graph segment 1:
    consumes address A
```

# 14. Framework Summary

vLLM emphasizes descriptor-driven dispatch and fresh attention state for full graph capture. It supports full, piecewise, and experimental breakable graph paths. FlashInfer full graph support is mainly pure decode.

SGLang emphasizes runner/backend separation. Decode graph, piecewise graph, and breakable graph are handled by phase-specific runners and backends. It also has explicit FlashInfer autotune warmup before graph capture.

TensorRT-LLM emphasizes config-driven generation-only graph and `torch.compile` piecewise graph. CUDA Graph padding and batch-size tuning have public performance data.

# 15. Open Questions

## 15.1 When Does Piecewise CUDA Graph Stop Paying Off?

SGLang reports broad prefill speedup ranges, and vLLM public PR data shows large gains in some model-runner scenarios. The remaining question is where the crossover point is: for a given model and hardware, when does compute dominate enough that graph segmentation complexity is no longer worth it?

## 15.2 How Many Segments Are Too Many?

Layer-level splitting often makes sense. Op-level splitting may become too fine-grained. The right metric is not only throughput, but also graph count, graph memory, capture time, and time spent in `cudaGraphLaunch`.

## 15.3 How Should Buckets Be Tuned?

TensorRT-LLM reports that finer batch-size coverage can improve throughput but increases memory and startup time. SGLang uses fine token buckets for small sizes and coarser buckets for larger sizes. The general rule is to use finer buckets for high-frequency shapes and fallback for rare large shapes.

## 15.4 Can Breakable CUDA Graph Replace Compiler-Based Piecewise Graph?

BCG avoids dependence on `torch.compile`, but it shifts complexity into runtime capture management. It needs careful handling of graph breaks, eager callable replay, stream joins, weak references, and output writeback.

## 15.5 How Should Static Address Invariants Be Enforced?

The invariant is simple: downstream graph segments must read the same addresses captured earlier. The open engineering question is how to make this visible and enforceable through typed output-buffer APIs, debug address checks, custom op schemas, and capture-time assertions.

# 16. Deep-Dive Notes

This section keeps the more detailed engineering notes that are easy to lose in a compact article. It is intentionally more explicit and example-heavy.

## 16.1 CUDA Graph Requirements With Concrete Failure Modes

CUDA Graph records a concrete GPU execution script. That script includes kernel order, launch parameters, tensor addresses, and stream dependencies. The replay path is fast because it does not redo Python, C++, dispatcher, and driver setup for every kernel.

The most common failure is address instability. Suppose capture records:

```text
input tensor address  = 0x1000
output tensor address = 0x2000
```

If replay uses a new tensor at `0x3000`, the graph still reads from `0x1000`. The fix is not to pass arbitrary new tensors to replay. The fix is to copy new data into the original static buffers.

```text
static_input_buffer  = fixed address
static_output_buffer = fixed address

each iteration:
    copy real input -> static_input_buffer
    replay CUDA Graph
    read static_output_buffer
```

Shape instability is the second common failure. A graph captured for `[256, 4096]` keeps launch parameters derived from 256 tokens. It will not automatically become a 173-token graph.

```text
captured:
    input shape = [256, 4096]
    grid = derived from 256 x 4096

runtime:
    real input shape = [173, 4096]

solution:
    pad 173 -> 256
    replay graph_256
    slice output back to 173
```

The third common failure is first-time dynamic work inside capture. A Triton or Inductor kernel may compile or autotune when first called. Autotune may benchmark several configs and call synchronization for timing. That is illegal during stream capture.

```python
# Bad: first call may compile or autotune inside capture.
with torch.cuda.graph(graph):
    y = triton_kernel(x)

# Good: warmup outside capture.
for _ in range(3):
    y = triton_kernel(x)
torch.cuda.synchronize()

with torch.cuda.graph(graph):
    y_static = triton_kernel(x_static)
```

The fourth failure is hidden host-side behavior. Examples include `.item()`, `.tolist()`, CPU planning, dynamic memory allocation, file loading, `cuModuleLoadData`, or any logic that changes the set of kernels launched.

```python
score = score_tensor.item()  # GPU -> CPU sync
if score > threshold:
    run_kernel_a()
else:
    run_kernel_b()
```

This control flow belongs outside CUDA Graph capture, or it must be transformed into a stable graph-compatible path.

## 16.2 Warmup, Capture, and Replay In Real Frameworks

All three frameworks use the same high-level lifecycle, but they protect different invariants.

```text
warmup:
    trigger first-run JIT/autotune/lazy init
    allocate stable buffers/workspaces
    prepare metadata objects

capture:
    run representative forward under torch.cuda.graph(...)
    record stable kernel launch sequence

replay:
    copy real data into static buffers
    update metadata content in-place
    launch captured graph
```

vLLM is descriptor-driven. A graph descriptor contains the graph mode, token count, request count, uniform query length, and LoRA state. Full CUDA Graph uses a stricter descriptor because attention is inside the graph. Piecewise graph can relax request count more often because attention is outside the captured regions.

```text
vLLM descriptor:
    cg_mode = FULL or PIECEWISE
    num_tokens
    num_reqs
    uniform_token_count
    num_active_loras
```

For full graph capture, vLLM does a warmup forward and then creates a fresh attention state for capture. This matters for backends with lazy metadata initialization. If warmup and capture share the same metadata object, warmup may flip an initialized flag and capture may skip the initialization kernels that should have been recorded.

```text
vLLM full graph:
    create_forward_fn(desc, warmup=True)
    forward_fn(NONE)          # eager warmup

    create_forward_fn(desc, warmup=False)
    with torch.cuda.graph(...):
        forward_fn(NONE)      # capture full forward
```

SGLang separates runner and backend responsibilities. The runner chooses buckets, builds `ForwardBatch`, fills static buffers, and initializes attention metadata. The backend performs warmup and actual graph capture.

```text
SGLang decode runner:
    self.warmup()
    restore seq_lens / seq_lens_cpu fill values
    capture batch sizes from large to small

per shape:
    init_forward_metadata_out_graph(...)
    run_once():
        init_forward_metadata_in_graph(...)
        model.forward(...)
    backend.capture_one(run_once, post_warmup_hook)
```

The `post_warmup_hook`, usually `on_after_cuda_graph_warmup`, is important. It cleans up warmup-only mutations so the real capture starts from a clean state.

TensorRT-LLM is more controlled about when capture is allowed. Its CUDA Graph runner disables on-the-fly capture by default and uses an `allow_capture()` phase. This avoids runtime capture reallocating workspace tensors and invalidating addresses baked into already captured graphs.

```text
TensorRT-LLM generation graph:
    key = (batch_size, draft_len, is_first_draft)
    WARMUP_STEPS = 2
    with torch.cuda.graph(graph, pool=memory_pool):
        forward_fn(capture_inputs)
```

## 16.3 Shape Selection Details

Warmup shapes should match the capture keys. Running one arbitrary dummy shape is not enough.

For vLLM, speculative decoding changes the query length:

```text
normal decode:
    num_reqs = 32
    uniform_token_count = 1
    num_tokens = 32

speculative decode:
    num_reqs = 32
    num_speculative_tokens = 4
    uniform_token_count = 5
    num_tokens = 160
```

For SGLang, `num_tokens_per_bs` changes the captured token count. Attention tensor-parallel or context-parallel constraints can filter out batch sizes that are not divisible by the required multiple.

```text
normal decode:
    bs = 32
    num_tokens_per_bs = 1
    num_tokens = 32

target verify:
    bs = 32
    num_tokens_per_bs = 5
    num_tokens = 160
```

For TensorRT-LLM, generation-only graph shapes are selected from `cuda_graph_config.batch_sizes` or generated from `max_batch_size`. Piecewise graph shapes come from `torch_compile_config.capture_num_tokens`.

```text
generation-only:
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, ...]

piecewise:
    capture_num_tokens = [1, 2, 4, 8, ..., 128, 256, 512, ...]
```

Good bucket selection should come from real traffic histograms:

```text
decode batch P50 = 24
decode batch P90 = 56
decode batch P99 = 120

reasonable decode buckets:
    [1, 2, 4, 8, 16, 32, 64, 128]

prefill token P50 = 200
prefill token P90 = 900
prefill token P99 = 1800

reasonable token buckets:
    [128, 256, 512, 1024, 2048]
```

## 16.4 Dummy Requests and Padding Details

There are two types of dummy data.

```text
capture-time dummy request:
    fake batch used to warm up and capture graph

runtime padding:
    dummy rows or tokens added so a real batch fits a captured bucket
```

For decode padding:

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

Padding values must be safe. `slot_mapping = 0` is not automatically safe because KV cache slot zero may belong to a real request. Use a dummy KV slot or ensure padding rows are skipped by attention/logits logic.

For piecewise graph, padding is often token-count based:

```text
real_num_tokens = 173
captured bucket = 256

hidden_states[0:173]   = real tokens
hidden_states[173:256] = zero or dummy padding
```

If attention runs eagerly between graph segments, it may operate only on the real tokens but must write into a static output buffer that the next graph segment already knows.

```python
attn_out.zero_()
attention_eager(
    hidden_states[:raw_tokens],
    metadata_for_raw_tokens,
    out=attn_out[:raw_tokens],
)
graph1.replay()  # consumes attn_out[0:bucket]
```

## 16.5 Triton and FlashInfer Details

Triton JIT and autotune belong before graph capture.

```python
# Bad: first call may compile or autotune inside capture.
with torch.cuda.graph(graph):
    y = triton_kernel(x)

# Good: warmup first.
for _ in range(3):
    y = triton_kernel(x)
torch.cuda.synchronize()

with torch.cuda.graph(graph):
    y_static = triton_kernel(x_static)
```

FlashInfer separates `plan()` and `run()`:

```text
plan():
    dynamic metadata planning, outside graph

run():
    GPU kernel execution, can be captured
```

Correct usage:

```python
wrapper.plan(...)
out.copy_(wrapper.run(q, kv_cache))
torch.cuda.synchronize()

with torch.cuda.graph(graph):
    out.copy_(wrapper.run(q, kv_cache))
```

vLLM prepares FlashInfer decode wrappers per graph batch size for pure decode full graphs. SGLang runs FlashInfer autotune before CUDA Graph capture and scopes it around the actual kernel execution. TensorRT-LLM creates CUDA graph attention metadata before capture and requires metadata tensors to be updated in-place rather than reallocated.

## 16.6 Memory Details

The largest memory consumers are usually weights and KV cache, but CUDA Graph memory can still decide whether a server has enough room for large KV cache capacity.

```text
memory ranking:
    1. model weights
    2. KV cache
    3. CUDA Graph pools / static buffers / workspaces
    4. logits and large intermediate buffers
    5. graph executable metadata
    6. allocator cache / fragmentation
```

KV cache per token per GPU:

```text
KV bytes =
    2                         # K and V
  * num_layers
  * local_num_kv_heads
  * head_dim
  * bytes_per_element
```

For a GQA 8B model:

```text
2 * 32 * 8 * 128 * 2 bytes
= 128 KB/token

100k tokens ~= 12.8 GB
```

For an MHA model with 32 KV heads:

```text
512 KB/token
100k tokens ~= 51.2 GB
```

A few useful buffer sizes:

```text
hidden buffer:
    2048 tokens * 8192 hidden * 2 bytes ~= 32 MB

QKV buffer, MHA approximation:
    3 * 2048 * 8192 * 2 ~= 96 MB

MLP intermediate:
    2048 * 28672 * 2 ~= 117 MB

prefill logits:
    2048 * 128000 * 2 ~= 500 MB
```

CUDA Graph overhead by type:

```text
Full CUDA Graph:
    ~100 MB to a few GB, depending on batch/logits/workspace

Piecewise CUDA Graph:
    hundreds MB to several GB, depending on token buckets and segments

Breakable CUDA Graph:
    close to full graph with few breaks
    close to piecewise graph with many per-layer breaks
```

PyTorch caching allocator can also keep memory reserved. `expandable_segments:True` can reduce fragmentation for changing-shape workloads, while `empty_cache()` is a manual action that releases currently unused cached blocks. Neither can free live tensors, KV cache, or graph pools still referenced by active graphs.

## 16.7 Operator Classification Details

Usually graph-friendly operators:

```text
RMSNorm / LayerNorm
Linear / GEMM
MLP
activation
residual add
simple quant / dequant
fixed-shape RoPE
fixed-resolution ViT block
vision projector
```

Usually graph-unfriendly operators:

```text
paged attention
prefill attention
mixed prefill/decode attention
dynamic KV cache update
KV offload / load / transfer
scheduler logic
sampling / logits processor
prefix cache lookup / insert
dynamic multimodal packing
dynamic MoE dispatch / all-to-all
```

Conditionally graphable operators:

```text
MoE expert compute
LoRA
Mamba / SSM
linear attention
RoPE / MRoPE
quantization / dequantization
ViT image encoder
speculative decoding verify path
```

The reason is not the layer name. The reason is whether shape, address, metadata, and side effects are stable.

## 16.8 Framework-Specific Implementation Notes

vLLM has full, piecewise, and breakable paths. The dispatcher decides runtime mode. The full path is best for uniform decode. The piecewise path uses compiled graph structure and CUDA Graph wrappers. The breakable path records a sequence of graph replay callables and eager callables.

SGLang has standard decode CUDA Graph, piecewise CUDA Graph, and breakable CUDA Graph. Its runner/backend split makes bucket selection, static buffer population, metadata initialization, and backend capture more explicit.

TensorRT-LLM has generation-only CUDA Graph and `torch.compile`-based piecewise CUDA Graph. Publicly, it does not expose a breakable graph mechanism comparable to vLLM or SGLang. Its piecewise design relies on attention writing into graph-owned buffers.

The important pattern across all three is:

```text
do dynamic work before capture
capture only stable execution
keep tensor addresses stable
update metadata in-place
fallback when shape or metadata path is unsupported
```

# References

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

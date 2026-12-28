---
title: "Patch 1：LLM 基础设施框架实用 Skills 调研"
date: 2026-04-20
categories: [LLM, tooling]
tags: [LLM, agent-skills]
description: 快速梳理 vLLM、SGLang、FlashInfer 和 TensorRT-LLM 提供的面向 Agent 的 Skills 与 AGENTS.md 指南，帮助 coding agent（以及人类开发者）在各个代码库里高效开展工作。
---

## 目录

1. [为什么写这篇 Patch？](#1-为什么写这篇-patch)
2. [vLLM 的 Skills](#2-vllm-的-skills)
   - 2.1 [存放位置](#21-存放位置)
   - 2.2 [当前 Skill 目录](#22-当前-skill-目录)
   - 2.3 [具体示例](#23-具体示例)
   - 2.4 [我实际在用哪些](#24-我实际在用哪些)
3. [SGLang 的 Skills](#3-sglang-的-skills)
   - 3.1 [存放位置](#31-存放位置)
   - 3.2 [主仓库 Skill 目录](#32-主仓库-skill-目录)
   - 3.3 [具体示例](#33-具体示例)
   - 3.4 [值得借鉴的设计模式](#34-值得借鉴的设计模式)
   - 3.5 [文档仓库的 AGENTS.md](#35-文档仓库的-agentsmd)
   - 3.6 [架构速查表](#36-架构速查表)
   - 3.7 [我实际在用哪些](#37-我实际在用哪些)
4. [FlashInfer 的 Skills](#4-flashinfer-的-skills)
   - 4.1 [存放位置](#41-存放位置)
   - 4.2 [Agent 工具集](#42-agent-工具集)
   - 4.3 [具体示例](#43-具体示例)
   - 4.4 [我实际在用哪些](#44-我实际在用哪些)
5. [TensorRT-LLM 的 Skills](#5-tensorrt-llm-的-skills)
   - 5.1 [存放位置](#51-存放位置)
   - 5.2 [不能让 Agent 忘记的规则](#52-不能让-agent-忘记的规则)
   - 5.3 [架构速查表](#53-架构速查表)
   - 5.4 [两个本地 Skill](#54-两个本地-skill)
   - 5.5 [具体示例](#55-具体示例)
   - 5.6 [我实际在用哪些](#56-我实际在用哪些)
6. [其他值得借鉴的周边 Skills](#6-其他值得借鉴的周边-skills)
   - 6.1 [训练](#61-训练)
   - 6.2 [优化与 Kernel](#62-优化与-kernel)
   - 6.3 [推理运行时](#63-推理运行时)
7. [几点收获](#7-几点收获)
8. [参考资料](#8-参考资料)

---

## 1. 为什么写这篇 Patch？

过去几个月，几乎所有主流 LLM 推理和 kernel 项目都开始随仓库提供**面向 Agent 的文档**：有 Anthropic 风格的 `SKILL.md` 技能包，有放在仓库根目录的 `AGENTS.md`，也有专门的 Python `agents` 模块。它们的目标是一致的：在 coding agent（如 Claude Code、Cursor 等）动手改代码或跑 benchmark 之前，把人类维护者最希望它掌握的隐性经验直接交给它。

这篇简短的“补丁”文章整理了我在生态里找到的实用内容。对每个框架，我都按以下四项来写：

* **存放位置**：插件仓库、`.claude/skills/` 目录，还是 Python 模块。
* **实际功能**：一份精简目录，方便你快速找到对口的工具。
* **具体示例**：为每个 skill 配一条贴近真实场景的用户 prompt，以及 agent 实际会做什么。
* **我实际在用哪些**：我日常最常顺手拿来用的两三个 skill。

核心调研覆盖四个框架（第 2 节至第 5 节）：**vLLM**、**SGLang**、**FlashInfer** 和 **TensorRT-LLM**。第 6 节会把范围延伸到训练、kernel 优化和其他推理运行时。

---

## 2. vLLM 的 Skills

### 2.1 存放位置

vLLM 维护了一个独立的插件仓库：[`vllm-project/vllm-skills`](https://github.com/vllm-project/vllm-skills) [1]。它沿用 [anthropics/skills](https://github.com/anthropics/skills) 的模板，每个 skill 都是 `plugins/vllm-skills/skills/<skill-name>/` 下的独立目录，内含 `SKILL.md`（YAML frontmatter 加操作说明），以及可选的 `scripts/`、`references/` 和 `assets/`。

可以把整套包作为 Claude Code 插件直接安装：

```bash
/plugin marketplace add vllm-project/vllm-skills
/plugin install vllm-skills@vllm-skills
```

也可以把单个 skill 复制到 `~/.claude/skills/`（全局生效）或 `.claude/skills/`（仅当前项目生效）。

### 2.2 当前 Skill 目录

| Skill | 功能说明 |
|-------|----------|
| `vllm-deploy-simple` | 自动检测硬件、安装 vLLM，并用 `vllm serve` 拉起一个 OpenAI 兼容服务。 |
| `vllm-deploy-docker` | 基于预构建 Docker 镜像（或源码编译）部署带 NVIDIA GPU 支持的 vLLM。 |
| `vllm-deploy-k8s` | 在 Kubernetes 上部署 vLLM，包含 GPU 资源申请、readiness/liveness 探针和 OpenAI 兼容端点。 |
| `vllm-bench-random-synthetic` | 用合成随机 prompt 运行 `vllm bench`，不依赖 HF 数据集即可测量吞吐量、TTFT 和 TPOT。 |
| `vllm-bench-serve` | 用 `vllm bench serve` 对任意 OpenAI 兼容端点（无论是否基于 vLLM）做基准测试。 |
| `vllm-prefix-cache-bench` | 使用固定 prompt、真实数据集或合成前缀/后缀模式，评估 vLLM 自动 prefix caching 的效率。 |

### 2.3 具体示例

下面每一项都包含一条贴近实际的用户 prompt（斜体），以及加载对应 skill 后 agent 的具体操作。

**`vllm-deploy-simple`**：*“在这台 H100 机器上启动 Qwen2.5-7B-Instruct 做本地测试。”*

自动选定 `--tensor-parallel-size 1 --gpu-memory-utilization 0.9 --dtype bfloat16`，启动 `vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000`，轮询 `/health`，发一次 `POST /v1/chat/completions` 做可用性检查，然后返回端点 URL。

**`vllm-deploy-docker`**：*“把服务放进 Docker 里跑，避免本地构建环境污染生产环境。”*

拉取 `vllm/vllm-openai:latest`，生成 `docker run --gpus all --shm-size=16g -v $HF_HOME:/root/.cache/huggingface -p 8000:8000 vllm/vllm-openai:latest --model meta-llama/Llama-3.1-8B-Instruct`，并确认容器进入健康状态。

**`vllm-deploy-k8s`**：*“在我们的 A100 GKE 集群上部署三个 Llama-3.1-8B 副本。”*

编写包含 `nvidia.com/gpu: 1`、`nodeSelector: {cloud.google.com/gke-accelerator: nvidia-tesla-a100}` 以及指向 `/health` 的 readiness / liveness 探针的 `Deployment` 和 `Service` 清单，然后执行 `kubectl apply -f`。

**`vllm-bench-random-synthetic`**：*“在不考虑网络开销的情况下，这个服务的峰值吞吐量是多少？”*

执行 `vllm bench --model <model> --input-len 512 --output-len 128 --num-prompts 2000 --backend synchronous`，输出 TTFT、TPOT 和吞吐量，并标出当前服务是计算受限还是访存受限。

**`vllm-bench-serve`**：*“在相同 prompt 分布下，把预发环境和当前生产环境的端点做个对比。”*

分别对两个 URL 运行 `vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --dataset-name sharegpt --num-prompts 1000`，并打印一张包含 P50 / P99 延迟和 QPS 的并排对比表。

**`vllm-prefix-cache-bench`**：*“开启 prefix caching 对我们的 RAG 部署到底有没有帮助？”*

合成一组“2k token 共享系统提示词 + 变化用户问题”的测试负载，分别在开启和关闭 `--enable-prefix-caching` 条件下各跑一遍，并报告缓存命中率和 TTFT 变化量。

### 2.4 我实际在用哪些

日常工作里，下面这两个 skill 用得最多：

1. **`vllm-deploy-simple`**：只要我想在某个 HF checkpoint 前面快速架一个靠谱的 OpenAI 端点就会用它。Agent 会根据当前宿主机选好 `--tensor-parallel-size`、`--gpu-memory-utilization` 和 `--dtype`，省得我再去翻自己的 shell 历史记录。
2. **`vllm-prefix-cache-bench`**：关于“这套部署到底有没有跑对”的疑问，大半都出在 prefix caching 上。这个 skill 会用精心设计的前缀 / 后缀模式去驱动压测工具，让缓存命中率的结果清晰可解释，排查性能回退时非常顺手。

---

## 3. SGLang 的 Skills

### 3.1 存放位置

SGLang 有*两处*独立的 skill 存放点，面向不同读者：

1. **主仓库**：[`sgl-project/sglang/.claude/skills/`](https://github.com/sgl-project/sglang/tree/main/.claude/skills) [2]，包含 10 个随仓库维护的 `SKILL.md` 技能包。维护者自己在新增 kernel、排查崩溃或二分定位 CI 回归时就会用它们，通常你需要的就是这一套。
2. **文档仓库**：[`sgl-project/sgl-docs/AGENTS.md`](https://github.com/sgl-project/sgl-docs/blob/main/AGENTS.md) [3]，一份面向 Mintlify 文档写作的 skill，规定了严格的真值来源优先级，详见下文第 3.5 节。

主仓库这套更有看头，因为每个 skill 都是一份**步骤化的操作手册**，里面写满了真实的命令行、真实的日志片段和真实的故障模式，而这些隐性经验通常只存在于资深工程师脑子里。

### 3.2 主仓库 Skill 目录

| Skill | 功能说明 |
|-------|----------|
| `add-jit-kernel` | 在 `python/sglang/jit_kernel/` 下新增**轻量级 JIT CUDA kernel** 的分步指南。只要 kernel 不依赖 CUTLASS 或其他大型 C++ 项目，这都是默认路径。 |
| `add-sgl-kernel` | 在 `sgl-kernel/` 下走 **AOT / 重量级**路径的分步指南：编写 `.cu`、在 `sgl_kernel_ops.h` 中声明、在 `common_extension.cc` 注册、按字母顺序更新 `CMakeLists.txt`、补充 Python 封装、pytest 单测和 Triton benchmark。 |
| `ci-workflow-guide` | CI **基础设施**层说明：stage 顺序（`stage-a/b/c`）、快速失败、门禁、LPT 自动分区、slash 命令，以及 `pr-test.yml`、`pr-gate.yml` 和 `check-stage-health` 如何衔接。 |
| `write-sglang-test` | CI **测试编写**层说明：始终使用 `CustomTestCase`（不要直接用原始 `unittest.TestCase`）、防御性 `tearDownClass`、`register_cpu_ci` / `register_cuda_ci`、测试文件放置规则，以及优先使用 mock 而非起真实服务。 |
| `debug-cuda-crash` | 通过 `@debug_kernel_api` 装饰器提供的五级 kernel API 日志阶梯：**L1** 函数名 → **L3** 输入与元数据 → **L5** tensor 统计量（min/max/mean、NaN/Inf 计数）→ **L10** 在执行*之前*保存、崩溃时也能保留的 `inputs.pt` 转储。同时结合 `compute-sanitizer` 与 `cuda-gdb`，并记录了 warp-specialized `printf` 写法。 |
| `debug-distributed-hang` | 排查 TP/PP/DP/EP 卡死问题：py-spy / watchdog 堆栈、按需 CUDA coredump（`CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1`）、按 rank 记录 tensor 哈希的事件日志，以及用二分法找到各 rank 首次分叉点。 |
| `generate-profile` | 端到端采样流程：启动 `sglang serve`、轮询 `/health`、运行 `few_shot_gsm8k` 作为精度门禁（> 0.8），再执行 `python -m sglang.test.send_one --profile` 生成 Chrome / Perfetto trace。 |
| `sglang-auto-benchmark` | 通过 `python -m sglang.auto_benchmark` 做 AI 驱动的服务参数调优：分层搜索（tier 1/2/3）、标准 autobench JSONL、真实流量与合成数据集对比、满足 SLA 约束的 QPS 搜索、收到 SIGINT 后断点续跑，以及硬性规定“先调优基础服务，再调 EAGLE 投机解码”。 |
| `sglang-bisect-ci-regression` | 排查 `main` 分支上定时触发的 `pr-test.yml` 失败：用 `gh run list --event schedule` 定位“通过 → 失败”的边界、整理 runner / GPU 关联表（判断是否仅在 H200 上出现），并通过 SSH + Docker 远程复现。 |
| `sglang-torch-profiler-analysis` | 用紧凑的“三表法”分析 `torch.profiler` trace：kernel 耗时表、overlap 机会表、融合模式表，全部以累计 GPU 时间 ≥ 1% 为门槛。支持单 trace 模式和“映射 + 正式”双 trace 模式，并在判定为新优化机会前，先对照仓库现有的 fuse-overlap 目录做交叉核对。 |

### 3.3 具体示例

**`add-jit-kernel`**：*“加一个高效的融合 `silu * gate` 逐元素 kernel，不需要用 CUTLASS。”*

编写 `python/sglang/jit_kernel/include/sgl_kernel/fused_silu.h`、使用该 skill 提供的宿主机抽象（`host::RuntimeCheck`、`host::div_ceil`）的启动器、Python 封装、位于 `python/sglang/jit_kernel/tests/` 的 pytest 用例，以及 `benchmark/` 下的 Triton 风格 benchmark。首次使用时即时编译，无需重编 wheel。

**`add-sgl-kernel`**：*“我们需要一个依赖 CUTLASS 的 FP8 GEMM epilogue。”*

创建 `sgl-kernel/csrc/gemm/fp8_gemm_epilogue.cu`，在 `include/sgl_kernel_ops.h` 添加声明，在 `csrc/common_extension.cc` 用 `Tensor! out` 原地写入 schema 注册算子，按字母顺序把源文件追加到 `CMakeLists.txt`，编写对照 `torch._scaled_mm` 的 pytest 单测，并加上 Triton 风格的 benchmark，最后执行 `make build -j16`。

**`ci-workflow-guide`**：*“新增一个 `stage-c-test-8-gpu-h200` 测试套件，只在打了 `run-h200` 标签的 PR 上运行。”*

修改 `.github/workflows/pr-test.yml` 加入带正确 `needs:` 门禁的 stage，更新 `test/run_suite.py` 以识别新套件名，并把标签检查接入 `pr-gate.yml`，同时不破坏 LPT 自动分区。

**`write-sglang-test`**：*“给 OpenAI 请求转换中间件补一个单元测试，不需要起真实服务。”*

把测试放在 `test/registered/unit/test_openai_middleware.py`，使用 `CustomTestCase` 和 `unittest.mock.patch`，通过 `register_cpu_ci` 注册使其归入 `stage-a-test-cpu`，并加上用 `hasattr` 保护的防御性 `tearDownClass`。

**`debug-cuda-crash`**：*“Qwen3-8B 在处理我们某条请求时触发了 `device-side assert triggered` 崩溃，把导致崩溃的输入找出来。”*

导出 `SGLANG_KERNEL_API_LOGLEVEL=10`、`SGLANG_KERNEL_API_DUMP_DIR=/tmp/dumps` 和 `SGLANG_KERNEL_API_DUMP_INCLUDE='sglang.custom_op.*'`，复现崩溃后返回 `/tmp/dumps/.../inputs.pt` 以及包含 `execution_status: "exception"` 的 `metadata.json`，让你可以在离线环境精确重放那次出错的调用。

**`debug-distributed-hang`**：*“我们 70B 模型的 TP=8 任务大约每跑 200 步就会卡死。”*

对卡住的调度器触发 `py-spy dump`，开启按需 CUDA coredump，识别出卡在 `ncclDevKernel_AllGather_RING_LL`，随后添加按 rank 在每一步计算 `extend_seq_lens` 哈希的日志，对比各 rank 差异找到首次分叉的步数，并定位到根因是 EAGLE 采样的非确定性。

**`generate-profile`**：*“在单卡 H100 上跑一份 Qwen3-8B 的 Chrome tracing profile，性能评审要用。”*

运行 `CUDA_VISIBLE_DEVICES=0 sglang serve --model-path Qwen/Qwen3-8B --port 30000 &`，轮询 `/health`，用 `few_shot_gsm8k --num-q 20` 做精度检查（要求 > 0.8），再执行 `python -m sglang.test.send_one --profile`，最终交回 `/tmp/<ts>/<ts>-TP-0.trace.json.gz` 以及 `chrome://tracing` / Perfetto 链接。

**`sglang-auto-benchmark`**：*“针对 1000 → 256 ISL/OSL 的对话负载，在 `max_ttft_ms=800`、`max_tpot_ms=40` 的 SLA 下，帮我找出最优服务配置。”*

生成一份包含 `dataset.kind=random`、覆盖 `{attention_backend, chunked_prefill_size, max_running_requests, cuda_graph_max_bs}` 的 tier-2 `search_space` 以及 `search.max_candidates=8` 的 YAML 配置，执行 `python -m sglang.auto_benchmark run`，并返回写有胜出参数及可支撑 QPS 的 `summary.md`。

**`sglang-bisect-ci-regression`**：*“`test_lora_tp.py` 在定时任务里已经连续红了一周，原因是什么？”*

查询 `gh run list --workflow=pr-test.yml --event schedule --branch main`，整理出 runner / GPU 关联表，发现只有 `gpu-h200-worker-*` runner 失败，随后在“通过 → 失败”窗口内筛查改动过 `python/sglang/srt/lora/` 的 commit，输出一份包含临时绕过方案和可疑 PR 的结构化二分报告。

**`sglang-torch-profiler-analysis`**：*“这是我们跑 DeepSeek-V3 的 prefill trace，看看有没有明显的优化空间被漏掉了？”*

运行 `scripts/analyze_sglang_torch_profile.py --input /path/to/trace.json.gz`，返回 kernel 耗时表（排第一的是占 43% 的 `flash_attn_varlen_func`）、overlap 表（列出相似度为 `high` 的 `allreduce_rmsnorm_fusion`，按理这里应当已经适用）以及融合模式表（标出一处漏掉的 `silu_and_mul` 融合）。

### 3.4 值得借鉴的设计模式

这套技能包里有几条结构上的做法，很值得搬到你自己的 skill 集合里：

* **Skill 之间互相交叉引用。** `write-sglang-test` 遇到流水线问题时会指路去看 `ci-workflow-guide`；两者遇到 kernel 相关工作又都会指向 `add-jit-kernel` 或 `add-sgl-kernel`。实现成本极低，却能把每个 skill 的职责收得非常聚焦。
* **最底层的规则放最前面。** 每个 skill 开头在讲任何教程内容之前，都会先列出 2 到 5 条“核心规则”或“经验法则”。`add-sgl-kernel` 一上来就强调“除非需要 CUTLASS，否则优先用 `jit_kernel`”，直接避免 agent 一开始就写错 kernel 类型。
* **放真实日志片段，不写伪造输出。** `debug-cuda-crash` 直接贴了一段 `Qwen/Qwen3-0.6B` 的真实 L3 日志和一段 `FLUX.1-dev` 的真实 L5 日志。相比“大概会长这样”的示意文本，agent 依据真实证据做判断要稳定得多。

### 3.5 文档仓库的 AGENTS.md

文档仓库 [`sgl-project/sgl-docs/AGENTS.md`](https://github.com/sgl-project/sgl-docs/blob/main/AGENTS.md) 解决的是另一个问题：在编写 Mintlify 文档时防止 agent 凭空编造参数。不管你用不用 Mintlify，下面几条规则都很值得照搬：

* **真值来源优先级：** `docs.json` > `docs.sglang.io` 当前的 Sphinx 文档 > 上游 `sgl-project/sglang` 源码 > cookbook。
* **绝不猜测参数、默认值或行为。** 必须对照上游源码核实，因为 CLI 参数在不同版本间会变化。
* **行文风格：** 使用第二人称，标题用句首大写（sentence case），执行命令前先写清楚前置条件。
* **Frontmatter 与检查：** 每个页面必须有 `title`；站内链接用不带扩展名的根目录相对路径；提交前必须通过 `mint broken-links` 和 `mint validate`。

### 3.6 架构速查表

如果你要让 agent 去读 SGLang 的 Python 运行时（`python/sglang/srt/`），下面几个关键入口值得直接放进上下文：

| 路径 | 职责 |
|------|------|
| `entrypoints/engine.py` | 跨进程协调 tokenizer、scheduler 和 detokenizer。 |
| `managers/scheduler.py` | Continuous batching、RadixAttention prefix caching 和 chunked prefill。 |
| `mem_cache/` | Token 到 KV 的内存池，以及支撑前缀复用的 radix tree。 |
| `model_executor/model_runner.py` | Prefill / decode 前向执行与 CUDA graph。 |
| `layers/attention/` | 各类 Attention 后端（包括 FlashInfer 后端、GQA/MQA）。 |

### 3.7 我实际在用哪些

日常做性能工作时，主要靠下面两个：

1. **`sglang-auto-benchmark`**：给真实部署做参数调优时用它。这个 skill 把我平时容易忘的规则都写死在里面（先调基础服务*再调* EAGLE、默认搜索空间不要放 `mem_fraction_static` 和 `schedule_policy`、`max_candidates` 上限设为 8、做生产决策时真实用户流量比 `random` 靠谱得多），而且分层搜索让整个调优时间变得可控。
2. **`debug-cuda-crash`**：遇到明显报错崩溃时用它。L3 日志本身就能抓出 80% 的 shape、dtype 或设备放置错误；把 L10 配合 `SGLANG_KERNEL_API_DUMP_INCLUDE` 限定到出问题的算子，是从崩溃任务里捞出可复现 `inputs.pt` 最快的办法。

做跨框架横向对比时，我还是会退回原生 `sglang.bench_serving`，因为它能在同一套 CLI 下驱动 `vllm`、`lmdeploy` 和 `trt-llm` 后端：

```bash
python3 -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 --port 30000 \
  --num-prompts 1000 \
  --model meta-llama/Llama-3.1-8B-Instruct
```

---

## 4. FlashInfer 的 Skills

### 4.1 存放位置

FlashInfer 的做法比较特别：它的“skills”不是 `SKILL.md` 文件，而是一个一等公民级别的 **Python 模块**：[`flashinfer_bench.agents`](https://bench.flashinfer.ai/docs/api/python/rst/agents) [4]。每个函数都专门为 LLM tool-calling 设计，输入输出均可 JSON 序列化，还能通过 `function_to_schema()` 和 `get_all_tool_schemas()` 直接转成 OpenAI 或 Anthropic 的 function schema。

此外还有 [`flashinfer-bench-starter-kit`](https://github.com/flashinfer-ai/flashinfer-bench-starter-kit) [5]，它既是 MLSys '26 kernel 生成竞赛的官方模板，也可以作为任何 agent 基于 FlashInfer-Trace 定义编写 CUDA / Triton kernel 的参考工作流。

### 4.2 Agent 工具集

| 工具 | 用途 |
|------|------|
| `flashinfer_bench_run_ncu(solution, workload, ...)` | 对某个 solution 运行 NVIDIA Nsight Compute 并返回文本报告。支持 section 集合（`detailed`、`full` 等）、按 kernel 名称正则过滤以及超时控制。 |
| `flashinfer_bench_list_ncu_options(...)` | 列出所有合法的 NCU sets 和 sections，方便 agent 选择有效的 `set=` 或 `sections=` 参数。 |
| `flashinfer_bench_run_sanitizer(solution, workload, sanitizer_types=[...])` | 运行 `compute-sanitizer`，可任选 `memcheck`、`racecheck`、`initcheck`、`synccheck` 的子集。 |
| `pack_solution_from_files(path, spec, name, definition, author)` | 将目录下的 `.py` / `.cu` / `.cuh` / `.cpp` / `.h` 打包成一个 `Solution` JSON 对象。 |
| `extract_solution_to_files(solution, base_path)` | 逆向操作：把一个 `Solution` 还原落盘，并附带 `SOLUTION.md` 元数据文件。 |
| `function_to_schema(func)` / `get_all_tool_schemas()` | 将上述函数导出为兼容 OpenAI / Anthropic 的 function schema，可直接放进 tool-calling 循环里。 |

这个包还附带了 **FFI 提示词**（`FFI_PROMPT_SIMPLE`、`FFI_PROMPT`），用于说明 [TVM FFI](https://tvm.apache.org/ffi/) 绑定 API，这是该生态中把 CUDA kernel 暴露给 Python 的推荐方式。

### 4.3 具体示例

**`pack_solution_from_files`**：*“这是我的 `./attention_kernel_v3/` 目录，帮我打包成可提交的 solution。”*

调用 `pack_solution_from_files("./attention_kernel_v3", spec=BuildSpec(language="cuda", target_hardware=["cuda"], entry_point="kernel.cu::sparse_attn"), name="attn_v3", definition="sparse_attention", author="me")`，生成一份可以直接喂给 sanitizer 或 NCU 工具的 `Solution` JSON。

**`flashinfer_bench_run_sanitizer`**：*“在花时间跑 NCU 之前，先看看我的 kernel 内存安不安全？”*

调用 `flashinfer_bench_run_sanitizer(solution, workload, sanitizer_types=["memcheck", "racecheck"])` 并解析文本报告；如果发现 `Invalid __global__ write`，就报告出错的 block / thread ID，并在 kernel 修干净之前*跳过* NCU。

**`flashinfer_bench_list_ncu_options`**：*“做 roofline 分析应该采集哪套 NCU section 集合？”*

调用该辅助函数解析 `--list-sets` 输出，根据负载规模在 `basic`、`detailed` 和 `full` 之间选出 `detailed`，并把结果作为 `set=` 传给下一次 NCU 运行。

**`flashinfer_bench_run_ncu`**：*“在真实竞赛负载下对这个 kernel 做 profiling。”*

执行 `flashinfer_bench_run_ncu(solution, workload, set="detailed", page="details", kernel_name="sparse_attn.*", timeout=120)`，拿回文本报告后提取 SM occupancy、L2 命中率和 DRAM 带宽汇总成简报，方便下一轮判断瓶颈在计算还是访存。

**`extract_solution_to_files`**：*“我有一份上周提交的 `solution.json`，帮我还原成工作目录。”*

调用 `extract_solution_to_files(solution, "./work/attn_v3")`，将每个 `.cu` / `.py` 源码文件连同记录规格的 `SOLUTION.md` 写回磁盘，方便接着改代码。

**`function_to_schema` / `get_all_tool_schemas`**：*“把这些工具作为原生 tool call 暴露给我的 OpenAI agent。”*

运行 `schemas = get_all_tool_schemas()`，然后以 `tools=schemas` 传给 `client.chat.completions.create(...)`。Agent 立刻就能把 `flashinfer_bench_run_ncu` 等函数当成一等公民调用，不需要额外写封装代码。

**FFI 提示词（`FFI_PROMPT_SIMPLE` / `FFI_PROMPT`）**：*“用 TVM FFI 封装这个 CUDA kernel，好让我能从 Python 调用它。”*

把 `FFI_PROMPT` 注入 system message，随后按照真正能编过的 `tvm.ffi.register_func` 写法生成 `binding.py`，避免 agent 凭空写出在竞赛 runner 上静默失败的 PyTorch 风格 `torch.utils.cpp_extension.load` 调用。

### 4.4 我实际在用哪些

写 kernel 时，我的紧凑迭代循环是这样的：

1. `pack_solution_from_files(...)` → 生成 `Solution` JSON。
2. `flashinfer_bench_run_sanitizer(...)` 开启 `memcheck` + `racecheck`：在消耗 NCU 时间之前先把明显的越界和竞态问题抓出来。
3. `flashinfer_bench_run_ncu(..., set="detailed", page="details")`：拿到 roofline 数据，把文本直接回传给 agent 继续迭代。

这三个工具全都接收纯 JSON、返回纯字符串，正因如此它们非常适合放进 tool-calling 循环里，轮次之间没有任何隐藏的 Python 状态需要协调。

---

## 5. TensorRT-LLM 的 Skills

### 5.1 存放位置

TensorRT-LLM 在仓库根目录维护了一份 [`AGENTS.md`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/AGENTS.md) [6]。它的规范观点鲜明且非常实用，并与按模块拆分的开发者指南配套使用（例如 `tensorrt_llm/_torch/modules/ATTENTION_DEVELOPER_GUIDE.md` 和 `.../fused_moe/MOE_DEVELOPER_GUIDE.md`），`AGENTS.md` 明确要求 agent 在改动对应文件前必须先读这些指南。

它还留了一个 `CLAUDE.local.md` 扩展口子：只要该文件放在 `AGENTS.md` 同级目录，agent 就会读取并把它视为开发者个人对公共规范的覆盖。个人贡献者可以借此配置机器本地习惯（比如自定义的 `GH_CONFIG_DIR`），而不污染公共文档。

### 5.2 不能让 Agent 忘记的规则

直接摘自当前版本的 `AGENTS.md`：

* 任何 C++ 和 Python 改动都要先读并遵守 `CODING_GUIDELINES.md`。
* 每个新文件都要加 NVIDIA 版权头；修改已有文件时要更新年份。
* 提交时用 `git commit -s` 添加 DCO sign-off；切勿在 sign-off 行里给 AI 工具署名，交给 `git` 自动处理即可。
* PR 标题格式：`[JIRA/NVBUG/None][type] description`，例如 `[TRTLLM-5516][perf] optimize cuda graph padding`。
* 运行 `tests/integration/` 下任何测试前，先设置 `LLM_MODELS_ROOT`。
* Pre-commit hook 可能会自动改写文件；如果发生改写，重新暂存并再次提交（不要用 `--amend`，也不要跳过 hook）。
* Python 导入规范：写 `from package.subpackage import module`，不要写 `from module import Class`。
* **TensorRT 后端已进入遗留维护状态。** 新功能统一开发在 PyTorch 后端（`LLM(backend="pytorch")`）或 AutoDeploy（`LLM(backend="_autodeploy")`）上。`TrtLlmArgs`、`trtllm-build`、`trtllm-refit` 和 `convert_checkpoint.py` 仅接受 bug 修复。

### 5.3 架构速查表

公共 C++ 核心通过 Nanobind 在多个后端之间共享（包括调度、batch manager、KV cache、decoder 和采样）。对 agent 最关键的入口文件如下：

| 文件 | 职责 |
|------|------|
| `tensorrt_llm/llmapi/llm.py` | 面向用户的 `LLM(...)` API。 |
| `tensorrt_llm/llmapi/llm_args.py` | `BaseLlmArgs` / `TorchLlmArgs` / `TrtLlmArgs` 的 Pydantic schema。 |
| `tensorrt_llm/llmapi/llm_utils.py` | 针对特定模型的默认覆盖项（attention kernel、量化、投机解码、缓存）。 |
| `tensorrt_llm/_torch/pyexecutor/` | 默认的 PyTorch executor 路径。 |
| `tensorrt_llm/_torch/auto_deploy/shim/ad_executor.py` | 包装在 `PyExecutor` 外层的 AutoDeploy 适配层。 |
| `tensorrt_llm/executor/executor.py` | 与后端无关的 `GenerationExecutor`。 |
| `tensorrt_llm/models/automodel.py` | 模型自动注册表，依据 HF 配置中的 `architectures` 字段解析。 |

请求执行流程（值得原样贴进 agent prompt）：

```text
HuggingFace Model → LLM API → Executor (PyTorch / AutoDeploy / TensorRT)
    → Scheduler → Model Forward → Decoder → Sampling → Generated Tokens
```

### 5.4 两个本地 Skill

除了 `AGENTS.md`，仓库还在 `.claude/skills/` 下提供了两个限定场景的配套 skill：

* **`ci-failure-retrieval`**：通过 CI API 拉取 Jenkins 测试结果的分步脚本。当 `/bot run` 跑红，你希望 agent 直接去抓日志而不用自己复制粘贴 URL 时非常顺手。
* **`examples/configs/database/` 下的参考配置**：覆盖多种“模型 × GPU × ISL/OSL × 并发度”组合的 Pareto 最优服务配置。`AGENTS.md` 明确要求 agent 以这些配置为起点，不要从零手调。

### 5.5 具体示例

**提 PR 时的 `AGENTS.md` 规则**：*“开一个 PR，在 `_torch/modules/fused_moe/` 里新增一条 MoE 专家并行路径。”*

先读 `MOE_DEVELOPER_GUIDE.md`，给每个新文件加上 NVIDIA 版权头，用 `git commit -s` 提交，把 PR 标题写成 `[TRTLLM-12345][feat] add EP path to fused MoE`；当 pre-commit 自动改写文件时克制住 `--amend` 的冲动，改为重新暂存并再次提交。

**`ci-failure-retrieval`**：*“我 PR 上最近一次 `/bot run` 红了，把具体报错拉回来。”*

按 skill 里的 Jenkins API 步骤定位失败 stage（`DGX_H100-4_GPUs-PyTorch-1`），拉取包含首个 `FAILED` 的原始 `stderr` 片段，并贴出前后 30 行上下文，方便你决定是跑 `/bot run --disable-fail-fast` 还是在本地修复。

**参考配置**：*“在 8×H200 上起一个 Llama-4-Maverick 服务，给一份靠谱的初始配置。”*

复制 `examples/configs/database/llama-4-maverick-17b-128e-instruct-fp8.yaml`，核对 ISL、OSL 和并发度是否贴合目标负载，然后运行 `trtllm-serve --port 8000 --config <file>`，不必从头瞎猜 `max_batch_size`、`kv_cache_free_gpu_memory_fraction` 和 `moe_backend`。

**`test_to_stage_mapping`**：*“`test_llm_args::test_kv_cache_config` 是在哪个 CI stage 里跑的？”*

执行 `python scripts/test_to_stage_mapping.py --tests "test_kv_cache_config"`，拿到对应的 stage 名称（例如 `A10-PyTorch-1`），从而知道它落在哪类 runner 和 GPU 上，提前判断这个 PR 需不需要加 `--extra-stage`。

### 5.6 我实际在用哪些

改动涉及 PyTorch 后端时，我的常规开发循环如下：

```bash
# 1) Unit test for the specific file I'm changing
pytest tests/unittest/llmapi/test_llm_args.py -v

# 2) Integration test once the unit test passes
LLM_MODELS_ROOT=/path/to/models pytest tests/integration/defs/...

# 3) Benchmark against a reference config
trtllm-bench --model throughput --dataset ...
trtllm-serve --port 8000 --config examples/configs/database/<model>.yaml
```

`AGENTS.md` 里的反模式章节已经帮我避过好几次坑，尤其是“受保护 API”规则（修改 `LLM` API 签名会导致 `tests/unittest/api_stability` 失败）以及“一个 PR 只做一件事”的规则。

---

## 6. 其他值得借鉴的周边 Skills

上面四个推理和 kernel 框架是我每天都在用的主力，但 `SKILL.md` 和 `AGENTS.md` 这股浪潮也已经蔓延到 LLM 生命周期的其余环节。本节按**训练**、**优化与 kernel**、**推理运行时**三块做个精简盘点，主要回答“外面还有哪些现成工具，我什么时候会用到它们”。

### 6.1 训练

#### 6.1.1 `huggingface/skills`：大而全的技能合集

[`huggingface/skills`](https://github.com/huggingface/skills) [7] 是我目前见过覆盖面最广的技能包：根目录有一份 `agents/AGENTS.md` 注册表，下面配了 11 个独立的 `SKILL.md` 目录。与 LLM 工作最相关的几项如下：

| Skill | 功能说明 |
|-------|----------|
| `hf-cli` | 操作新版 `hf` CLI：鉴权、缓存、仓库、collections、HF Jobs、Inference Endpoints 和 buckets，用来替代已弃用的 `huggingface-cli`。 |
| `huggingface-llm-trainer` | 在 HF Jobs 云端 GPU 上通过 **TRL** 或 **Unsloth** 跑 SFT / DPO / GRPO / 奖励模型训练，涵盖数据集准备、硬件选型、成本估算、Trackio 监控和 GGUF 转换。 |
| `huggingface-vision-trainer` | 在 HF Jobs 上训练目标检测（D-FINE、RT-DETR v2、DETR、YOLOS）、图像分类（timm、ViT / DINOv3）以及 SAM / SAM2 分割模型。 |
| `huggingface-community-evals` | 使用 `inspect-ai` 和 `lighteval` 做本地评测，自动在 vLLM、Transformers 和 accelerate 后端之间做选择。 |
| `huggingface-trackio` | 训练任务的实验追踪与告警，支持同步到 HF Spaces。 |
| `huggingface-datasets` | Dataset Viewer API 工作流（分页、检索、过滤、parquet URL 获取）。 |
| `huggingface-tool-builder` | 生成可复用的脚本，将多个 HF API 调用组合起来。 |
| `huggingface-paper-publisher` / `huggingface-papers` | 在 HF 上发布或检索论文，并关联对应模型、数据集和 Spaces。 |
| `transformers-js` | 在 JS / TS 环境（浏览器以及 Node / Bun / Deno，借助 WebGPU / WASM）中运行 Transformers 模型。 |

**值得照搬的做法：** 在仓库里放一份专门用来*描述*其他 skill 的 `agents/AGENTS.md`（“如果用户提到 X，就去读 `skills/X/SKILL.md`”），这样 agent 不用扫描整个仓库就能找到对口的 skill。

**示例：**

**`hf-cli`**：*“把最新的 Qwen3 权重下载到我们的共享 HF 缓存目录里。”*

运行 `hf auth login`，随后执行 `hf download Qwen/Qwen3-8B --local-dir $HF_HOME/Qwen3-8B`，校验哈希并打印落盘路径。

**`huggingface-llm-trainer`**：*“在单卡 H100 上用我们的 `internal/customer-support` 数据集对 Llama-3.1-8B 做 SFT，训完转成 GGUF。”*

编写 TRL Jobs 配置（PEP 723 UV 脚本），选定 H100×1 硬件档位并给出费用估算，接入 Trackio，启动 `hf jobs run`；训练完成后执行 GGUF 转换（默认 `Q4_K_M`），并把两份产物推送到 Hub。

**`huggingface-vision-trainer`**：*“在我们 COCO 格式的停车场数据集上微调 RT-DETR v2。”*

校验标注文件，配置 Albumentations 数据增强，选定 L4 GPU 档位并启动 Jobs 任务，通过 Trackio 监控 mAP / mAR，最后推送带有评测结果表的模型卡片。

**`huggingface-community-evals`**：*“在本地用 GSM8K 和 MMLU 评测我们微调好的模型。”*

为了提速选用 `vllm` 后端，编写包含两项任务的 `inspect-ai` 配置，在本地 GPU 上针对 checkpoint 跑完评测，生成包含各任务分数的 Markdown 报告。

**`huggingface-trackio`**：*“如果训练 loss 开始发散，发通知提醒我。”*

配置一条连到团队 Slack webhook 的 Trackio 告警规则，在 `loss > 10` 或 `grad_norm > 100` 时触发，并用一次人工构造的失败任务验证告警确实生效。

**`huggingface-datasets`**：*“找出 `HuggingFaceH4/ultrachat_200k` 里所有系统提示词提到 `coding` 的行。”*

使用带 `filter=contains(system, 'coding')` 的 Dataset Viewer API 分页拉取结果，将过滤后的子集写成本地 parquet 文件。

**`huggingface-tool-builder`**：*“这个模型卡片更新操作我每周都要重跑一次。”*

编写一个可复用的 `update_model_card.py` UV 脚本，从 Trackio 拉取最新评测分数、渲染 Markdown 表格并通过 `HfApi` 推送，并将参数外置，下周直接独立运行即可，不用再重新写 prompt。

**`huggingface-paper-publisher`**：*“把我们的 arXiv 论文发到 HF 上，顺便关联模型和数据集。”*

创建论文页面、认领作者身份、补上 `models` 和 `datasets` 反向链接，并生成发布公告的 Markdown 文本。

**`transformers-js`**：*“在我们的 React 应用里直接跑 DistilBERT 情感分析，不要搭后端。”*

搭建一段基于 WebGPU 的 `@xenova/transformers` 代码片段，锁定一个验证可用的量化模型，并加上一次预热调用来隐藏首次请求延迟。

#### 6.1.2 NVIDIA NeMo：`AGENTS.md` 加 skill 目录

NeMo 旗下有两个仓库采用了这套模式：

**`NVIDIA-NeMo/Automodel`** [8] 在顶层放了一份包含硬性规则的 `AGENTS.md`（ruff 单行长度 120、只用 `uv` 禁用 `pip install`、可选依赖统一走 `safe_import()`、Google 风格 docstring、NVIDIA 版权头），外加 `skills/` 下六个职责明确的 skill：

| # | Skill | 用途 |
|---|-------|------|
| 1 | `model-onboarding` | 接入新的 LLM / VLM / OMNI / MoE / dLLM / 文生图 / 文生视频模型家族。 |
| 2 | `developer-guide` | 环境搭建与日常开发工作流。 |
| 3 | `recipe-development` | 创建和修改训练与评测 recipe。 |
| 4 | `distributed-training` | FSDP2、HSDP、流水线并行和上下文并行。 |
| 5 | `parity-testing` | 与参考实现做数值正确性校验。 |
| 6 | `launcher-config` | Slurm 和 SkyPilot 作业提交配置。 |

这份 `AGENTS.md` 还写明了测试套件抓不到、但非常关键的隐性不变量：模型必须在 `MODEL_ARCH_MAPPING` 注册；MoE 模型需要混入 `MoEFSDPSyncMixin` 才能在 FSDP2 下正确同步专家梯度；融合后的 QKV / GateUp 投影采用**交错排布（interleaved layout）**以保证 TP 在 attention head 和专家之间均匀切分；`BackendConfig` 是选择 kernel 实现的唯一合法入口。

**示例：**

**`model-onboarding`**：*“添加对新架构 DeepSeek-V3.2 的支持。”*

创建 `components/models/deepseek_v3_2/{model.py, state_dict_adapter.py, config.py}`，继承 `PreTrainedModel` 与 `HFCheckpointingMixin`（因为是 MoE，再额外混入 `MoEFSDPSyncMixin`），把架构名注册进 `MODEL_ARCH_MAPPING`，在 `capabilities.py` 中声明 `supports_fp8=True` 和 `supports_moe=True`，补齐 HF ↔ NeMo 权重键名映射，然后提 PR。

**`developer-guide`**：*“在这台机器上搭一套全新的开发环境。”*

执行 `uv sync`（而非 `pip install`），核查 Python 3.10+ 和 PyTorch 2.6+，先跑一次 `ruff format . && ruff check --fix .` 冒烟，再确认 `pytest -q` 全绿之后才开始改正式代码。

**`recipe-development`**：*“给我们的 8×H100 机器写一份 Llama-3.1-70B 的 SFT recipe。”*

生成 `recipes/llm/llama31_70b_sft.yaml`，填好 `_target_: ...LlamaForCausalLM`，把 `build_model`、`build_optimizer`、`build_dataloader` 和 `build_trainer` 指向对应组件，并在数据路径处留好 TODO 方便接入你自己的 parquet 文件。

**`distributed-training`**：*“用 FSDP2 + 8 路 TP + 上下文并行训练这个 70B 模型。”*

通过 `infrastructure.py` 构建 device mesh，配置 FSDP2 切分策略，检查 MoE 梯度同步 mixin 是否开启，并在扩卡之前先放一个在 2 个节点上跑单步前向 / 反向的验证脚本。

**`parity-testing`**：*“验证我们移植的模型和参考 HF 实现的 logits 误差在 1e-3 以内。”*

写一个测试，用相同随机种子加载 HF checkpoint 和移植后的 NeMo 模型，对同一份固定输入跑一次前向，断言 `torch.allclose(logits_hf, logits_nemo, atol=1e-3, rtol=1e-3)`；一旦超差，顺着差异指回权重映射问题。

**`launcher-config`**：*“把这个 recipe 提交到我们的 Slurm 集群。”*

编写包含正确 `#SBATCH --gpus-per-node=8 --nodes=4 --time=24:00:00`、容器入口以及 `WANDB_API_KEY` / `HF_TOKEN` 环境变量透传的 Slurm 提交脚本；如果集群规格有变，也支持切到 SkyPilot。

**`NVIDIA-NeMo/Megatron-Bridge`** [9] 在 2026 年 3 月新增了 [`skills/`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/skills) 目录，面向 Cursor、Claude Code 和 Codex 提供结构化指南，涵盖新增模型支持、开发环境搭建和性能调优。文档站里还有专门的 [Agent Skills Reference](https://docs.nvidia.com/nemo/megatron-bridge/latest/skills-index.html) 索引页。

**示例**：*“把我们的 HF Llama-3.2-1B checkpoint 转成 Megatron-Core，并校验往返转换精度。”*

阅读“新增模型支持”skill，调用 `AutoBridge.from_hf_pretrained("meta-llama/Llama-3.2-1B")` 实例化 Megatron 模型，再导出回 HF 格式，最后用该 skill 的校验步骤对原始 HF checkpoint 和往返转换后的权重做固定输入前向比对。

#### 6.1.3 Axolotl 与“研究技能包”模式

[`axolotl-ai-cloud/axolotl`](https://github.com/axolotl-ai-cloud/axolotl/blob/main/AGENTS.md) [10] 自带了一份 `AGENTS.md`，写明了框架要求的 YAML 配置写法、FSDP 设置、上下文并行以及压缩模型保存约定。社区也维护了一个 `axolotl` skill（位于 `orchestra-research/ai-research-skills`），把同一套约定包装成 `SKILL.md` 格式，方便更习惯按目录分拆 skill（而不是读一整份 `AGENTS.md`）的 agent 使用。

整套 `orchestra-research/ai-research-skills` 技能包 [11] 把 `awq`、`gptq` 和 `axolotl` 并排放在一起；如果你想在团队内部搭建一套“单仓库、多小型研究任务 skill”的体系，这是一个不错的参考样本。

**示例**：*“用 Axolotl 在我们的偏好数据集上通过 QLoRA + ORPO 微调 Mistral-7B。”*

生成包含 `rl: orpo`、`adapter: qlora`、适配 4×A100 节点的 FSDP 设置以及遵循 skill 要求的压缩 `save_safetensors` 开关的 Axolotl YAML，执行 `accelerate launch -m axolotl.cli.train config.yml` 启动训练，并给出最终 adapter 输出路径。

### 6.2 优化与 Kernel

#### 6.2.1 `agent-gpu-skills`：按抽象层级组织的 Kernel 技能

[`slowlyC/agent-gpu-skills`](https://github.com/slowlyC/agent-gpu-skills) [12] 不是按框架来分，而是按**抽象层级**组织的，这恰好贴合工程师写 kernel 时的真实思考方式：

| Skill | 层级 |
|-------|------|
| `cuda-skill` | PTX / CUDA C++ |
| `cutlass-skill` | CUTLASS / CuTe DSL |
| `triton-skill` | Triton（Python DSL） |
| `sglang-skill` | 上层 LLM 推理服务层 |

每个 skill 都打包了文档库、源码参考和安装脚本，让 agent 能按层级调出对应的示例代码。

**示例：**

**`cuda-skill`**：*“写一个 FP16 原地 LayerNorm 的原生 CUDA kernel。”*

参考内置的 PTX / CUDA C++ 片段，写出使用 warp 级规约的 `layernorm.cu`，设好 `blockDim.x = 256`，补上启动配置和 `cudaGetLastError()` 检查。

**`cutlass-skill`**：*“用 CUTLASS 3.x CuTe DSL 给 H100 写一个 BF16 GEMM。”*

选用 `cutlass::gemm::collective::CollectiveMma` 与 `<128, 128, 64>` 的 tile 形状，引入 `cutlass::arch::Sm90`，配置好 epilogue 并接上宿主机调用入口。

**`triton-skill`**：*“用 Triton 写一个融合 RMSNorm + 残差相加的 kernel。”*

使用 `@triton.jit` 配好正确的 `BLOCK_SIZE` 自动调优，同时写出对照 `torch` 参考实现的正确性测试和 `triton.testing.perf_report` 基准测试。

**`sglang-skill`**：*“把这个新写的 Triton kernel 集成进 SGLang 的推理路径。”*

读取安装脚本，将 kernel 放进 `python/sglang/jit_kernel/`，通过 `register_custom_op` 完成注册，并在模型 forward 里接上调用点。

#### 6.2.2 把 Kernel 生成竞赛当成 Skill 来用

第 4 节提到的 [**FlashInfer MLSys '26 starter kit**](https://github.com/flashinfer-ai/flashinfer-bench-starter-kit) 同时也可以当作一份“如何配合 coding agent 编写 CUDA / Triton kernel”的 skill 来用，因为 `scripts/run_local.py`、`scripts/pack_solution.py`、`flashinfer_bench_run_ncu` 和 `flashinfer_bench_run_sanitizer` 全都是围绕 agent 循环调用来设计的。对于“写 kernel 的 agent 在两轮对话之间到底该干什么”这个问题，这是目前最直接的答案。

社区里还有一份整理好的 [`cutlass-triton`](https://playbooks.com/skills/a5c-ai/babysitter/cutlass-triton) skill [13]，聚焦 GEMM 配置生成、epilogue 算子、tile / warp 调优以及与 cuBLAS 的基准对比。如果你想单独切出一个只管 GEMM 的窄领域子 skill，拿它当模板很合适。

**示例**：*“在 H100 上为 `M=8192, N=8192, K=8192` 生成一个调优后的 BF16 GEMM，并与 cuBLAS 对比。”*

输出一份采用 `<128, 256, 64>` tile、4 级流水线和融合 bias epilogue 的 CUTLASS 配置，与 `torch.matmul` 同场跑分，打印两者的 TFLOPS 以及相对 cuBLAS 理论上限的百分比。

#### 6.2.3 量化相关 Skills

训练后量化天然适合做成 skill，因为每种方法（AWQ、GPTQ、FP8、SmoothQuant 等）都有比较固定的流程。`orchestra-research/ai-research-skills` 技能包 [11] 中的 `awq` 和 `gptq` 条目封装了 `llm-compressor` 以及 `auto-gptq` / `autoawq` 流程（校准数据、group size、kernel 选择与精度校验）。我重点关注的是 `llm-compressor`，它是如今已经归入 `docs.vllm.ai/projects/llm-compressor/` 的上游量化流水线。

**示例：**

**`awq`**：*“把这个 Llama-3.1-70B 做成 AWQ 4-bit，好让它能塞进两张 A100。”*

从 `pile-val` 准备 128 条校准样本，以 `group_size=128, zero_point=True` 运行 `AutoAWQForCausalLM.from_pretrained(...).quantize(...)`，在 WikiText 上评估 PPL 确认退化小于 1%，然后写出 AWQ checkpoint。

**`gptq`**：*“把我们的 Qwen2.5-32B 做成 GPTQ 4-bit，给 ExLlamaV2 后端用。”*

以 `bits=4, group_size=128, desc_act=True` 运行 `auto-gptq`，验证困惑度，按 `exllamav2` 排布保存权重，并打印在 vLLM 下启动该模型的命令。

### 6.3 推理运行时

#### 6.3.1 `llama.cpp`：原生支持 Skills、AGENTS.md 与 MCP

`ggml-org/llama.cpp` 在 2026 年初为其 agent server 合入了 [Skills、AGENTS.md 和 MCP 支持](https://github.com/ggml-org/llama.cpp/commit/c42a7477f44b47f0ab9abc8ce6e6f11743a859d7) [14]。它这套实现最出彩的地方在于定义了一套清晰、值得仿照的加载模型：

* `SKILL.md` 目录按当前工作目录**在每个会话里动态发现**，并注入到 agent 配置中。
* `AGENTS.md` 文件**同样按会话动态发现**并作为 prompt 段落注入，使项目级规范能与全局 skills 自然叠加。
* MCP server 在服务启动时初始化（仅限 Unix），对应工具全局注册并对所有会话可见。

会话级开关包括 `enable_skills: bool`、`enable_agents_md: bool` 和 `skills_paths: list`。如果你琢磨过“一个推理服务到底应该怎么把 agent skills 暴露出来”，这是一份很干净的参考实现。

**示例**：*“在我们的项目仓库里启动 llama.cpp agent server，并加载仓库自带的 AGENTS.md。”*

运行 `llama-agent --enable-skills --enable-agents-md --skills-paths ~/.llama/skills:./skills --model ./llama-3.1-8b-q4.gguf`。当会话在项目的 `cwd` 下打开时，本地 `AGENTS.md` 会作为 prompt 段落注入，本地 `skills/` 目录也会拼接到全局 skills 路径上，从而让项目级规则自动覆盖全局默认配置。

#### 6.3.2 元技能：skill-creator 与 agentskills.io 规范

每次准备写新 skill 时，我都会翻回下面两件基础设施：

1. **[`openai/skills/.system/skill-creator/SKILL.md`](https://github.com/openai/skills/blob/main/skills/.system/skill-creator/SKILL.md)** [15]：一个专门用来创建其他 skill 的 skill。既可以当模板看，也可以在需要时让 agent 现场按需生成新 skill。
2. **[agentskills.io](https://agentskills.io/) 规范**：定义 `SKILL.md` YAML frontmatter（`name`、`description`，以及可选的 `license`、`metadata` 等）的通用格式，vLLM、SGLang、FlashInfer-Bench、llama.cpp 和 HuggingFace 都在遵循它。按这份规范编写，你的 skill 不用修改就能在 Claude Code、Cursor、Codex、Gemini CLI 和 llama.cpp agent server 之间通用。

**示例：**

**`skill-creator`**：*“新建一个叫 `trtllm-kv-cache-debug` 的 skill，用来运行我们自定义的 KV-cache 转储脚本并汇总输出。”*

生成符合 agentskills.io 规范的 `skills/trtllm-kv-cache-debug/SKILL.md`（带 `name: trtllm-kv-cache-debug` 和 `description: "..."` frontmatter）、`scripts/dump_kv_cache.py`、调用示例，以及指向 TensorRT-LLM KV-cache 文档的 `references/` 子目录；并按 skill-creator 的约定，在正文教程前加上 `# Rules` 章节。

**agentskills.io 规范校验**：*“检查一下我们内部这 12 个 skill 能不能不改一行直接加载到 Cursor、Claude Code 和 Codex。”*

对每个 `SKILL.md` 跑 linter：检查 `name` 是否为 slug 命名、`description` 是否在 1024 字符限制以内、frontmatter 是否为严格 YAML（不含制表符）、正文是否以规则开头，以及顶层 `/skills/<name>/` 目录名是否与 `name` 一致。任何无法跨运行时无损加载的 skill 都会直接报错。

---

## 7. 几点收获

1. **Skill 形态正在收拢为三种格式：** `SKILL.md` 插件包（vLLM、HuggingFace、NeMo Automodel、SGLang）、放在仓库根目录的 `AGENTS.md`（SGLang 文档、TensorRT-LLM、Axolotl、NeMo Automodel），以及以 tool schema 形式暴露的 Python `agents` 模块（FlashInfer）。它们并不互斥：TensorRT-LLM 和 SGLang 同时使用 `.claude/skills/` 和 `AGENTS.md`；HuggingFace 把 `AGENTS.md` 当成多个 `SKILL.md` 的*注册表*；llama.cpp 则在每个会话里同时加载两者。
2. **投入产出比最高的往往是最枯燥的 skill：** “把这个服务部署起来”、“给那个端点跑 benchmark”、“先跑 sanitizer 再跑 NCU”、“在 HF Jobs 上用 TRL 做微调”。它们把隐性的运维操作经验变成了可复现的自动化流程。
3. **把 agent 指引到对口的速查表，** 而不是丢给它整个仓库。`AGENTS.md` 链接到的分模块开发者指南（attention、MoE、分布式训练、数值一致性测试），才是真正能防止 agent 破坏测试套件未覆盖到的隐性不变量的关键。
4. **永远对照上游源码核实参数。** 这是我往每一份新 agent 配置里都会复制粘贴的唯一一条铁律，直接来自 SGLang 文档仓库的 `AGENTS.md`。
5. **按抽象层级而不是按框架来组织 kernel skills。** `agent-gpu-skills`（CUDA → CUTLASS → Triton → 推理服务层）的划分方式，和这类工作的实际拆解逻辑是吻合的。
6. **遵循 [agentskills.io](https://agentskills.io/) 规范，** 让同一份 skill 能在 Claude Code、Cursor、Codex、Gemini CLI 和 llama.cpp agent server 里通用。

我会把这篇文档当作一份持续更新的补丁来维护，以后有新 skill 合入，就会回来更新上面的表格。

---

## 8. 参考资料

1. **vLLM Skills：** [`vllm-project/vllm-skills`](https://github.com/vllm-project/vllm-skills)。
2. **SGLang 主仓库 Skills：** [`sgl-project/sglang/.claude/skills/`](https://github.com/sgl-project/sglang/tree/main/.claude/skills)。
3. **SGLang 文档 AGENTS.md：** [`sgl-project/sgl-docs/AGENTS.md`](https://github.com/sgl-project/sgl-docs/blob/main/AGENTS.md)。
4. **FlashInfer-Bench agents 模块：** [`flashinfer_bench.agents` API 参考](https://bench.flashinfer.ai/docs/api/python/rst/agents)。
5. **FlashInfer-Bench starter kit：** [`flashinfer-ai/flashinfer-bench-starter-kit`](https://github.com/flashinfer-ai/flashinfer-bench-starter-kit)。
6. **TensorRT-LLM AGENTS.md：** [`NVIDIA/TensorRT-LLM/AGENTS.md`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/AGENTS.md)。
7. **HuggingFace Skills：** [`huggingface/skills`](https://github.com/huggingface/skills)。
8. **NeMo AutoModel AGENTS.md：** [`NVIDIA-NeMo/Automodel/AGENTS.md`](https://github.com/NVIDIA-NeMo/Automodel/blob/main/AGENTS.md)。
9. **NeMo Megatron-Bridge Skills：** [`NVIDIA-NeMo/Megatron-Bridge/skills/`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/skills) 与 [Agent Skills Reference](https://docs.nvidia.com/nemo/megatron-bridge/latest/skills-index.html)。
10. **Axolotl AGENTS.md：** [`axolotl-ai-cloud/axolotl/AGENTS.md`](https://github.com/axolotl-ai-cloud/axolotl/blob/main/AGENTS.md)。
11. **研究任务 Skills（AWQ / GPTQ / Axolotl）：** [`orchestra-research/ai-research-skills`](https://github.com/orchestra-research/ai-research-skills)。
12. **Agent GPU Skills：** [`slowlyC/agent-gpu-skills`](https://github.com/slowlyC/agent-gpu-skills)。
13. **CUTLASS-Triton Skill：** [`a5c-ai/babysitter` 中的 `cutlass-triton`](https://playbooks.com/skills/a5c-ai/babysitter/cutlass-triton)。
14. **llama.cpp agent server：** [feat(agent-server): add Skills, AGENTS.md, and MCP support](https://github.com/ggml-org/llama.cpp/commit/c42a7477f44b47f0ab9abc8ce6e6f11743a859d7)。
15. **OpenAI skill-creator：** [`openai/skills/.system/skill-creator/SKILL.md`](https://github.com/openai/skills/blob/main/skills/.system/skill-creator/SKILL.md)。
16. **Anthropic Skills 模板：** [`anthropics/skills`](https://github.com/anthropics/skills)。
17. **agentskills.io 规范：** [https://agentskills.io/](https://agentskills.io/)。

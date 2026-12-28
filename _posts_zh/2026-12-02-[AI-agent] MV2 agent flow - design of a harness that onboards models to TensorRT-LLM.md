---
title: "MV2 agent flow 设计拆解：让 Coding Agent 把模型接入 TensorRT-LLM"
date: 2026-12-02
categories: [AI Agent, harness]
tags: [AI Agent, harness engineering, coding agent, TensorRT-LLM, Modeling V2, model onboarding, Claude Code, Codex, orchestration, Slurm, evaluation]
description: 拆解 TensorRT-LLM 仓库里的 trtllm_modeling_v2 agent flow：从 Modeling V2 的目录隔离出发，说明这个持续数十小时、多 worker 并行、跑在共享 GPU 集群上的 coding agent harness 如何用纯文件状态、单源决策表、稀疏 worktree、只读 commit 快照、三条检查规则与基于 POSIX 文件协议的 GPU 调度器把一个 HuggingFace checkpoint 接入引擎，复盘它三周内从 4.7 万行降到 3.2 万行的演化，并系统梳理对整个项目、agent-native 代码库治理以及强模型时代 harness 开发的深层反思。
mermaid: true
---

这篇文章拆解 TensorRT-LLM 仓库里的 `trtllm_modeling_v2`（下文简称 **MV2 agent flow** 或 **flow**）。给它一个 HuggingFace checkpoint 和一份需求说明（目标 GPU 架构、并行布局、需要支持的 feature、精度参考），它驱动一组 coding agent（Claude Code 或 Codex）写出对应的 TensorRT-LLM **Modeling V2** 实现，在 GPU 上跑完验证，最后交出一条可直接提 PR 的分支和逐项可追溯的检查结论。

和常见的单脚本循环调 LLM 不同，这是一个面向真实推理引擎的长周期 harness。一次完整运行通常持续几十小时，最多 8 个 coding worker 在各自的 git worktree 里并行写算子和模型代码。背后还要处理共享 Slurm GPU 集群上的排队、显存残留、allocation 到期交接、节点抢占以及跨节点 disaggregated serving 部署。

它在 2026 年 11 月初合入主线，之后三周内经历了两次未合入的整体重写和几轮删改，Python 源码从 47,375 行降到 32,160 行。本文所有机制、数字和代码引用均以 TensorRT-LLM `main` [`d557195515`](https://github.com/NVIDIA/TensorRT-LLM/tree/d55719551593980d1a59d8f7914ffd8624a1e021/agent-flow/agent_flow/workflows/trtllm_modeling_v2)（2026-12-01）和对应公开 PR 为准。未特别注明的相对路径均相对于 `agent-flow/agent_flow/workflows/trtllm_modeling_v2/`，带行号的引用（如 `run/orchestrator.py:1539`）对应上述 commit。

---

# 1. 背景：Modeling V2 和为什么需要一套专门的 Harness

## 1.1 Modeling V2 的目录隔离与可执行算子契约

理解 MV2 agent flow，得先看它服务的对象：TensorRT-LLM 的 **Modeling V2**。

之前的 Modeling V1 做法是让所有模型尽量共用一套 `Attention`、`MoE`、`Linear` 和权重加载模块，新模型的特有逻辑以配置项和 `if/else` 分支进入公共路径。全手工开发时这样能减少代码总量。但随着模型结构越来越异构（MLA、混合线性与全注意力、不同 MoE 路由和量化格式、多模态视觉塔、投机解码草稿头），改几行公共代码常常牵连几十个老模型，评审和回归成本很高。

Modeling V2 的出发点写在 `tensorrt_llm/_torch/modeling_v2/README.md` 第一段：

> With coding agents, writing specialized model code and kernels is cheap. Reviewing and maintaining changes to code that every model shares is the expensive part.

思路很直接：既然 coding agent 已经把写一份专用模型代码和 kernel 封装的成本降下来了，最贵的环节就变成了评审和维护所有模型共用的代码。Modeling V2 让每个模型家族和每种部署形态各自保有独立代码，共享层只留 serving runtime 和一个算子目录（`catalog/`）。改一个模型的 forward 或权重切分不会弄坏另一个模型，代价是不同模型之间会有重复代码。

在 `d557195515` 上，`tensorrt_llm/_torch/modeling_v2/` 已有 10 个 family 目录、38 份模型实现，Python 代码约 103.6 万行，配套单测约 29.2 万行。目录按 **family → ModelCore → Target** 三层组织：

```text
tensorrt_llm/_torch/modeling_v2/
├── _router_index.py           # 路由注册与 ModelCore 解析
├── catalog/
│   ├── _op.py                 # OpWrapper：算子的可执行契约
│   └── <category>/            # 跨 family 共用的算子入口
└── models/
    └── <family>/              # 通常对应 config.json 的 architectures[0]
        ├── routing.py         # route()：匹配具体 ModelCore，不匹配则抛 NoTarget
        ├── ops/, kernels/     # family 内部共享代码
        └── <model_core>/      # 例如 r1_0528_nvfp4__sm_10x__default
            ├── modeling.py    # 模型构造与 forward
            ├── weights.py     # checkpoint 映射、加载与切分
            └── ops/, kernels/ # 仅当前 ModelCore 使用的算子与本地变体
```

其中两个设计直接影响了后面的 agent flow。

第一是 `modeling_v2` 路由选项。LLM API 提供三档：`off`、`auto`（默认，匹配不到就回退 Modeling V1）和 `require`（匹配不到直接报错）。验证新模型时必须设成 `require`，否则引擎静默回退到 V1 后，测出来的分数根本不是新写的代码。MV2 agent flow 的每项检查都强制带上 `modeling_v2: require`。

第二是算子目录里的可执行契约 `OpWrapper`（`tensorrt_llm/_torch/modeling_v2/catalog/_op.py`）。以前算子封装靠注释说明“算什么、支持哪些形状、在哪个架构测过”，上游 kernel 一改，注释就静默过时，没有任何测试会失败。`OpWrapper` 把契约写成了代码：

- `__call__`：无状态的调用入口，权重、batch 状态和临时缓冲全部显式传参，不从 `self` 读隐式状态。
- `reference`：纯 PyTorch 写的参考实现。
- `CELLS` 与 `ARCHS`：经过 CI 实测通过的输入形状组合（`Cell(why, spec)`）和 GPU 架构枚举（如 `Arch.SM_100`、`Arch.SM_103`）。用枚举而不是字符串，拼错在 import 时直接抛 `AttributeError`。每个 `Cell` 必须写明 `why`，避免堆砌无效测试。
- `is_valid`：声明这个 kernel 会接受但静默算错的输入条件。它**从不进入推理热路径**，只在单测里通过 `validating()` 包装器介入，确认守卫能放行合法 `CELLS`，也能拦住已知会算错的输入。

连参考实现本身的数值陷阱也被收进了 `_op.py`。PyTorch 2.12 默认同时开启了 `matmul.fp32_precision = "tf32"` 和 `allow_tf32 = True`，直接写 `a.float() @ b.float()` 算出来的是 TF32（相对误差约 1e-3，比被测算子本身粗糙 30 倍）。源码注释还记录了一处实测坑：只关 `allow_tf32` 而不把 `fp32_precision` 切到 `"ieee"`，结果依然走 TF32，参考侧会偏移 0.035。因此 `_op.py` 提供了 `true_fp32_matmul()` 统一关闭两个开关：

```python
@contextlib.contextmanager
def true_fp32_matmul():
    prev_allow = torch.backends.cuda.matmul.allow_tf32
    prev_prec = getattr(torch.backends.cuda.matmul, "fp32_precision", None)
    torch.backends.cuda.matmul.allow_tf32 = False
    if prev_prec is not None:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_allow
        if prev_prec is not None:
            torch.backends.cuda.matmul.fp32_precision = prev_prec
```

（flow 的代码和文档里习惯把一份 ModelCore 实现叫作 **target**，下文统一使用 **target**。）

## 1.2 模型接入的工作量，以及单个 Agent 会话撑不住的地方

把一个 HuggingFace checkpoint 接进 Modeling V2，需要完整做完七件事：

1. 读 `config.json`、权重索引、chat template 和 HuggingFace 参考实现，理清每一层的计算和量化格式。
2. 把每一步计算映射到现有算子入口：已覆盖的复用，形状或架构没覆盖的补认证，缺失的封装或新写。
3. 逐个完成几十个算子入口的认证或实现，每个入口在目标 GPU 上跑通与 `reference` 的对比测试。
4. 编写 `modeling.py`、`weights.py`、`routing.py`，让引擎在 `modeling_v2=require` 下能加载权重并正常生成文本。
5. 在 `core` 之上叠加 feature：投机解码（MTP、EAGLE3）、多模态、KV cache 量化、chunked prefill、block reuse、disaggregated serving。
6. 在目标并行配置（如 `tp4`、`tep4`、`dep4`、`tep8`）上跑启动测试、全量 accuracy benchmark（如 GSM8K 1,319 题）和 `trtllm-serve`。
7. 补齐 CI 需要的 accuracy 测试文件、参考分条目和测试列表登记。

Modeling V2 把代码隔离开了，但每个新模型、每种新 GPU 架构和量化格式都要产出一份独立实现，工作量只会增加。直接开一个 coding agent 会话把七件事塞进 prompt，很快会在四个地方撑不住：

- **运行时间过长**：完整的真实接入通常要跑 20 到 35 小时、经历上百次 agent 派发。中途遇到进程中断、上下文膨胀、网络抖动或集群维护，如果状态没彻底落盘，就只能重来。
- **串行做算子太慢**：第 3 步是几十个互不依赖的算子任务，单会话串行写会把墙钟时间拉长好几倍。
- **GPU 在共享 Slurm 集群上**：检查必须跑在 GPU 节点的容器里，容器内通常没有 Slurm 提交客户端，allocation 还有时长上限。让 agent 自己处理排队和资源申请，既不安全，也会把大量 turn 浪费在等队列上。
- **自述不可信，但验证过重又会拖垮耗时**：agent 说“测试通过”可能是跑在旧代码上、漏了 `modeling_v2=require` 或只跑了冒烟，因此必须由 Python 在固定 commit 上出结论。但大模型加载一次就是几分钟，如果每次合入代码都重跑全套检查，大半时间会消耗在重复验证上。

## 1.3 MV2 agent flow 的分工、产出与边界

MV2 agent flow 的核心分工在 README 里写成了一句话：**Agents write code; Python owns scheduling, integration and correctness verdicts.**

它只把底层 agent CLI（Claude Code 或 Codex）当作单轮代码执行器，任务图调度、git 集成、GPU 作业队列和正确性判定全部由确定性的 Python 代码接管。

一次成功的 run 会交付以下产物：

- 一条可直接提 PR 的 git 分支，每个 commit 带 DCO 签名且通过提交审计；
- 一份交付报告与 feature 覆盖清单，标明每项检查具体在哪个 commit 上测过；
- `<branch>-bringup` 和 `<branch>-correct` 两条里程碑分支；
- `metrics.json`（turn 次数与 GPU 耗时统计）和 `issues.md`（运行中发现但超出本次范围的引擎缺陷）。

由于状态管理和验证判断都收归 Python，flow 不强依赖最贵的旗舰模型，公开 PR 里有多次用较弱模型跑完小模型完整接入的记录。

同时，有五件事是它刻意**不做**的：

- **不做性能调优**：早期版本带过 `tune` 阶段，后来整块删除（见第 8 节）。flow 只管对不对，不管快不快。
- **不做跨模型全局回归**：任务改了共享代码，run 只跑目标模型和被改文件对应的测试，跨模型回归交给后续 PR 的 CI。
- **不直接向 Slurm 申请 GPU**：账号、分区、QoS 和容器镜像属于站点配置，由外层脚本或 operator 会话负责起停和续期，flow 只往共享队列投作业。
- **不修改共享 `catalog/` 入口**：需要调整算子时，只在当前 target 自己的 `ops/` 下写本地变体，防止在 run 期间影响其他模型。
- **不凭空构造参考分**：精度下限只来自仓库已有的参考 YAML 或用户提供的分数。

---

# 2. 总体架构：六类文件工件与进程边界

## 2.1 系统拓扑

```mermaid
flowchart TB
    OP["operator（外层 agent 会话）<br/>准备 spec、起/续 GPU session、monitor wait、feedback"]
    subgraph ORCH["orchestrator 进程（单进程，跑在 CPU 主机上）"]
        SPEC["spec/<br/>task.yaml 编译成 contract.yaml"]
        START["run/startup/<br/>preflight、agent 探针、算子清点"]
        LOOP["run/orchestrator.py 主循环<br/>单线程管图 + 9 任务线程 + 8/32 检查线程 + 1 planner 线程"]
        WS["run/workspace/<br/>每任务 worktree、rebase 集成、只读 commit 快照"]
        VAL["run/validation/<br/>合同评估、检查执行、交付验证"]
        SPEC --> START --> LOOP
        LOOP --> WS
        LOOP --> VAL
    end
    AG["agent CLI 子进程（Claude Code / Codex）<br/>每个 turn 一个进程，最多 9 个槽位"]
    SPOOL[("spool 共享目录<br/>pending/ running/ done/ logs/ gangs/")]
    SESS["GPU 节点 session<br/>每节点一个容器内 watcher；多节点另有一个容器外 lead"]
    OP -->|"CLI 子命令"| ORCH
    LOOP -->|"渲染 prompt，读取决策 YAML"| AG
    AG -->|"在独立 worktree 提交代码"| WS
    AG -->|"通过 spool submit 调试"| SPOOL
    VAL -->|"每项检查投递为一个作业"| SPOOL
    SPOOL --> SESS
    SESS -->|"写入日志、回执 JSON 与 .rc"| SPOOL
```

主流程可以概括成一条线：planner 维护任务图，worker 在各自的 git worktree 里改代码并提交，Python 审计并 rebase 合入主线分支，合入时声明的检查在只读 commit 快照和 GPU spool 上执行，结论追加写入状态日志，事件攒批送回 planner，直到整份合同满足。

## 2.2 六类纯文件状态

整个 flow 没有数据库、没有消息队列、也没有常驻 RPC 服务。所有需要持久化的状态都落在六类可读文件里：

| 工件 | 磁盘位置 | 写入方 | 作用 |
| --- | --- | --- | --- |
| Spec | `task.yaml` | 启动前的外层 agent | 定义 checkpoint、硬件架构、并行布局、feature、精度参考、计算环境和各角色模型 |
| 合同与结论 | `contract.yaml`、`contract_status.jsonl` | Python | 编译出的必过检查清单，以及只追加的检查结论流水 |
| 任务图 | `graph.yaml`、`planner_events.json` | planner 提议，Python 校验落盘 | 任务 DAG（类型、依赖、允许修改路径、GPU 需求、认领的检查）和待送 planner 的事件队列 |
| 任务代码树 | `worktrees/<task_id>/` + `mv2/<slug>/<task_id>` | worker | 每任务独立的稀疏 git worktree，完成后通过 rebase 快进合入主线分支 |
| 只读快照 | `snapshots/<commit>/` | Python | 固定 commit 的只读稀疏 worktree，保证耗时几十分钟的检查始终测在同一个 commit 上 |
| GPU 作业池 | `<spool>/{pending,running,done,logs,gangs}/` | orchestrator/worker 投递，session 消费 | 基于 POSIX 原子 `rename` 的分布式 GPU 作业队列 |

全部状态用纯文件落盘带来三个直接好处：

1. **重启即续跑**。orchestrator 随时可以停掉，用同一条命令重跑就会从 `graph.yaml`、`contract_status.jsonl`、`worktrees/integrated.json` 和 `turns/` 恢复现场。哪怕上次退出前某个 worker 刚写完决策文件还没来得及处理，重启后也能直接认领，不白费几个小时的算力。
2. **跨容器零依赖**。GPU 容器里装的是推理引擎的 Python 环境，不一定装了 orchestrator 的依赖，但共享文件系统在 CPU 主机和 GPU 容器里都能直接读写。
3. **排障直接**。出问题时 `cat graph.yaml`、`tail -n 20 contract_status.jsonl`、`ls <spool>/running/` 就能看到现场，不用连数据库。

## 2.3 进程边界与代码组织

集群模式（`environment.kind: session_spool`；单机开发用 `local`，无独立 session）下共有五类进程：

- **orchestrator**：跑在能同时访问 workspace、repo checkout 和 checkpoint 的 CPU 主机上，用 `.orchestrator.lock` 保证每个 workspace 只有一个实例，每 30 秒写一次 `dispatch/orchestrator.heartbeat`。
- **agent CLI**：每个 turn 拉起一个独立的 Claude Code 或 Codex 进程，跑完退出，输入是渲染好的 prompt，输出是写入指定路径的决策 YAML。
- **watcher**：跑在每个 GPU 节点的容器内，由纯标准库的 `infra/compute/scheduler.py` 驱动，每 3 秒一个 tick 消费单节点作业。
- **lead**：仅在多节点 session 存在，每个 allocation 一个，跑在 batch host 的**容器外**（同样只需 Python 3.7+ 标准库），专门拉起跨节点的 `srun` step。
- **检查与测试 driver**：由 watcher 或 lead 拉起的 GPU 作业进程。

`trtllm_modeling_v2` 共 99 个 Python 文件、32,160 行代码，体量主要集中在调度、检查和编排三块：

- `infra/compute/`（5,389 行，其中 `scheduler.py` 2,299 行）：spool 调度器、session 渲染、跨节点 `steps.py` 和执行器。
- `checks/` 与 `checks/harness/`（合计 6,891 行）：各类检查的判定规则与目标环境内的执行 driver。
- `run/`（含 `startup/`、`validation/`、`execution/`、`workspace/`、`records/`，合计 11,678 行，其中 `orchestrator.py` 1,809 行、`workflow.py` 1,188 行）：preflight、主循环、任务派发、worktree/快照管理与合同评估。
- `spec/`（3,041 行）：`task.yaml` schema 校验与 `intake derive` 自动派生。
- `operators/`（2,223 行）：算子清点（inventory）、`vocabulary.yaml` 校验、prior art 检索与 survey 复核。
- `agents/`（1,481 行代码 + 2,697 行非 Python 模板、skill 和文档）：角色路由、turn 槽位、单源决策表与 prompt 渲染。

统一命令行入口是 `trtllm-modeling-v2`：不带子命令即启动或续跑（加 `--dry-run` 只跑 preflight 和合同编译），另有 7 个子命令：`intake derive`、`session render`、`spool`（`submit/launch/wait/status/cancel`）、`monitor`（`status/wait`）、`feedback`、`gate`（手工重跑单项检查）和 `metrics`。

---

# 3. Intake、Spec 与 Preflight

## 3.1 为什么 Intake 放在 Flow 外面

使用者启动接入时不需要手写几百行 YAML，而是在 TensorRT-LLM checkout 里打开 Claude Code 或 Codex，用自然语言说明平台、并行布局、workload、feature、排除项和精度要求。

把自然语言转成 `task.yaml` 的 intake 阶段刻意留在 flow 外部，由启动它的交互式 agent 执行。`spec/INTAKE.md` 开头解释了原因：

> Intake decides what every later hour costs: a spec that runs gates eager, gates members a model does not fit or multiplies variants will be slow however good the roles are, and `notes` are the only thing every role reads about the model.

spec 里的每一项配置都会放大成后面几十小时的 GPU 消耗。由能和工程师直接对话的外层 agent 来做，先用 `trtllm-modeling-v2 intake derive --checkpoint <ckpt> --repo <checkout> --goal "..."` 在几秒内生成初稿和 `derive.report.md`（逐条说明未指定字段的推导来源），缺关键输入直接问人而不瞎猜，比让无人值守的内部角色靠猜定范围稳妥得多。

外层 agent 同时负责撰写 `notes` 字段（建议控制在 6,000 字符左右），写清参考实现路径、模型结构要点、仓内近似实现、引擎约束和范围裁定。这份 `notes` 会原样注入后续每个角色的每个 turn，是所有 worker 共享的唯一背景材料。

## 3.2 `task.yaml` 的校验约束

下面是一份典型 `task.yaml` 的结构（键名取自 `task.example.yaml`）：

```yaml
checkpoint_path: /path/to/checkpoint
arch: sm_103                      # 必填，绝不从主机推断
parallel: unified                 # 一个 target 覆盖多种并行布局
members: {default: [tp4, tep4, dep4], multimodal: [tep4]}
features: [mtp, multimodal, disagg]

variants:                         # 同一个 unit 换配置跑
  kv_fp8:
    unit: core
    members: [tep4]
    gates: [accuracy]
    llm_api_options: {kv_cache_config: {dtype: fp8}}

trtllm_repo_path: /path/to/TensorRT-LLM
runtime:
  extra_flags: [--max_seq_len=9216, --max_batch_size=64, --kv_cache_fraction=0.7]

environment:
  kind: session_spool
  python: /path/to/TensorRT-LLM/.venv-3.12/bin/python
  spool: /path/to/scratch/spool
  gpus_per_node: 4
  sessions:
    - {name: a, spool: /path/to/scratch/spool, role: gates, nodes: 2, time_limit: "04:00:00"}
  env: {TMPDIR: /path/to/scratch/tmp, CLAUDE_CODE_TMPDIR: /path/to/scratch/tmp}

accuracy:
  benchmark: gsm8k
  reference_yaml: tests/integration/defs/accuracy/references/gsm8k.yaml
  model_key: org/model
  disagg: {config: disagg_config.yaml, context: ctx_config.yaml, generation: gen_config.yaml}

agents:
  defaults: {backend: claude-code, model: <model-id>, reasoning_effort: high}
```

`spec/task_schema.py` 对输入设了三条硬约束：

1. **封闭 schema**。出现未识别的键直接报错，并按编辑距离提示最接近的合法键名，绝不静默忽略。拼错一个键到六小时后才发现某项检查没注册，这类错误在启动第 0 秒就会被拦下。
2. **`arch` 必填，不从主机推断**。算子入口的 `ARCHS` 按 SM 架构记录，在 `sm_100` 上认证过不能自动算作 `sm_103` 可用。
3. **角色模型配置绝不继承环境变量**。每个角色用什么后端、模型和推理强度必须明写在 `agents` 块里；缺任何一个角色的模型配置，run 在启动 worker 前就停止，保证同一份 spec 跨机器可复现。

## 3.3 把 Spec 编译成最小合同

“任务做完了”不由 planner 口头宣布，而是由 `compile_contract()`（`run/validation/contract.py:306`）编译出的 `<workspace>/contract.yaml` 定义。合同按三个维度展开：

- **unit**：`core` 是模型本体，spec 里列出的每个 feature（`mtp`、`eagle3`、`multimodal`、`host_offload`、`disagg`、`kv_quant`）是叠加在 `core` 之上的 unit。
- **member**：一种并行布局，例如 `tp4`（4 卡 TP）、`tep4`（TP + EP）、`dep4`（Attention DP + EP）、`tep8`。
- **variant**：同一个 unit 更换运行选项（KV cache 切 FP8、开启 chunked prefill 或 block reuse）。

每项检查的键名为 `unit:gate@member`（变体为 `<variant>:<gate>@<member>`），例如 `core:accuracy[gsm8k]@tep4`、`mtp:acceptance@tep4`、`kv_fp8:accuracy[gsm8k]@tep4`、`disagg:disagg@tep4`。编译时按四条规则控制规模：

- **裁剪冗余 `boot`**：每个 unit 在每个 member 上默认需要 `boot`，但同一 member 上已有 `accuracy` 或 `acceptance` 会加载同一个引擎时就省掉 `boot`（多模态等 `boot` 额外测图片输入的场景除外）。
- **按类型挂检查**：每个 unit 按配置跑 `accuracy[<benchmark>]`；开启 serve 的 unit 跑一次 `serve`；投机解码 unit 在每个 member 上跑 `acceptance`；`disagg` 只跑 `disagg` 检查本身，不生成 aggregated 引擎的 `boot` 和 `accuracy`。
- **变体不做笛卡尔积**：`INTAKE.md` 要求每个配置轴单独建一个挂在 `core` 上的变体且只配 `gates: [accuracy]`，除非用户明确点名某个组合，否则不做多轴乘积。
- **交付层单 rank serve**：开启 `serve` 且最后一个 unit 既有单卡 member 又在更宽 member 上跑了 `serve` 时，追加一项单 rank `serve`，等其余必需检查全部通过后再跑。

正式启动前跑一次 `trtllm-modeling-v2 --task task.yaml --workspace W --dry-run`，不占任何 GPU（只跑很短的 agent 探针 turn），就能看到完整合同列表。一次典型接入的合同大约在 20 项左右；超过 30 项通常说明 spec 写胖了，应该当场收窄。

## 3.4 精度下限与 Anchor

`checks/accuracy_policy.py` 处理三种精度判定方式：

1. **标准参考分（anchor）**：指向仓库 `tests/integration/defs/accuracy/references/*.yaml` 的参考行。默认下限是二项分布统计下界 `reference − k × SE`（默认 `k = 2`）。GSM8K 有 1,319 题，参考分 92.08 时 SE ≈ 0.74，通过下限为 90.59。按正态近似，真实水平恰好等于参考分的健康模型，单次测量仍有约 2.3% 的概率落到下限以下，且同协议重跑本身有 0.1 到 0.3 分的波动，因此单次擦边不过不应直接定性为模型代码有 bug。
2. **变体相对 anchor**：像 `kv_fp8` 这类没有独立参考行的变体，和所属 unit 在同一 member、同一代码状态下的实测分数比较，标准误取两次独立测量之差的标准误。
3. **占位 anchor**：全新模型尚无参考分时，先设一个很低的占位值（如 GSM8K 设为 10）拦住乱码或空输出。首次通过后将实测分数写入 `anchors.json`，后续同 unit 同 member 的检查均以此为准。

preflight 会确认所有 anchor 行已经**提交进 git 分支**。因为检查跑在固定 commit 的快照上，未提交的工作区改动在快照里不可见。

## 3.5 Preflight：不加载模型的前置检查

命令行启动后、`run/startup/bootstrap.py` 在拉起第一个 worker 之前会跑二十来步轻量检查。在 `session_spool` 模式下不加载权重、不占 GPU，耗时几秒到一两分钟，所以每次续跑都会重做：

- 校验 spec、加 `.orchestrator.lock` 文件锁、在临时仓库试做 `git commit -s` 验证签名配置。
- 静态拦截高频配置错误：并行度是否整除 checkpoint 的 attention 头数和专家数；anchor 是否已提交；检查 timeout 是否超过 session 的 `time_limit`；跨节点 member 需要的节点数是否超过 session 声明的 `nodes`；以及 `TMPDIR` 是否为空、位于 `/tmp` 或超过 **61 字符**（LLM API 会在 `TMPDIR` 下绑定 unix domain socket，路径过长触发系统 `sun_path` 上限会在拉起引擎时报错）。
- 后台线程准备评测数据集。
- **agent 探针（12 小时缓存）**：每种不同的 agent 配置跑一个限 600 秒的短 turn，验证无交互审批权限是否就绪。探针顺带记录当前用户环境自动加载了哪些个人 skill，后续所有角色 turn 会关掉用户的个人 skill（以及 Codex 的用户 plugin/app），只保留 flow 自己的 skill，避免个人开发机配置污染运行行为。
- 投递一个 0-GPU 的 spool 作业 import 引擎并清点现有算子（写入 `surface.md`），同时扫描仓内近似模型和模块路径，写出 `prior_art.md`、`tree_map.md`、`host_facts.md` 与各角色 prompt。

---

# 4. 角色分工、单源决策协议与 Survey 自动派发

## 4.1 四种角色与 `check` 任务

| 角色 | 对应任务类型 | 单 turn 超时 | 允许的结束 `decision` | 职责 |
| --- | --- | --- | --- | --- |
| `planner` | 非任务，由主循环唤醒 | 15 分钟 | `GRAPH_UPDATED`、`DONE`、`ESCALATE`、`CEILING` | 读全局状态，提出下一版任务图，自己不改代码 |
| `surveyor` | `survey` | 4 小时 | `DRAFT_READY`、`CEILING` | 开局跑一次，把 checkpoint 每一步计算映射到算子目录 |
| `kernel_writer` | `kernel` | 6 小时 | `LANDED`、`FAILED_RECEIPT`、`MACRO`、`BLOCKED` | 认证已有算子或封装/编写单个算子入口及其 GPU 单测 |
| `assembler` | `assemble`、`feature`、`integrate`、`investigate` | 16 小时 | `UNIT_READY`、`BLOCKED` | 组装 `modeling.py`/`weights.py`/`routing.py`、叠加 feature、定位精度或启动问题 |
| （无） | `check` | 无 | 无 | 不启动 agent，直接让主循环跑指定合同检查 |

单 turn 超时的梯度反映了工作耗时：planner 只读状态和改 YAML，15 分钟足够；assembler 在一个 turn 里可能需要多次加载大模型和跑全量 GSM8K，因此给了 16 小时。

## 4.2 `agents/decisions.py`：单源决策表

每个 turn 结束时，agent 必须往 prompt 指定的新路径写入一份 YAML 决策文件：

```yaml
summary: |
  What you did, in a few lines. Numbers verbatim from tool output.
decision: LANDED
entry: tensorrt_llm/_torch/modeling_v2/models/<family>/<target>/ops/norm/rmsnorm__r3.py
satisfies: ["core:boot@tep4"]
```

Python 不解析 `summary` 里的自然语言，只校验 `decision` 是否在该角色的合法枚举里（`run/execution/handoff.py`）。缺少文件或枚举非法，该 turn 直接判为未产出决策。

为避免“prompt 写的字段名、校验器认的枚举、主循环分支条件”三处出现漂移，`agents/decisions.py` 用同一张 `DECISIONS` 表驱动三处：prompt 里的结束说明段落由这张表动态渲染，校验器的枚举集合取自 `Decision.name`，主循环按 `Decision.finishes` 决定任务以 `done` 结束还是交回 planner。

```python
@dataclass(frozen=True)
class Decision:
    name: str
    when: str
    then: str
    finishes: bool | None = None

# kernel_writer 的 FAILED_RECEIPT（agents/decisions.py:44-54）
Decision(
    "FAILED_RECEIPT",
    "the op demonstrably fails at a value the call site needs, or the defect is in "
    "shared code outside the entry, handed back as soon as it is measured with the "
    "`engine_defect` block",
    f"{_TO_PLANNER}. Commits that change only the entry's own files are integrated "
    "as they stand, the rest stay on the task's branch for its next attempt; an "
    "`engine_defect` goes to the planner, which plans its fix and retries this task once "
    "the fix lands",
    False,
)
```

几个非正常结束的枚举各有明确用途：

- **`FAILED_RECEIPT`**：`kernel_writer` 实测出底层算子在所需输入形状上确实算错，或者根因在入口之外的共享代码里，不应该硬写绕行实现，而是带上测量结果和 `engine_defect` 尽快交回。只改了算子自身文件的提交照常合入，其余留在任务分支上，等 planner 安排修完引擎缺陷后再重试。
- **`MACRO`**：发现待实现的算子其实是多次 kernel 调用的组合且有更好的融合方案时，列出组成部分 `constituents`，任务标为 `split`，由 planner 拆成多个独立 kernel 任务。
- **`BLOCKED` + `blocked_reason`**：`assembler` 被阻塞时必须注明四类原因之一：`vocabulary_gap`（缺算子入口，附 `missing_entry`）、`knowledge_gap`、`accuracy_shortfall` 或 `environment`（集群无 session 或作业被拒，排队不算）。其中 `environment` 走单独的免计次重试路径（见 5.3 节）。
- **`CEILING`**：判断模型依赖某个彻底找不到的能力时，必须逐级列出已排查来源与失败证据，避免提前放弃。

## 4.3 Survey 与自动派生 Kernel 任务

run 启动时，主循环会自动往图里放一个 `survey` 任务，同时唤醒 planner 写第一张图（不依赖 survey 结果的任务可以先开工）。`surveyor` 对照 `surface.md` 把 checkpoint 的每一步计算标为三种状态（`operators/coverage.py`）：

- **`OK`**：现有入口的 `CELLS` 和 `ARCHS` 已覆盖，直接复用。
- **`CERT`**：入口存在，但当前模型的形状或架构尚未认证，需要派 `kernel_writer` 补验证。
- **`GAP`**：缺少入口，按从低成本到高成本的五级来源阶梯选型：
  1. 引擎已导出的 `torch.ops.trtllm.*`（包一层 `OpWrapper`）。
  2. 仓内已有模块、attention 后端或其他 target 的 `ops/`（封装）。
  3. 引擎锁定版本的 FlashInfer 公开 API（封装）。
  4. 纯 PyTorch 算子组合（先保正确性，接受性能较慢）。
  5. 编写 Triton kernel（尽量基于已有实现修改）。

五级全走不通才能报 `CEILING`。prompt 里专门写了一句来自真实失误的提示：*"Prefer a wrong verify, which costs one dispatch, to a wrong ceiling, which costs a feature."*（此前曾有视觉塔 attention 被误判为 ceiling，实际上引擎里已有可用算子。）

`surveyor` 产出两份文件：给人和后续 agent 看的 `plan.md`，以及机器消费的 `vocabulary.yaml`。`operators/survey_review.py` 先做校验和复核，不合格退回一次。

校验通过后，主循环里的 `_add_kernel_tasks()`（`run/orchestrator.py:1375`）直接按 `vocabulary.yaml` 的 `queue` 为每一行创建一个 `kernel` 任务（`k<row>-<entry>`）并立刻投入并行执行，不经过 planner turn。同时，属于 `core` unit 的算子行会通过 `_wire_core_rows()` 自动挂成 `core` 组装任务的软依赖，直接进入关键路径排序。

所有 `kernel` 任务都遵守一条隔离规则：绝不修改 `catalog/` 下的共享入口。需要改实现或补认证时，统一在 target 自己的目录下写本地变体 `ops/<category>/<name>__<site>.py`，避免并发任务互相冲突或波及其他模型。

## 4.4 回执与 Operator 介入

任务结束后，主循环写出 `tasks/<id>.receipt.yaml`，记录决策、摘要、合入的 commit 和跑过的测试。下游依赖任务启动时，上游回执自动带进 prompt（总量超过 12,000 字符时每份缩成一行），让后继 worker 不用从零摸索。prompt 同时强调回执只是前任的声明，包含没做完的部分，需要辩证参考。

运行期间，外层 operator 唯一的正式干预接口是：

```bash
trtllm-modeling-v2 feedback --workspace <ws> "<what to change and why>" [--now]
```

消息写入 `inbox/`，主循环每轮读取并放到 planner 下一轮 prompt 的最前面（`run/inbox.py`）。单条超过 1,200 字符时只内联开头并附完整文件路径。连发的消息自动合批（最新一条静默 120 秒、最老一条最多等 600 秒）以减少无效唤醒；需要立刻转向时加 `--now` 绕过事件窗口。

`feedback` 不能直接改合同。如需修改检查范围，planner 会在 summary 里指出应修改 `task.yaml` 的哪个键。README 还规定了一条操作纪律：operator 不要绕过调度器手工取消 run 提交的 GPU 作业，也不要在旁边私跑替代检查，因为被强杀的检查没有有效结论，主循环只会把它重跑一遍。

---

# 5. Orchestrator 主循环：单线程管图、槽位复用与环境重试

## 5.1 任务图准入与调度策略

planner 每次将修订后的任务图写到 `graph.proposed.yaml`，由 `graph.apply_revision()`（`run/graph.py:519`）校验准入。不合格的图带原因退回，连续 3 次被拒则以 `planner-refused` 结束。一个典型任务节点的定义如下：

```yaml
- id: core
  kind: assemble
  goal: the target's core forward and weight loading at tep4; finished when its benchmark passes
  depends_on: [k-rmsnorm, k-moe]
  depends_on_soft: []           # 对方一开工即可并行写代码，仅在集成合入时等对方先完成
  touches:
    - tensorrt_llm/_torch/modeling_v2/models/<family>/<target>/modeling.py
    - tensorrt_llm/_torch/modeling_v2/models/<family>/<target>/weights.py
  resources: {gpus: 1, est_minutes: 240}
  satisfies: ["core:accuracy[gsm8k]@tep4"]
  priority: required            # 或 nice_to_have
  exclusive: false              # true 时独占整棵仓库（例如原生 C++ 重建）
  ref: core
```

准入与调度靠四条规则运转：

- **结构合法性由代码强制拦截**：要求 id 唯一、硬依赖加软依赖无环、`touches` 位于允许路径白名单（默认 `tensorrt_llm/`、`tests/`、`cpp/`、`examples/`）内、GPU 需求不超站点上限、每次修订写明理由、失败满 3 次的任务禁止重试、承担合同检查的任务不能依赖 `investigate` 或 `nice_to_have` 任务、`kernel` 任务不能依赖 `check` 任务。
- **文件互斥与软依赖并行**：声明重叠 `touches` 路径的任务不会并行。`depends_on_soft` 则允许 `core` 在算子任务一开工时就并行编写 `modeling.py` 和 `weights.py`（照着 `vocabulary.yaml` 里的签名和参考实现写），只在自己准备合入主线、跑端到端检查时才阻塞等软依赖算子先完成集成（由 `mark_integrated()` 通过条件变量唤醒）。
- **关键路径排序与防饿死**：`graph.next_to_start()`（`run/graph.py:436`）对就绪的 `pending` 任务按四级排序：上次进程中断时正在跑的任务最先；`required` 优先于 `nice_to_have`；`剩余关键路径估时（est_minutes 累加） + 已等待分钟数` 越长越先；同分按任务名数字序。
- **先过 `core` 再放 feature**：在 `core` 还没有任何检查证明模型能正常回答前，基于 `core` 的 feature 任务会被 `_waiting_for_core()` 按住，避免底层未通时并行开出多个注定失败的 feature 任务。收尾阶段也会按住会改代码的 `nice_to_have` 任务（`_closing_holds()`）。

## 5.2 单线程管图与双线程池并发模型

主循环 `GraphOrchestrator._drive()`（`run/orchestrator.py:1539`）把并发边界划得很清楚：**只有主循环线程能修改 `graph.yaml`**，不需要在任务图上加锁。耗时操作分发给三个池子：任务线程池（最多 9 线程）、检查线程池（`local` 8 线程、`session_spool` 32 线程）和单线程的 planner 池。

精简掉日志与边界处理后，`_drive()` 的骨架如下：

```python
# run/orchestrator.py:1547-1680（节选核心控制流）
while True:
    # 1. 收割已完成的任务线程，结算状态、记录事件与进展
    for tid, future in list(running.items()):
        if future.done():
            del running[tid]
            task = self.graph.by_id()[tid]
            try:
                decision, failed = future.result()
            except Exception as exc:
                decision, failed = f"raised {type(exc).__name__}: {exc}", []
            self._finish(task, decision, failed)

    # 2. 收割兜底检查批次、拉取 operator feedback、处理返回的新任务图
    if self._settling is not None and all(f.done() for _, f in self._settling[1]):
        self._settled()
    for note in self.s.stage_notes() if self.s.stage_notes is not None else ():
        self._note(note, urgent=not inbox_mod.is_message(note) or inbox_mod.is_urgent(note))
    if self._planner is not None and self._planner.done():
        verdict = self._planner_returned(planner)
        if verdict:
            return verdict

    # 3. 磁盘写满保护：只收割已启动的任务，不再派发新工作
    if not self._written():
        self._wait(running, self.poll_s)
        continue

    # 4. 计算可用 agent 槽位：固定留 1 槽给 planner，且 _agentless 任务不占槽位
    workers = sum(
        1 for tid in running
        if kinds.get(tid) != graph_mod.CHECK_KIND and tid not in self._agentless
    )
    slots = max(AgentGate(self.max_parallel).task_slots - workers, 0)
    # ... next_to_start() 选出可启动任务，check 任务不占 agent 槽位，其余按 slots 截断后 submit

    # 5. 提交无人认领但已到期的兜底检查
    if self._settling is None:
        self._settle(busy=bool(running))

    # 6. 若当前无任何在飞工作，重新评估合同与交付条件；满足则 delivered
    spent = not running and self._settling is None and self._planner is None
    if spent:
        marker, evaluation = self._evaluated()
        completion = self._completion(marker, evaluation)
        self._correctness(marker, evaluation, completion)
        if completion.ready and not self._operator_waiting():
            return "delivered"
        if self._done_said and (not holds or completion.gaps):
            self.revisions_since_progress += 1
            self._note("planner said DONE, but ...", urgent=True)
        self._done_said = False
        # ... 若仍有 ready 任务因 GPU 不足无法启动，记为紧急事件

    # 7. 事件到期或无事可做时唤醒 planner；连续 revision_cap(6) 轮无进展则 planner-stalled
    if self._planner is None and retry_due and (spent or self._events_due()):
        ...
```

这段主循环有三处细节很关键：

第一，**9 个任务线程与 8 个 worker agent 槽位的分离**。默认 `max_parallel = 9`，`AgentGate` 固定预留 1 个槽位给 planner，所以同时运行的 worker CLI 进程最多 8 个。

每个任务线程（`_run_task()`，`run/orchestrator.py:595`）依次执行 `worker turn → rebase 集成 → 执行认领的检查`。一旦 worker turn 结束进入等软依赖或跑 GPU 检查阶段，线程就把自己的 `task.id` 加入 `self._agentless` 集合，立刻释放 agent 槽位给下一个待跑 worker，不会在等 benchmark 时空占并发配额。

第二，**磁盘写满时的降级保护**。在共享存储上配额写满时有发生。所有关键状态文件都走“写临时文件 + `os.replace`”原子替换；一旦写盘失败，`_written()` 返回 `False`，主循环停止派发任何新工作，只继续收割已经启动的线程并等待空间恢复，避免把 `graph.yaml` 写坏。

第三，**独立复核 planner 的 `DONE`**。即使 planner 输出 `DONE`，主循环也会在所有在飞任务结束后自行调用 `_evaluated()` 和 `_completion()`。只要合同还有缺口、交付文件不全，或有未读的 operator `feedback`，主循环就会把具体缺口列表作为紧急事件打回，并给 `revisions_since_progress` 加 1。

## 5.3 事件攒批、环境重试与可重入终态

为了避免频繁唤醒 planner，事件按两档送达：任务正常完成这类常规事件攒一个窗口（`--event-window`，默认 900 秒）批量送出；阻塞下游的失败、兜底检查失败、`--now` 消息和图空转则立即触发。如果某条事件已经在上一轮修订中被 planner 响应（比如已经安排重试），`_drop_answered()` 会直接将其丢弃。

`_finish()`（`run/orchestrator.py:1091`）把任务失败分成三本账：

- **基础设施异常**（turn 抛未预期异常或集成自身失败）：免费原样重试 1 次（`INFRA_RETRIES = 1`）。
- **环境故障**（异常文本匹配 `ENVIRONMENT_FAILURE` 如 429/502/503/504、断连、未登录，或 worker 上报 `blocked_reason: environment`）：**不计入 3 次任务上限**，单任务最多容忍 10 次（`ENVIRONMENT_RETRIES = 10`）。
- **任务自身失败**（决策失败或合入后检查未通过）：计入尝试次数，上限 3 次。

把环境故障拆出来记账，源于 PR #22768 记录的一次线上问题：那次 34.9 小时的 run 里，中途 GPU session 被抢占，`core` 任务两次被迫以 `blocked_reason: environment` 退出。旧逻辑把两次都算进了 3 次尝试配额，`core` 真正上 GPU 干活的机会只有 1 次就耗尽了预算，planner 只好换个任务 id 重做同样的活。拆开计数只加了约 30 行代码，就消除了这类误耗尽。

一次 run 最终会落在七种结论之一：

- 终态不可重入：`delivered`（交付成功）、`planner-refused`（图连续 3 次不合准入规则）、`ceiling`（到达能力上限）。
- 可重入（`REMEDIABLE_VERDICTS`）：`escalated`（planner 上报且无其他可推进工作）、`planner-stalled`（连续 6 次修订无进展）、`planner-failed`（planner turn 连续 5 次异常，60 秒起指数退避）、`delivery-failed:<reason>`（交付单测或文件校验未通过）。

遇到可重入结论时，外部修好环境或调整 `task.yaml` 后，重跑同一条命令即可从落盘状态继续。

---

# 6. 代码树隔离与合同验证：Worktree、快照与三条检查规则

## 6.1 稀疏 Worktree 与 Rebase 集成

多个 worker 并行改同一个大仓库时，共用工作目录会互相覆盖，完整 clone 又会在网络文件系统上拖慢检出并消耗大量 inode。`run/workspace/integration.py` 用两项优化压低隔离成本：

1. **稀疏检出**：任务开工时 `git worktree add` 在 `<workspace>/worktrees/<task_id>/` 创建分支 `mv2/<slug>/<task_id>`，默认只检出 `SPARSE_CONE` 指定的 8 个引擎相关目录加任务 `touches` 所在目录。只有涉及 `cpp/`、`3rdparty/` 或 `exclusive: true` 时才检出全仓。
2. **共享原生库**：主 checkout 里被 git ignore 的 `.so` 等 C++/CUDA 编译产物通过符号链接接入每棵 worktree，不需要为每个任务重新编译。

任务完成后，`Integration.integrate()`（`run/workspace/integration.py:335`）串行持锁把分支合入主线，只做 rebase + fast-forward，不产生 merge commit：

```python
# run/workspace/integration.py:335-401（精简核心路径）
def integrate(self, task_id: str) -> Outcome:
    tree, branch = self.tree(task_id), self.branch(task_id)
    if self._already_in(task_id):                    # 崩溃恢复：合入后、落盘前退出时不重复合并
        return Outcome(True, f"{branch} was integrated before the restart", 0)
    if _rebase_in_progress(tree):                    # 清理上次中断留下的 detached rebase 状态
        self._git(tree, *_sparse_flags(tree), "rebase", "--abort")
    # 校验必须在任务自身分支上且工作区干净，否则退回给 worker 提交
    ...
    with self._lock, repo_lock(self.repo):
        head = git_checked(self.repo, "rev-parse", "HEAD")
        if ahead in ("", "0"):
            return Outcome(True, "nothing to integrate", 0)
        broken = self._audit(tree, head, branch)     # 提交审计：DCO、作者、禁 Co-authored-by、路径白名单
        if broken:
            return Outcome(False, broken, repairable=True)
        rebased = self._git(tree, *flags, "rebase", head)
        if rebased.returncode != 0:
            conflicts = git_checked(tree, "diff", "--name-only", "--diff-filter=U", check=False).split()
            self._git(tree, *flags, "rebase", "--abort")
            return Outcome(False, f"... conflicts ... in: {', '.join(conflicts)}", base=head, conflicts=tuple(conflicts))
        merged = self._git(self.repo, "merge", "--ff-only", "--quiet", branch)
        ...
        self._record(task_id, git_checked(self.repo, "rev-parse", branch))  # 记入 integrated.json
        return Outcome(True, f"integrated {branch} ({ahead} commit(s))", int(ahead))
```

有三个细节提高了鲁棒性：

- **崩溃幂等**：`_already_in()` 核对 `worktrees/integrated.json` 和 `git merge-base --is-ancestor`，防止进程在 `merge --ff-only` 之后、状态落盘之前死掉，重启后对半删的 worktree 重复合并。
- **审计失败附带修复指令**：`_audit()` 检查 DCO `Signed-off-by`、作者身份、是否混入 `Co-authored-by`、符号链接或越界路径。不通过时直接把可执行修复命令（`git -C <tree> rebase --signoff <fork>` 和 `git -C <tree> reset --soft <fork>`）返回给原 worker 重写。
- **冲突交回原角色**：rebase 遇到冲突直接 `--abort`，把冲突文件列表和主线 HEAD 退给刚写完这段代码的同一个角色重做（最多 2 次），不引入额外的合并 agent。

## 6.2 只读 Commit 快照与 Import 溯源

主 checkout 的 HEAD 会随着其他任务完成持续前移。如果一项跑几十分钟的 GSM8K benchmark 直接在主 checkout 上执行，开始和结束时读到的可能是两份不同代码，结论无法对应到确定 commit。

`run/workspace/snapshots.py` 用只读快照隔离被测版本。`Snapshots.lease(commit)` 在 `<workspace>/snapshots/<commit>/` 建一棵 detached 稀疏 worktree，链接原生 `.so`，将所有文件改为只读，最后写入 `.mv2flow-snapshot` 就绪标记（缺失则视为上次建快照中断，直接重建）。

同一 commit 的所有检查共享一棵快照，各自在 `.leases/<commit>/` 放一个带主机名和 PID 的租约文件（TTL 24 小时，防止死进程泄漏）。检查释放租约时自动调用 `prune()`，清理已不是主线 HEAD 且无租约的旧快照。

为了防止“命令在快照目录启动，但某个 rank 因为环境变量或安装路径实际 import 了主 checkout 或全局 site-packages 里的 `tensorrt_llm`”，flow 叠了三层溯源检查：

1. **resolve hook（`infra/compute/resolvehook/`）**：每个进程启动时打印实际解析到的 `tensorrt_llm` 文件路径。调度器一旦发现解析到了别的树，直接以退出码 217（`mixed_checkout`）结束作业。
2. **`CheckTree`（`run/workspace/snapshots.py`）**：主循环侧复核 resolve hook 和 engine driver 的输出，若一次检查跨越了两棵树或落在一棵没有 commit 钉住的树上，将结论标为 `void` 并重测一次。
3. **rank hook（`checks/harness/rankhook/`）**：记录每个进程实际 import 过树里哪些 Python 文件，供后续判断代码改动是否触及上一次检查读过的文件。

## 6.3 六类检查与三条检查规则

flow 里的验证手段刻意保持简单，共六类 GPU 检查加交付阶段 CPU 校验：

| 检查 | 执行方式 | 通过条件 | 默认超时 |
| --- | --- | --- | --- |
| `boot` | LLM API 直接起引擎，发 2 条裸 prompt（多模态加 1 条图片 prompt，chunking 变体加 1 条超长 prompt） | 进程正常退出，每条返回非空文本 | 1,800s |
| `accuracy[<bench>]` | `trtllm-eval` 带 CUDA Graph 跑全量 benchmark（如 GSM8K 1,319 题） | 分数 ≥ 统计下限（不跑慢 10 到 50 倍的 eager 模式） | 14,400s |
| `acceptance` | 带投机解码起引擎，默认 32 条 prompt | 平均每步产出 token 数 > 1.0（确认至少有草稿 token 被接受）且达下限 | 1,800s |
| `serve` | 起 `trtllm-serve`，等 `/health`，发 1 个 completion 请求 | 服务健康，HTTP 200 且响应非空 | 1,800s |
| `disagg` | 声明式：按三份原生配置起 context/generation server + proxy 跑 benchmark；测试式：跑指定 pytest 节点 | 声明式达精度下限；测试式全过且 **skip 算失败**（防止缺卡跳过测试蒙混过关） | 7,200s |
| 交付测试与文件校验 | HEAD 上每个测试文件起独立 pytest 进程（单作业 2h），外加静态规则扫描 | 单测全过、无漏跑、至少 1 个通过；交付文件规则通过 | 7,200s |

早期版本采用“代码树一变，受影响结论全部作废重测”的策略。因为几乎每项端到端检查都会 import `modeling.py` 和算子目录，每次任务合入改的也正是这些文件，实际效果几乎等同于每次合入都重跑全套检查，造成了严重的重复计算（详见第 8 节 #22333 的数据）。

PR #22333 将检查规则改为三条：

1. **通过即保留（A pass is kept）**：一项检查通过过一次就保持有效，不因其他代码合入自动失效。失败结论只在它测的那个代码指纹（`marker`）上有效，代码一变即回到 `missing` 等待重跑。
2. **谁合入代码，谁声明检查（Whoever lands code names its checks）**：任务的 `satisfies` 先由 planner 预估，worker 交卷时在决策文件里改写为能证明本次改动的最小检查集合。分支一合入主线，被点名的检查立刻在新 commit 上执行，无论之前是否通过过。
3. **最终代码至少打一次分（The final code is scored once）**：交付前，当前主线 HEAD 上必须至少通过过一项计分检查（`accuracy[...]` 或 `disagg`，不含 `boot` 或 `serve`）。如果还没有，主循环自动在最后一个需要 benchmark 的 unit 上选最便宜的 member 补跑一次。

单项检查的状态转移如下：

```mermaid
stateDiagram-v2
    state "未测 (missing)" as missing
    state "通过 (passed)" as passed
    state "当前 commit 失败 (failed)" as failed
    [*] --> missing
    missing --> passed: 执行通过
    missing --> failed: 执行失败
    failed --> missing: 主线代码变化
    passed --> passed: 其他任务合入，未点名该项，保留通过
    passed --> failed: 合入任务点名该项，重跑失败
```

这三条规则在 `run/validation/contract.py` 里的实现非常简洁，`evaluate()` 和 `confirmed()` 加起来五十多行：

```python
# run/validation/contract.py:629-718（节选）
def evaluate(contract, verdicts, marker=None, holds=None) -> Evaluation:
    latest = verdicts.latest() if isinstance(verdicts, ContractStatus) else ...
    # 规则 1：通过的结论无条件保留；失败或 void 的结论仅在当前 marker（或其读过的文件未变）时保留
    if marker is not None:
        latest = {k: v for k, v in latest.items() if v.passed or _here(v, marker, holds)}
    checks = {c.key: c for c in contract.checks}
    # 输入一致性防漂移：如果 task.yaml 里的阈值/配置或 checkpoint 变了，旧结论自动丢弃
    latest = {
        k: v for k, v in latest.items()
        if not v.inputs or k not in checks or not checks[k].inputs or v.inputs == checks[k].inputs
    }
    passed, failed, missing = [], [], []
    for check in contract.required():
        verdict = latest.get(check.key)
        if verdict is None:
            missing.append(check)
        elif verdict.passed:
            passed.append(check)
        else:
            failed.append((check, verdict))
    return Evaluation(tuple(passed), tuple(failed), tuple(missing))

def confirmed(contract, status, marker, holds=None) -> bool:
    # 规则 3：若合同指定了计分确认项，最终 marker 上必须至少有一项计分检查通过
    if not contract.confirm:
        return True
    named = next((c for c in contract.checks if c.key == contract.confirm), None)
    scored = named is not None and _scores(named.gate)  # accuracy[...] 或 disagg
    return any(
        passed_here(contract, status, check, marker, holds)
        for check in contract.required()
        if not scored or _scores(check.gate)
    )
```

代码里 `v.inputs == checks[k].inputs` 堵住了“通过即保留”的脏缓存漏洞。每条写入 `contract_status.jsonl` 的结论都记录了依赖的外部输入摘要（checkpoint、对应 spec 配置块和外部配置文件哈希）；中途有人改了 `task.yaml` 里的阈值或换了配置，即使旧结论是 `passed` 也会自动失效。交付报告里的 `measured_where()` 还会逐项列出每项检查是在哪个 commit 测的、距离最终 HEAD 又叠加了多少个 commit，把取舍明明白白交给 PR 评审者。

在 worker 侧，prompt 引导它按“分层测试，最快的先跑”填写 `satisfies`：先单测（不加载模型），再 `boot`（加载一次答两题），最后全量 `benchmark`，只点名能验证当前任务的最少检查。无人认领的遗留检查由 `_settle()`（`run/orchestrator.py:786`）按顺序兜底：已认领但无有效结论的 → 必需任务全结束后仍未通过的 → 交付层单 rank serve → 规则 3 最终确认。

## 6.4 里程碑与检查的误伤边界

在最终 `delivered` 之前，flow 会自动维护两条里程碑分支：

- **`<branch>-bringup`**：第一个 unit 的 benchmark 在最窄 member 上首次通过时创建。这意味着模型已经端到端跑通且精度达标，性能优化等下游工作可以直接从这个 commit 并行切入，不必等全部 feature 和宽并行布局收尾。
- **`<branch>-correct`**：全部必需检查通过、交付文件齐全且最终 commit 已确认打分时推进。

这套检查机制本身也还留有几处可能误伤健康 target 的边界：

- **固定超时偏紧**：大 checkpoint 遇到冷文件系统缓存或 CUDA Graph batch 较多时，加载本身可能超过 1,800 秒；单测每个用例 180 秒的限制对需要加载模型的用例同样偏紧。
- **卡死判定误报**：调度器只要在日志里看到一次 `Traceback` 且随后 600 秒无新输出就会判 `stalled`，哪怕那个异常已被捕获，后面只是正常安静计算。
- **裸 prompt 空输出**：`boot` 使用不套 chat template 的裸 prompt 且要求非空文本，个别模型可能在 32 token 内直接输出 EOS。
- **交付形式规则阻断 `delivered`**：`checks/delivery.py` 里有 8 条偏向代码规范的形式规则（如每个算子必须有同名测试文件、CI accuracy 测试已登记），目前和正确性检查一样决定是否 `delivered`，可能拦住一个已经能加载、达标、能 serve 的 target。

---

# 7. GPU 池：基于文件协议的 Spool 调度器、跨节点与 Disagg

`infra/compute/scheduler.py`（2,299 行）是整个仓库里最厚实的底层模块。它要解决的问题非常实际：不给几十个 coding agent 发 Slurm 提交权限，也不让上百次检查各自排队，怎么把一批随时会到期、被抢占、跨节点的 GPU 管起来。

## 7.1 把“申请 GPU”和“使用 GPU”拆开

每项检查各自 `sbatch` 有三个问题：上百次检查和算子单测反复排队；GPU 容器里通常没有 Slurm 客户端；单卡算子测试和 4 卡 benchmark 没法在同一节点上灵活装箱。

flow 把两件事拆成两层。**申请**交给外层：operator 或站点脚本提交一个长时长的 Slurm allocation（即一个 **session**），在里面拉起调度器进程。**使用**留在 flow 内部：主循环和 worker 只往一个共享目录（**spool**）里投脚本，完全不碰集群调度器。

## 7.2 纯标准库的 POSIX 文件协议

GPU 容器里装的是推理引擎的 Python 环境，不一定有 orchestrator 的依赖。因此 `scheduler.py` 只使用 Python 标准库，直接按路径启动：`python3 scheduler.py watch <spool>`。整套协议建立在 POSIX 文件系统的原子操作上：

```text
<spool>/
  pending/<name>.sh     作业脚本：先写临时文件再原子 rename 进来，不原地写
  running/<name>.sh     被某个 watcher 原子 rename 抢占，保证一个作业只跑一次
  running/<name>.json   运行元数据：watcher id、分配的 GPU、pid、开始时间
  logs/<name>.log       标准输出与错误，带 === start / === end 边界行
  done/<name>.json      结构化回执：rc、退出原因、设备、耗时、owner、token
  done/<name>.rc        退出码文件，最后才原子 rename 进来
  cancel/<name>         客户端 touch 此文件请求停止作业（唯一合法的取消方式）
  watchers/<id>.json    各 watcher/lead 每 3 秒更新一次的心跳
  gangs/<name>/         跨节点作业协同目录：record.json、ready/、go.json、parts/
  handover/acks/        交接确认目录，按被接替的 allocation 编号命名
```

作业脚本开头用 `#spool:` 注释声明资源需求：

```bash
#!/bin/bash
#spool: gpus=4 wall=2h priority=1 owner=r014 token=<uuid> tree=<checkout>
cd <snapshot> && PYTHONPATH=... python -m ...
```

客户端只需轮询 `done/<name>.rc`。因为 `.rc` 最后才原子 rename 进来，看到它就能确信旁边的 `.json` 和 `.log` 已经写完。对 worker 来说，使用 GPU 池只是一条 `trtllm-modeling-v2 spool submit ...` 命令，它完全不知道 Slurm 的存在。

## 7.3 共享集群上的四个调度机制

理想环境里的目录队列两三百行就能写完，`scheduler.py` 长到 2,299 行，大部分代码都在兜共享集群上的真实故障。

### 优先级、老化与队头阻塞

watcher 每 3 秒一个 tick，准入顺序依次是：

1. 有效优先级：基础分三档（首个 unit 核心检查 `2` > 其他检查与测试 `1` > worker 调试作业 `0`），**每等待 3,600 秒自动升 1 档**防饿死；
2. 整节点作业优先于部分卡作业；
3. 提交时间（`pending` 文件 mtime），再按作业名。

为了防止源源不断的单卡算子测试把 4 卡 benchmark 永久饿死，还有一条队头阻塞规则：只要排在队头的 GPU 作业因卡数不够在等，就拦住排在它后面的所有 GPU 作业（0-GPU 作业不受此限）。

### 设备显存干净度探测

TensorRT-LLM 启动时按当前空闲显存规划 KV cache 和 recurrent 池大小。如果上一个被取消的作业留下子进程还没还回显存，下一个作业分到这张卡会拿到缩水的 KV cache 甚至直接 OOM，最终被记成模型 FAIL。

watcher 在启动 GPU 作业前会调一次 `nvidia-smi --query-gpu=index,uuid,memory.used`，优先发放已用显存 ≤ 1,024 MiB 的干净设备。若一张空闲卡连续 300 秒显存还没降下来，watcher 会将其放入隔离列表（`_device_quarantine`），直到后续读数显示显存释放才恢复服务。

### 安全 Kill 规则与逃逸子进程追踪

在 Slurm allocation 里，如果某个子进程继承了 allocation 的 MPI 环境变量（`PMI*`、`PMIX*`、`OMPI*`、`SLURM*`、`PRTE*`、`PALS*`），它会被 Slurm 当作整个 allocation MPI 作业的一部分。调度器把它强杀或它异常崩溃时，Slurm 的 MPI 错误处理会直接杀掉**整个 allocation**，连同上面其他作业和 watcher 一起带走。

`scheduler.py` 用三层措施防住这个问题：

1. **启动前清理环境**：单节点作业都在独立进程会话里启动，通过 `scrub_environment()` 清空所有 MPI 和 SLURM 上下文。`lead` 跑的跨节点脚本则用 `lead_environment()` 只保留 `SLURM_JOB_*`、`NODELIST`、`RESTART_COUNT` 等作业身份变量。
2. **发信号前复查 `/proc`**：超时、卡死或收到 `cancel/` 请求发 `SIGTERM`（60 秒后 `SIGKILL`）之前，强制调 `is_mpi_attached()` 检查目标进程的 `/proc/<pid>/environ`。一旦发现它还带着 allocation 上下文，绝不发信号，只把作业标为失败并隔离其占用的 GPU 直到 session 结束。
3. **追踪 `setsid` 逃逸进程**：`nsys profile` 等工具会调用 `setsid()` 脱离原进程树、被 `init` 收养，躲过按进程组的清理。调度器启动作业时会注入三个环境标记，清理时扫 `/proc/<pid>/environ` 找出所有带标记的存活进程：

```python
# infra/compute/scheduler.py:557-581（追踪 setsid 逃逸子进程）
def processes_with_marker(table, spool: str, job: str, watcher: str) -> list[int]:
    want = {
        f"MV2FLOW_SPOOL={spool}".encode(),
        f"MV2FLOW_SPOOL_JOB={job}".encode(),
        f"MV2FLOW_SPOOL_WATCHER={watcher}".encode(),
    }
    found = []
    for pid, info in table.items():
        if info.state == "Z" or pid == os.getpid():
            continue
        try:
            parts = set(Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"))
        except OSError:
            continue
        if want <= parts:
            found.append(pid)
    return sorted(found)
```

### Session 交接与 Allocation 丢失恢复

Slurm allocation 通常只有几小时上限，flow 靠 session 接力链撑起几十小时的运行。距到期还有 `handover_lead`（默认 1 小时）时，watcher 进入交接期，只接 `wall + 120s` 在剩余时间内跑得完的作业，`monitor wait` 同时发出 `SESSION_ENDING` 提醒 operator 续起新 session。新 session 上线后，旧 watcher 停止接新作业，等手头作业跑完退出。

这里有一个 PR #22329 修掉的典型状态过期 bug：旧代码第一次看到一个更晚结束的新 watcher 就把它缓存在内存里不再清除；新 allocation 刚起来被取消后，旧 watcher 还在按住所有新作业等排空退出，留下没人看的 spool。修复后的 `_plan_handover()`（`infra/compute/scheduler.py:1264`）每轮 tick 都重新扫描当前存活的后继列表，后继失联就自动恢复正常准入。

遇到节点故障或抢占导致 allocation 突然消失，也有两层兜底：

- **调度器侧**：`running/` 里的作业如果原 watcher 超过 180 秒（`WATCHER_STALE_S`）没心跳，或者同 allocation 被 Slurm 重新排队导致 `SLURM_RESTART_COUNT` 增大，发现它的 watcher 会把脚本放回 `pending/`，**保留原提交 mtime 从而保留队列位置**，并在 shebang 下写 `#spool-rerun: 1`（最多自动重跑 1 次）。如果作业进程其实还在本机活着（只是 watcher 挂了），则结案为 `orphaned`（`RC_ORPHANED`），绝不并排起第二个副本。
- **主循环侧**：检查因 session 丢失没拿到正常退出码时，记为“无结论”而不是 FAIL，等待 `session_wait`（默认 1 小时）让新 session 接上后重跑（最多连续 3 次），防止把集群波动误判为模型代码故障。

## 7.4 跨节点作业：Lead、Gang 栅栏与 `srun` 七个参数

单节点通常只有 4 或 8 张卡。碰到宽并行布局（如 4 卡节点上的 `tep8` 或 `dep16`）或跨节点 disaggregated 部署，容器内的 watcher 跨不出本节点。

草稿 PR #21881 曾尝试在容器内用 `mpirun --host`，让 Open MPI 远端启动代理经 spool 中转到其他节点，后来放弃。最终合入的 PR #22344 走了 Slurm 原生路线：在多节点 allocation 的 batch host **容器外**多跑一个无设备进程 `lead`（`session_lead.sh`）。跨节点作业声明 `nodes=N lead=1`，由 `lead` 协调各节点 watcher 排空设备后，直接用 `srun` 拉起跨节点 step：

```mermaid
sequenceDiagram
    participant C as orchestrator 主循环
    participant L as lead（batch host 容器外）
    participant W1 as 节点 1 watcher（容器内）
    participant W2 as 节点 2 watcher（容器内）
    C->>L: pending/ 放入作业（nodes=2 lead=1）
    Note over L: 等队列里排在前面的单节点 GPU 作业走完，才开始成组
    L->>W1: 写入 gangs/<job>/record.json
    L->>W2: 写入 gangs/<job>/record.json
    Note over W1,W2: 停止接新 GPU 作业，排空手头作业并确认显存干净
    W1-->>L: 写入 gangs/<job>/ready/<w1>
    W2-->>L: 写入 gangs/<job>/ready/<w2>
    L->>L: 写入 go.json，执行 srun --overlap --mpi=pmix 启动跨节点 step
    L-->>C: 写入 done/<job>.json 与 done/<job>.rc
    Note over W1,W2: 在 .rc 出现前持续锁定本节点全部设备
```

`infra/compute/steps.py:53-83` 拼出的 `srun` 参数很克制：

```python
flags = [
    "--overlap",
    "--mpi=none" if ranks == 1 else "--mpi=pmix",
    "--kill-on-bad-exit=1",
    f"--nodes={nodes}",
    f"--ntasks={ranks}",
    f"--ntasks-per-node={ranks // nodes}",
]
# 拼上 --nodelist=<hosts> 和站点透传的 step_args，在容器内先 source session_env.sh 再 exec
```

这七个参数（`--overlap` 允许与 watcher 所在 step 共用节点）就是公开代码对 Slurm 的全部依赖。容器镜像、挂载目录、Pyxis 选项都由用户通过 `environment.step_args` 透传。

跨节点在真实集群上踩出的五个工程细节也写进了 `steps.py` 和 README：

1. `srun` 拉起的是全新 shell，不继承作业环境。`session render` 会把入口脚本的 `export` 和初始化语句另写一份 `session_env.sh`，每个 step 启动时先 `source`。
2. 部分集群上子 step 必须显式在 `step_args` 里带上容器挂载，否则容器内 `cd <snapshot>` 会报目录不存在。
3. 容器内外路径必须一致，因为容器外的 `lead` 和容器内进程共用同一套绝对路径。
4. 多节点 rank 同时往共享网络文件系统上的同一个 resolve log 追加写会丢行，`steps.py` 强制设 `MV2FLOW_RESOLVE_PER_HOST=1`，拆成每节点一个文件。
5. Triton 编译缓存放在各节点本地 `TMPDIR`，避免多节点 rank 往共享缓存目录同时编译同一个 kernel 触发竞争。

成组排空会冻结多个整节点，因此 `lead` 只在队列里没有更高优先级的本节点 GPU 作业时才启动成组，避免整批节点空等而饿死单节点检查。若某个旧成组记录的 leader 已失联，下一个成组作业会自动清理掉它。

## 7.5 声明式 Disaggregated Serving

disagg 检查支持两种模式：一是让 agent 自己写 pytest 节点（缺点是失败时分不清是模型坏了还是测试脚本写错了）；二是 PR #22344 加入的**声明式部署（stated deployment）**，spec 直接指向 TensorRT-LLM 原生的三份配置文件（`disagg_config.yaml`、`ctx_config.yaml`、`gen_config.yaml`），不发明新格式。

flow 只从三份文件里解析 context 和 generation 各起几个 server、每个 server 占几个 rank。单节点放得下就按单节点作业跑，放不下就走 `lead` 起多节点 `servers_script()`。每个 server 用 `set -m` 放进独立进程组便于统一清理，并显式给所有 rank 注入 disagg 角色环境变量，绕过 `trtllm-serve` 只在 rank 0 设置该变量的限制。

判定标准保持克制：不额外观测 KV cache 传输内部指标，直接通过 proxy 跑完整的 accuracy benchmark。如果 KV cache 没传过去，generation server 无法输出达标答案。

## 7.6 如何在纯 CPU CI 上测这套系统

`agent-flow/tests/workflows/trtllm_modeling_v2/` 下有 12 个测试文件、172 个测试函数（参数化后 234 个用例，共 6,730 行；整个 `agent-flow` 套件 1,850 个用例），全部跑在无 GPU 的 `CPU-AgentFlow-UnitTest` 阶段。三个做法支撑起这套无卡单测：

1. **主循环依赖注入**：`GraphOrchestrator` 通过 `Services` 接收起 agent、跑检查、做集成的回调，测试换上确定性桩函数即可完整走通 `_drive()`。
2. **调度器跑真实对象**：在临时目录里直接实例化两个真实 `watcher` 加一个真实 `lead`，投递真实 shell 脚本，实打实测原子抢占、设备隔离、交接、跨节点成组与丢失恢复。
3. **检查单测断言脚本**：传入不真启引擎的假 runner，校验检查拼出的命令行、环境变量、快照路径和结论解析。

CPU 单测测不到 prompt 改动对真实 LLM 行为的影响，也测不到真实集群上的环境问题。因此这几个 PR 的描述里都会单独写明哪些在真实 GPU 节点跑过、哪些只靠 CPU 单测覆盖。

---

# 8. 三周演化复盘（47.4k → 32.2k 行）

把 11 月初到 11 月下旬这三周的 PR 串起来看，就能看清每一条设计边界是怎么在真实运行里形成的。

| 提交（PR） | 日期 | 源码行数 | 测试行数 | 关键变化 |
| --- | --- | --- | --- | --- |
| `64da3ac140`（#20907） | 11-03 | 46,084 | 8,482 | 首次合入：含 onboarding、perf tune 阶段和重型防御检查 |
| `92b631f859`（#21629） | 11-06 | 47,375 | 9,229 | 缩小回归作业范围、gate 路由、waiting 事件 |
| `f1856a4134`（#22459） | 11-18 | 37,495 | 6,502 | 整块删除 tune 阶段（73 文件，+152 / −13,177） |
| `a879e61e82`（#22333） | 11-19 | 31,030 | 5,771 | 删除 10 项无效或易误伤检查，切换为三条检查规则（74 文件，+2,174 / −9,429） |
| `b6709db38b`（#22329） | 11-19 | 31,091 | 6,154 | 交接后继无状态重算、从 `routing.py` 读 family 目录等 4 处修复 |
| `0c3264523c`（#22768） | 11-23 | 31,119 | 6,188 | 环境失败不计入任务重试；worker 分层测试、点名最少检查 |
| `a3a3f7941c`（#22344） | 11-23 | 32,160 | 6,730 | 声明式 disagg 部署、跨节点 member 与 `lead`（+1,041 行源码） |

## 8.1 防备过度的第一版（#20907 → #21629）

第一版装进了所有能想到的保险：core 跑通后可以继续跑 A/B 性能调优（tune 阶段）；检查层除了常规 accuracy，还叠了 boot/serve 关键词匹配、单请求与负载下的首 token 边界探针、多 member 系统性偏移拒绝、acceptance 多模型加载统计检验、hook 引擎内部回读 16 个配置字段、修改共享代码跑前后回归对比，以及启动前用内置 V1 模型加载一次 checkpoint 验证宿主环境的检查；再加上“代码一变就重测”的规则。

很快，在一次包含 7 个 member、39 项合同检查的真实接入中（#21629），这套结论机制复杂到难以继续扩展。PR 描述里明确写了 *"This PR no longer extends the verdict machinery"*，评审过程中拿掉了原本准备继续叠加的跨 commit 结论继承逻辑。

## 8.2 两次未合入的重写（#22158 与 #22325）

11 月中旬连续做了两次推倒重写，都以关闭草稿 PR 结束，但把哪些机制不能删、为什么不能一次性大改验证得很清楚。

**第一次重写（#22158，11-12）**激进地删掉了 planner 和整个 `session_spool` 调度器，改用固定流程和原生部署配置，源码从 47,388 行压到 11,978 行，模板从 21,176 词压到 8,088 词。它在一个 0.6B 小模型上用较弱模型跑通了 6 次完整接入（1 小时 35 分到 3 小时 19 分）。

但这个 PR 开出不到三小时就关掉了。PR 描述里写明了原因：*"Kernel rows run one after another and were most of the time to `onboarded` in the runs above."* 砍掉并行 worker 和 GPU 池之后，连 0.6B 模型的大部分时间都花在串行写算子上，而且更大模型和跨节点 `srun` 一次都没测过。行数变少的同时，把支撑吞吐的底层能力也删掉了。

**第二次重写（#22325，11-16）**保留了并行和 GPU 池，还尝试了几个新想法：flow 自己向 Slurm 申领和归还 allocation、每个部署只加载一次模型供所有检查共用、去掉 planner 全由代码按 survey 生成任务、卡住的任务由外层用 `resolve` 动词交互处理。

它的实测结果很扎实：一个 491 GiB 的 checkpoint 在 4 卡上两次接入分别在 4 小时 04 分和 7 小时 57 分到达 `onboarded`，5 节点 20 卡 disagg 部署 3 小时 14 分首次通过，6 次小模型 run 降到 63 到 86 分钟。但它依然没有合入：不含 tune 的源码反而涨到了 43.0k 行（比基线 41.2k 还多），测试翻倍到 17.9k 行；新 spec、新调度和新任务生成互相耦合，没法拆开分步评审；而且最终分支上的代码没有原样在集群上重跑过整套验证。

## 8.3 回到主线：用运行记录驱动小 PR 迭代

就在 #22325 挂着的那三天，主线回到了“一个 PR 只解决一个具体问题”的节奏。

**1. 纯删除 tune（#22459）**。一次性删掉 13,177 行，清掉只为 tune 存在的后台 agent 槽位和“负优先级永不老化”的调度特例。纯删减 PR 容易评审，直接把源码基线压到 37.5k 行。

**2. 用四次 run 的 410 条结论重做检查体系（#22333）**。回看早期四次 run（共 86 项检查、410 条结论）的数据，问题一目了然：

- **79% 的检查在重复**：410 条结论里 324 条是在重复已有结论的检查。其中两次大 run 在第 7.9 小时和第 12.0 小时就已经把每项检查全部通过过一次，却到第 20.1 小时和第 28.7 小时才交付，中间多跑的 136 次重复检查没有发现任何一次失败。
- **精巧判断没有抓到真问题**：22 条失败结论里，21 条是最直接的进程退出、超时、服务未健康或测试失败。统计比较、系统性偏移、参考 logits 偏差、回读 16 个内部配置字段全部零命中。唯一一次非进程失败是 boot 关键词检查的误伤：一道两步应用题在 48 token 处被截断还没写出答案数字，引擎内置 V1 实现生成的 token 完全相同。
- **冗余检查没有增量信息**：同状态下既跑 benchmark 又跑 boot 时，benchmark 通过则 boot 69 次里 69 次通过，acceptance 通过则 10 次里 10 次通过。启动前用内置 V1 模型做宿主验证的检查白白加载了 13 次模型，遇到 V1 不认识的新架构还会直接拦停 run。覆盖矩阵从未拦过任何一次 run；intake lint 每次打印 1 到 6 条警告但无人改动；回归检查报过 2 次“回归”和 3 次“不完整”，那 2 次到底是不是本次改动引起的一直没人核实。

基于这组数据，#22333 砍掉了 10 项易误伤或非接入职责的检查，切到第 6.3 节的三条规则，并在 PR 里专门列了一节 **"What is given up"**，逐条记下放弃的保证：流畅但答错的文本会漏过 boot 直到 accuracy 才拦住；多模态 boot 只证明带图请求不崩，不证明模型真的看懂了图；引擎悄悄改写某个 KV dtype 配置不会再被字段回读发现；后期改动弄坏某一个单独变体，最终只靠一次打分兜底看不到。把用时间换掉的保证写清楚，后续有人想加回某项检查时才能对照权衡。

**3. 识别出“失败主导型” run（#22768）**。砍掉重复检查后，一次 34.9 小时、157 次派发的 GB300 接入（20 项合同检查最终全部通过交付）暴露了另一种成本结构：20 项检查一共跑了 **114 次，其中 81 次失败**，耗掉 153 GPU-hours。有两次合入在模型还加载不了的时候，worker 照旧 prompt 点满了全部 20 项检查，40 次运行无一通过，占掉 3.7 作业小时。

这说明接入运行存在两种相反的瓶颈：模型比较顺、几乎不挂的 run，时间花在“通过后反复重测”，三条规则直接见效；模型难啃、频繁报错的 run，时间花在“首次通过前失败太贵”和“环境抢占耗尽重试”，需要的是让 worker 分层试错、让失败更快更便宜，并把环境故障从重试计数里剥离。

**4. 修隐式状态与补跨节点能力（#22329、#22344）**。#22329 修掉了交接缓存 bug 和 preflight 按架构名猜 family 目录的逻辑（树里路由的 7 种架构有 4 种猜出的目录不存在，改为直接读 `routing.py` 注册表）。

#22344 把两次重写里最实用的两个能力（声明式 disagg 和跨节点 `lead`）用 1,041 行源码接回主线，并在两个集群上跑通了 220B 参数 checkpoint 的双节点 GB300 接入（含跨节点 `tep8` 的 serve、accuracy 和 `disagg:disagg@tep4`）。PR 同时列出尚未在真机跑过的部分：成组排队规则、失效成组清理、超过两节点作业、单 server 跨节点的 disagg 和宽 member 上的 acceptance。

---

# 9. 当前代码里还没收拾干净的问题

通读 `d557195515` 上剩下的 32,160 行代码，已经没有第三块像 tune 或旧检查那样可以整段删掉上万行的模块，剩下的问题散落在五处：

**1. 约 800 行无调用方的历史残留**。包括一套没人调用的原生增量重建模块/脚本及调度器里的准入拦截（约 400 行，实际运行里 planner 用 `exclusive` 处理原生重建）；交付检查里约 100 行只有单测调用的孤儿函数；旧“全量重测”时代留下的 `cells.json` 和 `-best` 分支（约 100 行，在“通过即保留”之后几乎总是指向最新 commit，没有任何逻辑读取它）；以及 spec、决策文件和 state 文件里若干只写不读的字段。

**2. 同一件事有多套平行实现**。

- 引擎配置同时存在 `runtime` 开关、`runtime.extra_flags`、`llm_api_options` 文件、`accuracy.max_seq_len` 以及变体覆盖五种写法，花了约 320 行做对账，`runtime` 开关还会静默盖掉 options 文件里的值；
- server 启动在单节点 serve、跨节点 serve/disagg 和单节点 disagg 间分成了三种起法与两套健康等待；
- 树来源校验在环境变量三重固定之外又叠了 resolve hook 和 `CheckTree`；
- `scheduler.py` 里“session 剩余时间够不够”和“选最新 watcher”在多处各自计算；
- 手工 `gate` 子命令和主循环派发检查没有共用同一函数；
- 交付测试维护了约 800 行的私有缓存，而 disagg 侧只用 49 行读 pytest JUnit XML。

**3. 隐式内存状态偏多**。`GraphOrchestrator.__init__` 挂了 61 个实例字段，其中约 40 个是运行期可变状态，但真正落盘的只有 `graph.yaml` 和 `planner_events.json`。加上 `scheduler.py` 内部维护的设备隔离、交接和成组状态，很多状态转换靠多个字段组合隐含表达，后续改动容易再踩出类似 #22329 交接缓存的状态过期问题。

**4. Prompt 偏重操作步骤**。`agents/prompts/templates/` 下有 21 个模板文件，共约 9,000 词（另加约 2,700 词的 skill 和 4,000 词的 feature 参考文档）。粗分下来，讲具体步骤和禁止事项的内容占约一半，讲任务目的和判据的只占约一成；部分规则在同一个 turn 里重复出现，planner 模板里也混着不少只有 worker 才用得上的操作细节。因为 prompt 改动没有单元测试保护，线上每次撞见新失误就容易顺手加一条禁令，长期只增不减。

**5. 几处待拍板的策略与接口**。

- `checks/delivery.py` 的形式规范检查是否应改为只写入报告而不阻断 `delivered`（两次重写均采用只报告不设卡，主线未改）；
- `intake derive` 总会自动填上 `max_seq_len`，而当前逻辑只要存在 `max_seq_len` 就会默认给每个 unit 加上 `serve` 检查；
- `investigate` 任务本意是输出诊断、不提交代码，目前却只能借用表示“已写好并提交”的 `UNIT_READY` 结束；
- `run/startup/primers.py`（预读公共上下文再 fork 会话，跨文件三百余行）缺少开关对照实验数据，还不清楚实际省了多少 token。

---

# 10. 对整个 MV2 Agent Flow 项目的反思

跳出具体模块的实现，把整段开发和运行经历拉远来看，这个项目暴露出五类带普遍性的工程问题。

## 10.1 底层验证太慢太弱，流程控制面就会被动长胖

回顾这个 flow 为什么一度膨胀到 4.7 万行，根因并不是编排器作者偏爱复杂状态机，而是底层引擎的验证反馈太慢、太脆。大 checkpoint 冷启动动辄数分钟，引擎执行存在非确定性，现有检查（boot 和 GSM8K）耗时很长，失败后又很难直接指出哪一层开始发散。

底层给不了快速、确定的局部差分信号，控制面就只能不断叠加调度规则、优先级队列、重试预算和缓存过期策略去补救。但流程规则的收益只是线性叠加，每次多加一层状态机还会引入新的边界 bug。

真正能把流程控制面削薄的杠杆在底层验证工具上：

- **同一次加载跑完多层验证**：合并同一配置下的 generate、benchmark 和 acceptance，避免为同一个引擎反复冷启动。
- **把排错做成确定性差分工具**：与其让 agent 每次精度不达标都手写脚本逐层排查，不如直接提供一个内置工具，用同一批 prompt 跑基准路径和目标路径，直接输出每层 hidden-state 误差和首个发散层。
- **把 flow 检查和仓库 CI 测试合二为一**：早期 flow 跑一套自研 harness，交付时再让 agent 另写一份仓库里的 `test_accuracy.py`，两套代码的采样参数、量化配置解析和评测 filter 经常对不上，出现过“flow 挂了而 CI 过”或反过来的情况。后续公开草稿 PR [#22529](https://github.com/NVIDIA/TensorRT-LLM/pull/22529) 的思路就是直接由 flow 生成可复用的 `test_e2e.py` 和 `e2e_cases.yaml`，让运行时的验收用例本身成为合入后的 CI 测试，彻底消灭两张皮。

## 10.2 “Delivered” 不等于 “Upstream-Ready”

多次完整交付暴露出一个现实断层：flow 报出 `delivered` 时，这条分支离真正能合入上游主干还差几道硬门槛。

- **未覆盖上游完整的 `pre-commit` 与安全检查**：flow 内部只审计提交签名和路径范围，没有在目标代码上跑仓库级的 `yapf`、`isort`、`codespell`、`ruff`、`bandit` 和 test-list AST 校验。实际提交 PR 时遇到过 `ruff --fix` 误删按名字隐式引用的 pytest fixture，格式化失败还会遮蔽后续 `bandit` 报错。
- **未执行目标自己的 pytest accuracy 和 family 级测试**：在 flow 检查与 CI 测试合一之前，交付时跳过了手写 accuracy pytest 和 family 级单测；涉及共享 C++ 改动时，集成环境预编的 `.so` 与分支自编 `.so` 也可能存在差异。
- **站点路径泄漏进测试用例**：如果 checkpoint 不在 `LLM_MODELS_ROOT` 下，生成的配置很容易写进站点绝对路径，进公开 CI 后无法解析，或者因为缺权重触发静默 skip 假绿。
- **单 PR 体积与 CI 成本失控**：几十小时跑出的分支动辄几万行，不按影响面拆分成“共享 runtime 前置 PR + family 算子 PR + target PR”，人类 reviewer 根本无从下口；把整个测试文件原样塞进 pre-merge CI 也会把原本二十分钟的流水线拖成两小时以上。

## 10.3 检查的两种失败方向：验太多误杀，和验错问题放行

第 8 节已经讲过“验太多”的教训：关键词截断、多卡相关性偏移、紧耦合引擎私有字段的回读、以及用内置 V1 模型做启动前宿主检查，在早期运行里几乎没有抓到真 bug，反而频繁误杀健康实现或挡住全新架构。

但把检查一味做薄，同样会撞上“表面全绿、实际已坏”的盲区。实际踩过三类典型漏洞：

1. **投机解码 `acceptance > 1.0` 盲区**：移植草稿准备 kernel 时，如果调用方传的计数含不含 bonus token 搞反了（一边传包含 bonus 的 `num_sampled`，另一边传不含 bonus 的 `accepted drafts`），零接受的请求会被错误停掉草稿。这个 bug 能把平均接受长度打掉将近三倍，但因为依然大于 1.0，没有参考下限的检查连续多日一路报绿。此外，如果 spec 把 unit 名拼错又被静默忽略，声明的 floor 不会生效；评测 prompt 太少（如 4 条）时，单次波动也足以掩盖真实退化。
2. **短序列评测触发不了特定路径**：用短文本 GSM8K 测带稀疏注意力的模型，请求长度可能根本跨不过 TopK 阈值，全程退化成了稠密计算，分数满分却没验证稀疏路径。这就需要像 PR #22529 那样引入运行时 `extra_checks`，从真实执行记录里断言目标路径确实被命中。
3. **写入方和读取方各自用 mock 测，接缝处直接断裂**：当 flow 负责生成测试配置（写入方）、仓库测试框架负责加载运行（读取方），两边各自用 mock 跑完单测却没做端到端联调时，一个极小的 schema 偏差（比如缺少下限时写入方输出空字符串 `""`，而读取方只认 `null` 或非空字符串）就能让整类目标在 pytest 收集阶段全部失败。

此外，“通过即保留”的初版实现还踩过两个逻辑洞：一是同配置下不同 unit 的检查互相顶替，导致失败的 `core` accuracy 被通过的 `mtp` accuracy 盖过去；二是交付前如果允许不打分的 `boot` 或 `serve` 充当最终确认，最终代码可能从未经过任何一次计分 benchmark。这些问题靠补丁修完之后，才收敛成现在 `contract.py` 里的严谨逻辑。

## 10.4 不要用单一类型的模型来验证 Harness

迭代过程中反复踩过一个评估偏差：拿小型稠密模型（或单机单作业测试夹具）把 flow 跑通，并不能说明它能在大型新架构模型上稳定工作。

两种场景的失效模式截然不同：

- **小稠密模型**：仓库里已有内置 V1 实现，单卡秒级加载，不涉及跨节点通信和异构 disagg。在这类模型上，重跑策略的浪费微乎其微，启动前 V1 检查也能轻松通过，完全暴露不出真实规模下的痛点。
- **全新大架构模型**：内置路径里根本不存在，单次加载就要几十分钟；跨节点 gang 调度会碰到单进程 OOM 连杀整个多节点 step、容器继承的传输环境变量阻断 RDMA/NIXL、共享目录上的 Triton 编译缓存跨节点踩踏、主机内存打满等分布式故障。任何一个小失误（比如评测 stop string 配错把 chat 回答截断，或者 gate 超时没扣掉调度器的 120 秒安全余量导致作业永久排队），都会立刻放大成几小时到十几小时的空转。

同样，判断一个机制是否多余也不能只看一个模型族的运行记录。在已有近似 target 可参考的“顺手模型”上，时间全花在重复通过上，拆解算子（如 `MACRO` 拆分）可能一次都不触发；而在全新架构模型上，时间全花在首次通过之前的失败上，拆解和分层试错才是核心瓶颈。并且验证必须在真实用户的默认启动形态下做，单作业测试夹具往往会自动补齐 `PATH`、工作目录和预提交文件，把真实用户必踩的环境坑藏起来。

## 10.5 Agent 版的康威定律

任务怎么拆，最终写出来的代码往往就长什么样。

`survey` 按 catalog 算子粒度把模型拆成 `OK`、`CERT`、`GAP`，每个 `GAP` 自动派一个 `kernel_writer`，天然产出“一个算子对应一个 kernel”的朴素实现。这对接入阶段非常友好，边界清楚、可以高度并行、逐算子对着 `reference` 验对错。

但到了低延迟性能优化阶段，真正赚收益的往往是跨算子、跨层的大融合（比如把 MoE finalize、shared expert、all-reduce、RMSNorm 和下一层 QKV 量化融成一个 kernel）。这类优化在按单算子划分的 `vocabulary` 里不仅表达不出来，还会被拆成一串割裂的 `GAP`。这也是后来把性能调优彻底剥离出接入 flow 的深层原因之一：接入需要“解耦并行”，极致优化需要“打破边界”，两者的任务分解方向天生相反。

---

# 11. 对 Agent-Native 代码库（Modeling V2）的反思

MV2 agent flow 只是生产代码的工具，它产出的代码全部落在 TensorRT-LLM 的 Modeling V2 目录里。当 coding agent 真正按照“允许适度重复、换取模型隔离”的前提敞开写了两个月之后，整个代码库本身也暴露出一批很有代表性的问题。

## 11.1 “写代码便宜”带来的单向膨胀

Modeling V2 的核心收益已经被证明（详见官方技术博客 PR [#22875](https://github.com/NVIDIA/TensorRT-LLM/pull/22875)）：隔离目录让单模型优化不再受限于跨模型回归，跨层大融合和快速迁移成为可能。

但当写代码变得极便宜时，代码量会呈现明显的**单向棘轮效应**。在 `d557195515` 上，`tensorrt_llm/_torch/modeling_v2/` 已经积累了 **2,523 个 Python 文件、1,036,121 行源码**，外加 **1,456 个单测文件、292,496 行测试代码**。历史提交里大规模新增很常见，大规模净删除极少，“先合入，以后再整理”在工程实践里几乎从不自动发生。

更值得留意的，是这些代码的真实构成：在 103.6 万行源码中，**71.9%（745,287 行）集中在 `ops/`、`kernels/` 和 `catalog/` 目录**，真正写模型拼装的 `modeling.py` 只占不到三成，且许多 `ops/` 文件里直接塞着大段 kernel 代码。这意味着，如果治理只盯着 `modeling.py` 或给单文件设行数上限，根本管不住膨胀的主体。

## 11.2 拷贝漂移、假隔离与测试失控

敞开让 agent 写隔离代码后，最容易长出四类坏味道：

**1. 无溯源拷贝与同步遗漏**。在同一个 family 的多个 target 之间，甚至跨 family 之间，agent 习惯整文件拷贝 kernel 和辅助逻辑，且几乎从不写来源注释。一旦某个副本里修了 bug，兄弟副本很容易漏修；过两周后再看两份 95% 相似的文件，无论是人还是新拉起的 agent，都分不清差异是有意为性能分叉，还是拷贝后忘了同步。

**2. 环境变量开关堆积与僵尸旧路径**。agent 做性能优化时非常喜欢加一个“默认走新路径、设环境变量切回旧路径”的开关。几轮迭代下来，单个模型族就能积出几百处环境变量分支。抽查就会发现，这些旧路径几乎没有测试覆盖，早已经不能安全回滚，纯属僵尸代码。更糟的是，部分代码还把每步会变的状态标志挂在 core 对象上跨方法读写，改 decode 路径时不知不觉踩坏了 prefill。

**3. 靠约定维持的“假隔离”**。目录隔离没有工具强检就会被击穿：

- **向 Modeling V1 偷渡依赖**：README 明令禁止复用 Modeling V1 的模型和层，但仍有大量 target 从 `_torch/models/` 或 `_torch/modules/` import 辅助类；反向也有 V1 代码 import V2 family 模块导致全量路由被提前加载的事故。
- **私有 C++/CUDA 污染公共编译**：部分单模型专用的 `.cu` 文件被塞进全仓共享的编译列表，迫使所有开发者替单模型买单编译时间。
- **target 之间隔离，但与共享 runtime 紧耦合**：target 禁止互相 import，却直接读取 `attn_metadata` 的私有字段和引擎内部 cache manager 类，中间没有窄且带版本的数据结构；共享层的 `RuntimeHooks` 随着模型需求逐个加开关，容易演变成另一个共享分支堆砌场。
- **靠模式参数伪造“扁平代码”**：为了减少 `modeling.py` 里的分支，有的重构把 `phase`、`exact` 这类模式参数塞进 `OpWrapper`，结果 `modeling.py` 看着干净了，复杂度全被扫进了 `ops/`，读者反而看不出 `PrefillTarget` 和 `DecodeTarget` 到底调用了什么不同的 kernel 序列。

**4. 工具链反推出来的测试膨胀**。当交付规则按文件名一对一检查“每个 op 必须配一个同名测试文件”时，agent 会机械生成几百个平均只有一两个用例的碎文件；加上随 target 复制整套测试、大量测试内部实现细节（如 cache 内部状态、launch 次数），甚至用正则去读 kernel 源码文本做断言（一重构就挂、算错了却不报错），测试本身会从保护网变成沉重包袱。

## 11.3 真正立得住的 Agent-Native 代码治理原则

经过多轮代码形态分析与案例复盘（对应公开探索 PR [#23183](https://github.com/NVIDIA/TensorRT-LLM/pull/23183)），对 agent-native 代码库的治理思路逐渐清晰，核心不是回到“一切共享”，也不是放任“一切复制”，而是划清五条边界：

1. **按“寿命”决定共享还是复制**。寿命比单个 ModelCore 长的东西（数值约定、权重和 scale 布局校验、无状态通用叶子 kernel）应该共享且保持单一来源，并配可执行的 `reference` 和 `CELLS`；寿命和 ModelCore 一样长的东西（`forward` 拼装与调度）归 Target 私有、写平，场景淘汰时可以整块删掉。隔离的真正衡量标准是验证范围和编译范围，不是单纯数目录。
2. **所有静态决策只在加载期做一次**。`route()` 在加载前拒绝不支持的部署（绝不拖到 `post_load_weights` 才崩溃，也不在 `require` 模式下静默回退）；加载期一次性决定 kernel 可用性、各行数区间选型和交接表并冻结；每步 `forward` 只根据当前输入形状和步级 metadata 计算，不读环境变量、不探测 kernel 存在性、不往 `OpWrapper` 传模式参数。
3. **合并 ModelCore 看执行契约，不看文本相似度**。两份目录文本相似度高达 95%，剩余 5% 如果藏着 4 处不同的 kernel 序列和流调度，强行合并只会塞满条件分支；反过来，权重格式、通信方式和 op 序列完全一致、差异都能在加载期按 `Mapping` 算出来的副本，就应该合并，避免同一种修改重复做五遍。
4. **用可执行契约和结构化豁免，替代机械数字上限**。限制“单 PR 行数”或“测试文件数不超过 20”很容易被拆 PR 或写循环绕过。真正有效的是把红线做成确定性机器门禁（AST 拦截跨 family、兄弟 target 与 V1 偷渡 import，禁止跳过无 `Cell` 文件和 `NotImplementedError` 假参考，强制 CI 覆盖与防陈旧声明检查）。
   在此之外，给每条设计规则写明“目的（Purpose）+ 正反例”，允许确有合理原因的偏离原地写结构化豁免注释（如 `MV2-EXCEPTION`），并明确告诉 agent：“仓库里旧代码的坏写法不是先例，不要照抄扩展。”
5. **探索期与合入期分层，但四条结构底线必须第一天遵守**。冲榜探索期不必急着做去重或补全测试矩阵，但目录与 import 边界、加载期定值、经带参考实现的 op 调核、扁平 Target 不用每步可变标志这四条如果第一天不守，事后重构必然改动热路径、迫使重新占卡复测。同理，保留下来的每个环境变量开关都必须在定义处写清为何存在、默认状态和启用条件，其余连同旧路径一起删掉。

---

# 12. 对 Harness 开发、强模型与上下文工程的反思

最后把视角再拉高一层，总结这套项目在 coding agent harness 开发本身留下的四条长期反思。

## 12.1 强模型时代的双面陷阱：什么会萎缩，什么必须留着

做 coding agent harness 时最容易掉进两个相反的极端。

第一个极端是**过度脚手架反噬**。堆砌几十个隐式状态机、几千词的 planner 操作手册、五种并存的“完成”语义（planner 说 `DONE`、worker 说 `UNIT_READY`、单项检查通过、里程碑推进、最终 `delivered`）和六套独立重试预算，对强模型来说是沉重的流程税，对弱模型更是灾难（弱模型根本无法在上下文里同时维持这么多套状态的一致性）。实测中也确实出现过旧版 DAG 校验器连续两个多小时不断拒绝 planner 改图的情况。

第二个极端是**把“砍掉流程税”误当成“解决了任务难度”**。把调度器和编排删光后，弱模型在小稠密模型上 100% 跑通，只证明了流程管道本身没堵，绝不代表它就能直接啃下上万行、带混合注意力、多流状态回滚和跨节点 disagg 的大架构模型。去掉任务间校验（比如 `core` 合入后不跑最便宜的 boot + accuracy 就直接往上叠 feature），反而会把底层错误推迟到几十小时后的最终验收才暴露。

把这两面看清楚之后，随着底层模型持续变强，harness 里**应该萎缩的**和**必须保留的**边界其实非常清楚：

- **应该持续萎缩的**：充当“AI 项目经理”的复杂动态编排、按历史事故不断追加的步骤式 prompt、自造的部署缩写方言（直接透传引擎原生配置 YAML 加外部启动前缀，比维护一套阴影参数省心得多），以及开发期反复重认证。
- **模型再强也不能省的硬不变量**：每任务独立 git worktree 隔离与防污染合入、独立于 agent 自述的代码级真值裁决（且保护裁判和参考表不被 agent 篡改）、按 rank 验证实际代码树和生效配置的运行时实证（防止空壳交付或静默回退）、设备独占锁与进程组/环境变量级安全回收、内容寻址断点续跑，以及面向人类的诚实缺口披露。

## 12.2 代码护栏与确定性工具，优先于 Prompt 补丁

过去一个反复犯的错误是：每次线上看到 agent 犯了某个错，顺手就在 prompt 里补一段规则，结果 prompt 越长越像操作手册，模型注意力反而被稀释。

更稳妥的分工原则是：**不变量和机械重复交给代码，易变的工程经验留在文档和提示词，且绝不用加一段 prompt 去修一个本该由代码处理的问题**。

- **格式与合规交给代码拦截加单轮修复**：漏写决策键、提交缺签名、路径越界，由代码校验直接打回并附修复命令，比在 prompt 里反复强调三遍可靠得多。
- **机械脚手架由 Python 完成**：同家族派生新变体时的模板拷贝、重命名和 config diff 生成，或者并行 kernel 任务前预创建共享的 `ops/<category>/__init__.py`（这一步就能直接消掉并行 kernel 任务最常见的 git rebase 冲突），都应该写成确定性代码，不要靠 prompt 叮嘱 agent“记得先复制再改”。
- **排错信号下沉成工具**：提供逐层数值对比工具、一键跑单数据集子集的 `gate` 命令和失败时自动保留逐题样本，把跨多文件猜错变成查表。

## 12.3 超大仓库里的上下文工程：种子词表加实时搜索，胜过重型离线 Wiki

为了让 coding agent 在 TensorRT-LLM 这样百万行、Python/C++/CUDA 混合、月均数百次提交的仓库里更快找到代码，项目曾经专门做过一套几千行代码的离线代码 Wiki 与 AST 索引工具。随后的对照消融实验给出了一个很反直觉、但极有价值的结论：

1. **重型离线索引在高频混合语言大仓库里水土不服**：纯 AST 工具在 Python 与 C++ 之间的跨语言调用边几乎抽不出来，全量构建耗时久，在高频提交下很快漂移，而且独立 worktree 里刚新写的文件根本不在索引里。
2. **单点找代码时，先查 Wiki 反而更慢**：在多道单点代码定位任务上，给 agent 加上 Wiki 工具后，无论是强模型还是弱模型，平均工具调用次数和总耗时都比直接用 `grep` 更差，因为模型需要先猜该调哪个领域子命令，再回头用 grep 核对源码。
3. **真正起作用的不是图谱，而是“领域种子词表 + 实时搜索”**：在需要广度召回“某个特性涉及哪些核心文件”时，离线 Wiki 的特性卡片确实显著高于 agent 自己盲搜；但随后做消融测试发现，把几千行离线索引器全删掉，只留一份手工维护的“特性 → 关键字段/核心标识符”种子词表，加上不到一百行实时调用 `git grep`、按词稀有度和共现打分的脚本，核心文件召回率几乎追平完整的离线索引器，而且零冷构建、零索引维护、永远读取当前工作区的最新代码。

对工程团队来说，这条经验很实用：给超大代码库做 agent 上下文工程，优先投入在一小份高信噪比的领域词表和轻量实时检索，只有在 golden set 召回评测证明确有增益时，再考虑加离线索引和调用图。

## 12.4 迭代复杂 Harness 的方法：小步 PR、多模型交叉审计与只读反思

最后是关于“怎么把一个复杂 harness 改好”的方法论反思：

1. **小步主干迭代远胜离线大重写**。两次推倒重写已经证明，一次性改几万行要么把提速骨架一起删掉，要么耦合过深无法评审合入。坚持把“纯删除 PR”和“单一机制替换 PR”拆开，每个 PR 只回答两个问题：主线上遇到过什么真实故障、哪次运行触发过它；提交前再反向自审一遍，能降级成提示的就不新增阻断规则，防止为单次偶发事故再堆出新状态机。
2. **用多模型独立评审破除自我确认偏误**。写规则的人自己写的单测往往只测自己想到的正常路径。在删检查和重构重跑规则的过程中，让多个不同家族的模型各自独立读源码、互相挑刺并现场写 CPU 复现脚本，直接抓出了多处“作者手写单测全绿、但边界条件直接崩溃或空转”的真 bug。把架构争论拉到“给出可运行复现脚本”和“标注 Proven / Likely / Guessing 证据等级”，效率远高于空谈设计美学。
3. **长周期任务收尾做一次独立的只读反思审计**。一次跑了几十小时的接入任务结束后，不要只看执行者自己写的总结报告。专门拉起一个只读会话，直接拿 git commit 历史和原始测试日志交叉核对：逐项检查是否存在陈旧证据（测在最后一次修复之前）、测试套饱和（100% 全绿但没测到关键分支）以及不同记录之间的自相矛盾，把剩余问题严格按“合入前阻塞项 / 生产服务必需项 / 性能优化项”三档列清楚。这一步花不了多少算力，却往往能提前挡住最贵的返工。

---

# 参考资料

**公开代码与文档**（TensorRT-LLM `main` [`d557195515`](https://github.com/NVIDIA/TensorRT-LLM/tree/d55719551593980d1a59d8f7914ffd8624a1e021/agent-flow/agent_flow/workflows/trtllm_modeling_v2)）

- `agent-flow/agent_flow/workflows/trtllm_modeling_v2/README.md`、`spec/INTAKE.md`、`task.example.yaml`
- `agent-flow/agent_flow/workflows/trtllm_modeling_v2/infra/compute/scheduler.py`、`steps.py`
- `agent-flow/agent_flow/workflows/trtllm_modeling_v2/run/orchestrator.py`、`run/validation/contract.py`、`run/workspace/integration.py`、`snapshots.py`
- `agent-flow/agent_flow/workflows/trtllm_modeling_v2/agents/decisions.py`、`agents/prompts/templates/`
- `tensorrt_llm/_torch/modeling_v2/README.md`、`catalog/_op.py`
- `docs/source/blogs/tech_blog/blog34_Modeling_V2_Exploring_a_Refactor_of_Modeling_Code_for_the_Agent_Era.md`（PR [#22875](https://github.com/NVIDIA/TensorRT-LLM/pull/22875)）

**公开 Pull Requests**

- [#20907](https://github.com/NVIDIA/TensorRT-LLM/pull/20907)：`trtllm_modeling_v2` 首次合入
- [#21629](https://github.com/NVIDIA/TensorRT-LLM/pull/21629)：回归作业范围收窄、gate 路由与等待事件
- [#22459](https://github.com/NVIDIA/TensorRT-LLM/pull/22459)：删除 tune 阶段
- [#22333](https://github.com/NVIDIA/TensorRT-LLM/pull/22333)：精简检查、三条检查规则与历史运行数据复盘
- [#22329](https://github.com/NVIDIA/TensorRT-LLM/pull/22329)：session 交接无状态重算与 family 路由读取等四项修复
- [#22768](https://github.com/NVIDIA/TensorRT-LLM/pull/22768)：环境失败不计入任务重试与分层测试规则
- [#22344](https://github.com/NVIDIA/TensorRT-LLM/pull/22344)：声明式 disaggregated 部署、跨节点 member 与 `lead`
- [#22875](https://github.com/NVIDIA/TensorRT-LLM/pull/22875)：Modeling V2 官方技术博客
- [#22529](https://github.com/NVIDIA/TensorRT-LLM/pull/22529)（开放中）：按 feature 的声明式测试清单与生成式 E2E CI 测试
- [#23183](https://github.com/NVIDIA/TensorRT-LLM/pull/23183)（开放中）：Modeling V2 代码规则与检查 skill
- [#21881](https://github.com/NVIDIA/TensorRT-LLM/pull/21881)（已关闭）：容器内 Open MPI 远端 agent 跨节点尝试
- [#22158](https://github.com/NVIDIA/TensorRT-LLM/pull/22158)（已关闭）：第一次重写草案（去 planner 与去 spool）
- [#22325](https://github.com/NVIDIA/TensorRT-LLM/pull/22325)（已关闭）：第二次重写草案（自申 allocation 与单部署复用加载）

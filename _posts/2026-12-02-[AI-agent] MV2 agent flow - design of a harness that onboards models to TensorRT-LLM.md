---
title: "MV2 Agent Flow Design Breakdown: Onboarding Models to TensorRT-LLM with Coding Agents"
date: 2026-12-02
categories: [AI Agent, harness]
tags: [AI Agent, harness engineering, coding agent, TensorRT-LLM, Modeling V2, model onboarding, Claude Code, Codex, orchestration, Slurm, evaluation]
description: "A design breakdown of the trtllm_modeling_v2 agent flow in TensorRT-LLM: starting from Modeling V2 directory isolation, this post explains how a multi-worker, multi-day coding agent harness on a shared GPU cluster onboards a HuggingFace checkpoint using file-only state, a single-source decision table, sparse worktrees, read-only commit snapshots, three check rules, and a POSIX file-protocol GPU scheduler. It also reviews its three-week evolution from 47.4k to 32.2k lines and reflects on the project, agent-native codebase governance, and harness development in the era of stronger models."
mermaid: true
---

This post breaks down `trtllm_modeling_v2` in the TensorRT-LLM repository (referred to below as **MV2 agent flow** or **the flow**). Given a HuggingFace checkpoint and a requirements spec (target GPU architecture, parallelism layouts, required features, and accuracy references), it drives a set of coding agents (Claude Code or Codex) to write the corresponding TensorRT-LLM **Modeling V2** implementation, run GPU verification, and deliver a PR-ready branch along with item-by-item traceable check verdicts.

Unlike a typical single-script loop calling an LLM, this is a long-running harness built for a real inference engine. A complete run often spans tens of hours, with up to 8 coding workers writing operator and model code in parallel inside their own git worktrees. Behind the scenes, it also handles shared Slurm GPU cluster queueing, leftover GPU memory, allocation handover on expiry, node preemption, and multi-node disaggregated serving deployments.

It landed on `main` in early November 2026. Over the next three weeks it went through two unmerged full rewrites and several rounds of pruning and edits, shrinking the Python source from 47,375 lines to 32,160 lines. All mechanisms, numbers, and code citations in this post are anchored to TensorRT-LLM `main` [`d557195515`](https://github.com/NVIDIA/TensorRT-LLM/tree/d55719551593980d1a59d8f7914ffd8624a1e021/agent-flow/agent_flow/workflows/trtllm_modeling_v2) (2026-12-01) and the corresponding public PRs. Unless stated otherwise, relative paths are relative to `agent-flow/agent_flow/workflows/trtllm_modeling_v2/`, and line-numbered references (such as `run/orchestrator.py:1539`) correspond to that commit.

---

# 1. Background: Modeling V2 and Why It Needs a Dedicated Harness

## 1.1 Directory Isolation and Executable Operator Contracts in Modeling V2

To understand MV2 agent flow, start with what it builds for: TensorRT-LLM's **Modeling V2**.

The previous Modeling V1 approach pushed all models to share a common set of `Attention`, `MoE`, `Linear`, and weight-loading modules, folding model-specific behavior into the shared path through config flags and `if/else` branches. When everything was written by hand, that kept total line count down. As model architectures grew more heterogeneous (MLA, hybrid linear and full attention, varying MoE routing and quantization formats, multimodal vision towers, speculative decoding draft heads), changing a few lines of shared code routinely affected dozens of older models, driving up review and regression costs.

The premise of Modeling V2 appears in the opening paragraph of `tensorrt_llm/_torch/modeling_v2/README.md`:

> With coding agents, writing specialized model code and kernels is cheap. Reviewing and maintaining changes to code that every model shares is the expensive part.

The idea is straightforward: now that coding agents have made writing dedicated model code and kernel wrappers cheap, reviewing and maintaining code shared by every model has become the most expensive part. Modeling V2 gives each model family and deployment form its own independent code, keeping only the serving runtime and an operator directory (`catalog/`) in the shared layer. Editing one model's forward pass or weight sharding cannot break another model, at the cost of code duplication across models.

At `d557195515`, `tensorrt_llm/_torch/modeling_v2/` contains 10 family directories and 38 model implementations, with about 1.036M lines of Python source and about 292k lines of accompanying unit tests. The directory is organized in three layers, **family → ModelCore → Target**:

```text
tensorrt_llm/_torch/modeling_v2/
├── _router_index.py           # Router registration and ModelCore resolution
├── catalog/
│   ├── _op.py                 # OpWrapper: executable contract for an operator
│   └── <category>/            # Operator entries shared across families
└── models/
    └── <family>/              # Usually matches architectures[0] in config.json
        ├── routing.py         # route(): matches a concrete ModelCore, or raises NoTarget
        ├── ops/, kernels/     # Code shared within the family
        └── <model_core>/      # e.g. r1_0528_nvfp4__sm_10x__default
            ├── modeling.py    # Model construction and forward pass
            ├── weights.py     # Checkpoint mapping, loading, and sharding
            └── ops/, kernels/ # Operators and local variants used only by this ModelCore
```

Two of these design choices directly shaped the agent flow.

First is the `modeling_v2` routing option. The LLM API provides three modes: `off`, `auto` (the default, falling back to Modeling V1 when nothing matches), and `require` (raising an error when nothing matches). Verifying a new model must use `require`; otherwise the engine silently falls back to V1, and the measured scores do not exercise the newly written code at all. Every check in MV2 agent flow enforces `modeling_v2: require`.

Second is `OpWrapper` (`tensorrt_llm/_torch/modeling_v2/catalog/_op.py`), the executable contract inside the operator catalog. Previously, operator wrappers relied on comments to document what they computed, which shapes they supported, and which GPU architectures had been tested. Once an upstream kernel changed, those comments went stale silently with no failing test. `OpWrapper` puts the contract into code:

- `__call__`: a stateless call entry point where weights, batch state, and scratch buffers are all passed explicitly as arguments rather than read from implicit state on `self`.
- `reference`: a pure-PyTorch reference implementation.
- `CELLS` and `ARCHS`: input shape combinations verified in CI (`Cell(why, spec)`) and GPU architecture enums (such as `Arch.SM_100` and `Arch.SM_103`). Using enums instead of strings catches typos with an `AttributeError` at import time. Every `Cell` must state `why` to prevent piling up meaningless tests.
- `is_valid`: declares input conditions that the kernel accepts without crashing but computes wrong results on. It **never enters the inference hot path**; it only runs inside unit tests via the `validating()` wrapper to confirm that the guard admits every valid `CELLS` entry and blocks known bad inputs.

Even numerical pitfalls in the reference implementation itself are captured in `_op.py`. PyTorch 2.12 enables both `matmul.fp32_precision = "tf32"` and `allow_tf32 = True` by default, so writing `a.float() @ b.float()` computes in TF32 (around 1e-3 relative error, roughly 30x coarser than the operator under test). A comment in the source records a measured trap: turning off `allow_tf32` without switching `fp32_precision` to `"ieee"` still executes in TF32, causing a 0.035 drift on the reference side. `_op.py` therefore provides `true_fp32_matmul()` to disable both flags together:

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

(The flow's code and documentation routinely refer to a single ModelCore implementation as a **target**; this post uses **target** throughout.)

## 1.2 The Workload of Model Onboarding and Where a Single Agent Session Breaks Down

Onboarding a HuggingFace checkpoint into Modeling V2 requires completing seven steps end to end:

1. Read `config.json`, weight indices, chat template, and the HuggingFace reference implementation to understand the computation and quantization format of every layer.
2. Map every step of the computation onto existing operator entries: reuse covered ones, certify uncovered shapes or architectures, and wrap or implement missing ones.
3. Certify or implement dozens of operator entries one by one, passing comparison tests against `reference` on the target GPU for each entry.
4. Write `modeling.py`, `weights.py`, and `routing.py` so the engine loads weights and generates normal text under `modeling_v2=require`.
5. Layer features on top of `core`: speculative decoding (MTP, EAGLE3), multimodal support, KV cache quantization, chunked prefill, block reuse, and disaggregated serving.
6. Run boot tests, full accuracy benchmarks (such as all 1,319 GSM8K problems), and `trtllm-serve` across the target parallelism configs (such as `tp4`, `tep4`, `dep4`, `tep8`).
7. Add the CI accuracy test files, reference score entries, and test list registrations.

Modeling V2 isolates model code, but each new model, GPU architecture, and quantization format still needs its own implementation, which only increases total volume. Stuffing all seven steps into a single coding agent session breaks down quickly in four places:

- **Run duration**: A real end-to-end onboarding typically runs 20 to 35 hours across more than a hundred agent dispatches. If a process dies, context bloats, the network blips, or the cluster hits maintenance, anything not persisted on disk forces a restart from scratch.
- **Serial operator work is too slow**: Step 3 consists of dozens of independent operator tasks. Writing them serially in a single session multiplies wall-clock time several times over.
- **GPUs live on a shared Slurm cluster**: Checks must run inside containers on GPU nodes. Containers usually lack Slurm submission clients, and allocations have fixed wall-time limits. Letting an agent manage queueing and resource allocation itself is unsafe and wastes turns waiting in queues.
- **Self-reports cannot be trusted, yet heavy validation kills throughput**: When an agent claims "tests passed," it may have run against stale code, missed `modeling_v2=require`, or only run a smoke check. Python must issue verdicts on pinned commits. At the same time, loading a large model takes minutes; re-running the full suite on every merge spends most of the run repeating checks.

## 1.3 Division of Responsibility, Outputs, and Boundaries of MV2 Agent Flow

The flow's README states the core split in one sentence: **Agents write code; Python owns scheduling, integration and correctness verdicts.**

It treats the underlying agent CLI (Claude Code or Codex) strictly as a single-turn code executor. Task-graph scheduling, git integration, GPU job queueing, and correctness verdicts are all handled by deterministic Python code.

A successful run delivers:

- A PR-ready git branch where every commit carries a DCO sign-off and passes commit audit;
- A delivery report and feature coverage checklist identifying the exact commit each check was measured on;
- Two milestone branches: `<branch>-bringup` and `<branch>-correct`;
- `metrics.json` (turn counts and GPU time statistics) and `issues.md` (engine defects discovered during the run that fall outside the current scope).

Because state management and verification verdicts live in Python, the flow does not strictly depend on the most expensive flagship model. Public PRs record multiple complete onboardings of small models using weaker models.

At the same time, there are five things the flow deliberately does **not** do:

- **No performance tuning**: Early versions included a `tune` phase, which was later deleted outright (see Section 8). The flow cares only about correctness, not speed.
- **No global cross-model regression**: When a task edits shared code, the run only executes tests for the target model and the modified files. Cross-model regression belongs to the downstream PR's CI.
- **No direct Slurm GPU allocation**: Accounts, partitions, QoS, and container images are site configuration. An outer script or operator session handles starting, stopping, and renewing allocations; the flow only drops jobs into a shared queue.
- **No edits to shared `catalog/` entries**: Whenever an operator needs changes, the flow writes a local variant under the current target's own `ops/` directory so a run cannot disturb other models.
- **No fabricated reference scores**: Accuracy floors come strictly from existing reference YAMLs in the repository or scores supplied by the user.

---

# 2. Overall Architecture: Six File Artifacts and Process Boundaries

## 2.1 System Topology

```mermaid
flowchart TB
    OP["operator (outer agent session)<br/>prepare spec, start/renew GPU sessions, monitor wait, feedback"]
    subgraph ORCH["orchestrator process (single process on a CPU host)"]
        SPEC["spec/<br/>compile task.yaml into contract.yaml"]
        START["run/startup/<br/>preflight, agent probe, operator inventory"]
        LOOP["run/orchestrator.py main loop<br/>single-threaded graph + 9 task threads + 8/32 check threads + 1 planner thread"]
        WS["run/workspace/<br/>per-task worktrees, rebase integration, read-only commit snapshots"]
        VAL["run/validation/<br/>contract evaluation, check execution, delivery validation"]
        SPEC --> START --> LOOP
        LOOP --> WS
        LOOP --> VAL
    end
    AG["agent CLI subprocesses (Claude Code / Codex)<br/>one process per turn, up to 9 slots"]
    SPOOL[("shared spool directory<br/>pending/ running/ done/ logs/ gangs/")]
    SESS["GPU node session<br/>one in-container watcher per node; multi-node adds one out-of-container lead"]
    OP -->|"CLI subcommands"| ORCH
    LOOP -->|"render prompt, read decision YAML"| AG
    AG -->|"commit code in isolated worktree"| WS
    AG -->|"debug via spool submit"| SPOOL
    VAL -->|"submit each check as a job"| SPOOL
    SPOOL --> SESS
    SESS -->|"write logs, receipt JSON, and .rc"| SPOOL
```

The main flow follows a single line: the planner maintains the task graph, workers edit and commit code in their own git worktrees, Python audits and rebases branches onto the main branch, checks declared on integration run on read-only commit snapshots over the GPU spool, verdicts append to the status log, and batched events feed back to the planner until the entire contract is satisfied.

## 2.2 Six Pure-File State Artifacts

The flow uses no database, no message broker, and no resident RPC service. All persistent state lives in six categories of human-readable files:

| Artifact | Disk Location | Writer | Role |
| --- | --- | --- | --- |
| Spec | `task.yaml` | Outer agent before launch | Defines checkpoint, hardware architecture, parallelism layouts, features, accuracy references, compute environment, and per-role models |
| Contract and verdicts | `contract.yaml`, `contract_status.jsonl` | Python | Compiled list of required checks and append-only log of check verdicts |
| Task graph | `graph.yaml`, `planner_events.json` | Proposed by planner, validated and persisted by Python | Task DAG (kind, dependencies, allowed paths, GPU needs, claimed checks) and queued events for the planner |
| Task code trees | `worktrees/<task_id>/` + `mv2/<slug>/<task_id>` | Worker | Per-task sparse git worktree, fast-forward merged onto the main branch via rebase when done |
| Read-only snapshots | `snapshots/<commit>/` | Python | Detached read-only sparse worktree pinned to a commit so multi-minute checks always run on the same commit |
| GPU job pool | `<spool>/{pending,running,done,logs,gangs}/` | Submitted by orchestrator/worker, consumed by session | Distributed GPU job queue built on POSIX atomic `rename` |

Keeping all state in plain files gives three direct advantages:

1. **Restart means resume**. The orchestrator can stop at any point; re-running the same command reconstructs state from `graph.yaml`, `contract_status.jsonl`, `worktrees/integrated.json`, and `turns/`. Even if a worker had just written its decision file right before the previous exit, the restart picks it up immediately instead of throwing away hours of work.
2. **Zero cross-container dependencies**. GPU containers hold the inference engine's Python environment and may not have the orchestrator's dependencies installed, yet both the CPU host and GPU containers can read and write the shared filesystem directly.
3. **Direct debugging**. When something goes wrong, `cat graph.yaml`, `tail -n 20 contract_status.jsonl`, and `ls <spool>/running/` show the live state immediately without connecting to a database.

## 2.3 Process Boundaries and Code Layout

Under cluster mode (`environment.kind: session_spool`; single-machine development uses `local`, with no separate session), five process types participate:

- **orchestrator**: runs on a CPU host with access to the workspace, repo checkout, and checkpoint. It holds `.orchestrator.lock` so only one instance runs per workspace, and updates `dispatch/orchestrator.heartbeat` every 30 seconds.
- **agent CLI**: spawns one standalone Claude Code or Codex process per turn and exits when done. Its input is a rendered prompt; its output is a decision YAML written to a designated path.
- **watcher**: runs inside the container on each GPU node, driven by the standard-library-only `infra/compute/scheduler.py`, polling every 3 seconds to consume single-node jobs.
- **lead**: exists only in multi-node sessions, one per allocation, running **outside the container** on the batch host (likewise needing only the Python 3.7+ standard library) specifically to launch multi-node `srun` steps.
- **check and test drivers**: GPU job processes launched by a watcher or lead.

`trtllm_modeling_v2` spans 99 Python files and 32,160 lines of code, concentrated in three main areas: scheduling, checks, and orchestration:

- `infra/compute/` (5,389 lines, including `scheduler.py` at 2,299 lines): spool scheduler, session rendering, multi-node `steps.py`, and executors.
- `checks/` and `checks/harness/` (6,891 lines combined): verdict rules for every check type and the execution drivers that run inside the target environment.
- `run/` (including `startup/`, `validation/`, `execution/`, `workspace/`, and `records/`, 11,678 lines total, with `orchestrator.py` at 1,809 lines and `workflow.py` at 1,188 lines): preflight, main loop, task dispatch, worktree/snapshot management, and contract evaluation.
- `spec/` (3,041 lines): `task.yaml` schema validation and `intake derive` auto-derivation.
- `operators/` (2,223 lines): operator inventory, `vocabulary.yaml` validation, prior art search, and survey review.
- `agents/` (1,481 lines of code + 2,697 lines of non-Python templates, skills, and docs): role routing, turn slots, single-source decision table, and prompt rendering.

The unified CLI entry point is `trtllm-modeling-v2`: invoked with no subcommand, it starts or resumes a run (adding `--dry-run` runs only preflight and contract compilation). It also exposes 7 subcommands: `intake derive`, `session render`, `spool` (`submit/launch/wait/status/cancel`), `monitor` (`status/wait`), `feedback`, `gate` (manually re-run a single check), and `metrics`.

---

# 3. Intake, Spec, and Preflight

## 3.1 Why Intake Lives Outside the Flow

Users do not hand-author hundreds of lines of YAML to start an onboarding. Instead, they open Claude Code or Codex inside a TensorRT-LLM checkout and describe the platform, parallelism layouts, workloads, features, exclusions, and accuracy requirements in natural language.

The intake step that turns natural language into `task.yaml` is deliberately kept outside the flow and run by the interactive agent that launches it. The opening of `spec/INTAKE.md` explains why:

> Intake decides what every later hour costs: a spec that runs gates eager, gates members a model does not fit or multiplies variants will be slow however good the roles are, and `notes` are the only thing every role reads about the model.

Every field in the spec multiplies into tens of hours of downstream GPU cost. Handling intake in an outer agent that can talk directly with the engineer is much safer than letting an unattended internal role guess scope: it runs `trtllm-modeling-v2 intake derive --checkpoint <ckpt> --repo <checkout> --goal "..."` to produce an initial draft and `derive.report.md` (documenting where each unspecified field was inferred from) in seconds, and asks the engineer directly whenever a required input is missing.

The outer agent also writes the `notes` field (recommended around 6,000 characters), capturing reference implementation paths, architectural highlights, similar in-repo implementations, engine constraints, and scope rulings. That `notes` block is injected verbatim into every turn of every downstream role, making it the single shared context document across all workers.

## 3.2 Validation Constraints on `task.yaml`

Below is a typical `task.yaml` structure (key names taken from `task.example.yaml`):

```yaml
checkpoint_path: /path/to/checkpoint
arch: sm_103                      # required; never inferred from the host
parallel: unified                 # one target covers multiple parallelism layouts
members: {default: [tp4, tep4, dep4], multimodal: [tep4]}
features: [mtp, multimodal, disagg]

variants:                         # run the same unit with alternate settings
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

`spec/task_schema.py` enforces three hard constraints on the input:

1. **Closed schema**. Any unrecognized key raises an error immediately and suggests the closest valid key by edit distance; nothing is silently ignored. Catching a misspelled key at second 0 beats discovering six hours later that a check was never registered.
2. **`arch` is required and never inferred from the host**. Operator `ARCHS` are tracked by SM architecture; certification on `sm_100` does not automatically imply validity on `sm_103`.
3. **Per-role model settings never inherit environment variables**. The backend, model, and reasoning effort for every role must be written explicitly in the `agents` block. If any role lacks a model config, the run stops before launching any worker, ensuring the same spec behaves reproducibly across machines.

## 3.3 Compiling the Spec into a Minimal Contract

"Done" is not declared verbally by the planner; it is defined by `<workspace>/contract.yaml`, compiled by `compile_contract()` (`run/validation/contract.py:306`). The contract expands along three axes:

- **unit**: `core` is the base model, and each feature listed in the spec (`mtp`, `eagle3`, `multimodal`, `host_offload`, `disagg`, `kv_quant`) is a unit layered on top of `core`.
- **member**: a parallelism layout, such as `tp4` (4-GPU TP), `tep4` (TP + EP), `dep4` (Attention DP + EP), or `tep8`.
- **variant**: the same unit run under alternate runtime options (switching KV cache to FP8, enabling chunked prefill, or enabling block reuse).

Each check key has the form `unit:gate@member` (or `<variant>:<gate>@<member>` for variants), such as `core:accuracy[gsm8k]@tep4`, `mtp:acceptance@tep4`, `kv_fp8:accuracy[gsm8k]@tep4`, and `disagg:disagg@tep4`. Compilation controls contract size with four rules:

- **Prune redundant `boot` checks**: Each unit defaults to requiring `boot` on each member, except when `accuracy` or `acceptance` already loads the same engine on that member (with exceptions like multimodal, where `boot` also exercises image input).
- **Attach checks by type**: Each unit runs `accuracy[<benchmark>]` as configured; units with serve enabled run one `serve` check; speculative decoding units run `acceptance` on each member; `disagg` runs only the `disagg` check itself and does not generate aggregated-engine `boot` or `accuracy` checks.
- **No Cartesian product across variants**: `INTAKE.md` instructs creating one standalone variant attached to `core` per configuration axis with only `gates: [accuracy]`, avoiding multi-axis combinations unless the user explicitly asks for a specific combination.
- **Delivery-level single-rank serve**: When `serve` is enabled and the final unit both includes a single-GPU member and ran `serve` on a wider member, the compiler appends a single-rank `serve` check that runs after all other required checks pass.

Running `trtllm-modeling-v2 --task task.yaml --workspace W --dry-run` before launch consumes zero GPUs (only running short agent probe turns) and prints the full contract. A typical onboarding contract has around 20 checks; exceeding 30 usually means the spec is bloated and should be trimmed on the spot.

## 3.4 Accuracy Floors and Anchors

`checks/accuracy_policy.py` handles three ways of judging accuracy:

1. **Standard reference score (anchor)**: points to a reference row in `tests/integration/defs/accuracy/references/*.yaml`. The default floor is the binomial statistical lower bound `reference - k * SE` (default `k = 2`). With 1,319 GSM8K problems and a reference score of 92.08, SE ≈ 0.74, putting the pass floor at 90.59. Under a normal approximation, a healthy model whose true accuracy equals the reference still has about a 2.3% chance of dipping below the floor on a single measurement, and reruns under the exact same protocol naturally fluctuate by 0.1 to 0.3 points. A borderline miss on a single run should therefore not immediately be blamed on a model bug.
2. **Variant relative anchor**: variants without their own reference row, such as `kv_fp8`, are compared against the measured score of their parent unit on the same member and code state, using the standard error of the difference between two independent measurements.
3. **Placeholder anchor**: when a brand-new model has no reference score yet, the spec starts with a very low placeholder floor (such as 10 on GSM8K) just to block garbage or empty output. Once it passes the first time, the measured score is saved to `anchors.json`, and all subsequent checks for that unit and member compare against it.

Preflight verifies that every anchor row is already **committed to the git branch**. Because checks run on snapshots pinned to a commit, uncommitted working-tree edits are invisible inside snapshots.

## 3.5 Preflight: Pre-Launch Checks Without Loading the Model

After CLI startup, `run/startup/bootstrap.py` runs roughly twenty lightweight checks before launching the first worker. In `session_spool` mode it loads no weights and uses no GPUs, finishing in seconds to a couple of minutes, so every resume re-runs it:

- Validate the spec, acquire `.orchestrator.lock`, and run a trial `git commit -s` in a temporary repo to verify signing configuration.
- Statically block common configuration errors: whether parallelism degrees divide the checkpoint's attention head count and expert count; whether anchors are committed; whether any check timeout exceeds the session `time_limit`; whether multi-node members need more nodes than the session declares in `nodes`; and whether `TMPDIR` is empty, inside `/tmp`, or longer than **61 characters** (the LLM API binds Unix domain sockets under `TMPDIR`, and paths exceeding the OS `sun_path` limit fail when launching the engine).
- Prepare evaluation datasets in a background thread.
- **Agent probe (12-hour cache)**: runs one short turn capped at 600 seconds for each distinct agent configuration to confirm non-interactive approval permissions work. The probe also records which personal user skills are auto-loaded in the current environment; all subsequent role turns disable user personal skills (plus user plugins and apps for Codex) and keep only the flow's own skills so personal workstation settings do not contaminate run behavior.
- Submit a 0-GPU spool job to import the engine and inventory existing operators (written to `surface.md`), while scanning the repository for similar models and module paths to write `prior_art.md`, `tree_map.md`, `host_facts.md`, and the role prompts.

---

# 4. Role Division, Single-Source Decision Protocol, and Automatic Survey Dispatch

## 4.1 Four Roles Plus the `check` Task

| Role | Task Kinds | Single-Turn Timeout | Allowed Ending `decision` Values | Responsibility |
| --- | --- | --- | --- | --- |
| `planner` | Not a task; woken by main loop | 15 minutes | `GRAPH_UPDATED`, `DONE`, `ESCALATE`, `CEILING` | Reads global state and proposes the next task graph; never edits code itself |
| `surveyor` | `survey` | 4 hours | `DRAFT_READY`, `CEILING` | Runs once at the start to map every checkpoint computation step to the operator catalog |
| `kernel_writer` | `kernel` | 6 hours | `LANDED`, `FAILED_RECEIPT`, `MACRO`, `BLOCKED` | Certifies an existing operator or wraps/writes a single operator entry and its GPU unit tests |
| `assembler` | `assemble`, `feature`, `integrate`, `investigate` | 16 hours | `UNIT_READY`, `BLOCKED` | Assembles `modeling.py`/`weights.py`/`routing.py`, layers on features, investigates accuracy or boot failures |
| (none) | `check` | None | None | Launches no agent; tells the main loop directly to run specified contract checks |

The timeout ladder reflects the underlying work: the planner only reads state and writes YAML, so 15 minutes is plenty; an assembler may need to load a large model multiple times and run a full GSM8K sweep inside one turn, so it gets 16 hours.

## 4.2 `agents/decisions.py`: Single-Source Decision Table

At the end of each turn, the agent must write a YAML decision file to a fresh path specified in its prompt:

```yaml
summary: |
  What you did, in a few lines. Numbers verbatim from tool output.
decision: LANDED
entry: tensorrt_llm/_torch/modeling_v2/models/<family>/<target>/ops/norm/rmsnorm__r3.py
satisfies: ["core:boot@tep4"]
```

Python never parses natural language inside `summary`. It only checks whether `decision` belongs to the valid enum set for that role (`run/execution/handoff.py`). Missing files or invalid enum values fail the turn as producing no decision.

To prevent drift among three places (the field names documented in prompts, the enums accepted by the validator, and the branches in the main loop), `agents/decisions.py` drives all three from one `DECISIONS` table. The closing instructions in prompts are rendered dynamically from this table, the validator's allowed enum set is read from `Decision.name`, and the main loop uses `Decision.finishes` to decide whether the task ends as `done` or hands back to the planner.

```python
@dataclass(frozen=True)
class Decision:
    name: str
    when: str
    then: str
    finishes: bool | None = None

# FAILED_RECEIPT for kernel_writer (agents/decisions.py:44-54)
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

Each abnormal exit enum has a concrete purpose:

- **`FAILED_RECEIPT`**: When `kernel_writer` measures that an underlying operator genuinely computes wrong results on a required shape, or that the root cause lies in shared code outside the entry, it should not hack around the bug. Instead, it hands back immediately with measurements and an `engine_defect` block. Commits touching only the entry's own files integrate as normal; everything else stays on the task branch so the planner can schedule the engine fix and retry this task afterward.
- **`MACRO`**: When the target operator turns out to be a sequence of kernel calls with a better decomposition or fusion plan, the worker lists its `constituents`. The task is marked `split`, and the planner breaks it into separate kernel tasks.
- **`BLOCKED` + `blocked_reason`**: When `assembler` is blocked, it must specify one of four reasons: `vocabulary_gap` (missing operator entry, with `missing_entry`), `knowledge_gap`, `accuracy_shortfall`, or `environment` (no cluster session available or job rejected; waiting in queue does not count). `environment` follows a separate retry path that does not burn task attempt limits (see Section 5.3).
- **`CEILING`**: When a model depends on a capability that truly cannot be built, the agent must enumerate every source tier it checked along with failure evidence to prevent premature surrender.

## 4.3 Survey and Automatic Kernel Task Spawning

At launch, the main loop automatically inserts a `survey` task into the graph and wakes the planner to draft the first graph (so tasks that do not depend on the survey can start right away). `surveyor` checks every computation step of the checkpoint against `surface.md` and classifies it into three states (`operators/coverage.py`):

- **`OK`**: an existing entry's `CELLS` and `ARCHS` already cover this step; reuse directly.
- **`CERT`**: the entry exists, but the current model's shapes or architecture are not yet certified; dispatch a `kernel_writer` to add certification.
- **`GAP`**: no entry exists; walk a five-tier ladder from lowest to highest implementation cost:
  1. Engine-exported `torch.ops.trtllm.*` (wrap in `OpWrapper`).
  2. Existing in-repo modules, attention backends, or another target's `ops/` (wrap).
  3. Public APIs of the engine's pinned FlashInfer version (wrap).
  4. Pure-PyTorch operator composition (secure correctness first, accepting slower speed).
  5. Write a Triton kernel (modify an existing implementation where possible).

Only after exhausting all five tiers may the agent report `CEILING`. The prompt carries a warning born from a real mistake: *"Prefer a wrong verify, which costs one dispatch, to a wrong ceiling, which costs a feature."* (A vision tower attention op had previously been misclassified as a ceiling when a usable operator already existed in the engine.)

`surveyor` outputs two files: `plan.md` for humans and later agents, and machine-consumed `vocabulary.yaml`. `operators/survey_review.py` validates and reviews it first, returning it once if checks fail.

Once validated, `_add_kernel_tasks()` (`run/orchestrator.py:1375`) in the main loop creates one `kernel` task (`k<row>-<entry>`) for every row in `vocabulary.yaml`'s `queue` and dispatches them in parallel immediately, without waiting for a planner turn. At the same time, `_wire_core_rows()` automatically wires operator rows belonging to the `core` unit as soft dependencies of the `core` assemble task so they enter critical-path prioritization right away.

Every `kernel` task obeys one isolation rule: never modify shared entries under `catalog/`. When an implementation needs changes or extra certification, it writes a local variant `ops/<category>/<name>__<site>.py` inside the target's own directory, avoiding conflicts across concurrent tasks and keeping other models untouched.

## 4.4 Receipts and Operator Intervention

When a task finishes, the main loop writes `tasks/<id>.receipt.yaml`, recording the decision, summary, integrated commits, and tests run. When a downstream dependent task starts, upstream receipts are injected automatically into its prompt (condensed to one line per receipt if the combined text exceeds 12,000 characters), sparing the next worker from starting blind. The prompt also reminds workers that a receipt is only the previous worker's claim, may omit unfinished work, and should be treated critically.

During a run, the outer operator's sole formal intervention interface is:

```bash
trtllm-modeling-v2 feedback --workspace <ws> "<what to change and why>" [--now]
```

Messages go into `inbox/`, which the main loop reads each tick and places at the top of the planner's next prompt (`run/inbox.py`). Messages longer than 1,200 characters inline only their opening lines along with the full file path. Back-to-back messages batch automatically (120 seconds of silence after the latest message, capped at 600 seconds from the oldest) to avoid unnecessary wakeups; passing `--now` bypasses the event window when an immediate course correction is needed.

`feedback` cannot mutate the contract directly. If check scope needs to change, the planner states in its summary which key in `task.yaml` should be edited. The README also sets an operational rule: operators should never bypass the scheduler to manually cancel GPU jobs submitted by the run, nor run replacement checks on the side. A killed check produces no valid verdict, so the main loop simply submits it again.

---

# 5. The Orchestrator Main Loop: Single-Threaded Graph Ownership, Slot Reuse, and Environment Retries

## 5.1 Task Graph Admission and Scheduling Policy

Each time the planner revises the task graph, it writes `graph.proposed.yaml`, and `graph.apply_revision()` (`run/graph.py:519`) checks admission. Invalid graphs are rejected with reasons; 3 consecutive rejections terminate the run as `planner-refused`. A typical task node looks like this:

```yaml
- id: core
  kind: assemble
  goal: the target's core forward and weight loading at tep4; finished when its benchmark passes
  depends_on: [k-rmsnorm, k-moe]
  depends_on_soft: []           # can start coding as soon as the dependency starts; only waits for it before integration
  touches:
    - tensorrt_llm/_torch/modeling_v2/models/<family>/<target>/modeling.py
    - tensorrt_llm/_torch/modeling_v2/models/<family>/<target>/weights.py
  resources: {gpus: 1, est_minutes: 240}
  satisfies: ["core:accuracy[gsm8k]@tep4"]
  priority: required            # or nice_to_have
  exclusive: false              # when true, locks the entire repo (for example, native C++ rebuilds)
  ref: core
```

Admission and scheduling follow four rules:

- **Code-enforced structural validity**: unique IDs; no cycles across hard plus soft dependencies; `touches` confined to the allowed path allowlist (by default `tensorrt_llm/`, `tests/`, `cpp/`, `examples/`); GPU requests within site limits; an explicit reason for every revision; no retrying tasks that have failed 3 times; tasks carrying contract checks cannot depend on `investigate` or `nice_to_have` tasks; `kernel` tasks cannot depend on `check` tasks.
- **File mutual exclusion and soft-dependency parallelism**: Tasks with overlapping `touches` paths do not run concurrently. Meanwhile, `depends_on_soft` lets `core` start writing `modeling.py` and `weights.py` (against signatures and references in `vocabulary.yaml`) as soon as its operator tasks start, blocking only when `core` is ready to integrate onto the main branch and run end-to-end checks until the soft-dependency operators finish integrating (woken via a condition variable in `mark_integrated()`).
- **Critical-path ordering and anti-starvation**: `graph.next_to_start()` (`run/graph.py:436`) ranks ready `pending` tasks on four tiers: tasks that were running before a process restart come first; `required` beats `nice_to_have`; higher `remaining critical-path estimate (sum of est_minutes) + minutes waited` comes first; ties break numerically by task name.
- **Prove `core` before releasing features**: Until at least one check on `core` proves the model produces valid answers, feature tasks built on `core` are held back by `_waiting_for_core()`, avoiding launching multiple doomed feature tasks while the base model is still broken. During wind-down, `_closing_holds()` also holds back code-modifying `nice_to_have` tasks.

## 5.2 Single-Threaded Graph Ownership and Dual Thread-Pool Concurrency

The main loop `GraphOrchestrator._drive()` (`run/orchestrator.py:1539`) keeps concurrency boundaries clean: **only the main loop thread modifies `graph.yaml`**, eliminating locks on the task graph. Long-running work fans out to three pools: a task thread pool (up to 9 threads), a check thread pool (8 threads in `local` mode, 32 in `session_spool` mode), and a single-threaded planner pool.

With logging and edge cases stripped away, the skeleton of `_drive()` looks like this:

```python
# run/orchestrator.py:1547-1680 (core control flow excerpt)
while True:
    # 1. Reap completed task threads, settle state, record events and progress
    for tid, future in list(running.items()):
        if future.done():
            del running[tid]
            task = self.graph.by_id()[tid]
            try:
                decision, failed = future.result()
            except Exception as exc:
                decision, failed = f"raised {type(exc).__name__}: {exc}", []
            self._finish(task, decision, failed)

    # 2. Reap fallback check batch, pull operator feedback, handle returned task graph
    if self._settling is not None and all(f.done() for _, f in self._settling[1]):
        self._settled()
    for note in self.s.stage_notes() if self.s.stage_notes is not None else ():
        self._note(note, urgent=not inbox_mod.is_message(note) or inbox_mod.is_urgent(note))
    if self._planner is not None and self._planner.done():
        verdict = self._planner_returned(planner)
        if verdict:
            return verdict

    # 3. Disk-full protection: only reap already-started tasks, dispatch no new work
    if not self._written():
        self._wait(running, self.poll_s)
        continue

    # 4. Compute free agent slots: reserve 1 slot for planner; _agentless tasks consume no slot
    workers = sum(
        1 for tid in running
        if kinds.get(tid) != graph_mod.CHECK_KIND and tid not in self._agentless
    )
    slots = max(AgentGate(self.max_parallel).task_slots - workers, 0)
    # ... next_to_start() picks runnable tasks; check tasks take no agent slot; remaining tasks are capped by slots before submit

    # 5. Submit unclaimed fallback checks that are due
    if self._settling is None:
        self._settle(busy=bool(running))

    # 6. If no work is in flight, re-evaluate contract and delivery conditions; return delivered if met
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
        # ... if ready tasks still cannot start due to insufficient GPUs, record an urgent event

    # 7. Wake planner when events are due or loop is idle; stop as planner-stalled after revision_cap (6) revisions without progress
    if self._planner is None and retry_due and (spent or self._events_due()):
        ...
```

Three details in this main loop matter:

First, **separating 9 task threads from 8 worker agent slots**. By default `max_parallel = 9`, and `AgentGate` reserves 1 slot for the planner, capping concurrent worker CLI processes at 8.

Each task thread (`_run_task()`, `run/orchestrator.py:595`) runs `worker turn → rebase integration → claimed checks` in sequence. As soon as the worker turn finishes and the thread enters soft-dependency waiting or GPU check execution, it adds its `task.id` to `self._agentless`, immediately freeing its agent slot for the next waiting worker instead of holding a concurrency slot idle while waiting on a benchmark.

Second, **degraded protection when disk fills up**. Quota exhaustion happens regularly on shared storage. Every critical state file uses write-to-temp plus atomic `os.replace`. If writing fails, `_written()` returns `False`; the main loop stops dispatching new work and only reaps already-running threads while waiting for space to recover, preventing `graph.yaml` corruption.

Third, **independent verification of planner `DONE`**. Even when the planner emits `DONE`, the main loop waits for all in-flight work to finish and independently runs `_evaluated()` and `_completion()`. If any contract gap remains, any delivery file is missing, or unread operator `feedback` is sitting in `inbox/`, the main loop sends the exact list of gaps back as an urgent event and increments `revisions_since_progress`.

## 5.3 Event Batching, Environment Retries, and Resumable Terminal States

To avoid waking the planner constantly, events are delivered in two tiers: routine events like normal task completions batch over a window (`--event-window`, default 900 seconds), while failures that block downstream tasks, fallback check failures, `--now` messages, and an idle graph trigger immediately. If an event was already addressed by the planner in its previous revision (for instance, scheduling a retry), `_drop_answered()` discards it directly.

`_finish()` (`run/orchestrator.py:1091`) tracks task failures on three separate ledgers:

- **Infrastructure exceptions** (an unexpected exception during a turn or an integration-layer failure itself): 1 free identical retry (`INFRA_RETRIES = 1`).
- **Environment failures** (exception text matching `ENVIRONMENT_FAILURE` such as 429/502/503/504, disconnect, not logged in, or a worker reporting `blocked_reason: environment`): **not counted against the 3-attempt task cap**, up to 10 occurrences per task (`ENVIRONMENT_RETRIES = 10`).
- **Task failures** (failed decision or post-integration check failure): counted against the attempt cap of 3.

Splitting environment failures onto their own counter came from a production run documented in PR #22768: during that 34.9-hour run, a GPU session was preempted mid-flight, forcing the `core` task to exit twice with `blocked_reason: environment`. Under the old logic, both exits consumed the 3-attempt budget, leaving `core` with only 1 real attempt on GPUs before exhausting its cap and forcing the planner to create a brand-new task ID to repeat the same work. Separating the counters took about 30 lines of code and eliminated that class of budget exhaustion.

A run terminates in one of seven verdicts:

- Non-resumable terminal states: `delivered` (delivered successfully), `planner-refused` (graph failed admission 3 consecutive times), and `ceiling` (capability ceiling reached).
- Resumable states (`REMEDIABLE_VERDICTS`): `escalated` (planner escalated with no other work able to advance), `planner-stalled` (6 consecutive revisions without progress), `planner-failed` (5 consecutive planner turn exceptions, with exponential backoff starting at 60 seconds), and `delivery-failed:<reason>` (delivery unit tests or file checks failed).

After a resumable verdict, once the environment is fixed or `task.yaml` is adjusted externally, re-running the exact same command resumes from disk state.

---

# 6. Code-Tree Isolation and Contract Verification: Worktrees, Snapshots, and Three Check Rules

## 6.1 Sparse Worktrees and Rebase Integration

When multiple workers edit a large repository in parallel, sharing a working directory causes overwrites, while full clones slow down checkout and burn inodes on network filesystems. `run/workspace/integration.py` keeps isolation cheap with two optimizations:

1. **Sparse checkout**: When a task starts, `git worktree add` creates branch `mv2/<slug>/<task_id>` at `<workspace>/worktrees/<task_id>/`, checking out only the 8 engine-related directories listed in `SPARSE_CONE` plus the directories covered by the task's `touches`. A full checkout happens only when `cpp/`, `3rdparty/`, or `exclusive: true` is involved.
2. **Shared native libraries**: Git-ignored C++/CUDA build artifacts such as `.so` files from the main checkout are symlinked into each worktree so tasks do not need to recompile.

When a task finishes, `Integration.integrate()` (`run/workspace/integration.py:335`) acquires a lock and merges the branch into the main branch serially using rebase plus fast-forward only, with no merge commits:

```python
# run/workspace/integration.py:335-401 (trimmed core path)
def integrate(self, task_id: str) -> Outcome:
    tree, branch = self.tree(task_id), self.branch(task_id)
    if self._already_in(task_id):                    # crash recovery: avoid re-merging if process died after merge and before state flush
        return Outcome(True, f"{branch} was integrated before the restart", 0)
    if _rebase_in_progress(tree):                    # clean up detached rebase state left by a previous interruption
        self._git(tree, *_sparse_flags(tree), "rebase", "--abort")
    # verify HEAD is on the task's own branch and the tree is clean; otherwise hand back to worker to commit
    ...
    with self._lock, repo_lock(self.repo):
        head = git_checked(self.repo, "rev-parse", "HEAD")
        if ahead in ("", "0"):
            return Outcome(True, "nothing to integrate", 0)
        broken = self._audit(tree, head, branch)     # commit audit: DCO, author, ban Co-authored-by, path allowlist
        if broken:
            return Outcome(False, broken, repairable=True)
        rebased = self._git(tree, *flags, "rebase", head)
        if rebased.returncode != 0:
            conflicts = git_checked(tree, "diff", "--name-only", "--diff-filter=U", check=False).split()
            self._git(tree, *flags, "rebase", "--abort")
            return Outcome(False, f"... conflicts ... in: {', '.join(conflicts)}", base=head, conflicts=tuple(conflicts))
        merged = self._git(self.repo, "merge", "--ff-only", "--quiet", branch)
        ...
        self._record(task_id, git_checked(self.repo, "rev-parse", branch))  # record in integrated.json
        return Outcome(True, f"integrated {branch} ({ahead} commit(s))", int(ahead))
```

Three details make this integration path resilient:

- **Crash idempotency**: `_already_in()` checks `worktrees/integrated.json` and `git merge-base --is-ancestor`, preventing a restart from re-merging a half-cleaned worktree if the process crashed after `merge --ff-only` but before state hit disk.
- **Audit failures carry repair commands**: `_audit()` checks DCO `Signed-off-by`, author identity, disallowed `Co-authored-by` trailers, symlinks, and out-of-scope paths. On failure, it returns ready-to-run fix commands (`git -C <tree> rebase --signoff <fork>` and `git -C <tree> reset --soft <fork>`) straight back to the original worker.
- **Conflicts return to the same role**: On rebase conflict, integration runs `--abort` and sends the conflicting file list plus the main branch HEAD back to the same role that just wrote the code (up to 2 attempts), without introducing a separate merge agent.

## 6.2 Read-Only Commit Snapshots and Import Provenance

Main checkout HEAD keeps moving forward as other tasks finish. If a GSM8K benchmark that takes tens of minutes runs directly out of the main checkout, the start and end of the run can see two different versions of the code, making it impossible to pin the verdict to a single commit.

`run/workspace/snapshots.py` isolates the code under test with read-only snapshots. `Snapshots.lease(commit)` creates a detached sparse worktree at `<workspace>/snapshots/<commit>/`, symlinks native `.so` libraries, marks all files read-only, and finishes by writing a `.mv2flow-snapshot` ready marker (if that marker is missing, a prior snapshot build was interrupted and gets rebuilt cleanly).

All checks targeting the same commit share one snapshot, each placing a lease file containing its hostname and PID inside `.leases/<commit>/` (with a 24-hour TTL to prevent leaks from dead processes). Releasing a lease automatically calls `prune()` to delete stale snapshots that are neither main HEAD nor actively leased.

Even when a command starts inside the snapshot directory, an environment variable or site-packages install can still cause one rank to import `tensorrt_llm` from the main checkout or global `site-packages`. The flow layers three provenance checks against this:

1. **resolve hook (`infra/compute/resolvehook/`)**: Each process logs the exact resolved file path of `tensorrt_llm` on startup. If the scheduler detects a path from another tree, it terminates the job with exit code 217 (`mixed_checkout`).
2. **`CheckTree` (`run/workspace/snapshots.py`)**: The main loop double-checks output from the resolve hook and engine driver. If a single check spanned two trees or ran on a tree without a pinned commit, its verdict is marked `void` and retried once.
3. **rank hook (`checks/harness/rankhook/`)**: Records which Python files inside the tree each process actually imported, supporting downstream checks on whether later code edits touched files read by a previous check.

## 6.3 Six Check Types and Three Check Rules

Verification in the flow stays intentionally simple: six GPU check types plus delivery-stage CPU checks:

| Check | Execution Method | Pass Criterion | Default Timeout |
| --- | --- | --- | --- |
| `boot` | Launch engine directly via LLM API, send 2 raw prompts (plus 1 image prompt for multimodal, 1 extra-long prompt for chunking variants) | Process exits cleanly and every prompt returns non-empty text | 1,800s |
| `accuracy[<bench>]` | Run full benchmark via `trtllm-eval` with CUDA Graphs enabled (e.g. 1,319 GSM8K problems) | Score ≥ statistical floor (never runs eager mode, which is 10x to 50x slower) | 14,400s |
| `acceptance` | Launch engine with speculative decoding, default 32 prompts | Average tokens produced per step > 1.0 (confirming at least some draft tokens are accepted) and meets floor | 1,800s |
| `serve` | Start `trtllm-serve`, wait for `/health`, send 1 completion request | Server healthy, HTTP 200 with non-empty response | 1,800s |
| `disagg` | Stated mode: launch context/generation servers + proxy from three native configs and run benchmark; test mode: run specified pytest node | Stated mode meets accuracy floor; test mode passes all tests and **counts skip as fail** (preventing missing-GPU skips from passing silently) | 7,200s |
| Delivery tests and file validation | Run one isolated pytest process per test file at HEAD (2h per job), plus static rule scans | All unit tests pass, none skipped/missed, at least 1 test passed; delivery file rules pass | 7,200s |

Early versions used an invalidate-on-change strategy: whenever the code tree moved, every affected verdict expired and had to rerun. Because almost every end-to-end check imports `modeling.py` and the operator directory, and almost every merged task edits those exact files, this effectively reran the whole suite on every merge, burning massive duplicate compute (see PR #22333 numbers in Section 8).

PR #22333 replaced that with three rules:

1. **A pass is kept**: Once a check passes, it stays valid and is not invalidated automatically by later merges. A failure holds only for the code fingerprint (`marker`) it was measured on; once the code changes, it reverts to `missing` and becomes eligible to rerun.
2. **Whoever lands code names its checks**: The planner initially estimates a task's `satisfies`, and the worker rewrites it in its decision file to the minimal set of checks that proves its change. As soon as the branch integrates onto the main branch, every named check runs immediately on the new commit, regardless of whether it had passed earlier.
3. **The final code is scored once**: Before delivery, at least one scored check (`accuracy[...]` or `disagg`, excluding `boot` or `serve`) must have passed on the final main HEAD. If none has, the main loop automatically runs one on the cheapest member of the last unit that needs a benchmark.

The state transitions of a single check are:

```mermaid
stateDiagram-v2
    state "Untested (missing)" as missing
    state "Passed (passed)" as passed
    state "Failed on current commit (failed)" as failed
    [*] --> missing
    missing --> passed: Run passes
    missing --> failed: Run fails
    failed --> missing: Main branch code changes
    passed --> passed: Another task merges without naming this check, pass kept
    passed --> failed: Merging task names this check, rerun fails
```

The implementation of these three rules in `run/validation/contract.py` is compact, with `evaluate()` and `confirmed()` totaling just over fifty lines:

```python
# run/validation/contract.py:629-718 (excerpt)
def evaluate(contract, verdicts, marker=None, holds=None) -> Evaluation:
    latest = verdicts.latest() if isinstance(verdicts, ContractStatus) else ...
    # Rule 1: passing verdicts are kept unconditionally; failed or void verdicts hold only on the current marker (or while files they read are unchanged)
    if marker is not None:
        latest = {k: v for k, v in latest.items() if v.passed or _here(v, marker, holds)}
    checks = {c.key: c for c in contract.checks}
    # Input-consistency guard: if thresholds, config, or checkpoint in task.yaml changed, drop stale verdicts automatically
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
    # Rule 3: if the contract names a scored confirmation check, at least one scored check must pass on the final marker
    if not contract.confirm:
        return True
    named = next((c for c in contract.checks if c.key == contract.confirm), None)
    scored = named is not None and _scores(named.gate)  # accuracy[...] or disagg
    return any(
        passed_here(contract, status, check, marker, holds)
        for check in contract.required()
        if not scored or _scores(check.gate)
    )
```

The check `v.inputs == checks[k].inputs` closes the stale-cache hole in "a pass is kept." Every verdict written to `contract_status.jsonl` stores a digest of its external inputs (checkpoint, corresponding spec config block, and hashes of external config files). If someone edits a threshold or swaps a config in `task.yaml` mid-run, even a prior `passed` verdict is discarded automatically. In the delivery report, `measured_where()` also lists which commit each check ran on and how many commits landed after it before final HEAD, handing the trade-off transparently to the PR reviewer.

On the worker side, the prompt steers agents to fill in `satisfies` using layered testing, fastest first: unit tests first (no model load), then `boot` (one load, two prompts), then full `benchmark`, naming the smallest set of checks that proves the current task. Unclaimed leftover checks are swept in order by `_settle()` (`run/orchestrator.py:786`): claimed checks without a valid verdict → still-missing checks after all required tasks complete → delivery-level single-rank serve → Rule 3 final confirmation.

## 6.4 Milestones and False-Positive Boundaries of the Check Suite

Before final `delivered`, the flow automatically maintains two milestone branches:

- **`<branch>-bringup`**: created the first time the first unit's benchmark passes on the narrowest member. This signals that the model runs end to end and meets accuracy, letting downstream work like performance tuning branch off immediately without waiting for every feature and wider parallelism layout to finish.
- **`<branch>-correct`**: advanced once all required checks pass, delivery files are complete, and the final commit has a confirmed scored check.

The check mechanism itself still has several edges where it can falsely fail a healthy target:

- **Tight fixed timeouts**: Large checkpoints on cold filesystem caches or with many CUDA Graph batch sizes can take longer than 1,800 seconds just to load; the 180-second per-test limit in unit tests is similarly tight for tests that load models.
- **False stall detection**: Once the scheduler sees a single `Traceback` in the log followed by 600 seconds of silence, it marks the job `stalled`, even if that exception was caught and the process is simply running a quiet compute step.
- **Empty output on raw prompts**: `boot` sends raw prompts without a chat template and requires non-empty text; some models emit EOS immediately within 32 tokens.
- **Delivery style rules blocking `delivered`**: `checks/delivery.py` includes 8 style-oriented rules (such as requiring a matching test file for every operator and registering CI accuracy tests). Today they gate `delivered` just like correctness checks, which can block a target that already loads, meets accuracy, and serves cleanly.

---

# 7. The GPU Pool: File-Protocol Spool Scheduler, Multi-Node Steps, and Disagg

`infra/compute/scheduler.py` (2,299 lines) is the heaviest infrastructure module in the repository. It tackles a concrete problem: without granting Slurm submission privileges to dozens of coding agents, and without forcing hundreds of individual checks to queue separately, how do you manage a pool of GPUs that expire, get preempted, and span multiple nodes?

## 7.1 Decoupling "Acquiring GPUs" from "Using GPUs"

Running `sbatch` per check creates three problems: hundreds of checks and operator tests queue repeatedly; GPU containers usually lack Slurm clients; and 1-GPU operator tests cannot bin-pack flexibly alongside 4-GPU benchmarks on the same node.

The flow splits this into two layers. **Acquisition** sits outside: an operator or site script submits a long-lived Slurm allocation (a **session**) and starts the scheduler inside it. **Usage** stays inside the flow: the main loop and workers simply drop scripts into a shared directory (**spool**) and never touch the cluster scheduler.

## 7.2 Standard-Library-Only POSIX File Protocol

Because GPU containers carry the inference engine's Python environment rather than the orchestrator's dependencies, `scheduler.py` uses only the Python standard library and starts directly by path: `python3 scheduler.py watch <spool>`. The entire protocol rests on atomic POSIX filesystem operations:

```text
<spool>/
  pending/<name>.sh     Job script: written to a temp file first, then atomically renamed in (never written in place)
  running/<name>.sh     Claimed by a watcher via atomic rename, guaranteeing each job runs only once
  running/<name>.json   Runtime metadata: watcher id, assigned GPUs, pid, start time
  logs/<name>.log       Stdout and stderr, framed by === start / === end marker lines
  done/<name>.json      Structured receipt: rc, exit reason, devices, elapsed time, owner, token
  done/<name>.rc        Exit code file, atomically renamed in last
  cancel/<name>         Client touches this file to request cancellation (the only legal cancel path)
  watchers/<id>.json    Heartbeat updated every 3 seconds by each watcher/lead
  gangs/<name>/         Multi-node gang coordination directory: record.json, ready/, go.json, parts/
  handover/acks/        Handover acknowledgment directory, named by the replaced allocation ID
```

Job scripts declare resource requirements in a `#spool:` header comment:

```bash
#!/bin/bash
#spool: gpus=4 wall=2h priority=1 owner=r014 token=<uuid> tree=<checkout>
cd <snapshot> && PYTHONPATH=... python -m ...
```

Clients only poll for `done/<name>.rc`. Because `.rc` is atomically renamed in last, seeing it guarantees the neighboring `.json` and `.log` are already complete. From a worker's perspective, using the GPU pool is just a single command (`trtllm-modeling-v2 spool submit ...`); it has no awareness of Slurm at all.

## 7.3 Four Scheduling Mechanisms for Shared Clusters

A directory queue for an idealized environment takes two or three hundred lines. `scheduler.py` grew to 2,299 lines because most of it absorbs real failures on shared clusters.

### Priority, Aging, and Head-of-Line Blocking

On each 3-second tick, a watcher admits jobs in order of:

1. Effective priority: three base tiers (first-unit core checks `2` > other checks and tests `1` > worker debug jobs `0`), **automatically bumped by 1 tier for every 3,600 seconds waited** to prevent starvation;
2. Full-node jobs ahead of partial-GPU jobs;
3. Submission time (`pending` file mtime), then job name.

To keep a steady stream of 1-GPU operator tests from starving a 4-GPU benchmark forever, a head-of-line blocking rule applies: whenever the GPU job at the front of the queue is waiting for enough free GPUs, every GPU job behind it is held back (0-GPU jobs are exempt).

### GPU Memory Cleanliness Probing

TensorRT-LLM sizes its KV cache and recurrent state pools at startup based on currently free GPU memory. If a previously cancelled job left a stray child process holding memory, the next job assigned to that card gets a shrunken KV cache or hits OOM outright, showing up as a model FAIL.

Before launching a GPU job, the watcher queries `nvidia-smi --query-gpu=index,uuid,memory.used` and prefers clean cards with used memory ≤ 1,024 MiB. If an idle card fails to drop below that threshold for 300 consecutive seconds, the watcher places it in quarantine (`_device_quarantine`) until a later reading shows the memory freed.

### Safe Kill Rules and Tracking Escaped Child Processes

Inside a Slurm allocation, if a child process inherits the allocation's MPI environment variables (`PMI*`, `PMIX*`, `OMPI*`, `SLURM*`, `PRTE*`, `PALS*`), Slurm treats it as part of the allocation's MPI job. When the scheduler kills it or it crashes abnormally, Slurm's MPI error handler tears down the **entire allocation**, taking out every other running job and the watcher along with it.

`scheduler.py` defends against this in three layers:

1. **Scrub environment before launch**: Single-node jobs launch in their own process session with `scrub_environment()` clearing all MPI and SLURM context. Multi-node scripts launched by `lead` use `lead_environment()`, keeping only job-identity variables like `SLURM_JOB_*`, `NODELIST`, and `RESTART_COUNT`.
2. **Re-check `/proc` before signaling**: Before sending `SIGTERM` (followed by `SIGKILL` after 60 seconds) on timeout, stall, or `cancel/`, the scheduler calls `is_mpi_attached()` on `/proc/<pid>/environ`. If the target process still carries allocation context, it sends no signal at all; instead it marks the job failed and quarantines the occupied GPUs for the rest of the session.
3. **Track `setsid`-escaped processes**: Tools like `nsys profile` call `setsid()` to leave the original process tree and get reparented to `init`, bypassing process-group cleanup. The scheduler injects three marker variables on launch and scans `/proc/<pid>/environ` during cleanup to locate every live process carrying those markers:

```python
# infra/compute/scheduler.py:557-581 (track setsid-escaped child processes)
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

### Session Handover and Recovery from Lost Allocations

Slurm allocations usually cap out at a few hours, so the flow chains sessions together to sustain multi-day runs. Once remaining time drops to `handover_lead` (default 1 hour), the watcher enters handover mode and only admits jobs whose `wall + 120s` fits in the remaining time, while `monitor wait` emits `SESSION_ENDING` to prompt the operator to start a successor session. Once the new session comes online, the old watcher stops accepting new jobs, drains its running jobs, and exits.

PR #22329 fixed a classic stale-state bug here: the old code cached the first newer watcher it saw in memory and never cleared it. If that new allocation got cancelled right after starting, the old watcher stayed stuck blocking new work while draining toward exit, leaving an unattended spool. The fixed `_plan_handover()` (`infra/compute/scheduler.py:1264`) rescans live successors on every tick and resumes normal admission automatically if a successor disappears.

If node failure or preemption wipes out an allocation abruptly, two fallback layers handle recovery:

- **Scheduler side**: If a job in `running/` belongs to a watcher with no heartbeat for more than 180 seconds (`WATCHER_STALE_S`), or if Slurm requeued the allocation and bumped `SLURM_RESTART_COUNT`, a live watcher moves the script back to `pending/`, **preserving its original submission mtime to keep its queue position**, and inserts `#spool-rerun: 1` beneath the shebang (at most 1 automatic rerun). If the job process is actually still alive on the local host (only the watcher died), it closes the job as `orphaned` (`RC_ORPHANED`) and never spawns a second copy alongside it.
- **Main loop side**: When a check finishes without a normal exit code because its session vanished, the main loop records it as inconclusive rather than FAIL and waits up to `session_wait` (default 1 hour) for a new session to arrive before retrying (up to 3 consecutive times), preventing cluster turbulence from being misclassified as model bugs.

## 7.4 Multi-Node Jobs: `lead`, Gang Barriers, and Seven `srun` Flags

A single node typically has 4 or 8 GPUs. Wide parallelism layouts (such as `tep8` or `dep16` on 4-GPU nodes) or multi-node disaggregated deployments exceed what an in-container watcher on one node can launch.

Draft PR #21881 tried running `mpirun --host` inside the container, relaying Open MPI remote launch agents to sibling nodes through the spool, before being abandoned. The merged PR #22344 took the native Slurm route instead: running one extra device-free process called `lead` (`session_lead.sh`) **outside the container** on the batch host of a multi-node allocation. Multi-node jobs declare `nodes=N lead=1`; `lead` coordinates the per-node watchers to drain their devices, then launches the multi-node step directly with `srun`:

```mermaid
sequenceDiagram
    participant C as orchestrator main loop
    participant L as lead (outside container on batch host)
    participant W1 as node 1 watcher (in container)
    participant W2 as node 2 watcher (in container)
    C->>L: Place job in pending/ (nodes=2 lead=1)
    Note over L: Wait for earlier single-node GPU jobs to clear before forming gang
    L->>W1: Write gangs/<job>/record.json
    L->>W2: Write gangs/<job>/record.json
    Note over W1,W2: Stop taking new GPU jobs, drain running jobs, confirm clean GPU memory
    W1-->>L: Write gangs/<job>/ready/<w1>
    W2-->>L: Write gangs/<job>/ready/<w2>
    L->>L: Write go.json and run srun --overlap --mpi=pmix for multi-node step
    L-->>C: Write done/<job>.json and done/<job>.rc
    Note over W1,W2: Hold all local GPUs locked until .rc appears
```

The `srun` flags built by `infra/compute/steps.py:53-83` stay minimal:

```python
flags = [
    "--overlap",
    "--mpi=none" if ranks == 1 else "--mpi=pmix",
    "--kill-on-bad-exit=1",
    f"--nodes={nodes}",
    f"--ntasks={ranks}",
    f"--ntasks-per-node={ranks // nodes}",
]
# Append --nodelist=<hosts> and site step_args; inside the container, source session_env.sh before exec
```

Those seven flags (`--overlap` allows sharing nodes with the watcher step) are the entirety of the public code's coupling to Slurm. Container images, bind mounts, and Pyxis options are all passed through by the user via `environment.step_args`.

Five practical details hit on real multi-node clusters are baked into `steps.py` and the README:

1. `srun` spawns a fresh shell that does not inherit the job environment. `session render` extracts `export` and initialization lines from the entry script into `session_env.sh`, which every step sources first.
2. On some clusters, child steps must explicitly carry container mounts inside `step_args`, or `cd <snapshot>` fails inside the container with directory-not-found.
3. Paths inside and outside the container must match identically, because the out-of-container `lead` and in-container processes share the same absolute paths.
4. Multiple ranks across nodes appending simultaneously to one resolve log on a shared network filesystem drop lines; `steps.py` forces `MV2FLOW_RESOLVE_PER_HOST=1` to split logs per host.
5. The Triton compilation cache goes in each node's local `TMPDIR` so ranks across nodes do not race while compiling the same kernel into a shared cache directory.

Because gang draining freezes multiple full nodes, `lead` only initiates a gang when no higher-priority local GPU job sits ahead in the queue, preventing whole node sets from idling while starving single-node checks. If a stale gang record belongs to a dead leader, the next gang job cleans it up automatically.

## 7.5 Stated Disaggregated Serving

The `disagg` check supports two modes. One lets the agent write its own pytest node (whose downside is that on failure it is unclear whether the model or the test script is broken). The other is **stated deployment**, added in PR #22344: the spec points directly at TensorRT-LLM's three native config files (`disagg_config.yaml`, `ctx_config.yaml`, `gen_config.yaml`) without inventing a new format.

The flow parses only how many context and generation servers to start and how many ranks each server takes. If everything fits on one node, it runs as a single-node job; otherwise it uses `lead` to run a multi-node `servers_script()`. Each server runs under `set -m` in its own process group for clean teardown, and disagg role environment variables are injected explicitly into every rank, working around `trtllm-serve` only setting them on rank 0.

The pass criterion stays restrained: rather than probing internal KV-cache transfer metrics, it runs the full accuracy benchmark through the proxy. If KV cache failed to transfer, the generation server cannot produce passing answers.

## 7.6 Testing This System on CPU-Only CI

`agent-flow/tests/workflows/trtllm_modeling_v2/` holds 12 test files and 172 test functions (234 parametrized cases, 6,730 lines; 1,850 cases across the full `agent-flow` suite), all running on the GPU-free `CPU-AgentFlow-UnitTest` stage. Three practices make GPU-free testing work:

1. **Dependency injection in the main loop**: `GraphOrchestrator` receives callbacks for launching agents, running checks, and integrating branches through `Services`, allowing tests to plug in deterministic stubs and exercise `_drive()` end to end.
2. **Real objects for the scheduler**: Tests instantiate two real `watcher` instances and one real `lead` in temporary directories, submit real shell scripts, and test atomic claiming, device quarantine, handover, multi-node gang barriers, and lost-allocation recovery for real.
3. **Command-script assertions for checks**: Check unit tests pass a fake runner that never starts an engine, asserting on the generated command lines, environment variables, snapshot paths, and verdict parsing.

CPU unit tests cannot verify how prompt edits change real LLM behavior, nor can they catch real cluster environment quirks. Consequently, these PR descriptions explicitly state what was exercised on real GPU nodes and what was covered only by CPU unit tests.

---

# 8. Three-Week Evolution Review (47.4k → 32.2k Lines)

Reading the PRs from early to late November in sequence shows how each design boundary took shape in real runs.

| Commit (PR) | Date | Source Lines | Test Lines | Key Changes |
| --- | --- | --- | --- | --- |
| `64da3ac140` (#20907) | 11-03 | 46,084 | 8,482 | Initial merge: onboarding, perf tune stage, and heavy defensive checks |
| `92b631f859` (#21629) | 11-06 | 47,375 | 9,229 | Narrowed regression job scope, gate routing, waiting events |
| `f1856a4134` (#22459) | 11-18 | 37,495 | 6,502 | Deleted entire tune stage (73 files, +152 / -13,177) |
| `a879e61e82` (#22333) | 11-19 | 31,030 | 5,771 | Removed 10 ineffective or false-positive checks; switched to three check rules (74 files, +2,174 / -9,429) |
| `b6709db38b` (#22329) | 11-19 | 31,091 | 6,154 | 4 fixes including stateless handover recomputation and reading family dirs from `routing.py` |
| `0c3264523c` (#22768) | 11-23 | 31,119 | 6,188 | Excluded environment failures from task retry caps; layered worker testing and minimal check naming |
| `a3a3f7941c` (#22344) | 11-23 | 32,160 | 6,730 | Stated disagg deployment, multi-node members, and `lead` (+1,041 source lines) |

## 8.1 Over-Defended Version One (#20907 → #21629)

The first version packed in every safeguard imaginable: after `core` passed, the run could continue into A/B performance tuning (the `tune` stage); on top of normal accuracy, the check layer piled on boot/serve keyword matching, first-token boundary probes under single-request and loaded conditions, multi-member systematic drift rejection, multi-load statistical tests for acceptance, internal engine hooks reading back 16 config fields, before/after regression comparisons when shared code changed, and a pre-launch host check that loaded the checkpoint once with the built-in V1 model; all wrapped inside an invalidate-on-every-code-change rule.

Very quickly, during a real onboarding with 7 members and 39 contract checks (#21629), the verdict machinery became too tangled to extend. The PR description stated flatly: *"This PR no longer extends the verdict machinery"*, and review stripped out additional cross-commit verdict inheritance logic that had been planned.

## 8.2 Two Unmerged Full Rewrites (#22158 and #22325)

Mid-November saw two consecutive from-scratch rewrites. Both closed as draft PRs, yet they clarified sharply which mechanisms could not be cut and why big-bang rewrites stall.

**First rewrite (#22158, 11-12)** aggressively deleted the planner and the entire `session_spool` scheduler, switching to a fixed pipeline and native deployment configs. Source shrank from 47,388 lines to 11,978 lines, and templates dropped from 21,176 words to 8,088 words. On a 0.6B small model, it completed 6 full onboardings using a weaker model (in 1h 35m to 3h 19m).

Yet the PR closed less than three hours after opening. The PR description gave the reason: *"Kernel rows run one after another and were most of the time to `onboarded` in the runs above."* Cutting parallel workers and the GPU pool meant even a 0.6B model spent most of its time writing operators one by one, and larger models plus multi-node `srun` had never been tested once. Shrinking line count had deleted the throughput backbone along with the bloat.

**Second rewrite (#22325, 11-16)** kept parallelism and the GPU pool while trying several new ideas: having the flow claim and release Slurm allocations itself, loading each deployment's model once to share across all checks, removing the planner so Python generated tasks straight from the survey, and handling stuck tasks interactively from the outside via a `resolve` verb.

Its numbers were strong: a 491 GiB checkpoint on 4 GPUs reached `onboarded` in 4h 04m and 7h 57m across two runs, a 5-node 20-GPU disagg deployment passed on its first try in 3h 14m, and 6 small-model runs dropped to 63 to 86 minutes. Still, it never merged: even without `tune`, source grew to 43.0k lines (more than the 41.2k baseline) and tests doubled to 17.9k lines; the new spec, new scheduler, and new task generator were tightly coupled and could not be split for incremental review; and the final code on the branch had never been rerun end to end on the cluster as-is.

## 8.3 Back to Main: Small PRs Driven by Run Traces

During the same three days #22325 sat open, `main` returned to a "one PR fixes one concrete problem" cadence.

**1. Pure deletion of tune (#22459)**. Deleted 13,177 lines in one shot, removing background agent slots that existed solely for `tune` along with the "negative priority never ages" scheduling special case. A pure deletion PR is easy to review and brought the source baseline straight down to 37.5k lines.

**2. Rebuilding the check system from 410 verdicts across four runs (#22333)**. Looking back at data from four early runs (86 checks total, 410 verdicts), the problems jumped out immediately:

- **79% of check runs were duplicates**: 324 out of 410 verdicts repeated checks that already had verdicts. Two large runs had passed every single check at hours 7.9 and 12.0, yet did not deliver until hours 20.1 and 28.7; the 136 extra repeat runs in between found zero failures.
- **Clever checks caught no real bugs**: Out of 22 failure verdicts, 21 were straightforward process exits, timeouts, unhealthy servers, or test failures. Statistical comparisons, systematic drift detection, reference logit deviation, and reading back 16 internal config fields all scored zero hits. The lone non-process failure was a false positive from the boot keyword check: a two-step word problem got truncated at 48 tokens before printing the final number, and the built-in V1 model produced the exact same tokens.
- **Redundant checks added no signal**: Whenever both benchmark and boot ran on the same code state, passing benchmark predicted passing boot 69 out of 69 times, and passing acceptance predicted passing boot 10 out of 10 times. The pre-launch V1 host check loaded the model 13 times for nothing and blocked runs outright whenever a new architecture was unknown to V1. The coverage matrix never blocked a single run; intake lint printed 1 to 6 warnings every run that nobody acted on; regression checks flagged 2 "regressions" and 3 "incomplete" runs, and nobody ever verified whether those 2 were caused by the run's edits.

Backed by that evidence, #22333 removed 10 checks that either fired false positives or sat outside onboarding scope, switched to the three rules from Section 6.3, and included an explicit **"What is given up"** section in the PR listing every relinquished guarantee: fluent wrong answers now pass boot and wait for accuracy to catch them; multimodal boot only proves image requests do not crash, not that the model understood the image; silently overwritten KV dtype configs are no longer caught by field readback; and a late edit breaking a single isolated variant is not caught by one final confirmation score alone. Writing down what was traded for time gives future contributors an honest baseline before adding any check back.

**3. Recognizing "failure-dominated" runs (#22768)**. After eliminating duplicate checks, a 34.9-hour, 157-dispatch GB300 onboarding (where all 20 contract checks eventually passed and delivered) exposed a different cost profile: those 20 checks ran **114 times, with 81 failures**, consuming 153 GPU-hours. On two integrations where the model still could not load, the worker followed the old prompt and named all 20 checks anyway, producing 40 consecutive failures and burning 3.7 job-hours.

This revealed two opposite bottlenecks in onboarding runs. On smooth models that rarely break, time goes into re-testing already-passing checks, which the three rules fix immediately. On hard models that fail frequently, time goes into expensive failures before first pass and preemption exhausting retry budgets; fixing that requires layered worker testing, cheaper/faster failure, and separating environment failures from task attempt counts.

**4. Fixing implicit state and adding multi-node support (#22329, #22344)**. #22329 fixed the handover cache bug and replaced preflight's architecture-name guessing of family directories (4 out of 7 routed architectures in the tree guessed nonexistent directories) with reading the `routing.py` registry directly.

#22344 brought the two most useful capabilities from the rewrites (stated disagg and multi-node `lead`) onto `main` in 1,041 lines of source, and proved them on a 220B-parameter checkpoint across two clusters on 2-node GB300 (including multi-node `tep8` serve, accuracy, and `disagg:disagg@tep4`). The PR also honestly listed what had not yet run on real hardware: gang queueing rules, stale gang cleanup, jobs over two nodes, single-server cross-node disagg, and acceptance on wide members.

---

# 9. Unfinished Cleanup in the Current Code

Reading through the remaining 32,160 lines at `d557195515`, there is no third 10,000-line block left to delete wholesale like `tune` or the old check suite. What remains is scattered across five spots:

**1. Roughly 800 lines of dead historical code with no callers**. This includes an uncalled native incremental rebuild module/script plus its scheduler admission guard (around 400 lines; in real runs the planner uses `exclusive` for native rebuilds); around 100 lines of orphan functions in delivery checks called only by unit tests; `cells.json` and the `-best` branch left over from the old "retest everything" era (around 100 lines; under "a pass is kept" it almost always points at the latest commit and nothing reads it); and several write-only fields across spec, decision, and state files.

**2. Parallel implementations of the same job**.

- Engine configuration has five competing spellings (`runtime` switches, `runtime.extra_flags`, `llm_api_options` files, `accuracy.max_seq_len`, and variant overrides), spending around 320 lines reconciling them, with `runtime` switches silently overriding values in the options file;
- Server startup splits into three launch paths and two health-wait implementations across single-node serve, multi-node serve/disagg, and single-node disagg;
- Tree-source validation stacks both resolve hook and `CheckTree` on top of triple-pinned environment variables;
- `scheduler.py` recomputes "enough remaining session time" and "pick latest watcher" in multiple places independently;
- The manual `gate` subcommand and main-loop check dispatch do not share a single function;
- Delivery tests maintain roughly 800 lines of private caching, while the disagg side reads pytest JUnit XML in 49 lines.

**3. Heavy implicit in-memory state**. `GraphOrchestrator.__init__` attaches 61 instance fields, roughly 40 of which are mutable runtime state, while only `graph.yaml` and `planner_events.json` actually persist to disk. Combined with device quarantine, handover, and gang state maintained inside `scheduler.py`, many state transitions live implicitly across combinations of fields, making future changes prone to stale-state bugs like the #22329 handover cache issue.

**4. Prompts skewed toward step-by-step procedures**. `agents/prompts/templates/` holds 21 template files totaling around 9,000 words (plus around 2,700 words of skills and 4,000 words of feature reference docs). Roughly half covers concrete steps and prohibitions, while only about a tenth states task goals and criteria. Several rules repeat within the same turn, and the planner template mixes in operational details that only workers need. Because prompt edits have no unit tests, every new production mistake tends to append another prohibition, growing monotonically over time.

**5. A few undecided policies and interfaces**.

- Whether the style rules in `checks/delivery.py` should become report-only instead of blocking `delivered` (both rewrites made them report-only; `main` has not changed);
- `intake derive` always populates `max_seq_len`, and current logic automatically attaches a `serve` check to every unit whenever `max_seq_len` is present;
- `investigate` tasks exist to produce diagnostics without committing code, yet currently have to finish using `UNIT_READY`, which normally means code was written and committed;
- `run/startup/primers.py` (pre-reading shared context and forking sessions, over 300 lines across files) lacks A/B control data, so it is still unclear how many tokens it actually saves.

---

# 10. Reflections on the MV2 Agent Flow Project as a Whole

Stepping back from individual modules and looking at the whole development and run history, five recurring engineering themes stand out.

## 10.1 When Underlying Verification Is Slow and Weak, the Control Plane Swells

The flow did not grow to 47k lines because its authors loved complex state machines. It grew because verification feedback from the underlying engine was slow and noisy. Cold-starting a large checkpoint takes minutes, engine execution has non-determinism, existing checks (`boot` and GSM8K) take a long time, and when they fail they rarely point to which layer diverged first.

When the lower layer cannot supply fast, deterministic local diff signals, the control plane compensates by stacking scheduling rules, priority queues, retry budgets, and cache invalidation policies. Yet process rules only pay linear returns, and every added state-machine layer introduces fresh edge-case bugs.

The real way to thin out the control plane lies in the underlying verification tools:

- **Run multiple verification layers inside one model load**: Combine generation, benchmark, and acceptance under the same config so the engine does not cold-start repeatedly for identical settings.
- **Turn debugging into deterministic diff tools**: Rather than making agents write ad-hoc scripts to inspect layers every time accuracy misses, ship a built-in tool that runs the baseline path and target path on the same prompts and prints per-layer hidden-state error plus the first diverging layer directly.
- **Unify flow checks with repository CI tests**: Early on, the flow ran its own check harness and then asked the agent at delivery time to write a separate `test_accuracy.py` for the repo. Sampling parameters, quantization config parsing, and evaluation filters routinely drifted between the two, producing cases where the flow failed while CI passed or vice versa. Follow-up public draft PR [#22529](https://github.com/NVIDIA/TensorRT-LLM/pull/22529) moves toward having the flow generate reusable `test_e2e.py` and `e2e_cases.yaml` directly so runtime acceptance cases become the merged CI tests, removing the split completely.

## 10.2 "Delivered" Does Not Mean "Upstream-Ready"

Repeated complete deliveries exposed a practical gap: when the flow reports `delivered`, the branch still sits behind several hard gates before it can merge upstream.

- **Missing upstream `pre-commit` and security checks**: The flow audits commit signatures and path scope, but does not run repo-wide `yapf`, `isort`, `codespell`, `ruff`, `bandit`, and test-list AST checks on the target code. Real PR submissions hit `ruff --fix` deleting pytest fixtures referenced implicitly by name, and formatting failures masking downstream `bandit` errors.
- **Skipped target pytest accuracy and family tests**: Before unifying flow checks with CI tests, delivery skipped hand-written accuracy pytests and family-level unit tests; when shared C++ changed, prebuilt `.so` files in the integration environment could also diverge from `.so` files built on the branch.
- **Site paths leaking into test cases**: When a checkpoint sits outside `LLM_MODELS_ROOT`, generated configs easily bake in site-specific absolute paths that fail to resolve in public CI or trigger silent skips that look green.
- **Unbounded single-PR size and CI cost**: A branch produced over tens of hours can easily span tens of thousands of lines. Without splitting by blast radius into "shared runtime prep PR + family operators PR + target PR," human reviewers have no realistic entry point. Dropping the entire test file unchanged into pre-merge CI can also stretch a 20-minute pipeline past two hours.

## 10.3 Two Failure Modes of Checks: Over-Checking False Positives and Testing the Wrong Thing

Section 8 covered the cost of over-checking: truncated keyword checks, multi-GPU correlation drift, tight readback of private engine fields, and pre-launch V1 host checks caught almost no real bugs in early runs while repeatedly failing healthy implementations or blocking new architectures.

Thinning checks blindly hits the opposite blind spot: everything reports green while the code is broken. Three concrete leaks showed up in practice:

1. **The speculative decoding `acceptance > 1.0` blind spot**: When porting draft-preparation kernels, swapping whether the caller passes a count that includes the bonus token (`num_sampled` including bonus on one side vs. `accepted drafts` excluding bonus on the other) wrongly halts drafting on zero-acceptance requests. That bug cut mean acceptance length nearly threefold, yet stayed above 1.0 and passed green for days without a reference floor. Likewise, if a spec misspells a unit name and it gets silently ignored, the declared floor never fires; and with too few eval prompts (such as 4), run-to-run noise hides real regressions.
2. **Short-sequence benchmarks missing target code paths**: Running short-text GSM8K against a model with sparse attention may never cross the TopK length threshold, silently degrading to dense attention the whole run. The score comes back perfect without ever testing the sparse path. That requires runtime `extra_checks` like those in PR #22529, asserting against live execution records that the target path actually fired.
3. **Writer and reader each tested with mocks, breaking at the seam**: When the flow generates test configs (writer) and the repository test framework loads and runs them (reader), testing each side solely with mocks leaves the contract unverified. A tiny schema mismatch (such as the writer emitting an empty string `""` when no floor exists while the reader only accepts `null` or a non-empty string) broke pytest collection across an entire class of targets.

Even the first version of "a pass is kept" had two logic holes: checks from different units under the same config overwrote each other so a passing `mtp` accuracy masked a failing `core` accuracy, and allowing unscored `boot` or `serve` checks to act as final confirmation meant final code could deliver without ever passing a scored benchmark. Patching both holes is what produced the tighter logic now in `contract.py`.

## 10.4 Never Validate a Harness on Only One Class of Model

One evaluation bias recurred throughout iteration: getting the flow to pass on a small dense model (or a single-machine single-job test fixture) says almost nothing about whether it holds up on a large, novel architecture.

Their failure modes are fundamentally different:

- **Small dense models**: Already have built-in V1 implementations in the repo, load in seconds on a single GPU, and involve no multi-node communication or heterogeneous disagg. On these models, redundant reruns cost almost nothing and pre-launch V1 checks pass effortlessly, hiding every pain point that shows up at scale.
- **Large, novel architectures**: Do not exist in the built-in path at all and take tens of minutes per load. Multi-node gang scheduling encounters single-process OOMs killing the entire multi-node step, inherited container transport env vars blocking RDMA/NIXL, cross-node races in shared Triton cache directories, and host RAM exhaustion. Any small mistake (such as a wrong eval stop string truncating chat answers, or a gate timeout failing to subtract the scheduler's 120-second safety margin and leaving a job queued forever) amplifies immediately into hours or half a day of wasted cluster time.

Similarly, judging whether a mechanism is unnecessary cannot rely on run traces from a single model family. On a smooth model with a close reference target in the repo, time goes to repeating passes and operator decomposition (like `MACRO` splits) may never trigger once. On a brand-new architecture, time goes to failing before the first pass, where decomposition and layered testing are the main bottleneck. Verification must also run under real users' default launch setup: single-job test fixtures often auto-populate `PATH`, working directories, and pre-committed files, hiding environment traps every real user hits.

## 10.5 Conway's Law for Agents

How you decompose tasks shapes the structure of the code that comes out.

`survey` breaks a model into `OK`, `CERT`, and `GAP` at catalog-operator granularity, spawning one `kernel_writer` per `GAP`. That naturally produces a straightforward one-operator-per-kernel implementation. During onboarding, that works well: boundaries stay crisp, workers run in parallel, and every operator validates against its `reference`.

In low-latency performance optimization, however, the real gains come from wide cross-operator and cross-layer fusions (for example, fusing MoE finalize, shared expert, all-reduce, RMSNorm, and the next layer's QKV quantization into one kernel). Those fusions cannot even be expressed in a per-operator `vocabulary` and instead get fractured into separate `GAP` entries. That is a deeper reason why performance tuning was eventually separated from the onboarding flow: onboarding wants decoupled parallelism, while peak optimization wants crossing boundaries, pulling task decomposition in opposite directions.

---

# 11. Reflections on an Agent-Native Codebase (Modeling V2)

MV2 agent flow is only the tool that produces code; everything it writes lands inside TensorRT-LLM's Modeling V2 directory. After two months of letting coding agents write freely under the premise of trading modest duplication for model isolation, the codebase itself exposed a clear set of issues.

## 11.1 One-Way Expansion When Writing Code Is Cheap

The core upside of Modeling V2 has already been demonstrated (see the official technical blog PR [#22875](https://github.com/NVIDIA/TensorRT-LLM/pull/22875)): isolated directories remove cross-model regression constraints on single-model optimizations, making cross-layer fusion and fast bring-up possible.

Yet when writing code becomes very cheap, codebase size displays a sharp **one-way ratchet**. At `d557195515`, `tensorrt_llm/_torch/modeling_v2/` had accumulated **2,523 Python files and 1,036,121 lines of source**, plus **1,456 unit test files and 292,496 lines of test code**. Large net additions are common in commit history while large net deletions are rare; "merge now, clean up later" almost never happens on its own in engineering practice.

Even more telling is where those lines live: out of 1.036M lines of source, **71.9% (745,287 lines) sit in `ops/`, `kernels/`, and `catalog/`**, while actual model assembly in `modeling.py` accounts for under 30%, and many `ops/` files inline large blocks of kernel code directly. Governance aimed solely at `modeling.py` or per-file line caps therefore misses the bulk of the growth.

## 11.2 Copy Drift, Fake Isolation, and Test Sprawl

Letting agents write isolated code freely tends to grow four distinct smells:

**1. Unattributed copies and missed syncs**. Across multiple targets in the same family, and even across families, agents routinely copy entire kernel and helper files without recording provenance comments. When a bug gets fixed in one copy, sibling copies easily miss the fix. Two weeks later, looking at two 95%-identical files, neither a human nor a freshly spawned agent can tell whether a difference is an intentional performance fork or a forgotten sync.

**2. Env-var flag buildup and zombie fallback paths**. When optimizing performance, agents love adding a switch that defaults to the new path while allowing an environment variable to revert to the old path. Over several iterations, a single model family can accumulate hundreds of env-var branches. Spot checks quickly show those old paths have virtually no test coverage and can no longer roll back safely; they are pure zombie code. Worse, some implementations attach per-step mutable flags directly to the core object and read/write them across methods, silently breaking prefill while editing decode.

**3. "Fake isolation" held together only by convention**. Without automated enforcement, directory isolation leaks:

- **Smuggling dependencies back to Modeling V1**: The README forbids reusing Modeling V1 models and layers, yet many targets still import helper classes from `_torch/models/` or `_torch/modules/`; in the reverse direction, V1 code importing a V2 family module caused all routing tables to load eagerly.
- **Private C++/CUDA polluting shared builds**: Single-model `.cu` files ended up in the repo-wide shared build list, forcing every developer to pay compile time for one model.
- **Isolated from sibling targets, tightly coupled to shared runtime**: Targets cannot import each other, yet reach directly into private fields on `attn_metadata` and internal engine cache manager classes without a narrow, versioned data contract. Meanwhile, shared `RuntimeHooks` accumulates per-model switches one by one, risking becoming another pile of shared conditionals.
- **Faking "flat code" with mode arguments**: To trim branches in `modeling.py`, some refactors pushed mode flags like `phase` and `exact` down into `OpWrapper`. `modeling.py` looked clean on the surface while complexity moved into `ops/`, hiding which kernel sequence `PrefillTarget` versus `DecodeTarget` actually invokes.

**4. Test bloat driven by tooling rules**. When a delivery check enforces a 1:1 filename rule ("every op must have a same-named test file"), agents mechanically emit hundreds of tiny files averaging one or two cases each. Combined with cloning full test suites per target, asserting on internal implementation details (like cache internals or launch counts), or even regex-matching kernel source text (breaking on refactors while staying green on wrong math), tests turn from a safety net into dead weight.

## 11.3 Agent-Native Codebase Governance Principles That Hold Up

After several rounds of codebase audits and case reviews (reflected in public exploratory PR [#23183](https://github.com/NVIDIA/TensorRT-LLM/pull/23183)), practical governance principles for an agent-native codebase have become clearer. The answer is neither reverting to "share everything" nor allowing "copy everything," but drawing five clear boundaries:

1. **Decide share vs. copy by lifetime**. Artifacts that outlive a single ModelCore (numerical conventions, weight/scale layout validation, stateless generic leaf kernels) should be shared from a single source with executable `reference` and `CELLS`. Artifacts with the same lifetime as a ModelCore (`forward` assembly and scheduling) belong privately to the Target, written flat so they can be deleted in one piece when the deployment retires. The real measure of isolation is verification scope and compile scope, not directory count.
2. **Make all static decisions once at load time**. `route()` rejects unsupported deployments before loading weights (never waiting until `post_load_weights` to crash, and never silently falling back under `require`). Load time resolves and freezes kernel availability, row-count dispatch buckets, and handoff tables once. Each `forward` step computes strictly from current input shapes and step metadata, reading no env vars, probing no kernel availability, and passing no mode flags into `OpWrapper`.
3. **Merge ModelCores by execution contract, not text similarity**. Two directories may look 95% identical in text while hiding 4 distinct kernel sequences and stream schedules in the remaining 5%; forcing them together just fills the code with conditionals. Conversely, copies with identical weight formats, communication patterns, and op sequences whose differences compute cleanly from `Mapping` at load time should be merged so the same fix is not repeated five times.
4. **Replace mechanical numeric caps with executable contracts and structured exceptions**. Limits like "max lines per PR" or "no more than 20 test files" are trivial to dodge by splitting PRs or looping in one file. What works is turning red lines into deterministic machine gates (AST checks blocking cross-family, sibling-target, and V1 imports; rejecting files with no `Cell` entries or `NotImplementedError` stub references; enforcing CI coverage and anti-stale-declaration checks).
   Beyond hard gates, document every design rule with its Purpose plus positive and negative examples, allow legitimate deviations inline via structured exception comments (such as `MV2-EXCEPTION`), and explicitly tell agents: "Bad patterns in older repo code are not precedent; do not copy and extend them."
5. **Separate exploration from merge readiness, while enforcing four structural baselines from day one**. During leaderboard exploration, deduplication and full test matrices can wait, but four rules must hold from day one: directory and import boundaries, load-time resolution, launching kernels through ops with reference implementations, and flat Targets without per-step mutable flags. Breaking those early forces hot-path refactors later and triggers full GPU re-verification. Likewise, every retained env-var switch must state at its definition why it exists, its default state, and when to enable it; delete the rest along with their old paths.

---

# 12. Reflections on Harness Development, Stronger Models, and Context Engineering

Zooming out one level further, this project leaves four longer-term lessons about building coding agent harnesses.

## 12.1 Two Opposite Traps in the Era of Stronger Models: What Should Shrink and What Must Stay

Building a coding agent harness invites two opposite extremes.

The first extreme is **excessive process machinery backfiring**. Piling up dozens of implicit state machines, multi-thousand-word planner manuals, five overlapping definitions of "done" (planner says `DONE`, worker says `UNIT_READY`, single check passes, milestone advances, final `delivered`), and six independent retry budgets imposes a heavy process tax on strong models and is disastrous for weak models (which cannot keep that many state views consistent in context). In live runs, the old DAG validator repeatedly rejected planner graph edits for over two straight hours.

The second extreme is **mistaking "removing process tax" for "solving task difficulty."** Deleting the scheduler and orchestration and getting a weak model to pass 100% on a small dense model only proves the pipeline plumbing is clear. It does not mean that setup can tackle a tens-of-thousands-of-lines novel architecture with hybrid attention, multi-stream state rollback, and multi-node disagg. Removing inter-task checks (for instance, layering features on top of `core` before `core` passes even the cheapest boot + accuracy check) simply delays discovering base bugs until final acceptance dozens of hours later.

With both traps visible, as base models keep improving, the line between **what should shrink** and **what must stay** in a harness becomes sharp:

- **What should keep shrinking**: complex dynamic orchestration acting as an "AI project manager," procedural prompts appended after every historical incident, custom shorthand dialects for deployment configs (passing through native engine config YAMLs plus an external launch prefix beats maintaining shadow flags), and repeated re-certification during development.
- **Hard invariants that stay even for the strongest models**: per-task isolated git worktrees and clean integration, code-level ground-truth verdicts independent of agent self-reports (with referee code and reference tables protected from agent edits), per-rank runtime proof of the actual code tree and effective config (blocking empty deliveries or silent fallbacks), exclusive device locking plus process-group and env-var safe cleanup, content-addressed checkpoint resume, and honest disclosure of gaps for human reviewers.

## 12.2 Code Guardrails and Deterministic Tools Beat Prompt Patches

One mistake repeated early on was appending a new rule to a prompt every time an agent slipped in production. Prompts grew into sprawling manuals, diluting model attention.

A cleaner split holds up better: **put invariants and mechanical repetition in code, keep mutable engineering judgment in docs and prompts, and never add a paragraph of prompt text to fix a bug that code should handle**.

- **Enforce format and compliance in code with single-turn repair**: Missing decision keys, unsigned commits, and out-of-scope paths should be rejected straight by code validation with exact fix commands attached, which works far better than repeating the rule three times in a prompt.
- **Let Python handle mechanical boilerplate**: Copying templates, renaming files, and generating config diffs when deriving a new same-family variant, or pre-creating shared `ops/<category>/__init__.py` files before parallel kernel tasks launch (which alone removes the single most common git rebase conflict across parallel kernel workers), belongs in deterministic code rather than telling the agent in a prompt to "remember to copy before editing."
- **Push debugging signals down into tools**: Provide per-layer numerical diff tools, a one-command `gate` runner for dataset subsets, and automatic saving of per-problem samples on failure, turning multi-file guesswork into a direct lookup.

## 12.3 Context Engineering for Massive Repositories: Seed Vocabularies Plus Live Search Beat Heavy Offline Wikis

To help coding agents locate code faster inside a million-line, mixed Python/C++/CUDA repository like TensorRT-LLM with hundreds of commits per month, the project once built a multi-thousand-line offline code wiki and AST indexing tool. Controlled ablation experiments later produced a counterintuitive and valuable finding:

1. **Heavy offline indices break down in high-churn, multi-language repos**: Pure AST tools barely extract cross-language call edges between Python and C++, full builds are slow, indices drift quickly under high commit rates, and newly written files inside isolated worktrees are absent from the index altogether.
2. **For pinpoint code lookup, checking the wiki first is actually slower**: Across pinpoint code-location tasks, giving agents the wiki tool made both strong and weak models perform worse in average tool calls and total elapsed time than plain `grep`, because the model first had to guess which domain subcommand to call and then double-check source with grep anyway.
3. **What actually helps is not a graph, but a "domain seed vocabulary + live search"**: For broad recall ("which core files implement feature X?"), the offline wiki's feature cards did beat blind agent search by a clear margin. Yet ablation testing showed that deleting the entire multi-thousand-line offline indexer and keeping only a small hand-maintained "feature → key fields / core identifiers" seed vocabulary paired with a sub-100-line script running live `git grep` scored by term rarity and co-occurrence nearly matched the full offline indexer in core-file recall, with zero cold builds, zero index maintenance, and live reads of the current working tree.

For engineering teams doing agent context engineering on huge codebases, the takeaway is practical: invest first in a compact, high-signal domain vocabulary and lightweight live retrieval, and add offline indices or call graphs only when golden-set recall evals prove a real gain.

## 12.4 How to Iterate on a Complex Harness: Small PRs, Multi-Model Cross-Audits, and Read-Only Reflection

Finally, three methodological lessons on how to improve a complex harness:

1. **Small PRs on `main` beat offline rewrites**. The two full rewrites proved that changing tens of thousands of lines at once either discards the speed backbone or couples too tightly to review and land. Keep pure-deletion PRs and single-mechanism replacement PRs separate. Every PR should answer two questions: what real failure happened on `main`, and which run triggered it. Before submitting, do a reverse self-audit: downgrade any new blocking rule to a hint whenever possible so one-off incidents do not spawn fresh state machines.
2. **Break confirmation bias with independent multi-model reviews**. Tests written by the author of a rule usually exercise only the happy paths the author had in mind. While pruning checks and refactoring rerun rules, having models from multiple distinct families independently read the source, challenge each other, and write live CPU reproduction scripts caught real bugs where author-written unit tests were 100% green yet edge cases crashed or spun forever. Grounding architecture debates in runnable reproduction scripts and explicit evidence tags (`Proven` / `Likely` / `Guessing`) works far better than arguing aesthetics.
3. **Close long-running tasks with an independent read-only reflection audit**. After a multi-day onboarding run finishes, do not trust only the executor's own summary report. Spin up a dedicated read-only session to cross-check git commit history against raw test logs: hunt for stale evidence (measured before the final fix), saturated test suites (100% green without hitting key branches), and contradictions across logs, then sort remaining items strictly into three buckets: pre-merge blockers, production-serving requirements, and performance optimizations. It costs little compute and routinely blocks the most expensive rework early.

---

# References

**Public Code and Documentation** (TensorRT-LLM `main` [`d557195515`](https://github.com/NVIDIA/TensorRT-LLM/tree/d55719551593980d1a59d8f7914ffd8624a1e021/agent-flow/agent_flow/workflows/trtllm_modeling_v2))

- `agent-flow/agent_flow/workflows/trtllm_modeling_v2/README.md`, `spec/INTAKE.md`, `task.example.yaml`
- `agent-flow/agent_flow/workflows/trtllm_modeling_v2/infra/compute/scheduler.py`, `steps.py`
- `agent-flow/agent_flow/workflows/trtllm_modeling_v2/run/orchestrator.py`, `run/validation/contract.py`, `run/workspace/integration.py`, `snapshots.py`
- `agent-flow/agent_flow/workflows/trtllm_modeling_v2/agents/decisions.py`, `agents/prompts/templates/`
- `tensorrt_llm/_torch/modeling_v2/README.md`, `catalog/_op.py`
- `docs/source/blogs/tech_blog/blog34_Modeling_V2_Exploring_a_Refactor_of_Modeling_Code_for_the_Agent_Era.md` (PR [#22875](https://github.com/NVIDIA/TensorRT-LLM/pull/22875))

**Public Pull Requests**

- [#20907](https://github.com/NVIDIA/TensorRT-LLM/pull/20907): Initial merge of `trtllm_modeling_v2`
- [#21629](https://github.com/NVIDIA/TensorRT-LLM/pull/21629): Narrowed regression job scope, gate routing, and waiting events
- [#22459](https://github.com/NVIDIA/TensorRT-LLM/pull/22459): Removal of the tune stage
- [#22333](https://github.com/NVIDIA/TensorRT-LLM/pull/22333): Streamlined checks, three check rules, and historical run-data review
- [#22329](https://github.com/NVIDIA/TensorRT-LLM/pull/22329): Four fixes including stateless session handover recomputation and reading family routes
- [#22768](https://github.com/NVIDIA/TensorRT-LLM/pull/22768): Excluding environment failures from task retry counts and layered testing rules
- [#22344](https://github.com/NVIDIA/TensorRT-LLM/pull/22344): Stated disaggregated deployment, multi-node members, and `lead`
- [#22875](https://github.com/NVIDIA/TensorRT-LLM/pull/22875): Official Modeling V2 technical blog
- [#22529](https://github.com/NVIDIA/TensorRT-LLM/pull/22529) (open): Per-feature declarative test manifests and generated E2E CI tests
- [#23183](https://github.com/NVIDIA/TensorRT-LLM/pull/23183) (open): Modeling V2 code rules and audit skill
- [#21881](https://github.com/NVIDIA/TensorRT-LLM/pull/21881) (closed): In-container Open MPI remote agent attempt for multi-node jobs
- [#22158](https://github.com/NVIDIA/TensorRT-LLM/pull/22158) (closed): First rewrite draft (removing planner and spool)
- [#22325](https://github.com/NVIDIA/TensorRT-LLM/pull/22325) (closed): Second rewrite draft (self-claimed allocations and shared single-deployment model loads)

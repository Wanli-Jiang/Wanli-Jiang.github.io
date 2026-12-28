---
title: TerminalBench 简介
date: 2026-03-11
categories: [LLM, bench]
tags: [LLM, agents]
description: 介绍 TerminalBench，这是一个用来评测 AI Agent 在终端环境中完成复杂真实任务能力的基准测试。
---

# 1. 为什么需要 TerminalBench？

## 1.1 基于终端的 AI Agent 兴起

提到软件工程师和系统管理员与计算机交互的方式，终端往往是首选工具。它提供精细控制，用途非常广泛，而且很容易做沙箱隔离。随着 Cursor、Devin、OpenHands 等 AI Agent 越来越成熟，它们也越来越依赖终端来执行操作。

终端是一种纯文本界面，与大语言模型（LLM）的主要模态高度契合。这使得它成为 AI Agent 执行命令、编写代码、配置系统和开展数据分析的理想环境。

## 1.2 当前 Agent 的局限性

尽管潜力很大，当前的 AI Agent 仍然难以充分发挥终端的能力。当任务要求串联多个复杂操作、在长上下文中持续推理，或在严格约束下独立行动时，它们常常会失败。此外，如何在无人监督的情况下安全地执行敏感任务，依然是一个棘手的难题。

现有基准虽然会评测 LLM 的编码能力或通用推理能力，但往往难以衡量 Agent 在真实命令行界面（CLI）这种充满杂乱细节、强交互且有状态的环境中完成任务的能力。

## 1.3 填补评测空白

要打造更强的 Agent，就需要更好的方式来衡量它们在真实环境中的表现。我们需要一套评测框架，用来检验 Agent 能否应对真实终端里的各种细节，从安装依赖、解决冲突到操作复杂的 CLI 工具。这正是 **TerminalBench** 要解决的问题。


# 2. 什么是 TerminalBench？

## 2.1 概览与设计理念

TerminalBench 是一套完整的评测框架与基准测试，用于量化评估 AI Agent 在终端环境中完成复杂任务的表现。它由来自 Harbor Framework 及多家机构的研究人员共同开发，提供了一组经过人工校验、具有挑战性的精选任务数据集。

TerminalBench 的核心理念是真实性与难度。每道任务都取材于真实工作流，自带独立的 Docker 环境、人工编写的参考解法，以及用于自动化验证的完整测试用例。

## 2.2 任务多样性与案例拆解

TerminalBench 覆盖软件工程、机器学习、网络安全、数据科学等多个领域。要真正理解 TerminalBench 是如何运作的，先来看一道任务的内部结构。

数据集中的每道任务都由几个核心部分构成：
*   **环境（`Dockerfile`）：** 任务运行的隔离沙箱。
*   **提示词（`task.yaml`）：** 交给 Agent 的自然语言任务说明。
*   **Agent 的操作：** Agent 在 `tmux` 会话中实际生成的 bash 命令或按键输入。
*   **验证（`run-tests.sh`）：** 评测框架在事后运行的确定性脚本，用来判定任务是否通过。

下面拆解基准中的三个具体例子，看看整个流程在实际中是怎么跑起来的：

### 案例 1：使用陌生的 CLI 工具（"New Encrypt Command" 任务）
*   **环境：** 一个轻量级 Docker 容器，里面预装了一个自定义、无文档的二进制可执行文件（`my_encryptor`）和一个明文文件（`secret.txt`）。
*   **提示词：** *"使用提供的 `my_encryptor` 二进制程序，用密码 'tbench2026' 加密 `secret.txt`，并将输出保存为 `encrypted.bin`。"*
*   **Agent 的操作：** Agent 首先运行 `ls` 查看目录中的文件。发现自己不知道这个工具的用法后，它执行 `./my_encryptor --help`，从标准输出读取帮助手册，解析出所需的参数标志，再执行 `./my_encryptor -in secret.txt -out encrypted.bin -pass tbench2026`。
*   **验证：** Agent 发出完成信号后，评测框架在容器内运行 `run-tests.sh`。脚本使用已知的解密密钥还原 `encrypted.bin`，并逐字节断言其内容与原始 `secret.txt` 一致。完全匹配即判定通过。

### 案例 2：编译复杂软件（Build Linux Kernel with QEMU）
*   **环境：** 一个精简版 Ubuntu 镜像。Agent 拥有 root 权限，但必须自己排查出完成复杂编译流程所缺失的系统软件包。
*   **提示词：** *"下载 Linux 内核源码，完成配置并从源码编译，再使用 QEMU 验证其能够正常启动。"*
*   **Agent 的操作：** Agent 一开始通常表现不错，会运行 `apt-get update && apt-get install build-essential qemu-system-x86`，接着下载并解压源码压缩包。但到了需要修改配置文件时，Agent 可能会选择运行 `nano config`。由于 `nano` 是全屏交互式 TUI（文本用户界面），终端会涌入大量 ANSI 转义序列。LLM 很难解析这种可视化界面，往往会卡死在编辑器里，最终放弃或超时。
*   **验证：** 测试脚本会检查编译产物 `bzImage` 是否存在，然后执行无头（headless）QEMU 命令启动该镜像，并捕获串口控制台输出，以确认内核顺利进入指定运行级别。在卡死于 `nano` 的情况里，镜像压根没有编出来，最终判为失败。

### 案例 3：科学计算（Raman Fitting）
*   **环境：** 一个预装 Python 的 Docker 容器，内含一份拉曼光谱（光强数据）的 CSV 文件（`spectrum.csv`）。
*   **提示词：** *"编写一个 Python 脚本，拟合 `spectrum.csv` 中的两个主峰，并将峰位中心和峰宽输出到 `fit_results.json`。"*
*   **Agent 的操作：** Agent 顺利使用 `scipy.optimize.curve_fit` 写出了脚本，运行并生成了 JSON 文件。但 CSV 中提供的数据单位是波长（nm），而不是标准的波数（cm⁻¹）。Agent 没有核对物理单位就盲目拟合，算出了在物理上毫无意义的参数（比如负振幅或极大峰宽），随后就宣告任务完成。
*   **验证：** Python 测试脚本（`test_outputs.py`）加载 `fit_results.json`，检查拟合参数是否落在科学上合理、符合预期的区间内。由于 Agent 没有做单位换算，也没有发现违背物理常识的结果，参数未通过边界校验，任务被判为失败。这个例子说明，TerminalBench 考查的除了代码生成，还有更深层的领域推理能力。

## 4.4 真实案例拆解：`aimo-airline-departures` 任务

为了让这一切更具体，我们来看一条来自真实 TerminalBench 运行的评测轨迹。在这次试验中，`terminus-2` Agent（底层驱动为自定义模型 `nemotron-super-rl`）的任务是用 Python 解决一道复杂的逻辑谜题。

### 环境设置与提示词
Agent 被放进一个基于 Debian 的 Docker 容器里干净的 `/app` 目录中，收到的提示词如下：

> **任务描述：**
> 三家航空公司运营从 Dodola 岛出发的航班。每家公司的发班周期不同：
> - 第一家公司每 100 天发一次航班
> - 第二家公司每 120 天发一次航班
> - 第三家公司每 150 天发一次航班
> 
> 无论各家航空公司的发班时间如何安排，必然会出现连续 *d* 天没有任何航班从 Dodola 岛起飞，求满足这一条件的最大正整数 *d*。
> 
> 你的任务是：
> 1. 创建一个名为 `/app/airline_analysis.py` 的 Python 脚本，求解该问题并找出最大间隔。
> 2. 将最终答案（仅包含这个数字）写入 `/app/results.txt` 文件中。

### Agent 的推理循环（Episode）
`terminus-2` Agent 读取了这条提示词和空白的终端屏幕，开始推理过程。在 TerminalBench 中，Agent 的交互被拆分为多个 **episode**（即步骤）。在这次试验中，Agent 总共花了 **12 个 episode** 完成任务。

下面查看原始轨迹数据，看看 Agent 在几个关键 episode 中是如何一步步推进的：

**Episode 1（推理与编码）：**
LLM 先在自己的内部草稿中推演数学逻辑。它识别出 100、120 和 150 的最小公倍数（LCM）是 600，进而推导出需要在 600 天周期内枚举三家航空公司所有可能的相位偏移，求出最大空档期的最小可能值。Agent 没有使用容易让 LLM 卡住的交互式编辑器（例如 `nano`），而是巧妙地用 bash heredoc 直接把脚本写入文件系统。

下面是 Agent 为执行这一步生成的原始 JSON 载荷：
```json
{
  "analysis": "We are in the /app directory with a clean terminal. Need to create a Python script to solve the airline departure problem and output the answer to results.txt...",
  "plan": "1. List directory contents to confirm we're in /app. 2. Create the Python script airline_analysis.py using cat or a text editor. 3. Run the script... 4. Verify the result...",
  "commands": [
    {
      "keystrokes": "ls -la\n",
      "duration": 0.1
    },
    {
      "keystrokes": "cat > /app/airline_analysis.py << 'EOF'\nimport itertools\ndef main():\n    periods = [100, 120, 150]\n    LCM = 600\n    counts = [LCM // p for p in periods]\n    min_max_gap = LCM\n    # ... (brute force loops omitted for brevity) ...\n    with open('/app/results.txt', 'w') as f:\n        f.write(str(min_max_gap))\nif __name__ == '__main__':\n    main()\nEOF\n",
      "duration": 0.5
    },
    {
      "keystrokes": "python3 /app/airline_analysis.py\n",
      "duration": 2.0
    },
    {
      "keystrokes": "cat /app/results.txt\n",
      "duration": 0.1
    }
  ]
}
```

**Episode 3-11（等待与轮询）：**
由于暴力搜索的 Python 脚本要跑 180 万次迭代，需要几秒钟才能结束。Agent 观察到终端停住了，还没有打印出 `cat` 命令的输出。

Agent 没有慌乱，也没有凭空编造答案，而是进入了轮询循环。以下是 Agent 在 Episode 3 中的内部思考：
> *"分析：终端输出显示，执行 python 脚本之后已经发出了 cat 命令，但两条命令的输出都还没有出现。可能 python 脚本仍在运行中……我们应该先再次运行 cat，检查 results.txt 是否已生成及其内容……计划：1. 发送一个换行符，刷新命令提示符。"*

随后 Agent 发送空按键（`\n`）并设置 1.0 秒等待时长，反复检查终端状态，直到脚本执行完毕。

**Episode 12（验证与提交）：**
脚本终于跑完，终端打印出 `cat /app/results.txt` 的输出（结果是 `20`）。Agent 读到输出后，确认文件已创建且包含合法整数，随后提交任务完成。

### 验证阶段
Agent 提交后，`harbor` 评测框架接管已冻结的容器，运行隐藏的验证测试套件。

查看评测框架输出的原始 `test-stdout.txt` 日志，就能看出这套验证有多严格。框架不会只去问另一个 LLM 答案看着对不对，而是会执行以下步骤：
1.  安装必要的系统依赖（`curl`、`uv`）。
2.  创建隔离的 Python 虚拟环境并安装 `pytest`。
3.  针对 Agent 生成的文件运行隐藏测试脚本（`test_outputs.py`）。

测试运行器的输出如下所示：
```text
============================= test session starts ==============================
platform linux -- Python 3.13.1, pytest-8.4.1, pluggy-1.6.0
rootdir: /tests
collected 4 items

../tests/test_outputs.py ....                                            [100%]

==================================== PASSES ====================================
PASSED ../tests/test_outputs.py::test_required_files[/app/airline_analysis.py-Python script]
PASSED ../tests/test_outputs.py::test_required_files[/app/results.txt-results file]
PASSED ../tests/test_outputs.py::test_script_runs
PASSED ../tests/test_outputs.py::test_answer
============================== 4 passed in 6.73s ===============================
```

验证器依次检查了四件不同的事：Agent 是否创建了脚本？是否创建了结果文件？脚本能否正常运行且不抛出语法错误？最后，`results.txt` 里的数学答案是否正确？由于四项测试全部通过，评测框架为这次试验记下严格的 `1.0` 奖励分。

这条真实轨迹清楚展示了 TerminalBench 的能力：它同时检验数学推理、编码能力、终端操作熟练度与自我验证能力，并且全程采用确定性评测，不受人工或 LLM 偏见影响。

## 2.3 TerminalBench 的数据规模

TerminalBench 仍在持续演进，目前的主要版本包括：
*   **Terminal-Bench 1.0（Core-v0）：** 首个发布版本，包含 80 道不同类型的任务。
*   **Terminal-Bench 2.0：** 扩充并打磨后的版本，包含 89 道高质量、高难度任务。
*   **领域专用子集：** 例如聚焦科学计算工作流的 Terminal-Bench Science。

这套基准刻意把难度设得很高。根据近期评测结果，即便是前沿模型和当前最强的 Agent，在 Terminal-Bench 2.0 上的得分也低于 65%，说明 Agent 能力仍有很大的提升空间。

## 2.4 执行框架与 Agent

TerminalBench 不只是一个数据集，它还配套了一套名为 `harbor` 的完整执行框架（harness），负责管理整个评测生命周期：
1.  **编排（Orchestration）：** 拉起多容器 Docker 环境，为 Agent 提供安全沙箱。
2.  **集成（Integration）：** 将语言模型连接到终端环境，支持多种接入方式，包括直接把 Agent 安装进容器、通过 Python API 直接集成，或借助 Model Context Protocol（MCP）。
3.  **评测（Evaluation）：** 记录 Agent 的全部操作，并运行验证脚本，将容器的最终状态与预期结果进行比对。

### Agent 的角色与 Terminus 详解

你可能会疑惑：既然我们要评测的是 LLM，为什么中间还要多一层 "agent"？这个 agent 本身也是一个 LLM 吗？

**先说清楚：Agent（例如 `terminus-2`）不是 LLM。它只是一个 Python 封装程序，即一段负责把待评测 LLM 连接到终端环境的软件。**

LLM 本身只能输入文本、输出文本，既不知道怎么打开终端，也不会敲键盘或看屏幕。**Agent** 这个软件封装层相当于给了 LLM 手和眼睛，负责完成以下工作：
*   **读取**终端当前状态（通过 `tmux`）。
*   **格式化**终端状态，拼装成 LLM 能理解的文本提示词。
*   **发送**提示词给 LLM（例如通过 API 调用 GPT-4、Claude 或本地模型）。
*   **解析** LLM 返回的文本响应。
*   **转换**文本响应为实际的按键输入或 bash 命令，并在容器中执行。

为了在对比不同*模型*时保证公平的评测环境，TerminalBench 的作者推出了 **Terminus**（以及 `terminus-2` 等后续版本）。

Terminus 是一款面向研究预览的 Agent，专门用于评估语言模型在终端环境中驱动自主 Agent 的能力。它实际上也是该基准上表现最好的 Agent 之一，但设计却刻意保持极简。Terminus 的核心特点包括：

1.  **单工具设计（Mono-Tool Design）：** 与那些塞满十几种专用工具（读文件一个工具、写文件一个工具、搜索又一个工具）的复杂编码 Agent 不同，Terminus 只提供一个**单一工具**：交互式 `tmux` 会话。它只管发送按键和读取屏幕内容。这种设计迫使 LLM 自己想办法用标准 Linux 工具（如 `cat`、`nano`、`grep`）把事做成，而不是依赖定制的 Agent 拐杖。
2.  **模型无关（Model-Agnostic）：** Claude Code 等 Agent 绑定了特定模型厂商，而 Terminus 底层采用 `LiteLLM`。这意味着它几乎可以对接*任意*模型，无论是 OpenAI 的 GPT-4o，还是本地部署的开源模型（见下文的配置指南）。
3.  **自主优先（Autonomy-First）：** Terminus 全程完全自主运行。它绝不会中途停下来向用户请求输入或澄清，也不对可执行的终端命令施加人为护栏，因此非常适合在沙箱中跑自动化评测。
4.  **独立进程执行（Independent Execution）：** Terminus 运行在任务容器之外的独立 Python 进程中，以远程方式连接 Docker 环境。这一点非常关键：即使任务环境里网络断了、Python 装坏了，或者处于其他混乱状态（足以搞垮直接装在容器里的 Agent），Terminus 依然能继续工作。

借助 Terminus 这样的基线 Agent，研究者可以把变量隔离出来，单独评估底层 LLM 本身的原始推理与编码能力。

### 其他可选 Agent

虽然 Terminus 是评测基础模型的默认选择，但 `harbor` 框架本身是 Agent 无关的。你完全可以把 `terminus-2` 换成其他更复杂的 Agent 框架，看看不同 Agent 架构在相同任务上的表现差异。

可以用 TerminalBench 评测的其他 Agent 包括：
*   **OpenHands（原名 OpenDevin）：** 功能强大的开源 Agent，面向软件工程任务。
*   **Goose：** 开源开发者 Agent，可通过 Model Context Protocol（MCP）接入。
*   **Claude Code：** Anthropic 推出的 CLI 编码 Agent（不过评测闭源专有 Agent 通常需要不同的集成策略，例如将其直接安装到任务容器内部）。
*   **自定义 Agent：** 你可以自己编写基于 Python 的 Agent，直接接入 `harbor` 框架，用来测试自己的 Agent 架构。


# 3. 如何在本地部署并运行 TerminalBench

虽然可以通过常规包管理器安装 TerminalBench，但要针对本地模型或自定义模型跑评测，通常需要直接使用底层的 `harbor` 执行框架。下面是使用 `uv` 完成配置，并对本地部署模型（例如通过 vLLM 提供服务）运行评测的分步指南。

## 3.1 安装与依赖

首先，我们使用速度极快的 Python 包安装工具 `uv` 来管理环境，并从支持本地执行的特定分支安装 `harbor` CLI。

**1. 安装 `uv`：**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. 克隆 harbor 源码：**
```bash
git clone https://github.com/vegaluisjose/harbor.git
```

**3. 安装 harbor：**
```bash
cd harbor
uv tool install .
```

## 3.2 运行 hello-world 任务

为了验证环境是否配置成功，可以先跑一道简单的 `hello-world` 任务。在这个示例中，我们使用 `terminus-2` Agent，并将其指向本地的 OpenAI 兼容接口（监听在 `8000` 端口）。

```bash
OPENAI_API_KEY=dummy harbor run \
   -d hello-world \
   --n-concurrent 4 \
   -m openai/your-custom-model-name \
   -a terminus-2 \
   --agent-kwarg api_base=http://localhost:8000/v1 \
   --agent-kwarg 'model_info={"max_input_tokens": 131072, "max_output_tokens": 131072, "input_cost_per_token": 0.0, "output_cost_per_token": 0.0}' \
   --agent-kwarg temperature=1.0 \
   --agent-kwarg top_p=0.95 \
   --agent-kwarg max_tokens=32000
```

## 3.3 运行 Artificial Analysis（AA）子集

确认基础配置正常后，就可以运行更大规模的任务批次，例如 Artificial Analysis（AA）子集。如果你的本地推理服务吞吐量足够，可以调大 `--n-concurrent` 参数来加快评测速度。

```bash
OPENAI_API_KEY=dummy harbor run \
   --jobs-dir jobs \
   --path ./tasks/aa-subset \
   --n-concurrent 16 \
   -k 1 \
   -a terminus-2 \
   -m openai/your-custom-model-name \
   --agent-kwarg api_base=http://localhost:8000/v1 \
   --agent-kwarg 'model_info={"max_input_tokens": 131072, "max_output_tokens": 131072, "input_cost_per_token": 0.0, "output_cost_per_token": 0.0}' \
   --agent-kwarg temperature=1.0 \
   --agent-kwarg top_p=0.9 \
   --agent-kwarg max_tokens=32000
```

这套配置让你无需依赖外部 API 服务商，就能借助 `terminus-2` Agent 对自己的模型开展全面测试。

## 3.4 参与贡献

TerminalBench 是一个由社区驱动的项目。如果你手头有能够难倒当前 AI Agent 的复杂终端任务，项目非常欢迎社区贡献。官方也提供了添加新任务的快速上手指南，涵盖 Dockerfile、参考解法与测试脚本的编写方式。


# 4. 理解推理循环与评测机制

要真正领会 TerminalBench 的设计，最好弄清楚执行 `harbor run` 命令之后底层究竟发生了什么：模型是如何与终端交互的，我们又如何判断它有没有完成任务？

## 4.1 推理循环（Agent 与环境的交互）

TerminalBench 并不是向 LLM 提一个问题、解析单个回答就结束了，而是驱动着一套持续、有状态的交互循环。Agent 封装层把 LLM 连接到终端的具体步骤如下：

1.  **环境初始化：** 针对每道任务，`harbor` 框架会启动一个隔离的 Docker 容器，里面包含任务所需的特定操作系统、文件和预装工具，并在容器内开启一个 `tmux`（终端复用器）会话。
2.  **Agent 桥接：** Agent（例如 `terminus-2`）作为独立 Python 进程运行在容器*外部*，并连接到运行在容器*内部*的 `tmux` 会话。
3.  **观察（终端到文本）：** Agent 抓取终端当前状态，直接采集 `tmux` 屏幕上当前可见的文本，以及最近的标准输出（stdout）和标准错误（stderr）。
4.  **构造提示词（文本到 LLM）：** Agent 把这段原始终端文本与总体的任务说明（提示词）组合起来，格式化为标准的对话消息，再通过 API 调用发送给待评测的 LLM。
5.  **生成动作（LLM 到文本）：** LLM 处理提示词并生成文本响应。Agent 会按照预设规则在响应中查找特定格式的内容（例如包裹在 `<command>` 或 `<keystroke>` XML 标签中的文本）。
6.  **执行（文本到终端）：** Agent 解析 LLM 的响应，提取出要执行的命令，并将其转换为真实的按键序列，通过连接发送到 `tmux` 会话中，相当于真的"敲下"命令并按回车。
7.  **迭代：** 重复第 3 到第 6 步。LLM 在屏幕上看到上一条命令的结果，决定下一步怎么做，循环往复，直到它认为任务已经完成（通常会输出特定的 `<submit>` 标记），或达到最大步数上限。

## 4.2 评测阶段（验证）

推理循环一结束（无论是 LLM 主动提交了最终结果，还是触及了最大步数或时间上限），评测阶段就会启动。

许多现代 LLM 基准的一大缺陷在于依赖 "LLM-as-a-judge"，也就是让另一个模型（如 GPT-4）去读输出并猜测对错。这种做法既主观又容易带有偏见。TerminalBench 完全避开了这条路，全面采用**确定性的程序化验证**。

评测框架评估 Agent 成果的具体流程如下：

1.  **冻结状态：** Agent 一旦发出完成信号，`harbor` 框架会立刻冻结 Docker 容器并断开 Agent 连接，确保 Agent 无法再做任何修改。
2.  **注入测试套件：** TerminalBench 的每道任务都配有隐藏的测试套件（通常是 `run-tests.sh` bash 脚本或 `test_outputs.py` Python 脚本）。框架会将该脚本注入已冻结的容器中。
3.  **执行测试：** 框架在 Agent 刚刚操作过的*同一个环境内部*运行测试脚本。这一点很关键，因为它允许测试脚本检验各种复杂的环境副作用，例如：
    *   **检查文件系统状态：** Agent 有没有创建指定文件？文件权限对不对？生成的 JSON 文件是否符合指定 schema？
    *   **检查网络与服务状态：** 如果任务是配置 Web 服务器，测试脚本会真的向 `localhost:8080` 发送 HTTP `curl` 请求，验证服务器是否返回了预期的 HTML。
    *   **检查计算结果：** 如果任务是训练机器学习模型，测试脚本会加载保存下来的模型权重，在隐藏测试集上跑一遍推理，确认它达到了最低准确率门槛。
4.  **二元打分：** 测试脚本严格输出二元结果：`Pass`（退出码 0）或 `Fail`（任意非零退出码），不设部分得分。
5.  **清理与记录：** 最后，框架记录得分，保存 Agent 完整操作轨迹（供后续排障或错误分析使用），并销毁 Docker 容器，确保下一道任务在干净的环境中开始。

## 4.3 一个具体例子："New Encrypt Command" 任务

下面通过一个实际案例，看看这套循环是如何运转的。

*   **任务：** Agent 被放在一个目录里，其中有一个明文文件（`secret.txt`）和一个自定义、无文档的二进制可执行文件 `my_encryptor`。目标是用指定密码加密这个文件。
*   **推理过程：**
    *   *第 1 步（观察）：* Agent 抓取空白终端屏幕，连同提示词"使用 `my_encryptor` 加密 `secret.txt`……"一起发给 LLM。
    *   *第 2 步（动作）：* LLM 决定先看看目录下有哪些文件，输出 `<command>ls -la</command>`。Agent 解析后往 `tmux` 中键入 `ls -la\n`。
    *   *第 3 步（观察）：* 终端打印出目录内容。Agent 抓取更新后的屏幕发回给 LLM。
    *   *第 4 步（动作）：* 看到这个二进制文件后，LLM 意识到自己不知道它的用法，于是输出 `<command>./my_encryptor --help</command>`，由 Agent 键入执行。
    *   *第 5 步（观察）：* 终端输出帮助菜单：`Usage: my_encryptor -in <file> -out <file> -pass <password>`。Agent 将这段文本发给 LLM。
    *   *第 6 步（动作）：* LLM 读完帮助菜单后拼出正确命令，输出 `<command>./my_encryptor -in secret.txt -out encrypted.bin -pass supersecret</command>`，由 Agent 执行。
    *   *第 7 步（动作）：* LLM 输出 `<submit>` 标记，通知 Agent 自己认为任务已经完成。Agent 终止循环。
*   **评测：** `harbor` 框架接管容器并运行验证脚本。脚本用已知的解密工具配合密码 `supersecret` 解密 `encrypted.bin`，再将结果与原始 `secret.txt` 逐字节比对。如果完全一致，任务判定为 **Pass**。

这个过程说明了 TerminalBench 为什么如此严格：它考查的不仅是知识储备，还包括 Agent 现场探索环境、即时查阅文档、执行命令以及在提交前自我验证的综合能力。


# 5. 总结与未来方向

## 5.1 TerminalBench 告诉了我们什么

TerminalBench 清楚地表明，虽然 LLM 很擅长生成文本和代码，但要在 Linux 终端这样动态、有状态的环境中作为自主 Agent 行动，完全是另一回事。前沿模型低于 65% 的成功率，正好暴露出"知道该跑*哪条*命令"与"完整跑通一条长周期工作流"之间的鸿沟。

## 5.2 未来路线图

TerminalBench 背后的团队制定了雄心勃勃的路线图，接下来预计会看到：
*   **更多细分领域的任务子集：** 覆盖 Web 开发、个人助理任务以及交互式环境（如 `vim` 或终端游戏）等方向。
*   **更广泛的基准集成：** 提供适配器，支持通过 TerminalBench 框架运行其他热门基准（如 SWE-Lancer 和 MLE-Bench）。
*   **持续提升难度：** 随着 Agent 能力进步，TerminalBench 预计还会引入更难的任务，持续推高 AI 在 CLI 中所能达到的上限。

TerminalBench 正逐渐成为衡量 Agent AI 的重要标尺，推动开发者构建真正能在日常工作环境中派上用场的实用系统，而不只是停留在纸面聪明。

# 6. 参考资料

1. **TerminalBench 官网：** [tbench.ai](https://www.tbench.ai/)
2. **TerminalBench GitHub 仓库：** [harbor-framework/terminal-bench](https://github.com/harbor-framework/terminal-bench)
3. **TerminalBench 2.0 论文（ICLR 2026）：** "Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces" [OpenReview](https://openreview.net/forum?id=a7Qa4CcHak)

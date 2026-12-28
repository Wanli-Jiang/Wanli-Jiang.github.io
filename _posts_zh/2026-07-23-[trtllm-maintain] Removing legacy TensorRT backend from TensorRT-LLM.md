---
title: "从 TensorRT-LLM 中移除旧版 TensorRT 后端：一次工程复盘"
date: 2026-07-23
categories: [LLM, engineering]
tags: [TensorRT-LLM, refactoring, maintenance, CUDA, C++]
description: 回顾如何通过一系列小规模、可评审且始终可编译的 Pull Request，从 TensorRT-LLM 中完整移除旧版 TensorRT 引擎后端。
---

在大约四周的时间里，我们通过一系列小规模、可独立评审的 Pull Request，从 TensorRT-LLM 中移除了旧版 **TensorRT 引擎后端**。

这项工作跨越四个阶段，共包含大约二十个 PR，在保持 PyTorch 和 AutoDeploy 执行路径行为不变的前提下，删除了约 **200,000 行代码**。

本文记录我们如何推进这种规模的代码删除工作：哪些做法行之有效，哪些地方出现了意料之外的问题，以及哪些经验可以推广到其他大规模重构、解耦和代码移除工作中。

---

## 为什么要移除它？

TensorRT-LLM 最初将 **TensorRT 引擎后端** 作为核心执行路径。用户需要先转换 checkpoint，再用 `trtllm-build` 构建 TensorRT 引擎，最后通过 `ModelRunner` 系列接口运行推理。

随着 **PyTorch 后端** 成为默认选项，**AutoDeploy** 也逐步成熟，旧版后端逐渐变成了纯粹的维护负担：

- **它不再是活跃开发路径。** 新模型支持、量化格式和并行策略都已转到 PyTorch 路径上落地。
- **它让构建和镜像始终很重。** 开发镜像必须携带完整的 TensorRT SDK，wheel 包需要链接 `libnvinfer`，C++ 代码树里到处都是 `nvinfer1::` 类型。
- **它容易让贡献者感到困惑。** 两套 executor、两套 decoder 接线方式、两套打包门禁，以及两套测试组合，让新加入的开发者很容易选错路径。

目标说起来很简单，执行起来却很困难：

> 彻底移除旧版后端（涵盖示例、文档、测试、Python、C++、打包配置和 CI 镜像），同时不破坏 PyTorch 或 AutoDeploy 的既有行为。

最关键的约束则更加严格：

> 每个 PR 都必须能够独立编译并独立合入。

我们不做“一步到位式”的大删除。一次性删掉 20 万行代码的 PR 根本无法评审，无法做 git bisect，合入风险也太高。

---

## 策略：由外向内，分四个阶段

我们采用由外向内的顺序逐步移除旧版后端：

```text
A. Outermost deletion
   examples / docs / tests / Triton C++ backend

B. Python backend
   gut in place, keep minimal wiring, then remove files

C. C++ tree
   remove nvinfer entirely; introduce owned DataType / Dims / ILogger

D. Trailing cleanup
   build flags / docker / Python relics / C++ relics
```

这个顺序由三条原则决定。

第一，**先删叶节点，再删根节点**。示例、文档和测试都是后端的调用方。先把这些调用方清理掉，后续移除后端本身时遗留的悬空引用就会少得多。

第二，**先删 Python，再删 C++**。一旦 Python 入口路径移除，大量 C++ 绑定和胶水代码就会变成死代码。这让 C++ 阶段的清理更干净，也更容易评审。

第三，**专门预留一个收尾清理阶段**。主体代码删除之后，往往还会剩下一长串零散遗留项：构建开关、Docker 安装步骤、lint 基线记录、重命名文件和测试残留。我们把这些内容统一隔离到 Phase D，并按评审人负责的范围进行拆分。

---

## 成果

| 阶段 | 范围 | PR |
| --- | --- | --- |
| A | 示例、文档、测试、Triton C++ 后端 | #15763, #15767, #15810, #15907 |
| B | Python 后端，就地掏空实现 | #16213 |
| C | 从 C++ 和打包门禁中移除 `nvinfer` | #16369 |
| D.1 | 构建开关与 Docker/镜像清理 | #16608 |
| D.2 | 残留测试、示例与 CI 配套脚本 | #16610 |
| D.3 | Python 遗留代码、文档与 lint 记录清理 | TRTLLM-14474 |
| D.4 | C++ 遗留代码与孤立模块 | TRTLLM-14475 |

中间两个阶段承担了绝大部分删除量：

- Phase B 从 Python 后端移除了约 **95,000 行代码**。
- Phase C 从 C++ 代码树移除了约 **79,000 行代码**。

每一个合入的阶段都守住了我们最看重的性质：

> 仓库在每一步都能正常编译，每一步都可以独立完成评审。

清理过程还暴露出一些此前被旧路径掩盖的真实 bug，包括一个 NVML 初始化依赖问题，以及一个开源（OSS）模式下的 CUTLASS 编译宏泄漏问题。

---

## 奏效的做法

### 小规模、始终可编译的 PR

我们不允许任何 PR 依赖后续清理才能编译通过。这保证了整个提交序列始终可以 bisect，也让评审风险保持在可控范围内。

即使是改动量最大的阶段，也只聚焦单一目标：

- Phase B 移除 Python 执行路径。
- Phase C 移除 C++ 的 `nvinfer` 依赖。

大型 diff 本身并不必然是坏事。只要边界清晰，且每一步合入后仓库依然保持通过状态，大 diff 同样是可评审的。

### 先就地掏空，再物理删除文件

对于 Python 后端，“就地掏空”比立刻删除所有文件更安全。

第一步先清空后端内部实现，同时保留最基本的接线结构，让外部 import 和相邻代码维持稳定。后续 PR 再把已经失效的死文件彻底删掉。

这样每个 diff 的语义都非常清楚：

```text
first: make the path unreachable / non-functional
then: remove consumers
then: remove dead files
then: remove packaging and CI residue
```

### 按评审范围拆分收尾清理

Phase D 最初看起来像是一个庞大的清理分支。我们把它拆成了四个文件集合互不重叠的 PR：

```text
infra / Docker / build flags
tests / examples / CI plumbing
Python / docs / lint bookkeeping
C++ orphaned files and modules
```

这种拆分方式比按目录拆分更有效。真正重要的问题不是“这个文件在哪个目录”，而是“谁能够安全地评审这些改动”。

### 用 Rebase 后的扫描保护长期分支

在我们推进删除工作的同时，`main` 分支一直在前进。上游随时可能引入新的依赖 TensorRT 类型的代码。

每次 rebase 之后，我们都会运行一套扫描脚本，检查是否重新引入了旧版符号或文件。这避免了“上游把我们正在删除的东西又加了回来”的情况一路流入 CI。

---

## 技术教训

### 1. 删除一条导入链可能会去掉起关键作用的副作用

Phase B 移除 Python 后端之后，一批 NVFP4 模型在 CI 中开始出现显存溢出（OOM）。最初大家以为这与本次改动无关。

实际上有关。

在 `main` 分支上，`import tensorrt_llm` 会通过某个 profiler 导入链深处的模块级上下文，间接完成 NVML 初始化。删掉这条导入链后，NVML 处于未初始化状态。随后多节点内存层中一处未做保护的 NVML 查询失败，导致 NVLink 通信探测失败，MoE 通信工厂于是静默回退到一条更差的路径，最终要么直接强制退出，要么在每个 rank 上额外消耗大量显存。

该分支并未直接修改 MoE 通信代码，它只是移除了一条此前意外承担了进程初始化职责的导入链。

我们通过以下三项证据确认了根因：

- 在同一节点上对比 NVML 已初始化与未初始化状态的 A/B 测试；
- `nvmlInit` 的调用栈追踪；
- 修复后的重跑结果，确认所有 rank 都选择了正确的通信后端。

教训是：

> 删除一条导入链之前，不能只看它导出了什么，还要排查它在导入时初始化了什么。

常见例子包括：

```text
NVML init
RTLD_GLOBAL loads
library preloads
process-level singletons
global allocator setup
plugin registration
```

### 2. 被删除的 C++ 目标可能携带起关键作用的 PUBLIC 属性

在 C++ 阶段，同一个问题以两种不同形式出现了两次。

第一次完整构建 `google-tests` 时，多个测试二进制文件链接失败。此前的构建只编译了 wheel 目标，因此没有暴露这个问题。

原因在于，一个被删除的 plugin 目标此前导出了 PUBLIC 头文件目录和链接库，其他目标一直在隐式依赖这些属性。有一个测试通过该 plugin 间接拿到了量化相关头文件；另一个测试需要某个共享库依赖，却从未显式声明。

第二个问题涉及编译宏定义。主干 CI 之所以一直通过，是因为测试链接了该 plugin，而该 plugin 将 PUBLIC 编译宏泄漏给了这些测试。移除 plugin 后泄漏消失，导致一段与 OSS 模式不兼容的内部代码分支被激活，进而破坏了一个公共测试 fixture。

教训是：

> 删除一个 C++ 目标后，要将其 PUBLIC 头文件目录、链接依赖和编译宏显式重新挂接到真正的消费方。

此外：

> 务必构建完整的测试套件，不要只构建 wheel 目标。

公共测试 fixture 中的一处编译错误，就足以让所有依赖它的 C++ 测试全部挂掉。

### 3. 类型与命名空间迁移可能引入静默的命名歧义

从 C++ 中移除 `nvinfer1` 时，我们需要引入自有的 `DataType`，并保持枚举值一致以兼容序列化格式。

有一个测试同时引入了两个命名空间，并使用了未加限定的 `DataType`。迁移之后，这个名称产生了歧义。

这里有一个隐蔽的坑：像下面这样在同一作用域添加类型别名，未必能消除由 `using namespace` 指令引发的歧义：

```cpp
using DataType = tensorrt_llm::DataType;
```

当前作用域内的声明并不会自动遮蔽通过 using 指令引入的所有同名符号，新增的别名反而可能变成另一个候选匹配项。

更稳妥的修法是收窄引入范围，或者直接使用完全限定名：

```cpp
tensorrt_llm::DataType dtype = ...;
```

### 4. 打包常常依赖意外形成的加载期桥接

有两个动态加载的封装库并没有直接声明对核心库的依赖边，却需要在进程全局范围内解析核心库的符号。旧代码之所以能跑通，是因为另一条路径用 `RTLD_GLOBAL` 加载了某个库。

移除旧路径之后，这座意外存在的桥接也随之消失。

临时修法是显式重新加载，彻底的修法则是在 C++ 层做到自给自足，把依赖关系直接声明清楚。

教训是：

> 移除预加载或动态链接路径时，要查清它无意间提供的符号桥接，并验证真实的运行时行为，而不能只测 `import` 是否成功。

---

## 流程教训

### 做 Git 历史改写时先固定 SHA

长期分支需要反复 rebase 到不断演进的目标分支上。如果直接针对移动中的 `origin/main` 执行 rebase 或 soft reset，很容易把旧代码树错误地挂到新的父提交上，从而无意间回滚掉无关的上游提交。

操作规范如下：

```text
pin the base by SHA
perform the history operation
verify the parent afterward
interdiff old and new heads against main's own range
```

只检查最终的文件树是不够的，父提交同样关键。

### 从权威上游源解决生成式配置的冲突

像 lint 基线和配置清单这类自动生成的文件，如果在不同版本的工具下本地重新生成，很容易发生漂移。

遇到冲突时，应基于上游权威副本进行确定性重建：

```text
drop entries whose files no longer exist
carry forward renames
avoid wholesale local regeneration unless required
```

### 按评审人拆分，而不是按目录拆分

最有效的清理拆分方式是基于代码归属来划分：

```text
infra reviewer
test/CI reviewer
Python/docs reviewer
C++ reviewer
```

按评审人的专长来划定 PR 边界，比按目录拆分更能有效缩短评审等待时间。

### 把环境中的脆弱环节记录下来

持续时间较长的重构会不断积累环境相关的踩坑经验：

```text
hook bootstrap steps
fetch quirks
dependency-version clashes
must-run setup commands before rerun
CI retry caveats
```

如果这些经验只停留在聊天记录或个人记忆里，就会被一遍遍重复踩坑。把它们记在项目文档里。

### 自动化检测旧代码的重新引入

任何移除某一类代码的长期 PR，都应该配套一份在每次 rebase 后自动运行的扫描脚本。

在这个项目中，扫描脚本拦截了上游重新引入的以下内容：

```text
nvinfer references
legacy backend imports
deleted build flags
removed packaging gates
stale tests and examples
```

---

## 可复用的执行清单

1. 由外向内划分阶段：先调用方，再组件，再基础层，最后收尾清理。
2. 确保每个 PR 都能独立编译、聚焦单一目标且可 bisect。
3. 按评审人负责范围拆分清理任务，而不仅仅按目录拆分。
4. 删除 import 之前，先审计整条导入链的副作用。
5. 删除 C++ 目标之后，重建完整的测试套件。
6. 将 PUBLIC 头文件目录、链接库和编译宏显式重新挂接到真正的消费方。
7. 准备一套 rebase 后运行的扫描脚本，拦截上游重新引入的旧代码。
8. 做 Git 历史改写时先固定基线 SHA，并在操作完成后核对父提交。
9. 解决自动生成配置的冲突时，以上游权威副本为基准。
10. 在项目日志中记录环境中的脆弱环节与前置步骤。

---

## 总结

通过四个阶段、大约二十个始终可编译的小规模 PR，我们在保留 PyTorch 和 AutoDeploy 两条路径的前提下，从 TensorRT-LLM 中移除了约 **200,000 行**旧版 TensorRT 后端代码。

最深刻的技术教训在于，大规模代码删除删掉的从来不只是孤立的符号，还会一并移除导入链、传递依赖、链接器行为、编译宏定义、运行时副作用以及意外形成的动态加载桥接。

最深刻的流程教训在于，长期存在的删除分支必须针对不断演进的 `main` 建立主动防御机制：基于固定 SHA 的历史操作、rebase 后的 interdiff 核对，以及针对旧代码回流的自动化扫描。

最终的状态清晰得多：PyTorch 和 AutoDeploy 成为活跃的执行路径，开发镜像不再需要为旧版后端打包 TensorRT SDK，C++ 代码树也不再将 `nvinfer` 作为结构性依赖。

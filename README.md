# Wanli Jiang's Technical Blog

Source repository for **[wanli-jiang.github.io](https://wanli-jiang.github.io/)**, a bilingual (English / Chinese) technical blog covering LLM inference systems, GPU kernel optimization, coding agent engineering, and evaluation benchmarks.

- **English**: <https://wanli-jiang.github.io/> ([About](https://wanli-jiang.github.io/about/) | [Archives](https://wanli-jiang.github.io/archives/) | [Categories](https://wanli-jiang.github.io/categories/) | [Tags](https://wanli-jiang.github.io/tags/))
- **中文**: <https://wanli-jiang.github.io/zh/> ([关于](https://wanli-jiang.github.io/zh/about/) | [归档](https://wanli-jiang.github.io/zh/archives/) | [分类](https://wanli-jiang.github.io/zh/categories/) | [标签](https://wanli-jiang.github.io/zh/tags/))
- **Links**: [GitHub](https://github.com/Wanli-Jiang) | [X (@william__wj)](https://x.com/william__wj)

Every published post is available in both English and Chinese. Use the `EN / 中文` switcher in the top bar, sidebar, or post header to switch languages while keeping your current reading section.

---

## Reading Guide (All Published Posts)

### LLM Inference & GPU Kernels

| Date | Topic | English | 中文 |
| :--- | :--- | :--- | :--- |
| 2026-12-28 | Single-GPU P/D Multiplexing (MPS & Green Context) | [Splitting Prefill and Decode on One GPU: CUDA MPS, Green Context, and SGLang PD-Multiplexing Explained](https://wanli-jiang.github.io/posts/LLM-optimization-Single-GPU-Prefill-Decode-Multiplexing-with-CUDA-MPS-and-Green-Context/) | [同一张 GPU 上拆分 Prefill 和 Decode：CUDA MPS、Green Context 与 SGLang PD-Multiplexing 详解](https://wanli-jiang.github.io/zh/posts/LLM-optimization-Single-GPU-Prefill-Decode-Multiplexing-with-CUDA-MPS-and-Green-Context/) |
| 2026-11-03 | Programmatic Dependent Launch (PDL) | [PDL Explained: Overlapping Adjacent GPU Kernels](https://wanli-jiang.github.io/posts/LLM-optimization-Programmatic-Dependent-Launch-(PDL)-for-LLM-inference/) | [PDL 详解：让相邻 GPU kernel 首尾重叠](https://wanli-jiang.github.io/zh/posts/LLM-optimization-Programmatic-Dependent-Launch-(PDL)-for-LLM-inference/) |
| 2026-11-02 | Framework Autotuning | [Autotune Design Guide for LLM Inference Frameworks](https://wanli-jiang.github.io/posts/LLM-optimization-Autotune-design-guide-for-LLM-inference-frameworks/) | [LLM 推理框架的 Autotune 设计指南](https://wanli-jiang.github.io/zh/posts/LLM-optimization-Autotune-design-guide-for-LLM-inference-frameworks/) |
| 2026-07-06 | CUDA Graph Modes | [Piecewise CUDA Graph and Breakable CUDA Graph for LLM Inference](https://wanli-jiang.github.io/posts/LLM-optimization-Piecewise-CUDA-Graph-and-Breakable-CUDA-Graph-for-LLM-Inference/) | [LLM 推理中的 Piecewise CUDA Graph 与 Breakable CUDA Graph](https://wanli-jiang.github.io/zh/posts/LLM-optimization-Piecewise-CUDA-Graph-and-Breakable-CUDA-Graph-for-LLM-Inference/) |
| 2026-06-23 | NVLS & Multi-GPU Debugging | [When NVLS Is "Supported" on H100, Why Does AllReduce Take Another Path?](https://wanli-jiang.github.io/posts/LLM-optimization-NVLS-supported-on-H100-why-AllReduce-takes-another-path/) | [H100 上显示"支持" NVLS，为什么 AllReduce 却走了另一条路径？](https://wanli-jiang.github.io/zh/posts/LLM-optimization-NVLS-supported-on-H100-why-AllReduce-takes-another-path/) |
| 2026-04-03 | Collective Fusion | [Deep Dive: AllReduce and AllReduce Fusion in TensorRT-LLM](https://wanli-jiang.github.io/posts/LLM-optimization-Allreduce-and-rms_norm-kernel-fusion/) | [TensorRT-LLM 中的 AllReduce 与 AllReduce 融合详解](https://wanli-jiang.github.io/zh/posts/LLM-optimization-Allreduce-and-rms_norm-kernel-fusion/) |
| 2026-03-16 | Model Optimization | [Optimizing Nemotron v3 Super in TensorRT-LLM](https://wanli-jiang.github.io/posts/LLM-optimization-Optimize-Nemotron-v3-Super-in-TRTLLM/) | [在 TensorRT-LLM 中优化 Nemotron v3 Super](https://wanli-jiang.github.io/zh/posts/LLM-optimization-Optimize-Nemotron-v3-Super-in-TRTLLM/) |

### Coding Agents & Software Engineering

| Date | Topic | English | 中文 |
| :--- | :--- | :--- | :--- |
| 2026-12-02 | Agent Harness Design | [MV2 Agent Flow Design Breakdown: Onboarding Models to TensorRT-LLM with Coding Agents](https://wanli-jiang.github.io/posts/AI-agent-MV2-agent-flow-design-of-a-harness-that-onboards-models-to-TensorRT-LLM/) | [MV2 agent flow 设计拆解：让 Coding Agent 把模型接入 TensorRT-LLM](https://wanli-jiang.github.io/zh/posts/AI-agent-MV2-agent-flow-design-of-a-harness-that-onboards-models-to-TensorRT-LLM/) |
| 2026-08-18 | Software Engineering | [After Cheap Generation: AI Agents and Regenerative Software Engineering](https://wanli-jiang.github.io/posts/AI-agent-Cheap-generation-and-regenerative-software-engineering/) | [廉价生成之后：AI Agent 与再生式软件工程](https://wanli-jiang.github.io/zh/posts/AI-agent-Cheap-generation-and-regenerative-software-engineering/) |
| 2026-07-23 | Large-Scale Refactoring | [Removing the Legacy TensorRT Backend from TensorRT-LLM: A Retrospective](https://wanli-jiang.github.io/posts/trtllm-maintain-Removing-legacy-TensorRT-backend-from-TensorRT-LLM/) | [从 TensorRT-LLM 中移除旧版 TensorRT 后端：一次工程复盘](https://wanli-jiang.github.io/zh/posts/trtllm-maintain-Removing-legacy-TensorRT-backend-from-TensorRT-LLM/) |
| 2026-04-20 | Agent Skills Survey | [Patch 1: Useful skills exploration for LLM infra frameworks](https://wanli-jiang.github.io/posts/tooling-Patch-1-Useful-skills-exploration-for-LLM-infra-frameworks/) | [Patch 1：LLM 基础设施框架实用 Skills 调研](https://wanli-jiang.github.io/zh/posts/tooling-Patch-1-Useful-skills-exploration-for-LLM-infra-frameworks/) |

### Benchmarks & Evaluation

| Date | Topic | English | 中文 |
| :--- | :--- | :--- | :--- |
| 2026-06-01 | Knowledge Work Eval | [GDPval Bench introduction](https://wanli-jiang.github.io/posts/LLM-bench-GDPval-Bench-introduction/) | [GDPval 基准测试介绍](https://wanli-jiang.github.io/zh/posts/LLM-bench-GDPval-Bench-introduction/) |
| 2026-03-11 | Terminal Agent Eval | [TerminalBench introduction](https://wanli-jiang.github.io/posts/LLM-bench-TerminalBench-introduction/) | [TerminalBench 简介](https://wanli-jiang.github.io/zh/posts/LLM-bench-TerminalBench-introduction/) |
| 2026-03-10 | Instruction Following Eval | [IFBench introduction](https://wanli-jiang.github.io/posts/LLM-bench-IFBench-introduction/) | [IFBench 介绍](https://wanli-jiang.github.io/zh/posts/LLM-bench-IFBench-introduction/) |

### Misc

| Date | Topic | English | 中文 |
| :--- | :--- | :--- | :--- |
| 2026-03-10 | Blog Setup | [How to setup my blog?](https://wanli-jiang.github.io/posts/how-to-setup-blog/) | [如何搭建个人博客？](https://wanli-jiang.github.io/zh/posts/how-to-setup-blog/) |

---

## Repository Structure & Authoring Guide

```text
.
├── _posts/                 # English posts -> /posts/<slug>/
├── _posts_zh/              # Chinese posts -> /zh/posts/<slug>/ (paired by identical filename)
├── _tabs/                  # English top-level pages (About, Archives, Categories, Tags)
├── zh/                     # Chinese About page, Chinese search index, and Chinese Atom feed
├── _plugins/bilingual.rb   # Pairs EN/ZH posts, generates /zh/ home, pagination, archives, categories, tags
├── _includes/ & _layouts/  # Bilingual navigation, hreflang tags, section-sync switcher, GoatCounter views
├── _data/locales/          # Site labels and MITNC-1.1 license notices (en.yml, zh-CN.yml)
├── assets/img/favicons/    # Custom WJ icon set
└── _config.yml             # Jekyll, analytics, and collection settings
```

### Adding a New Bilingual Post

1. Write the English post in `_posts/YYYY-MM-DD-your-slug.md`.
2. Write the Chinese post in `_posts_zh/YYYY-MM-DD-your-slug.md` using the **exact same filename**.
3. Keep shared front matter fields (`date`, `categories`, and optional `mermaid: true` or `math: true`) consistent across both files. Do not set `lang:` or `permalink:` manually; `_config.yml` and `_plugins/bilingual.rb` assign them and wire up the bidirectional switcher, `hreflang` tags, and combined GoatCounter view count automatically.
4. Push to `main`. GitHub Actions (`.github/workflows/pages-deploy.yml`) builds with `JEKYLL_ENV=production`, runs `htmlproofer` link checks, and deploys to GitHub Pages.

### Local Build & Verification

Using Ruby 3.3 locally (or via Docker):

```bash
bundle install
JEKYLL_ENV=production bundle exec jekyll build -d _site
bundle exec htmlproofer _site --disable-external \
  --ignore-urls "/^http:\/\/127.0.0.1/,/^http:\/\/0.0.0.0/,/^http:\/\/localhost/"
```

---

## License

All blog posts, translations, and original site customizations by Wanli Jiang are licensed under the **MIT + No Capture License (MITNC-1.1)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See [`LICENSE`](LICENSE) for the full text.

Upstream [Chirpy Starter](https://github.com/cotes2020/chirpy-starter) template files remain under their original MIT License (`Copyright (c) 2021 Cotes Chung`). See [`LICENSE.chirpy-starter`](LICENSE.chirpy-starter).

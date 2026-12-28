---
title: 如何搭建个人博客？
date: 2026-03-10
categories: [misc, misc_notes]
tags: [misc]
---

# 目标

在 github.io 上搭建个人博客，用来分享深度学习、大语言模型以及 AI 基础设施优化方面的个人经验。

# 博客搭建步骤

搭建这个博客时，我使用了 [Chirpy Jekyll 主题](https://chirpy.cotes.page/posts/getting-started/)，并参考了 [Jekyll macOS 安装指南](https://jekyllrb.com/docs/installation/macos/)。下面按步骤记录整个搭建过程。

## 1. 在 macOS 上安装 Ruby 和 Jekyll

macOS 自带系统版 Ruby，但不建议直接用于开发。我改用 Homebrew 和 `chruby` 来管理独立的 Ruby 环境。

首先安装 Homebrew（如果尚未安装）：
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

安装 `chruby` 和 `ruby-install`：
```bash
brew install chruby ruby-install
```

安装最新的 Ruby 稳定版（例如 3.4.1）：
```bash
ruby-install ruby 3.4.1
```

配置 Shell（例如 `~/.zshrc`），使其自动启用 `chruby`：
```bash
echo "source $(brew --prefix)/opt/chruby/share/chruby/chruby.sh" >> ~/.zshrc
echo "source $(brew --prefix)/opt/chruby/share/chruby/auto.sh" >> ~/.zshrc
echo "chruby ruby-3.4.1" >> ~/.zshrc
```

重启终端并安装 Jekyll：
```bash
gem install jekyll
```

## 2. 创建站点仓库

我使用了 Chirpy Starter 模板，这样可以简化后续升级，也能隔离不需要的文件：
1. 在 GitHub 上打开 Chirpy Starter 仓库页面。
2. 点击 **Use this template** -> **Create a new repository**。
3. 将仓库命名为 `<username>.github.io`（将 `<username>` 替换为你的 GitHub 用户名）。

## 3. 配置本地环境

将新建的仓库克隆到本地：
```bash
git clone https://github.com/<username>/<username>.github.io.git
cd <username>.github.io
```

安装 Ruby 依赖：
```bash
bundle
```

## 4. 启动本地服务器

为了在本地预览站点，运行 Jekyll 服务器。我这里使用 4001 端口：
```bash
bundle exec jekyll serve --port 4001
```
启动后可通过 `http://127.0.0.1:4001` 访问站点。

## 5. 通过 GitHub Actions 部署

在部署之前，有几个重要前提需要检查：
* **仓库可见性：** 如果你使用的是 GitHub Free 计划，请确保站点仓库已设为 **Public**。
* **平台锁定：** 如果你把 `Gemfile.lock` 提交到了仓库，且本地环境不是 Linux（例如使用的是 macOS），必须更新锁文件的平台列表，GitHub Actions 才能正常构建：
  ```bash
  bundle lock --add-platform x86_64-linux
  ```
* **配置文件：** 检查 `_config.yml` 文件，确认 `url` 配置正确。如果没有使用自定义域名，而是部署为项目站点，记得将 `baseurl` 设为以斜杠开头的项目名称（例如 `/project-name`）。

将站点部署到 GitHub Pages 的步骤如下：
1. 进入 GitHub 仓库的 **Settings** 页面。
2. 在左侧导航栏中点击 **Pages**。
3. 在 **Build and deployment** 区域下，从下拉菜单中选择 **GitHub Actions** 作为构建来源。
4. 向 GitHub 推送任意提交，即可触发 *Build and Deploy* 工作流。
5. 在仓库的 **Actions** 标签页中可以看到工作流正在运行。构建成功后，站点即正式上线，可以直接访问页面给出的 URL。

## 6. 待办事项
补充更多博客配置和主题定制的实用技巧。

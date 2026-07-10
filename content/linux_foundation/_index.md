---
title: "Linux & CS Foundation"
date: 2026-07-10
weight: 4
description: "Linux、操作系统、网络、Git、TypeScript/Electron 与工程基础"
---

这个栏目合并 Linux 基础和通用 CS 工程底座。对 AI 平台和云原生工程来说，Linux、网络、进程、文件系统、Git 和桌面端进程模型都是后续学习 Kubernetes、Go 控制器和 Electron 应用的前置能力。

## 推荐学习路线

<div class="learning-path">
  <div><strong>1. Linux 日常操作</strong><span>文件、进程、网络、磁盘、日志、权限、systemd、常用排障命令。</span></div>
  <div><strong>2. 操作系统与网络</strong><span>进程调度、虚拟内存、IPC、Socket、路由、防火墙、cgroups、namespace。</span></div>
  <div><strong>3. Git 与工程协作</strong><span>忽略文件、分支、提交、rebase、冲突处理、远程同步。</span></div>
  <div><strong>4. TypeScript / Electron</strong><span>类型系统、主进程/渲染进程、IPC、安全边界和本地应用工程。</span></div>
</div>

## 当前入口

- [50 个常用 Linux 命令](/linux_foundation/linux-commands/)
- [Linux Common](/linux_foundation/linux-common/)
- [Git Crash Course](/learn_cs/git-crash-course/)
- [TypeScript 基础](/learn_cs/react-electron/ts-foundation/)
- [Electron IPC 基础](/learn_cs/react-electron/ipc/)

## 需要补强

1. 把 Linux 命令按排障场景重排：CPU、内存、磁盘、网络、容器、系统服务。
2. 把 IPC 内容和 Electron IPC 做一次对照：OS IPC 是机制，Electron IPC 是应用边界。
3. 增加 namespace / cgroup / overlayfs 与容器运行时的连接。
4. 增加一篇“从一次线上排障看 Linux 命令组合”的实战笔记。

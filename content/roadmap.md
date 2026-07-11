---
title: "完整学习路线与建设状态"
description: "课程依赖、项目映射、内容状态和后续建设顺序"
weight: 2
---

这份路线图同时服务两类读者：第一次系统学习的人按阶段向前推进；已有经验的人可以从项目专题进入，再反查缺失的基础。

## 总体依赖

```text
01 计算机系统基础
   └─ 组成原理 / 汇编 / OS / 网络 / Linux（目录已保留，正文扩展中）
      ↓
02 编程语言与算法
   └─ Go / 并发 / 数据结构 / 复杂度
      ↓
03 分布式系统与 Kubernetes
   └─ 状态 / 一致性 / LIST-WATCH / Informer / go-listwatch
      ↓
04 深度学习与 Transformer
   └─ 张量 / 概率 / Attention / 训练 / 推理
      ↓
05 大模型分布式训练
   └─ DDP / FSDP / TP / PP / 3D Parallel
      ↓
06 强化学习与 LLM 后训练
   └─ Bellman / PG / DPO / PPO / GRPO / OPSD
      ↓
07 AI 系统工程实践
   └─ 控制面 / 运行时 / GPU / 存储 / 可观测
```

## 阶段、项目与深度问题

| 阶段 | 主要项目载体 | 要回答的深度问题 | 当前状态 |
|---|---|---|---|
| 系统基础 | foundations 占位 + Linux 笔记 | 程序为什么会慢、会阻塞、会 OOM、会失联 | 目录已保留，正文待扩展 |
| 编程与算法 | Go 小实验、go-listwatch | 并发 worker 如何正确退出，状态如何高效表示 | 有旧笔记，缺实验闭环 |
| 分布式与 K8s | kubernetes/ + go-listwatch | 事件怎样可靠进入控制循环 | list-watch 已与 K8s 合并 |
| 深度学习 | MiniMind、transformer、math | token 如何经过 Transformer 变成 loss | 已有长文，入口已串线 |
| 分布式训练 | MiniMind parallelism / FSDP | 每种并行到底切什么、通信什么 | 已有并行总览与边界说明 |
| 强化学习 | RLPPT、algorithms、OPSD | 数学目标如何变成张量与蒸馏更新 | 经典 RL + 算法 + OPSD 已挂线 |
| AI 系统 | 平台与推理框架 | 控制面和数据面如何组合 | 后续重点专题 |

## 本轮已完成（A）

1. 七阶段入口阅读顺序与交叉链接
2. list-watch 与 Kubernetes 专题合并（含 aliases）
3. MiniMind docs 精选算法迁入 `/ai-systems/rl/algorithms/`
4. OPSD 精选笔记迁入 `/ai-systems/opsd/`
5. 组成原理 / 汇编 / OS / 网络目录占位
6. 侧栏主线专题与阅读排版优化

## 后续扩展（B）

1. 按完整教程模板重写长文闭环
2. 补齐组成原理与汇编正文
3. 迁入更多 minimind/docs 与 OPSD reading-log（按需精选）
4. 为每篇补齐可运行实验与验收问题

## 文章完成标准

一篇标记为「完整教程」的内容需要同时具备：

- 前置知识和学习目标
- 系统边界与核心概念
- 数学、协议或状态机
- 关键源码路径和调用链
- 可运行实验与观察指标
- 常见错误和排查方法
- 本章总结与验收问题

只完成部分内容时，应标记为「学习笔记」「深度解析」或「建设中」。

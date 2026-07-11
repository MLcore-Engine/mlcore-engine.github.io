---
title: "完整学习路线与建设状态"
description: "课程依赖、项目映射、内容状态和后续建设顺序"
weight: 2
---

这份路线图同时服务两类读者：第一次系统学习的人按阶段向前推进；已有经验的人可以从项目专题进入，再反查缺失的基础。

## 总体依赖

```text
01 计算机系统基础
   └─ 进程 / 内存 / 文件 / 网络 / 容器
      ↓
02 编程语言与算法
   └─ Go / 并发 / 数据结构 / 复杂度
      ↓
03 分布式系统与 Kubernetes
   └─ 状态 / 一致性 / LIST-WATCH / Controller
      ↓
04 深度学习与 Transformer
   └─ 张量 / 概率 / Attention / 训练 / 推理
      ↓
05 大模型分布式训练
   └─ DDP / FSDP / TP / PP / 3D Parallel
      ↓
06 强化学习与 LLM 后训练
   └─ Bellman / PG / PPO / GRPO / Rollout
      ↓
07 AI 系统工程实践
   └─ 控制面 / 运行时 / GPU / 存储 / 可观测
```

## 阶段、项目与深度问题

| 阶段 | 主要项目载体 | 要回答的深度问题 | 当前状态 |
|---|---|---|---|
| 系统基础 | Linux 环境、容器、网络实验 | 程序为什么会慢、会阻塞、会 OOM、会失联 | 基础笔记待重写 |
| 编程与算法 | Go 小实验、go-listwatch | 并发 worker 如何正确退出，状态如何高效表示 | 有旧笔记，缺实验闭环 |
| 分布式与 K8s | go-listwatch、RBG、Operator | 事件怎样可靠进入控制循环，缓存为何不会天然一致 | 有项目解析，继续深化源码 |
| 深度学习 | MiniMind | token 如何经过 Transformer 变成 loss 和新 token | 已有长文，需拆成课程单元 |
| 分布式训练 | MiniMind、ministeptron-edu、Steptron | 每种并行到底切什么、通信什么、节省什么 | 已有并行总览，需补可运行实验 |
| 强化学习 | RLPPT、MiniMind、RL-frame、Slime、VERL | 数学目标如何变成 rollout 和 trainer 的张量数据流 | 经典 RL 完整，系统篇待建设 |
| AI 系统 | AI 平台、推理框架、LeetCUDA | 控制面和数据面如何组合并保持可用与高效 | 后续重点专题 |

## 内容建设顺序

### P0：先把主干做完整

1. MiniMind 模型前向：Embedding → Attention → MLP → logits → loss
2. MiniMind 单卡训练：dataset、mask、optimizer、checkpoint
3. DDP/FSDP/TP/PP：每种策略各一篇“原理 + 代码 + 实验”
4. LIST/WATCH：raw watch → Reflector → Informer → workqueue → reconcile
5. 经典 RL 到 PPO/GRPO 的概念桥梁

### P1：用真实项目建立深度

1. RL-frame：operator/control-plane 与 runtime/data-plane 边界
2. Slime/VERL：rollout、trainer、reward、weight sync 对比
3. Kubernetes AI workload：CRD、调度、存储、身份与故障恢复
4. 推理系统：KV Cache、continuous batching、router 与弹性
5. CUDA：从矩阵乘法到模型算子性能

### P2：补齐计算机基础

旧 Linux、Go 和算法笔记不会原样堆在目录里，而会围绕后续系统问题重写。例如：用 Informer worker 讲 goroutine 生命周期，用模型 OOM 讲虚拟内存与 GPU 显存，用 collective hang 讲网络和进程组。

## 文章完成标准

一篇标记为“完整教程”的内容需要同时具备：

- 前置知识和学习目标
- 系统边界与核心概念
- 数学、协议或状态机
- 关键源码路径和调用链
- 可运行实验与观察指标
- 常见错误和排查方法
- 本章总结与验收问题

只完成部分内容时，应标记为“学习笔记”“深度解析”或“建设中”，不让目录给出错误的完成感。

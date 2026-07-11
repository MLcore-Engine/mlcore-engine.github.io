---
title: "05 · 大模型分布式训练"
shortTitle: "分布式训练"
description: "理解 DP、FSDP、TP、PP 及其通信与显存权衡"
weight: 50
stage: 5
status: "重点建设"
---

## 这一阶段解决什么

当模型或训练状态放不进一张 GPU 时，需要明确「切什么、复制什么、通信什么」。本阶段从 MiniMind 的真实张量形状出发，再进入 FSDP、TP、PP 和 3D 并行。

## 实现边界（必读）

- MiniMind 主仓当前真实落地：单机训练与 **DDP**
- TP / PP / EP / FSDP 文章：基于真实模型形状的**教学扩展与设计讲解**，不代表主仓已全部实现
- 可运行教学实验以 `ministeptron-edu` 等工程为补充；文章会区分「当前实现 / 教学实验 / 架构设计」

## 推荐阅读顺序

1. [MiniMind 总览](/ai-systems/minimind/) — 先建立单卡前向心智模型
2. [DP、TP、PP、EP 并行策略](/ai-systems/minimind/parallelism/) — 四种切分各自切什么
3. [FSDP、ZeRO 与 3D 并行](/ai-systems/minimind/fsdp-and-3d-parallel/) — 显存切分与组合并行

建议心智顺序：**DP → FSDP/ZeRO → TP → PP → DP×TP×PP**。

## 学习单元

1. rank、world size、process group、NCCL collective
2. DP/DDP：复制模型，切 batch，同步梯度
3. ZeRO/FSDP：切参数、梯度与优化器状态
4. TP：切单层矩阵和 attention heads
5. PP：切层、micro-batch、schedule 与 bubble
6. DeviceMesh 与 DP × TP × PP 组合
7. checkpoint、容错、性能与拓扑

## 阶段验收

给定模型规模、GPU 数量和显存上限，能选择并行组合并估算主要模型状态与通信；能解释一次前向/反向中各通信组发生了什么。

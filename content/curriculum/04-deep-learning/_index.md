---
title: "04 · 深度学习与 Transformer"
shortTitle: "深度学习"
description: "从张量和概率到 Decoder-only Transformer 的训练与推理"
weight: 40
stage: 4
status: "重点建设"
---

## 这一阶段解决什么

从矩阵运算、概率分布和梯度下降开始，构造一个可以训练、可以自回归生成的 Transformer，并把每一步映射到 MiniMind 源码。读完本阶段后，直接进入 [06 强化学习](/curriculum/06-reinforcement-learning/)，把 policy / value / advantage 接到 LLM token 级训练。

## 推荐阅读顺序

1. [数学基础：信息量、熵、KL](/math_foundation/) — 为交叉熵与 DPO/KL 打底
2. [Transformer 基础](/transformer/) — 线性层、采样、量化、熵
3. [MiniMind：模型与训练闭环](/ai-systems/minimind/) — Embedding → Attention → loss → 推理
4. （可选）[算法中的动态规划](/algorithm/dynamic-programmnig/) — 与后续 RL 值迭代对照

## 学习单元

1. 张量、线性层、计算图与反向传播
2. 概率、极大似然、交叉熵、KL 散度
3. Embedding、Attention、MLP、RMSNorm、残差连接
4. RoPE、causal mask、GQA 与 MoE
5. 自回归生成、采样、KV Cache 与量化
6. tokenizer、dataset、loss 与 optimizer

## 深度项目

- [Transformer 与推理](/transformer/)
- [MiniMind：小模型读懂完整训练链路](/ai-systems/minimind/)
- [机器学习数学](/math_foundation/)

## 下一阶段

- [05 大模型分布式训练](/curriculum/05-distributed-training/) — DP / FSDP / TP / PP
- [06 强化学习与 LLM 后训练](/curriculum/06-reinforcement-learning/) — 经典 RL → PPO/GRPO → OPSD

## 阶段验收

能从 `input_ids` 跟踪到 logits 和 cross-entropy loss；能手算 Attention 张量形状，并解释 KV Cache 为什么只服务增量推理。

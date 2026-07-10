---
title: "ML Math"
date: 2026-07-10
weight: 20
description: "信息论、概率、似然、交叉熵、KL 与偏好优化的数学基础"
---

数学基础并入 AI Systems 主线。这里保留具体笔记入口，重点服务 LLM 训练和后训练：为什么 cross entropy 能训练 next-token prediction，为什么 KL 能约束策略偏移，为什么 DPO 可以从偏好对直接优化策略。

## 当前入口

1. [信息量：从概率到信息量](/math_foundation/information/)
2. [似然函数、交叉熵与极大似然估计](/math_foundation/likelihood_entropy/)
3. [KL 散度与 DPO 算法](/math_foundation/kl_dpo/)

## 后续补强

- 概率分布、期望、方差、协方差与采样估计。
- Softmax、logsumexp、cross entropy 的数值稳定实现。
- DPO / PPO / GRPO 中 KL、reward、advantage 的统一视角。

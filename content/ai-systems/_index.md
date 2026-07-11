---
title: "深度学习与强化学习"
description: "从 Transformer 基础、MiniMind 训练，到强化学习和 LLM 后训练"
weight: 40
---

# 深度学习与强化学习

本部分把原来分散的 Transformer、数学基础、算法、MiniMind 与 RL 内容放进同一条依赖链。

## 推荐顺序

1. **必要数学与算法**：概率、信息量、熵、KL、梯度下降、动态规划。
2. **Transformer**：线性层 → Attention → RoPE → KV Cache → 采样与量化。
3. **MiniMind 单机闭环**：数据集 → 模型前向 → loss → 反向传播 → optimizer → 推理。
4. **并行训练**：DP/DDP → FSDP/ZeRO → TP → PP → 组合并行。
5. **经典 RL**：MDP → Bellman → 动态规划 → MC/TD → Policy Gradient → Actor-Critic。
6. **LLM 后训练**：SFT → DPO → PPO/GRPO，并回到分布式 rollout 与训练系统。

## 专题入口

- [Transformer 基础](/transformer/)
- [算法基础](/algorithm/)
- [数学基础](/math_foundation/)
- [MiniMind 深度解析](/ai-systems/minimind/)
- [强化学习课程](/ai-systems/rl/)

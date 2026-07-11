---
title: "06 · 强化学习与 LLM 后训练"
shortTitle: "强化学习"
description: "从 Bellman 方程到 PPO、GRPO 与分布式 RL 系统"
weight: 60
stage: 6
status: "重点建设"
---

## 这一阶段解决什么

先建立经典强化学习的数学骨架，再理解语言模型中的 token-level policy、reward、advantage、KL 和 rollout，最后进入训练与推理解耦的分布式 RL 系统。

## 学习单元

1. MDP、return、value、policy 与 Bellman 方程
2. 动态规划、Monte Carlo 与 Temporal Difference
3. 值函数近似、Policy Gradient、Actor-Critic
4. SFT、Reward Model、DPO
5. PPO、GAE、KL penalty 与 clipped objective
6. GRPO、group relative advantage 与可验证奖励
7. rollout engine、训练/推理解耦与权重同步

## 深度项目

- [RLPPT 十章经典强化学习课程](/ai-systems/rl/)
- [强化学习到 PPO/GRPO 的桥接教程](/ai-systems/rl-tutorial/)
- MiniMind 的 DPO、PPO、GRPO 训练代码
- RL-frame、Slime、VERL 等系统的运行时边界（后续专题）

## 阶段验收

能从目标函数解释 PPO/GRPO 的每个张量；能画出 prompt、rollout、reward、advantage、training 和 weight sync 的完整数据流。

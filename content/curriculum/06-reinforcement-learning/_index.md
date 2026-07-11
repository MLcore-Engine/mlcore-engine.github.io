---
title: "06 · 强化学习与 LLM 后训练"
shortTitle: "强化学习"
description: "从 Bellman 方程到 PPO、GRPO 与 On-Policy Self-Distillation"
weight: 60
stage: 6
status: "重点建设"
---

## 这一阶段解决什么

先建立经典强化学习的数学骨架，再理解语言模型中的 token-level policy、reward、advantage、KL 和 rollout，最后进入 OPSD 等后训练进阶范式。Transformer 与数学基础见 [04 深度学习](/curriculum/04-deep-learning/)，本阶段与之连续阅读。

## 推荐阅读顺序

### 1. 经典 RL 骨架

- [强化学习：从 Bellman 到 Actor-Critic](/ai-systems/rl/)
- [强化学习到 PPO/GRPO 的桥接](/ai-systems/rl-tutorial/)

### 2. LLM 后训练算法（MiniMind）

- [PPO / GRPO / DPO 算法专题](/ai-systems/rl/algorithms/)
- [MiniMind 训练全流程](/ai-systems/minimind/training-pipeline/)

### 3. 进阶：On-Policy Self-Distillation

- [OPSD 研究专题](/ai-systems/opsd/) — 学习路线、论文精读、文献地图与复现计划

## 学习单元

1. MDP、return、value、policy 与 Bellman 方程
2. 动态规划、Monte Carlo 与 Temporal Difference
3. 值函数近似、Policy Gradient、Actor-Critic
4. SFT、Reward Model、DPO
5. PPO、GAE、KL penalty 与 clipped objective
6. GRPO、group relative advantage 与可验证奖励
7. OPD / OPSD：on-policy 蒸馏与特权信息
8. rollout engine、训练/推理解耦与权重同步

## 阶段验收

能从目标函数解释 PPO/GRPO 的每个张量；能说明 OPSD 与 off-policy KD 的分布差异；能画出 prompt、rollout、reward、advantage、training 和 weight sync 的完整数据流。

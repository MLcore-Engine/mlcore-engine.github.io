---
title: "强化学习：从 Bellman 到 Actor-Critic"
description: "基于 RLPPT 讲义整理的十章强化学习课程"
weight: 30
---

# 强化学习：从 Bellman 到 Actor-Critic

这套课程来自 `RLPPT` 的中文讲义整理，共十章。它先建立经典 RL 的数学骨架，再为 PPO、GRPO 和 RLHF 打基础。

## 四阶段阅读顺序

1. **建模与最优性（1—4）**：MDP、价值函数、Bellman 方程、值迭代与策略迭代。
2. **从模型到采样（5—7）**：Monte Carlo、随机近似、TD、Sarsa、Q-learning。
3. **从表格到函数（8）**：值函数近似与 DQN。
4. **直接优化策略（9—10）**：Policy Gradient、REINFORCE、Actor-Critic。

## 章节目录

- [课程总览](./00_课程总览/)
- [01 基本概念](./01_基本概念/) · [02 贝尔曼公式](./02_贝尔曼公式/) · [03 贝尔曼最优公式](./03_贝尔曼最优公式/)
- [04 值迭代与策略迭代](./04_值迭代与策略迭代/) · [05 蒙特卡洛方法](./05_蒙特卡洛方法/)
- [06 随机近似与 SGD](./06_随机近似与随机梯度下降/) · [07 时序差分方法](./07_时序差分方法/)
- [08 值函数近似](./08_值函数近似/) · [09 策略梯度](./09_策略梯度方法/) · [10 Actor-Critic](./10_Actor-Critic方法/)

完成后继续阅读 MiniMind 的 PPO/GRPO 材料，把 `value / policy / advantage` 映射到 LLM token 级训练。

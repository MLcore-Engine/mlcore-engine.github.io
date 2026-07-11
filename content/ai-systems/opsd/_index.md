---
title: "On-Policy Self-Distillation（OPSD）"
description: "从 OPD/OPSD 到 RLVR Self-Distillation 的研究学习专题"
weight: 50
stage: 6
type: "note"
---

# On-Policy Self-Distillation

本专题整合自研究仓库 `on-policy-self-distillation-research`，回答：

> 如何利用模型自身 on-policy 轨迹、训练时可见但推理时不可见的特权信息，以及隐式用户反馈，实现 LLM 的定向纠错与持续学习？

建议先完成 [经典 RL](/ai-systems/rl/) 与 [PPO/GRPO 算法](/ai-systems/rl/algorithms/)，再进入本专题。

## 阅读顺序

1. [学习路线](./learning-roadmap/) — 分阶段读什么、跑什么、输出什么
2. [源论文精读](./source-paper-reading/) — 先把核心问题与方法吃透
3. [文献地图](./literature-map/) — OPD / OPSD / RLVR 合流方向
4. [复现实验计划](./reproduction-plan/) — baseline 与实验设计

## 关键词

OPD · OPSD · Privileged Information · RLVR · SDPO / SDFT / SRPO · token-level dense correction

## 相关入口

- [阶段 06 课程入口](/curriculum/06-reinforcement-learning/)
- [LLM 后训练算法](/ai-systems/rl/algorithms/)
- [MiniMind](/ai-systems/minimind/)

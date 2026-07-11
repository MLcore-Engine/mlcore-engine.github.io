---
title: "MiniMind：小模型读懂大系统"
description: "以 MiniMind 为载体贯通 Transformer、训练、推理、RL 与分布式并行"
weight: 20
stage: 4
---

# MiniMind：小模型读懂大系统

MiniMind 参数规模小，但包含完整的 Decoder-only Transformer、预训练、SFT、DPO、PPO、GRPO 与推理路径，适合用来建立端到端心智模型。

## 学习地图

```text
模型前向 → 单卡训练 → 推理生成
    ↓
并行策略（DP / FSDP / TP / PP）
    ↓
后训练算法（DPO / PPO / GRPO）→ OPSD
```

## 代码阅读顺序

```text
dataset/lm_dataset.py
  → model/model_minimind.py
  → trainer/train_pretrain.py
  → trainer/trainer_utils.py
  → eval / generation
  → train_full_sft.py
  → train_dpo.py
  → train_ppo.py / train_grpo.py
```

## 课程

### 模型 · 训练 · 推理

1. [预训练代码深度解析](./pretrain-deep-dive/)
2. [训练全流程](./training-pipeline/)
3. [推理与生成](./inference-deep-dive/)

### 分布式并行（阶段 05）

4. [DP、TP、PP、EP 并行策略](./parallelism/)
5. [FSDP/ZeRO 与 3D 并行](./fsdp-and-3d-parallel/)

### 后训练算法（阶段 06）

- [DPO / PPO / GRPO 算法专题](/ai-systems/rl/algorithms/)
- [OPSD 进阶](/ai-systems/opsd/)

> **实现边界**：当前 `minimind` 主副本真实落地了单机与 DDP；TP/PP/EP/FSDP 文章是基于真实模型形状的扩展设计，不应误读为仓库已全部支持。文章会区分「当前实现」「教学实验」和「架构设计」。

## 课程阶段入口

- [04 深度学习](/curriculum/04-deep-learning/)
- [05 分布式训练](/curriculum/05-distributed-training/)
- [06 强化学习](/curriculum/06-reinforcement-learning/)

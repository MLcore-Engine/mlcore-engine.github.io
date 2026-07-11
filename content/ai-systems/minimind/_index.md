---
title: "MiniMind：小模型读懂大系统"
description: "以 MiniMind 为载体贯通 Transformer、训练、推理、RL 与分布式并行"
weight: 20
---

# MiniMind：小模型读懂大系统

MiniMind 参数规模小，但包含完整的 Decoder-only Transformer、预训练、SFT、DPO、PPO、GRPO 与推理路径，适合用来建立端到端心智模型。

## 代码阅读顺序

```text
dataset/lm_dataset.py
  → model/model_minimind.py
  → trainer/train_pretrain.py
  → trainer/trainer_utils.py
  → eval_model.py / generation
  → train_full_sft.py
  → train_dpo.py
  → train_ppo.py / train_grpo.py
```

## 课程

1. [预训练代码深度解析](./pretrain-deep-dive/)
2. [训练全流程](./training-pipeline/)
3. [推理与生成](./inference-deep-dive/)
4. [DP、TP、PP、EP 并行策略](./parallelism/)
5. [FSDP/ZeRO 与 3D 并行学习补充](./fsdp-and-3d-parallel/)

> 实现边界：当前 `myproject/minimind` 主副本真实落地了单机与 DDP；现有 TP/PP/EP 文章是基于真实模型形状的扩展设计，不应误读为仓库已支持。FSDP2、TP、PP 和 3D 并行的可运行教学工程位于 `stepwork/ministeptron-edu`，本站会把两者组合讲解。

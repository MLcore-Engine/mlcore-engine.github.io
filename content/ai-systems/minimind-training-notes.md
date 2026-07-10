---
title: "MiniMind 训练链路学习笔记"
date: 2026-07-10
weight: 1
description: "基于 MiniMind 源码阅读的 Pretrain、SFT、DPO、GRPO、PPO 算法笔记"
tags: ["MiniMind", "LLM", "PyTorch", "DPO", "GRPO", "PPO"]
---

# MiniMind 训练链路学习笔记

> 说明：MiniMind 不是我的原创项目。这里记录的是我基于本地 MiniMind 源码做的学习、公式推导、代码阅读和复现实验笔记，用来展示我对 LLM 训练链路的理解方式。

## 总览：五阶段权重继承

```text
none -> pretrain -> full_sft -> (dpo | grpo | ppo_actor)
```

- `pretrain`：学习通用 next-token prediction 能力。
- `full_sft`：学习聊天模板和指令跟随。
- `dpo`：用 chosen/rejected 偏好对直接优化策略。
- `grpo`：在线采样多条回复，用组内相对奖励估计 advantage，不训练 critic。
- `ppo`：actor-critic 框架，用 clipped objective 控制策略更新幅度。

## 1. Pretrain：next-token prediction

目标函数：

\[
\mathcal{L}_{pretrain}(\theta)
= - \mathbb{E}_{x \sim D}\sum_{t=1}^{T-1}\log\pi_\theta(x_{t+1}\mid x_{\le t})
\]

代码实现要点：

- 输入 `input_ids[:, :-1]` 预测标签 `labels[:, 1:]`。
- loss 是 token 级 cross entropy。
- 无效位置通过 `ignore_index=-100` 跳过。
- MoE 结构下还会叠加 auxiliary load-balance loss。

我阅读时关注的问题：

1. logits 和 labels 如何 shift。
2. attention mask 与 loss mask 是否是同一个东西。
3. tokenizer 的特殊 token 如何影响训练边界。

## 2. SFT：只监督 assistant span

SFT 和 pretrain 的 CE 形式相同，关键区别是 labels mask：

\[
\mathcal{L}_{sft}(\theta)
= -\sum_t m_t \log \pi_\theta(y_t \mid y_{<t})
\]

其中 `m_t = 1` 只出现在 assistant 回复区间，prompt/user/system token 的 label 置为 `-100`。

工程含义：

- 模型可以看到完整 prompt，但只因为 assistant 输出被惩罚。
- 如果 mask 写错，模型会学着复读 user prompt 或 system template。
- SFT 数据质量和模板一致性比“训练脚本多复杂”更重要。

## 3. DPO：偏好对上的 log-ratio 优化

DPO 不训练显式 reward model，而是用策略模型和 reference model 的 logprob 差构造偏好目标：

\[
\mathcal{L}_{dpo}
= -\log \sigma\left(\beta [
(\log \pi_\theta(y_w|x)-\log \pi_{ref}(y_w|x))
-
(\log \pi_\theta(y_l|x)-\log \pi_{ref}(y_l|x))]
\right)
\]

理解重点：

- chosen/rejected 必须共享同一个 prompt。
- 需要分别计算 chosen 与 rejected 的 sequence logprob。
- reference model 固定不更新，提供 KL 约束语义。
- `beta` 控制偏好拉开的强度。

## 4. GRPO：组内相对 advantage

GRPO 的直觉：对同一个 prompt 采样多条回复，奖励高于组均值的回复被强化，低于组均值的回复被压低。

\[
A_i = \frac{r_i - mean(r)}{std(r) + \epsilon}
\]

相比 PPO：

- 不需要 critic/value model。
- 更轻量，适合从 SFT 权重继续做在线 RLAIF/RLVR。
- 对 reward 设计和 rollout 稳定性更敏感。

我在源码里重点看：

1. rollout engine 如何批量生成 response。
2. reward 如何解析和归一化。
3. old logprob 与 new logprob 如何对齐到 token。
4. KL penalty 如何避免策略偏离太远。

## 5. PPO：actor-critic 与 clipped objective

PPO 的核心是限制新旧策略比率：

\[
r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{old}(a_t|s_t)}
\]

\[
\mathcal{L}^{CLIP}
= -\mathbb{E}_t[\min(r_t A_t, clip(r_t, 1-\epsilon, 1+\epsilon)A_t)]
\]

训练链路更复杂，因为它通常包含：

- actor：生成 response 并被优化。
- critic：估计 value。
- reward model 或规则 reward。
- reference model：提供 KL 约束。
- GAE：从 reward/value 估计 advantage。

## 我用 MiniMind 学到的系统视角

1. LLM 训练不是单一脚本，而是“数据格式 -> tokenizer/template -> model forward -> loss mask -> optimizer -> evaluation”的系统工程。
2. RLHF/RLAIF 的难点不只在公式，而在 rollout、logprob 对齐、reward 稳定性和 batch 维度管理。
3. 小模型项目适合做白盒理解：参数小、训练便宜、代码路径短，更容易把每一行和公式对应起来。
4. 算法笔记应该能回答“这个 tensor 的 shape 是什么、这个 mask 为什么这样写、这个 loss 对哪些 token 生效”。

## 后续笔记计划

- RoPE 与 YaRN 长上下文外推。
- MoE router 与 load-balance loss。
- GRPO 与 PPO 的 rollout 数据结构对比。
- CUDA softmax / layernorm / RoPE kernel 的学习笔记。
- vLLM/SGLang 推理系统里的 KV Cache 与调度路径。

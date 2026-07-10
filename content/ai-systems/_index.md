---
title: "AI Systems"
date: 2026-07-10
weight: 1
description: "LLM 训练、Transformer、RLHF、推理优化与 CUDA Kernel 学习笔记"
---

这个栏目作为 AI / LLM 学习主线，把原来分散的数学基础、Transformer 推理和后训练笔记合并起来看。重点不是堆名词，而是把目标函数、张量形状、mask/logprob/reward 的流动和工程实现对应上。

## 推荐学习路线

<div class="learning-path">
  <div><strong>1. 概率与损失函数</strong><span>先理解信息量、熵、交叉熵、极大似然、KL，再看 DPO / RLHF 中的 reference model 与约束项。</span></div>
  <div><strong>2. Transformer 与采样</strong><span>再看 attention、logits、temperature、top-k/top-p、RoPE、KV Cache 和量化。</span></div>
  <div><strong>3. 强化学习基础</strong><span>从 MDP、Bellman、TD、Q-learning 推到 Policy Gradient、Actor-Critic、PPO/GAE。</span></div>
  <div><strong>4. LLM 后训练链路</strong><span>用 MiniMind 这类小模型源码串起 pretrain、SFT、DPO、GRPO、PPO 的训练数据和 loss。</span></div>
  <div><strong>5. 推理系统与 Kernel</strong><span>继续补齐 vLLM/SGLang、continuous batching、KV Cache 管理、softmax/layernorm/RoPE kernel。</span></div>
</div>

## 当前入口

- [信息量：从概率到信息量](/math_foundation/information/)
- [似然函数、交叉熵与极大似然估计](/math_foundation/likelihood_entropy/)
- [KL 散度与 DPO 算法](/math_foundation/kl_dpo/)
- [Transformer & Inference](/transformer/)
- [强化学习教程：从 Bellman 到 PPO / GRPO](/ai-systems/rl-tutorial/)
- [MiniMind 训练链路学习笔记](/ai-systems/minimind-training-notes/)

## 后续补强方向

1. 把 Transformer 的 attention、RoPE、KV Cache 单独整理成可运行 notebook 或 PyTorch 片段。
2. 把 DPO / PPO / GRPO 的 token-level logprob、mask、advantage shape 画成统一数据流图。
3. 把量化草稿拆成 PTQ、QAT、per-channel scale、KV Cache 量化四个小节后再发布。
4. 增加一个最小 RLHF 训练 loop，把 reward、KL、clip objective 和 rollout buffer 连起来。

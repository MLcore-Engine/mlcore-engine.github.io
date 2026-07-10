---
title: "AI Systems"
date: 2026-07-10
weight: 2
description: "LLM 训练、Transformer、RLHF、推理优化与 CUDA Kernel 学习笔记"
---

# AI Systems

这个栏目聚合 LLM 系统相关内容：从 Transformer 与数学基础，到训练链路、RLHF/RLAIF、推理优化和 CUDA Kernel。

我的目标不是把概念背下来，而是把每个环节落到三个层面：

1. 目标函数：到底在优化什么。
2. 数据形状：batch、sequence、mask、logprob、reward、advantage 怎么流动。
3. 代码锚点：在哪个文件、哪个函数、哪一行附近实现。

## 推荐阅读顺序

<div class="learning-path">
  <div><strong>1. 数学与 Transformer</strong><span>信息熵、KL、RoPE、Attention、采样参数。</span></div>
  <div><strong>2. 强化学习教程</strong><span>MDP、Bellman、TD、Q-learning、Policy Gradient、PPO/GAE、GRPO。</span></div>
  <div><strong>3. MiniMind 训练链路</strong><span>Pretrain -> SFT -> DPO -> GRPO -> PPO，把公式和代码连起来。</span></div>
  <div><strong>4. 推理系统</strong><span>量化、KV Cache、attention backend、vLLM / SGLang 相关实现。</span></div>
  <div><strong>5. CUDA Kernel</strong><span>softmax、layernorm、GEMM、RoPE、FlashAttention 等算子学习。</span></div>
</div>

## 当前内容

- [强化学习教程：从 Bellman 到 PPO / GRPO](/ai-systems/rl-tutorial/)
- [MiniMind 训练链路学习笔记](/ai-systems/minimind-training-notes/)
- [Transformer 笔记](/transformer/)
- [ML 中的数学](/math_foundation/)

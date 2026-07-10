---
title: "Transformer & Inference"
date: 2026-07-10
weight: 21
description: "Transformer、注意力机制、采样参数、量化与推理优化笔记"
---

Transformer 与推理优化并入 AI Systems 主线。这里保留模型结构和推理工程的具体入口：Attention 为什么这样算，采样参数如何影响输出，量化和 KV Cache 如何影响服务性能。

## 阅读路径

1. 先看 logits、softmax、entropy 和采样参数。
2. 再补 Q/K/V、mask、位置编码、RoPE、KV Cache。
3. 再看推理优化：batching、attention backend、量化、显存管理。
4. 最后回到训练：这些结构在 pretrain/SFT/RLHF 里如何被优化。

## 当前入口

- [Entropy：信息熵直觉](/transformer/entropy/)
- [采样参数：top-k / top-p / temperature](/transformer/do_sample_para/)

## 草稿整理方向

- NN 基础、模型量化、代码版量化仍是草稿；需要拆分成短教程并补 PyTorch / 推理框架示例后再发布。
- 需要新增 Attention、RoPE、KV Cache、FlashAttention、vLLM/SGLang 调度路径。

## 相关入口

- [AI Systems](/ai-systems/)
- [MiniMind 训练链路学习笔记](/ai-systems/minimind-training-notes/)
- [ML Math](/math_foundation/)

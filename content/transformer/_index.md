---
title: "Transformer & Inference"
date: 2026-07-10
weight: 6
description: "Transformer、注意力机制、采样参数、量化与推理优化笔记"
---

# Transformer & Inference

这个栏目归入 AI Systems 主线，重点是把模型结构和推理工程联系起来：Attention 为什么这样算，采样参数如何影响输出，量化和 KV Cache 如何影响服务性能。

## 阅读路径

1. 从注意力机制开始：Q/K/V、mask、softmax、位置编码。
2. 再看采样参数：temperature、top-k、top-p、repetition penalty。
3. 再看推理优化：KV Cache、量化、batching、attention backend。
4. 最后回到训练：这些结构在 pretrain/SFT/RLHF 里如何被优化。

## 当前内容

- [Nn Begin](/transformer/nn_begin/)
- [Entropy](/transformer/entropy/)
- [Do Sample Para](/transformer/do_sample_para/)
- [Quantization](/transformer/quantization/)

## 相关入口

- [AI Systems](/ai-systems/)
- [MiniMind 训练链路学习笔记](/ai-systems/minimind-training-notes/)
- [ML 中的数学](/math_foundation/)

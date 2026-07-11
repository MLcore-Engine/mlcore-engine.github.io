---
title: "07 · AI 系统工程实践"
shortTitle: "项目实践"
description: "把控制面、训练、推理、数据和可观测性组合成真实系统"
weight: 70
stage: 7
status: "持续建设"
---

## 这一阶段解决什么

前六阶段分别理解了底层机制。本阶段关注真实系统边界：控制面与运行时如何协作，任务怎样提交，模型与数据怎样流转，失败怎样恢复，性能怎样验证。

## 专题方向

1. AI 训练平台：任务 API、控制器、调度、存储与身份
2. 分布式 RL：rollout、trainer、reward、权重同步
3. 推理系统：continuous batching、KV Cache、路由和弹性
4. GPU 系统：CUDA、kernel、通信与性能分析
5. 可观测与可靠性：metrics、logs、events、checkpoint、故障恢复

## 项目驱动内容

| 项目 | 用来回答的问题 |
|---|---|
| MiniMind / ministeptron-edu | 一个模型怎样从单卡扩展到组合并行 |
| go-listwatch / Kubernetes controllers | 声明式任务怎样被持续调谐 |
| RL-frame / Slime / VERL | rollout 与训练运行时如何协作 |
| LeetCUDA / 推理框架 | 算子、显存和调度怎样决定性能 |
| AI 平台项目 | auth、tenant、dataset、training、inference 如何形成产品边界 |

## 阶段验收

能够对一个真实 AI 系统完成：边界图、关键调用链、容量模型、故障模型、最小实验和改进方案。

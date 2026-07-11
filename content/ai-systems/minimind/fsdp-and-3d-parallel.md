---
title: "FSDP、ZeRO 与 3D 并行：如何选择切分维度"
weight: 50
---

# FSDP、ZeRO 与 3D 并行

并行训练不是“多卡自动更快”，而是在参数、梯度、优化器状态、激活和 batch 之间做取舍。先问瓶颈是什么，再选择切分维度。

| 策略 | 切分对象 | 主要通信 | 主要收益 |
|---|---|---|---|
| DP/DDP | batch；每卡完整模型 | 梯度 AllReduce | 提升吞吐，不能降低模型状态显存 |
| ZeRO-1 | 优化器状态 | ReduceScatter / AllGather | 降低优化器状态显存 |
| FSDP/ZeRO-3 | 参数、梯度、优化器状态 | 前向/反向 AllGather + ReduceScatter | 显著降低每卡模型状态显存 |
| TP | 单层矩阵或 attention heads | 层内 AllReduce / AllGather | 单层放不下一张卡时横向切分 |
| PP | Transformer 层 | stage 间点对点传激活/梯度 | 按深度切模型，需处理流水线气泡 |
| 3D Parallel | DP/FSDP × TP × PP | 三类通信叠加 | 扩展超大模型，但拓扑和调度复杂 |

## FSDP2 的核心过程

假设参数沿数据并行组分片。某个模块执行前，各 rank 临时 `AllGather` 得到完整参数；完成前向后可以重新释放完整参数。反向时再次聚合需要的参数，并用 `ReduceScatter` 让每个 rank 只保留自己的梯度分片。优化器也只更新本地参数分片。

```text
参数分片 --AllGather--> 临时完整参数 --forward/backward--> 完整梯度
   ^                                                   |
   └──────── 本地参数更新 <-- ReduceScatter <─────────┘
```

因此 FSDP 节省的是持久模型状态，但会增加通信和临时峰值；是否提前预取、何时 reshard、模块怎样 wrap，都会改变性能。

## 与 MiniMind 的关系

MiniMind 适合先验证单卡数学和 DDP 数据流。进入 FSDP、TP、PP 时，应使用 `ministeptron-edu` 的分阶段实验进行对照：单卡基线 → DDP → FSDP2 → ZeRO-1 → TP → PP → 3D 组合。这样能把“概念方案”与“真实可运行实现”分开验证。

## 验收问题

1. DDP 为什么不能降低参数和优化器状态的单卡显存？
2. FSDP 为什么在 forward 前需要 AllGather？什么时候可以 reshard？
3. TP 切 `q_proj` 和切 Transformer block 有什么本质区别？
4. PP 的 bubble 从哪里来，micro-batch 为什么能缓解它？
5. `world_size = dp × tp × pp` 时，每个 rank 分别属于哪些通信组？

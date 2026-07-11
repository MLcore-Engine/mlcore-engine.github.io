---
title: "LIST/WATCH、Informer 与 workqueue"
description: "从 resourceVersion 到控制循环：理解 client-go 缓存与控制器的机制边界"
weight: 20
stage: 3
type: "course"
status: "writing"
---

先建立机制心智模型，再去跑 [go-listwatch 源码实验](./go-listwatch/)。本页讲「为什么」，实验页讲「代码怎么写、日志怎么看」。

## 核心问题

Kubernetes 控制器不轮询全量对象，而是：

1. **LIST** 拿到一致性快照和 `resourceVersion`（listRV）
2. **WATCH** 从该 RV 之后追增量事件
3. 本地 **Indexer** 维护缓存
4. 事件只把 **key** 丢进 **workqueue**
5. **worker** 按 key 回读最新对象再 reconcile

```text
etcd → apiserver → LIST/WATCH → Reflector → DeltaFIFO → Indexer
                                              ↓
                                  event handler → workqueue
                                                     ↓
                                           worker → reconcile
                                                     ↓
                                             写回 apiserver
```

## resourceVersion 要记住的三件事

1. **listRV**：这次 LIST 快照的版本；WATCH 必须从它（或之后）开始，否则会漏事件或重复。
2. **object RV**：每个对象自己的版本；事件里的 RV 通常单调前进。
3. **断线恢复**：WATCH 断开后，用已知 RV 续订；RV 过旧则重新 LIST。

在 [go-listwatch `raw` 模式](./go-listwatch/#1-raw手写-list--watch) 里，你会直接看到 `LIST listRV=...` 和每条 `eventRV`。

## Reflector / DeltaFIFO / Indexer

| 组件 | 职责 |
|---|---|
| Reflector | 调 ListWatch，把结果灌进队列 |
| DeltaFIFO | 按 key 聚合 Added/Updated/Deleted/...，保序弹出 |
| Indexer | 本地缓存 + 索引（如 namespace、phase） |

`fifo` 模式把这三层摊开：每次 `FIFO POP` 打印 delta 类型，再 `applyDeltasToIndexer`。见 [源码讲解](./go-listwatch/#2-fifo把-informer-内部摊开)。

## 为什么 handler 只入队 key？

1. handler 在 informer 回调路径上，必须**快**
2. 回调里的对象可能很快过时；worker 从 Indexer **回读最新状态**
3. 失败可 `AddRateLimited` 重试，业务与事件解耦

这就是生产控制器的标准形状，`informer` 模式完整演示。见 [Handler / Worker 代码](./go-listwatch/#3-informerhandler-只入队worker-回读缓存)。

## 下一步

1. 读完本页后打开 [go-listwatch 实验页](./go-listwatch/)（含关键 Go 代码）
2. clone 仓库按 raw → fifo → informer 顺序跑
3. 对照 [阶段 03](/curriculum/03-distributed-systems/) 验收问题自测

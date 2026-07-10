---
title: "go-listwatch: 用可运行实验理解 Informer"
date: 2026-07-10
weight: 2
description: "Kubernetes client-go LIST/WATCH、Reflector、DeltaFIFO、Indexer、Informer、workqueue 与 Operator 实验"
tags: ["Go", "Kubernetes", "client-go", "Informer", "Operator"]
---

# go-listwatch: 用可运行实验理解 Informer

`go-listwatch` 是一个 Kubernetes 控制器机制学习项目。它把 client-go 的内部数据流拆成多个可运行模式，帮助理解“对象变化如何从 apiserver 一路传到本地缓存和控制循环”。

## 为什么这个项目有价值

很多人会写 controller-runtime 的 `Reconcile`，但不一定知道：

- 初始 LIST 的 `resourceVersion` 是什么语义？
- WATCH 事件和本地缓存如何衔接？
- Reflector 为什么要把变化写入 DeltaFIFO？
- SharedInformer 的 handler 为什么应该只入队 key？
- worker 为什么应该从 Indexer 回读最新状态？
- controller-runtime 到底封装了 client-go 的哪些层？

这个项目用代码和日志把这些问题拆开。

## 模式分层

```text
raw
  apiserver -> LIST snapshot + WATCH stream -> your loop

fifo
  apiserver -> Reflector -> DeltaFIFO -> Process(deltas) -> Indexer

informer
  apiserver -> Reflector/DeltaFIFO(internal) -> SharedIndexInformer(Indexer)
  SharedIndexInformer event -> Handler enqueue key -> workqueue -> Worker sync(key)

operator-clientgo
  dynamic client -> DynamicSharedInformerFactory -> workqueue -> reconcile unstructured CR

operator-runtime
  manager -> cache/client/scheme/controller -> Reconcile(ctx, req)
```

## 关键实验

### 1. raw LIST/WATCH

关注点：

- 初始 LIST 返回一致性快照和 `listRV`。
- WATCH 从 `listRV` 之后继续接增量事件。
- 每条事件的 object `resourceVersion` 单调推进。

运行：

```bash
go run . -mode raw -namespace rvtest
```

### 2. Reflector / DeltaFIFO / Indexer

关注点：

- Reflector 负责 LIST/WATCH，并把对象变化写进 DeltaFIFO。
- DeltaFIFO 按 key 聚合 delta，并保持消费顺序。
- Controller 的 `Process` 把 delta 应用到 Indexer。

运行：

```bash
go run . -mode fifo -namespace rvtest -resync 30s
```

### 3. SharedInformer + workqueue

关注点：

- handler 只负责把 key 放入队列。
- worker 消费 key 后从 Indexer 回读最新对象。
- 控制器天然是最终一致，不应该假设 handler 里拿到的对象永远是最新业务状态。

运行：

```bash
go run . -mode informer -namespace rvtest -workers 1 -resync 30s
```

### 4. Operator 对照实验

项目同时保留两个 Operator 实现：

- `operator-clientgo`：手动 dynamic client、informer factory、workqueue、worker。
- `operator-runtime`：使用 manager、cache、client、scheme 和 Reconciler。

对照意义：看清 controller-runtime 的便利来自哪些封装，而不是把底层机制当黑盒。

## 相关技术栈

<div class="tech-row tech-row-block">
  <span>Go</span><span>Kubernetes</span><span>client-go</span><span>LIST/WATCH</span><span>Reflector</span><span>DeltaFIFO</span><span>Indexer</span><span>SharedInformer</span><span>workqueue</span><span>controller-runtime</span>
</div>

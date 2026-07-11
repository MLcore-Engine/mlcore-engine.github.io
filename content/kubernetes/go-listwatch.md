---
title: "go-listwatch: 用可运行实验理解 Informer"
date: 2026-07-10
weight: 30
description: "Kubernetes client-go LIST/WATCH、Reflector、DeltaFIFO、Indexer、Informer、workqueue 与 Operator 实验，附关键源码"
tags: ["Go", "Kubernetes", "client-go", "Informer", "Operator"]
type: "project-lab"
stage: 3
status: "writing"
aliases:
  - /projects/go-listwatch/
projects:
  - "go-listwatch"
---

`go-listwatch` 把 client-go 的内部数据流拆成可运行模式，用日志和代码回答：对象变化如何从 apiserver 一路传到本地缓存和控制循环。

**代码仓库**：[github.com/MLcore-Engine/go-listwatch](https://github.com/MLcore-Engine/go-listwatch)（若尚未公开，见本地 `myproject/go-listwatch`）

返回：[Kubernetes 专题](/kubernetes/) · [阶段 03](/curriculum/03-distributed-systems/)

## 本章要解决的问题

很多人会写 controller-runtime 的 `Reconcile`，但不一定清楚：

- `LIST` 的 `resourceVersion`（listRV）是什么语义？
- `WATCH` 如何从 listRV 接上增量？
- Reflector 为什么要把变化写入 DeltaFIFO？
- SharedInformer 的 handler 为什么只入队 key？
- worker 为什么要从 Indexer 回读最新状态？

## 模式分层

```text
raw
  apiserver -> LIST snapshot + WATCH stream -> your loop

fifo
  apiserver -> Reflector -> DeltaFIFO -> Process(deltas) -> Indexer

informer
  apiserver -> Reflector/DeltaFIFO(internal) -> SharedIndexInformer(Indexer)
  SharedIndexInformer event -> Handler enqueue key -> workqueue -> Worker sync(key)

operator-clientgo / operator-runtime
  同一业务，两套实现：手写 client-go vs controller-runtime 封装
```

| 文件 | 模式 | 看什么 |
|---|---|---|
| `demo_raw.go` | raw | 手写 LIST + WATCH |
| `demo_fifo.go` | fifo | Reflector / DeltaFIFO / Indexer |
| `demo_informer.go` | informer | Handler 入队 + Worker 回读 |
| `demo_operator_*.go` | operator | 纯 client-go vs controller-runtime |
| `main.go` | 入口 | 参数与模式分发 |

## 环境与运行

```bash
git clone https://github.com/MLcore-Engine/go-listwatch.git
cd go-listwatch
kubectl create ns rvtest

# 终端 1：选一个模式
go run . -mode raw -namespace rvtest
# go run . -mode fifo -namespace rvtest -resync 30s
# go run . -mode informer -namespace rvtest -workers 1 -resync 30s

# 终端 2：制造事件
kubectl -n rvtest run demo --image=nginx --restart=Never
kubectl -n rvtest label pod demo stage=learn --overwrite
kubectl -n rvtest delete pod demo
```

---

## 1. raw：手写 LIST + WATCH

先建立最底层认知：LIST 给一致性快照和 `listRV`，WATCH 从该 RV 继续追增量。

```go
// demo_raw.go — 核心片段
list, err := clientset.CoreV1().Pods(namespace).List(ctx, metav1.ListOptions{})
listRV := list.ResourceVersion
fmt.Printf("LIST listRV = %s\n", listRV)

watchOpts := metav1.ListOptions{
    ResourceVersion:     listRV,
    AllowWatchBookmarks: true,
}
w, err := clientset.CoreV1().Pods(namespace).Watch(ctx, watchOpts)
defer w.Stop()

for {
    select {
    case <-ctx.Done():
        return nil
    case ev, ok := <-w.ResultChan():
        if !ok {
            return nil
        }
        accessor, _ := meta.Accessor(ev.Object)
        fmt.Printf("EVENT type=%-8s pod=%s eventRV=%s\n",
            ev.Type, accessor.GetName(), accessor.GetResourceVersion())
    }
}
```

观察点：

1. 启动时先打印 `LIST listRV=...`
2. 创建/改 label/删除 Pod 时，`eventRV` 单调前进
3. Bookmark 事件没有业务对象语义，但会推进 RV

---

## 2. fifo：把 Informer 内部摊开

数据流：

```text
ListWatch -> Reflector(在 Controller 内) -> DeltaFIFO -> Process -> Indexer
```

### 2.1 ListWatch + DeltaFIFO + Indexer

```go
// demo_fifo.go — 构造数据源与本地缓存
lw := &cache.ListWatch{
    ListFunc: func(options metav1.ListOptions) (runtime.Object, error) {
        fmt.Printf("[ListWatch] LIST  rv=%q\n", options.ResourceVersion)
        return clientset.CoreV1().Pods(namespace).List(ctx, options)
    },
    WatchFunc: func(options metav1.ListOptions) (watch.Interface, error) {
        options.AllowWatchBookmarks = true
        fmt.Printf("[ListWatch] WATCH rv=%q\n", options.ResourceVersion)
        return clientset.CoreV1().Pods(namespace).Watch(ctx, options)
    },
}

indexer := cache.NewIndexer(
    cache.DeletionHandlingMetaNamespaceKeyFunc,
    cache.Indexers{
        cache.NamespaceIndex: cache.MetaNamespaceIndexFunc,
        "phase":              indexByPodPhase,
    },
)

fifo := cache.NewDeltaFIFOWithOptions(cache.DeltaFIFOOptions{
    KeyFunction:           cache.DeletionHandlingMetaNamespaceKeyFunc,
    KnownObjects:          indexer,
    EmitDeltaTypeReplaced: true,
})
```

### 2.2 Process：Pop deltas 并写回 Indexer

```go
// demo_fifo.go — Controller.Process
Process: func(obj interface{}, isInInitialList bool) error {
    deltas := obj.(cache.Deltas)
    key, _ := cache.DeletionHandlingMetaNamespaceKeyFunc(deltas.Newest().Object)
    fmt.Printf("FIFO POP key=%s deltaCount=%d initial=%v\n", key, len(deltas), isInInitialList)

    for _, d := range deltas {
        name, rv, phase := describePodObject(d.Object)
        fmt.Printf("  delta type=%-8s pod=%s rv=%s phase=%s\n", d.Type, name, rv, phase)
    }
    return applyDeltasToIndexer(indexer, deltas)
},
```

`applyDeltasToIndexer` 是对 client-go 内部 `processDeltas` 的教学化复刻：按 `Added/Updated/Deleted/Sync/Replaced` 更新本地 Indexer。

你应看到：`[ListWatch] LIST/WATCH` → `FIFO POP` → `delta type=...` → `indexer size=...`。

---

## 3. informer：Handler 只入队，Worker 回读缓存

这是生产控制器的标准形状。

### 3.1 Handler：轻量、只 enqueue key

```go
// demo_informer.go
queue := workqueue.NewTypedRateLimitingQueue(
    workqueue.DefaultTypedControllerRateLimiter[string](),
)

informer.AddEventHandler(cache.ResourceEventHandlerFuncs{
    AddFunc: func(obj interface{}) {
        key, _ := cache.MetaNamespaceKeyFunc(obj)
        queue.Add(key) // 只入队，不做重业务
        fmt.Printf("[Handler] ADD key=%s queueLen=%d\n", key, queue.Len())
    },
    UpdateFunc: func(_, newObj interface{}) {
        key, _ := cache.MetaNamespaceKeyFunc(newObj)
        queue.Add(key)
    },
    DeleteFunc: func(obj interface{}) {
        key, _ := cache.DeletionHandlingMetaNamespaceKeyFunc(obj)
        queue.Add(key)
    },
})
```

### 3.2 Worker：按 key 从 Indexer 读最新状态

```go
// demo_informer.go — syncKey
func syncKey(ctx context.Context, workerID int, key string, informer cache.SharedIndexInformer) error {
    obj, exists, err := informer.GetIndexer().GetByKey(key)
    if err != nil {
        return err
    }
    if !exists {
        fmt.Printf("[Worker %d] key=%s cacheState=Deleted\n", workerID, key)
        return nil
    }
    pod := obj.(*corev1.Pod)
    fmt.Printf("[Worker %d] key=%s rv=%s phase=%s node=%s\n",
        workerID, key, pod.ResourceVersion, pod.Status.Phase, pod.Spec.NodeName)
    return nil
}
```

为什么不直接处理 handler 里的对象？

1. handler 拿到的可能是事件瞬间的副本，随后还有更新
2. 传 key、回读 Indexer，拿到的是**当前最新状态**
3. 失败可限速重试（`AddRateLimited`），业务与事件解耦

日志对照：

```text
[Handler] ADD    key=rvtest/demo ... queueLen=1
[Worker 1] key=rvtest/demo ... phase=Pending ...
[Handler] UPDATE key=rvtest/demo ...
[Worker 1] key=rvtest/demo ... phase=Running ...
```

---

## 4. Operator 对照（同一业务，两套实现）

| 模式 | 文件 | 你在学什么 |
|---|---|---|
| `operator-clientgo` | `demo_operator_clientgo.go` | dynamic client、DynamicSharedInformerFactory、手写 workqueue/worker |
| `operator-runtime` | `demo_operator_runtime.go` | manager / cache / client / Reconcile 封装了哪些层 |

```bash
go run . -mode operator-clientgo -namespace rvtest
go run . -mode operator-runtime -namespace rvtest
```

详细调用链见仓库内 [`ARCHITECTURE.md`](https://github.com/MLcore-Engine/go-listwatch/blob/main/ARCHITECTURE.md)。

---

## 5. 验收问题

1. 画出从 apiserver 到 `Reconcile` 的完整路径，标出 LIST、WATCH、Reflector、DeltaFIFO、Indexer、workqueue。
2. 解释：为什么 handler 里不应该直接做耗时业务？
3. 解释：delete 事件里的 tombstone（`DeletedFinalStateUnknown`）是什么，代码如何处理？
4. 对比 `fifo` 与 `informer`：谁在帮你维护 Indexer？谁在帮你做限速重试？

## 相关技术栈

<div class="tech-row tech-row-block">
  <span>Go</span><span>Kubernetes</span><span>client-go</span><span>LIST/WATCH</span><span>Reflector</span><span>DeltaFIFO</span><span>Indexer</span><span>SharedInformer</span><span>workqueue</span><span>controller-runtime</span>
</div>

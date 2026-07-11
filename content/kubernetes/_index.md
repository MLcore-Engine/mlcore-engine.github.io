---
title: "Kubernetes 与控制器系统"
description: "把 LIST/WATCH、Informer、workqueue、Operator 与 Kubernetes 控制面放在一起学习"
weight: 30
---

# Kubernetes 与控制器系统

Kubernetes 不只是容器命令集合，它是一套以声明式对象、持续观察和控制循环为核心的分布式系统。LIST/WATCH 必须放在 Kubernetes 控制面语境中理解。

## 学习顺序

1. **对象与 API**：GVK/GVR、metadata、spec/status、resourceVersion。
2. **存储与观察**：etcd、LIST 初始快照、WATCH 增量事件及断线恢复。
3. **本地缓存**：Reflector → DeltaFIFO → Indexer → SharedInformer。
4. **控制循环**：事件 handler 只入队 key，worker 从缓存读对象并 reconcile。
5. **Operator**：CRD、controller-runtime、finalizer、ownerReference、状态与幂等。
6. **AI 平台实践**：训练任务、GPU 调度、推理服务与资源控制器。

```text
etcd → kube-apiserver → LIST/WATCH → Reflector → DeltaFIFO → Indexer
                                                        ↓
                                            event handler → workqueue
                                                               ↓
                                                     worker → reconcile
                                                               ↓
                                                       写回 apiserver
```

## 教程入口

- [Kubernetes 安装与基础](./installation/)
- [LIST/WATCH、Informer 与 workqueue](./list-watch-informer/)

学习完成的标准不是背出组件名，而是能解释：为什么 handler 不直接做业务、为什么 reconcile 必须幂等、缓存与 apiserver 读写为什么要分开。

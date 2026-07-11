---
title: "03 · 分布式系统与 Kubernetes"
shortTitle: "分布式与 K8s"
description: "从一致性、事件流和控制循环理解 Kubernetes"
weight: 30
stage: 3
status: "重点建设"
---

## 这一阶段解决什么

Kubernetes 不是 YAML 集合，而是一个以声明式状态和控制循环为核心的分布式系统。LIST/WATCH 必须放回 apiserver、etcd、缓存和控制器的完整链路。

## 学习路径（list-watch 与 K8s 一体）

按下面顺序读，不要把 list-watch 当成孤立概念：

1. [Kubernetes 与控制器系统总览](/kubernetes/) — 对象、API、控制面心智模型
2. [Kubernetes 安装与基础](/kubernetes/installation/) — 本地环境
3. [LIST/WATCH、Informer 与 workqueue](/kubernetes/list-watch-informer/) — 协议与缓存机制
4. [go-listwatch 可运行实验](/kubernetes/go-listwatch/) — raw → Reflector → Informer → Operator

## 学习单元

1. 分布式状态、版本、幂等、重试与最终一致性
2. Kubernetes API 对象、GVK/GVR、spec/status
3. LIST、WATCH、resourceVersion 与断线恢复
4. Reflector、DeltaFIFO、Indexer、Informer
5. workqueue、reconcile、finalizer、ownerReference
6. Operator、调度器与 AI 训练任务控制面

## 阶段验收

能画出对象从 apiserver 进入本地缓存、再触发 reconcile 的完整路径；能解释缓存一致性和幂等为什么是控制器正确性的基础。

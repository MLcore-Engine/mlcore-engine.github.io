---
title: "03 · 分布式系统与 Kubernetes"
shortTitle: "分布式与 K8s"
description: "从一致性、事件流和控制循环理解 Kubernetes"
weight: 30
stage: 3
status: "重点建设"
---

## 这一阶段解决什么

Kubernetes 不是 YAML 集合，而是一个以声明式状态和控制循环为核心的分布式系统。本阶段把 LIST/WATCH 放回 apiserver、etcd、缓存和控制器的完整链路。

## 学习单元

1. 分布式状态、版本、幂等、重试与最终一致性
2. Kubernetes API 对象、GVK/GVR、spec/status
3. LIST、WATCH、resourceVersion 与断线恢复
4. Reflector、DeltaFIFO、Indexer、Informer
5. workqueue、reconcile、finalizer、ownerReference
6. Operator、调度器与 AI 训练任务控制面

## 深度项目

- [go-listwatch：从事件到控制循环](/projects/go-listwatch/)
- [Kubernetes 与控制器专题](/kubernetes/)

## 阶段验收

能画出对象从 apiserver 进入本地缓存、再触发 reconcile 的完整路径；能解释缓存一致性和幂等为什么是控制器正确性的基础。

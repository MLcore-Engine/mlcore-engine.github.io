---
title: "Kubernetes"
date: 2026-07-10
weight: 3
description: "Kubernetes 控制面、调度、Operator、GPU 资源和云原生平台工程实践"
---

# Kubernetes

这个栏目服务于 AI 平台工程：Kubernetes 不是单纯的部署工具，而是资源抽象、控制循环和平台能力的基础。

## 学习主线

<div class="learning-path">
  <div><strong>1. 集群与基础对象</strong><span>Pod、Deployment、Service、Ingress、ConfigMap、Secret。</span></div>
  <div><strong>2. 控制器机制</strong><span>LIST/WATCH、Informer、Indexer、workqueue、reconcile。</span></div>
  <div><strong>3. Operator 工程</strong><span>CRD、client-go、controller-runtime、status、finalizer。</span></div>
  <div><strong>4. AI 平台场景</strong><span>GPU 资源、训练任务、推理服务、队列调度、多租户隔离。</span></div>
</div>

## 推荐阅读

- [Kubernetes 安装与实践](/kubernetes/installation/)
- [go-listwatch: 用可运行实验理解 Informer](/projects/go-listwatch/)

## 后续补强方向

- GPU Operator、NVIDIA device plugin、MIG/vGPU 的平台抽象。
- Volcano / Kueue / Ray / Kubeflow 等训练调度框架对比。
- controller-runtime 的 cache/client 行为与常见坑。
- CRD status、condition、finalizer 的设计规范。

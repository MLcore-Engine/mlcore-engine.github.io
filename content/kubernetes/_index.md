---
title: "Kubernetes"
date: 2026-07-10
weight: 2
description: "Kubernetes 控制面、调度、Operator、GPU 资源和云原生平台工程实践"
---

这个栏目服务于 AI 平台工程：Kubernetes 不只是部署工具，而是资源抽象、控制循环和平台能力的基础。学习时优先抓住对象模型、事件流、缓存、队列、reconcile 和状态回写。

## 学习主线

<div class="learning-path">
  <div><strong>1. 基础对象与集群</strong><span>Pod、Deployment、Service、Ingress、ConfigMap、Secret、kubeadm 基础环境。</span></div>
  <div><strong>2. 控制器机制</strong><span>LIST/WATCH、Reflector、DeltaFIFO、Indexer、SharedInformer、workqueue。</span></div>
  <div><strong>3. Operator 工程</strong><span>CRD、controller-runtime、status、condition、finalizer、幂等 reconcile。</span></div>
  <div><strong>4. AI 平台场景</strong><span>GPU 资源、训练任务、推理服务、队列调度、多租户隔离。</span></div>
</div>

## 当前入口

- [Kubernetes 安装实验记录](/kubernetes/installation/)
- [go-listwatch: 用可运行实验理解 Informer](/projects/go-listwatch/)

## 需要补强

1. 把安装记录拆成容器运行时、网络插件、kubeadm 初始化、常见故障四篇，避免一页堆命令。
2. 增加 controller-runtime cache/client 行为与常见坑。
3. 增加 GPU Operator、NVIDIA device plugin、MIG/vGPU 的平台抽象笔记。
4. 增加 Volcano / Kueue / Ray / Kubeflow 的训练调度对比。

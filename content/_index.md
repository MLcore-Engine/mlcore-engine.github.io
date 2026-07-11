---
title: "MLCore 系统学习手册"
description: "从计算机系统到 AI 系统，用原理、源码和项目建立完整知识体系"
---

<section class="hero-panel learning-hero">
  <div class="hero-copy">
    <p class="eyebrow">COMPUTER SYSTEMS → DISTRIBUTED SYSTEMS → AI SYSTEMS</p>
    <h1>不是收集文章，<br>而是构建一套知识体系。</h1>
    <p class="hero-subtitle">从程序如何运行，到 Kubernetes 如何控制资源，再到 Transformer、分布式训练与强化学习如何组成真实 AI 系统。每个阶段都有前置知识、源码路径、实验项目和验收标准。</p>
    <div class="hero-actions">
      <a class="primary-action" href="/curriculum/">开始系统课程</a>
      <a href="/roadmap/">查看完整路线</a>
    </div>
  </div>
  <div class="hero-principles">
    <span>学习闭环</span>
    <strong>概念</strong><i>→</i><strong>原理</strong><i>→</i><strong>源码</strong><i>→</i><strong>实验</strong><i>→</i><strong>项目</strong>
  </div>
</section>

## 一条主线，七个阶段

{{< curriculum-map >}}

## 为什么这样组织

<div class="principle-grid">
  <div class="principle-card">
    <span>01</span><h3>知识有依赖</h3>
    <p>不理解进程、内存和网络，就很难真正理解容器；不理解状态同步和控制循环，就很难真正理解 Kubernetes。</p>
  </div>
  <div class="principle-card">
    <span>02</span><h3>原理要落到代码</h3>
    <p>Attention 要落到张量形状，FSDP 要落到 collective，Informer 要落到 Reflector、DeltaFIFO 与 workqueue。</p>
  </div>
  <div class="principle-card">
    <span>03</span><h3>项目是验证场</h3>
    <p>MiniMind、go-listwatch、RL-frame、LeetCUDA 等项目不是作品陈列，而是用来验证知识是否真正掌握。</p>
  </div>
</div>

## 当前重点专题

<div class="focus-grid">
  <a href="/ai-systems/minimind/">
    <span>MODEL → TRAINING → PARALLELISM</span>
    <h3>MiniMind 端到端解析</h3>
    <p>从数据、模型前向和 loss，一直进入 DDP、FSDP、TP、PP 与 3D 并行。</p>
  </a>
  <a href="/kubernetes/">
    <span>API → CACHE → RECONCILE</span>
    <h3>Kubernetes 控制器机制</h3>
    <p>把 LIST/WATCH、Informer、workqueue 和 Operator 放回完整控制面理解。</p>
  </a>
  <a href="/ai-systems/rl/">
    <span>BELLMAN → ACTOR-CRITIC → RLHF</span>
    <h3>强化学习与 LLM 后训练</h3>
    <p>从经典 RL 数学骨架，进入 PPO、GRPO、rollout 与分布式训练系统。</p>
  </a>
</div>

## 内容质量标准

本站的深度文章至少回答五个问题：系统解决什么问题？边界在哪里？核心数据怎样流动？源码调用链是什么？如何通过实验验证？没有完成这些部分的内容会明确标记为“提纲”或“建设中”。

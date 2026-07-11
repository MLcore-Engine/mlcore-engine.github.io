---
title: "高新的系统学习手册"
date: 2026-07-10
description: "系统学习计算机、Kubernetes、Transformer、分布式训练与强化学习"
---

<section class="hero-panel">
  <div class="hero-copy">
    <p class="eyebrow">Computer Systems · Deep Learning · Learning by Building</p>
    <h1>从计算机系统到大模型训练，建立一套能推导、能读代码、能运行的知识体系。</h1>
    <p class="hero-subtitle">围绕“概念 → 数学 → 代码 → 实验”组织内容，把算法、Kubernetes、Transformer、MiniMind、分布式训练与强化学习连成一条主线。</p>
    <div class="hero-actions">
      <a href="/roadmap/">从学习路线开始</a>
      <a href="/ai-systems/rl/">学习强化学习</a>
      <a href="/ai-systems/minimind/">深入 MiniMind</a>
    </div>
  </div>
  <div class="hero-card">
    <img src="/home/me.png" alt="高新" class="hero-avatar">
    <strong>高新</strong>
    <span>AI 平台开发工程师</span>
    <small>Go / Python / TypeScript / Kubernetes / PyTorch / Electron</small>
  </div>
</section>

## 技术定位

<div class="capability-grid">
  <div class="capability-card">
    <span class="capability-label">01</span>
    <h3>AI 平台工程</h3>
    <p>模型训练、微调、推理服务、数据集管理、GPU 资源调度与服务化部署。</p>
  </div>
  <div class="capability-card">
    <span class="capability-label">02</span>
    <h3>Kubernetes 控制面</h3>
    <p>client-go、Informer、workqueue、Operator、controller-runtime 与云原生平台抽象。</p>
  </div>
  <div class="capability-card">
    <span class="capability-label">03</span>
    <h3>LLM 训练算法</h3>
    <p>Transformer、Pretrain/SFT/DPO/GRPO/PPO、RoPE、量化、CUDA Kernel 与推理优化。</p>
  </div>
  <div class="capability-card">
    <span class="capability-label">04</span>
    <h3>产品工程闭环</h3>
    <p>Electron + React + TypeScript 桌面应用、SQLite 本地数据、LLM/Vision/TTS API 集成。</p>
  </div>
</div>

## 学习路线与技术深度

<div class="project-grid">
  <a class="project-card project-card-featured" href="/ai-systems/rl/">
    <span class="project-kicker">RL Tutorial · PPO / GRPO</span>
    <h3>强化学习教程</h3>
    <p>从 MDP、Bellman、TD、Q-learning 一路推到 Policy Gradient、Actor-Critic、PPO/GAE，再连接到 LLM RLHF/GRPO 的 logprob、mask、reward 和 advantage。</p>
    <div class="tech-row"><span>RL</span><span>Bellman</span><span>PPO</span><span>GAE</span><span>GRPO</span><span>PyTorch</span></div>
  </a>

  <a class="project-card" href="/ai-systems/minimind/">
    <span class="project-kicker">LLM Training · Code Reading</span>
    <h3>MiniMind 与分布式训练</h3>
    <p>从 dataset、Transformer 前向、预训练与推理，一路进入 DP/DDP、FSDP/ZeRO、TP、PP 和 3D 并行。</p>
    <div class="tech-row"><span>PyTorch</span><span>DDP</span><span>FSDP</span><span>TP</span><span>PP</span></div>
  </a>

  <a class="project-card" href="/transformer/">
    <span class="project-kicker">Transformer · Inference</span>
    <h3>Transformer 与推理优化</h3>
    <p>把 logits、entropy、采样参数、attention、KV Cache、量化和推理调度放到同一条系统链路里理解。</p>
    <div class="tech-row"><span>Attention</span><span>Sampling</span><span>KV Cache</span><span>Quantization</span></div>
  </a>

  <a class="project-card" href="/kubernetes/">
    <span class="project-kicker">Cloud Native · Control Plane</span>
    <h3>Kubernetes 控制器主线</h3>
    <p>从对象模型、LIST/WATCH、Informer、workqueue 到 Operator reconcile，服务于 AI 平台里的训练、推理和资源调度。</p>
    <div class="tech-row"><span>Kubernetes</span><span>client-go</span><span>Informer</span><span>Operator</span></div>
  </a>
</div>

## 工作经历

<div class="timeline-grid">
  <div class="timeline-card">
    <h3>StepFun 阶跃星辰 <span>2025.11 - 至今</span></h3>
    <p><strong>Infra 平台产品开发</strong></p>
    <ul>
      <li>负责 Infra 平台产品开发，围绕 AI 基础设施、平台能力和工程化交付持续建设。</li>
      <li>关注模型服务、资源管理、平台体验和内部研发效率的结合。</li>
    </ul>
  </div>
  <div class="timeline-card">
    <h3>京东集团 <span>2020.11 - 2022.12</span></h3>
    <p><strong>AI 平台开发工程师</strong></p>
    <ul>
      <li>参与 AI 平台工程、GPU 资源分配和调度相关工作。</li>
      <li>关注分布式训练场景下的网络、资源与平台抽象。</li>
    </ul>
  </div>
  <div class="timeline-card">
    <h3>格力大数据中心 <span>2018.08 - 2020.10</span></h3>
    <p><strong>Go 开发工程师</strong></p>
    <ul>
      <li>参与 Kubernetes 集群部署与云平台管理工具开发。</li>
      <li>积累 Go、Linux、容器与平台工程实践。</li>
    </ul>
  </div>
</div>

## 知识库导航

<div class="site-nav-grid">
  <a class="site-nav-card site-nav-card-ml" href="/ai-systems/">
    <span class="site-nav-mark">LLM</span>
    <span class="site-nav-copy"><strong>AI Systems</strong><span>LLM 训练、Transformer、RLHF 与推理系统主线</span></span>
  </a>
  <a class="site-nav-card site-nav-card-k8s" href="/kubernetes/">
    <span class="site-nav-mark">K8s</span>
    <span class="site-nav-copy"><strong>Kubernetes</strong><span>云原生平台、控制器机制、AI 平台资源抽象</span></span>
  </a>
  <a class="site-nav-card site-nav-card-go" href="/golang/">
    <span class="site-nav-mark">Go</span>
    <span class="site-nav-copy"><strong>Go & Systems</strong><span>Go 语言、并发、网络与系统编程底座</span></span>
  </a>
  <a class="site-nav-card site-nav-card-cs" href="/linux_foundation/">
    <span class="site-nav-mark">CS</span>
    <span class="site-nav-copy"><strong>Linux & CS</strong><span>Linux、操作系统、Git、TypeScript、Electron 基础</span></span>
  </a>
  <a class="site-nav-card site-nav-card-alg" href="/algorithm/">
    <span class="site-nav-mark">ALG</span>
    <span class="site-nav-copy"><strong>Algorithms</strong><span>动态规划、字符串、队列、复杂度与工程类比</span></span>
  </a>
  <a class="site-nav-card site-nav-card-projects" href="/projects/">
    <span class="site-nav-mark">PRJ</span>
    <span class="site-nav-copy"><strong>Projects</strong><span>可运行工程实践与复盘，不展示未完成实验</span></span>
  </a>
</div>

## 联系方式

- 邮箱: [gxin0426@126.com](mailto:gxin0426@126.com)
- 微信号: `MLcore-Engine`
- GitHub: [github.com/MLcore-Engine](https://github.com/MLcore-Engine)
- Gitee: [gitee.com/MLcore-Engine](https://gitee.com/MLcore-Engine)

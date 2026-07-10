---
title: "高新 | AI Infra / LLM Systems Engineer"
date: 2026-07-10
description: "AI 平台工程、Kubernetes 控制器、LLM 训练与推理系统学习实践"
---

<section class="hero-panel">
  <div class="hero-copy">
    <p class="eyebrow">AI Infra · Cloud Native · LLM Systems</p>
    <h1>把 AI 平台工程、Kubernetes 控制器和 LLM 训练系统拆开、实现、讲清楚。</h1>
    <p class="hero-subtitle">我关注的不是“调用一个模型接口”，而是从 GPU / 容器 / 控制器 / 训练算法 / 推理服务到真实产品闭环的工程链路。</p>
    <div class="hero-actions">
      <a href="/projects/">看项目作品集</a>
      <a href="/ai-systems/">看 LLM Systems 笔记</a>
      <a href="/kubernetes/">看 Kubernetes 实践</a>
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

## 代表项目

<div class="project-grid">
  <a class="project-card project-card-featured" href="/ai-systems/rl-tutorial/">
    <span class="project-kicker">RL Tutorial · PPO / GRPO</span>
    <h3>强化学习教程</h3>
    <p>从 MDP、Bellman、TD、Q-learning 一路推到 Policy Gradient、Actor-Critic、PPO/GAE，再连接到 LLM RLHF/GRPO 的 logprob、mask、reward 和 advantage。</p>
    <div class="tech-row"><span>RL</span><span>Bellman</span><span>PPO</span><span>GAE</span><span>GRPO</span><span>PyTorch</span></div>
  </a>

  <a class="project-card" href="/projects/learn-english-player/">
    <span class="project-kicker">Product Engineering · LLM App</span>
    <h3>LEP: Learn English Player</h3>
    <p>一个“看视频学英语”的 Electron 桌面应用：本地视频播放、字幕交互、OCR 硬字幕识别、StepFun LLM 解释、TTS、SQLite 生词库与 SM-2 间隔复习。</p>
    <div class="tech-row"><span>Electron</span><span>React</span><span>TypeScript</span><span>SQLite</span><span>Vision API</span></div>
  </a>

  <a class="project-card" href="/projects/go-listwatch/">
    <span class="project-kicker">Kubernetes · Controller Internals</span>
    <h3>go-listwatch</h3>
    <p>用可运行实验拆解 Kubernetes 控制器数据流：raw LIST/WATCH、Reflector、DeltaFIFO、Indexer、SharedInformer、workqueue、client-go/operator-runtime。</p>
    <div class="tech-row"><span>Go</span><span>client-go</span><span>Informer</span><span>Operator</span></div>
  </a>

  <a class="project-card" href="/ai-systems/minimind-training-notes/">
    <span class="project-kicker">LLM Training Notes · Not Original Project</span>
    <h3>MiniMind 训练链路学习笔记</h3>
    <p>基于 MiniMind 源码做学习和复现笔记，串起 pretrain、SFT、DPO、GRPO、PPO 的目标函数、mask、rollout、advantage 与代码锚点。</p>
    <div class="tech-row"><span>PyTorch</span><span>RLHF</span><span>GRPO</span><span>PPO</span><span>CUDA</span></div>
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
  <a class="site-nav-card site-nav-card-projects" href="/projects/">
    <span class="site-nav-mark">PRJ</span>
    <span class="site-nav-copy"><strong>Projects</strong><span>项目作品集：产品工程、K8s 控制器、AI Infra 实验</span></span>
  </a>
  <a class="site-nav-card site-nav-card-ml" href="/ai-systems/">
    <span class="site-nav-mark">LLM</span>
    <span class="site-nav-copy"><strong>AI Systems</strong><span>LLM 训练、Transformer、RLHF 与推理系统笔记</span></span>
  </a>
  <a class="site-nav-card site-nav-card-k8s" href="/kubernetes/">
    <span class="site-nav-mark">K8s</span>
    <span class="site-nav-copy"><strong>Kubernetes</strong><span>云原生平台、控制器机制、集群部署实践</span></span>
  </a>
  <a class="site-nav-card site-nav-card-go" href="/golang/">
    <span class="site-nav-mark">Go</span>
    <span class="site-nav-copy"><strong>Go & Systems</strong><span>Go 语言、并发、内存、网络与系统编程底座</span></span>
  </a>
  <a class="site-nav-card site-nav-card-alg" href="/algorithm/">
    <span class="site-nav-mark">ALG</span>
    <span class="site-nav-copy"><strong>Algorithms</strong><span>工程算法、动态规划、图、队列与模型系统基础</span></span>
  </a>
</div>

## 联系方式

- 邮箱: [gxin0426@126.com](mailto:gxin0426@126.com)
- 微信号: `MLcore-Engine`
- GitHub: [github.com/MLcore-Engine](https://github.com/MLcore-Engine)
- Gitee: [gitee.com/MLcore-Engine](https://gitee.com/MLcore-Engine)

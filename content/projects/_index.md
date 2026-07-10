---
title: "Projects"
date: 2026-07-10
weight: 1
description: "项目作品集：AI 应用工程、Kubernetes 控制器与 AI Infra 实验"
---

# Projects

这里不按“做过什么功能”堆项目，而按工程能力组织：

- 能不能把一个真实产品从播放器、数据存储、AI 接口、桌面打包做到闭环？
- 能不能把 Kubernetes 控制器从 apiserver 的 LIST/WATCH 一直拆到 workqueue 和 reconcile？
- 能不能把 LLM 训练链路中的公式、mask、rollout、advantage 与源码实现对应起来？

<div class="project-grid">
  <a class="project-card project-card-featured" href="/projects/learn-english-player/">
    <span class="project-kicker">Electron · LLM App · Local-first</span>
    <h3>LEP: Learn English Player</h3>
    <p>看视频学英语桌面应用。重点不是 UI，而是 Electron 安全边界、视频流、OCR、LLM/TTS、SQLite 和 SRS 学习闭环。</p>
    <div class="tech-row"><span>Electron</span><span>React</span><span>TypeScript</span><span>SQLite</span><span>StepFun</span></div>
  </a>
  <a class="project-card" href="/projects/go-listwatch/">
    <span class="project-kicker">Kubernetes Internals · Go</span>
    <h3>go-listwatch</h3>
    <p>从 raw LIST/WATCH 到 controller-runtime 的可运行实验，用代码解释 Informer 和 Operator 的内部数据流。</p>
    <div class="tech-row"><span>Go</span><span>client-go</span><span>Informer</span><span>workqueue</span></div>
  </a>
</div>

## 项目选择标准

1. 有明确系统边界：不是单个脚本，而是多个模块协作。
2. 能体现底层机制：进程模型、缓存、事件流、训练目标、调度循环。
3. 能运行和验证：读者可以按 README 或实验步骤复现关键现象。
4. 能沉淀为文章：项目不是展示结束，而是进一步拆解成可复用知识。

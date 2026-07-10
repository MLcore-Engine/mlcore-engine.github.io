---
title: "Projects"
date: 2026-07-10
weight: 30
description: "可运行工程实践与复盘：AI 应用、Kubernetes 控制器和平台工程实验"
---

这个栏目只放可运行、可复盘的工程实践，不把未完成实验包装成成果。主线仍然放在教程和技术笔记里：AI Systems、Kubernetes、Go & Systems、Linux & CS Foundation。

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

## 收录标准

1. 有明确系统边界：不是单个脚本，而是多个模块协作。
2. 能体现底层机制：进程模型、缓存、事件流、训练目标、调度循环。
3. 能运行和验证：读者可以按 README 或实验步骤复现关键现象。
4. 能沉淀为教程：实践不是展示结束，而是进一步拆解成可复用知识。

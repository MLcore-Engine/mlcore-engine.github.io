---
title: "LEP: Learn English Player"
date: 2026-12-21
weight: 1
description: "Electron + React + TypeScript 的本地优先 AI 英语学习桌面应用"
tags: ["Electron", "React", "TypeScript", "LLM", "OCR", "SQLite"]
---

LEP 是一个“看视频学英语”的桌面应用：把本地视频、交互式字幕、硬字幕 OCR、AI 讲解、离线听写、本地词典、生词库和间隔复习放进一个完整闭环。

项目当前版本为 **1.3.3**，已发布 macOS ARM64、macOS Intel 和 Windows x64 安装包。

主要功能包括：本地视频播放、交互式英文字幕与双语切换、硬字幕 OCR、AI 单句讲解、FFmpeg 单句提取、离线听写、MDX 本地词典、生词库和 SM-2 间隔复习。

## 下载

选择对应系统的安装包：

<div class="project-grid">
  <a class="project-card" href="https://github.com/MLcore-Engine/learn-player/releases/download/v1.3.3/LEP-1.3.3-arm64.dmg">
    <span class="project-kicker">macOS · Apple Silicon</span>
    <h3>ARM64 版</h3>
    <p>适用于 M 系列芯片 · DMG · 约 132 MB</p>
  </a>
  <a class="project-card" href="https://github.com/MLcore-Engine/learn-player/releases/download/v1.3.3/LEP-1.3.3.dmg">
    <span class="project-kicker">macOS · Intel</span>
    <h3>Intel 版</h3>
    <p>适用于 Intel 芯片 · DMG · 约 142 MB</p>
  </a>
  <a class="project-card" href="https://github.com/MLcore-Engine/learn-player/releases/download/v1.3.3/LEP-Setup-1.3.3.exe">
    <span class="project-kicker">Windows · x64</span>
    <h3>Windows 安装版</h3>
    <p>适用于 64 位 Windows · EXE · 约 119 MB</p>
  </a>
</div>

[查看全部版本与更新日志](https://github.com/MLcore-Engine/learn-player/releases/tag/v1.3.3)

## 系统边界

```text
本地视频 / SRT / VTT
  -> Electron Main Process
      -> HTTP Range video server
      -> FFmpeg / 单句音频提取
      -> SQLite / 配置加密 / IPC handlers
  -> Preload Bridge
      -> channel whitelist / typed API
  -> React Renderer
      -> video.js / 交互式字幕 / 文稿 / 听写 / 复习
  -> StepFun APIs
      -> Chat / Vision OCR / TTS
  -> SQLite
      -> highlights / explanation_cache / dictation_attempts
```

## 核心能力

### 视频与字幕

- video.js 播放本地视频，主进程提供 HTTP Range 服务。
- 外挂字幕默认仅英文，支持切换双语；字幕文稿支持同步高亮、搜索、分页和跳转。
- 当前时间存在字幕时直接提取，不触发 OCR；无字幕时回退到 Vision OCR。
- FFmpeg 提取单句原声，支持盲听、离线听写和逐词纠错。

### AI 学习闭环

- 单词与句子讲解，支持 KK 音标、释义、例句、语法和固定搭配。
- 语境化讲解缓存区分选中文本、前后句、语言、来源、模型和提示版本。
- 流式输出使用 generation counter 丢弃过期响应。
- 本地 MDX 词典提供离线查词，并区分文件缺失、损坏和未找到词条。

### 数据与安全

- `highlights` 是学习资产的单一数据来源，AI 查询 UPSERT，重复查询累计次数。
- SM-2 评分直接更新同一行的复习调度。
- schema 7 新增 `explanation_cache` 与 `dictation_attempts`，增量迁移保留旧数据。
- preload 只暴露白名单 IPC，API Key 使用 Electron safeStorage 加密保存。

## 工程验证

- TypeScript strict 类型检查。
- 75 个 Jest 测试套件、550 项测试。
- 真实 BoJack 视频、双语 SRT 和 MDX 词典回归。
- 生产安装包冒烟测试覆盖字幕、听写、数据库、复习、统计、计划、总结和视频转码。

## 相关链接

- GitHub: [MLcore-Engine/learn-player](https://github.com/MLcore-Engine/learn-player)
- Release: [v1.3.3](https://github.com/MLcore-Engine/learn-player/releases/tag/v1.3.3)

---
title: "LEP: Learn English Player"
date: 2026-07-10
weight: 1
description: "Electron + React + TypeScript 的本地优先 AI 学习桌面应用"
tags: ["Electron", "React", "TypeScript", "LLM", "OCR", "SQLite"]
---

# LEP: Learn English Player

LEP 是一个“看视频学英语”的桌面应用：把本地视频、字幕、硬字幕 OCR、AI 讲解、生词库、间隔复习、学习计划和统计放进一个闭环。

这个项目适合展示的是产品工程能力：不是只写一个 API 调用，而是把桌面端进程模型、本地数据、视频播放、LLM/Vision/TTS 服务和学习算法连接起来。

## 系统边界

```text
本地视频 / 字幕
  -> Electron Main Process
      -> video range server / ffmpeg / frame extractor
      -> sqlite schema / encrypted config / IPC handlers
  -> Preload bridge
      -> channel whitelist / typed API
  -> React Renderer
      -> video.js player / side panel / review UI / stats
  -> StepFun APIs
      -> chat explanation / vision OCR / TTS
  -> highlights table
      -> SM-2 review schedule / query history / summary export
```

## 技术亮点

### 1. Electron 进程模型与 IPC 边界

项目把主进程、preload、renderer 拆开：

- `electron/main.ts` 管理 app 生命周期和窗口。
- `electron/preload.ts` 通过 `contextBridge` 暴露白名单 API。
- `electron/ipc/*` 按领域拆分处理器：AI、video、dictionary、pdf、studyPlan、highlights、stories。
- `src/types/ipc.ts` 维护 renderer 侧可见的 `ElectronAPI` 类型。

这让桌面应用不是“renderer 里随便调 Node”，而是有明确安全边界和类型边界。

### 2. 视频与字幕链路

- 本地视频通过 video.js 播放。
- 主进程内有 HTTP Range streaming server，解决 Electron 本地视频播放和 seek 的工程问题。
- 同名 `.srt` / `.vtt` 字幕自动加载。
- 对硬字幕视频，提取当前帧后走 Vision API OCR，补足无外挂字幕的学习场景。

### 3. AI 学习闭环

- 单词解释：音标、释义、例句、词根词缀、近义辨析。
- 句子解释：语法结构、地道翻译、口语化表达。
- 流式输出：renderer 侧处理 generation counter，避免旧 chunk 污染新请求。
- TTS：把生成内容转语音，形成听力输入。

### 4. SQLite + SM-2 间隔复习

`highlights` 表是学习资产的单一数据源：

- 每次 AI 查询都会 UPSERT 到本地库。
- 重复查询累计 `query_count`，反映真实薄弱点。
- SM-2 算法根据复习评分更新下次复习时间。
- 统计页按观看时长、查询次数、复习数量展示长期趋势。

## 我会继续补强的方向

1. 增加架构图：main/preload/renderer/SQLite/StepFun 的调用链。
2. 增加关键问题复盘：视频端口占用 fallback、IPC channel 扩展规范、打包签名策略。
3. 增加测试策略：IPC mock、SQLite migration smoke test、renderer type-check。
4. 增加 demo 截图和 release 产物说明。

## 相关技术栈

<div class="tech-row tech-row-block">
  <span>Electron</span><span>React</span><span>TypeScript strict</span><span>SQLite</span><span>video.js</span><span>ffmpeg</span><span>StepFun LLM</span><span>Vision OCR</span><span>TTS</span><span>SM-2</span>
</div>

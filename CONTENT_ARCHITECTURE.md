# MLCore 内容架构规范

## 站点定位

本站是一套“从计算机系统到 AI 系统”的项目驱动课程，不是按技术标签聚合的个人博客。

主课程固定为七个阶段：

1. 计算机系统基础
2. 编程语言与算法
3. 分布式系统与 Kubernetes
4. 深度学习与 Transformer
5. 大模型分布式训练
6. 强化学习与 LLM 后训练
7. AI 系统工程实践

一级导航只展示课程主线、主线专题、项目实验、路线图和关于页。`content/linux_foundation`、`content/golang`、`content/transformer` 等旧目录是兼容 URL 的文章库，通过阶段入口串线，不再直接决定导航结构。

## 本轮信息架构（2026-07）

| 主线路径 | 站内入口 |
|---|---|
| K8s · list-watch | `/kubernetes/`（含 go-listwatch，旧 `/projects/go-listwatch/` 有 alias） |
| MiniMind · 并行 | `/ai-systems/minimind/` + 阶段 05 |
| RL · 算法 · OPSD | `/ai-systems/rl/` → `/ai-systems/rl/algorithms/` → `/ai-systems/opsd/` |
| 系统基础占位 | `/foundations/`（组成原理 / 汇编 / OS / 网络） |

## 内容类型

| type | 用途 | 最低要求 |
|---|---|---|
| `course` | 按学习顺序组织的课程章节 | 前置、目标、原理、实验、验收 |
| `deep-dive` | 一个机制或调用链的深入解析 | 边界、数据流、源码、验证 |
| `project-lab` | 可运行项目实验 | 环境、步骤、观察、故障、复盘 |
| `note` | 尚未课程化的学习笔记 | 来源、当前结论、未完成项 |

## Front matter 规范

```yaml
---
title: "清楚描述问题的标题"
description: "一句话说明读者将获得什么"
weight: 10
type: "course"
status: "complete" # outline | writing | verified | complete
stage: 4
prerequisites:
  - "张量与矩阵乘法"
projects:
  - "MiniMind"
source_paths:
  - "model/model_minimind.py"
verified_at: 2026-07-11
---
```

## 完整教程模板

1. 本章要解决的问题
2. 前置知识
3. 系统边界与心智模型
4. 原理与关键公式/协议
5. 源码路径与调用链
6. 最小可运行实验
7. 观察结果与解释
8. 常见错误与排查
9. 与真实项目的连接
10. 总结与验收问题

## 项目引用规则

- 明确区分当前实现、教学实现、设计方案和未来计划。
- 代码结论引用具体文件或符号，不用项目 README 代替代码事实。
- 易漂移的实现细节记录验证日期或提交。
- 项目不是独立孤岛；每个项目页必须链接回它验证的课程阶段。

## URL 策略

- 新课程入口统一位于 `/curriculum/<stage>/`。
- 旧文章 URL 暂时保留，避免外部链接失效。
- 迁移正文时通过 Hugo `aliases` 保留旧 URL。
- 不允许同一篇内容在两个目录各复制一份；使用单一正文和多个课程入口链接。

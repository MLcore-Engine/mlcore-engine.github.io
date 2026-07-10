---
title: "Go & Systems"
date: 2026-07-10
weight: 4
description: "Go 语言、并发、内存、网络与 Kubernetes 控制器开发底座"
---

# Go & Systems

Go 是我做云原生和平台工程的主要语言。这个栏目不再只是记录语法点，而是围绕系统编程能力组织：并发、内存、网络、接口抽象、错误处理和 Kubernetes client-go 实践。

## 为什么 Go 重要

- Kubernetes、Docker 生态大量核心组件由 Go 编写。
- goroutine/channel/context 很适合写控制循环、后台 worker 和并发 IO。
- interface + struct 的组合适合表达平台工程里的抽象边界。
- 标准库网络、HTTP、pprof、testing 能覆盖大量基础工程需求。

## 推荐阅读顺序

1. [Go 语言基础知识](/golang/foundation/)
2. [byte / character / rune](/golang/byte-character/)
3. [排序与常用数据结构](/golang/sort/)
4. [matrix-golang](/golang/matrix-golang/)
5. 结合项目阅读：[go-listwatch](/projects/go-listwatch/)

## 后续整理方向

- `context.Context` 在控制器和服务生命周期中的用法。
- goroutine 泄漏与优雅退出。
- workqueue、rate limit queue 与 worker 池。
- Go 内存布局、逃逸分析与性能排查。

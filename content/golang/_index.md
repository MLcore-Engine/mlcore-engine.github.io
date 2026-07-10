---
title: "Go & Systems"
date: 2026-07-10
weight: 3
description: "Go 语言、并发、内存、网络与 Kubernetes 控制器开发底座"
---

Go 是云原生和平台工程的主要实现语言。这个栏目不按零散语法点组织，而是围绕系统编程能力：接口抽象、错误处理、并发生命周期、网络服务、测试与 Kubernetes client-go 实践。

## 推荐阅读顺序

1. [Go 语言基础知识](/golang/foundation/)
2. [matrix-golang：矩阵变形与二维数组操作](/golang/matrix-golang/)
3. [go-listwatch：从 LIST/WATCH 到 Informer](/projects/go-listwatch/)

## 草稿整理方向

- 字符编码、`byte` / `rune` / UTF-8 会并入字符串与网络协议笔记。
- `sort` 包会并入算法与标准库实践，不再单独占一个入口。
- 后续需要补 `context.Context`、goroutine 泄漏、worker pool、pprof、testing/benchmark。

## 学习检查点

1. 能解释 slice、map、interface 的常见坑。
2. 能写出带 context 取消、错误回收和优雅退出的并发 worker。
3. 能读懂 client-go Informer、workqueue 和 controller-runtime reconcile 的基本数据流。

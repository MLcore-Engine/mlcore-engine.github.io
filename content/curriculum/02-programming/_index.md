---
title: "02 · 编程语言与算法"
shortTitle: "编程与算法"
description: "用 Go、数据结构和算法建立可验证的系统实现能力"
weight: 20
stage: 2
status: "持续建设"
---

## 这一阶段解决什么

把语言语法提升为系统实现能力：数据怎样表示，状态怎样演化，并发任务怎样退出，复杂度怎样影响真实服务。

## 学习单元

1. Go 类型、接口、错误处理与模块
2. slice、map、字符串和内存语义
3. goroutine、channel、context 和并发控制
4. 哈希、队列、堆、树、图与动态规划
5. 测试、benchmark、pprof 与工程边界

## 当前内容

- [Go 与系统编程](/golang/)
- [算法基础](/algorithm/)
- [动态规划](/algorithm/dynamic-programmnig/)
- [字符串问题](/algorithm/strings/)

## 项目连接

[go-listwatch](/kubernetes/go-listwatch/) 会把接口、goroutine、channel、队列和状态同步放进同一个可运行系统（已并入 [阶段 03 / Kubernetes 专题](/curriculum/03-distributed-systems/)）。

刷题算法留在本阶段，不并入强化学习主线。

## 阶段验收

能实现一个带取消、重试、限速和优雅退出的并发 worker，并解释它的时间与空间复杂度。

---
title: "强化学习章节讲义索引"
---

# 强化学习章节讲义索引

本目录把 `slidesForMyLectureVideos_2024.12.pdf` 的讲义式总结拆成按章节独立的 Markdown 文件，并参考另外两个 PDF 补充核心内容：

- `Book-all-in-one_2024.09.pdf`：补充书稿中的定理、Q&A、理论解释。
- `slidesContinuouslyUpdated_2024.12.pdf`：补充持续更新课件中的扩展内容，尤其是第 8 章值函数近似。

## 文件列表

| 文件 | 内容 |
|---|---|
| `00_课程总览.md` | 全局脉络、章节页码对应、总复习 |
| `01_基本概念.md` | State, action, policy, reward, return, MDP |
| `02_贝尔曼公式.md` | State value, Bellman equation, action value |
| `03_贝尔曼最优公式.md` | Optimal policy, BOE, contraction mapping |
| `04_值迭代与策略迭代.md` | Value iteration, policy iteration, truncated PI |
| `05_蒙特卡洛方法.md` | MC Basic, exploring starts, epsilon-greedy |
| `06_随机近似与随机梯度下降.md` | Robbins-Monro, Dvoretzky theorem, SGD |
| `07_时序差分方法.md` | TD, Sarsa, Expected Sarsa, n-step, Q-learning |
| `08_值函数近似.md` | Linear approximation, projected Bellman error, LSTD, DQN |
| `09_策略梯度方法.md` | Policy gradient theorem, REINFORCE |
| `10_Actor-Critic方法.md` | QAC, A2C, off-policy AC, DPG |

## 使用建议

先读 `00_课程总览.md` 建立全局结构，然后按 1-10 章顺序阅读。每章末尾的“参考另外两个 PDF 的补充核心”是相对原视频版课件的增量内容，适合复习时重点看。

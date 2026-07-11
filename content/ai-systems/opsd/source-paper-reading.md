---
title: "OPSD 源论文精读"
description: "On-Policy Self-Distillation 源文精读笔记"
weight: 20
type: "note"
stage: 6
status: "writing"
source_paths:
  - "/Users/jyxc-dz-0100664/Documents/myproject/on-policy-self-distillation-research/notes/source-paper-reading.md"
---
来源：`/Users/jyxc-dz-0100664/Downloads/On_Policy_Self_Distillation:LLM利用隐式用户反馈定向纠错与持续学习.pdf`
原始链接：https://zhuanlan.zhihu.com/p/2052148485491790036

本文件用于把源文章里的核心论点拆解成"论文式"笔记，便于后续对照原文和论文库。

---

## 0. 文章一句话主张

在 LLM 后训练里，用"看过特权信息的同一个自己"做 teacher，"闭卷的同一个自己"做 student，对 student 自己生成的轨迹做 per-token KL 蒸馏，这就是 On-Policy Self-Distillation (OPSD)。它可以替代或弥补 RLHF/RLVR 的稀疏奖励与粗粒度信用分配，并能消化隐式用户纠错日志。

---

## 1. 知识蒸馏的 3 种范式

| 范式 | Teacher | Student 训练数据 | Loss | 暴露偏差 |
|------|---------|------------------|------|----------|
| Sequence-level KD | teacher | 固定数据集（off-policy） | CE | 显著（student 自回归时偏离 teacher 数据分布） |
| OPD | teacher | student 自己 rollouts（on-policy） | per-token KL（reverse/forward/JSD） | 缓解（student rollouts 即 student 推理分布） |
| OPSD | 自己（带 privileged context） | student 自己 rollouts | per-token KL | 同上 + 解决 mode covering |

### 1.1 Sequence-level KD（硬蒸）

Teacher 采样一批序列，student 在这些序列上做 cross-entropy。

类比：老师讲、学生背。

问题：teacher 采样的序列基本很少覆盖 student 在推理时的真实错误路径，导致 student 自回归时进入 teacher 数据分布之外的区域，误差累积（exposure bias）。

### 1.2 OPD（On-Policy Distillation）

Student 自己 rollout 序列，teacher 对 student 输出的每一个 token 算概率，用 KL 更新。

类比：学生讲、老师逐字纠正。

优点：student 暴露自己的真实错误路径，老师逐 token 纠正。

代表：DeepMind GKD (2306.13649)。演化路径：MiniLLM (reverse-KL) -> GKD (统一 off/on) -> DistiLLM 系列 (skew-KL) -> industrial OPD。

### 1.3 OPSD（On-Policy Self-Distillation）

不再需要一个更强的 teacher，而是"看过特权信息的 student 自己"作为 teacher。

特权信息（privileged information, PI）：
- 数学题的标准答案、关键步骤提示
- 用户后续纠错
- 工具调用的正确方式
- 多轮对话里未来的反馈

类比：开卷考的自己教闭卷考的自己。

直觉：人有"先知"（Generation）和"后觉"（Rationalization）两个能力。后觉通常比先知简单得多。让模型看到答案再写解释，准确率显著高于让它盲猜。

流程：
1. Student 上下文为 `[初始问题 X]`，做 rollout 拿到序列
2. 在序列前插入 hint/PI，重跑一次 teacher 前向拿到 logits
3. 对 student 自己的 token 位置计算 teacher vs student logits 的 KL

本质：利用 LLM 强大的 in-context learning 能力，把 hint 的影响转化为权重改变。

---

## 2. OPSD vs RLVR

### 2.1 RLVR 的痛点

- 一条 token 级推理轨迹（如 200~500 token），最终只得到 1 bit 奖励（对/错）
- 这个标量需要摊到所有 token 上（credit assignment 问题）
- 具体后果：
  - 方差极高，需要大量 rollout 估准 advantage
  - 难题冷启动困难（学生几乎不成功，梯度近零）
  - 错误轨迹里分叉 token 和无辜 token 拿同样的惩罚

### 2.2 OPSD 的对应能力

- 不依赖 reward，直接把 reward 对应的"特权信息"放到 context 里
- 改变 KV 参数，进而改变对原问题答案的概率分布
- 做到逐 token 纠正

类比：OPSD 像是"在已有知识上做分布调整"。

### 2.3 RLVR 和 OPSD 在更新公式上类似

`text
RLVR loss = α * policy_update_with_Reward + β * KL_to_reference
OPSD loss ≈ KL_between(student_θ, self_with_hint_θ)
`

砍掉基于 reward 的策略更新，并把 reference 模块替换为"带 PI 的自己"。

KL 形式可任选：forward KL / reverse KL / JSD。

### 2.4 RLSD（RLVR + Self-Distillation）

直观问题：既然 loss 接近，能否联合使用？

RLSD 的想法：
- RLVR 决定梯度的方向（对错二元信号）
- OPSD 决定梯度的模长（token-level 概率差异）
- PPO 需要额外的 value network 做 per-token credit
- OPSD 仅一次 teacher 前向，近乎免费

### 2.5 SRPO（Sample-Routed Policy Optimization）

不做 loss 层面融合，而是样本级路由：
- 同一 prompt 的不同样本，正确 + 高效 → 走 GRPO（探索拉高上限）
- 错误但有明确报错 → 走 SDPO（logit-level 纠偏）
- loss 层面强行融合会遭遇严重梯度干扰

### 2.6 HDPO（Hybrid Distillation Policy Optimization）

专门针对 GRPO 在难 prompt 上冷启动失败（所有 rollout=0）。
- 每个 step 找出"所有 rollout 都失败"的 prompt
- 给它们赋予 PI，让"开卷"状态下生成 R=1 的轨迹
- 过滤 R=1 的轨迹，通过 OPSD 更新参数

---

## 3. OPSD 相比 RLHF

| 维度 | RLHF | OPSD |
|------|------|------|
| 偏好来源 | 显式人类标注 | 文本评判、隐式用户反馈、纠错 |
| 流程 | 标数据 -> RM -> PPO | 构造 PI context -> KL distillation |
| Credit 分配 | Critic + GAE (per-token advantage) | Teacher per-token 概率分布天然等价 per-token credit |
| 数据成本 | 高（人工打分） | 低（可批量从日志挖） |
| 是否依赖 RM | 是 | 否 |

重要观察：形式上都隐式达成了 per-token credit assignment。

---

## 4. 定向纠错 (Targeted Correction)

场景：模型反复用错工具、盲目试错、风格违规。

RLVR 的局限：能解决但成本高、不能高优先定向解决。
RLHF 的局限：能解决但要补一批人工打分 + 重训 RM。
OPSD 的解法：

构造教师上下文：
```
[初始问题 X] + [模型错误执行信息] + [专家的针对性提示]:
"在调用工具前先查询命令列表。Now given the full conversation, 
how would you replan?"
```

Student 仅有 `[初始问题 X]`，做 decode 拿到轨迹 → Teacher 一次前向拿到分布 → KL 更新 student。

性能/行为改变：
- 只在学生错误的局部 turn 上发生显著 KL/分布变化
- 只在这一 turn 上更新学生权重
- 错误工具调用概率下降，正确路径概率上升

---

## 5. 持续学习 (Continual Learning)

LLM 后训练阶段如何像人一样持续学习新技能？核心障碍：灾难性遗忘。

| 方法 | 是否 On-Policy | 参数变化 | 灾难性遗忘 |
|------|----------------|----------|------------|
| SFT | 否 | 80%+ | 严重 |
| RL | 是 | 5–30% 子网 | 弱 |
| OPD | 是 | 中等 | 弱 |
| OPSD | 是 | 中等 | 极弱（teacher 与 student 同模型、PI 在 context 中） |

OPSD 的局限：
- 新知识分布差异巨大时 on-policy 更新很难生效
- 解决：SFT 一个新专家（允许它遗忘）→ OPD 回主模型 → 主模型学新知识且不灾难性遗忘

Cursor blog 报告的最小代码编辑实验结果：
- SFT Teacher 在 LiveCodeBench 出现明显灾难性遗忘
- RL Teacher 灾难性遗忘弱
- 两者 OPD 回主模型后，两者差异不大，student 都略超 teacher

---

## 6. 数据飞轮

推荐系统的演化：
- 早期：显式 Rating
- 后来：CTR 等隐式反馈为主

对应到 LLM Chatbox：模型有海量隐式用户反馈：
- 用户对模型输出的评价
- 用户对模型的指导（"应当 X，不应当 Y"）
- 用户重试、改写、放弃等行为

OPSD 的天作之合：
```
Teacher context: [问题 X] + [学生错误回答 Y] + [用户后续纠错 Z]
Student context: [问题 X]
```

优势：
- 天然的"相关性门控"：当用户反馈有效时，Teacher 分布显著偏移，梯度强；当反馈是无关噪音时，teacher 分布基本不变，梯度趋零，不更新
- 这种机制天然过滤低质量反馈、避免灾难性遗忘
- 重新后训练的数据飞轮不需要每次都重训 reward model

---

## 7. 待核对 & 待扩展

- 文章里 `2604.02288` 被重复指给 SRPO 和 HDPO；本笔记把 HDPO 的正确 ID 标为 `2603.23871`，需在读全文时再次确认
- 文章给出的"OPSD token 样本效率是 RLVR 的 4-8×"出处需要回到 Self-Distilled Reasoner 全文核对
- Cursor Composer 2.5 blog 中"hint-conditioned self-teacher"模式与 HDPO/SDPO 的关系需要读 Cursor blog 后细化
- DeepSeek V4 多专家 OPD 整合：技术报告原文需要取得并对照


---
title: "OPSD 复现实验计划"
description: "baseline 选择、实验设计与复现步骤"
weight: 40
type: "note"
stage: 6
status: "writing"
source_paths:
  - "/Users/jyxc-dz-0100664/Documents/myproject/on-policy-self-distillation-research/projects/reproduction-plan.md"
---
本文档是本项目的实验蓝图。每个实验至少包含：**目标 / 数据 / 关键代码 / 评测 / 期望发现 / 失败预案**。

> 算力假设：本机通常为 4×H100 或类似预算；如算力有限，可降级到 Qwen3-1.7B / 0.5B 或 LoRA 训练。

---

## Experiment A. 跑通 Self-Distilled Reasoner 复现

**目标**：把 OPSD 原始论文 (2601.18734) 在自己机器上复现，作为本项目最小可运行 baseline。

**数据**：
- 数学推理：MATH、GSM8K、AIME24/25、HMMT25
- 评测：lm-evaluation-harness + math-verify

**关键代码**：
- https://github.com/siyan-zhao/OPSD
- Qwen3-1.7B / Qwen3-4B base
- TRL GOLD trainer

**评测**：
- pass@1 / pass@8 / avg tokens per correct answer
- 与 GRPO baseline 对比

**期望发现**：
- OPSD 同样准确率下 token 效率显著更高
- KL clipping 对稳定训练不可缺

**失败预案**：
- H100 不够 → 用 Qwen3-0.6B 或 LoRA
- Out of memory → 减小 batch / 启用 gradient checkpointing

**输出**：
- `projects/siyan-opsd/notes.md`
- 训练曲线对比图（保存到 `projects/siyan-opsd/plots/`）

---

## Experiment B. OPD/OPSD 在数学推理上 vs GRPO

**目标**：在同一 baseline（Qwen3-1.7B）与同一评测（MATH-500 / AIME）下，对比 GRPO / OPSD / SRPO。

**算法对照**：
- GRPO baseline（已知）
- OPSD (2601.18734)
- SRPO (2604.02288) 正确样本→GRPO，失败样本→SDPO
- HDPO (2603.23871) cliff-prompt 强化

**关键代码**：
- verl + rLLM trainer
- siyan-zhao/OPSD as reference

**评测**：
- pass@k at k=1,4,8
- avg tokens per correct answer
- 崩塌曲线（late training collapse）

**期望发现**：
- OPSD 早期效率高但后期可能不稳
- SRPO / HDPO 综合表现最佳

**输出**：
- `projects/rlvr-sd-ablation/notes.md`
- 一张总表 + 三条曲线（train reward、eval pass@1、avg tokens）

---

## Experiment C. 隐式反馈日志 → Hint-conditioned Self-Teacher

**目标**：搭建端到端"OPSD 数据飞轮"原型。

**数据**：
- 模拟用户反馈日志：玩具编程助手场景，记录 `问题 X` / `学生错误 Y` / `用户纠错 Z`
- 数据规模：起步 2k–5k 条

**方法**：
1. 构造 hint template：`[X] + [Y_err] + [Z_correction] + "Given the full conversation, replan."`
2. Student context: `[X]`
3. KL distillation on student's rollout

**评测**：
- 错例修复率：纠错后是否变成正确
- 不遗忘率：在 base benchmark（如 MATH-500）的退化

**关键代码**：
- 基于 TRL SDPO trainer 自定义 hint-conditioned self-teacher

**期望发现**：
- PI 有效时 student 显著改正
- PI 无效时梯度近零（自动门控）
- 在多任务 base 上不灾难性遗忘

**输出**：
- `projects/hint-conditioned-teacher/notes.md`
- 一份数据合成管线代码

---

## Experiment D. 持续学习微实验

**目标**：验证 OPSD / SDFT 抗遗忘能力。

**方法**：
1. 选 base model：Qwen3-4B
2. 任务 A（数学）→ 训练并评测
3. 任务 B（编程）→ 用 SFT / SDFT / OPSD 三种方法训练
4. 复评任务 A、B 的能力

**期望发现**：
- SFT 对任务 A 灾难性遗忘显著
- SDFT / OPSD 对任务 A 退化极小

**输出**：
- `projects/continual-learning-prototype/notes.md`

---

## Experiment E. RLSD 算法复现

**目标**：复现"RLVR 决定梯度方向 + OPSD 决定梯度模长"的协同。

**论文**：2604.03128

**关键**：
- 同一 batch：先 GRPO 算 advantage 更新
- 同一 batch：再做 KL(student || student_with_hint) distillation
- 把这两项加权求和

**评测**：与单独 GRPO / 单独 OPSD 对比 pass@1 + 训练稳定性

**输出**：
- `projects/rlsd-reproduction/notes.md`

---

## 实验优先级

| 优先级 | 实验 | 理由 |
|--------|------|------|
| P0 | A | 必须有 baseline |
| P0 | C | 直接命中用户方向（隐式反馈→PI→KL） |
| P1 | B | RLVR/OPSD 合流判断 |
| P1 | E | RLSD 算法复现简单、信号强 |
| P2 | D | 长期任务，需要充裕算力 |

---

## 资源对接

- vLLM rollout：TRL / verl / rLLM 都有原生支持
- 数据合成：建议先用 LLM 作为"学生"采集自身错误，再用 GPT-4 级或自有强模型生成纠错；可以全 self-play
- 评测：lm-evaluation-harness + math-verify


---
title: "OPSD 学习路线"
description: "OPD/OPSD/RLVR Self-Distillation 分阶段学习路线"
weight: 10
type: "note"
stage: 6
status: "writing"
source_paths:
  - "/Users/jyxc-dz-0100664/Documents/myproject/on-policy-self-distillation-research/notes/learning-roadmap.md"
---
建议分 5 个阶段推进，每个阶段都给"读什么 + 跑什么 + 输出什么"。本路线参考本项目的 `surveys/literature-map.md`。

---

## Stage 0. 背景巩固（2 周）

### 读

- Hinton 2015 KD 论文
- Sanov distillation 笔记（任一综述）
- OpenAI 2024 o1-style RLVR 综述
- DeepSeekMath (2402.03300) GRPO 论文
- Prabhakar 2024 PPO / GAE 笔记

### 跑

- 在 trl 或 minigrpo 里跑通一个最小 GRPO（数玩具环境）

### 输出

- `notes/background-prereqs.md`：用自己话重新讲一次 SFT / DPO / PPO / GRPO 的目标函数

---

## Stage 1. OPD 范式（1 周）

### 读

- 2306.13649 GKD
- 2306.08543 MiniLLM
- 2402.03898 DistiLLM
- 思辨：off-policy exposure bias 是什么

### 跑

- 跑 `nano-opd` (Athe-kunal/nano-opd)：
  - 选定一个小模型（Qwen3-1.7B 或类似）
  - teacher 固定 → student rollout → per-token KL
  - 测一个 toy task（算术 / GSM8K 子集）

### 输出

- `notes/opd-foundations.md`：亲手画一遍 on-policy vs off-policy 数据分布图
- `projects/opd-toy-experiment/notes.md`：你的实验记录

---

## Stage 2. OPSD 核心论文精读（1–2 周）

### 读

- 2601.18734 Self-Distilled Reasoner（OPSD 算法原理 + 数学推理实验）
- 2601.19897 SDFT（持续学习）
- 2602.04942 π-Distill + agentic OPSD
- 2605.11182 Many Faces of OPD（失败模式）
- 2606.07082 On the Geometry of OPD（参数空间解释）

### 跑

- clone https://github.com/siyan-zhao/OPSD
- 4×H100 跑通 Qwen3-1.7B 数学（15 min）
- 对比 vllm rollout / TRL GOLD trainer 的关键代码段

### 输出

- `notes/opsd-math-foundations.md`：把 OPSD 写成 forward pass × 2 + KL(p_t || p_s) 的简洁推导
- `notes/opsd-in-context-vs-weight.md`：解释 PI 在 context 里如何被转化为权重变化
- `projects/siyan-opsd/notes.md`：实验记录

---

## Stage 3. RLVR + Self-Distillation 融合（2 周）

### 读

- 2601.20802 SDPO
- 2604.03128 RLSD
- 2604.02288 SRPO
- 2603.23871 HDPO
- 2605.19436 CEPO
- 2605.10781 RLRT (Rebellious Student)

### 跑

- 在 verl 上跑通 SDPO 训练 pipeline
- 设计一个 ablation：GRPO / SDPO / SRPO 在同一基准（math，e.g. MATH-500）
- 收集曲线对比

### 输出

- `surveys/opsd-rlvr-fusion.md`：写一篇"算法地图"对比表
- `projects/srpo-ablation/notes.md`：实验记录

---

## Stage 4. 隐式反馈与定向纠错（2–3 周）

### 读

- Cursor Composer 2.5 blog
- 2605.17873 HINT-SD
- 2605.19447 What and When to Distill
- 2606.11559 HERA
- 2606.07000 PTD-PO (multimodal version)
- 2606.08432 TRD

### 跑

- 收集小型"模拟用户反馈"日志：
  - 编程助手场景，错误工具调用 → 后续纠错
  - 数学题场景，错误推理 → 后续 hint
- 构造 hint template
- 跑 hint-conditioned self-teacher 训练
- 评测：错例修复率、不遗忘其他任务的能力

### 输出

- `notes/implicit-feedback-distillation.md`：把"用户纠错日志 -> PI -> KL distillation"流程完整写下
- `projects/hint-conditioned-teacher/notes.md`：实验记录 + 代码位置

---

## Stage 5. 持续学习与数据飞轮（长期）

### 读

- 2601.19897 SDFT
- 2603.16856 OEL
- 2602.12275 OPCD
- 2605.16865 MixSD
- 2605.27186 MAIGO
- 2604.15794 SD-Recovery
- 2505.11711 RL Finetunes Small Subnetworks
- 2605.22731 States, Not Tokens
- 2606.05152 DistIL (forward CE 严格更好)
- 2606.10334 Visual-SDPO
- 2607.01763 Denser ≠ Better（SDPO/OPSD 在持续后训练中的失败边界）
- Trajectory.AI blog: Scaling SDPO

### 跑

- 设计一个长期任务：
  - 任务 A 训练 → 测遗忘率
  - 任务 B 训练（用 SDFT / SDPO / GRPO）→ 测遗忘率
  - 横向对比 SFT baseline，并单独记录 SDPO 是否出现更大参数漂移、响应漂移、格式 artifact 自增强
- 注意 baseline curriculum 与算力预算匹配

### 输出

- `notes/continual-learning-and-catastrophic-forgetting.md`
- `projects/continual-learning-prototype/notes.md`
- `reading-log/2607.01763-Denser-neq-Better-Limits-of-On-Policy-Self-Distillation-for-Continual-Post-Training.md`

---

## Stage 6. 机制层自改进与 Agentic Autoresearch（旁支，长期）

### 读

- 2603.23420 Bilevel Autoresearch: Meta-Autoresearching Itself
- AgentLoop / StepForge 数据飞轮文档
- Meta-Harness / Continual Harness / SkillEvolver / SkillOpt 等 harness/skill/workflow 自改进工作

### 跑

- 设计一个机制层 vs 权重层对比实验：
  - A. 不改
  - B. Prompt/Skill patch
  - C. Dataset + SFT
  - D. SDPO / OPSD
  - E. Mechanism patch + SDPO
- 在同一 hardcase set 上比较 hardcase 修复率、regression rate、latency/cost、格式 artifact、自增强噪声。

### 输出

- `notes/bilevel-autoresearch/README.md`：机制层自改进独立章节
- `projects/mechanism-level-optimization-router-design.md`：把 BadCase 路由到 prompt/skill/evaluator/workflow/training 的设计

---

## 工具与代码环境

- vLLM：rollout 引擎
- SGLang：备选 rollout 引擎
- TRL (Hugging Face)：最小代码路径
- verl (volcengine)：工业级基线
- OpenRLHF：吞吐优化
- NeMo-RL (NVIDIA)：多教师
- MS-Swift：SFT 阶段
- rLLM：训练后端可选
- LoRA / 全参：先 LoRA，再全参

## 推荐 awesome 列表

- https://github.com/chrisliu298/awesome-on-policy-distillation
- https://github.com/Masoudjafaripour/Awesome-On-Policy-Post-Training-for-LLMs
- https://github.com/opendilab/awesome-RLVR
- https://github.com/thinkwee/AwesomeOPD
- https://github.com/rdi-berkeley/awesome-RLVR-boundary

## 推荐博客（先读一遍）

- https://thinkingmachines.ai/blog/on-policy-distillation/
- https://siyan-zhao.github.io/blog/2026/opsd/
- https://cursor.com/blog/composer-2-5
- https://trajectory.ai/field-notes/scaling-sdpo
- https://louieworth.github.io/blog/opd_reflection/
- https://x.com/willccbb/status/2050038277454143918
- https://x.com/ben_burtenshaw/status/2062541534994555302
- https://www.notion.so/On-Policy-Distillation-Theory-Practice-in-Model-Merging-2f44795a3e8b801cbedee2c96a23c788

## 推荐视频

- Rishabh Agarwal: *Magic of LLM Distillation*: https://www.youtube.com/watch?v=O1AR4iL30mg

---

## 优先级备忘

- **第一必看**: GKD (2306.13649) + OPSD (2601.18734)
- **第二必看**: SDFT (2601.19897) + SDPO (2601.20802)
- **第三必看**: Cursor Composer 2.5 blog + Many Faces (2605.11182)
- **新增反方必看**: Denser ≠ Better (2607.01763) —— 不要默认把 dense SDPO/OPSD 当成持续后训练稳定器
- 之后才进入 RLVR + SD 融合（SRPO/RLSD/HDPO/CEPO）

## 反方/陷阱阅读

- 2605.11182 — 指出 OPSD 何时失效
- 2606.11709 — privilege-induced style drift
- 2606.07082 — subspace locking（参数几何）
- 2607.01763 — Denser ≠ Better：SDPO 在持续后训练里可能比 GRPO 更遗忘、更漂移，dense token-level self-distillation 会放大格式 artifact
- Louie Worth 博客 — "Promise, Pitfalls, Prospects" 失败机制三件套


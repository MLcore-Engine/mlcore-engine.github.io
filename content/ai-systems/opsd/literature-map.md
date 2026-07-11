---
title: "OPSD 文献地图"
description: "OPD/OPSD/RLVR 相关论文地图与方向判断"
weight: 30
type: "note"
stage: 6
status: "writing"
source_paths:
  - "/Users/jyxc-dz-0100664/Documents/myproject/on-policy-self-distillation-research/surveys/literature-map.md"
---
本文件按主题把所有关键论文组织起来，每篇论文给出：arXiv ID / 标题 / 作者 / 日期 / 与本方向的关系 / 工程入口。

---

## 0. 三层结构

我把相关文章分成三层：

1. **核心层 (Foundations)**：不可绕过的基础论文
2. **演化层 (Evolutions)**：OPSD/OPD 在不同场景的变体
3. **应用与工业层 (Applications & Industry)**：在 agent / 多模态 / 数据飞轮中的落地

---

## 1. 核心层 Foundations

### 1.1 Sequence-level KD 时代

- Hinton et al., 2015. *Distilling the Knowledge in a Neural Network*. (奠基)
- Sanh et al., 2019. *DistilBERT* (BERT distillation)

### 1.2 LLM 上的 OPD 奠基

| arXiv ID | 标题 | 作者 | 日期 | 关系 |
|----------|------|------|------|------|
| **2306.13649** | On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes | Rishabh Agarwal et al. (DeepMind) | 2023-06-23 | **GKD** 的原始论文。学生自采样 + 教师 token 级监督，引入多种散度。 |

### 1.3 MiniLLM / DistiLLM 系列

- Gu et al., 2023. **MiniLLM** (2306.08543) — reverse-KL 用于生成式 LM；OPD 命名起源之一。
- Jung et al., 2024. **DistiLLM** (2402.03898) — skew-KL + 自适应 off-policy 采样。ICML 2024。
- DistiLLM-2 (2503.07067) — 改进的策略自适应 OPD。

### 1.4 OPSD 奠基

| arXiv ID | 标题 | 作者 | 日期 | 关系 |
|----------|------|------|------|------|
| **2601.18734** | Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models | Siyan Zhao, Zhihui Xie, Mengchen Liu, Jing Huang, Guan Pang, Feiyu Chen, Aditya Grover | 2026-01-26 | **OPSD 核心论文**。同一模型，student 看问题、teacher 看 GT 推理。 |
| **2601.19897** | Self-Distillation Enables Continual Learning | Idan Shenfeld, Mehul Damani, Jonas Hübotter, Pulkit Agrawal | 2026-01-27 | **SDFT**：把 demonstration-conditioned self-teacher 当唯一 teacher，顺序学习多技能不遗忘。 |
| **2602.04942** | Privileged Information Distillation for Language Models | Emiliano Penaloza et al. | 2026-02-04 | **π-Distill + agentic OPSD**：multi-turn agent 的 PI 蒸馏。 |

### 1.5 RLVR 奠基

- DeepSeekMath (2024.02) — 提出 **GRPO**。
- OpenAI 2024 o1 / R1 / TTRL 系列 — RLVR 的工业化。
- Lightman et al., 2023. (2305.20050) — PRM 基础。

### 1.6 关键反方/反思

| arXiv ID | 标题 | 关系 |
|----------|------|------|
| **2605.11182** | The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes | 大规模实证指出 OPSD 仅当 PI 是"共享潜规则"（system prompt/alignment）时稳定；当 PI 是 instance-specific 时失效。 |
| **2606.11709** | RLCSD: Reinforcement Learning with Contrastive On-Policy Self-Distillation | 提出 privilege-induced style drift；用 contrastive hint 压制 style shift。 |
| **2606.07082** | On the Geometry of On-Policy Distillation | 参数空间分析：OPD 比 SFT 更新更少、更偏离主方向，比 RLVR 受约束更松；"subspace locking"。 |
| **2607.01763** | Denser ≠ Better: Limits of On-Policy Self-Distillation for Continual Post-Training | 直接反驳“on-policy self-distillation 默认缓解遗忘”的乐观假设；dense SDPO 在持续后训练中更容易遗忘/漂移/collapse，而 GRPO 更保守。 |

---

## 2. 演化层 Evolutions

### 2.1 RLVR + Self-Distillation 融合

| arXiv ID | 标题 | 关系 |
|----------|------|------|
| **2601.20802** | Reinforcement Learning via Self-Distillation | **SDPO** 原始论文。把 tokenized 反馈当 privileged context，sample efficiency 显著优于 RLVR。 |
| **2604.03128** | Self-Distilled RLVR | **RLSD**：用 RLVR 决定梯度方向，用 OPSD 决定模长。 |
| **2604.02288** | Unifying Group-Relative and Self-Distillation Policy Optimization via Sample Routing | **SRPO**：correct → GRPO；failed → SDPO。 |
| **2603.23871** | HDPO: Hybrid Distillation Policy Optimization via Privileged Self-Distillation | 专门救 cliff prompt：所有 rollout=0 的题目 → 给 PI → R=1 → OPSD 更新。 |
| **2605.19436** | CEPO: RLVR Self-Distillation using Contrastive Evidence Policy Optimization | 构造 wrong-answer teacher（rejected rollouts），contrastive per-token 证据。 |
| **2605.10781** | RLRT (Rebellious Student): Reversing Teacher Signals for Reasoning Exploration | 反向用 self-distillation signal：强化 student 自发选择但 teacher 不会选的 token。 |

### 2.2 Privileged Information 不同来源

| arXiv ID | 标题 | 关系 |
|----------|------|------|
| **2604.14054** | π-Play — Privileged Self-Distillation | 用 Examiner 构造题目的过程作为 PI 上下文，密集学生监督。 |
| **2606.07000** | PTD-PO: Privileged Tutoring Distillation for Multimodal Policy Optimization | "教路不教答案"：构造结构化 privileged hints（spatial attention + 中间推理）。 |
| **2606.00755** | TS-OPSD: Internalize the Temperature | 把 high-temperature 蒸馏进参数，作为 RL 训练的"政策再加热器"。 |
| **2605.12400** | OGLS-SD: OPSD with Outcome-Guided Logit Steering | 用 verifiable outcome reward 反向纠正 teacher logits 中 self-reflection 引入的偏差。 |

### 2.3 OPSD 在 Agent / Coding / Tool Use

| arXiv ID | 标题 | 关系 |
|----------|------|------|
| **2605.17873** | HINT-SD: Targeted Hindsight Self-Distillation | 在失败相关 action span 上做 reverse-KL 自蒸馏，feedback-conditioned self-teacher。 |
| **2605.19447** | What and When to Distill: Selective Hindsight | 用后视 log-prob 差距做优势 reweight。 |
| **2606.11559** | HERA: Hindsight-Enhanced Reflection | 多轮 credit-aligned dense feedback。 |
| **2603.01683** | SPoT: Surgical Post-Training | 黑箱 oracle 把学生失败编辑成 proximal rollout，再做奖励蒸馏。 |
| **2605.19433** | Backtracking When It Strays (MOTAB) | 把走偏的 student rollout 回退到上一个安全状态让教师纠错。 |
| **2606.08432** | Trajectory-Refined Distillation (TRD) | 失败 rollout 在 on-policy 支持内先让教师修订，再蒸馏。 |
| **2605.22511** | Search-E1: Self-Distillation Drives Self-Evolution in Search-Augmented Reasoning | vanilla GRPO 与 OPSD 交替即可让 search agent 自我进化，无需 PRM / tree search / 手工奖励。 |
| **2606.29502** | UCOB: Credit-Aware On-Policy Bidirectional Self-Distillation | Agentic 技能记忆；ALFWorld +23.5、WebShop +18.0 over SOTA。 |
| **2602.23008** | Hindsight-Enhanced EMOP²/EMPO² | 把"记忆提示条件"的 off-policy 蒸馏进无提示的策略。 |

### 2.4 Cross-Token / 多教师 / 工业级

| 资源 | 标题 | 关系 |
|------|------|------|
| HF GOLD | On-Policy Distillation across tokenizers | TRL/NeMo-RL 跨 tokenizer OPD 工业实践。 |
| 2402.12030 | ULD: Universal Logit Distillation | 跨家族 OPD 基础。 |
| **2601.02780** | MiMo-V2-Flash MOPD | 多教师 OPD 作为 post-training 阶段。 |
| **2602.15763** | GLM-5 | 跨阶段 on-policy 蒸馏恢复早期能力。 |
| **2603.19220** | Nemotron-Cascade 2 | Cascade RL + 多领域 on-policy 蒸馏。 |
| **2602.06570** | Baichuan-M3 | Task RL → offline 蒸馏 → 多教师 OPD。 |
| **2603.27703** | KAT-Coder-V2 | 5 个领域专家 agent → 统一模型 via OPD。 |

### 2.5 Continual Learning 方向

| arXiv ID | 标题 | 关系 |
|----------|------|------|
| **2603.16856** | OEL — Online Experience Learning | 把部署轨迹蒸馏进权重。 |
| **2602.12275** | OPCD — On-Policy Context Distillation | 把 prompt 蒸馏进权重。 |
| **2605.16865** | MixSD | 混合自蒸馏应对持续学习中的分布漂移。 |
| **2605.27186** | MAIGO | 持续学习 + 多轮 agent 的 OPD 框架。 |
| **2606.11627** | NCA | 上下文条件化的持续学习。 |
| **2607.01763** | Denser ≠ Better | 持续后训练反方证据：SDPO 仅在 teacher targets 稳定且 token-level supervision 可靠时适合加速域内专精，不应默认作为抗遗忘稳定器。 |
| **2604.15794** | SD-Recovery | 自蒸馏恢复灾难性遗忘能力。 |

---

## 3. 应用与工业层 Applications & Industry

### 3.1 Cursor Composer 2.5 — Targeted RL with textual feedback

- Blog: https://cursor.com/blog/composer-2-5
- 核心：构造 targeted hint（特权信息）插入局部上下文当作 teacher；用原始上下文的 policy 当 student；加一项 on-policy distillation KL loss。
- 工程基础设施：Sharded Muon optimizer + Dual Mesh HSDP。

### 3.2 DeepSeek V4 — 多专家 OPD 整合

- 技术报告：https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro
- 模式：domain-expert SFT+GRPO → unified model consolidation via OPD。

### 3.3 其他公开"自蒸馏 + 后训练"工业实践

- Qwen3 Technical Report (2505.09388) — strong-to-weak 蒸馏
- MiniMax-M2.5 / Kimi-K2.5 / Qwen3-Coder-Next TorchSpec (投机解码蒸馏)
- MAI-Thinking-1 — 自蒸馏恢复 RL 崩溃或刷新基策略
- Nemotron 3 Ultra — 迭代 MOPD
- MobileLLM-R1.5 — 最后阶段 on-policy KD 作为主改进
- KAT-Coder-V2 — 5 个领域专家 agent → 统一模型 via OPD

### 3.4 Bilevel Autoresearch — 机制层自改进旁支

| arXiv ID | 标题 | 关系 |
|----------|------|------|
| **2603.23420** | Bilevel Autoresearch: Meta-Autoresearching Itself | 不是 OPSD 核心算法论文，而是 agentic self-improvement / mechanism-level self-improvement 旁支。它把 trace 反馈用于改进未来搜索机制本身，例如动态生成 Tabu Search / Bandit / Orthogonal Exploration 机制。对 StepForge 的 Optimization Router、Mechanism Registry、Validate-and-Revert、Gate/Rollback 设计有直接启发。 |

本地章节：`notes/bilevel-autoresearch/README.md`。

---

## 4. 跨文献主轴总结

| 主轴 | 核心问题 | 关键论文 |
|------|----------|----------|
| 算法统一 | OPSD/RLVR 该不该融合？怎么融合？ | 2604.03128 (RLSD), 2604.02288 (SRPO), 2603.23871 (HDPO), 2605.19436 (CEPO) |
| 失败模式 | OPSD 在哪些 setting 下崩？ | 2605.11182 (Many Faces), 2606.11709 (RLCSD), 2606.07082 (Geometry), 2607.01763 (Denser ≠ Better) |
| 隐式反馈 | 用户日志如何转 PI？ | 2605.17873 (HINT-SD), 2605.19447 (Selective Hindsight), 2606.11559 (HERA) |
| 持续学习 | OPSD 怎么抗遗忘？ | 2601.19897 (SDFT), 2605.27186 (MAIGO), 2606.08432 (TRD), 2607.01763 (SDPO-CL 反例) |
| 多模态 / 多专家 | PI 形式变体会带来什么？ | 2606.19327 (rubric SD), 2606.19120 (ViGOS), 2601.02780 (MOPD) |
| 工业实践 | 大模型团队如何用 OPD/OPSD？ | DeepSeek V4, Qwen3, GLM-5, Cursor Composer 2.5 |
| 机制层自改进 | Agent 如何从 trace 中改进未来搜索/优化机制，而不只是改权重？ | 2603.23420 Bilevel Autoresearch |

---

## 5. 检索元信息

- 检索方式：先通过 arXiv export API 拉 ID；api 限流时改读 html；后续由 subagent 复核。
- 关键 awesome 索引：
  - https://github.com/chrisliu298/awesome-on-policy-distillation
  - https://github.com/Masoudjafaripour/Awesome-On-Policy-Post-Training-for-LLMs
  - https://github.com/opendilab/awesome-RLVR
  - https://github.com/thinkwee/AwesomeOPD
- 所有 ID 已与 arXiv 解析对账，无虚构。


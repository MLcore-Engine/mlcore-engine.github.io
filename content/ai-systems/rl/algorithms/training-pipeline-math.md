---
title: "训练全流程：数学与代码"
description: "Pretrain/SFT/DPO/PPO/GRPO 全流程数学与代码对照"
weight: 50
type: "deep-dive"
stage: 6
status: "writing"
source_paths:
  - "/Users/jyxc-dz-0100664/Documents/myproject/minimind/docs/full_training_pipeline_math_and_code.md"
---
本文是面向你当前学习路径的“一份打通文档”，把 `pretrain -> sft -> dpo -> grpo -> ppo` 串成一条连续主线。  
目标是同时回答四个问题：

1. 每个阶段在优化什么（目标函数）  
2. 公式怎么从直觉推到可实现形式（关键推导）  
3. 代码里到底在哪实现（入口、loss、训练循环）  
4. 数据集长什么样（字段、mask、输入输出）

---

## 1. 全局脉络与结构

### 1.1 权重继承主线

`none -> pretrain -> full_sft -> (dpo | grpo | ppo_actor)`

- `pretrain`：学通用语言建模能力
- `full_sft`：学“按聊天模板回答”
- `dpo`：用偏好对直接拉开好坏回答
- `grpo`：在线采样，多回复组内相对优化（无 critic）
- `ppo`：在线采样，actor-critic 联合优化

### 1.2 统一系统结构图

```mermaid
%%{init: {'themeVariables': {'fontSize': '20px'}}}%%
flowchart TB
    pretrainData[pretrain_jsonl_text] --> pretrainTrain[train_pretrain.py]
    sftData[sft_jsonl_conversations] --> sftTrain[train_full_sft.py]
    dpoData[dpo_jsonl_chosen_rejected] --> dpoTrain[train_dpo.py]
    rlaifData[rlaif_jsonl_prompt] --> grpoTrain[train_grpo.py]
    rlaifData --> ppoTrain[train_ppo.py]

    pretrainTrain --> pretrainWeight[pretrain_weight]
    pretrainWeight --> sftTrain
    sftTrain --> sftWeight[full_sft_weight]
    sftWeight --> dpoTrain
    sftWeight --> grpoTrain
    sftWeight --> ppoTrain

    dpoTrain --> dpoWeight[dpo_weight]
    grpoTrain --> grpoWeight[grpo_weight]
    ppoTrain --> ppoWeight[ppo_actor_weight]

    subgraph sharedCore [SharedCore]
      lmModel[MiniMindForCausalLM]
      dataModule[dataset_lm_dataset_py]
      rolloutEngine[rollout_engine_py]
      rewardModel[LMForRewardModel]
    end

    pretrainTrain -.shared.-> lmModel
    sftTrain -.shared.-> dataModule
    grpoTrain -.shared.-> rolloutEngine
    ppoTrain -.shared.-> rewardModel
```

---

## 2. 统一数学记号与共用机制

为便于跨阶段对齐，统一记号如下：

- 序列：`x = (x_1, ..., x_T)`
- 模型策略：$\pi_\theta$
- 参考策略：$\pi_ref$
- token logprob：$log \pi_\theta(a_t|s_t)$
- 掩码：`m_t in {0,1}`（只在有效监督位为 1）
- 忽略标签：`-100`（传给 `F.cross_entropy(..., ignore_index=-100)`）

共用代码锚点：

- 模型主干与 CE：`model/model_minimind.py`
- 数据集与 mask：`dataset/lm_dataset.py`
- 训练基础设施：`trainer/trainer_utils.py`
- 在线 rollout：`trainer/rollout_engine.py`

---

## 3. 阶段一：Pretrain（NTP 语言建模）

### 3.1 优化目标

预训练是标准 next-token prediction（最大似然）：

\[
\mathcal{L}_{pretrain}(\theta)
= - \mathbb{E}_{x \sim D}\sum_{t=1}^{T-1}\log\pi_\theta(x_{t+1}\mid x_{\le t})
\]

### 3.2 推导到代码形式

1. 链式分解：`p(x)=prod_t p(x_t|x_<t)`  
2. 取负对数并求期望得到 token 级 CE 求和  
3. 代码里用“左输入右标签”实现：`logits[..., :-1, :]` 对 `labels[..., 1:]`

落地代码：

- 前向 CE：`model/model_minimind.py` 的 `MiniMindForCausalLM.forward`
- 训练循环：`trainer/train_pretrain.py` 的 `train_epoch`

关键实现式：

\[
\mathcal{L}
= \operatorname{CE}(\text{logits}_{:,0:T-1,:},\ \text{labels}_{:,1:T},\ \text{ignore\_index}=-100)
\]

此外还叠加了 MoE 辅助损失：

\[
\mathcal{L}_{total} = \mathcal{L}_{ce} + \mathcal{L}_{aux}
\]

---

## 4. 阶段二：SFT（带掩码的监督微调）

### 4.1 本质变化

SFT 与 pretrain 的模型和 CE 形式几乎完全一致，核心变化是 **labels 只在 assistant 回复区间有效**，其余置为 `-100`。

### 4.2 公式

\[
\mathcal{L}_{sft}(\theta)
= -\sum_t m_t \log \pi_\theta(y_t \mid y_{<t})
\]

其中 `m_t=1` 仅在 assistant span 内。

### 4.3 推导到实现

- `SFTDataset.generate_labels` 在 `dataset/lm_dataset.py` 中根据
  - `bos_id = tokenizer("<bos>assistant\n")`
  - `eos_id = tokenizer("<eos>\n")`
  提取 assistant 段并回填 labels
- 训练仍调用 `model(input_ids, labels=labels)`，由 CE 自动跳过 `-100`

入口代码：

- `trainer/train_full_sft.py`

---

## 5. 阶段三：DPO（直接偏好优化）

### 5.1 从偏好概率到 DPO loss

给定 `(y_w, y_l)`（chosen / rejected）：

\[
\Delta_\theta = \log\pi_\theta(y_w|x)-\log\pi_\theta(y_l|x)
\]
\[
\Delta_{ref} = \log\pi_{ref}(y_w|x)-\log\pi_{ref}(y_l|x)
\]

DPO 目标写为：

\[
\mathcal{L}_{dpo} = -\log \sigma\big(\beta(\Delta_\theta-\Delta_{ref})\big)
\]

直觉：当策略模型比参考模型更偏向 chosen（`Delta_theta - Delta_ref` 更大）时，损失更小。

### 5.2 与代码逐项对应

- `trainer/train_dpo.py::dpo_loss`
  - 先按 mask 求 token logprob 和
  - 再拆 batch 前半 chosen、后半 rejected
  - 最后 `-F.logsigmoid(beta * logits)`
- 总损失：`dpo_loss + aux_loss`

### 5.3 数据构造关键

`DPODataset` 输出 6 个张量：

- `x_chosen, y_chosen, mask_chosen`
- `x_rejected, y_rejected, mask_rejected`

其中 `mask_*` 来自 `generate_loss_mask`，只覆盖 assistant 段。

---

## 6. 阶段四：GRPO（组内相对策略优化）

### 6.1 结构特点

- 每个 prompt 生成 `G=num_generations` 个回复
- 不训练 critic，仅靠组内相对奖励构造优势
- 使用 ref 模型做 KL 正则

入口：`trainer/train_grpo.py`，rollout 由 `trainer/rollout_engine.py`

### 6.2 组内标准化优势

对同一 prompt 的组内奖励 `r_i`：

\[
A_i = \frac{r_i-\mu_g}{\sigma_g + \epsilon}
\]

其中 `mu_g, sigma_g` 是组内均值与标准差。

### 6.3 核心损失（两种）

先定义比率：

\[
\rho_t = \exp(\log\pi_\theta - \log\pi_{old})
\]

KL 采用 k3 形式（逐 token）：

\[
KL_t \approx \exp(\log\pi_{ref}-\log\pi_\theta)-(\log\pi_{ref}-\log\pi_\theta)-1
\]

1) `loss_type=grpo`（clip 风格）：

\[
\mathcal{L}_{policy}
= -\min(\rho_t A,\ \text{clip}(\rho_t,1-\epsilon,1+\epsilon)A) + \beta KL_t
\]

2) `loss_type=cispo`（代码默认）：

\[
\mathcal{L}_{policy}
= -(\bar\rho_t A \log\pi_\theta - \beta KL_t),\quad
\bar\rho_t=\text{clamp}(\rho_t,\max=\epsilon_{high})
\]

最后对 completion mask 做长度归一化求均值。

---

## 7. 阶段五：PPO（Actor-Critic + GAE）

### 7.1 模型角色

- Actor：`MiniMindForCausalLM`
- Critic：`CriticModel`（`value_head` 输出逐 token value）
- Ref：冻结，约束 KL
- Reward：冻结，打句级分

入口：`trainer/train_ppo.py`

### 7.2 GAE 推导主线

令 token 级 TD 残差：

\[
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
\]

GAE：

\[
A_t = \sum_{l=0}^{\infty}(\gamma\lambda)^l \delta_{t+l}
\]

回报目标：

\[
\hat R_t = A_t + V(s_t)
\]

代码实现中，从后向前递推 `lastgaelam`。

### 7.3 PPO-Clip 策略损失

\[
\rho_t = \exp(\log\pi_\theta - \log\pi_{old})
\]
\[
\mathcal{L}_{clip}
=
-\mathbb{E}\left[\min(\rho_t A_t,\ \text{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)\right]
\]

### 7.4 Value clip 与 KL 正则

值函数 clip：

\[
\mathcal{L}_{vf}
= \frac{1}{2}\max\left((V-\hat R)^2,\ (\text{clip}(V,V_{old}-\epsilon_v,V_{old}+\epsilon_v)-\hat R)^2\right)
\]

Ref KL（k3）：

\[
\mathcal{L}_{kl}
= \beta\left[\exp(\log\pi_{ref}-\log\pi_\theta)-(\log\pi_{ref}-\log\pi_\theta)-1\right]
\]

总损失：

\[
\mathcal{L}_{ppo}
= \mathcal{L}_{clip}+c_v\mathcal{L}_{vf}+\mathcal{L}_{kl}+\mathcal{L}_{aux}
\]

---

## 8. 各阶段数据集结构（字段与训练输入输出）

实现都在 `dataset/lm_dataset.py`。

### 8.1 PretrainDataset

- 输入样本字段：`{"text": "..."}`
- 输出：`(input_ids, labels)`
- 规则：
  - 添加 BOS/EOS
  - pad 到 `max_length`
  - pad 位 labels 置 `-100`

### 8.2 SFTDataset

- 输入字段：`conversations: [{role, content, reasoning_content, tools, tool_calls}]`
- 输出：`(input_ids, labels)`
- 规则：
  - `apply_chat_template(...)`
  - `generate_labels` 只保留 assistant 段标签，其余 `-100`
  - 支持 `pre_processing_chat` 和 `post_processing_chat`

### 8.3 DPODataset

- 输入字段：`{"chosen": [...], "rejected": [...]}`
- 输出字典：
  - `x_chosen, y_chosen, mask_chosen`
  - `x_rejected, y_rejected, mask_rejected`
- 规则：
  - chosen/rejected 各自模板化和分词
  - mask 只覆盖 assistant 段
  - 训练时两者拼 batch 后统一前向

### 8.4 RLAIFDataset（GRPO/PPO 共用）

- 输入字段：`conversations`（最后一条 assistant 常为空，用于“待生成”）
- 输出：`{"prompt": prompt_string, "answer": ""}`
- 规则：
  - 仅取 `conversations[:-1]` 作为上下文
  - `add_generation_prompt=True`
  - `thinking_ratio` 控制是否开启 thinking 模式

---

## 9. 代码落点索引（按你最关心的问题组织）

### 9.1 “loss 在哪里算”

- CE + aux：`model/model_minimind.py`
- Pretrain loop：`trainer/train_pretrain.py`
- SFT loop：`trainer/train_full_sft.py`
- DPO loss：`trainer/train_dpo.py::dpo_loss`
- GRPO loss：`trainer/train_grpo.py::grpo_train_epoch`
- PPO policy/value loss：`trainer/train_ppo.py::ppo_train_epoch`

### 9.2 “在线采样和 logprob 在哪里算”

- rollout 抽象与实现：`trainer/rollout_engine.py`
- `compute_per_token_logps`：同文件

### 9.3 “奖励模型在哪里接入”

- `LMForRewardModel`：`trainer/trainer_utils.py`
- reward 组合：
  - `train_grpo.py::calculate_rewards`
  - `train_ppo.py::calculate_rewards`

### 9.4 “学习率/恢复训练在哪里”

- 余弦 LR：`trainer/trainer_utils.py::get_lr`
- checkpoint 保存/恢复：`trainer/trainer_utils.py::lm_checkpoint`
- 通用模型加载：`trainer/trainer_utils.py::init_model`

---

## 10. 五阶段横向对照（不看细节时的速记版）

- **Pretrain**  
  - 数据：纯文本  
  - 监督：全 token（除 pad）  
  - 目标：NTP CE  
  - 输出权重：`pretrain`

- **SFT**  
  - 数据：多轮对话  
  - 监督：assistant-only  
  - 目标：mask CE  
  - 输出权重：`full_sft`

- **DPO**  
  - 数据：`chosen/rejected` 偏好对  
  - 监督：assistant 段对比  
  - 目标：`-logsigmoid(beta*(Delta_theta-Delta_ref))`  
  - 输出权重：`dpo`

- **GRPO**  
  - 数据：prompt 在线采样多回复  
  - 监督：组内相对优势 + KL  
  - 目标：CISPO 或 clip 版 GRPO  
  - 输出权重：`grpo`

- **PPO**  
  - 数据：prompt 在线采样单回复（可多轮更新）  
  - 监督：GAE advantage + value target + KL  
  - 目标：policy clip + value clip + KL + aux  
  - 输出权重：`ppo_actor`

---

## 11. 实现细节附录（高频易错点）

### 11.1 `-100` 与 mask 的统一理解

- pretrain：仅 pad 位是 `-100`
- sft：非 assistant 位都是 `-100`
- dpo：不直接传 `-100`，而是用 `mask` 在 logprob 上乘法筛选
- ppo/grpo：用 `resp_policy_mask` / `completion_mask` 控制有效 token

### 11.2 `logp_pos` 对齐

PPO/GRPO 中 response 第一个 token 的概率来自 prompt 最后一位 logits，故位置不是从 0 对齐，而是：

\[
logp\_pos = prompt\_len - 1 + resp\_idx
\]

这个细节是 RL 阶段“算对 ratio/KL”的关键。

### 11.3 aux_loss 的角色

`aux_loss` 来自 MoE 负载均衡（router），不是主任务目标，但在所有阶段都可作为稳定项加入总 loss。

---

## 12. 建议阅读顺序（和你当前进度对齐）

1. 先看本文第 1、10 节，拿到全局结构  
2. 然后按 `SFT -> DPO -> GRPO/PPO` 逆向回看对应训练脚本  
3. 对 PPO 公式细节，再配合 `docs/ppo_algorithm_deep_dive.md`  
4. 对统一管线再对照 `docs/training_pipeline_overview.md`

这样你能在“全局脉络清晰”的前提下看细节，不会陷入只看局部公式的割裂状态。

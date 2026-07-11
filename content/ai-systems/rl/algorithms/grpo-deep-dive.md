---
title: "GRPO 算法深度解析"
description: "Group Relative Policy Optimization 与 MiniMind 代码对应"
weight: 20
type: "deep-dive"
stage: 6
status: "writing"
source_paths:
  - "/Users/jyxc-dz-0100664/Documents/myproject/minimind/docs/grpo_deep_dive.md"
---
本文围绕 MiniMind 的 GRPO 训练脚本 [`trainer/train_grpo.py`](../trainer/train_grpo.py)，系统讲解 **GRPO（Group Relative Policy Optimization，组内相对策略优化）** 算法的核心思想、数学公式，并把代码中的每一行实现与数学符号严格对应起来。

## 目录

1. [GRPO 是什么、为什么需要它](#一grpo-是什么为什么需要它)
2. [GRPO 算法核心思想](#二grpo-算法核心思想)
3. [完整训练流程总览](#三完整训练流程总览)
4. [奖励计算（Reward）](#四奖励计算reward)
5. [组内相对优势（Group Relative Advantage）](#五组内相对优势group-relative-advantage)
6. [有效 Token 掩码（Completion Mask）](#六有效-token-掩码completion-mask)
7. [重要性采样比率（Importance Sampling Ratio）](#七重要性采样比率importance-sampling-ratio)
8. [KL 散度约束（Schulman k₂ 估算器）](#八kl-散度约束schulman-k估算器)
9. [Per-Token 损失：PPO-Clip 与 CISPO](#九per-token-损失ppo-clip-与-cispo)
10. [策略损失聚合与梯度累积](#十策略损失聚合与梯度累积)
11. [GRPO 完整损失公式](#十一grpo-完整损失公式)
12. [参数速查表](#十二参数速查表)

---

## 一、GRPO 是什么、为什么需要它

### 1.1 RLHF 的演进路径

```
SFT (监督微调)
  ↓
RLHF：让模型对齐人类偏好
  ├─ PPO  (需要 Actor + Critic + Reward + Ref 共 4 个模型，显存大户)
  ├─ DPO  (无需 RL，直接对比学习，但表达力受限)
  └─ GRPO (砍掉 Critic，用"组内对比"代替价值估计) ★ 本文主角
```

**GRPO 由 DeepSeek 在 DeepSeekMath 论文中提出**，核心革新：**用同一 Prompt 下多次采样的奖励均值作为基线（baseline），代替了价值网络 Critic**。

### 1.2 为什么砍掉 Critic 是大事？

| 维度 | PPO | GRPO |
| :--- | :--- | :--- |
| 模型数量 | Actor + Critic + Reward + Ref（4 个） | Actor + Reward + Ref（3 个） |
| 显存占用 | 巨大 | 显著降低 |
| Critic 训练 | 需要单独训练价值网络，存在偏差 | 无需训练，组内 Z-Score 即可 |
| 收敛稳定性 | 取决于 Critic 拟合质量 | 取决于组大小 $G$ |

简言之：**用"组内同伴的平均水平"作为基线，相对优势天然均值为 0、方差稳定**，省钱又稳定。

---

## 二、GRPO 算法核心思想

### 2.1 一句话理解 GRPO

> 对同一个问题让模型采样 $G$ 次，**奖励超过组平均的回复被"鼓励"，低于组平均的被"打压"**。这就是 GRPO 的全部直觉。

### 2.2 形象例子

假设问题 "1+1 等于几？"，模型采样 $G=4$ 次：

| 回复 | 内容 | 奖励 $R$ |
| :--- | :--- | :--- |
| 1 | "2" | 2.0 |
| 2 | "答案是 2" | 2.5 |
| 3 | "我不知道" | -1.0 |
| 4 | "答案是 3" | -2.0 |

- 组内平均 $\mu = 0.375$，标准差 $\sigma \approx 1.97$
- 优势 $A_i = (R_i - \mu)/\sigma$ ≈ `[0.82, 1.08, -0.70, -1.21]`

**正优势的回复**（1、2 号）的对数概率会被梯度上升强化；**负优势的回复**（3、4 号）则会被梯度下降抑制。模型在 N 次迭代后，就会越来越倾向于生成"组内最优"那种风格的答案。

---

## 三、完整训练流程总览

GRPO 在 [`train_grpo.py`](../trainer/train_grpo.py) 的每个训练步骤中按以下顺序执行：

```
1. 取 Batch (B 个 Prompt)
2. Rollout：每个 Prompt 采样 G 次 → 得到 B*G 个回复
3. 记录旧策略的 log π_old(a|s)         （供后续重要性采样使用）
4. 计算奖励 R_i  (规则分 + Reward Model 分)
5. 组内归一化 → 优势 A_i
6. 计算当前策略 log π_θ(a|s)
7. 计算参考模型 log π_ref(a|s)         （冻结的 SFT 模型）
8. 构建 completion_mask                 （屏蔽 <eos> 之后的 Padding）
9. 计算逐 Token 损失（PPO-Clip 或 CISPO）
10. 长度归一化 → 求平均 → policy_loss
11. loss / accumulation_steps → loss.backward()
12. 每 accumulation_steps 步执行 optimizer.step()
```

后续章节，我们会把第 4 ~ 11 步对应的代码与数学公式一一拆开。

---

## 四、奖励计算（Reward）

对应代码：[`train_grpo.py:36-67`](../trainer/train_grpo.py)

GRPO 采用 **"规则分 + 模型分"的混合奖励**：

$$
R_i = R_i^{\mathrm{rule}} + R_i^{\mathrm{model}}
$$

### 4.1 规则分（硬性约束）

| 规则 | 奖励 | 惩罚 | 意图 |
| :--- | :--- | :--- | :--- |
| 回答长度 ∈ [20, 800] | +0.5 | -0.5 | 防止过短/过长 |
| 思考链长度 ∈ [20, 300] | +1.0 | -0.5 | 鼓励适度思考 |
| `</think>` 恰好出现 1 次 | +0.25 | -0.25 | 格式规整 |
| N-Gram 重复惩罚 | — | -0.0 ~ -0.5 | 防止复读机 |

其中 N-Gram 重复惩罚公式（`rep_penalty`，n=3）：

$$
\mathrm{rep\_penalty} = \min\!\Big(0.5,\ \frac{|\mathrm{grams}| - |\mathrm{set(grams)}|}{|\mathrm{grams}|} \times 1\Big)
$$

### 4.2 模型分（软性偏好）

由独立的 Reward Model 对当前回答进行打分，并截断到 $[-3, 3]$ 防止异常值破坏训练：

$$
R_i^{\mathrm{model}} = \mathrm{clip}(\mathrm{RewardModel}(prompt_i, response_i),\ -3,\ 3)
$$

---

## 五、组内相对优势（Group Relative Advantage）

对应代码：[`train_grpo.py:123-126`](../trainer/train_grpo.py)

这是 **GRPO 的灵魂**：

$$
A_i = \frac{R_i - \mu_{g(i)}}{\sigma_{g(i)} + \varepsilon}
$$

其中：

$$
\mu_g = \frac{1}{G}\sum_{j=1}^{G} R_{g, j},\qquad 
\sigma_g = \sqrt{\frac{1}{G}\sum_{j=1}^{G}\big(R_{g,j} - \mu_g\big)^2}
$$

| 符号 | 代码变量 | 含义 |
| :--- | :--- | :--- |
| $G$ | `args.num_generations` | 每个 Prompt 的采样数（组大小） |
| $g(i)$ | 整除运算 | 样本 $i$ 所属的 Prompt 组号 |
| $\mu_g$ | `mean_r` | 组 $g$ 内的奖励均值 |
| $\sigma_g$ | `std_r` (`unbiased=False`) | 组 $g$ 内的总体标准差 |
| $\varepsilon$ | `1e-4` | 防除零稳定项 |
| $A_i$ | `advantages[i]` | 第 $i$ 个样本的相对优势 |

**关键设计**：
- $A_i$ 天然均值为 0，方差为 1（Z-Score 标准化）
- 当一组里所有回复奖励相同（$\sigma \to 0$）时，$A_i \to 0$，**模型不会盲目更新**，避免无效梯度

代码实现：

```python
grouped_rewards = rewards.view(-1, args.num_generations)                    # [B, G]
mean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)
std_r  = grouped_rewards.std(dim=1, unbiased=False).repeat_interleave(args.num_generations)
advantages = (rewards - mean_r) / (std_r + 1e-4)                            # [B*G]
```

---

## 六、有效 Token 掩码（Completion Mask）

对应代码：[`train_grpo.py:128-132`](../trainer/train_grpo.py)

由于每条回复长度不一，需要构造一个 0/1 矩阵 $M \in \{0,1\}^{N \times R}$，只保留**第一个 `<eos>` 及之前的有效 Token**：

$$
m_{i,t} = \mathbb{1}\big[t \le e_i\big] \cdot p_{i,t}
$$

| 符号 | 代码变量 | 含义 |
| :--- | :--- | :--- |
| $e_i$ | `eos_idx[i]` | 样本 $i$ 中第一个 `<eos>` 的位置 |
| $p_{i,t}$ | `completion_pad_mask[i, t]` | Rollout 引擎返回的 Padding 掩码 |
| $\mathbb{1}[\cdot]$ | `<= eos_idx.unsqueeze(1)` | 指示函数 |

**作用**：在后续 Loss 计算中乘以 $m_{i,t}$，把 `<eos>` 后的填充 Token 一刀切归零，防止人为填充的 Padding 污染梯度。

---

## 七、重要性采样比率（Importance Sampling Ratio）

对应代码：[`train_grpo.py:136`](../trainer/train_grpo.py)

由于 Rollout 用的是旧策略 $\pi_{\theta_{\mathrm{old}}}$，而我们要更新的是新策略 $\pi_\theta$，必须用重要性采样修正分布偏差：

$$
r_{i,t} = \exp\!\big(\log\pi_\theta(a_{i,t}|s_{i,t}) - \log\pi_{\theta_{\mathrm{old}}}(a_{i,t}|s_{i,t})\big) = \frac{\pi_\theta(a_{i,t}|s_{i,t})}{\pi_{\theta_{\mathrm{old}}}(a_{i,t}|s_{i,t})}
$$

| 符号 | 代码变量 | 含义 |
| :--- | :--- | :--- |
| $\log\pi_\theta$ | `per_token_logps` | 当前训练中的模型的对数概率 |
| $\log\pi_{\theta_{\mathrm{old}}}$ | `old_per_token_logps` | Rollout 时刻记录的对数概率 |
| $r_{i,t}$ | `ratio` | 重要性采样比率 |

直观理解：
- $r_{i,t} > 1$ ⟹ 新策略比旧策略更倾向于生成该 Token
- $r_{i,t} < 1$ ⟹ 新策略对该 Token 的概率下降了

---

## 八、KL 散度约束（Schulman k₂ 估算器）

对应代码：[`train_grpo.py:134-135`](../trainer/train_grpo.py)

为了防止策略 $\pi_\theta$ 偏离冻结的参考模型 $\pi_{\mathrm{ref}}$ 太远（防止 Reward Hacking），加入逐 Token KL 惩罚。

设 $\delta_{i,t} = \log\pi_{\mathrm{ref}} - \log\pi_\theta$，使用 **John Schulman 的 $k_2$ 低方差估计器**：

$$
D_{i,t} = e^{\delta_{i,t}} - \delta_{i,t} - 1
$$

**数学性质**：函数 $f(x) = e^x - x - 1 \ge 0$ 对所有 $x \in \mathbb{R}$ 成立，等号当且仅当 $x = 0$。

为什么不用朴素的 $\log\pi_\theta - \log\pi_{\mathrm{ref}}$？
- 朴素估计器：单样本上可能为负，方差大，训练不稳定
- $k_2$ 估计器：**逐 Token 非负、方差小、无偏**，是工业界主流选择

| 符号 | 代码变量 | 含义 |
| :--- | :--- | :--- |
| $\pi_{\mathrm{ref}}$ | `ref_model` | 冻结的参考模型（一般是 SFT 后的初始权重） |
| $\log\pi_{\mathrm{ref}}$ | `ref_per_token_logps` | 参考模型的对数概率 |
| $\delta_{i,t}$ | `kl_div` | 对数概率差 |
| $D_{i,t}$ | `per_token_kl` | 逐 Token KL 散度估计 |

---

## 九、Per-Token 损失：PPO-Clip 与 CISPO

对应代码：[`train_grpo.py:137-144`](../trainer/train_grpo.py)

GRPO 在 MiniMind 中提供了两种损失形态。

### 9.1 PPO-Clip 损失（默认）

$$
\ell_{i,t}^{\mathrm{PPO}} = -\Big[\,\min\!\big(r_{i,t} A_i,\ \mathrm{clip}(r_{i,t},\ 1-\epsilon,\ 1+\epsilon) A_i\big) - \beta D_{i,t}\,\Big]
$$

**核心机制：取保守下界（Pessimistic Bound）**
- 当 $A_i > 0$ 时：若 $r$ 太大被 clip 在 $1+\epsilon$，防止"过度奖励"
- 当 $A_i < 0$ 时：若 $r$ 太小被 clip 在 $1-\epsilon$，防止"过度惩罚"

最前的负号 `-` 是因为 PyTorch 默认做最小化，而我们想最大化策略目标。

### 9.2 CISPO 损失（可选）

$$
\ell_{i,t}^{\mathrm{CISPO}} = -\Big[\,\mathrm{sg}\!\big(\min(r_{i,t},\ \epsilon_{\mathrm{high}})\big) \cdot A_i \cdot \log\pi_\theta(a_{i,t}|s_{i,t}) - \beta D_{i,t}\,\Big]
$$

其中 $\mathrm{sg}(\cdot)$ 是 stop-gradient（代码中用 `.detach()` 实现）。

**为什么有效**：
- `clamped_ratio` 被 detach 后变成常数系数
- PyTorch 求导时只对 $\log\pi_\theta$ 求导，导数恰好是策略梯度公式 $\mathrm{clamped\_ratio} \cdot A \cdot \nabla\log\pi_\theta$

| 符号 | 代码变量 | 含义 |
| :--- | :--- | :--- |
| $\epsilon$ | `args.epsilon` | PPO 剪切阈值（默认 0.2） |
| $\epsilon_{\mathrm{high}}$ | `args.epsilon_high` | CISPO 上界阈值 |
| $\beta$ | `args.beta` | KL 散度惩罚权重 |

---

## 十、策略损失聚合与梯度累积

对应代码：[`train_grpo.py:145-147`](../trainer/train_grpo.py)

### 10.1 长度归一化 + Mask 屏蔽

$$
\mathcal{L}_{\mathrm{policy}} = \frac{1}{N} \sum_{i=1}^{N}\frac{\sum_{t=1}^{R}\ell_{i,t}\cdot m_{i,t}}{\max\!\big(\sum_{t=1}^{R} m_{i,t},\ 1\big)}
$$

**为什么要除以有效 Token 数？**
- 不除：长回答天然累积更多 Loss，梯度被"话多者"主导
- 除以：长短答案对梯度贡献公平
- `max(..., 1)`：防止某条样本全 Mask 为 0 时分母为 0

### 10.2 梯度累积 + MoE 辅助损失

$$
\mathcal{L}_{\mathrm{total}} = \frac{\mathcal{L}_{\mathrm{policy}} + \mathcal{L}_{\mathrm{aux}}}{S}
$$

| 符号 | 代码变量 | 含义 |
| :--- | :--- | :--- |
| $\mathcal{L}_{\mathrm{aux}}$ | `aux_loss` | MoE 专家负载均衡损失（非 MoE 时为 0） |
| $S$ | `args.accumulation_steps` | 梯度累积步数 |

除以 $S$ 是为了让 $S$ 次累积梯度的总和等价于一次大 Batch 的平均梯度。

---

## 十一、GRPO 完整损失公式

把所有部分拼装在一起（以默认的 PPO-Clip 分支为例）：

$$
\boxed{\
\mathcal{L}_{\mathrm{total}} = \frac{1}{S}\left[\frac{1}{N}\sum_{i=1}^{N}\frac{\sum_{t=1}^{R}\Big\{-\min\!\big(r_{i,t}A_i,\ \mathrm{clip}(r_{i,t},1-\epsilon,1+\epsilon)A_i\big) + \beta\big(e^{\delta_{i,t}} - \delta_{i,t} - 1\big)\Big\}m_{i,t}}{\max\!\big(\sum_{t=1}^{R} m_{i,t},\ 1\big)} + \mathcal{L}_{\mathrm{aux}}\right]\
}
$$

其中：

$$
\begin{aligned}
r_{i,t} &= \frac{\pi_\theta(a_{i,t}|s_{i,t})}{\pi_{\theta_{\mathrm{old}}}(a_{i,t}|s_{i,t})} \\[6pt]
\delta_{i,t} &= \log\frac{\pi_{\mathrm{ref}}(a_{i,t}|s_{i,t})}{\pi_\theta(a_{i,t}|s_{i,t})} \\[6pt]
A_i &= \frac{R_i - \mu_{g(i)}}{\sigma_{g(i)} + 10^{-4}}
\end{aligned}
$$

---

## 十二、参数速查表

### 12.1 数学符号对照

| 数学符号 | 代码变量 | Shape | 物理意义 |
| :--- | :--- | :--- | :--- |
| $B$ | `len(prompts)` | scalar | Batch 中 Prompt 数 |
| $G$ | `args.num_generations` | scalar | 每个 Prompt 的采样数 |
| $N = B \times G$ | — | scalar | 总样本数 |
| $R$ | `completion_ids.size(1)` | scalar | 生成序列最大长度 |
| $R_i$ | `rewards[i]` | `[N]` | 样本 $i$ 的综合奖励 |
| $A_i$ | `advantages[i]` | `[N]` | 样本 $i$ 的相对优势 |
| $\mu_g$ | `mean_r` | `[N]` | 组内奖励均值（展开后） |
| $\sigma_g$ | `std_r` | `[N]` | 组内奖励标准差（展开后） |
| $m_{i,t}$ | `completion_mask[i,t]` | `[N, R]` | 有效 Token 掩码 |
| $\log\pi_\theta$ | `per_token_logps` | `[N, R]` | 当前策略的对数概率 |
| $\log\pi_{\theta_{\mathrm{old}}}$ | `old_per_token_logps` | `[N, R]` | 采样时策略的对数概率 |
| $\log\pi_{\mathrm{ref}}$ | `ref_per_token_logps` | `[N, R]` | 参考模型的对数概率 |
| $r_{i,t}$ | `ratio[i,t]` | `[N, R]` | 重要性采样比率 |
| $\delta_{i,t}$ | `kl_div[i,t]` | `[N, R]` | $\log\pi_{\mathrm{ref}} - \log\pi_\theta$ |
| $D_{i,t}$ | `per_token_kl[i,t]` | `[N, R]` | Schulman $k_2$ KL 估计 |
| $\ell_{i,t}$ | `per_token_loss[i,t]` | `[N, R]` | 逐 Token 损失 |
| $\mathcal{L}_{\mathrm{policy}}$ | `policy_loss` | scalar | 策略损失（标量） |

### 12.2 超参数速查

| 超参数 | 默认值 | 含义 | 调整建议 |
| :--- | :--- | :--- | :--- |
| `args.num_generations` ($G$) | 通常 4 ~ 8 | 每个 Prompt 的采样数 | 越大方差越小，但显存压力大 |
| `args.epsilon` ($\epsilon$) | 0.2 | PPO 剪切阈值 | 0.1 ~ 0.3 |
| `args.epsilon_high` | 0.5 ~ 1.0 | CISPO 上界 | 视任务调整 |
| `args.beta` ($\beta$) | 0.04 ~ 0.1 | KL 惩罚权重 | 越大越保守 |
| `args.accumulation_steps` ($S$) | 1 ~ 8 | 梯度累积步数 | 显存不足时调大 |
| `args.loss_type` | `"grpo"` | 损失类型 | `"cispo"` 实验性选项 |

### 12.3 各模块设计意图

| 模块 | 对应数学项 | 起的作用 |
| :--- | :--- | :--- |
| 组内相对优势 $A_i$ | $\frac{R_i-\mu}{\sigma+\varepsilon}$ | 替代 Critic，提供低方差的优势信号 |
| 重要性采样 $r_{i,t}$ | $\pi_\theta / \pi_{\theta_{\mathrm{old}}}$ | 修正离策略数据的分布偏差 |
| Clip / CISPO | $\min(rA, \mathrm{clip}(r)A)$ | 限制单步策略更新幅度，防止梯度爆炸 |
| KL 惩罚 $\beta D$ | $\beta(e^\delta - \delta - 1)$ | 防止偏离参考模型太远 |
| `completion_mask` | $m_{i,t}$ | 屏蔽 Padding 与 `<eos>` 之后的 Token |
| 长度归一化 | $\div \sum_t m_{i,t}$ | 让长短答案对梯度贡献公平 |
| 梯度累积 | $\div S$ | 显存有限下模拟大 Batch |
| MoE 辅助损失 | $\mathcal{L}_{\mathrm{aux}}$ | 专家路由均衡 |

---

## 总结

GRPO 通过以下 **6 个核心设计**，让大模型 RL 训练变得既稳定又高效：

1. **砍掉 Critic**：用同 Prompt 多次采样的组内 Z-Score 代替价值网络，显存友好。
2. **重要性采样**：修正 Rollout 时旧策略与当前更新时新策略的分布差异。
3. **PPO-Clip / CISPO**：限制单步策略更新幅度，防止训练发散。
4. **Schulman k₂ KL 估计**：用 $e^\delta - \delta - 1$ 这种低方差非负估计器约束策略不要跑偏。
5. **Completion Mask**：精准屏蔽 `<eos>` 之后的 Padding，让梯度只来自模型真实生成的内容。
6. **长度归一化**：让长短回答对损失贡献均衡。

掌握 GRPO 公式后，你会发现它本质上是 **"PPO + 组内基线代替 Critic"**，简洁、稳定、高效，是当下 LLM RL 对齐的事实标准之一。

---

## 参考资料

- **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models**（GRPO 原始论文）
- **Approximating KL Divergence** by John Schulman（k₂ 估计器来源）
- **Proximal Policy Optimization Algorithms** by Schulman et al.（PPO-Clip 原始论文）
- MiniMind 项目源码：[`trainer/train_grpo.py`](../trainer/train_grpo.py)、[`trainer/rollout_engine.py`](../trainer/rollout_engine.py)

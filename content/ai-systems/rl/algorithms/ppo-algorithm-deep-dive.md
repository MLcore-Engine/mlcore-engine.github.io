---
title: "PPO 算法实现详解"
description: "基于 MiniMind train_ppo.py 的 PPO/RLHF 工程与数学详解"
weight: 10
type: "deep-dive"
stage: 6
status: "writing"
source_paths:
  - "/Users/jyxc-dz-0100664/Documents/myproject/minimind/docs/ppo_algorithm_deep_dive.md"
---
> 本文档基于 MiniMind 项目 `trainer/train_ppo.py` 的实现，系统讲解 PPO（Proximal Policy Optimization）算法在 RLHF 场景下的工程细节，并附三个数学专题深入推导。

---

## 一、PPO 算法整体框架

PPO（Proximal Policy Optimization）是 RLHF 中最经典的算法。它的核心思想是：**用旧策略采样数据，然后在新策略和旧策略不要差太远的约束下，最大化优势函数的期望**。

代码中涉及的四个模型：

| 模型 | 代码变量 | 作用 | 是否训练 |
|------|---------|------|---------|
| Actor（策略模型 π_θ） | `actor_model` | 生成回答的策略 | ✅ 训练 |
| Critic（价值模型 V_φ） | `critic_model` | 估计状态价值 | ✅ 训练 |
| Reference（参考模型 π_ref） | `ref_model` | 计算 KL 约束基准 | ❌ 冻结 |
| Reward Model（奖励模型 r） | `reward_model` | 给整段回答打分 | ❌ 冻结 |

PPO 训练循环分两阶段：
1. **Rollout 阶段**（采样）：用当前 Actor 生成 response，计算 `old_logp`、`old_values`、`rewards`、`advantages`、`returns`。这些量都用 `torch.no_grad()` 算出后**冻结**作为训练目标。
2. **Update 阶段**（更新）：对同一批 rollout 数据重复更新 `ppo_update_iters` 次，每次计算新的 `logp`、`values`，按 PPO 损失反向传播。

---

## 二、Rollout 阶段：构造监督信号

### 2.1 采样回答

```python
rollout_result = rollout_engine.rollout(prompt_ids=..., num_generations=1, ...)
gen_out = rollout_result.output_ids           # [B, P+R] 完整序列
completion_ids = rollout_result.completion_ids # [B, R]   仅 response
old_resp_logp = rollout_result.per_token_logps # [B, R]   旧策略每 token logπ_old(a|s)
```

`P` = prompt 长度，`R` = response 长度，`B` = batch size。`old_resp_logp` 就是公式里的 **log π_θ_old(a_t | s_t)**，作为重要性采样的分母。

### 2.2 计算奖励 r

`calculate_rewards()` 给整段 response 打分，三个来源相加：

```python
# 1) 长度奖励：response 在 [20, 800] 加 0.5，否则 -0.5
# 2) <think> 标签格式奖励
# 3) n-gram 重复惩罚 rep_penalty()
# 4) 外部 reward model 打分
```

这是一个**句子级**（terminal）的标量奖励 $R \in \mathbb{R}^B$，不是每 token 都有。

### 2.3 旧价值 V_old 和参考模型 logπ_ref

```python
with torch.no_grad():
    values_seq = critic_for_rollout(input_ids=gen_out, attention_mask=full_mask)
    old_resp_values = values_seq.gather(1, logp_pos) * resp_value_mask  # V_old(s_t), [B, R]

    ref_resp_logp = F.log_softmax(ref_model(...).logits[:, :-1], dim=-1)
                     .gather(2, labels.unsqueeze(-1)).squeeze(-1)
                     .gather(1, logp_pos)  # log π_ref(a_t|s_t), [B, R]
```

`logp_pos = prompt_lens - 1 + resp_idx` 这个对齐技巧：因为 logits 是预测**下一个** token 的，response 第 0 个 token 由 prompt 最后一位 logits 预测，所以位置要左移 1。

### 2.4 token 级奖励

```python
token_rewards = torch.zeros_like(old_resp_logp)         # [B, R]
last_idx = resp_lengths - 1
token_rewards[arange(B), last_idx] += rewards           # 只在 EOS 处放奖励
```

**句子奖励只放在最后一个有效 token 上**，中间 token 的即时奖励为 0。这就是稀疏奖励 RL 的标准做法。

### 2.5 GAE 优势估计（核心公式 ⭐）

公式：

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

$$A_t = \delta_t + \gamma \lambda \delta_{t+1} + (\gamma\lambda)^2 \delta_{t+2} + \dots$$

$$\hat R_t = A_t + V(s_t)$$

代码实现（**从后往前递推**）：

```python
for t in reversed(range(gen_len)):
    nv = old_resp_values[:, t + 1] if t < gen_len - 1 else 0.0   # V(s_{t+1})
    delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]  # δ_t
    lastgaelam = delta + args.gamma * args.lam * lastgaelam       # GAE 递推
    advs_rev.append(lastgaelam)
advantages = torch.stack(advs_rev[::-1], dim=1)  # [B, R]
returns = advantages + old_resp_values            # 用作 critic 的拟合目标
```

| 参数 | 含义 | 默认值 |
|------|------|--------|
| `args.gamma` ($\gamma$) | 折扣因子，未来奖励权重 | 1.0（LLM 中常用 1，不折扣）|
| `args.lam` ($\lambda$) | GAE 的偏差-方差权衡 | 0.95 |

$\lambda \to 1$ 时近似蒙特卡洛（无偏但高方差），$\lambda \to 0$ 时退化为单步 TD（有偏但低方差）。

> 完整数学推导见 **附录 A：GAE 数学推导**。

### 2.6 优势归一化

```python
adv_mean = (advantages * mask).sum() / mask.sum()
adv_var  = ((advantages - adv_mean)**2 * mask).sum() / mask.sum()
advantages = (advantages - adv_mean) * rsqrt(adv_var + 1e-8) * mask
```

把 advantage 标准化到均值 0、方差 1，是 PPO 工程上的稳定技巧（不影响理论，但对收敛非常关键）。

---

## 三、Update 阶段：PPO 损失计算

### 3.1 重要性采样比 ratio

PPO 在新旧策略之间做重要性采样：

$$\rho_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)} = \exp\left(\log\pi_\theta - \log\pi_{old}\right)$$

```python
mb_resp_logp = F.log_softmax(res.logits[:, :-1], dim=-1)
                .gather(2, labels[inds].unsqueeze(-1)).squeeze(-1)
                .gather(1, logp_pos[inds])           # log π_θ(a|s)
log_ratio = mb_resp_logp - old_resp_logp[inds]      # log ρ
ratio = torch.exp(log_ratio)                         # ρ
```

### 3.2 PPO-Clip 策略损失（核心公式 ⭐）

$$L^{CLIP}(\theta) = -\mathbb{E}_t\left[\min\left(\rho_t A_t,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_t\right)\right]$$

代码用 `max(-A·ρ, -A·clip(ρ))` 等价于 `-min(A·ρ, A·clip(ρ))`：

```python
policy_loss = ((torch.max(
    -advantages[inds] * ratio,
    -advantages[inds] * torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon)
) * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum()
+ args.kl_coef * kl_ref_penalty)
```

| 参数 | 含义 | 默认值 |
|------|------|--------|
| `args.clip_epsilon` ($\epsilon$) | 信任域大小，$\rho$ 超出 $[1-\epsilon, 1+\epsilon]$ 后梯度被截断 | 0.2 |

**直觉**：当 $\rho$ 远离 1（新策略偏离旧策略太多）时，clip 把梯度截掉，防止一步更新跑飞。

> 完整几何分析见 **附录 C：PPO-Clip 的几何意义**。

### 3.3 与 Reference 模型的 KL 惩罚

PPO-RLHF 额外加一项防止 Actor 偏离 SFT 模型太远，使用 **k3 KL 估计器**（无偏、非负）：

$$\mathrm{KL}_{k3} = \exp(\log\pi_{ref} - \log\pi_\theta) - (\log\pi_{ref} - \log\pi_\theta) - 1$$

```python
kl_ref_penalty = ((torch.exp(ref_resp_logp[inds] - mb_resp_logp)
                  - (ref_resp_logp[inds] - mb_resp_logp) - 1.0)
                  * resp_policy_mask[inds]).sum() / mask.sum()
```

| 参数 | 含义 | 默认值 |
|------|------|--------|
| `args.kl_coef` ($\beta$) | KL 惩罚系数，加在 policy_loss 上 | 0.02 |

> 完整 KL 估计器分析见 **附录 B：KL 估计器的选择**。

### 3.4 Critic 价值损失（带 clip）

PPO 对 Critic 也做 clip，防止价值估计大幅跳跃：

$$L^{VF} = \frac{1}{2}\max\left((V_\phi - \hat R)^2,\ (\mathrm{clip}(V_\phi, V_{old}-\epsilon_v, V_{old}+\epsilon_v) - \hat R)^2\right)$$

```python
value_loss = 0.5 * (torch.max(
    (mb_resp_values - returns[inds])**2,
    (torch.clamp(mb_resp_values, old_resp_values[inds] - args.cliprange_value,
                                  old_resp_values[inds] + args.cliprange_value)
     - returns[inds])**2
) * resp_value_mask[inds]).sum() / mask.sum()
```

| 参数 | 含义 | 默认值 |
|------|------|--------|
| `args.cliprange_value` ($\epsilon_v$) | Critic 输出相对 V_old 的允许变化范围 | 0.2 |
| `args.vf_coef` | Critic loss 在总 loss 中的权重 | 0.5 |

### 3.5 总损失

$$L = L^{CLIP} + c_v \cdot L^{VF} + L^{aux}$$

```python
loss = (policy_loss + args.vf_coef * value_loss + aux_loss) / args.accumulation_steps
loss.backward()
```

`aux_loss` 仅在 MoE 模型下生效（专家负载均衡）。

### 3.6 Early Stop by KL

如果新旧策略 KL 太大，直接停止当前 batch 的 PPO 更新，避免训崩：

```python
approx_kl = (0.5 * log_ratio**2 * mask).sum() / mask.sum()  # k2 KL 近似
if dist.is_initialized():
    dist.all_reduce(approx_kl_val, op=dist.ReduceOp.AVG)  # DDP 同步避免死锁
if approx_kl_val > args.early_stop_kl:
    stop_ppo = True
```

| 参数 | 含义 | 默认值 |
|------|------|--------|
| `args.early_stop_kl` | KL 阈值，超过即停止 | 0.25 |

注意一个关键细节：早停时不能直接 `break`，必须让 loss 走完 backward 闭环（用 `loss * 0.0`），否则 DDP 会因为各卡梯度同步缺失而死锁。

---

## 四、关键超参数总览

| 类别 | 参数 | 含义 |
|------|------|------|
| **采样规模** | `batch_size=2` | 每次 rollout 多少 prompt |
| | `mini_batch_size=2` | PPO update 时的子 batch |
| | `ppo_update_iters=2` | 同一批 rollout 数据复用次数 |
| **学习率** | `learning_rate=3e-7` | Actor 学习率（很小，RL 微调用） |
| | `critic_learning_rate=5e-7` | Critic 学习率 |
| **GAE** | `gamma=1.0`, `lam=0.95` | 折扣 / GAE λ |
| **PPO Clip** | `clip_epsilon=0.2` | 策略 ratio clip |
| | `cliprange_value=0.2` | value clip |
| **正则** | `kl_coef=0.02` | 与 ref 模型的 KL 惩罚 |
| | `early_stop_kl=0.25` | 新旧策略 KL 早停阈值 |
| | `vf_coef=0.5` | value loss 权重 |
| | `grad_clip=1.0` | 梯度范数裁剪 |
| **生成** | `max_seq_len=768`, `max_gen_len=1024` | prompt / response 最大长度 |
| | `thinking_ratio=0.9` | 启用 `<think>` 标签的概率 |

---

## 五、整个流程的"伪代码"对照

```
for each batch of prompts:
    # === Rollout（no_grad）===
    1. Actor 生成 response → 得到 old_logp
    2. Reward model 打分 → R
    3. Critic 前向 → old_values
    4. Ref 模型前向 → ref_logp
    5. token_rewards[末位] = R
    6. GAE 反向递推 → advantages, returns
    7. 优势归一化

    # === Update（多轮）===
    for ppo_epoch in range(ppo_update_iters):
        for minibatch:
            8.  Actor 前向 → new_logp
            9.  Critic 前向 → new_values
            10. ratio = exp(new_logp - old_logp)
            11. policy_loss = -min(ρA, clip(ρ)A) + β·KL(π||π_ref)
            12. value_loss  = 0.5·max((V-R̂)², (clip(V)-R̂)²)
            13. total = policy_loss + vf_coef·value_loss
            14. backward + clip_grad + step
            15. 若 KL 过大 → early stop

    16. 周期性 save checkpoint + 更新 rollout 引擎权重
```

---

## 六、几个工程小亮点

1. **`logp_pos` 对齐**：通过 `prompt_lens - 1 + resp_idx` 一次性把每条样本的 response token 位置算出来，避免 padding 错位。
2. **DDP 安全的 early stop**：`dist.all_reduce(approx_kl_val)` 同步各卡决定，然后用 `loss * 0.0` 保证 backward 走完。
3. **GAE 用 `old_resp_values`**：整个 GAE 计算用的是 rollout 时的旧 V，不用新 V，这是 PPO 的标准做法（advantage 在 update 期间是固定 target）。
4. **Critic 共享 base 权重**：`critic_model = CriticModel(lm_config)` 然后 `load_state_dict(state_dict, strict=False)`，把 SFT 模型的 transformer 部分加载进来，只有 `value_head` 是随机初始化的。
5. **rollout 引擎的权重同步**：训练若干步后调 `rollout_engine.update_policy(actor_model)`，把更新后的 Actor 推给采样端（特别是 SGLang 引擎需要显式同步）。

---

# 附录 A：GAE 数学推导

### A.1 策略梯度定理与优势函数的动机

强化学习的目标是最大化期望累计回报 $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$。策略梯度定理给出其梯度的精确形式：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot \Psi_t \right]$$

其中 $\Psi_t$ 可以是多种形式的回报估计。若直接令 $\Psi_t = R_t = \sum_{l=0}^{T-t} \gamma^l r_{t+l}$（蒙特卡洛回报），梯度无偏但方差极大，训练极不稳定。

引入基线函数 $b(s_t)$ 不改变梯度期望（因为 $\mathbb{E}[\nabla_\theta \log \pi_\theta \cdot b(s)] = 0$），但能大幅降低方差。取基线为状态价值函数 $V^\pi(s_t)$，得到**优势函数**：

$$A^\pi(s_t, a_t) = Q^\pi(s_t, a_t) - V^\pi(s_t)$$

$Q^\pi$ 刻画在状态 $s_t$ 采取动作 $a_t$ 后的期望回报，$V^\pi$ 是该状态的平均期望，两者之差精确衡量了该动作相对于平均水平的"优势"。使用 $A^\pi$ 作为 $\Psi_t$ 能在保持无偏性的同时显著压缩方差。

### A.2 TD 残差 $\delta_t$ 的定义

在实践中 $Q^\pi$ 不可直接获得，需通过 Bellman 方程近似。定义单步 **TD 残差（TD error）**：

$$\delta_t = r_t + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)$$

其期望值恰好等于单步优势估计：

$$\mathbb{E}_{s_{t+1}}[\delta_t] = \mathbb{E}_{s_{t+1}}[r_t + \gamma V^\pi(s_{t+1})] - V^\pi(s_t) = Q^\pi(s_t, a_t) - V^\pi(s_t) = A^\pi(s_t, a_t)$$

故 $\delta_t$ 是 $A^\pi(s_t, a_t)$ 的一个无偏但高方差估计量（只用了一步真实奖励）。

### A.3 n-step 优势估计的偏差-方差权衡

定义 $n$-step 回报：

$$\hat{A}_t^{(n)} = \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n V^\pi(s_{t+n}) - V^\pi(s_t) = \sum_{l=0}^{n-1} \gamma^l \delta_{t+l}$$

最后一步等式可通过对 $\delta$ 的 telescoping 展开得到。不同 $n$ 对应不同的权衡：

- **$n=1$（单步 TD）**：$\hat{A}_t^{(1)} = \delta_t$。偏差高（强烈依赖 $V^\pi$ 的精度），方差低（只用一步真实奖励）。
- **$n=\infty$（蒙特卡洛）**：$\hat{A}_t^{(\infty)} = \sum_{l=0}^{\infty} \gamma^l r_{t+l} - V^\pi(s_t)$。无偏（不依赖 $V^\pi$ 近似），但需采样完整轨迹，方差随 $n$ 指数增长。
- **中间的 $n$**：在偏差与方差之间取得折中，但 $n$ 的最优选择难以确定。

### A.4 GAE 公式的导出

GAE（Schulman et al., 2016）用指数加权的方式对所有 $n$-step 估计进行**几何平均**，引入超参数 $\lambda \in [0,1]$：

$$A_t^{\mathrm{GAE}(\gamma,\lambda)} = (1-\lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \hat{A}_t^{(n)}$$

其中 $(1-\lambda)$ 为归一化系数（几何级数之和为 $\frac{1}{1-\lambda}$）。将 $\hat{A}_t^{(n)} = \sum_{l=0}^{n-1} \gamma^l \delta_{t+l}$ 代入并交换求和顺序：

$$A_t^{\mathrm{GAE}(\gamma,\lambda)} = (1-\lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \sum_{l=0}^{n-1} \gamma^l \delta_{t+l}$$

对固定的 $l$，$\delta_{t+l}$ 出现在所有 $n > l$ 的项中，其系数为：

$$(1-\lambda) \gamma^l \sum_{n=l+1}^{\infty} \lambda^{n-1} = (1-\lambda) \gamma^l \cdot \frac{\lambda^l}{1-\lambda} = (\gamma\lambda)^l$$

因此化简得到 GAE 的紧凑形式：

$$\boxed{A_t^{\mathrm{GAE}(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}}$$

### A.5 GAE 是 n-step 优势的几何加权平均

上述推导从另一角度印证：GAE 是以 $(1-\lambda)\lambda^{n-1}$ 为权重的 $n$-step 优势之加权平均，权重构成参数为 $\lambda$ 的几何分布，且满足归一化条件：

$$\sum_{n=1}^{\infty} (1-\lambda)\lambda^{n-1} = 1$$

$\lambda$ 控制有效 $n$ 的期望值为 $\frac{1}{1-\lambda}$。例如 $\lambda=0.95$ 时，有效步数约为 20 步——综合了足够长的真实奖励信号，同时避免方差爆炸。

### A.6 两个极限情形

**极限 $\lambda \to 0$（退化为 TD(0)）：**

$$A_t^{\mathrm{GAE}(\gamma,0)} = \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

即纯单步 TD 残差。偏差最大（完全依赖值函数近似），方差最小。

**极限 $\lambda \to 1$（退化为蒙特卡洛）：**

$$A_t^{\mathrm{GAE}(\gamma,1)} = \sum_{l=0}^{\infty} \gamma^l \delta_{t+l} = \left(\sum_{l=0}^{\infty} \gamma^l r_{t+l}\right) - V(s_t)$$

这正是蒙特卡洛优势估计。无偏但方差最大，需完整回合（episode）才能计算。

### A.7 LLM RLHF 中为何常用 $\gamma=1$，$\lambda=0.95$

在 LLM 的 RLHF 场景中，每条 response 是一个固定长度的生成序列（token 序列），构成一个有限长度的 episode。奖励通常**仅在序列末尾**由 reward model 给出（稀疏奖励），中间 token 无独立环境奖励。

- **$\gamma=1$**：序列长度有限（通常数百 token），折扣因子取 1 不会导致无穷级数发散；且末尾的奖励信号不应被时间折扣衰减，否则靠前的 token 梯度信号极弱，导致模型难以从完整回答质量中学习。
- **$\lambda=0.95$**：值函数（Critic）在训练初期精度有限，$\lambda$ 不能取 1（否则退化为纯 MC，方差过大）；$\lambda=0.95$ 保留约 20 步的有效回溯窗口，在 Critic 误差与回报方差之间取得实践上最优的平衡，这也与 OpenAI InstructGPT 及后续工作中的实践经验吻合。

### A.8 反向递推算法的推导

对于有限长度轨迹（长度 $T$），GAE 公式截断为：

$$A_t = \sum_{l=0}^{T-t-1} (\gamma\lambda)^l \delta_{t+l}$$

注意到相邻时刻的 GAE 满足递推关系：

$$A_{t+1} = \sum_{l=0}^{T-t-2} (\gamma\lambda)^l \delta_{t+1+l}$$

因此：

$$A_t = \delta_t + \gamma\lambda \cdot A_{t+1}$$

此递推式意味着可从轨迹末端 $t=T-1$ 开始，令 $A_T = 0$（终止状态无后续优势），向前逐步计算每个时刻的 GAE。这就是**反向递推（reverse recursion）**算法，时间复杂度 $O(T)$，无需额外存储所有中间回报。

### A.9 对照 train\_ppo.py 中的代码实现

```python
for t in reversed(range(gen_len)):
    nv = old_resp_values[:, t + 1] if t < gen_len - 1 else 0.0
    delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]
    lastgaelam = delta + args.gamma * args.lam * lastgaelam
```

**逐行对照数学推导：**

- **`reversed(range(gen_len))`**：实现从 $t = T-1$ 到 $t=0$ 的反向遍历，与递推式 $A_t = \delta_t + \gamma\lambda \cdot A_{t+1}$ 的方向一致。必须从后往前算，因为 $A_t$ 依赖 $A_{t+1}$，正向遍历时 $A_{t+1}$ 尚未计算。

- **`nv`（next value）**：对应 $V(s_{t+1})$。当 $t < \text{gen\_len} - 1$ 时取 `old_resp_values[:, t+1]`；当 $t = \text{gen\_len} - 1$（序列最后一个 token）时取 `0.0`。这是 episode 终止的边界条件：序列末尾 token 之后不存在后继状态，根据 Bellman 方程 $V(s_T) = 0$，故 $\delta_{T-1} = r_{T-1} + \gamma \cdot 0 - V(s_{T-1}) = r_{T-1} - V(s_{T-1})$，此时奖励 $r_{T-1}$ 包含了 reward model 对完整回答的评分。

- **`delta`**：精确对应 TD 残差 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$，其中 `token_rewards[:, t]` 为 $r_t$，`args.gamma * nv` 为折扣后的下一步价值。

- **`lastgaelam`**（last GAE lambda）：变量名直接编码了算法语义——"上一步（更靠后时刻）已计算好的 $A^{\mathrm{GAE}(\gamma,\lambda)}$"。初始值为全零张量，对应 $A_T = 0$。每轮循环执行 $A_t \leftarrow \delta_t + \gamma\lambda \cdot A_{t+1}$，即维护式 $A_t = \delta_t + \gamma\lambda \cdot A_{t+1}$ 的状态。循环结束后 `advs_rev[::-1]` 将逆序列表还原为正序，得到形状为 $[B, T]$ 的优势矩阵。

最终 `returns = advantages + old_resp_values` 即 $\hat{R}_t = A_t + V(s_t)$，作为 Critic 的回归目标，这正是将优势函数定义 $A = Q - V$ 倒推还原出 $Q$ 值（即 TD($\lambda$) 回报）的直接应用。

---

# 附录 B：KL 估计器的选择

### B.1 KL 散度的精确定义与采样估计的必要性

KL 散度（Kullback–Leibler divergence）的精确定义为：

$$
\mathrm{KL}(p \| q) = \mathbb{E}_{x \sim p}\!\left[\log \frac{p(x)}{q(x)}\right] = \sum_{x} p(x) \log \frac{p(x)}{q(x)}
$$

在大语言模型场景下，$x$ 是一个 token 序列，$p$ 与 $q$ 分别为策略模型 $\pi_\theta$ 与参考模型 $\pi_{\mathrm{ref}}$ 在该序列上的联合概率。由于词表规模 $|V|$ 通常在 $10^4 \sim 10^5$ 量级，所有可能序列的总数为 $|V|^T$（$T$ 为序列长度），对全空间求和在计算上不可行。因此，我们只能通过**蒙特卡洛采样**——即利用已经采样到的 rollout——来近似估计 KL 散度。

设 $r = \log \frac{p(x)}{q(x)}$（log ratio），则 $\mathrm{KL}(p \| q) = \mathbb{E}_{x \sim p}[r]$，问题转化为：如何从单个（或少量）样本构造出方差尽可能小、偏差尽可能低、且数值性质良好的估计量？

---

### B.2 三种 KL 估计器：k1 / k2 / k3

John Schulman 在其博客 [*Approximating KL Divergence*](http://joschu.net/blog/kl-approx.html) 中系统比较了三种估计器。设 $r = \log\!\frac{p}{q}$（即 `log_ratio`），以下分析均在 $x \sim p$ 下进行。

**估计器 k1（直接估计，高方差）**

$$
k_1 = r = \log \frac{p}{q}
$$

- **无偏性**：$\mathbb{E}_{x\sim p}[k_1] = \mathrm{KL}(p\|q)$，无偏。
- **缺陷**：方差大，且 $k_1$ 可以取负值（当 $p(x) < q(x)$ 时），导致单样本估计不稳定。

**估计器 k2（平方近似，低方差）**

$$
k_2 = \frac{1}{2} r^2 = \frac{1}{2}\!\left(\log \frac{p}{q}\right)^{\!2}
$$

- **有偏性**：由 Taylor 展开，$\mathrm{KL}(p\|q) \approx \frac{1}{2}\mathbb{E}[r^2]$ 在 $r \to 0$ 时成立，但一般情况下 $\mathbb{E}[k_2] \neq \mathrm{KL}(p\|q)$，是**有偏估计**。
- **优点**：恒非负（$k_2 \geq 0$），方差较 $k_1$ 小，适合作为粗粒度的"距离"代理量。

**估计器 k3（最优估计） ⭐**

$$
k_3 = \frac{q}{p} - 1 - \log\frac{q}{p} = e^{-r} + r - 1
$$

其中 $-r = \log\frac{q}{p}$ 为反向 log ratio。k3 的构造思路来自**控制变量法**：注意到 $\mathbb{E}_{x\sim p}\!\left[\frac{q(x)}{p(x)} - 1\right] = 0$（因为 $\sum_x q(x) - p(x) = 0$），因此可将其作为零均值的控制变量加到 $k_1$ 上：

$$
k_3 = k_1 + \underbrace{\left(\frac{q}{p} - 1\right)}_{\text{控制变量，均值} = 0} - \underbrace{k_1}_{\phantom{x}}
$$

整理后恰好等于 $(q/p - 1) - \log(q/p)$。由函数 $f(t) = t - 1 - \ln t \geq 0$（对 $t > 0$ 恒成立，等号当且仅当 $t=1$）可知 $k_3 \geq 0$。

综合性质对比如下：

| 估计器 | 无偏 | 恒非负 | 方差 |
|--------|------|--------|------|
| $k_1$  | ✓    | ✗      | 高   |
| $k_2$  | ✗    | ✓      | 低   |
| $k_3$  | ✓    | ✓      | 低   |

$k_3$ 同时满足无偏、非负、低方差三个条件，是理论上综合最优的选择。

---

### B.3 在 train_ppo.py 中的实际对应

#### B.3.1 k2 用于 Early Stop 判断

```python
approx_kl = (0.5 * (log_ratio ** 2) * resp_policy_mask).sum() / resp_policy_mask.sum()
```

此处 `log_ratio = log(π_old) - log(π_θ)`，即 $k_2$ 的 token 级均值。选用 k2 的理由如下：

1. **用途是判断，而非梯度信号**。Early stop 只需要一个标量阈值比较（如 `approx_kl > target_kl`），用来判断策略漂移是否过大，不进入反向传播。因此有偏问题可接受。
2. **恒非负保证语义正确**。"KL 散度"作为距离度量应非负；若用 $k_1$，负值将导致误判（实际已漂移但估计值为负，不触发 early stop）。
3. **低方差使判断更稳定**。多步 mini-batch 训练中，每次判断只有一个 batch 的样本，$k_2$ 的低方差让阈值比较更可靠。

#### B.3.2 k3 用于参考模型 KL 惩罚进入 Loss

```python
kl_ref_penalty = (
    (torch.exp(ref_resp_logp[inds] - mb_resp_logp)
     - (ref_resp_logp[inds] - mb_resp_logp) - 1.0) * mask
).sum() / mask.sum()
```

**推导对应关系。** 设 `log_ratio_qp = ref_resp_logp - mb_resp_logp`，即：

$$
\text{log\_ratio\_qp} = \log \pi_{\mathrm{ref}}(a|s) - \log \pi_\theta(a|s) = \log \frac{\pi_{\mathrm{ref}}}{\pi_\theta}
$$

代入 $k_3$ 的表达式（注意此时 $p = \pi_\theta$，$q = \pi_{\mathrm{ref}}$，$-r = \log\frac{q}{p} = \text{log\_ratio\_qp}$）：

$$
k_3 = e^{\log(\pi_{\mathrm{ref}}/\pi_\theta)} - \log\frac{\pi_{\mathrm{ref}}}{\pi_\theta} - 1
= e^{\text{log\_ratio\_qp}} - \text{log\_ratio\_qp} - 1
$$

与代码完全吻合。该项估计的是 $\mathrm{KL}(\pi_\theta \| \pi_{\mathrm{ref}})$，以 $\pi_\theta$ 为采样分布（rollout 本身由 $\pi_\theta$ 产生），满足 $k_3$ 无偏性的前提条件。

**为何此处必须用 k3（而非 k1）。** KL 惩罚项以正系数进入 loss：

$$
\mathcal{L}_{\mathrm{total}} = -\mathcal{L}_{\mathrm{PPO}} + \beta \cdot \widehat{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})
$$

若使用 $k_1 = \log(\pi_\theta/\pi_{\mathrm{ref}})$，当 $\pi_\theta(a) < \pi_{\mathrm{ref}}(a)$ 时，$k_1 < 0$，KL 惩罚项变为负值，优化目标反而会**鼓励策略远离参考模型**，与设计意图完全相悖。而 $k_3 \geq 0$ 恒成立，确保惩罚项始终为非负约束，维持 $\pi_\theta$ 靠近 $\pi_{\mathrm{ref}}$ 的语义。此外，$k_3$ 的无偏性意味着其期望准确等于真实 KL，梯度方向在统计上正确；低方差则使 loss 曲面更平滑，训练更稳定。

综上，**k2 的恒非负性使其适合做判断代理量，k3 的无偏 + 恒非负 + 低方差三重保证使其成为进入梯度流的 KL 惩罚的唯一合理选择**。

---

# 附录 C：PPO-Clip 的几何意义

### C.1 从 TRPO 到 PPO：为什么需要"软性"约束

**TRPO 的硬约束困境**

信任域策略优化（Trust Region Policy Optimization, TRPO）是 PPO 的直接前身，其核心思想是：在保证策略更新"不太大"的前提下，最大化期望回报。TRPO 将"不太大"形式化为 KL 散度约束：

$$\max_\theta \; \mathbb{E}_t\!\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_\text{old}}(a_t \mid s_t)} \hat{A}_t\right] \quad \text{s.t.} \quad \mathbb{E}_t\!\left[\mathrm{KL}\!\left(\pi_{\theta_\text{old}}(\cdot \mid s_t) \,\|\, \pi_\theta(\cdot \mid s_t)\right)\right] \leq \delta$$

这是一个带**硬约束**的优化问题，求解需要计算 KL 散度对参数 $\theta$ 的 Hessian 矩阵（费雪信息矩阵），并通过共轭梯度法近似自然梯度。对于参数量动辄数亿的语言模型，这一二阶计算的显存与算力开销几乎不可承受，工程实现极为复杂。

---

### C.2 替代目标的"无界"隐患

若放弃 TRPO 的硬约束，直接优化重要性采样目标：

$$L^\text{IS}(\theta) = \mathbb{E}_t\!\left[\rho_t \cdot \hat{A}_t\right], \quad \rho_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_\text{old}}(a_t \mid s_t)}$$

则 $\rho_t$ 原则上可以任意大。当某一个动作的优势 $\hat{A}_t > 0$ 时，梯度会不断推高 $\pi_\theta(a_t)$，导致 $\rho_t \to \infty$；对应地，策略分布在一步更新后就可能完全坍缩到少数动作上，进而**策略崩溃**（policy collapse），后续 rollout 数据的分布将与 $\pi_{\theta_\text{old}}$ 严重失配，使整个 RL 训练失稳。

---

### C.3 PPO-Clip 核心：双 Case 分析 ⭐

PPO-Clip 用一个极为简洁的"截断+取最小"操作替换了 TRPO 的约束求解：

$$L^\text{CLIP}(\theta) = \mathbb{E}_t\!\left[\min\!\left(\rho_t \hat{A}_t,\; \operatorname{clip}(\rho_t,\, 1-\varepsilon,\, 1+\varepsilon)\cdot \hat{A}_t\right)\right]$$

其中 $\operatorname{clip}(\rho, 1-\varepsilon, 1+\varepsilon)$ 将概率比强制限制在 $[1-\varepsilon, 1+\varepsilon]$ 区间内。下面按 $\hat{A}$ 的符号分两种情况逐步展开。

**Case 1：$\hat{A}_t > 0$（好动作，应当提升概率）**

此时 $\hat{A}_t > 0$，两项均为正。

| $\rho_t$ 的范围 | $\operatorname{clip}(\rho_t)$ | $\min$ 选哪项 | 梯度状态 |
|:---|:---|:---|:---|
| $\rho_t \in (0,\, 1+\varepsilon]$ | $= \rho_t$（未触发） | 两者相等，选 $\rho_t \hat{A}_t$ | 正常，$\partial L / \partial \theta \neq 0$ |
| $\rho_t > 1+\varepsilon$ | $= 1+\varepsilon$（触发上界） | $(1+\varepsilon)\hat{A}_t < \rho_t \hat{A}_t$，选 $(1+\varepsilon)\hat{A}_t$ | **梯度被截断**，$\partial L / \partial \theta = 0$ |

**直觉**：好动作的新策略概率"已经比旧策略高出 $\varepsilon$ 以上"，就不再继续给它加速——额外的提升不反映在目标函数里，因此没有梯度激励。

**Case 2：$\hat{A}_t < 0$（坏动作，应当降低概率）**

此时 $\hat{A}_t < 0$，两项均为负。"取 $\min$"等价于取**绝对值最大**的那一项。

| $\rho_t$ 的范围 | $\operatorname{clip}(\rho_t)$ | $\min$ 选哪项 | 梯度状态 |
|:---|:---|:---|:---|
| $\rho_t \in [1-\varepsilon,\, +\infty)$ | $= \rho_t$ 或 $= 1+\varepsilon$（上界触发但 $A<0$ 时绝对值更大） | 选 $\rho_t \hat{A}_t$（更负） | 正常，梯度继续压低 $\pi_\theta$ |
| $\rho_t < 1-\varepsilon$ | $= 1-\varepsilon$（触发下界） | $(1-\varepsilon)\hat{A}_t > \rho_t \hat{A}_t$（更接近 0），选 $(1-\varepsilon)\hat{A}_t$ | **梯度被截断**，$\partial L / \partial \theta = 0$ |

**直觉**：坏动作的新策略概率"已经比旧策略低出 $\varepsilon$ 以上"，就不再继续惩罚它——已经足够低了，继续压下去没有意义，且可能引发训练不稳定。

---

### C.4 几何图示：$(\rho, L^\text{CLIP})$ 平面上的分段函数

以 $\hat{A} = +1$（好动作）和 $\hat{A} = -1$（坏动作）为例，$\varepsilon = 0.2$：

```
L^CLIP
  |                          ___________________  (A=+1 情形，斜率为 1，
  |                    _____/                      超过 1.2 后水平截断)
  |              _____/
  |         ____/
  |    ____/ 斜率=1（ρ ≤ 1.2 时正常增长）
  |___/
  +----+----+----+----+----+----> ρ
  0   0.2  0.8  1.0  1.2  2.0
       |              |
      (1-ε)          (1+ε)

  0
  |
  |__ ρ
  0   0.8   1.0   1.2   2.0
  |\
  | \  (A=-1 情形，斜率为 -1，
  |  \  低于 0.8 后水平截断)
  |   \______________________
```

更精确地，当 $\hat{A} > 0$ 时，$L^\text{CLIP}$ 是关于 $\rho$ 的**折线**：

$$L^\text{CLIP}(\rho) = \begin{cases} \rho \cdot \hat{A} & 0 < \rho \leq 1+\varepsilon \\ (1+\varepsilon)\cdot \hat{A} & \rho > 1+\varepsilon \end{cases}$$

当 $\hat{A} < 0$ 时：

$$L^\text{CLIP}(\rho) = \begin{cases} (1-\varepsilon)\cdot \hat{A} & 0 < \rho < 1-\varepsilon \\ \rho \cdot \hat{A} & \rho \geq 1-\varepsilon \end{cases}$$

两段之外均退化为常数，梯度为零。

---

### C.5 关键非对称性：PPO 是"悲观"目标函数

注意到 $L^\text{CLIP}$ 对 $L^\text{IS}$ 是**单向截断**：

- 当更新方向为"有利"（好动作继续增大 $\rho$，或坏动作继续减小 $\rho$），一旦超出 $[1-\varepsilon, 1+\varepsilon]$ 区间便截断；
- 当更新方向为"修正"（把过大的 $\rho$ 拉回来），**不截断**，梯度照常传播。

因此，对任意参数 $\theta$，恒有：

$$L^\text{CLIP}(\theta) \leq L^\text{IS}(\theta)$$

$L^\text{CLIP}$ 是 $L^\text{IS}$ 的**悲观下界（pessimistic lower bound）**。这一设计确保了目标函数在"过度更新"方向没有激励，只在"合理更新"方向保持有效梯度，从而在不引入约束求解的前提下隐式地实现了类似 TRPO 的信任域效果。

---

### C.6 与 TRPO 的工程对比

| 维度 | TRPO | PPO-Clip |
|:---|:---|:---|
| 约束类型 | 显式 KL $\leq \delta$ 硬约束 | 隐式，通过 clip 软化 |
| 优化阶数 | 二阶（需 Hessian / 费雪信息矩阵） | **一阶 SGD** |
| 单步计算量 | $O(n^2)$ 或共轭梯度迭代 | 与普通 minibatch 相当 |
| 分布式友好性 | 较差，需额外同步 | 极好，标准 DDP 即可 |
| 超参 | $\delta$（信任域半径） | $\varepsilon$（clip 范围） |

PPO 的工程可行性使其成为大规模 RLHF 训练的标准基础设施，与 TRPO 相比在理论保证上做了适度放松，但在实践中已足够稳定。

---

### C.7 clip_epsilon 的取值：为什么常用 0.2

原始 PPO 论文（Schulman et al., 2017）通过实验对比了 $\varepsilon \in \{0.1, 0.2, 0.3\}$，结论是 $\varepsilon = 0.2$ 在约束力度和学习速度之间取得最佳平衡：

- **$\varepsilon$ 过大**（如 0.4）：截断区间 $[0.6, 1.4]$ 过宽，几乎不触发 clip，退化为无约束的 $L^\text{IS}$，策略崩溃风险恢复；
- **$\varepsilon$ 过小**（如 0.05）：信任域过窄，每次只允许极微小的更新，即使优势信号强烈也无法快速提升，导致学习极慢，尤其在 sparse reward 任务中几乎无法收敛；
- **$\varepsilon = 0.2$**：经验上对应每步更新后 $\mathrm{KL}(\pi_{\theta_\text{old}} \| \pi_\theta) \approx 0.01 \sim 0.05$ 的量级，与 TRPO 常用的 $\delta = 0.01$ 信任域宽度大致匹配。

在 MiniMind 的实现中，该超参通过 `--clip_epsilon`（默认 `0.2`）传入：

```python
parser.add_argument("--clip_epsilon", type=float, default=0.2, help="PPO裁剪参数")
```

---

### C.8 代码对照：为什么 `max(-Aρ, -A·clip(ρ))` 等价于 `-min(Aρ, A·clip(ρ))`

`train_ppo.py` 中实际实现如下（本项目使用梯度**下降**，因此最大化 $L^\text{CLIP}$ 等价于最小化 $-L^\text{CLIP}$）：

```python
policy_loss = (torch.max(
    -advantages * ratio,
    -advantages * torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon)
) * mask).sum() / ...
```

符号变换过程逐步推导如下：

**第一步**：PyTorch 使用梯度下降最小化 `policy_loss`，因此要将最大化目标取负：

$$\text{最小化} \; (-L^\text{CLIP}) = \text{最小化} \; -\min\!\left(\rho \hat{A},\; \operatorname{clip}(\rho) \cdot \hat{A}\right)$$

**第二步**：对任意实数序列，有恒等式 $-\min(x, y) = \max(-x, -y)$：

$$-\min\!\left(\rho \hat{A},\; \operatorname{clip}(\rho) \cdot \hat{A}\right) = \max\!\left(-\rho \hat{A},\; -\operatorname{clip}(\rho) \cdot \hat{A}\right)$$

**第三步**：提取公因子 $-\hat{A}$（注意符号）：

$$= \max\!\left((-\hat{A}) \cdot \rho,\; (-\hat{A}) \cdot \operatorname{clip}(\rho)\right)$$

这正是代码中 `-advantages * ratio` 和 `-advantages * torch.clamp(ratio, ...)` 两项取 `torch.max` 的写法。

**关键细节**：当 `advantages`（即 $\hat{A}$）为负时，`-advantages` 为正，`torch.max` 会倾向于选较大的 $\rho$ 倍数项，这与 $\hat{A} < 0$ 时 $L^\text{CLIP}$ 选"绝对值最小"（即最接近 0 的负数）的逻辑完全一致——`max` 在负数域中选的是"最不负"的那个，恰好对应原始 `min` 在 $\hat{A}<0$ 时选较大（绝对值较小）的负值。因此，**`max(-Aρ, -A·clip(ρ))` 与 `-min(Aρ, A·clip(ρ))` 在数学上完全等价，与 $\hat{A}$ 的符号无关**，无需分 Case 特殊处理，一个 `torch.max` 调用即可统一覆盖全部情形。

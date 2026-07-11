---
title: "PPO：GAE、Advantage 与 Loss"
description: "GAE 优势估计与 PPO loss 的推导讲解"
weight: 30
type: "deep-dive"
stage: 6
status: "writing"
source_paths:
  - "/Users/jyxc-dz-0100664/Documents/myproject/minimind/docs/ppo_gae_advantage_loss讲解.md"
---
> 本文结合 `trainer/train_ppo.py` 的实际代码，从最根本的问题出发，讲清楚：
> 1. advantage 到底想表达什么；
> 2. GAE 为什么这么设计、怎么算；
> 3. PPO 各项 loss（policy loss / value loss / KL）如何计算；
> 4. 用具体数字例子把整个流程跑一遍。

---

## 一、Advantage 到底想表达什么

一句话：**advantage `A_t` = "在状态 `s_t` 选了这个 token，比平均水平好多少"。**

$$
A_t = Q(s_t, a_t) - V(s_t)
$$

- `V(s_t)`：在 `s_t` 这个状态下，**平均**能拿多少回报（critic 估计的基准线）。
- `Q(s_t, a_t)`：在 `s_t` **具体选了 `a_t` 这个 token 后**，能拿多少回报。
- 两者之差就是 advantage：**这个选择是高于还是低于预期。**

### 类比

你考了 70 分。这是好是坏？取决于班级平均分：

- 班级平均 50（=V） → 你 +20（A>0），做得好，**鼓励**这种行为。
- 班级平均 90（=V） → 你 -20（A<0），做得差，**抑制**。

PPO 的 policy loss 就是 `-advantage × ratio`：A>0 的 token 提高概率，A<0 的降低概率。**所以 advantage 是整个 RL 的"方向盘"。**

---

## 二、难点：Q 我们不知道，只能估计

`V(s_t)` 有 critic 直接给。但 `Q(s_t, a_t)`（选了这个 token 之后的真实总回报）**没法直接算**，只能估计。这就是 GAE 要解决的问题：**怎么估 Q，进而估 A。**

有两个极端的估法：

### 估法 1：用 critic 一步预测（TD，纯 bootstrap）

$$
Q(s_t,a_t) \approx r_t + \gamma V(s_{t+1})
$$

代回 advantage，得到 **TD 残差** `δ_t`：

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

- **优点**：只看一步，critic 估值稳定 → **方差小**。
- **缺点**：完全信任 critic，如果 critic 估不准 → **偏差大**。

对应代码：

```python
delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]
```

### 估法 2：用真实奖励一路加到底（蒙特卡洛）

$$
Q(s_t,a_t) \approx r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots
$$

减去 `V(s_t)` 得到 advantage。

- **优点**：用的是真实奖励，不靠 critic → **偏差小**。
- **缺点**：一条轨迹运气成分大，token 越多累计越抖 → **方差大**。

---

## 三、GAE = 在两个极端之间"调和"

GAE（Generalized Advantage Estimation）的核心思想：**不要只用一步（估法1），也不要用全部（估法2），而是把"看 1 步、看 2 步、看 3 步……"的所有估计做一个指数加权平均**，用 `λ` 控制权重衰减。

数学上可以证明，这个加权平均能化简成一个极其简洁的**递推式**：

$$
A_t = \delta_t + \gamma\lambda\, A_{t+1}
$$

展开后等价于：

$$
A_t = \delta_t + (\gamma\lambda)\delta_{t+1} + (\gamma\lambda)^2\delta_{t+2} + \cdots
$$

也就是说：**当前 token 的好坏 = 它自己造成的惊喜 + 它之后所有 token 惊喜的折扣总和。** 末尾的大奖励就是通过这个机制，一层层"信用回传"给前面的每个 token。

对应代码：

```python
lastgaelam = delta + args.gamma * args.lam * lastgaelam
```

`lastgaelam` 就是 `A_{t+1}`（后一个 token 已经算好的 advantage）。

### λ 是调和旋钮

- `λ = 0` → `A_t = δ_t`，退化成估法 1（纯 TD，方差最小、偏差大）。
- `λ = 1` → 退化成估法 2（蒙特卡洛，偏差最小、方差大）。
- `λ = 0.95`（代码默认）→ 偏向蒙特卡洛但保留一点 critic 平滑，经验上的好折中。

### 为什么必须"从后往前"算

看递推式 `A_t = δ_t + γλ·A_{t+1}`：算 `A_t` **需要先知道 `A_{t+1}`**。所以必须从最后一个 token 倒着算，这就是 `for t in reversed(...)`。

---

## 四、代码逐行对照（GAE 部分）

```python
token_rewards = torch.zeros_like(old_resp_logp)
last_idx = resp_lengths - 1  # [B]
token_rewards[..., last_idx[valid_resp]] += rewards[valid_resp]  # 末尾加外部奖励

gen_len = old_resp_values.size(1)
lastgaelam = torch.zeros(B, device=args.device)
advs_rev = []
for t in reversed(range(gen_len)):
    nv = old_resp_values[:, t + 1] if t < gen_len - 1 else 0.0
    delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]
    lastgaelam = delta + args.gamma * args.lam * lastgaelam
    advs_rev.append(lastgaelam)
advantages = torch.stack(advs_rev[::-1], dim=1)  # [B, R]
returns = advantages + old_resp_values  # [B, R]
```

要点说明：

| 代码 | 含义 |
|---|---|
| `token_rewards` 只在 `last_idx` 加 reward | 文本生成是**稀疏奖励**：中间 token 即时奖励为 0，整条回答的总分只记在最后一个有效 token（EOS 位置）。 |
| `nv = ... if t < gen_len-1 else 0.0` | 最后一个 token 没有"下一个状态"，所以 `V_{t+1}=0`（bootstrap 截断，隐含末尾是终止状态）。 |
| `advs_rev[::-1]` | 递推是倒序 append 的，最后翻转回正序。 |
| `returns = advantages + old_resp_values` | 因为 `A_t = Q - V`，所以 `Q = A + V`。`returns` 是 critic 的回归目标。 |

---

## 五、具体数字例子（完整跑一遍）

为了直观，取 `B=1`、response 长度 `R=4`（4 个 token 全部有效）。

### 设定输入

| 参数 | 值 |
|---|---|
| `gamma` (γ) | 1.0 |
| `lam` (λ) | 0.95 |
| critic 价值 `old_resp_values` | `[1.0, 0.5, 0.2, 0.8]` |
| 序列级外部奖励 `rewards` | `2.0` |
| `resp_lengths` | `4` |

即模型对 4 个 response token 估计的状态价值分别是 `V₀=1.0, V₁=0.5, V₂=0.2, V₃=0.8`。

### 第 1 步：构造 token_rewards

```
token_rewards = [0, 0, 0, 2.0]
```

整条回答的总奖励 `2.0` 只记在最后一个 token 上。

### 第 2 步：GAE 反向递推

**t = 3（末尾）**：`nv = 0`
```
δ₃ = 2.0 + 1.0×0 − 0.8 = 1.2
A₃ = 1.2 + γλ×0        = 1.2
```

**t = 2**：`nv = V₃ = 0.8`
```
δ₂ = 0 + 1.0×0.8 − 0.2 = 0.6
A₂ = 0.6 + 0.95×1.2    = 1.74
```

**t = 1**：`nv = V₂ = 0.2`
```
δ₁ = 0 + 1.0×0.2 − 0.5 = -0.3
A₁ = -0.3 + 0.95×1.74  = 1.353
```

**t = 0**：`nv = V₁ = 0.5`
```
δ₀ = 0 + 1.0×0.5 − 1.0 = -0.5
A₀ = -0.5 + 0.95×1.353 = 0.785
```

### 第 3 步：拼回正序

```
advs_rev      = [A₃, A₂, A₁, A₀] = [1.2, 1.74, 1.353, 0.785]
advantages    = [A₀, A₁, A₂, A₃] = [0.785, 1.353, 1.74, 1.2]
```

### 第 4 步：returns

```
returns = advantages + old_resp_values
        = [0.785+1.0, 1.353+0.5, 1.74+0.2, 1.2+0.8]
        = [1.785, 1.853, 1.94, 2.0]
```

### 数字解读

1. **advantage 全为正**：因为末尾拿了 `2.0` 的大奖励，而 critic 之前估值偏低，说明"实际比预期好"，于是这些 token 都会被鼓励。
2. **returns 末尾 = 2.0**：`A₃ + V₃ = 1.2 + 0.8 = 2.0`，恰好等于真实奖励。critic 之前估 `V₃=0.8`，现在知道真值是 `2.0`，value loss 会把它往上拉。
3. **γλ 的信用回传**：末尾奖励一层层往前打折传递。离末尾越远，折扣 `(γλ)^k` 越多。

### 一个更能体现 GAE 价值的最小例子（2 token）

设 `V = [0.5, 0.3]`，末尾奖励 `2.0`，γ=1, λ=0.95，`token_rewards = [0, 2.0]`：

**t=1（末尾）**：`nv=0`
```
δ₁ = 2.0 + 0 − 0.3 = 1.7
A₁ = 1.7
```
**t=0**：`nv = V₁ = 0.3`
```
δ₀ = 0 + 0.3 − 0.5 = -0.2     ← 这一步本身略低于预期
A₀ = -0.2 + 0.95×1.7 = 1.415  ← 但它引向了后面的大惊喜，整体仍为正
```

**解读**：token0 单看 `δ₀` 是负的（略亏），但因为它**引向了**后面的好结果，GAE 把未来的惊喜折现回来，最终 `A₀` 仍为正 → 也鼓励。这正是 GAE 的价值：**让"为后续好结果做铺垫"的早期 token 也能得到正确的信用分配。** 如果只用 `δ`（λ=0），token0 会被误判为坏（-0.2），这就是纯 TD 的偏差问题。

---

## 六、Advantage 标准化

```python
adv_mean = (advantages * resp_policy_mask).sum() / resp_policy_mask.sum().clamp(min=1)
adv_var = ((advantages - adv_mean) ** 2 * resp_policy_mask).sum() / resp_policy_mask.sum().clamp(min=1)
advantages = (advantages - adv_mean) * torch.rsqrt(adv_var + 1e-8) * resp_policy_mask
```

把 advantage 减均值除标准差（白化），**降低梯度方差、稳定训练**。注意所有统计量都乘 `resp_policy_mask`，**只在有效 response token 上计算**，padding 不参与。

---

## 七、PPO Loss 计算

### 7.1 Policy Loss（actor，带 clip）

```python
ratio = torch.exp(log_ratio)   # log_ratio = mb_resp_logp - old_resp_logp
policy_loss = ((torch.max(-advantages[inds] * ratio,
                          -advantages[inds] * torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon))
               * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1)
               + args.kl_coef * kl_ref_penalty)
```

公式：

$$
\text{ratio}_t = \exp(\log\pi_\theta - \log\pi_{old}) = \frac{\pi_\theta(y_t)}{\pi_{old}(y_t)}
$$

$$
L_{actor} = -\,\mathbb{E}\Big[\min\big(\text{ratio}_t A_t,\ \text{clip}(\text{ratio}_t,\,1-\epsilon,\,1+\epsilon)A_t\big)\Big] + \beta_{kl}\cdot \text{KL}_{ref}
$$

- 代码用 `max(-ratio·A, -clip·A)` 等价于 `-min(ratio·A, clip·A)`（加了负号，取最小变取最大）。
- `clip_epsilon=0.2`。**clip 作用**：当某 token ratio 偏离 1 太多（策略变化太大）时，把它的梯度"剪掉"，限制单步更新幅度——这正是 PPO "Proximal"（近端）的来源。

### 7.2 Value Loss（critic，clipped MSE）

```python
value_loss = 0.5 * (torch.max((mb_resp_values - returns[inds]) ** 2,
                              (torch.clamp(mb_resp_values, old_resp_values[inds] - args.cliprange_value,
                                           old_resp_values[inds] + args.cliprange_value) - returns[inds]) ** 2)
                    * resp_value_mask[inds]).sum() / resp_value_mask[inds].sum().clamp(min=1)
```

公式：

$$
L_{critic} = \tfrac12\,\mathbb{E}\Big[\max\big((V_\theta - R)^2,\ (\text{clip}(V_\theta, V_{old}\pm\delta) - R)^2\big)\Big]
$$

- 让 `V_θ` 回归 `returns`，同样裁剪 value 的更新幅度（`cliprange_value=0.2`），防止 critic 单步跳变太大。取 `max` 是为了保留惩罚较大的那一项（pessimistic）。

### 7.3 KL Penalty（约束别偏离 reference）

```python
kl_ref_penalty = ((torch.exp(ref_resp_logp[inds] - mb_resp_logp) - (ref_resp_logp[inds] - mb_resp_logp) - 1.0)
                  * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1)
```

这是 **k3 估计量**（无偏、恒非负）：

$$
\text{KL} \approx \mathbb{E}\big[\, e^{\log\pi_{ref}-\log\pi_\theta} - (\log\pi_{ref}-\log\pi_\theta) - 1 \,\big]
$$

以 `kl_coef=0.02` 加进 policy loss，防止 π_θ 跑太远导致 reward hacking。

> 注意：minimind 采用 **KL-in-loss**（KL 直接加到 loss）的方式，而不是 verl 那种 `apply_kl_penalty()`（把 KL 减进 token reward 再走 GAE）的方式。

### 7.4 总 Loss 与更新

```python
loss = (policy_loss + args.vf_coef * value_loss + aux_loss) / args.accumulation_steps
loss.backward()
```

$$
L = L_{actor} + c_{vf}\cdot L_{critic} + L_{aux}
$$

- `vf_coef=0.5`，`aux_loss` 是 MoE 负载均衡损失（非 MoE 时为 0）。
- actor / critic 用两个独立优化器和学习率，梯度裁剪 + 梯度累积后一起 `step()`。

---

## 八、一句话总览

> **GAE 在"只信 critic 一步（方差小但有偏）"和"用真实奖励到底（无偏但方差大）"之间，用 λ 做指数加权折中；通过从后往前的递推 `A_t = δ_t + γλ·A_{t+1}`，把未来每一步的 TD 惊喜按折扣累加，实现对每个 token 的信用分配。advantage 告诉 PPO 每个 token 该鼓励还是抑制，returns 则告诉 critic 该往哪修正。**

| 概念 | 公式 | 变量 | 形状 |
|---|---|---|---|
| TD 残差 | `δ_t = r_t + γV_{t+1} − V_t` | `delta` | [B] |
| 优势 | `A_t = δ_t + γλ·A_{t+1}` | `advantages` | [B, R] |
| 回报 | `R_t = A_t + V_t` | `returns` | [B, R] |
| ratio | `π_θ/π_old` | `ratio` | [mb, R] |
| policy loss | `-min(ratio·A, clip·A) + β·KL` | `policy_loss` | 标量 |
| value loss | `½·max((V−R)², (clip(V)−R)²)` | `value_loss` | 标量 |

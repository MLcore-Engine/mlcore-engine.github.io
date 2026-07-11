---
title: "第 10 章 Actor-Critic：用 Critic 估计价值，用 Actor 更新策略"
---

# 第 10 章 Actor-Critic：用 Critic 估计价值，用 Actor 更新策略

## 10.1 这一章解决什么问题

REINFORCE 用完整 return 估计 `qπ`，方差大，而且要等 episode 结束。Actor-Critic 的想法：

- Actor：策略 `π(a|s,θ)`，负责选动作和更新策略。
- Critic：价值函数估计器，负责评价 Actor 的动作。

一句话：

> Actor 决定怎么做，Critic 评价做得好不好，评价信号反过来指导 Actor。

## 10.2 最简单的 Actor-Critic：QAC

策略梯度更新：

$$
\theta_{t+1}=\theta_t+\alpha_\theta
\nabla_\theta\ln\pi(a_t|s_t,\theta_t)q_t(s_t,a_t).
$$

如果 `q_t` 用 TD + 函数近似来估计，就是 Actor-Critic。

QAC 的 Critic 学：

$$
\hat q(s,a,w).
$$

TD error：

$$
\delta_t
=r_{t+1}+\gamma \hat q(s_{t+1},a_{t+1},w_t)
-\hat q(s_t,a_t,w_t).
$$

Critic 更新：

$$
w_{t+1}=w_t+\alpha_w\delta_t\nabla_w\hat q(s_t,a_t,w_t).
$$

Actor 更新：

$$
\theta_{t+1}
=\theta_t+\alpha_\theta
\nabla_\theta\ln\pi(a_t|s_t,\theta_t)
\hat q(s_t,a_t,w_{t+1}).
$$

QAC 是 on-policy，因为 `a_t` 和 `a_{t+1}` 都来自当前策略。

## 10.3 Baseline 不改变策略梯度

策略梯度：

$$
\nabla_\theta J
=\mathbb{E}[\nabla_\theta\ln\pi(A|S,\theta)q_\pi(S,A)].
$$

可以减去任意只依赖状态的 baseline `b(S)`：

$$
\nabla_\theta J
=\mathbb{E}[\nabla_\theta\ln\pi(A|S,\theta)(q_\pi(S,A)-b(S))].
$$

原因是：

$$
\mathbb{E}_{A\sim\pi}[\nabla_\theta\ln\pi(A|S,\theta)b(S)]=0.
$$

推导：

$$
\sum_a\pi(a|s)\nabla_\theta\ln\pi(a|s)b(s)
=b(s)\sum_a\nabla_\theta\pi(a|s)
=b(s)\nabla_\theta\sum_a\pi(a|s)
=b(s)\nabla_\theta1=0.
$$

baseline 不改变期望梯度，但会改变方差。

## 10.4 Advantage Actor-Critic A2C

常用 baseline 是状态价值：

$$
b(s)=v_\pi(s).
$$

于是：

$$
q_\pi(s,a)-v_\pi(s)=A_\pi(s,a),
$$

称为 advantage。它表示动作 `a` 比当前状态的平均水平好多少。

策略更新：

$$
\theta_{t+1}
=\theta_t+\alpha_\theta
\nabla_\theta\ln\pi(a_t|s_t,\theta_t)A_t.
$$

实际中用 TD error 近似 advantage：

$$
A_t\approx\delta_t
=r_{t+1}+\gamma \hat v(s_{t+1},w_t)-\hat v(s_t,w_t).
$$

Critic 更新：

$$
w_{t+1}=w_t+\alpha_w\delta_t\nabla_w\hat v(s_t,w_t).
$$

Actor 更新：

$$
\theta_{t+1}
=\theta_t+\alpha_\theta\delta_t\nabla_\theta\ln\pi(a_t|s_t,\theta_t).
$$

直觉：

- `δt>0`：结果比预期好，提高这个动作概率。
- `δt<0`：结果比预期差，降低这个动作概率。

## 10.5 A2C 小例子

假设：

$$
\hat v(s_t)=5,\quad r_{t+1}=1,\quad \hat v(s_{t+1})=8,\quad \gamma=0.9.
$$

TD error：

$$
\delta_t=1+0.9\times8-5=3.2.
$$

这是正 advantage。Actor 会提高 `a_t` 在 `s_t` 下的概率。Critic 也会把 `v(s_t)` 往 `8.2` 拉近。

如果奖励为 `-3`：

$$
\delta_t=-3+7.2-5=-0.8.
$$

Actor 会降低这次动作概率。

## 10.6 Off-policy Actor-Critic 与重要性采样

策略梯度本来是 on-policy：

$$
\mathbb{E}_{A\sim\pi}[\cdot].
$$

如果样本来自行为策略 `β`，而我们想更新目标策略 `π`，需要 importance sampling。

基本恒等式：

$$
\mathbb{E}_{X\sim p_0}[f(X)]
=\mathbb{E}_{X\sim p_1}
\left[
\frac{p_0(X)}{p_1(X)}f(X)
\right].
$$

在策略里，权重是：

$$
\rho_t=\frac{\pi(a_t|s_t,\theta_t)}{\beta(a_t|s_t)}.
$$

Off-policy policy gradient：

$$
\nabla_\theta J
=\mathbb{E}_{S,A\sim\beta}
\left[
\frac{\pi(A|S,\theta)}{\beta(A|S)}
\nabla_\theta\ln\pi(A|S,\theta)q_\pi(S,A)
\right].
$$

带 baseline 和 TD error 后：

Critic：

$$
w_{t+1}
=w_t+\alpha_w\rho_t\delta_t\nabla_wv(s_t,w_t).
$$

Actor：

$$
\theta_{t+1}
=\theta_t+\alpha_\theta\rho_t\delta_t
\nabla_\theta\ln\pi(a_t|s_t,\theta_t).
$$

## 10.7 重要性采样小例子

想估计公平硬币 `p0(+1)=0.5` 下 `E[X]`，但样本来自偏硬币：

$$
p_1(+1)=0.8,\quad p_1(-1)=0.2.
$$

直接平均会收敛到：

$$
0.8(1)+0.2(-1)=0.6.
$$

但目标期望是 0。用重要性权重：

若样本 `+1`：

$$
\frac{p_0(+1)}{p_1(+1)}=\frac{0.5}{0.8}=0.625.
$$

若样本 `-1`：

$$
\frac{p_0(-1)}{p_1(-1)}=\frac{0.5}{0.2}=2.5.
$$

负样本在目标分布中比行为分布更重要，所以权重大。这就是 off-policy 修正的直觉。

## 10.8 Deterministic Policy Gradient

前面策略是随机策略：

$$
\pi(a|s,\theta).
$$

确定性策略直接输出动作：

$$
a=\mu(s,\theta).
$$

适合连续动作空间，比如机器人控制里的力矩、角速度。

确定性策略梯度定理：

$$
\nabla_\theta J(\theta)
=\mathbb{E}_{S\sim\rho_\mu}
\left[
\nabla_\theta\mu(S,\theta)
\nabla_a q_\mu(S,a)|_{a=\mu(S,\theta)}
\right].
$$

注意它没有对动作分布取期望，因为动作由 `μ(s)` 唯一决定。

## 10.9 Deterministic Actor-Critic

Critic 学：

$$
\hat q(s,a,w).
$$

TD error：

$$
\delta_t
=r_{t+1}
+\gamma\hat q(s_{t+1},\mu(s_{t+1},\theta_t),w_t)
-\hat q(s_t,a_t,w_t).
$$

Critic 更新：

$$
w_{t+1}=w_t+\alpha_w\delta_t\nabla_w\hat q(s_t,a_t,w_t).
$$

Actor 更新：

$$
\theta_{t+1}
=\theta_t+\alpha_\theta
\nabla_\theta\mu(s_t,\theta_t)
\nabla_a\hat q(s_t,a,w_{t+1})|_{a=\mu(s_t,\theta_t)}.
$$

行为策略可以是：

$$
a_t=\mu(s_t,\theta_t)+\text{noise}.
$$

这就是 DDPG 等算法的基本思想。

## 10.10 Actor-Critic 总结

| 算法 | Critic 估计 | Actor 使用的信号 | 策略类型 | 是否 on-policy |
|---|---|---|---|---|
| QAC | `q(s,a)` | `q(s,a)` | 随机策略 | on-policy |
| A2C | `v(s)` | TD error / advantage | 随机策略 | on-policy |
| Off-policy AC | `v(s)` 或 `q(s,a)` | importance weight × TD error | 随机策略 | off-policy |
| DPG | `q(s,a)` | `∇a q` | 确定性策略 | off-policy |

---

## 参考另外两个 PDF 的补充核心

来源范围：

- `Book-all-in-one_2024.09.pdf` 第 10 章，页 228-249
- `slidesContinuouslyUpdated_2024.12.pdf` Lecture 10，页 602-657

### 1. Baseline 的作用是降方差，不改变期望梯度

书稿版强调：加入 baseline 后：

$$
\mathbb{E}[\nabla_\theta\ln\pi(A|S,\theta)b(S)]=0.
$$

所以期望梯度不变。但随机梯度的方差会变。A2C 选择：

$$
b(s)=v_\pi(s)
$$

得到 advantage：

$$
A_\pi(s,a)=q_\pi(s,a)-v_\pi(s).
$$

这比直接用 `q` 更稳定，因为它评价的是“这个动作比该状态平均水平好多少”。

### 2. Off-policy AC 需要两个地方都乘重要性权重

书稿版的 off-policy actor-critic 不只 actor 乘：

$$
\rho_t=\frac{\pi(a_t|s_t,\theta_t)}{\beta(a_t|s_t)}.
$$

critic 也乘：

$$
w_{t+1}=w_t+\alpha_w\rho_t\delta_t\nabla_wv(s_t,w_t).
$$

actor 更新：

$$
\theta_{t+1}
=\theta_t+\alpha_\theta\rho_t\delta_t\nabla_\theta\ln\pi(a_t|s_t,\theta_t).
$$

原因是样本来自行为策略 `β`，而 actor 和 critic 都在估计目标策略 `π` 下的量。

### 3. 重要性采样要求行为策略覆盖目标策略

如果 `β(a|s)=0` 但 `π(a|s)>0`，则比值：

$$
\frac{\pi(a|s)}{\beta(a|s)}
$$

不可用。书稿版用二元随机变量例子说明：如果行为分布永远不采某类样本，就无法靠重加权恢复目标分布。因此 off-policy 学习要求行为策略有足够探索。

### 4. DPG 为什么天然 off-policy

随机策略梯度要对动作分布采样：

$$
A\sim\pi(\cdot|S).
$$

确定性策略：

$$
a=\mu(s,\theta)
$$

没有动作随机变量，梯度是：

$$
\nabla_\theta J
=\mathbb{E}_{S\sim\rho_\mu}
\left[
\nabla_\theta\mu(S,\theta)\nabla_a q_\mu(S,a)|_{a=\mu(S)}
\right].
$$

因此行为策略可以是 `μ(s)+noise` 或其他探索策略，只要能提供有用状态分布和 critic 训练数据。

### 5. DPG/DDPG 的结构直觉

Deterministic actor 输出连续动作，critic 学 `q(s,a)` 并告诉 actor：“如果动作往哪个方向调，q 会变大”。也就是 actor 用：

$$
\nabla_a q(s,a)
$$

作为动作方向的改进信号，再通过

$$
\nabla_\theta\mu(s,\theta)
$$

把动作方向传回策略参数。这是 DDPG、TD3 等连续控制算法的基础。

课程到这里形成完整闭环：

```text
基本概念 -> 贝尔曼方程 -> 最优方程 -> 动态规划算法
        -> 模型未知的 MC/TD -> 函数近似/DQN
        -> 直接优化策略的 PG -> Actor-Critic
```

---

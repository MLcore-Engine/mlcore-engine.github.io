---
title: "强化学习教程：从 Bellman 到 PPO / GRPO"
date: 2026-07-10
weight: 1
description: "强化学习基础、价值函数、TD、Q-learning、Policy Gradient、Actor-Critic、PPO、GAE 与 LLM RLHF/GRPO 的学习路线"
tags: ["Reinforcement Learning", "RLHF", "PPO", "GRPO", "PyTorch"]
---

# 强化学习教程：从 Bellman 到 PPO / GRPO

这份教程的目标不是罗列概念，而是把强化学习拆成一条可以编码验证的路线：

```text
MDP
  -> value function / Bellman equation
  -> dynamic programming / TD / Q-learning
  -> function approximation / DQN
  -> policy gradient
  -> actor-critic / advantage
  -> PPO / GAE
  -> LLM RLHF / GRPO / RLVR
```

我会按“公式 -> 数据结构 -> PyTorch 实现 -> 实验检查点”的方式学习。这样最后看 LLM 后训练代码时，不会只记住 PPO、GRPO 这些名字，而是能看懂 reward、logprob、advantage、mask、KL 和 rollout batch 在系统里怎么流动。

## 1. RL 问题定义

强化学习解决的是 agent 和 environment 的闭环决策问题。

```text
agent observes state s_t
  -> chooses action a_t
  -> environment returns reward r_t and next state s_{t+1}
  -> agent updates policy
```

MDP 可以写成五元组：

\[
\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)
\]

- \(\mathcal{S}\)：状态空间。
- \(\mathcal{A}\)：动作空间。
- \(P(s'|s,a)\)：状态转移概率。
- \(R(s,a,s')\)：奖励函数。
- \(\gamma\)：折扣因子，控制未来奖励的重要性。

回报定义为：

\[
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + ...
\]

学习检查点：

- 能画出 agent-environment loop。
- 能用 `gymnasium` 写一个随机策略跑 `CartPole-v1`。
- 能解释 state、action、reward、done、truncation 的含义。

## 2. 价值函数与 Bellman 方程

价值函数回答的是：从某个状态开始，按策略 \(\pi\) 行动，未来期望回报是多少。

状态价值：

\[
V^\pi(s)=\mathbb{E}_\pi[G_t | S_t=s]
\]

动作价值：

\[
Q^\pi(s,a)=\mathbb{E}_\pi[G_t | S_t=s, A_t=a]
\]

Bellman 期望方程：

\[
V^\pi(s)=\sum_a \pi(a|s)\sum_{s'}P(s'|s,a)[R(s,a,s')+\gamma V^\pi(s')]
\]

Bellman 最优方程：

\[
V^*(s)=\max_a \sum_{s'}P(s'|s,a)[R(s,a,s')+\gamma V^*(s')]
\]

工程理解：

- Bellman 方程把“长期目标”拆成“一步奖励 + 下一状态价值”。
- 动态规划能做，是因为环境转移 \(P\) 已知。
- 真实任务里 \(P\) 通常未知，所以后面要靠采样、TD 和函数近似。

实践检查点：

- 自己写一个 `GridWorld`。
- 实现 value iteration。
- 打印每轮 \(V(s)\)，观察收敛。

## 3. TD 与 Q-learning

TD 的核心是 bootstrapping：不等 episode 完整结束，每走一步就用当前估计更新当前估计。

TD(0)：

\[
V(s_t) \leftarrow V(s_t) + \alpha [r_t + \gamma V(s_{t+1}) - V(s_t)]
\]

括号里的量是 TD error：

\[
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
\]

Q-learning：

\[
Q(s_t,a_t) \leftarrow Q(s_t,a_t) + \alpha [r_t + \gamma \max_a Q(s_{t+1},a) - Q(s_t,a_t)]
\]

关键点：

- Q-learning 是 off-policy：行为策略可以是 \(\epsilon\)-greedy，但目标策略看的是 \(\max_a Q\)。
- \(\epsilon\)-greedy 解决探索和利用的平衡。
- 表格方法适合小状态空间，大状态空间需要神经网络近似。

实践检查点：

- 在 GridWorld 上实现 `q_learning_gridworld.py`。
- 对比不同 learning rate、epsilon、epsilon decay。
- 在 `FrozenLake-v1` 上观察成功率变化。

## 4. DQN：用神经网络近似 Q 函数

DQN 把表格 \(Q(s,a)\) 换成神经网络：

\[
Q_\theta(s,a)
\]

训练目标来自 TD target：

\[
y = r + \gamma \max_{a'} Q_{\theta^-}(s',a')
\]

\[
\mathcal{L}(\theta) = (Q_\theta(s,a)-y)^2
\]

DQN 需要两个稳定性设计：

- Replay Buffer：打破样本时间相关性。
- Target Network：用滞后的 \(\theta^-\) 计算 target，避免目标一直移动。

代码结构：

```text
QNetwork
ReplayBuffer
epsilon-greedy action selection
collect transition
sample minibatch
compute TD target
update online network
periodically update target network
```

实践检查点：

- 用 PyTorch 从空文件写出 DQN。
- 在 `CartPole-v1` 上达到稳定高 reward。
- 加 Double DQN：online net 选动作，target net 估值。

## 5. Policy Gradient：直接优化策略

值函数方法先学 \(Q\)，再从 \(Q\) 推动作。Policy Gradient 直接学习策略：

\[
\pi_\theta(a|s)
\]

目标是最大化期望回报：

\[
J(\theta)=\mathbb{E}_{\tau \sim \pi_\theta}[G(\tau)]
\]

REINFORCE 梯度形式：

\[
\nabla_\theta J(\theta)
= \mathbb{E}[\nabla_\theta \log \pi_\theta(a_t|s_t)G_t]
\]

对应 loss 可以写成：

\[
\mathcal{L}_{pg} = -\log \pi_\theta(a_t|s_t)G_t
\]

直觉：

- 如果一个动作后续回报高，就提高它的概率。
- 如果回报低，就降低它的概率。
- 直接用 \(G_t\) 方差很大，所以需要 baseline / advantage。

实践检查点：

- 写一个 REINFORCE 版 `CartPole`。
- 观察训练不稳定现象。
- 加 reward normalization，看曲线是否更稳。

## 6. Actor-Critic 与 Advantage

Actor-Critic 把策略和值函数拆开：

- Actor：输出 \(\pi_\theta(a|s)\)。
- Critic：估计 \(V_\phi(s)\)。

Advantage 衡量动作比平均水平好多少：

\[
A(s,a)=Q(s,a)-V(s)
\]

在实现里常用：

\[
A_t = R_t - V(s_t)
\]

loss 通常包括三项：

```text
policy_loss = -log_prob(action) * advantage
value_loss = mse(value, return)
entropy_loss = -entropy_bonus
total_loss = policy_loss + c1 * value_loss + c2 * entropy_loss
```

工程理解：

- Actor 负责“往哪里更新策略”。
- Critic 负责“降低梯度估计方差”。
- entropy 防止策略过早变成确定性。

实践检查点：

- 写一个共享 backbone 的 `ActorCritic`。
- 跑通 A2C。
- 比较 REINFORCE 和 A2C 的稳定性。

## 7. PPO 与 GAE

PPO 要解决的问题：on-policy 数据很贵，但策略更新太大又容易崩。

新旧策略比率：

\[
r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}
\]

PPO clipped objective：

\[
L^{CLIP}(\theta)=
\mathbb{E}_t[
\min(r_t(\theta)A_t,\ clip(r_t(\theta),1-\epsilon,1+\epsilon)A_t)
]
\]

直觉：

- \(A_t > 0\)：这个动作好，可以提高概率，但最多提高到 \(1+\epsilon\) 附近。
- \(A_t < 0\)：这个动作差，可以降低概率，但最多降低到 \(1-\epsilon\) 附近。
- clip 用一阶优化近似控制策略更新幅度。

GAE 用 TD error 的指数加权和估计 advantage：

\[
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
\]

\[
A_t^{GAE} = \sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l}
\]

实现时从后往前递推：

```python
gae = 0
for t in reversed(range(T)):
    delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
    gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
    advantages[t] = gae
```

实践检查点：

- 实现 `RolloutBuffer`。
- 保存 `state/action/reward/done/log_prob/value`。
- rollout 后计算 return 和 GAE。
- 用多 epoch/minibatch 更新 actor-critic。
- 在 `CartPole` 或 `LunarLander` 上跑通。

## 8. 连接到 LLM RLHF / GRPO

LLM 后训练可以看成一个特殊 RL 问题：

```text
state: prompt + already generated tokens
action: next token
trajectory: full response
reward: reward model / rule verifier / human preference / tool result
policy: language model
```

和经典 Gym 环境不同，LLM RL 的难点在系统数据流：

- rollout 要保存 response tokens。
- 每个 token 要有 old logprob。
- prompt tokens 和 response tokens 要用 mask 区分。
- reward 往往是 sequence-level，再广播或变换成 token-level advantage。
- reference model 或 KL penalty 用来限制策略偏移。

GRPO 可以理解为 PPO/RLHF 系列里的轻量路线：对同一个 prompt 采样多条回复，用组内相对奖励构造 advantage，不训练 critic。

\[
A_i=\frac{r_i-mean(r)}{std(r)+\epsilon}
\]

它适合 LLM 的原因：

- 不需要额外 value model。
- 同 prompt 多样本天然适合组内比较。
- 对数学题、代码题、规则可验证任务可以接 RLVR reward。

学习 LLM RLHF 时我重点看四个对象：

1. `rollout`: prompt 如何生成 response。
2. `logprob`: old/new/reference logprob 如何对齐到 token。
3. `mask`: 哪些 token 参与 loss。
4. `advantage`: reward 如何变成 policy update 的方向。

## 12 周路线

<div class="learning-path">
  <div><strong>第 1-3 周：RL 基础</strong><span>MDP、Bellman、value iteration、TD、Q-learning、GridWorld。</span></div>
  <div><strong>第 4-5 周：DQN</strong><span>Replay Buffer、Target Network、Double DQN、CartPole 实验。</span></div>
  <div><strong>第 6-7 周：Policy Gradient</strong><span>REINFORCE、baseline、Actor-Critic、A2C。</span></div>
  <div><strong>第 8-10 周：PPO</strong><span>ratio、clip objective、GAE、RolloutBuffer、PyTorch 自实现。</span></div>
  <div><strong>第 11-12 周：LLM RLHF</strong><span>把 PPO/GRPO 映射到 token logprob、mask、reward、KL 和 rollout batch。</span></div>
</div>

## 最终检查标准

我希望这条路线最后能达到四个标准：

1. 不看教程能写出 tabular Q-learning。
2. 能解释 DQN 为什么需要 replay buffer 和 target network。
3. 能手写 PPO 的 rollout buffer、GAE 和 clipped loss。
4. 读 LLM RLHF/GRPO 代码时，能说清楚每个 tensor 的 shape、mask 语义和 loss 生效范围。

<div class="tech-row tech-row-block">
  <span>MDP</span><span>Bellman</span><span>TD</span><span>Q-learning</span><span>DQN</span><span>Policy Gradient</span><span>Actor-Critic</span><span>PPO</span><span>GAE</span><span>GRPO</span><span>RLHF</span><span>PyTorch</span>
</div>

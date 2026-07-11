---
title: "PPO Policy Loss 详解"
description: "PPO clipped policy objective 与代码级对应"
weight: 40
type: "deep-dive"
stage: 6
status: "writing"
source_paths:
  - "/Users/jyxc-dz-0100664/Documents/myproject/minimind/docs/ppo_policy_loss_explained.md"
---
本文以这段 PPO policy loss 为核心，串联起四个关键概念：
- PPO clipped surrogate loss
- advantage
- `approx_kl`
- `kl_ref_penalty`

后面还会补一段 GAE 计算，把 `advantages` 怎么从 reward 和 value 推导出来讲清楚。

```python
policy_loss = (
    (
        torch.max(
            -advantages[inds] * ratio,
            -advantages[inds] * torch.clamp(
                ratio,
                1.0 - args.clip_epsilon,
                1.0 + args.clip_epsilon
            )
        )
        * resp_policy_mask[inds]
    ).sum() / resp_policy_mask[inds].sum().clamp(min=1)
    + args.kl_coef * kl_ref_penalty
)
```

## 一、最外层结构

```python
policy_loss = (
    policy_gradient_loss
    + args.kl_coef * kl_ref_penalty
)
```

整体 loss 由两部分组成：

```text
policy_gradient_loss:
    PPO 的策略优化损失，鼓励模型提高好 token 的概率，降低坏 token 的概率。

args.kl_coef * kl_ref_penalty:
    KL 惩罚项，限制当前 policy 不要偏离 reference model 太远。
```

在 RLHF 里，reference model 通常是 SFT 模型。KL penalty 的作用是防止模型为了最大化 reward 过度漂移，导致输出退化、胡说或 reward hacking。

## 二、inds 是什么

```python
advantages[inds]
resp_policy_mask[inds]
```

这里的 `inds` 通常表示当前 mini-batch 的索引。

比如：

```python
advantages.shape = [batch_size, response_len]
ratio.shape = [batch_size, response_len]
resp_policy_mask.shape = [batch_size, response_len]
```

如果：

```python
inds = [0, 3, 7, 8]
```

那么：

```python
advantages[inds]
```

就是从完整 batch 中取出这几个样本，得到当前 mini-batch 的 advantages。

这是一种 PyTorch 高级索引用法。

## 三、ratio 是什么

`ratio` 通常是：

```python
ratio = torch.exp(new_logprobs - old_logprobs)
```

也就是：

```text
ratio = π_new(a|s) / π_old(a|s)
```

含义是：

```text
当前新策略生成某个 token 的概率
除以
旧策略生成同一个 token 的概率
```

如果：

```text
ratio > 1:
    新模型比旧模型更倾向于输出这个 token

ratio < 1:
    新模型比旧模型更不倾向于输出这个 token

ratio = 1:
    新旧策略对这个 token 的概率一样
```

PPO 的核心就是不要让 ratio 偏离 1 太远。

## 四、advantages[inds] 是什么

advantage 表示某个 token / action 比平均水平好多少。

简单理解：

```text
advantage > 0:
    这个 token/action 比预期好，应该提高它的概率

advantage < 0:
    这个 token/action 比预期差，应该降低它的概率

advantage = reward - baseline
```

在 LLM RLHF 里，可以理解成：

```text
这个 response 或 token 对最终 reward 的贡献，比预期更好还是更差。
```

## 五、为什么有负号 -advantages[inds]

代码里是：

```python
-advantages[inds] * ratio
```

因为 PyTorch 优化器默认做的是：

```text
最小化 loss
```

但策略梯度原本的目标是：

```text
最大化 advantage * ratio
```

所以要取负号，把最大化目标变成最小化 loss：

```text
maximize:
    advantage * ratio

等价于 minimize:
    -advantage * ratio
```

所以：

```python
-advantages * ratio
```

就是 PPO policy gradient loss 的一部分。

## 六、torch.clamp 的作用

```python
torch.clamp(
    ratio,
    1.0 - args.clip_epsilon,
    1.0 + args.clip_epsilon
)
```

表示把 ratio 限制在一个范围内。

假设：

```python
args.clip_epsilon = 0.2
```

那么：

```text
ratio 会被限制在 [0.8, 1.2]
```

例子：

```text
ratio = 1.5  -> clamp 后变成 1.2
ratio = 0.6  -> clamp 后变成 0.8
ratio = 1.1  -> 保持 1.1
```

PPO 的意思是：

```text
新策略相比旧策略，不要更新得太猛。
```

如果某个 token 的概率被提高太多，clip 会限制它；如果某个 token 的概率被降低太多，clip 也会限制它。

这让训练更稳定。

## 七、torch.max 在这里的作用

核心代码是：

```python
torch.max(
    -advantages[inds] * ratio,
    -advantages[inds] * torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon)
)
```

这是 PPO clipped objective 的 loss 形式。

经典 PPO objective 是：

```text
maximize min(
    advantage * ratio,
    advantage * clipped_ratio
)
```

因为代码是在 minimize loss，所以变成：

```text
minimize max(
    -advantage * ratio,
    -advantage * clipped_ratio
)
```

所以这里用的是 `torch.max`，而不是 `torch.min`。

这是很多人容易困惑的点：

```text
原始 PPO 目标是 maximize，所以用 min。
变成 loss 之后是 minimize，所以用 max。
```

## 八、分情况理解 torch.max

### 情况 1：advantage > 0

说明这个 token 是好的，模型应该增加它的概率。

目标是提高 ratio。

但是 PPO 不希望 ratio 太大，比如超过 1.2。

假设：

```python
advantage = 2
ratio = 1.5
clipped_ratio = 1.2
```

那么：

```text
-advantage * ratio = -2 * 1.5 = -3.0
-advantage * clipped_ratio = -2 * 1.2 = -2.4

torch.max(-3.0, -2.4) = -2.4
```

因为 loss 越小越好，如果不用 max，模型会喜欢 -3.0，也就是继续把 ratio 拉得更大。

但 max 选了 -2.4，相当于阻止模型从 ratio > 1.2 中继续获益。

### 情况 2：advantage < 0

说明这个 token 是坏的，模型应该降低它的概率。

目标是降低 ratio。

但是 PPO 不希望 ratio 太小，比如低于 0.8。

假设：

```python
advantage = -2
ratio = 0.5
clipped_ratio = 0.8
```

那么：

```text
-advantage * ratio = 2 * 0.5 = 1.0
-advantage * clipped_ratio = 2 * 0.8 = 1.6

torch.max(1.0, 1.6) = 1.6
```

这样会惩罚过度降低概率的行为。

总结：

```text
advantage > 0:
    想增大 token 概率，但最多增到 1 + clip_epsilon

advantage < 0:
    想降低 token 概率，但最多降到 1 - clip_epsilon
```

## 九、resp_policy_mask[inds] 是什么

这段：

```python
* resp_policy_mask[inds]
```

是对 response token 做 mask。

在 LLM 训练里，一个 batch 里通常有：

```text
prompt tokens
response tokens
padding tokens
```

但 policy loss 一般只应该算 response 部分，不应该算 prompt 和 padding。

比如：

```text
tokens:
    [prompt, prompt, response, response, response, pad, pad]

resp_policy_mask:
    [0,      0,      1,        1,        1,        0,   0]
```

乘上 mask 后：

```text
loss 只保留 response token 上的值。
```

这就是：

```python
* resp_policy_mask[inds]
```

的作用。

## 十、.sum() 的作用

这段：

```python
(
    loss_per_token * resp_policy_mask[inds]
).sum()
```

表示把所有有效 response token 的 loss 加起来。

注意，经过 mask 以后，prompt 和 padding 的位置都变成 0，所以 sum 只统计有效 response token。

## 十一、为什么除以 mask 的 sum

代码：

```python
.sum() / resp_policy_mask[inds].sum().clamp(min=1)
```

这里是在求平均 loss。

```python
resp_policy_mask[inds].sum()
```

表示当前 mini-batch 里有效 response token 的数量。

比如：

```python
resp_policy_mask =
[
    [0, 0, 1, 1, 1, 0],
    [0, 0, 1, 1, 0, 0]
]
```

```text
sum = 5
```

那么 loss 就是：

```text
有效 response token 的总 loss / 有效 response token 数量
```

这样不同长度的 response 可以公平比较。

否则长 response 因为 token 多，loss 总和更大，会影响训练尺度。

## 十二、clamp(min=1) 的作用

```python
resp_policy_mask[inds].sum().clamp(min=1)
```

这是为了避免除以 0。

如果某个 batch 里意外没有有效 response token：

```python
resp_policy_mask[inds].sum() = 0
```

那么直接除以 0 会得到 NaN。

`clamp(min=1)` 会把最小值限制为 1：

```text
0 -> 1
5 -> 5
100 -> 100
```

所以这是一种安全保护。

## 十三、args.kl_coef * kl_ref_penalty

这部分是：

```python
args.kl_coef * kl_ref_penalty
```

含义：

```text
kl_ref_penalty:
    当前 policy 和 reference model 之间的 KL 惩罚

args.kl_coef:
    KL 惩罚的权重系数
```

常见形式：

```python
kl = new_logprobs - ref_logprobs
```

或者某种 KL 近似。

如果当前模型偏离 reference model 太多，`kl_ref_penalty` 会变大，loss 也会变大。

这样优化器会被迫控制模型不要漂移太远。

## 十四、从张量形状理解

假设：

```python
batch_size = 4
response_len = 6
```

那么：

```python
advantages.shape = [4, 6]
ratio.shape = [4, 6]
resp_policy_mask.shape = [4, 6]
```

如果：

```python
inds = [0, 2]
```

那么：

```python
advantages[inds].shape = [2, 6]
resp_policy_mask[inds].shape = [2, 6]
ratio.shape 也应该对应 [2, 6]，或者本身已经是 mini-batch 的 [2, 6]
```

`torch.max(...)` 输出：

```python
[2, 6]
```

乘 mask 后仍然是：

```python
[2, 6]
```

sum 后变成一个标量：

```text
scalar
```

除以有效 token 数后还是：

```text
scalar
```

加上 KL penalty 后得到最终：

```python
policy_loss: scalar tensor
```

## 十五、语法点总结

### 1. torch.max(a, b)

逐元素取最大值。

不是整体最大值，而是 element-wise max。

例如：

```python
a = [1, 5, 2]
b = [3, 4, 2]

torch.max(a, b) = [3, 5, 2]
```

### 2. torch.clamp(x, min, max)

把 x 限制在区间 `[min, max]`。

例如：

```python
x = [0.5, 1.0, 1.5]
torch.clamp(x, 0.8, 1.2)
```

结果：

```python
[0.8, 1.0, 1.2]
```

### 3. tensor[inds]

PyTorch 索引操作，选取指定样本。

### 4. * mask

逐元素相乘，用于屏蔽无效位置。

### 5. .sum()

求和，把 token 级 loss 聚合成一个总 loss。

### 6. .clamp(min=1)

防止分母为 0。

### 7. 括号包裹多行表达式

Python 里：

```python
policy_loss = (
    ...
)
```

表示可以把一个长表达式拆成多行，不需要反斜杠。

## 十六、更容易读的等价写法

等价写法：

```python
adv = advantages[inds]
mask = resp_policy_mask[inds]

clipped_ratio = torch.clamp(
    ratio,
    1.0 - args.clip_epsilon,
    1.0 + args.clip_epsilon
)

loss_unclipped = -adv * ratio
loss_clipped = -adv * clipped_ratio

loss_per_token = torch.max(
    loss_unclipped,
    loss_clipped
)

masked_loss = loss_per_token * mask

policy_gradient_loss = masked_loss.sum() / mask.sum().clamp(min=1)

policy_loss = policy_gradient_loss + args.kl_coef * kl_ref_penalty
```

这样看会更清楚。

## 十七、直观一句话总结

这段代码的意思是：

```text
在 response token 上计算 PPO clipped policy loss，对有效 token 求平均，同时加上 KL 惩罚，防止当前 LLM policy 偏离 reference model 太远。
```

其中：

```text
ratio 控制新旧策略变化幅度；
advantages 决定哪些 token 应该被鼓励或惩罚；
torch.clamp 限制更新幅度；
torch.max 实现 PPO 的 clipped loss；
resp_policy_mask 只让 response token 参与训练；
kl_ref_penalty 防止模型训飞。
```

## 十八、advantage：相对好坏，而不是绝对分数

`advantage` 可以理解成一句话：

```text
这个 token 的选择，比 critic 原本预期的好多少。
```

或者更直白一点：

```text
advantage 是 actor 更新方向的信号。
```

它不是 reward 本身，也不是 critic 本身，而是：

```text
实际结果 - critic 预期
```

---

比如模型在某个状态下要生成下一个 token：

```text
prompt: 解释一下 PPO
已经生成: PPO 是一种
下一个 token: 强化
```

这个时候：

```text
state s_t = prompt + 已经生成的内容
action a_t = token "强化"
```

critic 会先预测：

```text
V(s_t) = 0.6
```

意思是：

```text
从现在这个上下文继续生成，最终大概能拿 0.6 分
```

然后模型真的继续生成完整回答，reward model 最后打分：

```text
R = 1.8
```

说明实际表现比 critic 预计好：

```text
advantage = R - V(s_t)
          = 1.8 - 0.6
          = 1.2
```

这时：

```text
advantage > 0
```

意思是：

```text
刚才在这个状态下选出的 token 以及后续轨迹，比预期好，应该鼓励。
```

PPO 就会提高这些 token 的概率。

---

反过来，如果：

```text
V(s_t) = 1.5
R = 0.2
```

说明 critic 本来觉得这个状态后面应该能拿 1.5 分，但最终只拿了 0.2 分。

```text
advantage = R - V(s_t)
          = -1.3
```

这时：

```text
advantage < 0
```

意思是：

```text
这个 token 以及后续生成结果，比预期差，应该抑制。
```

PPO 就会降低这些 token 的概率。

---

所以 `advantage` 的核心作用是给 actor 一个相对判断：

```text
不是问：这条回答 reward 高不高
而是问：这条回答是否比当前状态下的平均预期更好
```

这点很重要。

比如两个样本：

```text
样本 A reward = 1.0
样本 B reward = 1.0
```

它们 reward 一样，但 advantage 可能不同。

如果样本 A 的 critic 预期是：

```text
V_A = 0.2
```

那么：

```text
A_A = 1.0 - 0.2 = 0.8
```

说明比预期好很多，应该鼓励。

如果样本 B 的 critic 预期是：

```text
V_B = 1.5
```

那么：

```text
A_B = 1.0 - 1.5 = -0.5
```

说明虽然 reward 是 1.0，但低于预期，反而不应该鼓励。

这就是 advantage 相比 reward 的意义：**它衡量的是相对好坏，而不是绝对分数。**

---

在 PPO loss 里，advantage 决定方向：

```text
A_t > 0:
    提高当前 token 的概率

A_t < 0:
    降低当前 token 的概率

A_t ≈ 0:
    这个 token 表现和预期差不多，少更新或不更新
```

对应代码：

```python
policy_loss = torch.max(
    -advantages * ratio,
    -advantages * clipped_ratio
)
```

这里 `advantages` 的正负决定 actor 是被鼓励还是被压制。

---

为什么不用 reward 直接更新？

因为 reward 只有绝对分数，不知道“当前状态下这个分数算不算好”。

比如：

```text
reward = 0.8
```

这到底好不好？

不一定。

对于一个很难的问题：

```text
critic 预期 = -0.5
reward = 0.8
advantage = 1.3
```

这很好，应该鼓励。

对于一个很简单的问题：

```text
critic 预期 = 1.5
reward = 0.8
advantage = -0.7
```

这反而差，应该降低概率。

所以 advantage 的意义就是：

```text
把 reward 转换成“相对于当前状态难度和预期的训练信号”。
```

---

在这个项目里，最终 reward 只放到最后一个 token：

```text
token_rewards = [0, 0, 0, R]
```

然后 GAE 从后往前算出：

```text
advantages = [A0, A1, A2, A3]
```

这些 advantage 表示：

```text
A0: 第一个 response token 的选择，比预期好/差多少
A1: 第二个 response token 的选择，比预期好/差多少
A2: 第三个 response token 的选择，比预期好/差多少
A3: 最后一个 response token 的选择，比预期好/差多少
```

所以 reward 是整句话的分数，而 advantage 是分配到每个 token 上的相对训练信号。

---

一句话总结：

```text
critic 负责给预期；
reward 负责给实际结果；
advantage = 实际结果相对预期的差值；
PPO 用 advantage 决定每个 token 概率应该升还是降。
```

## 十九、kl_ref_penalty：actor 和 ref_model 的 KL 惩罚

对，这个 `kl_ref_penalty` 就是在用 `ref_model` 约束当前 actor，防止 PPO 训练后模型偏离原始 SFT 模型太远。

代码：

```python
kl_ref_penalty = (
    (
        torch.exp(ref_resp_logp[inds] - mb_resp_logp)
        - (ref_resp_logp[inds] - mb_resp_logp)
        - 1.0
    )
    * resp_policy_mask[inds]
).sum() / resp_policy_mask[inds].sum().clamp(min=1)
```

比较的是：

```text
当前 actor πθ
vs
冻结的 ref_model πref
```

### 1. `ref_model` 是什么

在这个项目里，`ref_model` 初始化自 PPO 开始前的 SFT 权重：

```python
actor_model, tokenizer = init_model(lm_config, base_weight, device=args.device)
ref_model, _ = init_model(lm_config, base_weight, device=args.device)
ref_model = ref_model.eval().requires_grad_(False)
```

也就是说：

```text
actor_model:
    要训练，会随着 PPO 更新

ref_model:
    固定不训练，作为原始 SFT 模型的参考
```

所以 ref_model 是一个“锚点”。

### 2. 为什么要和 ref_model 算 KL

PPO 根据 reward 更新 actor，如果没有约束，actor 可能为了拿高 reward 偏离原始语言模型太远。

比如出现：

```text
重复输出
格式异常
为了 reward model 分数堆关键词
语言能力下降
回答变得奇怪
```

所以加一个 ref KL：

```text
让 actor 变好，但不要离 SFT 模型太远
```

这个 penalty 会加到 policy loss 里：

```python
policy_loss = ppo_clip_loss + args.kl_coef * kl_ref_penalty
```

### 3. 里面两个 logp 分别是什么

```python
ref_resp_logp[inds]
```

是 ref_model 对同一批 response token 的 log 概率：

```text
log πref(a_t | s_t)
```

ref_model 不训练，固定。

```python
mb_resp_logp
```

是当前 actor 对同一批 response token 的 log 概率：

```text
log πθ(a_t | s_t)
```

actor 是正在训练的。

所以：

```python
ref_resp_logp[inds] - mb_resp_logp
```

就是：

```text
log πref(a_t | s_t) - log πθ(a_t | s_t)
= log(πref / πθ)
```

### 4. 为什么是这个形式

设：

```text
x = ref_resp_logp - mb_resp_logp
```

那么代码核心是：

```python
torch.exp(x) - x - 1.0
```

也就是：

```text
exp(x) - x - 1
```

由于：

```text
x = log(πref / πθ)
```

所以：

```text
exp(x) = πref / πθ
```

这个形式是 KL 的一种稳定估计，常见写法叫 k3 estimator：

```text
KL penalty = exp(logπref - logπactor)
             - (logπref - logπactor)
             - 1
```

它有一个特点：

```text
永远 >= 0
```

如果 actor 和 ref 对这个 token 的概率一样：

```text
πθ = πref
x = 0
exp(0) - 0 - 1 = 0
```

如果 actor 偏离 ref：

```text
x != 0
penalty > 0
```

### 5. mask 和平均

```python
* resp_policy_mask[inds]
```

只算有效 response token，padding 不算。

```python
.sum() / resp_policy_mask[inds].sum().clamp(min=1)
```

对有效 token 求平均。

所以最终：

```text
kl_ref_penalty 是一个标量
```

表示当前 mini-batch 上：

```text
actor 相对 ref_model 的平均 token 级 KL 惩罚
```

### 6. 它和 `approx_kl` 的区别

你可以这样记：

```text
approx_kl:
    π_new vs π_old
    当前 actor 和 rollout 时 actor 的距离
    用于 PPO early stop
    不直接作为长期锚点

kl_ref_penalty:
    π_new vs π_ref
    当前 actor 和冻结 SFT 模型的距离
    加进 policy_loss
    防止模型长期训偏
```

对应：

```text
old actor:
    rollout 时的 actor 快照，不是独立模型，是 old_resp_logp 缓存

ref_model:
    PPO 开始前冻结的 SFT 模型，是独立模型
```

## 二十、approx_kl：新旧策略距离的近似监控

好，这一行是 PPO 里用来监控 **当前 actor 和 rollout 时旧 actor 差了多远** 的 KL 近似值。

代码：

```python
approx_kl = (
    0.5 * (log_ratio ** 2) * resp_policy_mask[inds]
).sum() / resp_policy_mask[inds].sum().clamp(min=1)
```

它不是 `actor` 和 `ref_model` 的 KL，而是：

```text
当前 actor π_new 和 rollout 时 actor π_old 的 KL 近似
```

主要用于 early stop：

```python
if approx_kl_val > args.early_stop_kl:
    stop_ppo = True
```

### 1. `log_ratio` 是什么

前面代码：

```python
log_ratio = mb_resp_logp - old_resp_logp[inds]
ratio = torch.exp(log_ratio)
```

其中：

```text
mb_resp_logp      = log π_new(a_t | s_t)
old_resp_logp     = log π_old(a_t | s_t)
```

所以：

```text
log_ratio = log π_new(a_t | s_t) - log π_old(a_t | s_t)
          = log(π_new / π_old)
```

shape：

```text
log_ratio.shape = [mini_batch_size, response_len]
```

每个位置对应一个 response token。

### 2. `log_ratio ** 2` 是什么

```python
log_ratio ** 2
```

表示新旧策略 log 概率差的平方。

如果新旧策略完全一样：

```text
π_new = π_old
log_ratio = log(1) = 0
log_ratio ** 2 = 0
```

如果新策略变化很大：

```text
π_new / π_old 偏离 1
log_ratio 绝对值变大
log_ratio ** 2 变大
```

所以它可以衡量新旧策略在 sampled token 上的距离。

### 3. 为什么乘 `0.5`？

这来自 KL 的二阶近似。

当两个策略很接近时：

```text
KL(π_old || π_new) ≈ 0.5 * (log π_new - log π_old)^2
```

所以：

```python
0.5 * (log_ratio ** 2)
```

就是一个简单的近似 KL 估计。

它的优点是：

```text
永远非负
计算简单
可以监控更新幅度
```

### 4. `resp_policy_mask[inds]`

```python
* resp_policy_mask[inds]
```

只保留有效 response token，屏蔽 padding。

比如：

```text
log_ratio:         [0.1, -0.2, 0.3, 0.0, 0.0]
mask:              [1,   1,    1,   0,   0]
有效计算:          [0.1, -0.2, 0.3]
```

padding 不参与 KL 统计。

### 5. `.sum() / mask.sum()`

```python
.sum() / resp_policy_mask[inds].sum().clamp(min=1)
```

对所有有效 token 求平均。

所以：

```text
approx_kl 是当前 mini-batch 的平均 token 级 KL 近似
```

shape 是标量：

```text
approx_kl.shape = []
```

### 6. 一个具体例子

假设 mini-batch 里只有一条 response，有 3 个有效 token：

```text
old_resp_logp = [-2.0, -1.0, -3.0]
mb_resp_logp  = [-1.8, -1.3, -2.9]
```

那么：

```text
log_ratio = mb_resp_logp - old_resp_logp
          = [0.2, -0.3, 0.1]
```

平方：

```text
log_ratio ** 2 = [0.04, 0.09, 0.01]
```

乘 0.5：

```text
0.5 * log_ratio ** 2 = [0.02, 0.045, 0.005]
```

平均：

```text
approx_kl = (0.02 + 0.045 + 0.005) / 3
          = 0.0233
```

这个值比较小，说明新 actor 相比 rollout 时的旧 actor 没有偏移太多。

### 7. 它和 PPO clip 的关系

PPO 有两层防止模型更新过大的机制：

```text
1. clip ratio:
   在 loss 里限制每个 token 的概率比例变化

2. approx_kl early stop:
   从整体上监控新旧策略距离，太大就停止当前 batch 的 PPO 更新
```

对应代码：

```python
ratio = torch.exp(log_ratio)

policy_loss = max(
    -A * ratio,
    -A * clamp(ratio, 1-eps, 1+eps)
)
```

和：

```python
if approx_kl_val > args.early_stop_kl:
    stop_ppo = True
```

clip 是局部约束，KL 是整体监控。

### 8. 它和 `kl_ref_penalty` 不一样

这个项目里有两个 KL 概念。

第一个是这里的：

```python
approx_kl = 0.5 * log_ratio ** 2
```

它比较的是：

```text
π_new vs π_old
```

用途：

```text
防止一次 PPO update 离 rollout 策略太远
```

第二个是后面的：

```python
kl_ref_penalty = exp(ref_logp - actor_logp) - (ref_logp - actor_logp) - 1
```

它比较的是：

```text
π_new vs π_ref
```

用途：

```text
防止 actor 长期偏离 SFT/reference model
```

所以：

```text
approx_kl:
    PPO 内部新旧策略距离，主要用于 early stop

kl_ref_penalty:
    actor 和 ref/SFT 的距离，真正加进 policy_loss
```

### 9. 为什么 PPO 需要 KL？

因为 policy gradient 如果不受限制，可能一次把模型改太多。

在 LLM 里表现为：

```text
输出风格突然崩
语言能力下降
重复变多
为了 reward 学会奇怪模式
训练不稳定
```

所以 PPO 的核心思想不是“只要 reward 高就猛更新”，而是：

```text
在新策略不要离旧策略太远的前提下，提高 reward。
```

这个“不要离旧策略太远”，就可以用 KL 衡量。

### 10. 一个完整小例子

下面用一个非常小的例子，从 `mb_resp_logp`、`old_resp_logp` 开始算到 `approx_kl`。

假设：

```text
mini_batch_size = 2
response_len = 4
```

也就是：

```text
mb_resp_logp.shape = [2, 4]
old_resp_logp[inds].shape = [2, 4]
resp_policy_mask[inds].shape = [2, 4]
```

假设 rollout 时保存的旧 logprob 是：

```text
old_resp_logp[inds] =
[
  [-2.00, -1.50, -3.00,  0.00],
  [-1.00, -2.00, -2.50, -4.00]
]
```

当前 actor 重新算出来的新 logprob 是：

```text
mb_resp_logp =
[
  [-1.80, -1.70, -2.70,  0.00],
  [-1.10, -1.60, -2.80, -3.50]
]
```

mask 是：

```text
resp_policy_mask[inds] =
[
  [1, 1, 1, 0],
  [1, 1, 1, 1]
]
```

意思是：

```text
第 1 条样本只有 3 个有效 response token，第 4 个是 padding
第 2 条样本有 4 个有效 response token
```

#### 第一步：计算 log_ratio

```python
log_ratio = mb_resp_logp - old_resp_logp[inds]
```

逐元素相减：

```text
log_ratio =
[
  [-1.80 - (-2.00),  -1.70 - (-1.50),  -2.70 - (-3.00),  0.00 - 0.00],
  [-1.10 - (-1.00),  -1.60 - (-2.00),  -2.80 - (-2.50), -3.50 - (-4.00)]
]
```

得到：

```text
log_ratio =
[
  [ 0.20, -0.20,  0.30, 0.00],
  [-0.10,  0.40, -0.30, 0.50]
]
```

含义：

```text
log_ratio = log π_new - log π_old = log(π_new / π_old)
```

如果：

```text
log_ratio > 0
```

说明新 actor 提高了这个 token 的概率。

如果：

```text
log_ratio < 0
```

说明新 actor 降低了这个 token 的概率。

#### 第二步：平方

```python
log_ratio ** 2
```

平方：

```text
log_ratio ** 2 =
[
  [0.04, 0.04, 0.09, 0.00],
  [0.01, 0.16, 0.09, 0.25]
]
```

#### 第三步：乘 0.5

```python
0.5 * (log_ratio ** 2)
```

得到：

```text
0.5 * log_ratio ** 2 =
[
  [0.020, 0.020, 0.045, 0.000],
  [0.005, 0.080, 0.045, 0.125]
]
```

这个就是每个 token 上的新旧策略 KL 近似值。

#### 第四步：乘 mask

```python
0.5 * (log_ratio ** 2) * resp_policy_mask[inds]
```

```text
masked_kl =
[
  [0.020, 0.020, 0.045, 0.000 * 0],
  [0.005, 0.080, 0.045, 0.125]
]
```

得到：

```text
masked_kl =
[
  [0.020, 0.020, 0.045, 0.000],
  [0.005, 0.080, 0.045, 0.125]
]
```

第一条样本的第 4 个位置是 padding，所以不计入。

#### 第五步：求和

```python
masked_kl.sum()
```

```text
sum = 0.020 + 0.020 + 0.045
    + 0.005 + 0.080 + 0.045 + 0.125
    = 0.340
```

#### 第六步：有效 token 数

```python
resp_policy_mask[inds].sum()
```

```text
mask =
[
  [1, 1, 1, 0],
  [1, 1, 1, 1]
]
```

所以：

```text
有效 token 数 = 7
```

#### 第七步：平均

```python
approx_kl = masked_kl.sum() / mask.sum().clamp(min=1)
```

```text
approx_kl = 0.340 / 7
          ≈ 0.04857
```

所以最终：

```text
approx_kl ≈ 0.0486
```

它是一个标量。

#### 完整流程汇总

```text
old_resp_logp =
[
  [-2.00, -1.50, -3.00,  0.00],
  [-1.00, -2.00, -2.50, -4.00]
]

mb_resp_logp =
[
  [-1.80, -1.70, -2.70,  0.00],
  [-1.10, -1.60, -2.80, -3.50]
]

log_ratio = mb - old =
[
  [ 0.20, -0.20,  0.30, 0.00],
  [-0.10,  0.40, -0.30, 0.50]
]

0.5 * log_ratio^2 =
[
  [0.020, 0.020, 0.045, 0.000],
  [0.005, 0.080, 0.045, 0.125]
]

mask =
[
  [1, 1, 1, 0],
  [1, 1, 1, 1]
]

approx_kl = 0.340 / 7 = 0.0486
```

这个值表示：

```text
当前 actor 和 rollout 时旧 actor 在这 7 个有效 response token 上，平均偏移程度大约是 0.0486。
```

如果它超过阈值：

```python
args.early_stop_kl
```

比如默认：

```text
early_stop_kl = 0.25
```

代码就会认为：

```text
这轮 PPO 更新已经让 actor 离 rollout 策略太远了
```

然后停止当前 batch 的后续 PPO 更新。

## 二十一、GAE 小例子：从 token_rewards 到 advantages

可以。我们用一个完整的小例子，从 `gen_out`、`values_seq`、`old_resp_values`、`token_rewards` 一直走到 `delta` 和 `advantages`。

假设：

```text
B = 1
prompt 长度 P = 3
response 最大长度 R = 4
gamma = 1.0
lambda = 0.95
```

完整序列：

```text
gen_out = [p0, p1, p2, y0, y1, y2, pad]
```

其中：

```text
prompt   = [p0, p1, p2]
response = [y0, y1, y2, pad]
```

所以：

```text
S = P + R = 7
```

### 1. critic 先对整条序列输出 value

代码：

```python
values_seq = critic_for_rollout(input_ids=gen_out, attention_mask=full_mask)
```

假设 critic 输出：

```text
values_seq =
位置:       0    1    2    3    4    5    6
token:      p0   p1   p2   y0   y1   y2   pad
value:     0.1  0.2  0.3  0.5  0.7  0.9  0.0
```

shape：

```text
values_seq.shape = [1, 7]
```

每个 value 表示：

```text
V(s_t) = 当前状态未来预计能拿多少 reward
```

### 2. 用 `logp_pos` 取出 response 对应的 value

前面代码会构造：

```python
resp_idx = torch.arange(resp_labels.size(1)).unsqueeze(0)
logp_pos = prompt_lens.unsqueeze(1) - 1 + resp_idx
```

这里：

```text
prompt_lens = [3]
resp_idx = [0, 1, 2, 3]
```

所以：

```text
logp_pos = 3 - 1 + [0, 1, 2, 3]
         = [2, 3, 4, 5]
```

为什么是 `[2, 3, 4, 5]`？

因为自回归模型里：

```text
位置 2 的状态预测 y0
位置 3 的状态预测 y1
位置 4 的状态预测 y2
位置 5 的状态预测 pad / 下一 token
```

取 value：

```python
values_seq.gather(1, logp_pos)
```

得到：

```text
取 values_seq 的位置 [2, 3, 4, 5]

raw_resp_values = [0.3, 0.5, 0.7, 0.9]
```

### 3. 用 mask 去掉 padding

假设 response 真实有效 token 是：

```text
[y0, y1, y2, pad]
```

所以：

```text
resp_value_mask = [1, 1, 1, 0]
```

代码：

```python
old_resp_values = values_seq.gather(1, logp_pos) * resp_value_mask
```

得到：

```text
old_resp_values = [0.3, 0.5, 0.7, 0.0]
```

shape：

```text
old_resp_values.shape = [1, 4]
```

含义：

```text
old_resp_values[0] = 生成 y0 前的 value
old_resp_values[1] = 生成 y1 前的 value
old_resp_values[2] = 生成 y2 前的 value
old_resp_values[3] = padding，无效，所以是 0
```

### 4. reward 放到最后一个有效 token

假设 reward model 给整段回答打分：

```text
rewards = [2.0]
```

response 有效长度：

```text
resp_lengths = [3]
```

所以：

```text
last_idx = resp_lengths - 1 = [2]
```

初始化：

```python
token_rewards = torch.zeros_like(old_resp_logp)
```

得到：

```text
token_rewards = [0, 0, 0, 0]
```

然后：

```python
token_rewards[0, 2] += 2.0
```

得到：

```text
token_rewards = [0, 0, 2.0, 0]
```

意思是：

```text
y0 时刻没有即时 reward
y1 时刻没有即时 reward
y2 是最后有效 token，整段回答的 reward 放这里
pad 无效
```

### 5. 开始反向循环

代码：

```python
gen_len = old_resp_values.size(1)
```

这里：

```text
gen_len = 4
```

循环：

```python
for t in reversed(range(gen_len)):
```

顺序是：

```text
t = 3, 2, 1, 0
```

因为要从后往前把最终 reward 传播回前面的 token。

### 6. t = 3，也就是 padding 位置

代码：

```python
nv = old_resp_values[:, t + 1] if t < gen_len - 1 else 0.0
```

因为：

```text
t = 3
gen_len - 1 = 3
```

当前是最后一个位置，所以：

```text
nv = 0.0
```

计算：

```python
delta = token_rewards[:, t] + gamma * nv - old_resp_values[:, t]
```

代入：

```text
token_rewards[3] = 0
nv = 0
old_resp_values[3] = 0
```

所以：

```text
delta_3 = 0 + 1.0 * 0 - 0 = 0
```

GAE：

```text
A_3 = delta_3 + gamma * lambda * lastgaelam
```

初始：

```text
lastgaelam = 0
```

所以：

```text
A_3 = 0
```

### 7. t = 2，也就是最后一个有效 token y2

这时：

```python
nv = old_resp_values[:, 3]
```

因为 `t = 2 < 3`。

```text
nv = old_resp_values[3] = 0
```

这是 padding 位置，所以是 0。等价于 y2 后面 episode 结束。

计算 delta：

```text
token_rewards[2] = 2.0
old_resp_values[2] = 0.7
```

所以：

```text
delta_2 = 2.0 + 1.0 * 0 - 0.7
        = 1.3
```

直觉：

```text
critic 原来预测 y2 这个状态未来值 0.7
实际最后拿到 reward 2.0
所以 critic 低估了，delta 为正
```

GAE：

```text
A_2 = delta_2 + gamma * lambda * A_3
    = 1.3 + 1.0 * 0.95 * 0
    = 1.3
```

### 8. t = 1，也就是 y1

```python
nv = old_resp_values[:, 2]
```

所以：

```text
nv = 0.7
```

计算 delta：

```text
token_rewards[1] = 0
old_resp_values[1] = 0.5
```

```text
delta_1 = 0 + 1.0 * 0.7 - 0.5
        = 0.2
```

直觉：

```text
在 y1 状态，critic 预测未来值 0.5
下一状态 y2 的 value 是 0.7
虽然当前没有即时 reward，但下一状态价值更高
所以 delta 是正的
```

GAE：

```text
A_1 = delta_1 + gamma * lambda * A_2
    = 0.2 + 1.0 * 0.95 * 1.3
    = 0.2 + 1.235
    = 1.435
```

这里最终 reward 已经通过 `A_2` 传回了 y1。

### 9. t = 0，也就是 y0

```python
nv = old_resp_values[:, 1]
```

所以：

```text
nv = 0.5
```

计算 delta：

```text
token_rewards[0] = 0
old_resp_values[0] = 0.3
```

```text
delta_0 = 0 + 1.0 * 0.5 - 0.3
        = 0.2
```

GAE：

```text
A_0 = delta_0 + gamma * lambda * A_1
    = 0.2 + 1.0 * 0.95 * 1.435
    = 0.2 + 1.36325
    = 1.56325
```

最终：

```text
advantages = [1.56325, 1.435, 1.3, 0]
```

padding 位置是 0，后面 loss 还会用 mask 排除。

### 10. 这段计算到底在干什么？

循环核心：

```python
nv = old_resp_values[:, t + 1] if t < gen_len - 1 else 0.0
delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]
lastgaelam = delta + args.gamma * args.lam * lastgaelam
```

对应公式：

```text
δ_t = r_t + γV(s_{t+1}) - V(s_t)
A_t = δ_t + γλA_{t+1}
```

一句话：

```text
先用 TD error 判断当前 critic 预测错了多少，
再用 GAE 把后面 token 的好坏往前传播。
```

### 11. 为什么不是所有 token 都直接拿 reward？

因为 reward model 是对整段回答评分：

```text
prompt + full response -> reward
```

它不知道每个 token 单独应该得几分。

所以先放在最后：

```text
token_rewards = [0, 0, R, 0]
```

然后用 GAE 传播到前面：

```text
advantages = [A0, A1, A2, 0]
```

这样前面的 token 也能根据最终回答质量被训练。

### 12. 再用表格总结这个例子

```text
t              0       1       2       3
token          y0      y1      y2      pad
mask           1       1       1       0
old_value      0.3     0.5     0.7     0.0
token_reward   0       0       2.0     0
next_value     0.5     0.7     0.0     0.0
delta          0.2     0.2     1.3     0.0
advantage      1.563   1.435   1.3     0.0
```

其中：

```text
delta_t = token_reward_t + gamma * next_value_t - old_value_t
```

比如：

```text
delta_2 = 2.0 + 1.0 * 0.0 - 0.7 = 1.3
delta_1 = 0.0 + 1.0 * 0.7 - 0.5 = 0.2
delta_0 = 0.0 + 1.0 * 0.5 - 0.3 = 0.2
```

然后：

```text
A_2 = 1.3
A_1 = 0.2 + 0.95 * 1.3 = 1.435
A_0 = 0.2 + 0.95 * 1.435 = 1.563
```

最核心的理解是：

```text
token_rewards 是最终 reward 在 token 序列上的放置；
old_resp_values 是 critic 对每个生成状态的旧预测；
delta 是一步 TD 误差；
advantage 是从后往前累计后的“这个 token 比预期好多少”。
```

## 二十二、文档结构索引

本文目前已覆盖：

```text
1. PPO policy_loss 结构
2. mini-batch 索引 `inds`
3. `ratio` 和新旧策略比值
4. `advantage` 相对信号
5. 负号与最小化转化
6. `torch.clamp`
7. `torch.max` 的 clipped surrogate 含义
8. `resp_policy_mask`
9. `.sum()` 和 token 聚合
10. mask 求和平均与 clamp(min=1)
11. `kl_ref_penalty`
12. 张量形状检查
13. 语法点总结
14. 可读等价写法
15. 直观一句话总结
16. advantage 详解
17. `kl_ref_penalty` 详解
18. `approx_kl` 详解与示例
19. GAE 详解与示例
```

后续可继续扩展：
- value loss 的 clipped MSE
- returns 与 advantages 的关系
- `clipfrac` 监控
- `early_stop_kl` 选值建议

---
title: "DPO：不用 Reward Model 的偏好优化"
description: "DPO 目标、数据格式与 MiniMind 实现要点"
weight: 15
type: "deep-dive"
stage: 6
status: "writing"
source_paths:
  - "/Users/jyxc-dz-0100664/Documents/myproject/minimind/training_explain_docs/03_dpo.md"
---
## 1. DPO 解决什么问题

SFT 只告诉模型“这个回答是示范答案”，但很多 alignment 数据不是单个答案，而是偏好对：

```text
同一个 prompt：
  chosen   = 人类/AI 更喜欢的回答
  rejected = 人类/AI 不喜欢的回答
```

DPO 的目标是：提高 chosen 相对 rejected 的概率，同时不要让 policy 偏离 reference model 太远。

## 2. DPO 数据格式

文件：`dataset-demo/dpo_demo.jsonl`

```json
{
  "chosen": [
    {"role":"user", "content":"continue"},
    {"role":"assistant", "content":"更自然、更完整的回答"}
  ],
  "rejected": [
    {"role":"user", "content":"continue"},
    {"role":"assistant", "content":"质量较差或格式生硬的回答"}
  ]
}
```

在 `dataset/lm_dataset.py:122-194` 中，`DPODataset` 会分别处理 chosen 和 rejected。

关键点：

```python
x_chosen    = chosen_input_ids[:-1]
y_chosen    = chosen_input_ids[1:]
mask_chosen = chosen_loss_mask[1:]
```

`mask_chosen` 只在 assistant 段为 1，因此 DPO 只比较回答部分的 logprob，而不是比较整段 prompt。

## 3. DPO 的数学直觉

设：

```text
πθ      = 当前要训练的 policy model
πref    = frozen reference model，通常就是 SFT 权重拷贝
yw      = chosen/winner answer
yl      = rejected/loser answer
```

DPO 关心的是：

```text
当前模型是否比参考模型更偏向 chosen？
```

公式写成：

```text
Δπ   = log πθ(yw|x)  - log πθ(yl|x)
Δref = log πref(yw|x) - log πref(yl|x)
logits = Δπ - Δref
loss = -log σ(β * logits)
```

如果 `logits` 大，说明 policy 相比 ref 更偏向 chosen，loss 小。

如果 `logits` 小或负，说明 policy 没有学到偏好，loss 大。

## 4. DPO 代码实现

### 4.1 token logprob

文件：`trainer/train_dpo.py:25-31`

```python
def logits_to_log_probs(logits, labels):
    log_probs = F.log_softmax(logits, dim=2)
    log_probs_per_token = torch.gather(
        log_probs, dim=2, index=labels.unsqueeze(2)
    ).squeeze(-1)
    return log_probs_per_token
```

这段代码做的事情：

1. `logits` shape 是 `[batch, seq_len, vocab]`。
2. `F.log_softmax` 把 logits 转成每个 token 的 log probability。
3. `gather` 只取 label 对应的那个 token 的 logprob。
4. 结果是 `[batch, seq_len]`，每个位置一个 logprob。

### 4.2 DPO loss

文件：`trainer/train_dpo.py:34-50`

```python
ref_log_probs = (ref_log_probs * mask).sum(dim=1)
policy_log_probs = (policy_log_probs * mask).sum(dim=1)

chosen_policy_log_probs = policy_log_probs[:batch_size // 2]
reject_policy_log_probs = policy_log_probs[batch_size // 2:]
chosen_ref_log_probs = ref_log_probs[:batch_size // 2]
reject_ref_log_probs = ref_log_probs[batch_size // 2:]

pi_logratios = chosen_policy_log_probs - reject_policy_log_probs
ref_logratios = chosen_ref_log_probs - reject_ref_log_probs
logits = pi_logratios - ref_logratios
loss = -F.logsigmoid(beta * logits)
```

注意：这里先把 chosen 和 rejected 在 batch 维拼起来，再拆开。

文件：`trainer/train_dpo.py:65-67`

```python
x = torch.cat([x_chosen, x_rejected], dim=0)
y = torch.cat([y_chosen, y_rejected], dim=0)
mask = torch.cat([mask_chosen, mask_rejected], dim=0)
```

### 4.3 Reference model 必须冻结

文件：`trainer/train_dpo.py:186-188`

```python
ref_model, _ = init_model(lm_config, args.from_weight, device=args.device)
ref_model.eval()
ref_model.requires_grad_(False)
```

如果 ref_model 也被训练，DPO 的“锚点”就移动了，`πθ/πref` 的约束意义会变弱甚至失效。

## 5. DPO 手算例子

假设对同一个 prompt，chosen/rejected 的整段 assistant logprob 如下：

```text
policy: logπθ(chosen)   = -2.3
policy: logπθ(rejected) = -4.1
ref:    logπref(chosen) = -2.8
ref:    logπref(rejected)= -3.4
β = 0.15
```

则：

```text
Δπ   = -2.3 - (-4.1) = 1.8000
Δref = -2.8 - (-3.4) = 0.6000
logits = Δπ - Δref = 1.2000
loss = -log σ(β * logits) = 0.6072
```

解释：

- policy 已经比 ref 更明显地偏向 chosen。
- 因此 `logits > 0`，DPO loss 小于 `-log(0.5)=0.6931`。
- 如果 policy 反而更偏向 rejected，`logits` 会变负，loss 会变大。

## 6. DPO 和 SFT 的区别

| 维度 | SFT | DPO |
|---|---|---|
| 数据 | prompt + 标准答案 | prompt + chosen + rejected |
| 优化目标 | 提高答案 token 概率 | 提高 chosen 相对 rejected 的概率 |
| 是否需要 ref_model | 不需要 | 需要，且冻结 |
| 是否需要 reward_model | 不需要 | 不需要 |
| 典型学习率 | `1e-5` | `4e-8` |

## 7. DPO 常见坑

1. 只比较 assistant 段，不要把 prompt 也算进 logprob。
2. chosen/rejected 必须共用同一个 prompt，否则偏好信号不纯。
3. ref_model 必须冻结。
4. learning rate 要很小，minimind 默认 `4e-8`。
5. β 不是越大越好；β 大表示更强 KL 约束，更保守。

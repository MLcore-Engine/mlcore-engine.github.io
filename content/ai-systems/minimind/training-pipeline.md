---
title: "MiniMind 训练全流程"
weight: 20
---

# MiniMind 训练全流程脉络：从 Pretrain 到 RLHF

> 本文将 MiniMind 项目中的 **Pretrain → SFT → DPO → PPO → GRPO** 五个训练阶段串成一条主线，统一回答三件事：
>
> 1. 每个阶段**输入什么数据 / 输出什么模型**（脉络与结构）
> 2. 每个阶段的**核心公式与推导**（为什么这么算）
> 3. 每个阶段的**关键代码实现**（公式如何落地到 PyTorch）
>
> 阅读本文前，建议你已经看过 [pretrain_deep_dive.md](pretrain_deep_dive.md)、[grpo_deep_dive.md](grpo_deep_dive.md)、[ppo_algorithm_deep_dive.md](ppo_algorithm_deep_dive.md)。本文不重复推导细节，而是把它们**横向对齐**，让你看清楚一行 loss 背后的演化逻辑。

---

## 目录

1. [一图看懂训练管线](#一一图看懂训练管线)
2. [统一基座：MiniMindForCausalLM 与 Tokenizer](#二统一基座minimindforcausallm-与-tokenizer)
3. [阶段一：Pretrain（语言建模）](#三阶段一pretrain语言建模)
4. [阶段二：SFT（监督微调）](#四阶段二sft监督微调)
5. [阶段三：DPO（直接偏好优化）](#五阶段三dpo直接偏好优化)
6. [阶段四：PPO（近端策略优化）](#六阶段四ppo近端策略优化)
7. [阶段五：GRPO（组内相对策略优化）](#七阶段五grpo组内相对策略优化)
8. [横向对比：五阶段一览表](#八横向对比五阶段一览表)
9. [训练流程之外的共用机制](#九训练流程之外的共用机制)

---

## 一、一图看懂训练管线

```shell
┌────────────┐    raw web text       ┌────────────────┐
│ Pretrain   │  ───────────────────► │  base model    │   语言建模能力
│ (CE loss)  │   pretrain.jsonl      │  (pretrain.pth)│
└────────────┘                       └───────┬────────┘
                                             │
                                             ▼
┌────────────┐    多轮对话 jsonl      ┌────────────────┐
│ SFT        │  ───────────────────► │  chat model    │   会按 chat_template 回复
│ (mask CE)  │   sft.jsonl           │  (full_sft.pth)│
└────────────┘                       └───────┬────────┘
                                             │
                  ┌──────────────────────────┼──────────────────────────┐
                  ▼                          ▼                          ▼
        ┌────────────────┐         ┌────────────────┐         ┌────────────────┐
        │ DPO            │         │ PPO            │         │ GRPO           │
        │ chosen/rejected│         │ Actor + Critic │         │ Actor (no V)   │
        │ 直接对比对数比   │         │ + Ref + Reward │         │ + Ref + Reward │
        │                │         │ GAE + Clip     │         │ 组内 Z-score   │
        └────────┬───────┘         └────────┬───────┘         └────────┬───────┘
                 ▼                          ▼                          ▼
             dpo.pth                  ppo_actor.pth                  grpo.pth
```

**主线只有一条**：**语言模型主体 `MiniMindForCausalLM` 始终不变**，每个阶段改变的只有：

| 阶段 | 数据形态 | 是否监督全部 token | 是否需要 reward | 是否需要 ref/critic |
| :--- | :--- | :--- | :--- | :--- |
| Pretrain | 单段纯文本 | 全部 | 无 | 无 |
| SFT | 多轮对话 | 只有 assistant 段 | 无 | 无 |
| DPO | (chosen, rejected) | 只有 assistant 段 | **隐式 reward** | **ref 必备** |
| PPO | prompt-only（在线采样） | 只有 response 段 | **reward 模型** | ref + critic 必备 |
| GRPO | prompt-only（在线采样） | 只有 response 段 | **reward 模型** | **ref 必备**，无 critic |

后面五节会把每一行展开。

---

## 二、统一基座：MiniMindForCausalLM 与 Tokenizer

无论哪个阶段，模型主体都是 `model/model_minimind.py` 中的：

```python
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    def __init__(self, config):
        self.model    = MiniMindModel(config)              # Transformer 主体
        self.lm_head  = nn.Linear(hidden_size, vocab_size, bias=False)
```

`MiniMindModel` 内部是：`embed_tokens` → N×`MiniMindBlock(Attention + FeedForward/MoE)` → `RMSNorm`。

`forward(input_ids, labels=None)` 的输出统一是一个 `MoeCausalLMOutputWithPast` 容器：

| 字段 | 形状 | 用途 |
| :--- | :--- | :--- |
| `loss` | 标量 | Pretrain / SFT 直接用；DPO/PPO/GRPO 不直接用 |
| `aux_loss` | 标量 | MoE 负载均衡 loss，每个阶段都要加 |
| `logits` | `(B, T, V)` | DPO/PPO/GRPO 取 log_softmax 算 logπ |
| `past_key_values` | tuple | 推理 KV cache |
| `hidden_states` | `(B, T, H)` | Critic 取最后一层 H 算 value |

```python
# model_minimind.py:245
def forward(self, input_ids, attention_mask=None, ..., labels=None, **kwargs):
    hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, ...)
    logits = self.lm_head(hidden_states[:, slice_indices, :])
    loss = None
    if labels is not None:
        x = logits[..., :-1, :].contiguous()      # 预测 t=0..T-2
        y = labels[..., 1:].contiguous()          # 真实  t=1..T-1（错位 1）
        loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
    return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, ...)
```

**关键点**：所有阶段共享同一套"错位 1 位 + ignore_index=-100"的语言建模约定。`labels` 中 `-100` 的位置不参与 loss——后面 SFT/DPO 的 mask 机制本质上都是在生成这个 `-100`。

---

## 三、阶段一：Pretrain（语言建模）

> 目标：让模型学会 next-token prediction，建立"语言流形"上的先验。

### 3.1 数据集结构

文件：`dataset/pretrain_t2t_mini.jsonl`（参考 `dataset-demo/pretrain_t2t_mini_demo.jsonl`）

每一行是单段纯文本（没有 role 划分）：

```json
{"text": "给我生成一首有关秋天的诗歌。秋日早晨，清风拂面。\n金色的叶子，似火在燃烧。..."}
{"text": "写一个关于《红楼梦》的诗歌。红楼中，情动天地间..."}
```

### 3.2 PretrainDataset 处理流程

代码：`dataset/lm_dataset.py:37-55`

```python
class PretrainDataset(Dataset):
    def __getitem__(self, index):
        sample = self.samples[index]
        tokens = self.tokenizer(str(sample['text']), add_special_tokens=False,
                                max_length=self.max_length - 2, truncation=True).input_ids
        tokens = [bos] + tokens + [eos]                          # 包上 BOS/EOS
        input_ids = tokens + [pad] * (self.max_length - len(tokens))
        labels = input_ids.clone()
        labels[input_ids == pad] = -100                          # 只屏蔽 pad
        return input_ids, labels
```

转换后 `input_ids` 和 `labels` 是**完全相同的副本**，仅在 padding 位置把 labels 设为 `-100`：

```
input_ids = [BOS, t1, t2, t3, ...,  tn,  EOS, PAD, PAD, ...]
labels    = [BOS, t1, t2, t3, ...,  tn,  EOS, -100, -100, ...]
```

错位发生在 `forward` 里：用 `t<i` 预测 `ti`，每个非 padding 位置都贡献 loss。

### 3.3 核心公式

经典最大似然：

$$
\mathcal{L}_{\text{pretrain}}(\theta)
\;=\;
-\frac{1}{|D|}\sum_{x\in D}\sum_{t=1}^{T_x-1}
\log \pi_\theta\!\big(x_{t+1}\mid x_{1:t}\big)
$$

落地为 PyTorch：

$$
\mathcal{L}
=\;\text{F.cross\_entropy}\!\big(\text{logits}[..., :-1, :],\ \text{labels}[..., 1:],\ \text{ignore\_index}=-100\big)
$$

（CE 自带 `mean` 归约，所以 batch 内每条样本贡献已经被平均了。）

### 3.4 训练循环代码骨架

代码：`trainer/train_pretrain.py:24-80`

```python
for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
    lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
    for g in optimizer.param_groups: g['lr'] = lr

    with autocast_ctx:                                  # bf16/fp16 自动转换
        res = model(input_ids, labels=labels)
        loss = res.loss + res.aux_loss                  # 语言 loss + MoE 负载 loss
        loss = loss / args.accumulation_steps           # 梯度累积分母

    scaler.scale(loss).backward()

    if step % args.accumulation_steps == 0:
        scaler.unscale_(optimizer)                      # 还原真实梯度
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)                          # 检 inf/nan + 更新
        scaler.update()                                 # 动态调整 scale
        optimizer.zero_grad(set_to_none=True)
```

四个机制（autocast / grad scaler / 梯度累积 / 梯度裁剪）的逐行解释见 [pretrain_deep_dive.md](pretrain_deep_dive.md)。

### 3.5 关键超参数

| 参数 | 默认 | 意义 |
| :--- | :--- | :--- |
| `--batch_size` | 32 | micro batch |
| `--accumulation_steps` | 8 | 等效 batch = 32 × 8 = 256 |
| `--learning_rate` | 5e-4 | 预训练用大 lr |
| `--max_seq_len` | 340 | 中文 1 token ≈ 1.5 字 |
| `--epochs` | 2 | 通常 1-3 即可 |

---

## 四、阶段二：SFT（监督微调）

> 目标：让模型学会"按 chat 模板回答用户问题"，从语言模型升级为对话模型。

### 4.1 数据集结构

文件：`dataset/sft_t2t_mini.jsonl`

每一行是一组 `conversations` 列表，含若干 `{role, content[, reasoning_content, tools, tool_calls]}`：

```json
{"conversations": [
   {"role": "user",      "content": "你背后的模型是哪个版本？"},
   {"role": "assistant", "content": "我是由 jingyaogong 开发的小参数模型。",
                         "reasoning_content": "好的，用户问我的模型..."},
   {"role": "user",      "content": "训练数据来源是什么？"},
   {"role": "assistant", "content": "我的训练数据涵盖多领域..."}
]}
```

### 4.2 SFTDataset 处理流程：label mask 的关键

代码：`dataset/lm_dataset.py:58-119`

三步走：

1. **chat_template 渲染**：`self.tokenizer.apply_chat_template(messages, tokenize=False)`，把上面对话渲染成纯字符串。结果类似：

   ```
   <|im_start|>user
   你背后的模型是哪个版本？<|im_end|>
   <|im_start|>assistant
   我是由 jingyaogong 开发的小参数模型。<|im_end|>
   ...
   ```

2. **tokenize + padding** 到 `max_length`。

3. **`generate_labels`：只把 `assistant` 段放回 labels**（其余位置仍是 `-100`）：

   ```python
   bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n').input_ids  # 标记 assistant 段开始
   eos_id = tokenizer(f'{tokenizer.eos_token}\n').input_ids           # 标记结束
   def generate_labels(self, input_ids):
       labels = [-100] * len(input_ids)
       i = 0
       while i < len(input_ids):
           if input_ids[i:i+len(bos_id)] == bos_id:
               start = i + len(bos_id)
               end   = start
               while end < len(input_ids):
                   if input_ids[end:end+len(eos_id)] == eos_id: break
                   end += 1
               for j in range(start, min(end + len(eos_id), self.max_length)):
                   labels[j] = input_ids[j]                            # 只有这一段是真 label
               i = end + len(eos_id)
           else:
               i += 1
       return labels
   ```

效果如下：

```
位置:    user段          assistant段        user段           assistant段
input:   [u1, u2, ...,   a1, a2, ..., am,  u'1, u'2, ...,  a'1, a'2, ...]
labels:  [-100, -100,..., a1, a2, ..., am,  -100, -100,...,  a'1, a'2, ...]
```

只在 assistant 段计算 loss。**为什么？** SFT 的目标是"学会生成回答"，而不是"复读用户问题"。

### 4.3 核心公式

仍然是 CE，但**只在 `labels ≠ -100` 的位置生效**：

$$
\mathcal{L}_{\text{SFT}}(\theta)
=
-\;\mathbb{E}_{(x,y)\sim D_{\text{SFT}}}\!\Big[\,
\frac{1}{|y|}\sum_{t=1}^{|y|}
\log \pi_\theta\!\big(y_t \mid x, y_{1:t-1}\big)
\,\Big]
$$

其中 $x$ 是 prompt（user + system），$y$ 是 assistant 回答；`ignore_index=-100` 在 PyTorch CE 内部就实现了这个 mask。

### 4.4 训练循环代码骨架

代码：`trainer/train_full_sft.py`

**结构几乎与 pretrain 完全相同**——这是 MiniMind 设计的优雅之处：

```python
with autocast_ctx:
    res = model(input_ids, labels=labels)        # 唯一改变：labels 中只有 assistant 段为真值
    loss = res.loss + res.aux_loss
    loss = loss / args.accumulation_steps
scaler.scale(loss).backward()
# ... 后续与 pretrain 一致
```

主要差异：

| 维度 | Pretrain | SFT |
| :--- | :--- | :--- |
| 数据集 | `PretrainDataset` | `SFTDataset` |
| labels 含义 | 全 token 监督 | 只监督 assistant |
| `--learning_rate` | 5e-4 | **1e-5**（小学习率） |
| `--max_seq_len` | 340 | 768（对话更长） |
| `--from_weight` | `none`（从零） | **`pretrain`**（基于预训练权重） |

**为什么 SFT 学习率要小 50 倍？** 因为预训练模型已经学到了语言流形，SFT 只是在它上面做"风格微调"，大学习率会破坏已学到的语言知识（灾难性遗忘）。

---

## 五、阶段三：DPO（直接偏好优化）

> 目标：用 (chosen, rejected) 偏好对让模型学会"哪种回答更好"，无需独立训练 reward 模型。

### 5.1 直觉推导：从 RLHF 到 DPO

经典 RLHF 的目标是：

$$
\max_\theta\;\mathbb{E}_{x\sim D,\,y\sim\pi_\theta(\cdot\mid x)}\big[r(x,y)\big]
\;-\;\beta\,\mathrm{KL}\!\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\big)
$$

第一项让模型最大化 reward，第二项不让它偏离 ref（SFT）太远。这个约束最优化问题的**闭式解**是：

$$
\pi_\theta^\star(y\mid x)
=\frac{1}{Z(x)}\;\pi_{\mathrm{ref}}(y\mid x)\,\exp\!\Big(\tfrac{1}{\beta}\,r(x,y)\Big)
$$

两边取对数移项可以得到：

$$
r(x,y) = \beta\,\log\!\frac{\pi_\theta^\star(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta\log Z(x)
$$

也就是说，**reward 函数和最优策略一一对应**——已知一个就能推另一个。DPO 的关键洞察是：**Bradley-Terry 偏好模型只依赖 reward 差**：

$$
P(y_w\succ y_l\mid x) = \sigma\big(r(x,y_w) - r(x,y_l)\big)
$$

把上式中的 $r$ 用 $\pi_\theta^\star / \pi_{\mathrm{ref}}$ 表达式代入，**$Z(x)$ 直接消掉**：

$$
P(y_w\succ y_l\mid x) = \sigma\!\Big(
\beta\big[\log\tfrac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
- \log\tfrac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\big]
\Big)
$$

直接对它做最大似然，就得到 DPO loss：

$$
\boxed{\;
\mathcal{L}_{\text{DPO}}(\theta)
= -\,\mathbb{E}_{(x,y_w,y_l)\sim D}\Big[\,
\log\sigma\!\Big(
\beta\big(\log\tfrac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
- \log\tfrac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\big)
\Big)\Big]
\;}
$$

**意义**：训练时只要 chosen 的 logprob 比 rejected 的 logprob 多涨 $1/\beta$，sigmoid 就接近饱和——这是个**对比学习**式的目标，**不需要 reward 网络**。

### 5.2 数据集结构

文件：`dataset/dpo.jsonl`

每行有 `chosen` 和 `rejected` 两个对话列表（**完全相同的 prompt，不同的 assistant 回答**）：

```json
{
  "chosen":   [{"role": "user", "content": "..."}, {"role": "assistant", "content": "好的回答"}],
  "rejected": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "差的回答"}]
}
```

### 5.3 DPODataset 处理流程

代码：`dataset/lm_dataset.py:122-194`

```python
def __getitem__(self, index):
    chosen   = sample['chosen']          # list[{role, content}]
    rejected = sample['rejected']

    chosen_prompt   = tokenizer.apply_chat_template(chosen,   tokenize=False)
    rejected_prompt = tokenizer.apply_chat_template(rejected, tokenize=False)

    chosen_input_ids   = tokenizer(chosen_prompt,   padding='max_length').input_ids
    rejected_input_ids = tokenizer(rejected_prompt, padding='max_length').input_ids

    chosen_loss_mask   = self.generate_loss_mask(chosen_input_ids)    # 1 = assistant 段
    rejected_loss_mask = self.generate_loss_mask(rejected_input_ids)

    return {
        'x_chosen':   chosen_input_ids[:-1],    'y_chosen':   chosen_input_ids[1:],
        'mask_chosen':   chosen_loss_mask[1:],
        'x_rejected': rejected_input_ids[:-1],  'y_rejected': rejected_input_ids[1:],
        'mask_rejected': rejected_loss_mask[1:]
    }
```

注意：

1. `x, y` 在数据集这一层已经做了"错位 1 位"（`[:-1]` 和 `[1:]`），所以 trainer 里就不用再错位了。
2. `mask` 与 SFT 的 label mask 同源（`generate_loss_mask`），1 = assistant 段，0 = 其他。

### 5.4 训练核心代码

代码：`trainer/train_dpo.py`

```python
# ---------- 1. 拼 chosen + rejected 同时前向，省一次 forward ----------
x    = torch.cat([x_chosen, x_rejected], dim=0)
y    = torch.cat([y_chosen, y_rejected], dim=0)
mask = torch.cat([mask_chosen, mask_rejected], dim=0)

# ---------- 2. policy / ref 各一次 forward ----------
with torch.no_grad():
    ref_logits     = ref_model(x).logits          # 冻结的 ref（=SFT 后的模型副本）
ref_log_probs      = logits_to_log_probs(ref_logits, y)         # [2B, T]
policy_log_probs   = logits_to_log_probs(model(x).logits, y)    # [2B, T]

# ---------- 3. 累加 assistant 段的 logπ ----------
ref_log_probs    = (ref_log_probs    * mask).sum(dim=1)         # [2B]
policy_log_probs = (policy_log_probs * mask).sum(dim=1)         # [2B]

# ---------- 4. 拆 chosen / rejected ----------
chosen_ref,   reject_ref   = ref_log_probs.chunk(2)
chosen_pol,   reject_pol   = policy_log_probs.chunk(2)

# ---------- 5. DPO loss ----------
pi_logratios  = chosen_pol - reject_pol         # logπθ(yw) - logπθ(yl)
ref_logratios = chosen_ref - reject_ref         # logπref(yw) - logπref(yl)
logits        = pi_logratios - ref_logratios    # 整个 sigmoid 内括号里的差
loss          = -F.logsigmoid(beta * logits).mean()
```

`logits_to_log_probs` 把 `(B, T, V)` 的 logits 在 `y` 处取 logπ：

```python
def logits_to_log_probs(logits, labels):
    log_probs = F.log_softmax(logits, dim=2)
    return torch.gather(log_probs, dim=2, index=labels.unsqueeze(2)).squeeze(-1)
```

### 5.5 容易踩的坑

| 坑 | 原因 |
| :--- | :--- |
| `learning_rate` 默认 4e-8（极小） | 偏好微调若 lr 大，会快速遗忘 SFT 学到的格式 |
| `beta = 0.15` 而非 0.1 | β 越大越保守（贴近 ref），β 越小越激进 |
| `(mask * log_probs).sum()` 是**整段求和**而不是均值 | 论文公式是 logπ(y)=Σ_t logπ(y_t) 的句子级 logprob |
| 必须保留 ref_model 一份冻结副本 | 一旦 ref_model 跟着训练，KL 项失效，DPO 退化为普通分类 loss |

### 5.6 DPO 与 PPO/GRPO 的本质区别

- DPO **不需要在线采样**：训练数据是离线的 (chosen, rejected) 对，rollout 阶段被省略。
- DPO **不需要 reward 模型**：偏好通过对比对数比直接反传，reward 隐式地藏在 $\beta\log(\pi/\pi_{\mathrm{ref}})$ 中。
- 代价是：DPO 只能学会"更好的 vs 更差的"二元偏好，**无法精细对齐多种 reward 信号**（如格式、长度、安全等）。这就是为什么 PPO/GRPO 仍有存在意义。

---

## 六、阶段四：PPO（近端策略优化）

> 目标：在线采样 + reward 模型，最大化期望回报，同时不偏离 ref 太远。这是 RLHF 的"完整体"。

### 6.1 四个模型的角色

| 模型 | 变量 | 来源 | 训练 |
| :--- | :--- | :--- | :--- |
| Actor π_θ | `actor_model` | SFT 权重 | ✅ |
| Critic V_φ | `critic_model` | SFT 权重 + 新加 `value_head` | ✅ |
| Reference π_ref | `ref_model` | SFT 权重副本，冻结 | ❌ |
| Reward Model r | `reward_model` | 外部预训练 reward 模型 | ❌ |

代码：`trainer/train_ppo.py:37-49`

```python
class CriticModel(MiniMindForCausalLM):
    def __init__(self, params):
        super().__init__(params)
        self.value_head = nn.Linear(params.hidden_size, 1)    # 把 hidden_state 压成标量价值

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        hidden_states = self.model.norm(outputs[0])
        values = self.value_head(hidden_states).squeeze(-1)   # [B, T]
        return values
```

加载 Critic 时只加载 transformer 主体（`strict=False`），`value_head` 随机初始化。

### 6.2 数据集结构

文件：`dataset/rlaif.jsonl`（与 GRPO 共用）

每行只有 prompt（最后一条 assistant 是占位空串），response 完全靠**在线 rollout** 生成：

```json
{"conversations": [
   {"role": "user",      "content": "基于以下角色信息完成一段对话\n张明..."},
   {"role": "assistant", "content": "张明：嗨，刘琳..."},
   {"role": "user",      "content": "请回答这个问题。"},
   {"role": "assistant", "content": ""}        // ← rollout 时把这一段生成出来
]}
```

数据集类：`RLAIFDataset`（`dataset/lm_dataset.py:197-226`）。它只调 `apply_chat_template(conversations[:-1], add_generation_prompt=True)` 输出 prompt 字符串，不做 tokenize。tokenize 留给训练脚本，因为要在 GPU 上 batch padding。

### 6.3 训练分两段：Rollout + Update

PPO 训练循环是**两阶段**：

```
for batch in loader:
    # === 阶段 A：Rollout（torch.no_grad）===
    1. Actor 生成 response                → old_logp
    2. Reward model 打分                  → R (句子级标量)
    3. Critic 前向                        → old_values (token 级)
    4. Ref 前向                           → ref_logp
    5. 把 R 放到最后一个有效 token         → token_rewards
    6. GAE 反向递推                       → advantages, returns
    7. 优势归一化

    # === 阶段 B：Update（多次 mini-batch SGD）===
    for ppo_epoch in range(ppo_update_iters):
        for minibatch:
            8. Actor 前向                  → new_logp
            9. Critic 前向                 → new_values
            10. ratio = exp(new - old)
            11. policy_loss = clip + KL_ref
            12. value_loss  = clipped MSE
            13. backward + step
            14. KL 早停判断
```

### 6.4 公式分解

#### (1) 句子级奖励

```python
# train_ppo.py:52-76
rewards[i] += 0.5 if 20 <= len(response.strip()) <= 800 else -0.5
if '</think>' in response:
    rewards[i] += 1.0 if 20 <= len(thinking) <= 300 else -0.5
    rewards[i] += 0.25 if response.count('</think>') == 1 else -0.25
rewards[i] -= rep_penalty(answer)                          # n-gram 重复惩罚
rewards[i] += reward_model.get_score(messages, answer)     # [-3, 3]
```

#### (2) Token 级奖励：稀疏赋值

```python
token_rewards = torch.zeros_like(old_resp_logp)            # [B, R]
last_idx = resp_lengths - 1
token_rewards[arange(B), last_idx] += rewards              # 只在最后一个有效 token 放奖励
```

#### (3) GAE 优势估计 ⭐（PPO 的灵魂）

TD 残差：

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

GAE 推导出的紧凑公式：

$$
A_t^{\mathrm{GAE}(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}
$$

写成递推就是**反向递推算法**：

$$
A_t = \delta_t + \gamma\lambda\cdot A_{t+1},\qquad A_T = 0
$$

代码（`train_ppo.py:156-161`）：

```python
for t in reversed(range(gen_len)):
    nv    = old_resp_values[:, t + 1] if t < gen_len - 1 else 0.0
    delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]
    lastgaelam = delta + args.gamma * args.lam * lastgaelam
    advs_rev.append(lastgaelam)
advantages = torch.stack(advs_rev[::-1], dim=1)        # [B, R]
returns    = advantages + old_resp_values              # Critic 的回归目标
```

`gamma=1.0, lam=0.95` 是 LLM RLHF 的工业标配：γ=1 因为 episode 短，奖励只在末尾；λ=0.95 兼顾 Critic 误差与方差。

#### (4) 优势归一化

```python
adv_mean = (advantages * mask).sum() / mask.sum().clamp(min=1)
adv_var  = ((advantages - adv_mean)**2 * mask).sum() / mask.sum().clamp(min=1)
advantages = (advantages - adv_mean) * torch.rsqrt(adv_var + 1e-8) * mask
```

让 advantage 均值 0、方差 1，是工程稳定性的关键。

#### (5) 重要性采样比

$$
\rho_t(\theta) = \exp\!\big(\log\pi_\theta(a_t\mid s_t) - \log\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)\big)
$$

```python
log_ratio = mb_resp_logp - old_resp_logp[inds]
ratio     = torch.exp(log_ratio)
```

#### (6) PPO-Clip 策略损失 ⭐

$$
L^{\mathrm{CLIP}}(\theta)
= -\,\mathbb{E}_t\!\Big[\min\!\big(\rho_t A_t,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,A_t\big)\Big]
$$

等价写法 `max(-A·ρ, -A·clip(ρ))`：

```python
policy_loss = (torch.max(
    -advantages[inds] * ratio,
    -advantages[inds] * torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon)
) * mask).sum() / mask.sum()
```

直觉：当 $\rho$ 偏离 1 超过 $\epsilon$ 时，**梯度被截断**，防止一步更新跑飞。
- $A>0$ 时只截 $\rho>1+\epsilon$：好动作的概率已经涨够了，不再激励。
- $A<0$ 时只截 $\rho<1-\epsilon$：坏动作的概率已经压够了，不再继续踩。

#### (7) KL 惩罚（k3 估计器）

为了进一步约束 π_θ 不要偏离 π_ref，加 $k_3$ 估计的 KL：

$$
\widehat{\mathrm{KL}}_{k_3}(\pi_\theta\|\pi_{\mathrm{ref}})
= \mathbb{E}\big[e^{\log\pi_{\mathrm{ref}}-\log\pi_\theta} - (\log\pi_{\mathrm{ref}}-\log\pi_\theta) - 1\big]
$$

```python
kl_ref_penalty = ((torch.exp(ref_resp_logp[inds] - mb_resp_logp)
                  - (ref_resp_logp[inds] - mb_resp_logp) - 1.0) * mask).sum() / mask.sum()
policy_loss   += args.kl_coef * kl_ref_penalty
```

$k_3$ 同时满足**无偏 + 恒非负 + 低方差**，是工业界标配；和它对比的 $k_1=\log\pi_\theta-\log\pi_{\mathrm{ref}}$ 会出现负值。

#### (8) Critic 价值损失（双 clip）

$$
L^{VF}
= \tfrac12\,\mathbb{E}_t\!\Big[\max\!\big((V_\phi - \hat R_t)^2,\
(\mathrm{clip}(V_\phi, V_{\mathrm{old}}-\epsilon_v, V_{\mathrm{old}}+\epsilon_v) - \hat R_t)^2\big)\Big]
$$

```python
value_loss = 0.5 * (torch.max(
    (mb_resp_values - returns[inds])**2,
    (torch.clamp(mb_resp_values, old_resp_values[inds] - args.cliprange_value,
                                  old_resp_values[inds] + args.cliprange_value)
     - returns[inds])**2
) * mask).sum() / mask.sum()
```

价值也加 clip 是防止 Critic 单步震荡过大。

#### (9) 总 loss + DDP 安全早停

$$
\mathcal{L}_{\text{total}}
= L^{\mathrm{CLIP}} + c_v L^{VF} + \mathcal{L}_{\mathrm{aux}}
$$

```python
# k2 KL 用于判断（恒非负、低方差）
approx_kl = (0.5 * (log_ratio ** 2) * mask).sum() / mask.sum()
if dist.is_initialized():
    dist.all_reduce(approx_kl_val, op=dist.ReduceOp.AVG)   # 同步各卡
if approx_kl_val > args.early_stop_kl:
    stop_ppo = True

# 早停时不能直接 break，否则 DDP 死锁——用 loss * 0.0 走完闭环
loss = (policy_loss + args.vf_coef * value_loss + aux_loss) * (0.0 if stop_ppo else 1.0 / args.accumulation_steps)
loss.backward()
```

### 6.5 关键超参数

| 类别 | 参数 | 默认 |
| :--- | :--- | :--- |
| GAE | `gamma=1.0`, `lam=0.95` | |
| PPO Clip | `clip_epsilon=0.2`, `cliprange_value=0.2` | |
| 正则 | `kl_coef=0.02`, `early_stop_kl=0.25` | |
| 学习率 | `learning_rate=3e-7`（actor），`critic_learning_rate=5e-7` | |
| 数据复用 | `ppo_update_iters=2`, `mini_batch_size=2` | |
| 生成 | `max_seq_len=768`, `max_gen_len=1024` | |

---

## 七、阶段五：GRPO（组内相对策略优化）

> 目标：**砍掉 Critic**，用同一 Prompt 多次采样的组内 Z-Score 作为优势基线，省一倍显存。

### 7.1 PPO → GRPO 的核心变化

| 维度 | PPO | GRPO |
| :--- | :--- | :--- |
| 模型数量 | Actor + Critic + Ref + Reward | Actor + Ref + Reward（**没有 Critic**） |
| 每个 prompt 采样数 | 1 | **G = num_generations 次**（默认 6） |
| 优势来源 | GAE（基于 Critic） | **组内 Z-Score**（基于同 prompt 多次采样） |
| KL 估计器 | k3 | Schulman k2（$e^\delta - \delta - 1$） |
| 学习率 | actor=3e-7, critic=5e-7 | 3e-7 |

### 7.2 数据集结构

与 PPO 完全相同：使用 `RLAIFDataset` 和 `dataset/rlaif.jsonl`。

### 7.3 公式分解

#### (1) 组内相对优势 ⭐（GRPO 的灵魂）

对每个 prompt 采样 $G$ 次得到 $\{R_{g,1}, \dots, R_{g,G}\}$，组内统计：

$$
\mu_g = \frac{1}{G}\sum_{j=1}^{G} R_{g,j},\qquad
\sigma_g = \sqrt{\frac{1}{G}\sum_{j=1}^{G}\big(R_{g,j} - \mu_g\big)^2}
$$

每条样本的优势：

$$
A_i = \frac{R_i - \mu_{g(i)}}{\sigma_{g(i)} + \varepsilon}
$$

天然 $\mathbb{E}[A] = 0$，$\mathrm{Var}[A] = 1$，**省掉 Critic 拟合环节**。

代码（`train_grpo.py:123-126`）：

```python
grouped_rewards = rewards.view(-1, args.num_generations)              # [B, G]
mean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)
std_r  = grouped_rewards.std(dim=1, unbiased=False).repeat_interleave(args.num_generations)
advantages = (rewards - mean_r) / (std_r + 1e-4)                      # [B*G]
```

**边界情形**：若一组里所有回复奖励相同（σ→0），A→0，**不产生梯度**，避免无效更新。

#### (2) 重要性采样与 KL（与 PPO 同构）

```python
# 比 PPO 多一个 detach：rollout 时记录的就是当时策略的 logp
ratio    = torch.exp(per_token_logps - old_per_token_logps)           # [N, R]
kl_div   = ref_per_token_logps - per_token_logps                      # δ
per_token_kl = torch.exp(kl_div) - kl_div - 1                         # Schulman k2
```

#### (3) 双形态 Per-Token 损失

**PPO-Clip 形态（默认）**：

$$
\ell_{i,t}^{\mathrm{PPO}} = -\Big[\min\!\big(r_{i,t}A_i,\ \mathrm{clip}(r_{i,t},1-\epsilon,1+\epsilon)A_i\big) - \beta D_{i,t}\Big]
$$

**CISPO 形态（可选，detach ratio 减小方差）**：

$$
\ell_{i,t}^{\mathrm{CISPO}} = -\Big[\,\mathrm{sg}\!\big(\min(r_{i,t},\,\epsilon_{\mathrm{high}})\big)\cdot A_i\cdot \log\pi_\theta(a_{i,t}\mid s_{i,t}) - \beta D_{i,t}\Big]
$$

`sg` = stop gradient。代码：

```python
if args.loss_type == "cispo":
    clamped_ratio   = torch.clamp(ratio, max=args.epsilon_high).detach()
    per_token_loss  = -(clamped_ratio * advantages.unsqueeze(1) * per_token_logps - args.beta * per_token_kl)
else:
    clipped_ratio   = torch.clamp(ratio, 1 - args.epsilon, 1 + args.epsilon)
    per_token_loss1 = ratio         * advantages.unsqueeze(1)
    per_token_loss2 = clipped_ratio * advantages.unsqueeze(1)
    per_token_loss  = -(torch.min(per_token_loss1, per_token_loss2) - args.beta * per_token_kl)
```

#### (4) 长度归一化聚合

$$
\mathcal{L}_{\text{policy}}
= \frac{1}{N}\sum_{i=1}^N \frac{\sum_t \ell_{i,t}\cdot m_{i,t}}{\max(\sum_t m_{i,t},\,1)}
$$

代码：

```python
policy_loss = ((per_token_loss * completion_mask).sum(dim=1)
               / completion_mask.sum(dim=1).clamp(min=1)).mean()
```

**先按样本归一化再 mean**，不是直接 `(loss * mask).sum() / mask.sum()`。两者的差别是：前者让长短回答对梯度贡献公平；后者会让长回答主导梯度。

#### (5) 整体损失

$$
\boxed{\;\mathcal{L}_{\text{total}}
= \frac{1}{S}\!\Bigg[\,\frac{1}{N}\sum_i\frac{\sum_t \{-\min(r_{i,t}A_i, \mathrm{clip}(r_{i,t})A_i) + \beta(e^{\delta_{i,t}} - \delta_{i,t} - 1)\}\,m_{i,t}}{\max(\sum_t m_{i,t}, 1)} + \mathcal{L}_{\mathrm{aux}}\,\Bigg]\;}
$$

### 7.4 GRPO 关键超参数

| 参数 | 默认 | 调整建议 |
| :--- | :--- | :--- |
| `num_generations` (G) | 6 | 4~8。越大方差越小，显存越大 |
| `epsilon` | 0.2 | PPO-Clip 阈值 |
| `epsilon_high` | 5.0 | CISPO 上界 |
| `beta` | 0.1 | KL 权重，越大越保守 |
| `loss_type` | `cispo` | 可切 `grpo` |
| `learning_rate` | 3e-7 | RL 阶段 lr 极小 |

### 7.5 PPO vs GRPO：实战角度

| 场景 | 选 PPO | 选 GRPO |
| :--- | :--- | :--- |
| 显存紧张 | ✗ | **✓** |
| Reward 模型很准 | ✓ | ✓ |
| 任务需要长时序信用分配 | **✓**（GAE 优势） | ✗（无 Critic） |
| 任务奖励本身已有梯度（如数学正确性） | ✓ | **✓** |
| 实现复杂度 | 高 | 低 |

---

## 八、横向对比：五阶段一览表

### 8.1 数据视角

| 阶段 | 文件名 | JSONL 字段 | 是否需要标签 | 是否需要在线生成 |
| :--- | :--- | :--- | :--- | :--- |
| Pretrain | `pretrain_t2t_mini.jsonl` | `text`（单段） | 自监督（=输入） | 否 |
| SFT | `sft_t2t_mini.jsonl` | `conversations[{role, content, reasoning_content?}]` | assistant 段 | 否 |
| DPO | `dpo.jsonl` | `chosen[], rejected[]` | assistant 段 ×2 | 否 |
| PPO | `rlaif.jsonl` | `conversations`（最后一条空 assistant） | reward 模型动态打分 | **是** |
| GRPO | `rlaif.jsonl` | 同上 | reward 模型动态打分 | **是** |

### 8.2 Loss 视角

| 阶段 | Loss 公式 |
| :--- | :--- |
| Pretrain | $-\mathbb{E}\sum_t \log\pi_\theta(x_{t+1}\mid x_{1:t})$ |
| SFT | 同上，但 $\sum_t$ 只在 assistant 段 |
| DPO | $-\mathbb{E}\log\sigma\!\big(\beta(\log\frac{\pi_\theta(y_w)}{\pi_{\mathrm{ref}}(y_w)} - \log\frac{\pi_\theta(y_l)}{\pi_{\mathrm{ref}}(y_l)})\big)$ |
| PPO | $-\mathbb{E}\min(\rho_t A_t^{\mathrm{GAE}}, \mathrm{clip}(\rho_t)A_t^{\mathrm{GAE}}) + \beta\,\widehat{\mathrm{KL}}_{k_3} + c_v L^{VF}$ |
| GRPO | $-\mathbb{E}\min(\rho_{i,t}\tfrac{R_i-\mu_g}{\sigma_g}, \mathrm{clip}(\rho_{i,t})\tfrac{R_i-\mu_g}{\sigma_g}) + \beta\,\widehat{\mathrm{KL}}_{k_2}$ |

### 8.3 模型角色视角

| 阶段 | 训练的模型 | 冻结的模型 | 模型数量 |
| :--- | :--- | :--- | :--- |
| Pretrain | base | — | 1 |
| SFT | base | — | 1 |
| DPO | policy (从 SFT) | ref (SFT 副本) | 2 |
| PPO | actor (从 SFT) + critic（新加 value_head） | ref + reward | 4 |
| GRPO | actor (从 SFT) | ref + reward | 3 |

### 8.4 学习率视角

| 阶段 | 默认 lr | 数量级原因 |
| :--- | :--- | :--- |
| Pretrain | 5e-4 | 大 batch + 大模型 + 从零训练 |
| SFT | 1e-5 | 已有语言流形，只做轻调 |
| DPO | 4e-8 | 偏好对学习对参数极其敏感，**最小 lr** |
| PPO | 3e-7 (actor) / 5e-7 (critic) | RL 阶段必须小 lr |
| GRPO | 3e-7 | 同 PPO |

### 8.5 训练循环结构对齐

```python
# 所有阶段都遵循这个骨架（pretrain / SFT / DPO / GRPO / PPO 完全一致）
for epoch in range(epochs):
    for step, batch in enumerate(loader):
        with autocast_ctx:
            loss = <stage-specific>(batch)
            loss = loss / accumulation_steps
        scaler.scale(loss).backward()                    # or loss.backward() (RL 阶段)

        if step % accumulation_steps == 0:
            scaler.unscale_(optimizer)
            clip_grad_norm_(params, grad_clip)
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad()
```

**只有 `<stage-specific>` 在变**：

| 阶段 | `<stage-specific>` |
| :--- | :--- |
| Pretrain | `model(input_ids, labels=labels).loss` |
| SFT | 同上，labels 中只有 assistant 段 |
| DPO | `dpo_loss(ref_log_probs, policy_log_probs, mask, beta)` |
| PPO | `clip(ρA, A) + β·KL_ref + c_v · L^VF` |
| GRPO | `clip(ρA, A) + β·KL_ref`，A 用组内 Z-Score |

---

## 九、训练流程之外的共用机制

### 9.1 Rollout 引擎（PPO/GRPO 共用）

代码：`trainer/rollout_engine.py`

抽象类 `RolloutEngine` 提供 `.rollout()` 和 `.update_policy()`，有两个实现：

- `TorchRolloutEngine`：直接调 `model.generate()` 采样
- `SGLangRolloutEngine`：HTTP 调用 SGLang 服务器，做了 `update_weights_from_disk` 让训练端权重同步到推理端

返回结构 `RolloutResult` 包含：

```python
output_ids       # [N, P+R] 完整序列
completion_ids   # [N, R]   仅 response
per_token_logps  # [N, R]   旧策略 logπ_old(a|s)
completions      # List[str]
prompt_lens      # [N]
completion_mask  # [N, R]   有效位置 mask
```

`per_token_logps` 是重要性采样的分母，必须在 rollout 时记录。

### 9.2 Reward 模型（PPO/GRPO 共用）

代码：`trainer/trainer_utils.py:160-177`

```python
class LMForRewardModel:
    @torch.no_grad()
    def get_score(self, messages, response):
        # 把多轮 messages 拼成 history + 最后 query
        # 然后调外部 reward 模型 (默认 internlm2-1_8b-reward)
        score = self.model.get_score(self.tokenizer, eval_messages)
        return max(min(score, 3.0), -3.0)        # 截断到 [-3, 3] 防异常值
```

### 9.3 检查点保存（所有阶段共用）

代码：`trainer/trainer_utils.py:63-116`（`lm_checkpoint`）

两份文件：

1. **`{weight}_{hidden}.pth`**：纯权重，转 FP16 → CPU。**推理用**。
2. **`{weight}_{hidden}_resume.pth`**：完整训练状态（含 optimizer / scaler / scheduler / step / wandb_id）。**断点续训用**。

保存时关键三行：

```python
raw_model = model.module if isinstance(model, DistributedDataParallel) else model    # 剥 DDP
raw_model = getattr(raw_model, '_orig_mod', raw_model)                                # 剥 torch.compile
state_dict = {k: v.half().cpu() for k, v in raw_model.state_dict().items()}           # FP16 + CPU
```

### 9.4 学习率调度（所有阶段共用）

代码：`trainer/trainer_utils.py:40-41`

```python
def get_lr(current_step, total_steps, lr):
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * current_step / total_steps)))
```

这是个**改进版余弦衰减**：起点 `lr`，终点 `0.1 × lr`（不到 0），中间用 cosine 曲线过渡。

- Pretrain / SFT / DPO 用这个手写函数
- PPO / GRPO 用 `CosineAnnealingLR(eta_min = lr / 10)`，本质相同

### 9.5 错位 1 位的位置索引（PPO/GRPO 共用）

```python
# logp_pos[i, t] = prompt_lens[i] - 1 + t
logp_pos = prompt_lens.unsqueeze(1) - 1 + torch.arange(R, device=device).unsqueeze(0)
```

为什么 `-1`？因为 logits 预测的是**下一个** token：response 第 0 个 token 由 prompt 最后一位的 logits 预测，所以要左移 1 位。

```
prompt:  [p0, p1, ..., p_{P-1}]       length P
output:  [p0, p1, ..., p_{P-1}, r0, r1, ..., r_{R-1}]
logits:  [l0, l1, ..., l_{P-1}, l_P, l_{P+1}, ...]
                                ↑
                            预测 r0 用的是 l_{P-1}（即位置 prompt_len-1）
```

所以 `logp_pos[i, 0] = prompt_lens[i] - 1`、`logp_pos[i, t] = prompt_lens[i] - 1 + t`。

---

## 十、总结：一句话记住每个阶段

1. **Pretrain**：用所有 token 学语言建模，CE loss 全部参与。
2. **SFT**：只用 assistant 段学 CE loss，用 chat_template 把对话渲染成字符串。
3. **DPO**：离线偏好对，loss 是 chosen/rejected 的 (logπ/logπref) 差的 sigmoid 对数似然——**不需要 reward，也不需要 rollout**。
4. **PPO**：在线 rollout + reward 模型 + Critic（GAE 估优势）+ 双 Clip + KL 早停。完整体，**显存大户**。
5. **GRPO**：在线 rollout + reward 模型 + 组内 Z-Score 替代 Critic + Clip + Schulman k₂ KL。**显存友好版 PPO**。

把这五个阶段串起来，你就理解了"从 raw text 到 ChatGPT-style 助手"的完整训练管线。

---

## 参考文档

- [pretrain_deep_dive.md](pretrain_deep_dive.md)：混合精度 / 梯度累积 / scaler 细节
- [grpo_deep_dive.md](grpo_deep_dive.md)：GRPO 公式与 train_grpo.py 逐行对照
- [ppo_algorithm_deep_dive.md](ppo_algorithm_deep_dive.md)：GAE 完整推导、KL 估计器、PPO-Clip 几何分析
- [ppo_response_variables.md](ppo_response_variables.md)：response 相关变量的 mask / 索引详解
- [ppo_reward_model_explained.md](ppo_reward_model_explained.md)：reward 模型如何融入 RLHF
- [inference_deep_dive.md](inference_deep_dive.md)：generate 流程与采样策略
- [LEARNING_PATH.md](../LEARNING_PATH.md)：推荐学习顺序

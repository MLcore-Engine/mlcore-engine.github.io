---
title: "MiniMind 的 DP、TP、PP 与 EP"
weight: 40
---

# TP / PP / DP / EP 并行切分深度讲解

> 这篇文档用 MiniMind 的真实模型结构来理解四类常见并行技术：
>
> - `DP` / `DDP`：数据并行。当前训练脚本已经实现。
> - `TP`：张量并行。把一个大矩阵或一个大 attention head 组切到多张卡。
> - `PP`：流水线并行。把 Transformer 层按深度切成多个阶段。
> - `EP`：专家并行。把 MoE 的不同 expert 放到不同设备。
>
> MiniMind 当前代码只真正落地了 DDP。TP、PP、EP 在本文中作为“如何理解”和“如果要扩展 MiniMind 应该怎么设计”的技术方案讲解，不代表当前仓库已经实现这些能力。

---

## 目录

1. [先把 MiniMind 的单卡计算说清楚](#1-先把-minimind-的单卡计算说清楚)
2. [并行切分到底在切什么](#2-并行切分到底在切什么)
3. [DP / DDP：复制模型，切数据](#3-dp--ddp复制模型切数据)
4. [TP：切一个层内部的矩阵乘法](#4-tp切一个层内部的矩阵乘法)
5. [PP：切 Transformer 层深度](#5-pp切-transformer-层深度)
6. [EP：切 MoE experts](#6-ep切-moe-experts)
7. [四种并行如何组合](#7-四种并行如何组合)
8. [如果 MiniMind 要扩展 TP / PP / EP，应该怎么设计](#8-如果-minimind-要扩展-tp--pp--ep应该怎么设计)
9. [常见误区和一句话心智模型](#9-常见误区和一句话心智模型)

---

## 1. 先把 MiniMind 的单卡计算说清楚

理解并行之前，必须先理解“不并行时一个 token 到底经过了什么”。并行技术没有改变数学目标，只是把同一份计算拆给多张卡。

MiniMind 的核心代码在 `[model/model_minimind.py](../model/model_minimind.py)`：

```python
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    def __init__(self, config):
        self.model = MiniMindModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.model.embed_tokens.weight = self.lm_head.weight
```

默认配置来自 `MiniMindConfig`：


| 符号    | MiniMind 配置           | 值      |
| ----- | --------------------- | ------ |
| `V`   | `vocab_size`          | `6400` |
| `H`   | `hidden_size`         | `768`  |
| `L`   | `num_hidden_layers`   | `8`    |
| `Aq`  | `num_attention_heads` | `8`    |
| `Akv` | `num_key_value_heads` | `4`    |
| `Dh`  | `head_dim`            | `96`   |
| `I`   | `intermediate_size`   | `2432` |
| `E`   | `num_experts`         | `4`    |
| `K`   | `num_experts_per_tok` | `1`    |


？

```text
I = ceil(hidden_size * pi / 64) * 64
  = ceil(768 * 3.14159 / 64) * 64
  = ceil(37.699...) * 64
  = 38 * 64
  = 2432
```

为什么 `intermediate_size=2432`

### 1.1 Dense MiniMind 的前向路径

对一个 batch：

```text
input_ids: [B, S]
```

单卡前向大致是：

```text
input_ids
  -> embed_tokens              [B, S] -> [B, S, H]
  -> dropout
  -> 8 x MiniMindBlock
       -> RMSNorm
       -> Attention
       -> residual add
       -> RMSNorm
       -> FeedForward / MOEFeedForward
       -> residual add
  -> final RMSNorm             [B, S, H]
  -> lm_head                   [B, S, H] -> [B, S, V]
```

其中一个 dense block：

```python
hidden_states, present = self.self_attn(self.input_layernorm(hidden_states), ...)
hidden_states += residual
hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
```

### 1.2 Attention 的真实形状

MiniMind attention 里的线性层是：

```python
self.q_proj = nn.Linear(H, Aq * Dh, bias=False)    # 768 -> 768
self.k_proj = nn.Linear(H, Akv * Dh, bias=False)   # 768 -> 384
self.v_proj = nn.Linear(H, Akv * Dh, bias=False)   # 768 -> 384
self.o_proj = nn.Linear(Aq * Dh, H, bias=False)    # 768 -> 768
```

前向时：

```text
x:  [B, S, 768]

q_proj(x): [B, S, 768] -> view [B, S, 8, 96]
k_proj(x): [B, S, 384] -> view [B, S, 4, 96]
v_proj(x): [B, S, 384] -> view [B, S, 4, 96]
```

因为 MiniMind 是 GQA，`kv_heads=4`，`q_heads=8`，所以每个 KV head 会被复用到 2 个 query head：

```text
n_rep = q_heads / kv_heads = 8 / 4 = 2

k: [B, S, 4, 96] -> repeat_kv -> [B, S, 8, 96]
v: [B, S, 4, 96] -> repeat_kv -> [B, S, 8, 96]
```

然后 attention 得到：

```text
attn_output: [B, S, 8, 96] -> reshape [B, S, 768]
o_proj:      [B, S, 768] -> [B, S, 768]
```

### 1.3 FFN / SwiGLU 的真实形状

MiniMind 的 dense FFN 是 SwiGLU：

```python
self.gate_proj = nn.Linear(H, I, bias=False)  # 768 -> 2432
self.up_proj   = nn.Linear(H, I, bias=False)  # 768 -> 2432
self.down_proj = nn.Linear(I, H, bias=False)  # 2432 -> 768

return down_proj(act(gate_proj(x)) * up_proj(x))
```

真实形状：

```text
x:               [B, S, 768]
gate_proj(x):    [B, S, 2432]
up_proj(x):      [B, S, 2432]
elementwise *:   [B, S, 2432]
down_proj(...):  [B, S, 768]
```

### 1.4 MoE MiniMind 的真实形状

当 `use_moe=True` 时，每个 block 的 `mlp` 从 `FeedForward` 变成 `MOEFeedForward`：

```python
self.gate = nn.Linear(H, E, bias=False)  # 768 -> 4
self.experts = nn.ModuleList([
    FeedForward(config, intermediate_size=config.moe_intermediate_size)
    for _ in range(E)
])
```

前向逻辑：

```text
x:       [B, S, 768]
x_flat:  [B*S, 768]
gate:    [B*S, 768] -> [B*S, 4]
softmax: [B*S, 4]
topk:    每个 token 选 top-1 expert
expert:  只把属于某个 expert 的 token 喂给这个 expert
y:       [B*S, 768] -> [B, S, 768]
```

注意：MiniMind 当前实现中，4 个 experts 都在同一个进程的 `ModuleList` 里。它是 MoE 结构，但还不是 EP。EP 要把 experts 分散到不同 rank 上，并增加 token dispatch / all-to-all 通信。

### 1.5 参数量拆解

这里用默认 `minimind-3` 配置手算一次，后面所有并行例子都会用这些数字。

#### Dense 参数量

Embedding 和 `lm_head` 权重绑定：

```text
V * H = 6400 * 768 = 4,915,200 = 4.92M
```

每层 attention 线性层：

```text
q_proj: 768 * 768 = 589,824
k_proj: 768 * 384 = 294,912
v_proj: 768 * 384 = 294,912
o_proj: 768 * 768 = 589,824

attention total = 1,769,472 = 1.77M
```

每层 FFN：

```text
gate_proj: 768 * 2432 = 1,867,776
up_proj:   768 * 2432 = 1,867,776
down_proj: 2432 * 768 = 1,867,776

ffn total = 5,603,328 = 5.60M
```

每层几个 RMSNorm 参数很少：

```text
input_layernorm:           768
post_attention_layernorm:  768
q_norm:                    96
k_norm:                    96

norm total per layer = 1,728
```

Dense 总量近似：

```text
embedding/lm_head tied: 4,915,200
8 layers * (1,769,472 + 5,603,328 + 1,728)
final norm: 768

total = 63,912,192 = 63.91M
```

这和 README 里的 `minimind-3 | 64M` 对齐。

#### MoE 参数量

每个 expert 本质上就是一个 FFN：

```text
one expert = 5,603,328 = 5.60M
```

每层 MoE 额外有 router：

```text
router: 768 * 4 = 3,072
```

每层 MoE block 的总参数：

```text
attention:       1,769,472
4 experts:       4 * 5,603,328 = 22,413,312
router:          3,072
norms:           1,728

moe block total = 24,187,584 = 24.19M
```

MoE 总参数：

```text
embedding/lm_head tied: 4,915,200
8 layers * 24,187,584
final norm: 768

total = 198,416,640 = 198.42M
```

每个 token 只激活 top-1 expert，所以激活参数近似：

```text
embedding/lm_head tied: 4,915,200
8 layers * (attention + router + 1 expert + norms)
final norm

active total = 63,936,768 = 63.94M
```

这和 README 的 `minimind-3-moe | 198M-A64M` 对齐。

---

## 2. 并行切分到底在切什么

先给四个词一个精确但好记的定义。


| 并行       | 切分对象      | 每张卡持有哪些参数  | 每张卡处理哪些数据                 | 主要通信                                 |
| -------- | --------- | ---------- | ------------------------- | ------------------------------------ |
| DP / DDP | batch     | 完整模型副本     | 不同样本                      | 梯度 all-reduce                        |
| TP       | 层内张量 / 矩阵 | 某些矩阵的一部分   | 通常同一批 token               | concat / all-reduce / reduce-scatter |
| PP       | 层深度       | 连续几层       | micro-batch 流水流过各 stage   | stage 间激活和梯度点对点发送                    |
| EP       | experts   | 部分 experts | 被路由到本 rank expert 的 token | token all-to-all dispatch / combine  |


一句话：

```text
DP 切数据。
TP 切矩阵。
PP 切层。
EP 切专家。
```

这四种并行可以组合。比如 64 张卡可以逻辑上排成：

```text
dp_size=4, pp_size=4, tp_size=4, ep_size=1
总卡数 = 4 * 4 * 4 * 1 = 64
```

或者 MoE 训练时：

```text
dp_size=2, pp_size=4, tp_size=2, ep_size=4
总卡数 = 2 * 4 * 2 * 4 = 64
```

但组合前必须先分别理解每个并行维度的“数学切口”。

---

## 3. DP / DDP：复制模型，切数据

DP 是最直观的并行方式：每张卡都有完整模型，每张卡吃不同 batch 分片，反向之后把梯度平均。

当前训练脚本使用的是 PyTorch `DistributedDataParallel`，也就是 DDP。

### 3.1 当前 DDP 路径

README 里给出的多卡启动方式：

```bash
torchrun --nproc_per_node N train_xxx.py
```

以 `trainer/train_pretrain.py` 为例：

```python
local_rank = init_distributed_mode()
if dist.is_initialized():
    args.device = f"cuda:{local_rank}"
```

`init_distributed_mode` 在 `trainer/trainer_utils.py`：

```python
def init_distributed_mode():
    if int(os.environ.get("RANK", -1)) == -1:
        return 0

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank
```

数据集部分：

```python
train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
```

模型包装：

```python
if dist.is_initialized():
    model = DistributedDataParallel(model, device_ids=[local_rank])
```

所以 DDP 链路是：

```text
torchrun
  -> 每张卡启动一个 Python 进程
  -> 环境变量 RANK / LOCAL_RANK / WORLD_SIZE 生效
  -> init_process_group("nccl")
  -> 每个进程加载完整 MiniMind 模型
  -> DistributedSampler 让不同 rank 读不同数据
  -> DDP 包装模型
  -> backward 时 DDP 自动做梯度 all-reduce
```

### 3.2 DDP 前向和反向过程

假设有 4 张 GPU，global batch 是 128，每卡 micro batch 是 32。

```text
rank0: input_ids[0:32]
rank1: input_ids[32:64]
rank2: input_ids[64:96]
rank3: input_ids[96:128]
```

每张卡都有完整的 64M dense MiniMind：

```text
rank0: full model theta
rank1: full model theta
rank2: full model theta
rank3: full model theta
```

各 rank 独立前向：

```text
loss0 = CE(model(input0), labels0)
loss1 = CE(model(input1), labels1)
loss2 = CE(model(input2), labels2)
loss3 = CE(model(input3), labels3)
```

各 rank 独立反向，得到本地梯度：

```text
grad0 = d loss0 / d theta
grad1 = d loss1 / d theta
grad2 = d loss2 / d theta
grad3 = d loss3 / d theta
```

DDP 自动把梯度平均：

```text
grad = (grad0 + grad1 + grad2 + grad3) / 4
```

然后每张卡都用相同的 `grad` 更新自己的完整参数：

```text
theta <- AdamW(theta, grad)
```

更新后所有 rank 的参数仍然一致。

### 3.3 DDP 和梯度累积的关系

MiniMind 训练循环里：

```python
loss = res.loss + res.aux_loss
loss = loss / args.accumulation_steps
scaler.scale(loss).backward()

if step % args.accumulation_steps == 0:
    scaler.unscale_(optimizer)
    clip_grad_norm_(...)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
```

默认：

```text
batch_size = 32
accumulation_steps = 8
```

如果是 4 卡 DDP，则一次 optimizer step 的等效 batch：

```text
global_batch = batch_size * accumulation_steps * dp_size
             = 32 * 8 * 4
             = 1024
```

这里的 `batch_size` 是每个进程每次看到的 micro batch。DDP 把数据并行维度扩大，梯度累积把时间维度上的多个 micro batch 合并。

还有一个容易忽略的工程细节：MiniMind 当前训练循环没有使用 DDP 的 `no_sync()` 包住累积中的前几个 backward，所以 DDP 会在每个 micro-step 的 `backward()` 中同步梯度。`loss / accumulation_steps` 保证累积后的梯度数值等价于大 batch 平均，但它本身并不减少 DDP 同步次数。如果未来想减少通信，可以在非更新步使用 `model.no_sync()`，只在最后一个累积步同步。

### 3.4 DDP 切了什么，没有切什么

DDP 切的是数据，不切模型。

对 MiniMind dense：

```text
每张卡都有完整 63.91M 参数。
每张卡都执行完整 8 层。
每张卡都保存完整 optimizer state。
```

对 MiniMind MoE：

```text
每张卡都有完整 198.42M 总参数。
每张卡都有全部 4 个 experts。
每张卡都执行本 rank batch 中 token 选中的 experts。
```

因此 DDP 的优点是简单、稳定、吞吐提升明显；缺点是当模型本身大到单卡放不下时，DDP 解决不了。

### 3.5 DDP 的通信量直觉

DDP 的主要通信是梯度同步。

Dense MiniMind 参数约 63.91M。如果使用 bf16，参数本身约：

```text
63.91M * 2 bytes = 127.82 MB
```

每次 backward 时，DDP 需要同步约同等规模的梯度。实际 DDP 会做 bucket 化和 overlap，不是一次性同步一个巨大 tensor；如果配合 `no_sync()` 做梯度累积，也可以把同步推迟到累积窗口的最后一步。心智模型可以先记成：

```text
每次需要跨卡同步时，要平均一整份模型梯度。
```

MoE MiniMind 参数约 198.42M，DDP 梯度同步量也更大。即使 top-1 激活参数只有约 64M，DDP 仍然要让所有参数在各 rank 上保持一致。MiniMind 当前 MoE 为了避免某个 expert 没被选中导致 DDP 梯度缺失，还在代码里加入了：

```python
y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
```

这行的意义是：某个 expert 本 batch 没有 token，也让它以零梯度参与计算图，避免 DDP 报“有参数没有梯度”的同步问题。

---

## 4. TP：切一个层内部的矩阵乘法

TP，也叫 tensor parallelism。它解决的是“单层矩阵太大，一张卡放不下或算不过来”的问题。

Transformer 里最重的计算几乎都来自 `Linear`：

```text
y = x @ W.T
```

PyTorch 的 `nn.Linear(in_features, out_features)` 存储：

```text
W.shape = [out_features, in_features]
```

所以 TP 的本质是把 `W` 切开。

常见切法有两种：

```text
Column Parallel: 按 out_features 切，输出维切分，最后 concat。
Row Parallel:    按 in_features 切，输入维切分，最后 all-reduce 求和。
```

这里的 column / row 是按数学矩阵乘法的习惯说的。落到 PyTorch 的 `weight=[out,in]` 时，容易和“第 0 维、第 1 维”混淆。记结果更稳：

```text
Column Parallel 让每卡算一部分输出特征。
Row Parallel 让每卡消耗一部分输入特征，输出需要求和。
```

### 4.1 玩具例子：Column Parallel 为什么需要 concat

假设：

```text
x = [1, 2, 3, 4]
```

一个 `Linear(4, 4)` 的权重：

```text
W = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
]
```

完整计算：

```text
y = x @ W.T = [1, 2, 3, 4]
```

现在 `tp_size=2`，按输出维切：

```text
rank0 保存 W0:
[
  [1, 0, 0, 0],
  [0, 1, 0, 0],
]

rank1 保存 W1:
[
  [0, 0, 1, 0],
  [0, 0, 0, 1],
]
```

每个 rank 都拿完整输入 `x`：

```text
rank0: y0 = x @ W0.T = [1, 2]
rank1: y1 = x @ W1.T = [3, 4]
```

最后把输出维拼起来：

```text
concat([y0, y1]) = [1, 2, 3, 4]
```

Column Parallel 的通信点：

```text
前向：如果下一层需要完整输出，就 all-gather / concat。
反向：对输入 x 的梯度需要跨 rank 求和，因为每个输出分片都会对同一个完整 x 产生一份梯度贡献。
```

### 4.2 玩具例子：Row Parallel 为什么需要 all-reduce

还是：

```text
x = [1, 2, 3, 4]
```

换一个权重：

```text
W = [
  [1, 1, 1, 1],
  [2, 2, 2, 2],
]
```

完整计算：

```text
y1 = 1+2+3+4 = 10
y2 = 2*(1+2+3+4) = 20
y = [10, 20]
```

现在 `tp_size=2`，按输入维切：

```text
rank0 负责输入前两维:
x0 = [1, 2]
W0 = [
  [1, 1],
  [2, 2],
]

rank1 负责输入后两维:
x1 = [3, 4]
W1 = [
  [1, 1],
  [2, 2],
]
```

各自算部分和：

```text
rank0: p0 = x0 @ W0.T = [3, 6]
rank1: p1 = x1 @ W1.T = [7, 14]
```

完整输出不是 concat，而是求和：

```text
y = p0 + p1 = [10, 20]
```

这个求和在多卡上就是 all-reduce：

```text
all_reduce_sum([3, 6], [7, 14]) = [10, 20]
```

Row Parallel 的通信点：

```text
前向：输出需要 all-reduce 求和。
反向：如果上一层输出已经按输入维分片，反向可以对应分片传回。
```

### 4.3 MiniMind Attention 里的 TP 切法

MiniMind attention：

```text
q_proj: 768 -> 768
k_proj: 768 -> 384
v_proj: 768 -> 384
o_proj: 768 -> 768
```

最自然的 TP 切法：

```text
q_proj/k_proj/v_proj: Column Parallel，按 head 切输出。
o_proj:               Row Parallel，吃每卡 attention 输出分片，最后 all-reduce。
```

#### tp_size=2

完整配置：

```text
q_heads = 8
kv_heads = 4
head_dim = 96
```

切成 2 份：

```text
每卡 q_heads = 8 / 2 = 4
每卡 kv_heads = 4 / 2 = 2
每卡 q 输出维 = 4 * 96 = 384
每卡 k/v 输出维 = 2 * 96 = 192
```

权重形状：

```text
q_proj full weight: [768, 768]
rank0 q_proj shard: [384, 768]
rank1 q_proj shard: [384, 768]

k_proj full weight: [384, 768]
rank0 k_proj shard: [192, 768]
rank1 k_proj shard: [192, 768]

v_proj full weight: [384, 768]
rank0 v_proj shard: [192, 768]
rank1 v_proj shard: [192, 768]
```

每卡前向：

```text
x: [B, S, 768]  # 每个 TP rank 都有完整 x

rank0:
  q0: [B, S, 384] -> [B, S, 4, 96]
  k0: [B, S, 192] -> [B, S, 2, 96]
  v0: [B, S, 192] -> [B, S, 2, 96]
  repeat_kv: [B, S, 2, 96] -> [B, S, 4, 96]
  attention0: [B, S, 4, 96] -> reshape [B, S, 384]

rank1:
  同理处理另外 4 个 q heads 和 2 个 kv heads
```

然后 `o_proj` 做 Row Parallel：

```text
o_proj full:  [768 -> 768], weight [768, 768]
rank0 shard:  输入 384 维，输出 768 维，weight [768, 384]
rank1 shard:  输入 384 维，输出 768 维，weight [768, 384]
```

每卡得到一份部分输出：

```text
rank0 partial: [B, S, 768]
rank1 partial: [B, S, 768]
```

all-reduce 求和：

```text
attn_out = partial0 + partial1
```

得到完整：

```text
attn_out: [B, S, 768]
```

#### tp_size=4

```text
每卡 q_heads = 8 / 4 = 2
每卡 kv_heads = 4 / 4 = 1
每卡 q 输出维 = 2 * 96 = 192
每卡 k/v 输出维 = 1 * 96 = 96
```

权重：

```text
q_proj shard: [192, 768]
k_proj shard: [96, 768]
v_proj shard: [96, 768]
o_proj shard: [768, 192]
```

这个切法要求：

```text
q_heads % tp_size == 0
kv_heads % tp_size == 0
```

MiniMind 默认 `kv_heads=4`，所以 attention head 维度上的纯 TP 最大自然切到 `tp_size=4`。如果 `tp_size=8`，每卡只有 0.5 个 KV head，不成立。要支持更大 TP，需要更复杂的 KV 复制、分组或修改 attention parallel 策略。

### 4.4 MiniMind FFN 里的 TP 切法

SwiGLU：

```text
gate_proj: 768 -> 2432
up_proj:   768 -> 2432
down_proj: 2432 -> 768
```

经典切法：

```text
gate_proj: Column Parallel
up_proj:   Column Parallel
down_proj: Row Parallel
```

为什么这样切？

因为 `gate_proj` 和 `up_proj` 的输出要逐元素相乘：

```text
act(gate_proj(x)) * up_proj(x)
```

如果二者都按相同的中间维 `I` 切，则每卡可以在本地完成乘法。

#### tp_size=2

```text
I = 2432
每卡中间维 = 2432 / 2 = 1216
```

权重：

```text
gate_proj full: [2432, 768]
rank0 gate:     [1216, 768]
rank1 gate:     [1216, 768]

up_proj full:   [2432, 768]
rank0 up:       [1216, 768]
rank1 up:       [1216, 768]

down_proj full: [768, 2432]
rank0 down:     [768, 1216]
rank1 down:     [768, 1216]
```

每卡：

```text
rank0:
  g0 = gate0(x)              [B, S, 1216]
  u0 = up0(x)                [B, S, 1216]
  z0 = silu(g0) * u0         [B, S, 1216]
  p0 = down0(z0)             [B, S, 768]

rank1:
  g1/u1/z1/p1 同理
```

完整 FFN 输出：

```text
ffn_out = p0 + p1
```

也就是 `down_proj` 后 all-reduce。

#### tp_size=4

```text
每卡中间维 = 2432 / 4 = 608
```

权重：

```text
gate/up shard: [608, 768]
down shard:    [768, 608]
```

注意 `2432` 不只可以被 2 和 4 整除，也可以被 8 整除：

```text
2432 / 8 = 304
```

所以 MiniMind FFN 维度不是 TP 的瓶颈，attention 的 `kv_heads=4` 才是 head 切分时更硬的限制。

### 4.5 `lm_head` 和 vocab parallel

MiniMind 的 `lm_head`：

```text
lm_head: 768 -> 6400
```

如果 `tp_size=2`，可以按 vocab 维切：

```text
rank0: vocab ids [0, 3200),    weight [3200, 768]
rank1: vocab ids [3200, 6400), weight [3200, 768]
```

每卡输出：

```text
rank0 logits0: [B, S, 3200]
rank1 logits1: [B, S, 3200]
```

推理时如果要采样完整 vocab，通常需要 gather 完整 logits：

```text
logits = concat(logits0, logits1)  # [B, S, 6400]
```

训练时算 cross entropy 可以更省通信：不用先 gather 完整 logits，而是用 `vocab_parallel_cross_entropy` 这类并行 CE：

```text
每卡只保留本地 vocab logits
跨卡 all-reduce 得到全局 logsumexp
只有 label 命中本卡 vocab 范围时，本卡取 target logit
最后组合出全局 CE loss
```

MiniMind 当前代码里使用的是普通：

```python
F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
```

如果实现 vocab TP，需要替换这部分 loss 计算。

### 4.6 Embedding 的 TP

因为 MiniMind tie 了 embedding 和 `lm_head`：

```python
self.model.embed_tokens.weight = self.lm_head.weight
```

如果 `lm_head` 按 vocab 切，embedding 最自然也按 vocab 切。

输入 token id 查表时：

```text
rank0 只持有 vocab [0, 3200)
rank1 只持有 vocab [3200, 6400)
```

每个 rank 对不属于自己的 token 输出 0，然后 all-reduce 求和得到完整 embedding：

```text
rank0 local_embed + rank1 local_embed = full_embed
```

例子：

```text
input_ids = [12, 5000]

rank0:
  token 12 命中，输出 embedding[12]
  token 5000 不命中，输出 0

rank1:
  token 12 不命中，输出 0
  token 5000 命中，输出 embedding[5000]

all_reduce_sum 后:
  [embedding[12], embedding[5000]]
```

### 4.7 TP 的反向过程

TP 前向做了 concat 或 all-reduce，反向时会出现对应的逆向通信。

以 FFN 为例：

```text
gate/up: Column Parallel
down:    Row Parallel
```

前向：

```text
x replicated on all TP ranks
gate/up 各自产生中间维分片
down 各自产生 [B,S,H] partial
all_reduce sum 得到完整 ffn_out
```

反向：

```text
d ffn_out 会广播/同步到各 rank 的 partial 输出
每个 rank 计算自己 down shard 的梯度
每个 rank 继续反传到自己中间维分片
gate/up 各自计算 shard 梯度
对输入 x 的梯度来自多个 shard，需要求和
```

直觉上：

```text
切输出的层：输出要拼，输入梯度要加。
切输入的层：输出要加，输入梯度自然是分片。
```

### 4.8 TP 的优缺点

优点：

```text
1. 单层参数和计算被切开，可以训练更宽的模型。
2. Attention heads 和 FFN 中间维很适合 TP。
3. 对 batch size 要求不高，即使 batch 小也能用多卡算一个样本。
```

缺点：

```text
1. 层内通信频繁，网络带宽和延迟很关键。
2. 需要改模型层实现，不能只套 DDP。
3. 有整除约束，例如 q_heads、kv_heads、intermediate_size、vocab_size。
4. 普通 loss 可能要替换成并行版本，例如 vocab_parallel_cross_entropy。
```

对 MiniMind 的结论：

```text
MiniMind dense 只有约 64M 参数，单卡完全能放下，因此 TP 不是必要条件。
但用 MiniMind 学 TP 很合适，因为 q/k/v/o、SwiGLU、lm_head 都是标准 Transformer 切分点。
```

---

## 5. PP：切 Transformer 层深度

PP，也叫 pipeline parallelism。它切的不是层内矩阵，而是模型深度。

MiniMind 有 8 层：

```python
self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(8)])
```

PP 就是把这 8 层分到不同 stage。

### 5.1 pp_size=2 的层切分

最简单：

```text
stage0 / rank0:
  embed_tokens
  layers 0,1,2,3

stage1 / rank1:
  layers 4,5,6,7
  final norm
  lm_head
  loss
```

前向：

```text
rank0:
  input_ids -> hidden_states after layer3
  send hidden_states to rank1

rank1:
  recv hidden_states
  run layer4..layer7
  run norm + lm_head
  compute loss
```

反向：

```text
rank1:
  backward from loss to input activation of stage1
  send activation gradient back to rank0

rank0:
  recv gradient
  backward through layer3..layer0 and embedding
```

### 5.2 为什么 PP 需要 micro-batch

如果只有一个 batch，pp_size=2 的时间线是：

```text
time0: stage0 forward, stage1 idle
time1: stage1 forward, stage0 idle
time2: stage1 backward, stage0 idle
time3: stage0 backward, stage1 idle
```

空闲太多。PP 要把一个大 batch 切成多个 micro-batch，让它们像流水线一样流动。

假设：

```text
pp_size = 2
micro_batches = 4
```

用 `F0(m0)` 表示 stage0 对 micro-batch0 做 forward，`B1(m0)` 表示 stage1 对 micro-batch0 做 backward。

一种简单的 GPipe 风格时间线：


| 时间片 | stage0 | stage1 |
| --- | ------ | ------ |
| 0   | F0(m0) | idle   |
| 1   | F0(m1) | F1(m0) |
| 2   | F0(m2) | F1(m1) |
| 3   | F0(m3) | F1(m2) |
| 4   | idle   | F1(m3) |
| 5   | idle   | B1(m3) |
| 6   | B0(m3) | B1(m2) |
| 7   | B0(m2) | B1(m1) |
| 8   | B0(m1) | B1(m0) |
| 9   | B0(m0) | idle   |


这个表的重点：

```text
1. 前向阶段先填满流水线。
2. 中间 stage0 和 stage1 可以同时忙。
3. 开头和结尾仍然有 idle，这叫 pipeline bubble。
4. micro_batches 越多，bubble 占比越小。
```

更高级的 1F1B 调度会在填满后交替 forward/backward，减少激活占用，但理解 PP 时可以先用上面这个表。

### 5.3 pp_size=4 的 MiniMind 切分

MiniMind 8 层切成 4 段很自然：

```text
stage0: embed + layers 0,1
stage1: layers 2,3
stage2: layers 4,5
stage3: layers 6,7 + norm + lm_head + loss
```

每个 stage 有 2 层，负载比较均衡。但注意 `embed/lm_head` 在首尾，会让 stage0 和 stage3 稍重。

因为 MiniMind tie 了 embedding 和 `lm_head`，PP 下会遇到一个设计选择：

```text
选择 A：stage0 持有 embedding，stage3 持有 lm_head，打破物理上的 weight tying，用同步机制保持一致。
选择 B：把 embedding 和 lm_head 放同一 stage，但会影响切分均衡。
选择 C：用分布式参数共享或远程引用，复杂度更高。
```

对教学文档而言，先记住：

```text
PP 切层时，embedding/lm_head/tied weight 是需要专门处理的边界问题。
```

### 5.4 PP 的通信内容

PP 不同步整层梯度，也不切矩阵。它通信的是 stage 边界的 activation 和 activation gradient。

pp_size=2 时，边界在 layer3 和 layer4 之间：

```text
activation shape: [micro_B, S, H]
```

如果：

```text
micro_B = 8
S = 340
H = 768
dtype = bf16 = 2 bytes
```

一次边界 activation 大小：

```text
8 * 340 * 768 * 2 bytes
= 4,177,920 bytes
= 3.98 MB
```

前向要 send 一次 activation，反向要 send 一次 activation gradient。micro-batch 越多，发送次数越多，但每次更小。

### 5.5 PP 的参数量分配

Dense MiniMind 每层大约：

```text
attention 1.77M + FFN 5.60M + norms = 7.37M
```

pp_size=2：

```text
stage0: embedding 4.92M + 4 layers * 7.37M = 34.41M
stage1: 4 layers * 7.37M + final norm + lm_head tied/view = 29.50M 或另算 lm_head
```

如果打破 tying，把 `lm_head` 独立算到 stage1，则：

```text
stage1: 29.50M + 4.92M = 34.42M
```

pp_size=4：

```text
stage0: embedding + 2 layers ≈ 19.66M
stage1: 2 layers ≈ 14.75M
stage2: 2 layers ≈ 14.75M
stage3: 2 layers + norm/lm_head ≈ 19.67M
```

所以 PP 更适合“模型太深，总参数或激活放不下”的情况。

### 5.6 PP 和 DDP 的区别

DDP：

```text
rank0: 完整 8 层，处理 batch A
rank1: 完整 8 层，处理 batch B
```

PP：

```text
rank0: 只处理 layers 0..3
rank1: 只处理 layers 4..7
同一个样本必须经过 rank0 再经过 rank1
```

DDP 的 rank 是“同事，各自做不同样本”；PP 的 rank 是“流水线工位，接力做同一个样本”。

### 5.7 PP 的优缺点

优点：

```text
1. 可以把很深的模型切开，降低单卡参数和激活压力。
2. 层与层之间通信相对简单，只传 [B,S,H] activation。
3. 对 Transformer 这种重复层结构很自然。
```

缺点：

```text
1. 有 pipeline bubble，micro-batch 太少时利用率差。
2. 代码结构要改成 pipeline engine，普通 for layer in layers 不够。
3. loss、embedding、lm_head、weight tying、checkpoint 保存都要处理 stage 边界。
4. 如果层数少，PP 切太多段会不划算。
```

对 MiniMind 的结论：

```text
MiniMind 默认只有 8 层，PP 的工程收益不大。
但它是理解大模型流水线的好例子，因为 8 层可以清晰切成 2 段或 4 段。
```

---

## 6. EP：切 MoE experts

EP，也叫 expert parallelism。它是 MoE 模型的专用并行方式。

MiniMind-MoE 当前结构：

```text
每层有 4 个 experts。
每个 token 通过 router 选择 top-1 expert。
每个 expert 是一个完整 SwiGLU FFN。
```

当前代码：

```python
scores = F.softmax(self.gate(x_flat), dim=-1)
topk_weight, topk_idx = torch.topk(scores, k=1, dim=-1, sorted=False)

y = torch.zeros_like(x_flat)
for i, expert in enumerate(self.experts):
    mask = (topk_idx == i)
    if mask.any():
        token_idx = mask.any(dim=-1).nonzero().flatten()
        weight = topk_weight[mask].view(-1, 1)
        y.index_add_(0, token_idx, expert(x_flat[token_idx]) * weight)
```

这段逻辑已经有“按专家分桶”的味道，但 experts 都在同一个进程里。EP 会把 experts 分配到不同 rank。

### 6.1 EP 切了什么

假设：

```text
num_experts = 4
ep_size = 4
```

最简单的 expert 分配：

```text
rank0: expert0
rank1: expert1
rank2: expert2
rank3: expert3
```

如果：

```text
ep_size = 2
```

可以：

```text
rank0: expert0, expert1
rank1: expert2, expert3
```

EP 切的是 expert 参数，不切 router，不一定切 attention。router 通常每个 EP rank 都有一份，因为每个 rank 都需要先知道 token 应该去哪里。

### 6.2 EP 前向过程

EP 前向可以拆成 6 步：

```text
1. 每个 rank 对本地 token 运行 router，得到 top-k expert id。
2. 按 expert id 把 token 分桶。
3. all-to-all，把 token 发送到拥有目标 expert 的 rank。
4. 每个 rank 用本地 expert 处理收到的 token。
5. all-to-all，把 expert 输出送回 token 原来的 rank。
6. 按原 token 顺序 scatter/add 回 y。
```

对 top-1 来说，每个 token 只去一个 expert。对 top-2 来说，每个 token 要复制到两个 expert，最后按 routing weight 加权求和。

MiniMind 默认 top-1，所以先看 top-1。

### 6.3 具体 token routing 例子

假设：

```text
B = 2
S = 4
hidden = 768
num tokens = B*S = 8
num_experts = 4
top1
ep_size = 4
```

把 token flatten：

```text
t0 = sample0 position0
t1 = sample0 position1
t2 = sample0 position2
t3 = sample0 position3
t4 = sample1 position0
t5 = sample1 position1
t6 = sample1 position2
t7 = sample1 position3
```

假设 router softmax 后 top-1 结果如下：


| token | top1 expert | routing weight |
| ----- | ----------- | -------------- |
| `t0`  | `expert0`   | `0.70`         |
| `t1`  | `expert2`   | `0.62`         |
| `t2`  | `expert1`   | `0.81`         |
| `t3`  | `expert2`   | `0.55`         |
| `t4`  | `expert3`   | `0.90`         |
| `t5`  | `expert0`   | `0.66`         |
| `t6`  | `expert1`   | `0.58`         |
| `t7`  | `expert2`   | `0.77`         |


ep_size=4，每个 rank 一个 expert：

```text
rank0 owns expert0
rank1 owns expert1
rank2 owns expert2
rank3 owns expert3
```

分桶后：


| 目标 rank | expert  | 收到 tokens    | token tensor shape |
| ------- | ------- | ------------ | ------------------ |
| rank0   | expert0 | `t0, t5`     | `[2, 768]`         |
| rank1   | expert1 | `t2, t6`     | `[2, 768]`         |
| rank2   | expert2 | `t1, t3, t7` | `[3, 768]`         |
| rank3   | expert3 | `t4`         | `[1, 768]`         |


每个 rank 本地计算：

```text
rank0: y0 = expert0([t0, t5]) * [0.70, 0.66]
rank1: y1 = expert1([t2, t6]) * [0.81, 0.58]
rank2: y2 = expert2([t1, t3, t7]) * [0.62, 0.55, 0.77]
rank3: y3 = expert3([t4]) * [0.90]
```

然后把结果送回原来的 token 位置：

```text
y[t0] = rank0 result for t0
y[t1] = rank2 result for t1
y[t2] = rank1 result for t2
y[t3] = rank2 result for t3
y[t4] = rank3 result for t4
y[t5] = rank0 result for t5
y[t6] = rank1 result for t6
y[t7] = rank2 result for t7
```

最后 reshape：

```text
y_flat: [8, 768]
y:      [2, 4, 768]
```

### 6.4 EP 的 all-to-all 是什么

在真实分布式里，每个 rank 一开始都有自己 DP/TP/PP 上下文里的本地 tokens。

假设每个 rank 一开始都有一批 token，其中有些 token 要去别的 rank 的 expert：

```text
rank0 local tokens -> some to expert0, some to expert1, some to expert2, some to expert3
rank1 local tokens -> some to expert0, some to expert1, some to expert2, some to expert3
rank2 local tokens -> ...
rank3 local tokens -> ...
```

all-to-all 的意思是：

```text
每个 rank 都给每个 rank 发一份 token bucket。
每个 rank 也从每个 rank 收一份 token bucket。
```

收到后，rank 才能运行自己拥有的 experts。

这和 DDP 的 all-reduce 不一样：

```text
DDP all-reduce: 大家都有同形状梯度，求平均。
EP all-to-all: 大家发的 token 数量可能不同，按目的地交换数据。
```

### 6.5 EP 的负载均衡和 aux_loss

MoE 的危险是 router 把大部分 token 都送到少数 expert。

例如 8 个 token 都去 expert2：

```text
expert0: 0 token
expert1: 0 token
expert2: 8 tokens
expert3: 0 token
```

这会导致：

```text
1. expert2 所在 rank 计算爆炸，其他 rank 空闲。
2. expert0/1/3 收不到有效训练信号。
3. all-to-all 后 token 分布严重不均衡，吞吐下降。
```

MiniMind 当前用 `aux_loss` 抑制这种情况：

```python
load = F.one_hot(topk_idx, num_experts).float().mean(0)
self.aux_loss = (load * scores.mean(0)).sum() * num_experts * router_aux_loss_coef
```

对上面的 8 token 例子：

```text
top1 = [0,2,1,2,3,0,1,2]

load expert0 = 2/8 = 0.25
load expert1 = 2/8 = 0.25
load expert2 = 3/8 = 0.375
load expert3 = 1/8 = 0.125

load = [0.25, 0.25, 0.375, 0.125]
```

如果平均 router 概率为：

```text
scores.mean(0) = [0.28, 0.22, 0.35, 0.15]
```

那么：

```text
dot = 0.25*0.28 + 0.25*0.22 + 0.375*0.35 + 0.125*0.15
    = 0.0700 + 0.0550 + 0.13125 + 0.01875
    = 0.275

aux_loss = dot * num_experts * router_aux_loss_coef
         = 0.275 * 4 * 5e-4
         = 0.00055
```

这个 loss 很小，但会持续给 router 一个信号：不要只让少数专家吃满。

### 6.6 EP 下参数量如何分摊

MiniMind-MoE 每层：

```text
attention: 1.77M
router:    0.003M
experts:   4 * 5.60M = 22.41M
```

如果 `ep_size=4`，每个 rank 每层只持有 1 个 expert：

```text
expert params per rank per layer = 5.60M
```

但 attention 和 router 是否复制，要看组合方式。

一种简单 EP 设计：

```text
attention replicated across EP ranks
router replicated across EP ranks
experts sharded across EP ranks
```

那每层每 rank 参数近似：

```text
attention 1.77M + router 0.003M + one expert 5.60M = 7.37M
```

这非常接近 dense 每层激活参数。总参数分布在 4 个 EP rank 上，总容量是 198M，但每个 token 只激活一个 expert。

### 6.7 EP 的反向过程

EP 反向和前向的 token 路由相反。

前向：

```text
原 rank token -> all-to-all -> expert rank -> expert output -> all-to-all -> 原 rank
```

反向：

```text
原 rank 上 y 的梯度 -> all-to-all -> expert rank
expert rank 对 expert 参数求梯度，并对输入 token 求梯度
输入 token 梯度 -> all-to-all -> 原 rank
```

router 的梯度来自两部分：

```text
1. routing weight 对主 loss 的影响。
2. aux_loss 对 router scores 的影响。
```

top-1 的 hard routing 中，expert id 的选择本身不可导；通常只让 softmax 概率和被选中 expert 的 weight 接收梯度，再通过 aux_loss 改善负载。MiniMind 当前也是这种简单 top-k routing 风格。

### 6.8 EP 的优缺点

优点：

```text
1. MoE 总参数可以随 experts 增加而扩大，但每个 token 激活计算不同比例增加。
2. expert 参数天然可切，适合把模型容量扩到很大。
3. 和 top-k routing 配合，可以让不同 token 使用不同“子网络”。
```

缺点：

```text
1. all-to-all 通信复杂，token 数量还可能不均匀。
2. router 负载不均会造成某些 rank 忙、某些 rank 闲。
3. 需要 capacity、padding、token 排序、combine weights 等工程细节。
4. 和 TP/PP/DP 组合时 process group 更复杂。
```

对 MiniMind 的结论：

```text
MiniMind-MoE 当前已经有 MoE 数学结构，但不是 EP。
如果 experts 从 4 增加到更多，或者单卡放不下所有 expert，EP 才成为必要设计。
```

---

## 7. 四种并行如何组合

真实大模型训练通常不是只用一种并行，而是组合。

### 7.1 从全局 rank 到四维坐标

假设：

```text
dp_size = 2
pp_size = 2
tp_size = 2
ep_size = 2

world_size = 2 * 2 * 2 * 2 = 16
```

可以把每个 global rank 看成四维坐标：

```text
(dp_rank, pp_rank, tp_rank, ep_rank)
```

例如：

```text
global rank 0  -> (0,0,0,0)
global rank 1  -> (0,0,0,1)
global rank 2  -> (0,0,1,0)
global rank 3  -> (0,0,1,1)
global rank 4  -> (0,1,0,0)
...
global rank 15 -> (1,1,1,1)
```

然后建立不同 process group：

```text
tp_group: 固定 dp_rank、pp_rank、ep_rank，变化 tp_rank。
pp_group: 固定 dp_rank、tp_rank、ep_rank，变化 pp_rank。
ep_group: 固定 dp_rank、pp_rank、tp_rank，变化 ep_rank。
dp_group: 固定 pp_rank、tp_rank、ep_rank，变化 dp_rank。
```

不同通信发生在不同 group：

```text
TP 的 all-reduce 在 tp_group 内。
PP 的 send/recv 在 pp_group 内。
EP 的 all-to-all 在 ep_group 内。
DDP 的梯度 all-reduce 在 dp_group 内。
```

### 7.2 MiniMind 不同阶段适合什么组合

#### 当前仓库实际情况

```text
Dense / MoE 都使用 DDP。
每个 DDP rank 拥有完整模型。
不使用 TP / PP / EP。
```

适合：

```text
模型能放进单卡，希望提升数据吞吐。
```

#### 如果 dense MiniMind 只是教学扩展

可以设计：

```text
dp_size=2, tp_size=2, pp_size=1, ep_size=1
```

含义：

```text
两个 DP 副本。
每个 DP 副本内部用 2 张卡做 TP。
不切 pipeline。
没有 experts。
```

#### 如果 MiniMind 层数变深

比如未来变成 32 层：

```text
dp_size=2, pp_size=4, tp_size=2, ep_size=1
```

含义：

```text
每个 pipeline stage 8 层。
每层内部用 tp_size=2 切 attention/ffn。
外层有 2 份数据并行副本。
```

#### 如果 MiniMind-MoE experts 增多

比如 `num_experts=16`：

```text
dp_size=2, pp_size=1, tp_size=2, ep_size=4
```

含义：

```text
每个 attention/ffn 内部可用 TP。
experts 分布在 4 个 EP rank 上，每 rank 4 个 experts。
外层有 2 份 DP 副本。
```

### 7.3 四种并行的瓶颈对比


| 问题                            | 更适合的并行    | 原因                                 |
| ----------------------------- | --------- | ---------------------------------- |
| batch 很大，模型单卡能放下              | DP        | 复制模型，切数据最简单                        |
| 单层矩阵太宽，单卡算不过来                 | TP        | 切 attention heads 和 FFN 中间维        |
| 层数太深，单卡放不下完整模型                | PP        | 按层切 stage                          |
| MoE experts 太多，单卡放不下全部 expert | EP        | experts 天然可分布                      |
| vocab 太大，lm_head 太重           | TP        | vocab parallel embedding / lm_head |
| MoE token 路由不均                | EP 相关负载均衡 | 需要 aux_loss、capacity、dispatch 优化   |


### 7.4 对一个 token 来说，四种并行分别改变了什么

假设一个 token `t` 输入模型。

DP：

```text
t 只在某一个 DP rank 上计算。
别的 DP rank 处理别的 token。
```

TP：

```text
t 会同时参与一个 TP group 内多张卡的层内计算。
比如 q 的不同 heads 在不同 TP rank 上算。
```

PP：

```text
t 先经过 stage0 的前几层，再被发送到 stage1 的后几层。
```

EP：

```text
t 在 MoE 层会被 router 送到某个 expert rank。
下一层可能又被送到另一个 expert rank。
```

---

## 8. 如果 MiniMind 要扩展 TP / PP / EP，应该怎么设计

本章是设计建议，不是当前代码实现。

目标不是一次性改成 Megatron-LM，而是在 MiniMind 的简洁代码风格下，给出一条可演进路线。

### 8.1 增加并行配置

可以先引入一个独立配置，而不是塞进 `MiniMindConfig`：

```python
@dataclass
class ParallelConfig:
    dp_size: int = 1
    tp_size: int = 1
    pp_size: int = 1
    ep_size: int = 1
    sequence_parallel: bool = False
    vocab_parallel: bool = True
```

并在启动时校验：

```text
world_size == dp_size * tp_size * pp_size * ep_size
q_heads % tp_size == 0
kv_heads % tp_size == 0
intermediate_size % tp_size == 0
vocab_size % tp_size == 0       # 如果启用 vocab parallel
num_hidden_layers % pp_size == 0 或提供手动 layer partition
num_experts % ep_size == 0      # 简单 EP 方案
```

### 8.2 建立 process groups

从 global rank 映射到：

```text
dp_rank, pp_rank, tp_rank, ep_rank
```

然后创建：

```python
parallel_state.dp_group
parallel_state.tp_group
parallel_state.pp_group
parallel_state.ep_group
```

后续所有通信都必须指定 group：

```text
TP all-reduce 用 tp_group。
PP send/recv 用 pp_group。
EP all-to-all 用 ep_group。
DP gradient sync 用 dp_group。
```

当前 MiniMind 的 `init_distributed_mode()` 只初始化了默认 world group。要扩展多维并行，需要再加 group 构建层。

### 8.3 TP 层替换

新增并行线性层：

```python
class ColumnParallelLinear(nn.Module):
    def __init__(self, in_features, out_features, gather_output=False, group=None):
        ...

class RowParallelLinear(nn.Module):
    def __init__(self, in_features, out_features, input_is_parallel=True, group=None):
        ...
```

Attention 替换：

```text
q_proj: ColumnParallelLinear(768, 768, gather_output=False)
k_proj: ColumnParallelLinear(768, 384, gather_output=False)
v_proj: ColumnParallelLinear(768, 384, gather_output=False)
o_proj: RowParallelLinear(768, 768, input_is_parallel=True)
```

同时调整本地 head 数：

```python
self.n_local_heads = config.num_attention_heads // tp_size
self.n_local_kv_heads = config.num_key_value_heads // tp_size
```

FFN 替换：

```text
gate_proj: ColumnParallelLinear(768, 2432, gather_output=False)
up_proj:   ColumnParallelLinear(768, 2432, gather_output=False)
down_proj: RowParallelLinear(2432, 768, input_is_parallel=True)
```

Embedding / lm_head：

```python
class VocabParallelEmbedding(nn.Module):
    ...

class VocabParallelLMHead(nn.Module):
    ...
```

Loss 替换：

```text
普通 F.cross_entropy
  -> vocab_parallel_cross_entropy
```

否则 vocab logits 被切开后，每张卡看不到完整 `V=6400`。

### 8.4 PP 模型包装

MiniMind 当前：

```python
for layer, past_key_value in zip(self.layers, past_key_values):
    hidden_states, present = layer(...)
```

PP 需要把 `layers` 切成本 stage 的局部层：

```python
class PipelineMiniMindStage(nn.Module):
    def __init__(self, config, pp_rank, pp_size):
        self.is_first_stage = pp_rank == 0
        self.is_last_stage = pp_rank == pp_size - 1
        self.local_layers = layers[start:end]
```

stage 行为：

```text
first stage:
  input_ids -> embedding -> local layers -> send hidden

middle stage:
  recv hidden -> local layers -> send hidden

last stage:
  recv hidden -> local layers -> norm -> lm_head -> loss
```

训练需要 pipeline engine：

```text
1. 把 batch 切成 micro-batches。
2. 根据调度表执行 forward send/recv。
3. 在 last stage 计算 loss。
4. 执行 backward send/recv。
5. 所有 micro-batches 累积完再 optimizer step。
```

权重保存也要从“单文件完整 state_dict”升级为：

```text
每个 pp_rank 保存自己的 shard。
或者保存时 gather 成完整权重。
```

### 8.5 EP MoE 替换

新增：

```python
class ExpertParallelMOEFeedForward(nn.Module):
    def __init__(self, config, ep_group):
        self.gate = nn.Linear(H, num_experts, bias=False)
        self.local_experts = experts owned by this ep_rank
```

前向伪代码：

```python
def forward(self, x):
    B, S, H = x.shape
    x_flat = x.view(B * S, H)

    scores = softmax(self.gate(x_flat), dim=-1)
    topk_weight, topk_idx = topk(scores, k=1)

    dispatch = build_token_buckets(x_flat, topk_idx, expert_to_rank)
    recv_tokens, metadata = all_to_all(dispatch, group=ep_group)

    local_outputs = run_local_experts(recv_tokens, metadata)

    combined = all_to_all(local_outputs, reverse=True, group=ep_group)
    y_flat = restore_original_order(combined, topk_weight)

    aux_loss = load_balance_loss(topk_idx, scores)
    return y_flat.view(B, S, H)
```

最小可行版本可以先限制：

```text
num_experts % ep_size == 0
top_k == 1
不做 capacity drop
通过 padding 让 all_to_all_single 输入形状规整
```

之后再扩展：

```text
top-k > 1
expert capacity factor
token permutation kernel
Triton fused grouped GEMM
shared expert
```

### 8.6 DP 与其他并行组合

当引入 TP/PP/EP 后，不应该再把整个模型直接套在默认 world group 的 DDP 上。否则所有 rank 都会被当成数据并行副本，语义错了。

需要让数据并行只发生在 `dp_group`：

```text
同一个 dp_group 内的 rank 拥有相同模型 shard 位置。
例如它们都是 pp_rank=0,tp_rank=1,ep_rank=0，只是 dp_rank 不同。
```

梯度同步：

```text
每个参数只和“同位置 shard”的其他 DP rank 同步。
```

也就是说：

```text
当前 DDP(model) over world group
  -> 未来 DDP(model_shard, process_group=dp_group)
```

### 8.7 推荐演进顺序

如果真的要在 MiniMind 中逐步实现，建议顺序如下：

```text
第 1 步：抽象 parallel_state 和 process groups，但保持 dp_size=world_size，其它 size=1。
第 2 步：实现 TP 的 ColumnParallelLinear / RowParallelLinear，在 dense MiniMind 上跑通 tp_size=2。
第 3 步：实现 vocab parallel lm_head + parallel cross entropy。
第 4 步：实现 PP stage wrapper 和简单 GPipe 调度。
第 5 步：实现 EP top-1 all-to-all MoE。
第 6 步：组合 DP+TP，再组合 DP+TP+PP，最后组合 MoE 的 EP。
```

这样做的原因：

```text
TP 是最贴近现有 Linear 的改造。
PP 需要重写训练调度。
EP 需要 all-to-all 和 token dispatcher，工程细节最多。
```

---

## 9. 常见误区和一句话心智模型

### 9.1 “MoE 就等于 EP”吗？

不是。

MiniMind 当前是 MoE，但不是 EP：

```text
MoE: 模型结构上有 router + experts。
EP:  分布式系统上把 experts 放到不同 rank。
```

当前 MiniMind 的 experts 是：

```python
self.experts = nn.ModuleList([...])
```

都在同一个进程内。

### 9.2 “TP 和 PP 都是模型并行，它们差不多吗？”

不一样。

```text
TP: 一个 Linear 被多卡一起算。
PP: 不同 Transformer 层被不同卡接力算。
```

TP 通信在层内部频繁发生，PP 通信在 stage 边界发生。

### 9.3 “DDP 会降低每张卡的显存吗？”

不会降低模型参数显存。

DDP 每张卡都有完整模型。它能提升吞吐，但不能让单卡放不下的模型突然放下。

如果模型参数太大，要考虑：

```text
TP / PP / EP / ZeRO / FSDP
```

本文只讲 TP / PP / DP / EP。

### 9.4 “TP 下每张卡都看到完整 batch 吗？”

通常是的。

在一个 TP group 内，多张卡合作处理同一批 token，只是每张卡持有不同矩阵分片。

### 9.5 “PP 下 batch size 越大越好吗？”

PP 更关心 micro-batch 数量。

```text
micro_batches 太少：pipeline bubble 大，很多 stage 空闲。
micro_batches 增多：利用率更好，但调度和激活管理更复杂。
```

### 9.6 最后一张总表


| 技术       | 一句话                            | MiniMind 当前状态 | MiniMind 例子                                                   |
| -------- | ------------------------------ | ------------- | ------------------------------------------------------------- |
| DP / DDP | 复制模型，切 batch，平均梯度              | 已实现           | `torchrun` + `DistributedSampler` + `DistributedDataParallel` |
| TP       | 切 `Linear` 矩阵和 attention heads | 未实现           | `q_proj` 按 head 切，`o_proj` all-reduce                         |
| PP       | 切 8 层 Transformer block        | 未实现           | stage0 跑 layers 0-3，stage1 跑 layers 4-7                       |
| EP       | 切 MoE experts                  | 未实现           | expert0..3 分给 4 个 rank，token all-to-all                       |


最终心智模型：

```text
DP 让不同卡看不同样本。
TP 让不同卡算同一层的不同维度。
PP 让不同卡算同一样本的不同层。
EP 让不同卡算同一 MoE 层的不同专家。
```

把这四句话真正吃透，再回头看 MiniMind 的 `Attention`、`FeedForward`、`MOEFeedForward` 和训练脚本里的 DDP 包装，就能把“大模型并行训练”从抽象名词落回具体张量和具体通信。
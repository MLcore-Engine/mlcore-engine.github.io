---
title: "MiniMind 预训练代码深度解析"
weight: 10
---

# 预训练流程详解

本文围绕 MiniMind 的预训练脚本 [`trainer/train_pretrain.py`](../trainer/train_pretrain.py),逐行拆解训练循环里那些"看起来神秘"的代码:**混合精度、梯度累积、梯度裁剪、checkpoint 保存、epoch/step 关系**。每个机制都配具体数字例子,确保读完能在脑子里"跑一遍"。

## 目录

1. [模型从哪里来,forward 返回了什么](#一模型从哪里来forward-返回了什么)
2. [`with autocast_ctx:` 不是 if](#二with-autocast_ctx-不是-if)
3. [`loss / accumulation_steps` 的本质](#三loss--accumulation_steps-的本质)
4. [BOS 后第一个 token 的预测](#四bos-后第一个-token-的预测)
5. [训练时为什么只用 loss,不用 logits/hidden_states](#五训练时为什么只用-loss不用-logitshidden_states)
6. [混合精度训练完整闭环](#六混合精度训练完整闭环)
7. [`scaler.update()` 的动态调整](#七scalerupdate-的动态调整)
8. [Checkpoint 保存 + 显存清理](#八checkpoint-保存--显存清理)
9. [epoch / iter / step 的关系](#九epoch--iter--step-的关系)

---

## 一、模型从哪里来,forward 返回了什么

### 1.1 模型的创建链路

```
train_pretrain.py:133  model, tokenizer = init_model(lm_config, ...)
       ↓
trainer_utils.py:121   model = MiniMindForCausalLM(lm_config)
       ↓
model_minimind.py:234  class MiniMindForCausalLM(PreTrainedModel, ...)
```

`init_model` 的关键三行(`trainer_utils.py:119-131`):

```python
def init_model(lm_config, from_weight='pretrain', ...):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = MiniMindForCausalLM(lm_config)         # 实例化模型类
    if from_weight != 'none':                       # 可选:加载已有权重
        weights = torch.load(weight_path, ...)
        model.load_state_dict(weights, strict=False)
    return model.to(device), tokenizer              # 搬到 GPU
```

`MiniMindForCausalLM` 的内部结构(`model_minimind.py:234-243`):

```python
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    def __init__(self, config):
        self.model = MiniMindModel(config)          # Transformer 主体
        self.lm_head = nn.Linear(hidden_size,
                                vocab_size, bias=False)  # 映射到词表
```

简单说:`model` = **Transformer 主干** + **lm_head 线性层**(预测下一个 token)。

### 1.2 forward 返回什么

看 `forward` 的最后一行(`model_minimind.py:253`):

```python
return MoeCausalLMOutputWithPast(
    loss=loss,
    aux_loss=aux_loss,
    logits=logits,
    past_key_values=past_key_values,
    hidden_states=hidden_states
)
```

`res` 是一个数据容器,有 5 个字段:

| 字段 | 形状/类型 | 含义 | 训练用到 |
|------|----------|------|----------|
| `res.loss` | 标量 tensor | 交叉熵损失(传 labels 时才有) | ✅ |
| `res.aux_loss` | 标量 tensor | MoE 负载均衡损失(非 MoE 为 0) | ✅ |
| `res.logits` | `(B, T, vocab_size)` | 每个位置对每个 token 的打分 | ❌ |
| `res.past_key_values` | tuple | KV cache,推理用 | ❌ |
| `res.hidden_states` | `(B, T, hidden_size)` | 最后一层隐藏状态 | ❌ |

### 1.3 loss 是怎么算的

```python
def forward(self, input_ids, ..., labels=None, **kwargs):
    hidden_states, past_key_values, aux_loss = self.model(input_ids, ...)
    logits = self.lm_head(hidden_states[:, slice_indices, :])
    loss = None
    if labels is not None:
        x = logits[..., :-1, :].contiguous()    # 预测第 1..T-1 个 token
        y = labels[..., 1:].contiguous()        # 真实第 2..T 个 token (错位 1 位)
        loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1),
                               ignore_index=-100)
    return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, ...)
```

**关键:错位一位**。`logits[..., :-1]` 对 `labels[..., 1:]`,因为语言模型是"用前 i 个 token 预测第 i+1 个 token"。`ignore_index=-100` 跳过 padding 位置。

---

## 二、`with autocast_ctx:` 不是 if

### 2.1 常见误解

很多人以为:"如果没开混合精度,`with` 里的代码不执行"——**这是错的**。

`with` 不是 `if`,它是**上下文管理器**:进入代码块前做点准备,退出时做点清理。**代码块本身永远会执行**。

### 2.2 autocast_ctx 的真面目

看 `train_pretrain.py:121`:

```python
autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
```

| 情况 | `autocast_ctx` 是什么 | `with` 块里发生什么 |
|------|---------------------|-------------------|
| 用 CPU | `nullcontext()` — 空上下文 | 代码正常执行,**不开混合精度** |
| 用 GPU | `torch.cuda.amp.autocast(...)` | 代码正常执行,**开启 FP16/BF16** |

`nullcontext` 长这样:

```python
class nullcontext:
    def __enter__(self): pass
    def __exit__(self, *args): pass
```

进入退出都不做事,代码块照样跑。

### 2.3 完整理解

```python
with autocast_ctx:                    # 可能开 FP16,也可能啥也不做
    res = model(input_ids, ...)       # 一定执行
    loss = res.loss + res.aux_loss    # 一定执行
    loss = loss / args.accumulation_steps  # 一定执行

scaler.scale(loss).backward()         # 一定执行
```

**训练步骤永远在跑**,`with` 只控制"里面的算子要不要自动转 FP16"。

---

## 三、`loss / accumulation_steps` 的本质

### 3.1 场景设定

假设要用 batch_size=32 训练,但显存只够 batch_size=8:
- `micro_batch_size = 8`
- `accumulation_steps = 4`
- **等效 batch_size = 8 × 4 = 32**

### 3.2 PyTorch 的两个关键事实

1. **`.backward()` 默认累加梯度**到 `param.grad` 上(不会覆盖)
2. **`nn.CrossEntropyLoss` 默认是 `reduction='mean'`**——loss 已经被除以 batch_size

### 3.3 为什么必须再除以 accumulation_steps

设有 32 个样本,每个样本损失为 `l_1, ..., l_32`。

**情况 A:一次性 batch=32(理想)**

```
loss_big = (l_1 + l_2 + ... + l_32) / 32      ← 除以 32(loss 函数自动做)
loss_big.backward()
梯度 G_big = (g_1 + ... + g_32) / 32
```

**情况 B:4 次 micro-batch=8**

每个 micro-batch 内部也是 `mean`:

```
L1 = (l_1 + ... + l_8) / 8    ← 除以 8,不是 32!
L2 = (l_9 + ... + l_16) / 8
L3 = (l_17 + ... + l_24) / 8
L4 = (l_25 + ... + l_32) / 8
```

如果**直接累加梯度**(不除):

```
G_累加 = g(L1) + g(L2) + g(L3) + g(L4)
      = (g_1+...+g_32) / 8    ← 只除了 8,比大 batch 多 4 倍!
```

**所以要每个 loss 再除以 4**,凑足分母 32:

```
G_累加 = g(L1/4) + g(L2/4) + g(L3/4) + g(L4/4)
      = (g_1+...+g_32) / 32   ← 等于大 batch 的梯度 ✅
```

### 3.4 数学恒等式

$$\text{mean}(l_1, ..., l_{32}) = \frac{1}{4}\sum_{k=1}^{4}\text{mean}(l_{8k-7}, ..., l_{8k})$$

翻译成代码:

```
大batch的loss = (L1 + L2 + L3 + L4) / 4
             = L1/4 + L2/4 + L3/4 + L4/4
```

### 3.5 "平均"发生在哪里

不是某一行代码做的,而是**"分子分母分别累加"完成的**:

- **分子**(梯度求和):`.backward()` 自动累加 → `g1 + g2 + g3 + g4`
- **分母**(除以 N):每次 `loss / accumulation_steps` 提前埋进去

4 步后 `.grad` 里存的就是**平均梯度**。

### 3.6 验证:日志里要乘回去

```python
current_loss = loss.item() * args.accumulation_steps  # 打印时乘回来
```

因为想看的是原始 loss,而不是除完之后的小值。

---

## 四、BOS 后第一个 token 的预测

### 4.1 问题

序列 `[BOS, 我, 是, 机, 器, 人, EOS]`,BOS 之后预测"我"——没有任何上下文,理论上无法预测,loss 会很大。**预训练怎么处理?**

### 4.2 答案:不处理

MiniMind 预训练只屏蔽 pad,不屏蔽 BOS 后的第一个 token(`lm_dataset.py:54`):

```python
labels = input_ids.clone()
labels[input_ids == self.tokenizer.pad_token_id] = -100  # 只屏蔽 PAD
```

错位之后,`BOS→我` 这一对照样算 loss。

### 4.3 为什么不需要处理

**理由 1:在 loss 平均中占比极小**

序列长度 512,这一项 loss 即使是 10,平均下来:

$$\frac{10 + 511 \times 2}{512} \approx 2.016$$

几乎可以忽略。

**理由 2:模型能学到 unigram 先验**

虽然不能精确预测,但模型会学到"常见 token 更可能在开头",逼近 unigram 熵 `H(unigram)`,远小于 `log(vocab_size)`。这是免费的语言先验。

**理由 3:海量位置稀释**

每个序列只有 1 个"开头",但有 T-1 个"上下文充足"的位置。511 倍对比,开头的 loss 被稀释成噪声。

### 4.4 SFT 为什么要 mask

```python
# SFT (lm_dataset.py:88-104)
labels = [-100] * len(input_ids)
# ... 只把 assistant 部分的 token 放回 labels
```

SFT 的目标是"学会回答",不是"复读用户问题",所以要精细 mask。预训练目标是"学语言建模",每个位置都有价值。

---

## 五、训练时为什么只用 loss,不用 logits/hidden_states

### 5.1 数据流是个漏斗

```
hidden_states ──→ logits ──→ loss
   (大)          (中)       (标量)
```

每一步把信息压缩成下一步需要的形式。`loss` 是漏斗最底部的产物,**已经包含了上面所有信息**。

### 5.2 反向传播自动追溯

`loss.backward()` 会沿计算图反向走,自动经过 logits、hidden_states,一直到每个参数:

```
loss.backward()
  ↓
∂loss/∂logits           ← 自动算
  ↓
∂loss/∂hidden_states     ← 自动算
  ↓
∂loss/∂(每个参数)         ← 最终目的
```

**训练代码不需要显式访问中间变量**。

### 5.3 那为什么 forward 还要返回它们

因为 `forward` 服务多种用途:

- **训练**:只用 `loss` + `aux_loss`
- **推理生成**:用 `logits`(采样下一个 token) + `past_key_values`(KV cache 加速)
- **特征提取**:用 `hidden_states`
- **调试/研究**:用 `logits`

主流做法(HuggingFace 风格)是返回完整对象,调用方按需取用。

### 5.4 显式 `del` 释放

```python
del input_ids, labels, res, loss
```

Python 在 `for` 循环里,变量要等下一轮赋值才回收。显式 `del` 立刻释放,显存紧张时很有用。

---

## 六、混合精度训练完整闭环

### 6.1 为什么需要 GradScaler

FP16 的表示范围比 FP32 小得多:

```
FP32 最小正数 ≈ 1.4 × 10^-45
FP16 最小正数 ≈ 6.1 × 10^-5
```

很多梯度小于 `1e-5`,在 FP16 下直接变 0(下溢)。

**解决思路**:把 loss 乘大数(如 65536),梯度也被等比放大,避免下溢。更新前再除回去。

### 6.2 完整代码 + 注释

```python
scaler.scale(loss).backward()                      # 放大 loss,反向传播,梯度累加

if step % args.accumulation_steps == 0:            # 攒够 N 步,真正更新
    scaler.unscale_(optimizer)                     # 把梯度还原成真实数值
    torch.nn.utils.clip_grad_norm_(                # 裁剪过大的梯度
        model.parameters(), args.grad_clip)
    scaler.step(optimizer)                         # 检查 inf/nan,无问题则更新
    scaler.update()                                # 动态调整下一轮的 scale
    optimizer.zero_grad(set_to_none=True)          # 清零梯度
```

### 6.3 逐行解释

**① `scaler.scale(loss).backward()`**

- `scaler.scale(loss)`:返回 `loss × 65536`
- `.backward()`:反向传播,**放大后的梯度**累加到 `param.grad`

**② `if step % args.accumulation_steps == 0:`**

控制"每 N 步才真正更新一次"。前 N-1 步只攒梯度,第 N 步统一更新。

**③ `scaler.unscale_(optimizer)`**

把梯度除回去,恢复真实数值。**为什么需要?** 下一步要做梯度裁剪,裁剪要看真实梯度的范数。

**④ `clip_grad_norm_(parameters, max_norm)`**

梯度裁剪。如果所有梯度组成的大向量范数超过阈值,等比例缩小:

$$\nabla p \leftarrow \nabla p \times \frac{\text{max\_norm}}{\text{total\_norm}} \quad (\text{当 total\_norm} > \text{max\_norm})$$

防止训练初期或异常数据导致的梯度爆炸。

**⑤ `scaler.step(optimizer)`**

两件事:

1. **检查梯度是否有 inf/nan**,有就跳过本次更新
2. 没问题则执行 `optimizer.step()`

安全机制:宁可丢弃一步,也不让 NaN 污染权重。

**⑥ `scaler.update()`**

动态调整 scale factor(详见第七章)。

### 6.4 顺序为什么不能乱

| 顺序 | 原因 |
|------|------|
| `scale → backward` | 必须先放大才能避免下溢 |
| `backward → unscale` | 必须先有梯度才能还原 |
| `unscale → clip` | 必须还原后才能用正确阈值裁剪 |
| `clip → step` | 必须先裁剪才能安全更新 |
| `step → update` | scale 调整依赖本次 step 是否成功 |

### 6.5 关键问题:更新参数时梯度是真实值吗

**是的**。调用 `optimizer.step()` 时,`.grad` 已经被 `unscale_` 还原过。

用数字感受(真实梯度 0.003,scale=65536):

| 阶段 | `param.grad` |
|------|--------------|
| `scaler.scale(loss).backward()` 后 | `196.6`(放大态) |
| `scaler.unscale_(optimizer)` 后 | `0.003`(还原态) |
| `clip_grad_norm_` 后 | `0.003`(或更小) |
| `scaler.step(optimizer)` 内部 | 用 `0.003` 更新 |

放大只在反向传播阶段存在,参数更新时一切都被还原。

---

## 七、`scaler.update()` 的动态调整

### 7.1 核心机制

`GradScaler` 内部维护 `scale`(初始 65536),`update()` 根据本次 step 成败调整:

```python
if 本次出现 inf/nan:
    scale *= backoff_factor   # 调小(默认 ×0.5)
    growth_tracker = 0
else:
    growth_tracker += 1
    if growth_tracker >= growth_interval:   # 默认 2000
        scale *= growth_factor              # 调大(默认 ×2.0)
        growth_tracker = 0
```

### 7.2 两个场景

**场景 A:训练顺利**

```
step 1..2000: scale=65536,无问题
step 2001:    升级!scale=131072
```

每攒够 2000 步成功就放大,争取更高精度。

**场景 B:出现溢出**

```
step 5000: scale=262144,出现 inf
           scaler.step() 跳过本次更新
           scaler.update() 把 scale 砍半:131072
```

砍半快速回到安全区。

### 7.3 直觉:AIMD 控制策略

像汽车的限速试探:**加速慢,减速快**。
- 没出事 → 慢慢加速(争取更快)
- 打滑了 → 立刻减速一半(避免翻车)

### 7.4 为什么不固定一个值

最优 scale **随训练进程变化**:
- 模型初始化时梯度大,后期梯度小
- 不同层的梯度量级也不同

固定值难以兼顾,动态调整才能榨干 FP16 的精度。

---

## 八、Checkpoint 保存 + 显存清理

### 8.1 保存条件

```python
if (step % args.save_interval == 0 or step == iters) and is_main_process():
```

三个条件:

| 条件 | 含义 |
|------|------|
| `step % args.save_interval == 0` | 定期保存(如每 1000 步) |
| `step == iters` | epoch 末尾保存 |
| `is_main_process()` | 多卡训练只让主进程写 |

### 8.2 切到 eval 模式

```python
model.eval()
```

习惯性切换,确保保存动作"纯净"——如果保存逻辑里有任何前向计算,不会被 dropout 干扰。最后会 `model.train()` 切回。

### 8.3 剥掉训练时的包装

```python
raw_model = model.module if isinstance(model, DistributedDataParallel) else model
raw_model = getattr(raw_model, '_orig_mod', raw_model)
```

训练时模型可能被层层包装:

```
原始模型 MiniMindForCausalLM
    ↓ torch.compile()
OptimizedModule (真模型在 ._orig_mod)
    ↓ DistributedDataParallel(...)
DDP (真模型在 .module)
```

包装后参数名会多前缀(如 `module.layers.0.weight`),加载时和原始模型对不上。必须剥到最里面。

### 8.4 提取并保存权重

```python
state_dict = raw_model.state_dict()
torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
```

两个变换:

| 操作 | 作用 |
|------|------|
| `v.half()` | 转 FP16,文件大小减半 |
| `v.cpu()` | 搬到 CPU,避免加载时绑死 GPU |

### 8.5 两份保存的分工

```python
torch.save(...)          # 轻量,只含权重 → 用于推理部署
lm_checkpoint(..., optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, ...)
                         # 完整训练状态 → 用于断点续训
```

**续训为什么需要 optimizer 状态?** AdamW 维护动量和二阶矩,丢了就要从零热身,前几步像新训练一样不稳。

### 8.6 循环末尾的清理

```python
del input_ids, labels, res, loss
```

**为什么显式 del?** Python 在 `for` 循环里,局部变量要等下一轮赋值才回收。如果 `res` 占 2GB 显存,等下一步 `res = model(...)` 才覆盖,中间这段时间显存浪费。显式 del 立刻触发 GC。

---

## 九、epoch / iter / step 的关系

### 9.1 概念厘清

用做菜类比(假设有 10000 个鸡蛋,一次能炒 32 个,做 3 次):

| 概念 | 含义 | 数量 |
|------|------|------|
| 样本 | 单个数据 | 10000 |
| batch | 一次下锅的量 | 32 |
| **step / iter** | 炒一锅的动作 | 10000/32 ≈ **313 次/轮** |
| **epoch** | 把全部食材过一遍 | **3 轮** |

**`step` 和 `iter` 是同一个东西**——都是"处理一个 batch 的一次迭代"。

### 9.2 数学关系

```
样本总数 N = 10000
batch_size B = 32

iters_per_epoch = N / B = 313          ← 一个 epoch 多少 step
total_steps = epochs × iters = 939     ← 整个训练总 step
```

### 9.3 代码里的三层循环

```python
for epoch in range(start_epoch, args.epochs):        # 外层:epoch 循环
    train_epoch(epoch, loader, len(loader), ...)

def train_epoch(epoch, loader, iters, ...):           # 内层:step 循环
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        # 处理一个 batch
```

结构:

```
epoch 循环 (跑 args.epochs 次)
  └── step 循环 (跑 iters 次,iters = len(loader))
        └── 一个 batch 的训练
              ├── 前向传播
              ├── 反向传播
              └── 累积 N 步后更新参数
```

### 9.4 "全局 step" vs "epoch 内 step"

```python
lr = get_lr(epoch * iters + step, args.epochs * iters, ...)
```

| 表达 | 含义 |
|------|------|
| `step` | **当前 epoch 内**的第几步 (1 ~ iters) |
| `epoch * iters + step` | **全局**第几步 (1 ~ total_steps) |
| `args.epochs * iters` | **总步数** |

学习率调度器用全局 step,日志打印 `({step}/{iters})` 用 epoch 内 step。

### 9.5 不要混淆 step 和 accumulation_steps

| 名字 | 含义 |
|------|------|
| `step` | 训练循环的迭代序号(每次前向都+1) |
| `args.accumulation_steps` | 多少个 step 才更新一次参数 |

**做了一次 `model(...)` 前向就算一个 step**,不管参数有没有更新。

```
step=1 → 前向+反向,梯度累积
...
step=8 → 前向+反向,梯度累积 + 更新参数
```

**8 个 step = 1 次参数更新**。所以"参数更新次数"和"step 数"也不一样。

### 9.6 具体数字串一遍

MiniMind 默认配置:

```
数据集 = 1,000,000 条样本
batch_size = 32
accumulation_steps = 8
epochs = 2
```

```
iters = 1,000,000 / 32 = 31,250         (一个 epoch 多少 step)
total_steps = 2 × 31,250 = 62,500       (整个训练多少 step)
等效 batch = 32 × 8 = 256               (实际相当于的大 batch)
参数更新次数 = 62,500 / 8 = 7,812        (优化器更新多少次)
```

日志形如:

```
Epoch:[1/2](1000/31250), loss: 3.42, ...    ← epoch 1,第 1000 步
...
Epoch:[1/2](31250/31250), loss: 2.41, ...   ← epoch 1 结束
Epoch:[2/2](1/31250), loss: 2.40, ...        ← 进入 epoch 2,step 重新从 1 数
...
```

---

## 十、训练循环全景图

```
for epoch in range(epochs):                     ─┐
    for step, batch in enumerate(loader):        │
                                                 │
        ┌─── 前向传播 (with autocast_ctx) ───┐   │
        │   res = model(input_ids, labels)   │   │
        │   loss = res.loss + res.aux_loss   │   │
        │   loss = loss / accumulation_steps │   │
        └────────────────────────────────────┘   │
                                                 │
        scaler.scale(loss).backward()            │  每步
                                                 │  都做
        if step % accumulation_steps == 0:       │
            ┌─── 参数更新 ───────────────────┐   │
            │   unscale_(optimizer)         │   │
            │   clip_grad_norm_(params,1.0) │   │   每 N 步做一次
            │   scaler.step(optimizer)      │   │
            │   scaler.update()             │   │
            │   optimizer.zero_grad()       │   │
            └───────────────────────────────┘   │
                                                 │
        if step % save_interval == 0:            │
            保存 checkpoint                       │
                                                 │
        del input_ids, labels, res, loss        ─┘
```

---

## 附:常见疑问速查

**Q1: 为什么 loss 要除以 accumulation_steps?**
A: 因为 `loss` 函数默认 `mean` 模式,4 个 micro-batch 各自除以 micro_batch_size 后累加,只除了 micro_batch_size 一次,要再除 4 才等于"分母为大 batch_size"。

**Q2: 不开混合精度,`with autocast_ctx:` 里的代码会跑吗?**
A: 会。`with` 不是 `if`,`autocast_ctx` 在 CPU 模式是 `nullcontext()`,空上下文,代码照样跑。

**Q3: 训练时 logits 和 hidden_states 谁在用?**
A: 在 `forward` 内部算 loss 时用过了。训练代码只显式访问 `loss`,autograd 自动经过这些中间变量更新参数。

**Q4: 为什么参数更新前要 unscale?**
A: 为了让 `clip_grad_norm_` 看到真实梯度的范数。如果不还原,裁剪阈值就错了 65536 倍。

**Q5: BOS 之后第一个 token 预测不准,为什么不 mask?**
A: 占比极小(1/T),还能学到 unigram 先验。SFT 才需要精细 mask,因为目标是"学回答"而非"学语言建模"。

**Q6: 保存 checkpoint 为什么要剥 DDP 和 compile 包装?**
A: 包装后参数名会加前缀,加载时和原始模型对不上。`raw_model = model.module._orig_mod` 是为了拿到最原始的模型。

**Q7: step 和 accumulation_steps 是一回事吗?**
A: 不是。`step` 是迭代序号(每次前向都+1),`accumulation_steps` 是"几个 step 才更新一次参数"。

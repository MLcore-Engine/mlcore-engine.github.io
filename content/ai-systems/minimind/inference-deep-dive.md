---
title: "MiniMind 推理与生成深度解析"
weight: 30
---

# MiniMind 推理机制深度讲解

本文档汇总了关于 minimind 推理过程的多轮深入讨论，按主题分类整理。所有讲解均结合 `model/model_minimind.py` 的真实代码。

---

## 目录

- [一、为什么推理时只能缓存 KV，而不缓存 Q](#一为什么推理时只能缓存-kv而不缓存-q)
- [二、`past_len = past_key_values[0][0].shape[1]` 详解](#二past_len--past_key_values00shape1-详解)
- [三、KV cache 的存储结构与 batch 隔离](#三kv-cache-的存储结构与-batch-隔离)
- [四、batch 内不同 seq_len 的处理（左 padding）](#四batch-内不同-seq_len-的处理左-padding)
- [五、RoPE 在左 padding 下为什么仍然正确](#五rope-在左-padding-下为什么仍然正确)
- [六、minimind 中 RoPE 的具体实现与例子](#六minimind-中-rope-的具体实现与例子)
- [七、`nn.Linear` 与输入维度不一致是怎么计算的](#七nnlinear-与输入维度不一致是怎么计算的)
- [八、`xq.transpose(1, 2)` 是怎么转的](#八xqtranspose1-2-是怎么转的)
- [九、`(not self.is_causal or past_key_value is None)` 条件解析](#九not-selfis_causal-or-past_key_value-is-none-条件解析)
- [十、attention 完整代码逐行拆解](#十attention-完整代码逐行拆解)
- [十一、Prefill 阶段如何并行](#十一prefill-阶段如何并行)

---

## 一、为什么推理时只能缓存 KV，而不缓存 Q

### 1. 注意力的数学结构

注意力的核心公式是：

```
Attention(Q, K, V) = softmax(Q @ K.T / sqrt(d)) @ V
```

decoder-only 模型生成第 `t` 个 token 时，由于 causal mask，token `t` **只能看到 1…t**，于是它输出的那一行注意力是：

```
out_t = softmax( q_t · [k_1, k_2, ..., k_t].T ) @ [v_1, v_2, ..., v_t]
```

注意这里：
- **Q 只用到了 `q_t` 一行**（也就是当前最新这个 token 的 query）
- **K、V 用到了 `k_1..k_t` 和 `v_1..v_t` 所有历史**

这是「Q 不缓存、KV 必须缓存」的根本原因。

### 2. 看 minimind 里的具体实现

`Attention.forward`（model_minimind.py:111-134）：

```python
def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, ...):
    bsz, seq_len, _ = x.shape
    xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)   # ① 由当前输入算出 Q/K/V
    ...
    if past_key_value is not None:
        xk = torch.cat([past_key_value[0], xk], dim=1)            # ② K 拼接历史
        xv = torch.cat([past_key_value[1], xv], dim=1)            # ③ V 拼接历史
    past_kv = (xk, xv) if use_cache else None                     # ④ 只存 K、V，不存 Q
    ...
    return output, past_kv
```

注意 ④ 一行：返回的 `past_kv` 只包含 `(xk, xv)`，**Q 根本没出现**。

### 3. 用一个例子走两步生成

假设 prompt 是 `"你好"`（2 个 token），现在要生成第 3、第 4 个 token。

**第 1 步：prefill（输入 prompt）**

`generate` 里第一次调用（model_minimind.py:265）：

```python
outputs = self.forward(input_ids[:, past_len:], ..., past_key_values, use_cache=True)
# past_len=0，所以喂入 input_ids = ["你", "好"]，seq_len=2
```

走到 attention 时：
- `xq` 形状 `[1, 2, n_heads, d]` → 含 `q_你, q_好`
- `xk` 形状 `[1, 2, n_kv, d]` → 含 `k_你, k_好`
- `xv` 同上 → 含 `v_你, v_好`
- 计算完输出后，`past_kv = (k_你好, v_你好)` 被保留下来；**Q 用完即丢**。

**第 2 步：decode（生成下一个 token，比如 "世"）**

```python
past_len = past_key_values[0][0].shape[1]   # = 2
outputs = self.forward(input_ids[:, past_len:], ..., past_key_values, use_cache=True)
# 这一次 input_ids[:, past_len:] 只有 1 个新 token "世"，seq_len=1
```

进到 attention：

```python
xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
# x 只含 "世" 这一个 token，所以
# xq = [q_世]            形状 [1, 1, n_heads, d]   ← 这里就够了！
# xk = [k_世]            形状 [1, 1, n_kv, d]
# xv = [v_世]

if past_key_value is not None:
    xk = torch.cat([past_key_value[0], xk], dim=1)   # [k_你, k_好, k_世]
    xv = torch.cat([past_key_value[1], xv], dim=1)   # [v_你, v_好, v_世]
```

接下来算 `xq @ xk.T`：
- `xq` 是 `[1,1,h,d]`（只有 q_世 一行）
- `xk` 是 `[1,3,h,d]`（含历史 + 当前）
- 得到的注意力分数 `[1,h,1,3]`，正好就是「世」对 `[你, 好, 世]` 的注意力

**关键点：** 我们要算的就是 `q_世 · [k_你, k_好, k_世].T`。**`q_你, q_好` 完全没出现** —— 因为：

1. **causal mask**：「你」和「好」不能看到未来的「世」，所以在解码新 token 时，它们的输出已经在第 1 步算完并丢弃，不会再变。
2. **每一步输出只需要最新一行 Q**：自回归一次只产生一个新 token，新 token 的 logits 只依赖 `q_新 · K.T · V`，旧的 q_t 用不上。

所以**缓存 Q 没有任何收益** —— 下一步压根不会用到旧的 q。

### 4. 那为什么 K、V 必须缓存？

如果不缓存，每生成一个新 token 都得把 prompt + 已生成部分整个重新跑一遍 `k_proj` 和 `v_proj`，复杂度从 `O(1)`（每步算一次新 K/V）退化成 `O(t)`，整段生成从 `O(n)` 退化成 `O(n²)`。

代码里 `xk = torch.cat([past_key_value[0], xk], dim=1)` 这行就是缓存的本质：**历史的 K/V 是固定的（参数没变、输入也没变），只需要算过一次就可以一直复用**。

### 5. 一句话总结

| 张量 | 历史值会再用到吗？ | 是否缓存 |
|---|---|---|
| Q | 不会（旧 token 的输出已算完，causal mask 不让它看未来）| ❌ |
| K | 会（每个新 token 的 q 都要和所有历史 k 做点积）| ✅ |
| V | 会（attention 权重要去加权所有历史 v）| ✅ |

代码层面就是 model_minimind.py:123 这一行：`past_kv = (xk, xv) if use_cache else None` —— 只存 K、V 是注意力计算结构的必然结果，不是工程取舍。

---

## 二、`past_len = past_key_values[0][0].shape[1]` 详解

### 1. `past_key_values` 的三层结构

在 minimind 里，`past_key_values` 的结构是这样的：

```
past_key_values           # 一个 list，长度 = num_hidden_layers（层数）
├── past_key_values[0]    # 第 0 层的缓存，是一个 tuple (xk, xv)
│   ├── [0] → xk          # 第 0 层的 K 缓存，形状 [bsz, seq_len, n_kv, head_dim]
│   └── [1] → xv          # 第 0 层的 V 缓存，形状 [bsz, seq_len, n_kv, head_dim]
├── past_key_values[1]    # 第 1 层的 (xk, xv)
└── ...
```

这一点可以从 `MiniMindModel.forward` 里看出来（model_minimind.py:220-229）：

```python
presents = []
for layer, past_key_value in zip(self.layers, past_key_values):
    hidden_states, present = layer(...)
    presents.append(present)       # 每层一个 (xk, xv)，append 进 list
```

以及 `Attention.forward` 里（model_minimind.py:123）：

```python
past_kv = (xk, xv) if use_cache else None
```

### 2. 索引拆解

```python
past_len = past_key_values[0][0].shape[1]
#                      ↑   ↑    ↑
#                      │   │    └── 取这个张量的第 1 维（seq_len）
#                      │   └────── 第 0 层 tuple 里的第一个元素 → xk
#                      └────────── list 里的第 0 层（随便哪层都行，每层长度一样）
```

也就是：**第 0 层 K 缓存张量的 seq 维度长度**。

### 3. 为什么在例子里是 2

回到前面的例子 —— prompt 是 `"你好"`，两个 token。

**第 1 步 prefill** 时，`Attention.forward` 里：

```python
xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
# 输入 x 含 ["你", "好"]，所以
# xk 形状 = [1, 2, n_kv, head_dim]     ← seq_len 维度 = 2
past_kv = (xk, xv) if use_cache else None
```

**第 2 步 decode** 时，读这个缓存：

```python
past_len = past_key_values[0][0].shape[1]
#          └─ 第 0 层的 xk，形状 [1, 2, n_kv, head_dim]
#                                   ↑ shape[1] = 2
```

所以 `past_len = 2`，意思是「缓存里已经存了 2 个历史 token（"你" 和 "好"）」。

### 4. 这个值用来干什么

接着看 `generate`（model_minimind.py:264-265）：

```python
past_len = past_key_values[0][0].shape[1] if past_key_values else 0
outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, ...)
```

`input_ids` 这时已经被拼接成 `["你", "好", "世"]`（长度 3），但缓存里前两个已经算过了，所以用 `input_ids[:, 2:]` **只把新 token "世" 喂进去**，避免重复计算。

同时 `MiniMindModel.forward` 里也用它来算 RoPE 的起始位置（model_minimind.py:213, 219）：

```python
start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length],
                       self.freqs_sin[start_pos:start_pos + seq_length])
```

新 token "世" 的位置是 2（从 0 数起），RoPE 要用对应位置的 cos/sin，所以也要知道 `start_pos = 2`。

---

## 三、KV cache 的存储结构与 batch 隔离

### 1. 张量结构

从 `Attention.forward`（model_minimind.py:115-123）看：

```python
xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
past_kv = (xk, xv) if use_cache else None
```

所以一层的 K 缓存形状是：

```
xk.shape = [batch_size, seq_len, n_kv_heads, head_dim]
             ↑ 第 0 维：batch 维度，物理隔离
```

完整结构：

```
past_key_values: list[ num_layers ]
  └── 每一层: tuple(xk, xv)
        └── xk / xv: Tensor[bsz, seq_len, n_kv, d]
```

### 2. 为什么不同 batch 不会串

**关键答案：PyTorch 的矩阵乘在 batch 维上是完全独立的。**

注意力计算（model_minimind.py:126-128）：

```python
output = F.scaled_dot_product_attention(xq, xk, xv, ...)
# 等价于
scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
output = softmax(scores) @ xv
```

张量形状：

```
xq: [B, H, T_q, d]
xk: [B, H, T_k, d]
xv: [B, H, T_k, d]

xq @ xk.T → [B, H, T_q, T_k]     # 每个 b 独立算自己的
        @ xv → [B, H, T_q, d]
```

**只要 batch 维对齐，第 b 个样本的 q 永远只跟第 b 个样本的 k、v 做点积。**

具体到拼接历史（model_minimind.py:121-122）：

```python
xk = torch.cat([past_key_value[0], xk], dim=1)   # 注意 dim=1，不是 dim=0
xv = torch.cat([past_key_value[1], xv], dim=1)
```

`dim=1` 是 seq 维，batch 维 `dim=0` 不动 —— 样本间隔离严格保留。

### 3. 朴素 batch 推理的实际问题

混不会混，但**对齐**是问题。当不同 prompt 长度不同时，必须 pad 到最长，且必须用 `attention_mask` 屏蔽 PAD 位置。

### 4. 生产系统：continuous batching + PagedAttention

vLLM / TGI / SGLang 这类生产推理引擎不再用 `[B, T, ...]` 这种规整张量，改用「分页 + 索引」机制：

1. KV cache 切成固定大小的 block（例如每 block = 16 tokens）
2. 每个请求维护一张 block table（类似虚拟→物理地址映射）
3. 不同请求可以有不同长度、不同进度
4. 通过自定义 CUDA kernel（PagedAttention）保证不混

| 维度 | minimind（朴素 batch）| vLLM（continuous batching）|
|------|------|------|
| KV cache 存储 | `[B, T, n_kv, d]` 连续张量 | 共享显存池 + block_table |
| batch 隔离靠什么 | 张量的第 0 维（物理行） | 每个请求自己的 block_table（索引） |
| 不同长度 | 必须 pad + attention_mask 屏蔽 | 不需要 pad |
| 请求中途结束 | 继续占位算 EOS | 立即释放 block |
| 适合场景 | 训练、离线批量推理 | 在线服务，大量异构请求 |

---

## 四、batch 内不同 seq_len 的处理（左 padding）

### 1. 设定场景

```
batch = 2
样本 0：「你好」                  → 2 个 token
样本 1：「今天天气真好」          → 6 个 token
```

### 2. 必须左 padding

⚠️ **生成任务必须用 left padding**。

```python
# 左 pad（正确做法）
input_ids = [[0, 0, 0, 0, 7, 9],     # "P P P P 你 好"
             [3, 5, 5, 8, 6, 9]]     # "今 天 天 气 真 好"

attention_mask = [[0, 0, 0, 0, 1, 1],
                  [1, 1, 1, 1, 1, 1]]
```

### 3. prefill 时的 K cache

```
xk[0]  =  [ k_P,  k_P,  k_P,  k_P,  k_你, k_好 ]   ← 前 4 个是 PAD 算出来的"垃圾"
xk[1]  =  [ k_今, k_天, k_天, k_气, k_真, k_好 ]
```

PAD 位置经过 `k_proj` 也会算出数值，必须靠 attention_mask 屏蔽。

### 4. attention_mask 怎么屏蔽 PAD

走到 model_minimind.py:128-131：

```python
scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(d)
if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((6, 6), -inf).triu(1)
if attention_mask is not None:
    scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
```

样本 0 的 score（一个 head）：

```
        k_P    k_P    k_P    k_P    k_你   k_好
q_P    [-1e9  -inf   -inf   -inf   -inf   -inf ]
q_P    [-1e9  -1e9   -inf   -inf   -inf   -inf ]
q_P    [-1e9  -1e9   -1e9   -inf   -inf   -inf ]
q_P    [-1e9  -1e9   -1e9   -1e9   -inf   -inf ]
q_你   [-1e9  -1e9   -1e9   -1e9    0     -inf ]   ← 只能看到自己 ✅
q_好   [-1e9  -1e9   -1e9   -1e9    0      0   ]   ← 能看到 "你" 和自己 ✅
```

经 softmax 后，PAD 列权重 ≈ 0：
- "你" 的输出 = 100% × v_你
- "好" 的输出 = α × v_你 + (1-α) × v_好

### 5. 为什么必须左 pad

prefill 后取下一个 token 的 logits（model_minimind.py:267）：

```python
logits = outputs.logits[:, -1, :] / temperature   # [2, vocab]
```

左 padding 让所有样本的"真正最后一个 token"对齐到 `index = -1`，一次 `[:, -1, :]` 就能正确取出。右 padding 的话，样本 0 最后一个位置是 PAD，预测出来全是垃圾。

### 6. decode 阶段

`generate` 里（model_minimind.py:264-265）：

```python
past_len = past_key_values[0][0].shape[1]   # = 6
outputs = self.forward(input_ids[:, past_len:], attention_mask, ...)
# input_ids 这时已经被 cat 成 [2, 7]，input_ids[:, 6:] 形状 [2, 1]
```

只把每个样本的最新 1 个 token 喂进去，拼接历史后：

```
xk[0] = [ k_P, k_P, k_P, k_P, k_你, k_好, k_世 ]
xk[1] = [ k_今, k_天, k_天, k_气, k_真, k_好, k_呢 ]
```

attention_mask 同步增长（model_minimind.py:266）：

```python
attention_mask = torch.cat([attention_mask, attention_mask.new_ones(2, 1)], -1)
# [[0,0,0,0,1,1,1],
#  [1,1,1,1,1,1,1]]
```

### 7. 总览表

| 维度 | 内容 |
|------|------|
| **怎么塞进同一张量** | 左 pad 到最长，PAD 用特殊 id |
| **形状** | `[B, T, ...]`，B 是物理隔离的批维 |
| **PAD 怎么不污染** | `attention_mask` 让 PAD 列在 softmax 后权重 ≈ 0 |
| **怎么取每个样本的"最后一个"** | left pad 之后所有真 token 的尾部对齐到 `[:, -1, :]` |
| **batch 隔离** | 矩阵乘在 batch 维独立 |
| **代价** | 短样本浪费显存和算力 |

---

## 五、RoPE 在左 padding 下为什么仍然正确

### 1. RoPE 的核心性质

```
q_i · k_j  =  q_i 旋转 i 角  ·  k_j 旋转 j 角  =  g(q, k, i - j)
                                                           ↑
                                              结果只依赖「相对位置 i - j」
```

**注意力分数只看两个 token 之间的相对距离，不看它们的绝对位置。**

### 2. 对比：单独跑 vs 左 pad

**单独处理样本 0「你好」**（不 pad）：

```
token:    你    好
位置:     0     1
```

**和样本 1 一起 batch，左 pad 到 6**：

```
token:    P    P    P    P   你   好
位置:     0    1    2    3   4    5     ← "你" 跑到位置 4 了！
```

### 3. attention score 真的变了吗？

「好」看「你」这一步：

**无 pad**：
```
score = g(q_好, k_你,  1 - 0) = g(q_好, k_你,  1)
```

**左 pad**：
```
score = g(q_好, k_你,  5 - 4) = g(q_好, k_你,  1)        ← 完全一样！
```

### 4. decode 阶段

**无 pad 单独跑**：cache 长度 = 2，"世" 在位置 2
```
"世" 看 "你": 相对距离 = 2 - 0 = 2
"世" 看 "好": 相对距离 = 2 - 1 = 1
```

**左 pad 在 batch 里**：cache 长度 = 6，"世" 在位置 6
```
"世" 看 "你": 相对距离 = 6 - 4 = 2     ✅
"世" 看 "好": 相对距离 = 6 - 5 = 1     ✅
```

**所有真 token 之间的相对距离与无 pad 时完全一致。**

### 5. 为什么右 pad 就坏了

**右 pad「你 好 P P P P」**：decode 时 cache 长度 = 6，新 token 拿到位置 6。

```
"世" 看 "好": 相对距离 = 6 - 1 = 5     ❌
"世" 看 "你": 相对距离 = 6 - 0 = 6     ❌
```

而正确的相对距离应该是 1 和 2。**右 pad 让真 token 之间凭空塞进了 4 个 PAD 的位置**。

### 6. 一句话总结

> **左 pad 把所有真 token 整体往后平移了几位**，PAD 占了前面的低位置。但因为：
>
> 1. **RoPE 只关心相对距离**，整体平移不改变真 token 之间的相对距离
> 2. **PAD 位置被 attention_mask 屏蔽**，无论位置编码怎么算都不参与有效计算
>
> 所以注意力分数与"无 pad 单独跑"**字面上完全相同**。

---

## 六、minimind 中 RoPE 的具体实现与例子

### 1. 三段代码

**① 预计算 cos/sin 表**（model_minimind.py:62-78）：

```python
def precompute_freqs_cis(dim, end=32*1024, rope_base=1e6, ...):
    freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[:dim//2].float() / dim))
    t = torch.arange(end)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)
    return freqs_cos, freqs_sin
```

`freqs_cos` 是 `[end, head_dim]` 的查找表，第 `i` 行就是位置 `i` 该用的 cos 向量。

**② 按 start_pos 切片**（model_minimind.py:213, 219）：

```python
start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
position_embeddings = (
    self.freqs_cos[start_pos : start_pos + seq_length],
    self.freqs_sin[start_pos : start_pos + seq_length],
)
```

**关键：取出来一段 `[seq_len, head_dim]` 张量，整个 batch 共用。**

**③ 旋转 q/k**（model_minimind.py:80-83）：

```python
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    q_embed = (q * cos.unsqueeze(1)) + (rotate_half(q) * sin.unsqueeze(1))
    k_embed = (k * cos.unsqueeze(1)) + (rotate_half(k) * sin.unsqueeze(1))
    return q_embed, k_embed
```

### 2. 具体例子（batch=2, 左 pad）

```
样本 0：[ P,  P,  P,  P,  你, 好 ]    seq_len = 6
样本 1：[ 今, 天, 天, 气, 真, 好 ]    seq_len = 6
```

prefill 时：

```python
position_embeddings = (
    self.freqs_cos[0 : 6],   # [6, head_dim]   ← 取位置 0,1,2,3,4,5 这六行
    self.freqs_sin[0 : 6],
)
```

| 序列位置 | freqs_cos 的行 | 样本 0 这一位是谁 | 样本 1 这一位是谁 |
|:-:|:-:|:-:|:-:|
| 0 | freqs_cos[0] | P | 今 |
| 1 | freqs_cos[1] | P | 天 |
| 2 | freqs_cos[2] | P | 天 |
| 3 | freqs_cos[3] | P | 气 |
| 4 | freqs_cos[4] | **你** | 真 |
| 5 | freqs_cos[5] | **好** | 好 |

**「你」绝对位置变成 4 了**，但 RoPE 算出来的 attention score 跟无 pad 完全一样（前文已证明）。

### 3. minimind 的两个关键设计

1. **`position_embeddings = self.freqs_cos[start_pos : start_pos + seq_length]`**：按"序列位置"分配 RoPE，不区分 PAD 还是真 token。
2. **`start_pos = past_key_values[0][0].shape[1]`**：下一步的位置直接接在 cache 长度后面。

这两个设计加起来，**只在 left pad 下能工作正常**。

---

## 七、`nn.Linear` 与输入维度不一致是怎么计算的

### 1. minimind 的真实配置

从 model_minimind.py:12-24, 100-102 可以读到：

```python
hidden_size           = 768
num_attention_heads   = 8
num_key_value_heads   = 4         # GQA: K/V 头数 < Q 头数
head_dim              = 768 // 8 = 96

q_proj = nn.Linear(768, 8 * 96 = 768, bias=False)
k_proj = nn.Linear(768, 4 * 96 = 384, bias=False)   # 注意：输出维度更小！
v_proj = nn.Linear(768, 4 * 96 = 384, bias=False)
```

### 2. nn.Linear 的本质

PyTorch 的 `nn.Linear(in, out)` 内部存的权重是：

```
W: shape = [out, in]
```

它对**输入的最后一维**做这个变换：

```
y = x @ W.T
```

**只看最后一维**：把 `[..., in]` 映射成 `[..., out]`，前面所有维度原样保留。

### 3. 用具体数字走一遍

设 `bsz=2, seq_len=6`：

```python
x.shape = [2, 6, 768]
```

**q_proj(x)**：

```
x:      [2, 6, 768]
W_q.T:        [768, 768]

把 x 看成是 2*6=12 个 768 维向量：
   x reshape → [12, 768]
   matmul     → [12, 768]
   reshape 回 → [2, 6, 768]

xq.shape = [2, 6, 768]
```

**k_proj(x)** 不一样：

```
x:      [2, 6, 768]
W_k.T:        [768, 384]

xk.shape = [2, 6, 384]    ← 最后一维从 768 变成 384
```

### 4. 为什么不报维度错

PyTorch 文档里 `nn.Linear` 的行为是：

> Input: `(*, H_in)` — `*` means any number of dimensions including none
> Output: `(*, H_out)`

**只要输入的"最后一维"是 `H_in`，前面爱有几个维度都行**。

### 5. view 把"输出维度"切成"头 × head_dim"

回到 minimind 代码（model_minimind.py:113-116）：

```python
xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
xq = xq.view(bsz, seq_len, self.n_local_heads,    self.head_dim)
# [2, 6, 768] → [2, 6, 8, 96]    把最后一维拆成 (8 个头, 每头 96 维)
xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
# [2, 6, 384] → [2, 6, 4, 96]    K 只有 4 个头
```

### 6. 形状演变全表

| 变量 | shape | 含义 |
|------|------|------|
| `x` (输入) | `[2, 6, 768]` | 每 token 一个 768 维向量 |
| `xq = q_proj(x)` | `[2, 6, 768]` | 最后一维做矩阵乘 |
| `xk = k_proj(x)` | `[2, 6, 384]` | |
| `xq.view(...)` | `[2, 6, 8, 96]` | 切成 8 个头 |
| `xk.view(...)` | `[2, 6, 4, 96]` | K 只有 4 个头（GQA） |

### 7. GQA

minimind 用了 **GQA (Grouped Query Attention)**：8 个 Q 头共用 4 个 K/V 头。`repeat_kv` 会把 K/V 沿头维度重复 `n_rep = 8/4 = 2` 次。

---

## 八、`xq.transpose(1, 2)` 是怎么转的

### 1. 设定迷你例子

```
bsz = 1, seq_len = 3, n_heads = 2, head_dim = 2
xq = torch.arange(12).view(1, 3, 2, 2)
```

### 2. transpose 之前：按 token 分组

```
xq[0]:
┌─────────────── token 0 ───────────────┐
│   head 0: [ 0,  1 ]                   │
│   head 1: [ 2,  3 ]                   │
└────────────────────────────────────────┘
┌─────────────── token 1 ───────────────┐
│   head 0: [ 4,  5 ]                   │
│   head 1: [ 6,  7 ]                   │
└────────────────────────────────────────┘
┌─────────────── token 2 ───────────────┐
│   head 0: [ 8,  9 ]                   │
│   head 1: [10, 11 ]                   │
└────────────────────────────────────────┘
```

形状：`[1, 3, 2, 2]` = `[bsz, seq_len, n_heads, head_dim]`

### 3. 做 transpose(1, 2)

```python
xq = xq.transpose(1, 2)
```

形状变化：`[1, 3, 2, 2]` → `[1, 2, 3, 2]`

### 4. transpose 之后：按 head 分组

```
xq[0]:
┌──────────────── head 0 ────────────────┐
│   token 0: [ 0,  1 ]                   │
│   token 1: [ 4,  5 ]                   │
│   token 2: [ 8,  9 ]                   │
└────────────────────────────────────────┘
┌──────────────── head 1 ────────────────┐
│   token 0: [ 2,  3 ]                   │
│   token 1: [ 6,  7 ]                   │
│   token 2: [10, 11 ]                   │
└────────────────────────────────────────┘
```

### 5. 对比

| | 索引方式 | 含义 |
|---|---|---|
| transpose 之前 | `xq[0, 1, 0, :]` | bsz 0，**token 1**，**head 0** |
| transpose 之后 | `xq[0, 0, 1, :]` | bsz 0，**head 0**，**token 1** |

**transpose 只交换了访问坐标的顺序，没动数据本身**。

### 6. 为什么 attention 要做这一步

attention 是 `scores = q @ k.T`，PyTorch 的 `@` 把**最后两维当矩阵**，前面所有维度当 batch。

所以我们需要让"最后两维"是 `(seq_len, head_dim)`：
- `seq_len` 是矩阵的行
- `head_dim` 是矩阵的列（点积要在这个维度上做）

而 `n_heads` 必须挪到前面，作为 batch 维 —— 这样**每个头独立做自己的注意力**。

### 7. 一句话总结

> **`xq.transpose(1, 2)` 把"按 token 分组"改成了"按 head 分组"，这样每个 head 都能拿到自己那份完整的 `[seq_len, head_dim]` 矩阵，独立做注意力**。

---

## 九、`(not self.is_causal or past_key_value is None)` 条件解析

### 1. 完整判断条件

```python
if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
    output = F.scaled_dot_product_attention(xq, xk, xv, ..., is_causal=self.is_causal)
else:
    # 手写 attention
```

为什么是 causal+cache 的组合就不能走 flash？

### 2. prefill vs decode 时 Q、K 的形状

**Prefill（没 cache）**：

```
xq.shape = [B, H, 3, d]      ← Q 长度 = 3
xk.shape = [B, H, 3, d]      ← K 长度 = 3
scores   = [B, H, 3, 3]      ← 方阵
```

**Decode（有 cache）**：

```
xq.shape = [B, H, 1, d]      ← Q 长度 = 1（只有新 token）
xk.shape = [B, H, 4, d]      ← K 长度 = 4（历史 3 + 新 1）
scores   = [B, H, 1, 4]      ← 长方形！
```

### 3. PyTorch 的 `is_causal=True` 怎么解释 mask

PyTorch 的 `F.scaled_dot_product_attention(q, k, v, is_causal=True)` 内部等价于：

```python
mask[i, j] = (i >= j)         # 左上角对齐的下三角
```

**Decode**（L_q = 1, L_k = 4）→ ❌ 灾难：

```
         j=0  j=1  j=2  j=3
  i=0  [  ✓    ✗    ✗    ✗  ]      ← 只能看到 K[0]！
```

PyTorch 套公式 `i >= j`：唯一的 q（i=0）只允许 j=0 通过，**屏蔽掉 j=1,2,3**！而我们想要的是 q 能看到 K[0..3] 全部。

### 4. minimind 手写代码怎么处理

回到 model_minimind.py:129：

```python
if self.is_causal:
    scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), -inf).triu(1)
```

**Decode**（seq_len=1，K 是 4）：

```
scores: [B, H, 1, 4]
[:, :, :, -1:] = 只有最后 1 列
贴一个 1x1 的上三角 -inf → triu(1) 在 1×1 上是全 0
```

效果：

```
         k_你  k_好  k_世  k_界
q_界   [  0     0     0     0  ]    ← 全 0，可以看所有 K！✅
```

**精妙之处：手写代码把 mask 贴在「最后 seq_len 列 × seq_len 行」这个右下角的方形上**。

### 5. 总结表

| 场景 | Q 长度 | K 长度 | flash 的 `is_causal` 对吗？ | 走哪条路 |
|------|------|------|------|------|
| Prefill (无 cache) | T | T | ✅ 方阵下三角，对的 | flash |
| Decode (有 cache, seq_len=1) | 1 | T+1 | ❌ 会把唯一的 q 误认为只能看 K[0] | 手写 |
| Prefill 续写 (有 cache) | t | T+t | ❌ 同上原因，左上对齐错位 | 手写 |
| 非 causal (如 encoder) | 任意 | 任意 | ✅ 没三角问题 | flash |

---

## 十、attention 完整代码逐行拆解

### 1. 整体结构

```python
if 条件A:
    output = F.scaled_dot_product_attention(...)        # ① fast path
else:
    scores = (xq @ xk.transpose(-2, -1)) / sqrt(d)      # ② 算注意力分数
    if self.is_causal: 加 causal mask                    # ③ 屏蔽未来
    if attention_mask: 加 padding mask                  # ④ 屏蔽 PAD
    output = softmax(scores) @ xv                       # ⑤ 加权 V
```

### 2. Fast path

```python
output = F.scaled_dot_product_attention(xq, xk, xv,
                                         dropout_p=...,
                                         is_causal=self.is_causal)
```

PyTorch 内部用 FlashAttention / cuDNN 这种**融合的 CUDA kernel**：
- 不实例化 `[B, H, T, T]` 那么大的中间 score 矩阵
- 把 softmax、矩阵乘合在同一个 kernel 里循环算

### 3. Slow path 第一步：算 attention 分数

```python
scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
```

形状演变（用 `bsz=2, n_heads=8, seq_len=6, head_dim=96`）：

```
xq:                       [2, 8, 6, 96]
xk.transpose(-2, -1):     [2, 8, 96, 6]
xq @ xk.transpose(-2,-1): [2, 8, 6,  6]
```

**为什么除以 √d**：`d` 越大，点积的方差越大，softmax 后会非常尖锐。除以 `√d` 把方差压回 1 量级。

### 4. Slow path 第二步：causal mask

```python
if self.is_causal:
    scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), -inf).triu(1)
```

`triu(1)` 是把上三角（不含对角线）置为 `-inf`。`seq_len=3` 时长这样：

```
[[ 0  -inf -inf]
 [ 0    0  -inf]
 [ 0    0    0 ]]
```

### 5. Slow path 第三步：padding mask

```python
if attention_mask is not None:
    scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
```

形状对齐：

```
attention_mask:                       [bsz, K_len]
attention_mask.unsqueeze(1).unsqueeze(2): [bsz, 1, 1, K_len]
                                                       ↑ 广播到 scores
```

`attention_mask = 1` → 真 token，加 0；`attention_mask = 0` → PAD，加 `-1e9`。

**为什么 `-1e9` 而不是 `-inf`**：`-inf` 跟其它值相加可能产生 `nan`，`-1e9` 是个"足够大但不会出 nan"的安全值。

### 6. Slow path 第四步：softmax + dropout + @ V

```python
output = self.attn_dropout(F.softmax(scores.float(), dim=-1).type_as(xq)) @ xv
```

- `F.softmax(scores.float(), dim=-1)`：沿 K 维度做 softmax，把分数变成概率。转 `float()` 是因为 fp16 下 softmax 容易溢出。
- `attn_dropout(...)`：训练时随机丢权重，推理时是 identity。
- `@ xv`：

```
weights:  [2, 8, 6, 6]    ← Q 对 K 的权重
xv:       [2, 8, 6, 96]
output = weights @ xv:    [2, 8, 6, 96]
```

每个 query 的输出 = **所有 V 向量按权重加权平均**。

### 7. 流程图

```
xq, xk, xv: [2, 8, 6, 96]                       ← 输入
      ↓ xq @ xk.T / √96
scores:     [2, 8, 6, 6]                        ← Q×K 注意力分数
      ↓ + causal mask (上三角 -inf)
scores:     [2, 8, 6, 6]   未来位置=-inf
      ↓ + padding mask (PAD 列 -1e9)
scores:     [2, 8, 6, 6]   PAD 列=-1e9
      ↓ softmax(dim=-1)
weights:    [2, 8, 6, 6]   每行 = 概率分布
      ↓ dropout
weights:    [2, 8, 6, 6]
      ↓ @ xv
output:     [2, 8, 6, 96]                       ← 输出
```

### 8. 后续

slow path 出来的 `output` 接着走（model_minimind.py:132-133）：

```python
output = output.transpose(1, 2).reshape(bsz, seq_len, -1)   # [2, 6, 8*96=768]
output = self.resid_dropout(self.o_proj(output))            # [2, 6, 768]
```

---

## 十一、Prefill 阶段如何并行

### 1. 朴素 vs 并行

设 prompt = `"你好世"`（3 个 token）。

**朴素的（串行）做法**：

```
forward("你")              → 算出 token 0 的隐状态、KV
forward("你", "好")         → 算出 token 1 的隐状态、KV
forward("你", "好", "世")   → 算出 token 2 的隐状态、KV
```

**实际做法（并行 prefill）**：

```
forward("你", "好", "世")   → 一次性算出 token 0, 1, 2 全部的隐状态、KV、logits
```

prompt 阶段**只跑 1 次 forward**，无论 prompt 多长。

### 2. 为什么 prefill 能并行

**因为 prompt 里所有 token 我们都已经知道了**，不需要等"模型采样"。

- decode 串行：`"界"必须等"世"被模型采样出来`
- prefill 并行：三个 token 同时进入模型，靠 **causal mask** 让每个位置只能看到自己之前的内容

这个思路在训练里叫 **teacher forcing**。

### 3. 形状走一遍

设 `bsz=1, seq_len=3, hidden=768, n_heads=8, head_dim=96`。

**Step 1: embedding（并行）**

```python
input_ids = [[7, 9, 4]]
hidden_states = embed(input_ids)  # shape [1, 3, 768]
```

**Step 2: 算 Q/K/V（并行）**

```python
xq = q_proj(hidden_states)   # [1, 3, 768]
xk = k_proj(hidden_states)   # [1, 3, 384]
xv = v_proj(hidden_states)   # [1, 3, 384]
```

**3 个 token 的 Q/K/V 在同一个 matmul 里一次算完**。

**Step 3: attention 一次算出 3×3 矩阵（核心并行）**

```python
scores = xq @ xk.T / sqrt(96)    # shape [1, 8, 3, 3]
```

```
        k_你   k_好   k_世
q_你 [   s00    s01    s02  ]
q_好 [   s10    s11    s12  ]
q_世 [   s20    s21    s22  ]
```

9 个 score 在 GPU 上一次性算出。

**Step 4: causal mask 屏蔽未来**

```
        k_你   k_好   k_世
q_你 [   s00   -inf   -inf  ]
q_好 [   s10    s11   -inf  ]
q_世 [   s20    s21    s22  ]
```

虽然 `q_好` 跟所有 K 都做了点积，但 `q_好` 对 `k_世` 的权重被强制置 0，效果等同于"好"只看到了"你"。

**Step 5: softmax + @ V（仍然并行）**

```python
weights = softmax(scores)        # [1, 8, 3, 3]
output  = weights @ xv           # [1, 8, 3, 96]
```

3 个位置的输出**同时算出**。

### 4. 为什么 GPU 上特别快

**串行做 prefill**：

```
1 次 forward 处理 1 个 token  →  GPU 大部分核心闲着
3 个 token 要做 3 次 forward
```

**并行 prefill**：

```
1 次 forward 处理 3 个 token   → 一个大 matmul 把 GPU 喂饱
```

- **prefill 是 compute-bound**（算力受限，GPU 算得满）
- **decode 是 memory-bound**（带宽受限，瓶颈在反复读权重）

### 5. prefill 输出衔接 decode

prefill 之后：

```python
outputs = self.forward(input_ids[:, :], ..., past_key_values=None, use_cache=True)
# logits: [1, 3, vocab_size]      ← 3 个位置的预测分布
# past_key_values: 每层 (xk, xv)   ← cache 已填入 3 个位置
```

只用最后一行：

```python
logits = outputs.logits[:, -1, :]   # 只取 "世" 这一行的 logits
```

**为什么只用 -1 那一行？** 因为模型在 token "世" 这个位置吐出的 logits 才是"在看到'你好世'之后，我猜下一个是什么"的预测。但 KV cache 里那 3 个位置全部保留。

### 6. 对比表

| 维度 | Prefill | Decode |
|------|---------|--------|
| 一次 forward 处理多少 token | 整个 prompt | 1 个新 token |
| 是否能并行 | ✅ 所有位置一起算 | ❌ 必须等上一个采样出来 |
| GPU 利用率 | 高（compute-bound） | 低（memory-bound） |
| 一次 forward 耗时 | 略长 | 短 |
| 主要成本 | 算 attention 的 N×N 矩阵 | 读模型权重 + KV cache |
| 是否产生 KV cache | ✅ 填入 N 个位置 | ✅ 在已有 cache 后追加 1 位 |

具体到 minimind 的代码（model_minimind.py:263-265）：

```python
for _ in range(max_new_tokens):
    past_len = past_key_values[0][0].shape[1] if past_key_values else 0
    outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
```

- 第一次进循环：`past_len=0`，`input_ids[:, 0:]` 是整个 prompt → **prefill**
- 后续进循环：`past_len = cache 长度`，`input_ids[:, past_len:]` 是新生成的 1 个 token → **decode**

**同一行代码**根据 `past_len` 的值，自动在 prefill / decode 之间切换。

### 7. 数字感受

假设 prompt 1024 token，模型 7B，GPU 是 A100：

| 方案 | 耗时 | 备注 |
|------|------|------|
| 串行 prefill | ~30 秒 | 1024 次 forward × ~30ms |
| 并行 prefill | ~0.3 秒 | 1 次 forward 处理 1024 token |
| 加速比 | **100×** | |

这也是为什么大模型 API 收费按 input/output token 数算 —— **input（prefill）极便宜，output（decode）贵很多**。

### 8. 一句话总结

> **Prefill 之所以能并行，是因为 prompt 里所有 token 都已知，可以同时进入模型，靠 causal mask 让每个 token 只看到合法的历史。这把 N 次串行 forward 压缩成 1 次大 matmul，被 GPU 一次性消化。** Decode 则因为下一个 token 必须等上一个被采样出来，无法并行。

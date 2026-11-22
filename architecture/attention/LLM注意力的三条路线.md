# 大语言模型注意力机制的三条演进路线：稠密、动态稀疏与循环式线性注意力

## 长上下文推理的核心瓶颈与三条演进路线

大语言模型（LLM）的自回归推理通常包含两个计算特征截然不同的阶段：

- **Prefill（预填充阶段）**：并行处理完整的输入上下文（Prompt），计算序列内所有 token 之间的交互。该阶段以矩阵计算为主，通常呈**计算受限（Compute-bound）**特征；标准自注意力的计算量随序列长度 $N$ 呈二次方（$O(N^2)$）增长。
- **Decode（自回归解码阶段）**：基于已有前缀逐 token 生成后续输出。为避免每步重复计算历史 token 的键值投影，推理系统将历史位置的 Key 与 Value 持久化保存在显存中，形成 **KV Cache**。

当上下文长度扩展至 128K 乃至百万 token 级别时，标准多头注意力（MHA）的推理开销急剧恶化：**以 64 层、32 头的标准 MHA 模型为例，在 128K 上下文下，单条请求的逻辑 KV Cache 即高达约 128 GiB，已超出单张 80 GB 显存 GPU（如 H100）的容量上限**；同时，每一步解码都需要从高带宽显存（HBM）完整读取全部历史缓存，使解码阶段严重处于**显存带宽受限（Memory-bandwidth-bound）**状态。

围绕长上下文场景下的计算复杂度与显存访存瓶颈，现代大模型注意力架构演化出**三条主流技术路线**：

1. **稠密注意力（Dense Attention）——压缩历史 KV 表征**：保留全部可见前缀参与完整 softmax 归一化，通过 KV 头共享或低秩潜变量投影降低单 token 缓存开销（代表方案：GQA、MQA、MLA）。
2. **动态稀疏注意力（Dynamic Sparse Attention）——检索驱动的两阶段计算**：保留全量历史条目，先由轻量级索引器（Indexer）根据当前 Query 动态筛选 Top-$K$ 候选位置（逐 token 或按微块筛选），再仅在该稀疏子集内执行主注意力计算（代表方案：DeepSeek-V3.2 DSA、Qwen3.8-Flash-Next QSA）。
3. **循环式线性注意力（Recurrent Linear Attention）——固定维度的状态递推**：不再显式维护逐 token 的历史缓存，而是将前缀语义持续压缩并更新至固定形状的矩阵隐状态（Recurrent State）中，实现 $O(1)$ 的单步解码复杂度与恒定显存占用（代表方案：DeltaNet、Gated DeltaNet、KDA，以及具有数学对偶性的状态空间模型 Mamba）。

![三类注意力机制的自回归解码流程](./assets/三类注意力方案.png)

*图 1．三类注意力机制在自回归解码阶段的数据流对照。自左向右依次展示稠密全量访问、索引筛选后的动态稀疏访问，以及固定形状矩阵状态的循环递推更新。*

> **阅读导引**：本文按“核心动机 → 数学形式 → 最小参考实现”的层次展开。各节的 PyTorch 最小实现已收纳于折叠块中，便于按需展开对照底层张量计算。

---

## 1. 基础范式：因果多头自注意力与 KV Cache

自注意力机制（Self-Attention）本质上是一种基于上下文相似度的**软性键值检索（Soft Key-Value Retrieval）**：每个 token 的隐状态分别经线性投影映射为 **Query（查询向量，表征当前位置的检索需求）**、**Key（键向量，表征历史位置的索引特征）**与 **Value（值向量，承载待聚合的语义信息）**。

设序列长度为 $N$，$x_t\in\mathbb R^{d_{\mathrm{model}}}$ 为第 $t$ 个 token 的输入列向量。设 $H$ 为 Query 头数，$d_k$ 与 $d_v$ 分别为单头的 Query/Key 维度与 Value 维度。标准 MHA 对第 $h$ 个注意力头执行三次独立线性投影，使不同子空间能够并行捕获差异化的上下文依赖（例如局部句法结构与长程语义指代）：

$$
q_t^{(h)}=W_Q^{(h)}x_t,\qquad
k_t^{(h)}=W_K^{(h)}x_t,\qquad
v_t^{(h)}=W_V^{(h)}x_t.
$$

自回归语言建模必须满足**因果约束（Causal Constraint）**——第 $t$ 个位置仅可访问前缀 $1,\ldots,t$（含当前位置），不可泄露未来 token 的信息。每个头依次执行缩放点积打分、softmax 归一化以及 Value 加权聚合：

$$
s_{t,i}^{(h)}=\frac{(q_t^{(h)})^\top k_i^{(h)}}{\sqrt{d_k}},\qquad
a_{t,i}^{(h)}=\frac{\exp(s_{t,i}^{(h)})}{\sum_{j=1}^{t}\exp(s_{t,j}^{(h)})},\qquad
o_t^{(h)}=\sum_{i=1}^{t}a_{t,i}^{(h)}v_i^{(h)}.
$$

各头输出拼接后经输出投影矩阵 $W_O$ 映射，得到 $y_t=W_O[o_t^{(1)};\ldots;o_t^{(H)}]$。若以矩阵 $Q,K,V$ 的各行表示不同序列位置，单头计算可写为 $\operatorname{softmax}_{\mathrm{row}}(QK^\top/\sqrt{d_k}+M)V$，其中因果掩码 $M_{t,i}$ 在 $i>t$ 时取 $-\infty$，其余取 $0$。见 [Vaswani 等，*Attention Is All You Need*，§3.2](https://arxiv.org/html/1706.03762v7#S3.SS2)。

**KV Cache 的引入与瓶颈**：在自回归解码的第 $t$ 步，前缀位置 $1,\ldots,t-1$ 对应的 $k_i^{(h)}$ 与 $v_i^{(h)}$ 已在先前步骤中完成投影且保持不变。通过将历史 $K, V$ 持续缓存在显存中，新 token 到达时只需追加写入当前条目，即可免去每步重算全前缀投影的开销。然而，这种以空间换时间的策略导致缓存容量与单步 HBM 访存量均随上下文长度 $N$ 线性增长，构成了长上下文推理的核心瓶颈。

---

## 2. 稠密注意力：KV 头共享与低秩潜变量压缩

在稠密注意力范式中，每个 Query 头仍对**完整可见前缀**执行全局 softmax 归一化，以完整保留上下文交互精度。优化焦点集中在**降低单 token 的 KV 缓存表示维度**，主要衍生出两条子路径：**KV 头共享（Head Sharing）**与**低秩潜变量压缩（Low-Rank Latent Compression）**。

![MHA、GQA、MQA 与 MLA 的缓存表示对比](./assets/MHA-GQA-MQA头共享.png)

*图 2．固定 4 个 Query 头时，四种稠密注意力方案的推理缓存结构对比。图中斜纹填充模块标示解码阶段持久化驻留显存的张量：MHA、GQA、MQA 每个位置分别缓存 4、2、1 对 K/V，而 MLA 仅缓存 1 份跨头共享的低秩 KV 潜变量与 1 份共享的旋转位置 Key。参考 [DeepSeek-V2 技术报告 v5，图 3](https://arxiv.org/html/2405.04434v5#S2.F3) 重绘。*

| 方案 | Query 头数 | 历史缓存结构 | 共享与压缩机制 | 每 token、每层缓存元素数 |
| --- | ---: | --- | --- | ---: |
| **MHA**（多头注意力） | $H$ | $H$ 对 K/V | 每个 Query 头维护专属 K/V | $H(d_k+d_v)$ |
| **GQA**（分组查询注意力） | $H$ | $G$ 对 K/V | 每组 $H/G$ 个 Query 头共享一对 K/V | $G(d_k+d_v)$ |
| **MQA**（多查询注意力） | $H$ | $1$ 对 K/V | 所有 Query 头共享唯一一对 K/V | $d_k+d_v$ |
| **MLA**（多头潜在注意力） | $H$ | 潜变量 $c_i$ + 位置 Key $k_{i,R}$ | 跨头低秩联合压缩 + 解耦位置编码 | $r+d_R$ |

### 2.1 KV 头共享：从 MHA 到 GQA 与 MQA

MHA、GQA 与 MQA 的核心差异在于 **Query 头与 KV 头的映射粒度**。

在 MQA 中，所有 Query 头共享唯一一对 K/V，虽能大幅削减 KV Cache 占用，但过度的参数与状态共享容易引发表达能力受限和模型质量退化。GQA 则在缓存效率与建模能力之间取得折中：将 $H$ 个 Query 头均分为 $G$ 组，同组内的 Query 头共享一对 K/V，但各 Query 头仍保留独立的查询投影与注意力权重分布。

以采用 8 个 KV 头的 Llama 3.1 为例：在 32 个 Query 头的配置下，每 4 个 Query 头共享一对 K/V，逻辑 KV Cache 直接降至同配置 MHA 的 $1/4$，同时保持了与 MHA 相近的下游任务性能。见 [MQA 原论文](https://arxiv.org/abs/1911.02150)、[GQA 原论文](https://arxiv.org/abs/2305.13245) 及 [Llama 3 技术报告](https://arxiv.org/abs/2407.21783)。

<details>
<summary><strong>参考实现：MHA / GQA / MQA 单步解码（PyTorch）</strong></summary>

以下示例从投影并施加位置编码后的张量开始。`q` 的形状为 `[B, H, 1, D]`，当前步新生成的 K/V 为 `[B, G, 1, D]`。令 `G=H`、`1<G<H`、`G=1` 分别对应 MHA、GQA 和 MQA（$B$ 为批大小，$D$ 为统一头维度，$H$ 可被 $G$ 整除）。

```python
import torch.nn.functional as F

def dense_decode(q, k_new, v_new, k_cache, v_cache, pos):
    # 缓存按 G 个 KV 头布局存储，形状为 [B, G, capacity, D]，pos 从 0 开始
    end = pos + 1
    k_cache[:, :, pos:end].copy_(k_new)
    v_cache[:, :, pos:end].copy_(v_new)

    # 显式按分组倍率复制 K/V 以对齐 H 个 Query 头（支持 GQA 的底层内核可直接分组访存，避免复制）
    group_size = q.size(1) // k_cache.size(1)
    k = k_cache[:, :, :end].repeat_interleave(group_size, dim=1)
    v = v_cache[:, :, :end].repeat_interleave(group_size, dim=1)

    # 单步解码的 Query 位于已写入前缀末尾，切片 [:end] 内所有位置均满足因果可见性
    return F.scaled_dot_product_attention(q, k, v, is_causal=False)
```

整段 Prefill 阶段则需启用因果掩码限制各位置的可见范围。见 [Meta Llama 3 的 Attention.forward 与 repeat_kv](https://github.com/meta-llama/llama-models/blob/main/models/llama3/model.py) 及 [PyTorch SDPA 官方文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)。

</details>

### 2.2 低秩压缩：MLA 的潜变量表示与解耦 RoPE

当 KV 头数进一步缩减时，单纯依赖头共享往往会面临建模质量下降的瓶颈。DeepSeek-V2 提出的 **MLA（Multi-Head Latent Attention，多头潜在注意力）** 转向**低秩联合压缩（Low-Rank Joint Compression）**：先将位置 $i$ 的隐状态 $x_i$ 降维投影至紧凑的共享潜空间，得到 KV 潜变量 $c_i\in\mathbb R^r$，再由各头的上投影矩阵分别重构出内容 Key 与 Value（为简洁起见，此处省略 RMSNorm 等归一化细节）：

$$
c_i=W_{\mathrm{down}}x_i,\qquad
k_{i,C}^{(h)}=U_K^{(h)}c_i,\qquad
v_i^{(h)}=U_V^{(h)}c_i.
$$

然而，若推理阶段在每一步都显式将历史 $c_i$ 展开为高维的多头 $k_{i,C}^{(h)}$ 与 $v_i^{(h)}$，低秩压缩带来的显存与访存收益将被大幅抵消。MLA 的第一项关键设计是**矩阵吸收（Matrix Absorption）**：利用矩阵乘法结合律，在推理阶段将键上投影矩阵 $U_K^{(h)}$ 吸收至当前步的 Query 侧，并将值上投影矩阵 $U_V^{(h)}$ 后置到加权聚合之后执行：

$$
(q_{t,C}^{(h)})^\top U_K^{(h)}c_i
=\big((U_K^{(h)})^\top q_{t,C}^{(h)}\big)^\top c_i,
\qquad
o_t^{(h)}=U_V^{(h)}\sum_{i=1}^{t}a_{t,i}^{(h)}c_i.
$$

由此，解码全程可直接基于紧凑潜变量 $c_i$ 完成注意力打分与加权聚合，无需在显存中物化展开后的多头历史 K/V。

**为何必须引入解耦 RoPE（Decoupled RoPE）？** 主流大模型普遍采用旋转位置编码（RoPE）注入相对位置信息，其数学形式是在位置 $i$ 施加与位置相关的正交旋转矩阵 $R_i$。若直接对重构后的内容 Key 施加 RoPE，点积项将变为 $(q_{t}^{(h)})^\top R_t^\top R_i U_K^{(h)} c_i$——由于位置相关矩阵 $R_i$ 介入 Query 与 $U_K^{(h)}$ 之间，导致 $U_K^{(h)}$ 无法跨位置离线吸收到 Query 侧，矩阵吸收机制随之失效。

为化解这一冲突，MLA 将注意力计算解耦为两条独立分支：
- **内容分支（NoPE）**：不施加位置编码，通过共享潜变量 $c_i$ 进行低秩缓存，完整保留矩阵吸收能力；
- **位置分支（RoPE）**：另从 $x_i$ 投影出一个低维且跨头共享的位置 Key，按位置 $i$ 施加 RoPE 得到 $k_{i,R}=\operatorname{RoPE}_i(W_{\mathrm{KR}}x_i)\in\mathbb R^{d_R}$，与 $c_i$ 一同写入 KV Cache。当前步的 Query 也经独立的低秩路径展开为各头的内容 Query 与旋转后的位置 Query。

![MLA 的低秩 KV 与解耦 RoPE](./assets/MLA低秩与推理缓存.png)

*图 3．MLA 的低秩压缩路径与解耦 RoPE 结构（维度以 DeepSeek-V2 为例）。右侧斜纹框标示每个历史位置持久化写入 KV Cache 的两份张量：512 维的内容潜变量 $c_i$ 与 64 维的旋转位置 Key $k_{i,R}$，合计 576 个元素且由所有注意力头共享。见 [DeepSeek-V2 技术报告，图 3 与 §2.1.2–2.1.3](https://arxiv.org/html/2405.04434#S2.F3)。*

最终的注意力匹配分数等于内容项与位置项之和再经尺度缩放（$d_C$ 为单头内容维度）：

$$
s_{t,i}^{(h)}=
\frac{(q_{t,C}^{(h)})^\top U_K^{(h)}c_i+(q_{t,R}^{(h)})^\top k_{i,R}}
{\sqrt{d_C+d_R}}.
$$

以 DeepSeek-V2 为例：该模型配置了 128 个 Query 头，若按 $d_k=d_v=128$ 采用标准 MHA，每 token 每层需缓存 $128\times 256=32{,}768$ 个元素；而 MLA 取 $r=512$、$d_R=64$，**每 token 每层仅缓存 576 个元素，相比同头数 MHA 的缓存压缩率超过 98%**。需要指出的是，稠密 MLA 仍需对完整可见前缀执行全量打分，Prefill 阶段的 $O(N^2)$ 计算复杂度依然存在；后续模型可将 MLA 的低秩存储与下一节的动态稀疏访问机制组合使用。见 [DeepSeek-V2 技术报告，§2.1、§3.1.2](https://arxiv.org/html/2405.04434)。

<details>
<summary><strong>参考实现：MLA 缓存写入与矩阵吸收（PyTorch）</strong></summary>

`c_new` 为已归一化的 KV 潜变量，`key_rope_new` 为已施加 RoPE 的共享位置 Key。`q_content` 和 `q_rope` 分别为形状 `[B, H, D_C]` 和 `[B, H, D_R]` 的当前步 Query，后者已完成位置旋转。`scale` 接收模型配置中的注意力缩放系数。

```python
import torch

def mla_attention(q_content, q_rope, c, key_rope, up_k, up_v, scale):
    # c: [B, L, r]，key_rope: [B, L, D_R]
    # up_k: [H, D_C, r]，up_v: [H, D_V, r]

    # 1. 矩阵吸收：将 up_k 提前作用于当前步 Query，映射至 r 维 KV 潜空间
    q_latent = torch.einsum("bhd,hdr->bhr", q_content, up_k)
    # 2. 在潜空间计算内容注意力分数，并与解耦位置分数相加后归一化
    content = torch.einsum("bhr,blr->bhl", q_latent, c)
    position = torch.einsum("bhd,bld->bhl", q_rope, key_rope)
    weights = ((content + position) * scale).softmax(dim=-1, dtype=torch.float32)

    # 3. 先在潜空间按注意力权重聚合历史 c，再统一通过 up_v 投影至各头 Value 维度
    latent_out = torch.einsum("bhl,blr->bhr", weights.to(c.dtype), c)
    return torch.einsum("bhr,hvr->bhv", latent_out, up_v)

def mla_decode(q_content, q_rope, c_new, key_rope_new,
               c_cache, rope_cache, up_k, up_v, pos, scale):
    c_cache[:, pos].copy_(c_new)
    rope_cache[:, pos].copy_(key_rope_new)
    return mla_attention(q_content, q_rope, c_cache[:, :pos + 1],
                         rope_cache[:, :pos + 1], up_k, up_v, scale)
```

函数输出各头表征 `[B, H, D_V]`，后续拼接并执行输出投影。见 [DeepSeek-V3 官方推理代码中的 MLA 吸收分支](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)。

</details>

---

## 3. 动态稀疏注意力：两阶段索引检索与粒度演进（DSA → QSA）

MLA 有效缓解了长上下文下的 KV Cache 显存压力，但全量稠密注意力在超长序列上的二次方计算开销依然严峻。实证研究表明，长上下文中的注意力权重分布往往呈现高度稀疏性——仅有少数关键历史 token 对当前步的表征聚合起主导作用。

**动态稀疏注意力**由此引入**“轻量索引粗筛 + 主注意力精算”的两阶段范式**：先由轻量级索引器快速评估历史前缀的相关性，动态筛选出候选位置集合；再将主注意力的打分与 softmax 归一化严格限定在该稀疏子集内。与静态局部窗口（Sliding Window Attention，仅保留固定近邻而截断远距上下文）不同，动态稀疏机制能够依据当前 Query **动态构造候选位置集合**，在大幅削减主注意力计算量的同时维持长程关键信息的召回能力。

在工程演进上，这一范式沿着**索引粒度**分化出两个代表性方案：**DeepSeek-V3.2 的 DSA** 在 **token 级**执行索引打分，而 **Qwen3.8-Flash-Next 的 QSA** 可视为同源范式的**微块级（Micro-block）变体**——通过沿序列轴压缩索引器 Key 进一步降低索引与 Top-K 选集开销，同时在主注意力侧仍展开读取原始 token 级 K/V。

### 3.1 Token 级索引：DeepSeek Sparse Attention（DSA）

![DSA 的索引打分与主注意力打分](./assets/DSA索引与精读.png)

*图 4．DSA 的索引筛选与主注意力计算流程（示意 6 个可见位置、稀疏预算 $K=3$）。Lightning Indexer 先给出轻量索引分数并选出 Top-K 位置集合 $\mathcal J_6=\{2,5,6\}$；主注意力仅加载该选集对应的历史 KV，并在选集内部重新计算匹配分数与 softmax 权重。见 [DeepSeek-V3.2 技术报告，§2.1](https://arxiv.org/html/2512.02556#S2.SS1)。*

在 DeepSeek-V3.2 的设计中，**Lightning Indexer（闪电索引器）** 拥有独立的轻量 Query、Key 与头权重（上标 $I$ 表示索引器，$H_I$ 为索引器 Query 头数，索引 Key 在各索引头之间共享，呈 MQA 结构）。索引器为每个可见位置 $i$ 计算相关性分数 $I_{t,i}$，并选取分数最高的前 $\min(K,t)$ 个位置构成选集 $\mathcal J_t$：

$$
I_{t,i}=\sum_{j=1}^{H_I}w_{t,j}^{I}\,
\operatorname{ReLU}\!\left((q_{t,j}^{I})^\top k_i^{I}\right),\qquad
\mathcal J_t=\operatorname{TopKIndices}_{i\in\{1,\ldots,t\}}
\left(I_{t,i},\min(K,t)\right).
$$

当前 token 的所有主注意力头共享选定的位置集合 $\mathcal J_t$，随后各头基于自身的主注意力打分 $s_{t,i}^{(h)}$ 在 $\mathcal J_t$ 内执行局部 softmax 归一化并加权读出 Value（例如当 $\mathcal J_t=\{2,5,6\}$ 时，softmax 分母仅对该三个位置求和）：

$$
o_t^{(h)}=\sum_{i\in\mathcal J_t}
\frac{\exp(s_{t,i}^{(h)})}{\sum_{j\in\mathcal J_t}\exp(s_{t,j}^{(h)})}
v_i^{(h)}.
$$

![DeepSeek-V3.2 原论文 DSA 架构图](./assets/DSA原论文结构图.png)

*图 5．DeepSeek-V3.2 原论文中的注意力架构图（DSA 嵌入 MLA 吸收模式）。右侧绿色通路展示了 Lightning Indexer 接收经部分 RoPE 编码的索引 $q_{t,j}^{I}, k_t^{I}$ 与头权重 $w_{t,j}^{I}$，经 Top-k Selector 从历史 MLA 缓存 $\{[c_t^{KV}; k_t^R]\}$ 与 $c_t^{KV}$ 中筛选子集后，送入核心注意力（MQA 吸收形态）完成计算。来源：[DeepSeek-V3.2 技术报告，Figure 2](https://arxiv.org/html/2512.02556#S2.F2)。*

**索引器仍扫描全前缀，计算收益来自何处？** 原版 Lightning Indexer 在渐近复杂度上仍需逐 token 遍历完整因果前缀——整段 Prefill 仍保留 $O(N^2)$ 项，单步 Decode 扫描量随前缀长度线性增长，且附带 Top-K 选择与稀疏索引读取（Gather）开销。尽管如此，DSA 依然能够带来显著的端到端加速，核心原因在于**索引器与主注意力在计算常数因子上存在量级差异**：

- **索引器侧（极低常数因子）**：采用较少索引头数与跨头共享的索引 Key，以计算开销极低的 $\operatorname{ReLU}$ 替代高成本的指数运算与 softmax 归约，并支持 **FP8 低精度**高效执行；
- **主注意力侧（高算力与访存密度）**：包含完整多头结构、高精度潜变量聚合与 softmax 归一化。DSA 将主注意力的 Prefill 计算复杂度由 $O(N^2)$ 降至 $O(NK)$；在 $N=128\text{K}$、$K=2{,}048$ 时，**主注意力每步访问的历史位置数缩减至稠密注意力的 $1/64$**。

在存储复杂度方面，由于任意历史 token 均可能在后续解码步中被新的 Query 重新召回，推理系统仍需以 $O(N)$ 空间持久保存主注意力缓存（如 MLA 潜变量与解耦位置 Key）以及用于粗筛的索引 Key。见 [DeepSeek-V3.2 技术报告，§2.3](https://arxiv.org/html/2512.02556#S2.SS3)。

<details>
<summary><strong>参考实现：DSA 索引打分与稀疏读取（PyTorch）</strong></summary>

单步示例复用上一节的 `mla_attention`。主注意力缓存与索引 Key 缓存均已写入当前 token 并切片至可见前缀。索引 Query、索引 Key 与头权重的形状分别为 `[B, H_I, D_I]`、`[B, L, D_I]`、`[B, H_I]`。

```python
import torch

def dsa_decode(q_index, index_keys, index_weight,
               q_content, q_rope, c, key_rope, up_k, up_v, top_k, scale):
    # 1. 轻量索引打分：基于 ReLU 激活与跨头加权求和评估全前缀相关性
    per_head = torch.einsum("bhd,bld->bhl", q_index, index_keys).relu()
    index_scores = (per_head * index_weight.unsqueeze(-1)).sum(dim=1)

    # 2. 动态 Top-K 选集（同一样本的所有主注意力头共享该位置索引集合）
    positions = index_scores.topk(min(top_k, index_keys.size(1)), dim=-1).indices

    # 3. 稀疏 Gather 与主注意力精算：仅对选中位置重新打分并执行 softmax
    batch = torch.arange(c.size(0), device=c.device)[:, None]
    return mla_attention(q_content, q_rope, c[batch, positions],
                         key_rope[batch, positions], up_k, up_v, scale)
```

官方 V3.2-Exp 参考实现通过注意力掩码达成等价的选集归一化；此处显式按索引收集条目以清晰展现稀疏访存逻辑，并省略了索引器的 FP8 量化计算与分布式同步细节。见 [DeepSeek-V3.2-Exp 官方 Indexer 与 MLA 实现](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py)。

</details>

### 3.2 微块级索引变体：Qwen3.8-Flash-Next QSA

在 DSA 中，尽管索引器单步常数因子极低，但逐 token 打分与全前缀 Top-K 选集在超长上下文下仍会累积可观开销。**Qwen3.8-Flash-Next 的 QSA** 沿袭了与 DSA 相同的“MQA 轻量索引器 + ReLU 跨头求和 + 主注意力精算”双通路框架，但核心改进在于**将索引器的候选项从单个 token 压缩为连续微块（Micro-block，块大小 $r$，如 $r=4$）**：

- **压缩对象严格限定在索引器 Key 的序列轴**：索引器将每 $r$ 个连续 token 的原始索引 Key 平均池化为一个块级 Key，使候选数由 $N$ 降至 $\lfloor N/r \rfloor$，从而以 $r$ 倍缩减索引打分与 Top-K 排序开销；
- **索引器 Query 与主注意力 K/V 保持逐 token 原粒度**：压缩块仅用于决定“读取哪些位置”，选块后会**展开回原始 token 索引**，主注意力依然读取独立的原始 K/V 并执行 token 级 softmax，不将压缩块作为摘要 Value。

![Qwen3.8-Flash-Next 原论文 QSA 架构图](./assets/QSA原论文结构图.png)

*图 6．Qwen3.8-Next 原论文中的 QSA 架构总览。左上方为压缩轻量索引器，可见 K 通路严格按 `AvgPool → Zero-Centered RMSNorm → Partial RoPE` 顺序构造块级键并经 Top-k Selector 输出 `topk indices`；右上方为使用独立逐 token $q, k, v$ 的稀疏核心注意力（附带 Sigmoid 输出门控）；底部对照展示了索引器的因果块掩码（Compressed Attention Mask）与主注意力的微块稀疏掩码（Micro-Block Sparse Attention Mask，含未满块的因果尾段）。来源：[On the Design of Qwen3.8-Next Architecture，Figure 3](https://arxiv.org/html/2608.30320#S2.F3)。*

为对齐论文索引习惯，下文记 token 位置 $t$ 与块编号 $b$ 均从 $0$ 开始，$r$ 为每块 token 数，$H_I$ 与 $d_I$ 分别为索引器 Query 头数与单头维度，$k^{I}$ 为未池化的原始索引 Key。QSA 的完整路由与计算分为四步：

**步骤一：先池化内容，再归一化与赋位置。** 对第 $b$ 个完整块内的 $r$ 个原始索引 Key 求均值，随后**按严格顺序**依次执行 RMSNorm 与以块起点位置 $br$ 为坐标的部分旋转位置编码（Partial RoPE, $\operatorname{PRoPE}$）；索引 Query 同样逐 token 施加 RMSNorm 与位置 $t$ 的 $\operatorname{PRoPE}$：

$$
u_b=\frac{1}{r}\sum_{j=0}^{r-1}k_{br+j}^{I},\qquad
\bar k_b=\operatorname{PRoPE}\!\left(\operatorname{RMSNorm}(u_b),\,br\right),\qquad
q_t^{I,h}=\operatorname{PRoPE}\!\left(\operatorname{RMSNorm}(W_Q^{I,h}x_t),\,t\right).
$$

上述顺序不可随意交换：若先对块内各 token 施加不同相位的 RoPE 再求均值，旋转相位差会扭曲池化后的内容向量；RMSNorm 属于非线性变换，同样不能前置到平均池化之前。

**步骤二：仅对完整可见的因果块执行 MQA 索引打分。** 在位置 $t$，已完整可见的因果块数量为 $m_t=\lfloor(t+1)/r\rfloor$（块编号 $b\in\{0,\ldots,m_t-1\}$，禁止提前池化含未来 token 的不完整块）。索引器跨头共享单个块级 Key，先逐头 $\operatorname{ReLU}$ 再跨头求和（避免单一头的负相关抵消其他头的正相关性证据）：

$$
s_{t,b}=\frac{1}{\sqrt{d_I}}\sum_{h=1}^{H_I}\operatorname{ReLU}\!\left(\langle q_t^{I,h},\,\bar k_b\rangle\right).
$$

**步骤三：选块、展开与因果尾段保留。** 设完整块的 token 预算为 $K$（当 $K$ 可被 $r$ 整除时，选块预算 $B=K/r$；一般配置下取 $\lceil K/r\rceil$ 并在展开后截断）。当完整块数 $m_t \le B$ 时全部保留；否则按块分数 $s_{t,:m_t}$ 取 Top-$B$ 块并展开为原始 token 索引，同时**无条件追加**尚未凑满一整块的因果尾段 $\{rm_t,\ldots,t\}$：

$$
\mathcal S_t=\operatorname{Expand}\!\left(\operatorname{TopB}(s_{t,:m_t})\right)\cup\{rm_t,\ldots,t\}.
$$

尾段长度为 $(t+1)\bmod r \in [0, r-1]$，因此单步主注意力可见位置总数不超过 $K+r-1$（例如 $K=2{,}048, r=4$ 时最多读取 $2{,}051$ 个 token）。需要注意的是，**尾段保留并非固定保留最近 $r$ 个 token**：当 $(t+1)\bmod r=0$（恰好凑满新块）时尾段为空，刚完成的最新块也会与历史块一同参与 Top-$B$ 竞争，同样可能被筛除。

**步骤四：回到原始 K/V 执行主注意力精确 softmax。** 主注意力按 $\mathcal S_t$ 读取各自独立的原始 $K, V$，在选集内重新计算 token 级匹配分数并做归一化聚合（同块内的不同 token 仍拥有彼此独立的注意力权重，被丢弃的 token 既不进入分子也不进入分母）：

$$
o_t^{(h)}=\sum_{i\in\mathcal S_t}
\frac{\exp(s_{t,i}^{(h)})}{\sum_{j\in\mathcal S_t}\exp(s_{t,j}^{(h)})}
v_i^{(h)}.
$$

**训练机制与复杂度辨析**：在原论文训练流程中，QSA 先通过蒸馏训练索引器（对教师模型的 token 级注意力权重做 **MaxPool** 生成块级监督分布——这与对输入索引 Key 做 **AvgPool** 相互独立——并用 KL 散度直接监督索引打分，绕过离散 Top-K 不可导的限制），随后进入稀疏阶段联合优化主干与索引器。在复杂度与缓存开销上需注意两点边界：
- **索引器仍为二次复杂度**：固定块大小 $r$ 时，索引打分由 $O(N^2 H_I d_I)$ 降至 $O(N^2 H_I d_I / r)$，属于 **$r$ 倍常数因子缩减**，并非线性注意力；
- **主 KV Cache 未缩小 $r$ 倍**：主注意力仍需按展开后的索引读取原始 token 级 K/V，因此主 KV Cache 仍按原维度保留，缩减至 $1/r$ 的是**索引器 Key 缓存**；同时，块内平均池化可能稀释或抵消单个高显著 token 的信号，且整块选入会带来一定的预算粒度损耗。

见 [On the Design of Qwen3.8-Next Architecture，§2.1.2](https://arxiv.org/html/2608.30320#S2.SS1.SSS2)、[Transformers Qwen4ExpTextQSAIndexer 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py) 及 [NeMo qsa.py 适配实现](https://github.com/NVIDIA-NeMo/Automodel/blob/main/nemo_automodel/components/models/qwen3_8_flash_next/qsa.py)。

<details>
<summary><strong>参考实现：QSA 块级路由与主注意力读取（PyTorch）</strong></summary>

以下教学示例演示单步解码（位置 `t` 从 `0` 开始）的 QSA 核心路径，包括完整块索引 Key 的构造顺序、MQA 块打分、选块展开、尾段拼接以及原始 token 级主 KV Gather。

```python
import math
import torch
import torch.nn.functional as F

def qsa_pool_block_key(raw_k_block, block_start_pos, rms_norm, apply_partial_rope):
    """每满 r 个 token 构建一个因果块索引 Key（严格顺序：AvgPool -> RMSNorm -> PRoPE）。"""
    # raw_k_block: [B, r, D_I]
    pooled = raw_k_block.mean(dim=1)  # 沿序列轴对块内 r 个 token 求均值 -> [B, D_I]
    return apply_partial_rope(rms_norm(pooled), pos=block_start_pos)

def qsa_decode(q_index, block_keys, q_main, k_cache, v_cache, t, r=4, budget=2048):
    # q_index: [B, H_I, D_I]（已完成 RMSNorm 与位置 t 的 Partial RoPE）
    # block_keys: [B, M, D_I]，M = (t + 1) // r 为完整可见因果块数
    # q_main: [B, H, 1, D]；k_cache / v_cache: [B, G, t + 1, D]（原始逐 token 主缓存）
    B, M, D_I = block_keys.shape
    device = block_keys.device
    block_budget = budget // r

    # 1. MQA 块级索引打分：逐头 ReLU 后跨头求和
    if M > 0:
        per_head = torch.einsum("bhd,bmd->bhm", q_index, block_keys).relu()
        block_scores = per_head.sum(dim=1) / math.sqrt(D_I)  # [B, M]
        if M <= block_budget:
            blocks = torch.arange(M, device=device).expand(B, M)
        else:
            blocks = block_scores.topk(block_budget, dim=-1).indices  # [B, block_budget]
        # 2. 将选中块展开回原始 token 索引
        offsets = torch.arange(r, device=device)
        expanded = (blocks.unsqueeze(-1) * r + offsets).reshape(B, -1)
    else:
        expanded = torch.empty((B, 0), dtype=torch.long, device=device)

    # 3. 无条件追加未满一整块的因果尾段 {M*r, ..., t}（长度 0 ~ r-1）
    tail = torch.arange(M * r, t + 1, device=device).expand(B, -1)
    positions = torch.cat([expanded, tail], dim=-1)  # [B, <= budget + r - 1]

    # 4. 按原始 token 索引从主 KV Cache Gather，并在选集内执行主注意力精算
    idx = positions[:, None, :, None].expand(B, k_cache.size(1), -1, k_cache.size(-1))
    k_sel = k_cache.gather(dim=2, index=idx)  # [B, G, L_sel, D]
    v_sel = v_cache.gather(dim=2, index=idx)
    group_size = q_main.size(1) // k_sel.size(1)
    k_sel = k_sel.repeat_interleave(group_size, dim=1)
    v_sel = v_sel.repeat_interleave(group_size, dim=1)
    return F.scaled_dot_product_attention(q_main, k_sel, v_sel, is_causal=False)
```

</details>

### 3.3 DSA 与 QSA 核心机制对照

QSA 在架构脉络上可视为 DSA 范式向**块级索引路由**的延伸。下表总结两者的共性与关键差异：

| 对比维度 | DeepSeek-V3.2 DSA | Qwen3.8-Flash-Next QSA |
| --- | --- | --- |
| **核心范式** | 两阶段动态稀疏（MQA 轻量索引器 + 主注意力精算） | 两阶段动态稀疏（MQA 轻量索引器 + 主注意力精算） |
| **索引候选粒度** | **Token 级**（逐位置打分与 Top-$K$ 选集） | **微块级**（每 $r$ 个 token 池化为 1 个因果块，选 Top-$B$ 块后展开） |
| **索引 Key 构造** | 逐 token 投影生成索引 Key | 严格按 `AvgPool → RMSNorm → Partial RoPE(块起点)` 生成块级 Key |
| **索引打分形式** | 逐头 $\operatorname{ReLU}$ 后按可学习头权重 $w_{t,j}^{I}$ 跨头加权求和 | 逐头 $\operatorname{ReLU}$ 后跨头求和并按 $1/\sqrt{d_I}$ 缩放 |
| **可见位置上限与边界** | $\le K$ 个 token | $\le K + r - 1$ 个 token（Top-$B$ 完整块展开 + 未满块的因果尾段） |
| **索引器计算与缓存** | Prefill $O(N^2 H_I d_I)$；索引 Key 存 $N$ 条 | Prefill $O(N^2 H_I d_I / r)$；索引 Key 存 $\lfloor N/r \rfloor$ 条（缩减至 $1/r$） |
| **主注意力读取与缓存** | 稀疏 Gather 原始 token 级主缓存（如 MLA 潜变量） | 稀疏 Gather 原始 token 级主 K/V（**主 KV Cache 不因 $r$ 缩小**） |
| **核心权衡** | Token 级选择精度高，但超长上下文下索引与 Top-$K$ 开销更大 | 索引与 Top-$K$ 开销缩减 $r$ 倍，但块平均存在单 token 信号稀释与选块粒度冗余 |

---

## 4. 循环式线性注意力：固定维度的状态递推与选择性遗忘

无论是低秩潜变量压缩（MLA）还是动态稀疏检索（DSA / QSA），其推理历史缓存均随序列长度呈 $O(N)$ 线性增长。**循环式线性注意力（Recurrent Linear Attention）**则从根本上改变了历史信息的存储范式：放弃维护逐 token 增长的 KV Cache，转而将前缀语义持续压缩至**固定形状的矩阵隐状态（Fixed-Size Matrix State）**中，从而将单步解码的计算与显存复杂度同时降至 $O(1)$。

该技术路线经历了三个关键演进阶段：**核化线性注意力（无衰减外积累加）→ 引入误差校正的 DeltaNet → 结合细粒度遗忘门控的 Gated DeltaNet / KDA**。

### 4.1 核化线性注意力：基于特征映射的关联记忆累加

标准 softmax 注意力的指数归一化将 $q_t$ 与 $k_i$ 紧耦合，迫使模型显式构建 $N\times N$ 的注意力矩阵。核化线性注意力将相似度核函数表达为可分解的特征映射内积 $\kappa(q,k)=\phi(q)^\top\phi(k)$（$\phi:\mathbb R^{d_k}\to\mathbb R^m$ 为非负特征映射），由此可借助矩阵乘法结合律交换加权求和顺序：不再保存所有历史 $(k_i, v_i)$，而是将每步的外积 $\phi(k_t)v_t^\top$ 持续累加至固定维度的关联记忆矩阵 $S_t\in\mathbb R^{m\times d_v}$ 中。

以下省略头下标（各头独立维护自身状态），初值 $S_0=0$、$z_0=0$，并假定分母为正：

$$
\begin{aligned}
S_t &= S_{t-1}+\phi(k_t)v_t^\top, & S_t&\in\mathbb R^{m\times d_v},\\
z_t &= z_{t-1}+\phi(k_t), & z_t&\in\mathbb R^m,\\
o_t &= \frac{S_t^\top\phi(q_t)}{z_t^\top\phi(q_t)}.
\end{aligned}
$$

展开分子恰好对应 $\sum_{i\le t}v_i\,\kappa(q_t,k_i)$，分母为相应相似度之和。由于每步仅需执行一次外积累加与矩阵向量乘，**状态维度与单步计算代价完全独立于历史序列长度**。该递推形式精确等价于所选核函数 $\kappa$，但采用有限维特征映射替代标准指数核后，其建模表达力取决于具体特征映射构造。见 [Katharopoulos 等，*Transformers are RNNs*](https://arxiv.org/abs/2006.16236)。

<details>
<summary><strong>参考实现：核化线性注意力单步递推（PyTorch）</strong></summary>

单头示例采用经典特征映射 $\phi(x)=\operatorname{ELU}(x)+1$。以零矩阵 `state` 和零向量 `normalizer` 初始化，并将每步更新后的状态传递至下一时间步。

```python
import torch
import torch.nn.functional as F

def kernel_linear_step(q, k, v, state, normalizer, eps=1e-6):
    q_feature, k_feature = F.elu(q) + 1, F.elu(k) + 1
    # 累加外积构建固定形状的关联记忆状态，并同步更新归一化分母统计量
    new_state = state + torch.outer(k_feature, v)  # [m, D_V]
    new_normalizer = normalizer + k_feature       # [m]
    # 直接基于当前状态执行 O(1) 读出
    out = (q_feature @ new_state) / (q_feature @ new_normalizer + eps)
    return out, new_state, new_normalizer
```

见 [论文作者的 fast-transformers 循环实现](https://github.com/idiap/fast-transformers/blob/master/fast_transformers/recurrent/attention/self_attention/linear_attention.py)。

</details>

### 4.2 DeltaNet 与 KDA：误差校正覆写与逐通道门控衰减

上述核化线性注意力采用无衰减的纯外积累加更新（$S_t = S_{t-1} + \phi(k_t)v_t^\top$），在长序列建模中面临严峻的**状态容量饱和与键值干扰（Interference）**问题：由于矩阵状态维度恒定且缺乏衰减与纠错机制，相近的 Key 反复叠加写入会导致历史表征发生混叠，检索信噪比随上下文拉长迅速退化。

为充分释放固定维度关联记忆的存储容量，后续研究引入了两项关键状态更新机制：

1. **Delta Rule 误差校正覆写（DeltaNet）**：在写入新键值对 $(k_t, v_t)$ 前，先以当前 $k_t$ 从旧状态中检索预测值 $\widehat v_t$，再仅将预测残差 $(v_t - \widehat v_t)$ 沿 $k_t$ 方向写入，实现类似在线梯度更新的定向键值覆写。
2. **输入依赖的选择性遗忘门控（Gated DeltaNet → KDA）**：在误差写入之前先对旧状态施加衰减系数 $\alpha_t$，主动衰减过时上下文的权重。**Gated DeltaNet** 采用标量门控对整份状态执行统一衰减；Kimi Linear 提出的 **KDA（Kimi Delta Attention）** 则进一步细化为**逐通道门控衰减**（$\alpha_t\in\mathbb R^{d_k}$），允许各特征通道以差异化的时间尺度自主调控记忆保留率。

记单头列向量为 $q_t,k_t\in\mathbb R^{d_k}$、$v_t\in\mathbb R^{d_v}$，矩阵状态为 $S_t\in\mathbb R^{d_k\times d_v}$，上述三代更新规则可统一表达为：

$$
\begin{aligned}
\bar S_t &= \operatorname{Diag}(\alpha_t)S_{t-1}, && \text{（1. 逐通道状态衰减）}\\
\widehat v_t &= \bar S_t^\top k_t, && \text{（2. 检索当前 Key 对应的旧 Value 预测）}\\
S_t &= \bar S_t+\beta_t k_t(v_t-\widehat v_t)^\top, && \text{（3. 沿 Key 方向执行误差校正写入）}\\
o_t &= S_t^\top q_t. && \text{（4. 基于更新后状态执行 Query 读出）}
\end{aligned}
$$

![循环式线性注意力的状态传递](./assets/线性注意力状态传递.png)

*图 7．单头 KDA 在相邻解码步之间的状态递推过程。横向箭头持续复用并更新固定形状的矩阵状态 $S_{t-1}\to S_t\to S_{t+1}$，下方分支利用更新后的当前状态与 $q_t$ 读出本步输出 $o_t$。示意图依据 [Kimi Linear 技术报告，§3](https://arxiv.org/html/2510.26692#S3) 绘制。*

上述统一形式清晰刻画了三者的包含关系：令 $\alpha_t=\mathbf 1$ 即退化为基础 **DeltaNet**；令 $\alpha_t$ 为各通道相等的标量系数即对应 **Gated DeltaNet**；保留逐通道向量 $\alpha_t$ 即为 **KDA**。标量步长 $\beta_t$ 控制误差写入强度——当满足 $\|k_t\|_2=1$ 且 $\beta_t=1$ 时，更新后精确满足 $S_t^\top k_t=v_t$，即完成了针对该 Key 的无损键值覆写。

![Gated DeltaNet 原论文模块与混合架构图](./assets/GatedDeltaNet原论文结构图.png)

*图 8．Gated DeltaNet 原论文中的模块设计与混合架构示意。右侧展示了单层 Gated DeltaNet 的典型算子流：$q, k$ 经 `Linear → ShortConv → SiLU → L2 Norm`，$v$ 经 `Linear → ShortConv → SiLU`，$\alpha, \beta$ 经独立投影进入 Gated Delta Rule 核心，输出经 `Norm` 与门控分支相乘后线性投影；左侧展示了与滑动窗口注意力（SWA）及 Mamba2 交错堆叠的混合架构变体（H1 / H2）。来源：[Gated Delta Networks 原论文（ICLR 2025），Figure 1](https://arxiv.org/abs/2412.06464)。*

在训练与 Prefill 阶段，这类线性循环层可通过**分块并行算法（Chunkwise Parallelism）**充分利用 GPU 矩阵计算单元（Tensor Core），避免逐 token 串行执行的性能瓶颈。同时，鉴于固定状态矩阵的有损压缩本质会削弱**长程精确召回**（如超长上下文中的关键事实提取、精确键值检索与上下文复制等任务），工业界广泛采用**混合架构（Hybrid Architecture）**进行能力互补——例如 **Kimi Linear 以 3:1 的比例交错堆叠 KDA 层与稠密 MLA 层**，由线性循环层主导长序列吞吐与显存优化，由周期性嵌入的全注意力层保障全局精确检索能力（核算整网缓存开销时需对两类层分别计入）。见 [DeltaNet 原论文](https://arxiv.org/abs/2406.06484)、[Gated Delta Networks 原论文](https://arxiv.org/abs/2412.06464) 及 [Kimi Linear 技术报告，§3–4](https://arxiv.org/html/2510.26692)。

![Kimi Linear 原论文 3:1 混合架构与 KDA 模块图](./assets/KDA原论文结构图.png)

*图 9．Kimi Linear 原论文中的整体架构与 KDA 模块展开图。左侧展示层级混合模式——以 $N=3$ 层 KDA 搭配 1 层无位置编码（NoPE）的稠密 MLA 交替堆叠；右下方展示了 KDA 的内部通路，在短卷积与 L2 归一化基础上引入了低秩遗忘门控与低秩 Sigmoid 输出门控；右上方为 MoE 通道混合层。来源：[Kimi Linear 技术报告，Figure 3](https://arxiv.org/html/2510.26692)。*

<details>
<summary><strong>参考实现：DeltaNet / Gated DeltaNet / KDA 统一递推（PyTorch）</strong></summary>

单头状态形状为 `[D_K, D_V]`，初值为零。`alpha` 直接传入衰减系数，`beta` 传入已计算的标量更新门，`q` 和 `k` 为完成相应归一化与缩放后的向量。

```python
import torch

def delta_step(q, k, v, state, alpha, beta):
    # 1. 门控衰减：对旧状态施加标量或逐通道遗忘
    decayed = state * alpha[..., None]
    # 2. 误差计算：预测当前 k 对应的旧值并与目标 v 求残差
    error = v - k @ decayed
    # 3. 秩一更新：沿 k 方向按步长 beta 写入误差校正项
    new_state = decayed + torch.outer(k, beta * error)
    # 4. 状态读出：用当前 q 读取更新后的状态矩阵
    return q @ new_state, new_state

# 通过调整 alpha 的张量形态，统一覆盖三代机制：
# alpha 为标量张量 1       → DeltaNet
# alpha 为标量衰减系数     → Gated DeltaNet
# alpha 为 [D_K] 通道系数  → KDA
```

KDA 的实际融合算子（Fused Kernel）会将对数衰减门转换为衰减系数，并在单次内核启动内完成误差计算、秩一更新与 Query 读出。见 [MoonshotAI 的 Kimi Linear 仓库](https://github.com/MoonshotAI/Kimi-Linear) 及 [FLA KDA 递推内核](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/fused_recurrent.py)。

</details>

### 4.3 延伸：具有数学对偶性的状态空间模型（Mamba）

除从注意力机制演化而来的线性注意力外，另一类追求 $O(1)$ 状态递推的代表性架构是源自控制理论的**选择性状态空间模型（Selective State Space Model, SSM）**，典型代表为 Mamba 与 Mamba-2。

其离散化状态转移与输出方程可简化写作 $s_t=\bar A_t s_{t-1}+\bar B_t x_t$、$y_t=C_t s_t$。尽管符号体系与注意力的 `Q/K/V` 不同，但核心计算结构与门控线性注意力高度同构——同样由输入动态调控旧状态的衰减系数（$\bar A_t$）与新输入的写入强度（$\bar B_t x_t$），再经读出投影（$C_t$）生成输出。Mamba-2 进一步提出了**结构化状态空间对偶性（Structured State Space Duality, SSD）**，在数学上严格建立了结构化 SSM 与线性注意力之间的等价联系。见 [Mamba 原论文](https://arxiv.org/abs/2312.00752) 及 [Mamba-2 / SSD 原论文](https://arxiv.org/abs/2405.21060)。

![Mamba 与 Mamba-2 原论文模块架构对比图](./assets/Mamba原论文结构图.png)

*图 10．Mamba-2 原论文中 Sequential Mamba Block（左，Mamba-1）与 Parallel Mamba Block（右，Mamba-2）的架构对比。Mamba-2 将 $A, X, B, C$ 的输入投影并行化并在输出投影前加入归一化层（N）；对比图 8 与图 9 可见，其“线性投影 → 短卷积 → 激活 → 状态递推 → 归一化与门控输出”的模块骨架与 Gated DeltaNet / KDA 高度同构。来源：[Mamba-2 / SSD 原论文，Figure 6](https://arxiv.org/html/2405.21060#S7.F6)。*

<details>
<summary><strong>参考实现：Mamba 单步 SSM 核心递推（PyTorch）</strong></summary>

以下展示 Mamba 的单样本 SSM 核心更新。`delta` 已过 softplus，`a` 与 `state` 的形状均为 `[channels, state_dim]`，`b`、`c` 为当前时间步的输入与读出系数，形状为 `[state_dim]`。

```python
def mamba_ssm_step(x, delta, a, b, c, skip, state):
    dt = delta[:, None]
    # 离散化状态转移：指数衰减项 + 输入写入项
    new_state = (dt * a).exp() * state + (dt * x[:, None]) * b
    # 状态读出并叠加跳跃连接（D 残差项）
    out = new_state @ c + skip * x
    return out, new_state
```

官方 `Mamba.step` 还在进入状态递推前维护局部因果卷积缓存，并在状态读出后应用门控激活与输出投影。见 [Mamba 官方 Mamba.step 实现](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py)。

</details>

---

## 5. 复杂度分析、128K 显存估算与架构权衡

### 5.1 渐近计算与存储复杂度

下表对比单层注意力模块随上下文长度 $N$ 增长的核心计算复杂度与持久化缓存开销（固定头数、头维度与分块大小，$K$ 为动态稀疏机制下每个 Query 最多访问的位置预算）：

| 注意力机制 | 整段 Prefill 核心运算 | 单步 Decode 核心运算 | 推理持久化存储 |
| --- | ---: | ---: | --- |
| **稠密 MHA / GQA / MQA / MLA** | $O(N^2)$ | $O(N)$ | $O(N)$，每位置缓存 K/V 或 MLA 潜变量与位置 Key |
| **动态稀疏（DSA / QSA）** | $O(NK)$（仅计主注意力） | $O(K)$（仅计主注意力） | $O(N)$，主注意力缓存与索引 Key（QSA 索引 Key 为 $1/r$） |
| **循环式线性注意力（KDA）** | $O(N)$ | $O(1)$ | $O(1)$，每头固定矩阵状态 $d_kd_v$ |

- **DSA / QSA 索引器开销补充**：当稀疏预算 $K$ 固定时，两者的主注意力在 Prefill 与单步 Decode 下分别为 $O(N)$ 与 $O(1)$（QSA 额外包含最多 $r-1$ 个尾段 token）。DSA 的 Lightning Indexer 逐 token 扫描可见前缀（Prefill 为 $O(N^2)$、单步为 $O(N)$）；QSA 通过 $r$-token 微块池化将索引打分与 Top-$K$ 候选规模进一步缩减为原来的 $1/r$（Prefill $O(N^2/r)$），但固定 $r$ 下仍属二次复杂度，且主 KV Cache 仍随 $N$ 线性增长。见 [DeepSeek-V3.2 技术报告，§2.3](https://arxiv.org/html/2512.02556#S2.SS3) 与 [Qwen3.8-Next 技术报告，§2.1.2](https://arxiv.org/html/2608.30320#S2.SS1.SSS2)。
- **KDA 复杂度补充**：Prefill 阶段对 $N$ 个位置执行分块并行状态更新与读出，复杂度为 $O(N)$；单步 Decode 仅更新并读取固定形状矩阵状态，计算量与前缀长度无关，严格为 $O(1)$。见 [Kimi Linear 技术报告，附录](https://arxiv.org/html/2510.26692)。

### 5.2 128K 上下文的逻辑缓存开销估算

以 **$N=131{,}072$（128K 上下文）、BF16 精度（2 字节/元素）**为基准，下表给出单条请求的逻辑缓存张量规模估算，并扩展至典型 **64 层大模型**尺度进行横向对照：

| 方案（示例配置） | 每 token 每层缓存元素 | 128K 单层缓存 | 128K × 64 层整网缓存 | 核心效率特征 |
| --- | ---: | ---: | ---: | --- |
| **MHA**（32 Q 头 / 32 KV 头，$d_k=d_v=128$） | 8,192 | 2 GiB | **128 GiB** | 基准线（超出单张 80 GB GPU 显存上限） |
| **GQA**（32 Q 头 / 8 KV 头，$d_k=d_v=128$） | 2,048 | 512 MiB | **32 GiB** | 逻辑缓存降至同配置 MHA 的 $1/4$ |
| **MLA**（DeepSeek-V2，$r=512, d_R=64$） | 576 | 144 MiB | **9 GiB** | 高倍率低秩压缩（128 头配置下亦仅需 576） |
| **DSA / QSA**（稀疏预算 $K=2{,}048$） | 主缓存 + 索引 Key | 同底层主缓存 + 索引 Key | **略高于底层主缓存** | 缓存仍为 $O(N)$，主注意力访问位置数缩减至约 $1/64$（QSA 索引 Key 进一步压缩至 $1/r$） |
| **纯 KDA**（32 头，单头状态 $128\times 128$） | 与长度无关 | **1 MiB** | **64 MiB** | 恒定 $O(1)$（若状态采用 FP32 存储则为 128 MiB） |
| **混合架构**（48 层 KDA + 16 层 MLA，3:1） | 按层分别计入 | — | **约 2.3 GiB** | 极低显存占用，同时由 MLA 层保障精确召回 |

*注：以上均为单条序列的逻辑张量理论估算；生产环境中的实际显存占用还取决于分页缓存管理（如 PagedAttention）、KV Cache 低比特量化（FP8/INT4）及张量/上下文并行切分策略。*

### 5.3 核心架构权衡与分层融合趋势

尽管循环式线性注意力在渐近复杂度与显存开销上具备显著优势，三条路线本质上体现了**记忆保真度（Memory Fidelity）与推理效率（Inference Efficiency）之间的根本权衡**：

| 评估维度 | 稠密注意力（GQA / MLA） | 动态稀疏注意力（DSA / QSA） | 循环式线性注意力（KDA / SSM） |
| --- | --- | --- | --- |
| **长程精确召回（精确信息提取与上下文复制）** | 强（无损保留全量前缀） | 强（取决于索引器召回精度与块池化保真度） | 偏弱（受限于固定状态的压缩容量） |
| **超长上下文计算开销** | 高（$O(N^2)$） | 显著降低（主注意力为 $O(NK)$；QSA 索引开销再降 $r$ 倍） | 极低（Prefill $O(N)$，Decode $O(1)$） |
| **推理持久化缓存占用** | 中～低（MLA 压缩率极高） | 与底层主缓存同量级（$O(N)$） | 极低且恒定（$O(1)$） |
| **典型适用场景** | 中长上下文高精度推理 | 超长上下文深度推理与代码库理解 | 超长流式上下文、高并发吞吐服务 |

因此，前沿大模型架构正从“单一机制替代”走向**跨抽象层级的正交组合与混合设计**：

- **KV 表示层**：GQA、MQA 与 MLA 定义历史 KV 的共享粒度与低秩压缩格式；
- **注意力访问层**：稠密全量访问与动态稀疏访问定义主注意力的位置访问模式（例如 DeepSeek-V3.2 组合 **MLA + DSA**，Qwen3.8-Flash-Next 采用微块级路由的 **QSA**）；
- **序列混合层（Sequence Mixing）**：按比例交错部署线性循环层与全注意力层构建混合架构（例如 Kimi Linear 的 **3:1 KDA + MLA**）；
- **底层算子层**：FlashAttention 等 IO 感知（IO-Aware）的分块计算算子通过优化 HBM 与片上 SRAM 之间的数据搬运加速执行，在数学上严格等价于标准全量 softmax，可与上述模型架构创新正交叠加。

端到端的推理性能与模型能力边界，最终取决于层级配比、缓存布局与底层融合算子的协同设计。见 [FlashAttention 原论文](https://arxiv.org/abs/2205.14135)、[DeepSeek-V3.2 技术报告](https://arxiv.org/html/2512.02556)、[Qwen3.8-Next 技术报告](https://arxiv.org/html/2608.30320) 及 [Kimi Linear 技术报告](https://arxiv.org/html/2510.26692)。

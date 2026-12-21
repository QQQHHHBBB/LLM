# MoE 与专家并行（EP）：架构原理、十一步执行全流程与系统优化

> 本文基于分布式训练专题课件《MoE 与专家并行（EP）》（Megatron-LM 系列）及 `mindspore-ai/hyper-multicore` 前向源码（commit `797e8bdbb9fb`）整理，系统梳理 **MoE 稀疏激活与路由均衡机制**、**专家并行（EP）的显存约束与十一步端到端执行算子链路**（配合固定算例 $T=5, E=8, K=2, N_{\mathrm{ep}}=4$ 全程推演），以及工业界 EP 系统级通算重叠方案：**MegaMoE 的 RATR 通信调度、专家级事件依赖与 compact 四专家流水**。
>
> 关键词：`MoE` · `专家并行 (EP)` · `Top-K 路由` · `负载均衡损失` · `AlltoAll` · `Permute / Unpermute` · `Grouped GEMM` · `MegaMoE` · `RATR` · `compact 四专家流水`

---

## 目录

- [一、MoE 原理与核心机制](#一moe-原理与核心机制)
  - [1.1 稠密模型的规模化计算瓶颈](#11-稠密模型的规模化计算瓶颈)
  - [1.2 稀疏激活：参数容量与单 Token 计算量解耦](#12-稀疏激活参数容量与单-token-计算量解耦)
  - [1.3 MoE 前向计算五阶段与动态路由决策](#13-moe-前向计算五阶段与动态路由决策)
  - [1.4 Top-K 路由与概率重归一化](#14-top-k-路由与概率重归一化)
  - [1.5 训练约束：专家坍缩与负载均衡损失](#15-训练约束专家坍缩与负载均衡损失)
  - [1.6 MoE 层的完整模块化结构](#16-moe-层的完整模块化结构)
- [二、从 MoE 到专家并行（EP）：显存约束与执行链路](#二从-moe-到专家并行ep显存约束与执行链路)
  - [2.1 部署显存约束与 EP 的必然性](#21-部署显存约束与-ep-的必然性)
  - [2.2 通信基础：AlltoAll 置换原语](#22-通信基础alltoall-置换原语)
  - [2.3 EP 五步逻辑流程与底层算子序列](#23-ep-五步逻辑流程与底层算子序列)
- [三、EP 十一步执行全过程推演（固定算例）](#三ep-十一步执行全过程推演固定算例)
  - [3.1 步骤 1–5：本地路由、专家映射与 Splits 统计](#31-步骤-15本地路由专家映射与-splits-统计)
  - [3.2 步骤 6–7：Permute 1 打包与 AlltoAll Dispatch](#32-步骤-67permute-1-打包与-alltoall-dispatch)
  - [3.3 步骤 8–9：Permute 2 本地分组与 Grouped GEMM](#33-步骤-89permute-2-本地分组与-grouped-gemm)
  - [3.4 步骤 10–11：Unpermute 2、AlltoAll Combine 与 Top-K 聚合](#34-步骤-1011unpermute-2alltoall-combine-与-top-k-聚合)
- [四、工业界 EP 系统级优化：MegaMoE 通信计算重叠与 compact 四专家流水](#四工业界-ep-系统级优化megamoe-通信计算重叠与-compact-四专家流水)
  - [4.1 昇腾 AIC / AIV 异构架构、任务分工与掩盖机理](#41-昇腾-aic--aiv-异构架构任务分工与掩盖机理)
  - [4.2 Dispatch / Combine 调度：RATR 专家优先与 Rank 轮转](#42-dispatch--combine-调度ratr-专家优先与-rank-轮转)
  - [4.3 专家编排：基础队列、compact 逐专家流水与 Vector 就绪选择](#43-专家编排基础队列compact-逐专家流水与-vector-就绪选择)
  - [4.4 专家级事件依赖与重叠边界](#44-专家级事件依赖与重叠边界)
  - [4.5 MegaMoE compact 四专家流水时序](#45-megamoe-compact-四专家流水时序)
- [五、核心术语与全链路口径速查](#五核心术语与全链路口径速查)

---

## 一、MoE 原理与核心机制

### 1.1 稠密模型的规模化计算瓶颈

在标准 Transformer Decoder 层中，注意力模块（Attention）负责序列内 Token 间的信息交互，前馈网络（FFN）负责逐 Token 的非线性特征变换，各自配合 LayerNorm 与残差连接。标准 FFN 将隐藏维 $d$ 升维至 $d_{\mathrm{ff}}$ 后经非线性激活再降维回 $d$：

$$\mathrm{FFN}(x) = W_2 \cdot \sigma(W_1 x + b_1) + b_2$$

其核心计算特征在于**全参数稠密激活**：批次内全部 $n$ 个 Token 共享同一组权重 $(W_1, W_2)$，任意 Token 的每次前向均须完整经过整个 FFN。由此导致模型**总参数量与单 Token 计算量（FLOPs）线性耦合**，在参数迈向数百亿乃至万亿规模时，训练与推理算力成本迅速不可承受。

![稠密模型 Decoder 层与 FFN 计算代价](./assets/01-稠密模型.png)

*图 1：标准稠密 Transformer Decoder 层结构与 FFN 计算特征。全部 Token 均须完整经过同一套前馈权重，参数规模与单 Token 计算量同步增长。*

### 1.2 稀疏激活：参数容量与单 Token 计算量解耦

混合专家模型（Mixture of Experts, MoE）保持 Transformer 整体架构不变，仅将稠密 FFN 替换为包含 $E$ 个独立子网络（Experts）的专家池，并引入轻量级路由器（Router / Gate）按 Token 内容动态选择少数专家（$K \ll E$）参与计算。

例如面对输入序列 `"What is 1+1"`，需要算术推理能力的数字 Token 由路由器分配至对应的特化专家（如图中的 FFN 4），其余未被选中的专家保持静默、不产生计算开销。由此建立 MoE 的核心工程性质：
- **模型知识容量**由总专家数对应的**总参数量**决定；
- **单 Token 计算开销**仅取决于每次激活的**专家数 $K$**；
- 参数规模与计算代价实现解耦，使大模型得以在可控 FLOPs 预算下大幅扩展参数容量。

![稀疏激活 MoE 模型按需激活机制](./assets/02-稀疏模型.png)

*图 2：稀疏激活机制示意。路由门控按 Token 语义选择子集专家激活，未激活专家不参与计算。*

### 1.3 MoE 前向计算五阶段与动态路由决策

一次完整的 MoE 层前向计算划分为五个逻辑阶段：

1. **输入收集（Input）**：汇集当前批次全部 Token 隐状态，张量形状为 $[n, d]$；
2. **路由打分（Routing）**：线性门控网络对每个 Token 计算 $E$ 个专家的亲和度得分并做 Softmax 归一化，得到 $[n, E]$ 路由概率分布；
3. **分组分发（Dispatch）**：按每个 Token 选中的专家重新归类，使归属同一专家的 Token 连续存放，记各专家接收子集形状为 $[n_i, d]$；
4. **专家计算（Expert FFN）**：各专家独立对其分得的 Token 子集执行 FFN 前向，并按对应门控权重缩放；
5. **汇聚还原（Combine）**：对同一 Token 的 $K$ 路专家输出执行加权累加并恢复原始序列顺序，输出回到 $[n, d]$。

![一次 MoE 前向计算的五个阶段](./assets/04-前向计算.png)

*图 3：MoE 前向计算五阶段张量形态演化。Token 经路由后按专家重新分组，各专家实际接收的 Token 数量 $n_i$ 通常不相等，这构成后续 EP 打包、通信与变长计算的核心来源。*

在路由打分环节，路由器由单层线性投影 $W_g \in \mathbb{R}^{d \times E}$ 与 Softmax 组成：

$$s(x) = \mathrm{Softmax}(x W_g)$$

当 $K = 1$ 时直接取 $\arg\max$ 选出得分最高专家，其概率同时作为输出缩放权重。由于路由器参数量仅为 $d \times E$，相比专家内部 $d \times d_{\mathrm{ff}}$ 量级的矩阵乘法几乎可忽略不计，因此逐 Token 动态路由在计算成本上具备极高性价比。

![动态路由器的打分与门控决策机制](./assets/03-动态路由.png)

*图 4：动态路由门控结构。输入隐状态经轻量级线性投影与 Softmax 产生各专家路由概率（示例为 $0.45, 0.19, 0.05, 0.31$）。*

### 1.4 Top-K 路由与概率重归一化

实际大规模 MoE 模型普遍采用 $K \ge 2$（如 Top-2、DeepSeek-V3 的 Top-8）以提升表达丰富度与梯度流通性。取 Top-K 专家后，所选 $K$ 个专家的原始 Softmax 概率之和小于 $1$，需执行**局部重归一化**后再作为加权合并系数：

$$\tilde{p}_k = \frac{p_k}{\sum_{j \in \mathrm{TopK}(x)} p_j}, \qquad y = \sum_{k \in \mathrm{TopK}(x)} \tilde{p}_k \cdot \mathrm{FFN}_k(x)$$

以图中 $K=2$ 算例为例：
- Token `"What"` 原始概率为 `[0.45, 0.19, 0.05, 0.31]`，选中 FFN 1（`0.45`）与 FFN 4（`0.31`），局部和为 `0.76`，重归一化后权重变为 `0.59` 与 `0.41`；
- Token `"is"` 原始概率为 `[0.09, 0.13, 0.66, 0.12]`，选中 FFN 2（`0.13`）与 FFN 3（`0.66`），重归一化后权重变为 `0.16` 与 `0.84`，输出由 FFN 3 主导。

![Top-K 路由与局部概率重归一化](./assets/05-Top-K.png)

*图 5：Top-K（$K=2$）路由决策与重归一化算例。每个 Token 由 $K$ 个专家并行处理并按重归一化门控权重线性聚合。*

### 1.5 训练约束：专家坍缩与负载均衡损失

动态路由在训练中面临一种典型退化现象——**专家坍缩（Expert Collapse）**：路由器对少数早期表现略优的专家形成正反馈倾斜（例如概率分布退化为 `[0.90, 0.04, 0.03, 0.03]`），导致绝大部分 Token 涌向单一专家。其后果具有双重破坏性：
- **系统性能层面**：计算与通信负载极端集中于少数持有热门专家的设备，形成严重慢卡瓶颈；
- **模型训练层面**：其余冷门专家几乎无法接收梯度更新，模型标称的总参数容量退化失效。

经典解法是在主任务交叉熵损失外叠加**辅助负载均衡损失（Auxiliary Load Balancing Loss，源自 Switch Transformers）**：

$$L_{\mathrm{balance}} = \alpha \cdot E \cdot \sum_{i=1}^{E} f_i \cdot P_i$$

其中 $f_i$ 表示当前批次中**实际分配给专家 $i$ 的 Token 占比**，$P_i$ 表示路由器分配给专家 $i$ 的**平均门控概率**，$\alpha$ 为损失权重系数。根据柯西-施瓦茨不等式，当且仅当各专家分配均匀（$f_i = P_i = 1/E$）时，$\sum f_i P_i$ 取得最小值 $1/E$；分布越倾斜该乘积越大。超参 $\alpha$ 需在均衡力度与主任务收敛间审慎权衡（过小难以抑制坍缩，过大则干扰主任务梯度方向；此外，DeepSeek-V3 等前沿架构进一步引入了无辅助损失的动态偏置调整策略 Auxiliary-Loss-Free Load Balancing）。

![MoE 训练中的专家坍缩与负载均衡损失](./assets/06-负载均衡.png)

*图 6：专家坍缩失效模式与负载均衡损失作用机理。通过惩罚门控概率均值 $P_i$ 与实际分配比例 $f_i$ 的内积促使路由均匀分散。*

### 1.6 MoE 层的完整模块化结构

将上述组件整合，现代 MoE 层由四大模块构成：**Router / Gate**、**Routed Experts（稀疏专家池）**、**可选 Shared Expert（共享专家）**与 **Token Dispatcher（分发与汇聚引擎）**。

其中 Shared Expert 支路对所有 Token 无条件激活，专门承接跨样本通用的基础表征，减少路由专家间的知识冗余；Routed Experts 支路经 Dispatcher 完成分发、专家计算与加权合并后，与 Shared Expert 输出相加得到最终输出 $Y \in \mathbb{R}^{n \times d}$。输入输出张量形状严格一致，使 MoE 层能够无缝替换标准 Transformer 中的 FFN 子层。

![MoE 层的完整模块化结构](./assets/07-MoE-Layer.png)

*图 7：包含 Router、Routed Experts、Shared Expert 与 Dispatcher 的完整 MoE 层结构。*

---

## 二、从 MoE 到专家并行（EP）：显存约束与执行链路

### 2.1 部署显存约束与 EP 的必然性

以 671B 参数量级的超大规模 MoE 模型（每层 256 个路由专家，共 58 层 MoE）为例，仅 BF16 静态权重显存开销即远超单卡乃至单机容量上限：

| 统计粒度 | BF16 权重显存 | 相对单机 8×80 GB（640 GB）占比 |
| --- | :---: | :---: |
| 单层 256 个专家 | `22.5 GB` | 占单卡 80 GB 显存的 `28%` |
| 全部 58 层专家权重 | `1.31 TB` | `205%`（超过 2 台 8 卡机整机显存） |
| 全模型 671B 权重 | `1.34 TB` | `209%`（即便 FP8 量化仍达 `~671 GB`，不含激活值与优化器状态） |

上述数据表明，单卡或单机无法容纳完整专家池，**必须将 $E$ 个专家沿专家维度切分部署至 $N_{\mathrm{ep}}$ 张设备上**，即**专家并行（Expert Parallelism, EP）**。在 EP 模式下，每张卡仅持有 $E_{\mathrm{local}} = E / N_{\mathrm{ep}}$ 个本地专家，专家权重显存按 $1 / N_{\mathrm{ep}}$ 线性缩减；其工程代价是每个 MoE 层引入两次跨卡 `AlltoAll` 通信，用于将 Token 路由至对应专家所在设备并收回计算结果。

![671B MoE 模型 BF16 权重显存对比与 EP 必然性](./assets/14-显存对比.png)

*图 8：超大规模 MoE 模型 BF16 权重显存占用与单机 8×80 GB 显存红线对比。专家权重是显存绝对主体，EP 是部署与训练的必选项。*

### 2.2 通信基础：AlltoAll 置换原语

与 `AllReduce`、`ReduceScatter` 等**归约类**集合通信不同，`AlltoAll`（及变长版本 `AlltoAllV` / `all_to_all_single`）是一种**纯数据置换原语**：只搬移数据、不做算术归约且完全无损可逆。其通信过程分为三段：
1. **通信前切分**：每个 Rank 根据路由目的地将本地数据切分为 $N$ 份（$N$ 为通信域大小），各份长度随目标路由动态变化；
2. **全互联交换**：每个 Rank 同时作为发送方与接收方，向其余所有 Rank 各发送对应分段并接收来自所有 Rank 的分段；
3. **通信后汇聚**：通信结束后，每个 Rank 持有的恰好是集群中所有源 Rank 发往自身的数据分段（按目的地重新聚合）。

![AlltoAll 集合通信基本原理](./assets/15-AlltoAll基本原理.png)

*图 9：AlltoAll 通信原语的切分、全互联交换与按目的地重聚过程。同色数据块代表相同目标 Rank。*

### 2.3 EP 五步逻辑流程与底层算子序列

在 Megatron-LM 等主流分布式训练框架中，EP 的一次前向逻辑抽象为五步：

1. **Route**：各卡独立对本地 Token 执行路由打分与 Top-K 选择，产出索引与门控权重（纯本地）；
2. **Pack**：按目标 EP Rank 将 Token 副本重排至连续发送缓冲区并统计发送分段 `input_splits`（纯本地）；
3. **AlltoAll Dispatch**：第一次跨卡通信，将 Token 发送至持有目标专家的设备；
4. **Expert Compute**：各卡仅对本地持有的 $E_{\mathrm{local}}$ 个专家执行计算，通过 **Grouped GEMM** 单次完成多专家变长矩阵乘；
5. **AlltoAll Combine & Aggregate**：第二次跨卡通信将结果原路发回 Token 源卡，恢复顺序后按门控权重做 $K$ 路累加。

![EP 五步逻辑流程总览](./assets/08-EP五步流程.png)

*图 10：专家并行（EP）五步逻辑流程。全流程仅包含两次跨卡通信，其余均为本地重排与矩阵计算。*

将五步逻辑映射到底层可执行算子，形成发送侧与回收侧对称的算子序列：
- **发送侧（上行）**：`hidden_states [T, H]` → `Router` → `Top-K (idx, probs)` → **`Permute 1`**（扩增并重排为 `[T×K, H]`）→ **`AlltoAll Dispatch`** → **`Permute 2`**；
- **回收侧（下行）**：**`Grouped GEMM`** → **`Unpermute 2`** → **`AlltoAll Combine`** → **`Unpermute 1`** + 加权聚合 → `output [T, H]`。

全链路中，**跨卡通信轮次固定为 2 次（与专家总数 $E$ 无关，仅与 MoE 层数成正比）**，四个 `Permute` / `Unpermute` 均为设备本地显存重排算子。

![从逻辑五步到底层算子序列的完整映射](./assets/09-EP算子序列.png)

*图 11：EP 底层算子执行序列。发送侧与回收侧呈严格镜像对称，4 个本地重排算子分别服务于通信布局对齐与计算布局对齐。*

---

## 三、EP 十一步执行全过程推演（固定算例）

为精确展示每一步的张量布局与元数据变化，全章采用统一固定算例进行逐步追踪：
- **参数设定**：单卡输入 Token 数 $T = 5$（记为 `离₀、离₁、原₂、上₃、草₄`）、总专家数 $E = 8$（`E0–E7`）、路由数 $K = 2$、专家并行度 $N_{\mathrm{ep}} = 4$（`GPU 0–3` 即 `r0–r3`）。

### 3.1 步骤 1–5：本地路由、专家映射与 Splits 统计

前五步全部在本地完成，不触发任何跨卡通信：

1. **步骤 1（Input Tokens）**：本卡持有 $T=5$ 个 Token：`离₀、离₁、原₂、上₃、草₄`；
2. **步骤 2（Router Top-2）**：每个 Token 独立选择 2 个专家，共产生 $T \times K = 10$ 条 `(token, expert)` 路由记录：
   - `离₀ → E1, E4`；`离₁ → E2, E7`；`原₂ → E0, E3`；`上₃ → E5, E6`；`草₄ → E1, E7`；
3. **步骤 3（Static Expert Placement）**：8 个专家静态均匀分布于 4 张卡，每卡 $E_{\mathrm{local}} = 8 / 4 = 2$ 个本地专家；
4. **步骤 4（Expert → EP Rank 映射）**：确定性静态映射 $r = \lfloor e / 2 \rfloor$（即 `ep_rank = expert_id // 2`），对应 `{E0, E1} → r0`、`{E2, E3} → r1`、`{E4, E5} → r2`、`{E6, E7} → r3`；
5. **步骤 5（统计 `input_splits`）**：统计 8 个专家各自命中的 Token 数为 `[1, 2, 1, 1, 1, 1, 1, 2]`，Reshape 为 `[4, 2]` 后逐行求和，得到发往四个目标 Rank 的长度声明 `input_splits = [3, 2, 2, 3]`。变长 `AlltoAll` 依赖该数组向通信库声明每个目标 Rank 的发送量。

![EP 执行流程步骤 1–5：本地准备与 Splits 统计](./assets/10a-EP步骤1-5.png)

*图 12：EP 步骤 1–5 全景推演（纯本地计算与统计，无跨卡通信）。产出 `input_splits = [3, 2, 2, 3]`。*

### 3.2 步骤 6–7：Permute 1 打包与 AlltoAll Dispatch

6. **步骤 6（`Permute 1` 按目标 Rank 打包）**：将 10 条 `(token, expert)` 记录按目标 Rank 排序重排至连续显存（因静态映射连续，等价于按专家编号归类），形成 4 段连续发送缓冲：
   - 发往 `r0`（3 条）：`离₀(E1), 原₂(E0), 草₄(E1)`；
   - 发往 `r1`（2 条）：`离₁(E2), 原₂(E3)`；
   - 发往 `r2`（2 条）：`离₀(E4), 上₃(E5)`；
   - 发往 `r3`（3 条）：`离₁(E7), 上₃(E6), 草₄(E7)`；
   此阶段数据仍驻留原卡，属于以本地内存重排换取连续大块通信的准备步骤。
7. **步骤 7（`AlltoAll Dispatch` 首次跨卡通信）**：调用 `all_to_all_single` 按 `input_splits` 完成跨卡分发。完成后，`GPU 0 (r0)` 收到 3 条属于本地专家 `{E0, E1}` 的记录：`离₀(E1)、原₂(E0)、草₄(E1)`。

![EP 执行流程步骤 6–7：Permute 1 打包与 AlltoAll Dispatch](./assets/10b-EP步骤6-7.png)

*图 13：EP 步骤 6–7 推演。`Permute 1` 完成目标 Rank 连续打包，随后由首次 `AlltoAll Dispatch` 将 Token 送达专家所在卡。*

### 3.3 步骤 8–9：Permute 2 本地分组与 Grouped GEMM

8. **步骤 8（`Permute 2` 按本地专家分组）**：刚经 `AlltoAll` 抵达的数据按来源 Rank 顺序混排，同一本地专家的 Token 并不连续（如 `GPU 0` 上顺序为 `E1, E0, E1`）。`Permute 2` 在本地将其按专家编号重排为连续分段：
   - `GPU 0 (r0)`：`E0` 段 `[原₂]`、`E1` 段 `[离₀, 草₄]`，分段边界 `tokens_per_expert = [1, 2]`；
   - 其余三卡分别得到 `[1, 1]`、`[1, 1]`、`[1, 2]`。各卡分段边界彼此独立且随批次动态变化。

![EP 执行流程步骤 8：Permute 2 本地专家分组](./assets/11a-EP步骤8.png)

*图 14：EP 步骤 8 推演。`Permute 2` 将跨卡到达的乱序 Token 重排为按本地专家连续存放的布局，输出动态分段边界 `tokens_per_expert`。*

9. **步骤 9（`Grouped GEMM` 专家计算）**：全链路唯一的计算密集型核心。单个专家本质为标准 FFN（`FC1 → Activation → FC2`）。若逐专家串行发射小矩阵乘 Kernel，不仅累计大量 Kernel Launch 开销，且短矩阵难以饱和利用张量核心；若强行 Pad 至统一长度则造成大量无效算力浪费。**Grouped GEMM** 依据 `tokens_per_expert = [1, 2]` 将输入 `[3, H]` 切分为 `[1, H]` 与 `[2, H]` 两段不等长子矩阵，在**单次融合 Kernel 调用**内分别完成 `E0` 与 `E1` 的 FFN 运算并拼回 `[3, H]`，兼具零 Padding 与低启动开销优势，也是通信与计算重叠调度的关键锚点。

![EP 执行流程步骤 9：Grouped GEMM 变长分组矩阵乘](./assets/11b-EP步骤9.png)

*图 15：EP 步骤 9 推演。Grouped GEMM 依据 `tokens_per_expert` 在单次 Kernel 内完成多个不等长专家子矩阵的前向计算。*

### 3.4 步骤 10–11：Unpermute 2、AlltoAll Combine 与 Top-K 聚合

10. **步骤 10（`Unpermute 2` 恢复来源 Rank 顺序）**：步骤 8 的精确逆操作。专家计算输出当前按本地专家排列（`E0` 后接 `E1`），须先还原回接收时的来源 Rank 顺序（`离₀(E1)、原₂(E0)、草₄(E1)`），才能由下一步 `AlltoAll Combine` 按 `output_splits` 准确原路发回。需注意语义区分：`input_splits` 声明发送端向各 Rank 发出的数据量，`output_splits` 声明从各 Rank 收回的数据量；非对称路由场景下两者数值并不相等，不可混用。

![EP 执行流程步骤 10：Unpermute 2 恢复来源 Rank 顺序](./assets/12a-EP步骤10.png)

*图 16：EP 步骤 10 推演。`Unpermute 2` 在 `AlltoAll Combine` 之前将数据还原为按来源 Rank 连续的发送布局。*

11. **步骤 11（`AlltoAll Combine` + `Unpermute 1` + Top-K 加权聚合）**：第二次跨卡通信将 10 条专家计算结果送回 `GPU 0` 后，按三步完成前向闭环：
    - **`Unpermute 1` 恢复 Token 顺序**：将 `[T×K, H]` 排列还原为按原始 Token 分组，使同一 Token 的 $K=2$ 条专家输出相邻存放；
    - **`scatter_add_` 加权聚合**：以步骤 2 计算并重归一化后的门控权重对每个 Token 的 $K$ 路输出执行加权求和：

      $$
      y_0 = p_1 y_0^{(1)} + p_4 y_0^{(4)}, \quad y_1 = p_2 y_1^{(2)} + p_7 y_1^{(7)}, \quad y_2 = p_0 y_2^{(0)} + p_3 y_2^{(3)}, \quad y_3 = p_5 y_3^{(5)} + p_6 y_3^{(6)}, \quad y_4 = p_1 y_4^{(1)} + p_7 y_4^{(7)}
      $$

    - **输出还原**：张量形状由 `[10, H]` 规约为 `[5, H]`（即 `[T, H]`），每条公式对应的专家编号与步骤 2 路由表严格一致，可直接作为工程实现的单元测试校验不变量。

![EP 执行流程步骤 11：Unpermute 1 与 Top-K 加权聚合](./assets/13-步骤11-TopK聚合.png)

*图 17：EP 步骤 11 推演。经 `AlltoAll Combine` 回收结果后，由 `Unpermute 1` 恢复原序并通过 `scatter_add_` 按门控权重聚合输出 `[T, H]`。*

---

## 四、工业界 EP 系统级优化：MegaMoE 通信计算重叠与 compact 四专家流水

标准 EP 十一算子流水线将全专家的 Dispatch、计算与 Combine 串行推进，通信延迟直接暴露于关键路径。以 `mindspore-ai/hyper-multicore`（源码基线 commit `797e8bdbb9fb`）中的 **MegaMoE** 为代表，工业界依托昇腾 **AIC（Cube）/ AIV（Vector）分离式异构架构**，结合**专家优先通信（RATR）**与**按专家触发的完成事件依赖**实现通信与计算深度重叠；其 **compact 逐专家流水**路径进一步将 `GMM1` 与 `GMM2` 跨专家交错编排，使早期专家结果提前进入回传阶段。

### 4.1 昇腾 AIC / AIV 异构架构、任务分工与掩盖机理

#### 1. AIC 与 AIV 硬件架构定位

在昇腾 NPU（如 Atlas A2 / 910B 与 Atlas A3 / 910C，`arch22`）中，AI Core 采用 **Cube 核（AIC）与 Vector 核（AIV）物理分离** 的异构微架构，典型物理配比为 **1:2**（例如 910B3 每卡 `20 AIC / 40 AIV`，910B1/910C 单 Die 每卡 `24 AIC / 48 AIV`）：

- **AIC（AI Cube Core，矩阵计算核）**：专精稠密矩阵乘累加（GEMM / MatMul），内置独立 Scalar 控制单元、高吞吐 16×16×16 MAC 矩阵阵列（Cube 单元）、多级片上矩阵缓存（L1、L0A、L0B、L0C 累加器）、片上搬运引擎（MTE1 / MTE2）以及 FixPipe 写出通道（支持 L0C 写出时融合 FP32→BF16 类型转换与量化），典型片上数据流为：

  $$
  \mathrm{GM / L2} \xrightarrow{\mathrm{MTE2}} \mathrm{L1} \xrightarrow{\mathrm{MTE1}} \mathrm{L0A / L0B} \longrightarrow \mathrm{Cube} \longrightarrow \mathrm{L0C} \xrightarrow{\mathrm{FixPipe}} \mathrm{GM / L2}
  $$

- **AIV（AI Vector Core，向量与数据搬运核）**：专精逐元素向量运算（激活函数、归一化、规约、张量重排），内置独立 Scalar 控制单元、Vector 向量处理单元、片上高速统一缓冲区（UB，Unified Buffer）与 MTE2 / MTE3 搬运引擎，同时具备直接发起单边 SHMEM 跨卡通信（`put_mem_signal` / GET 及远端原子信号）的能力，典型数据流为：

  $$
  \mathrm{GM / L2} \xrightarrow{\mathrm{MTE2}} \mathrm{UB} \longleftrightarrow \mathrm{Vector} \xrightarrow{\mathrm{MTE3 / SHMEM}} \mathrm{GM / L2} \; (\text{或远端对称内存})
  $$

两类核心拥有**各自独立的 Scalar 控制器、指令发射队列、片上 SRAM（`L1/L0` 与 `UB`）及数据搬运引擎**；在单持久融合核（Persistent Kernel）内，AIC worker 与 AIV worker 常驻并发，通过共享 HBM / L2 Cache 交换中间张量，并通过跨核硬件事件与原子计数完成轻量同步，互不占用对方的计算单元。

![昇腾达芬奇 AIC / AIV 分离微架构与 MegaMoE 异构并发映射](./assets/17b-昇腾AIC-AIV分离架构与MegaMoE分工.png)

*图 18：昇腾达芬奇 AIC / AIV（1:2）分离式微架构与 MegaMoE 任务分工及并发掩盖路径。AIC 专注 `GMM1/GMM2` 稠密矩阵乘，AIV 专注 `Dispatch / SwiGLU / Combine`，二者在单持久核内通过跨核事件实现无全局屏障的异构流水重叠。*

#### 2. MegaMoE 各阶段的 AIC / AIV 分工

MegaMoE 将前向五阶段精确拆分至对应的异构核心上执行：

| 执行阶段 | 执行核类型 | 具体计算 / 通信职责 | 资源特征与异构占用 |
| --- | :---: | --- | --- |
| **Dispatch** | **AIV（向量 / 通信核）** | 按 RATR 通信描述符或 compact lane 发起跨卡单边 `PUT`（含 Fence 与远端完成信号）或 `GET`，搬移 Token 隐状态 | 通信带宽与 AIV 搬运受限，**零 AIC 占用** |
| **GMM1 (`up_proj`)** | **AIC（矩阵核）** | 专家第一层升维矩阵乘（输入 `[M, H]` × 权重 `[H, 2I]` → `[M, 2I]`），每专家配置 `num_cube_cores` 个 Cube 任务 | 计算密集型（Cube 算力受限），**零 AIV 占用** |
| **SwiGLU** | **AIV（向量核）** | 对 `GMM1` 输出执行逐元素门控激活，降维输出 `[M, I]` | HBM 访存带宽与 AIV 向量算力受限，**零 AIC 占用** |
| **GMM2 (`down_proj`)** | **AIC（矩阵核）** | 专家第二层降维矩阵乘（输入 `[M, I]` × 权重 `[I, H]` → `[M, H]`） | 计算密集型（Cube 算力受限），**零 AIV 占用** |
| **Combine** | **AIV（向量 / 通信核）** | 将本专家 `GMM2` 结果按源 Rank 跨卡回传并触发完成信号 | 通信带宽与 AIV 搬运受限，**零 AIC 占用** |

#### 3. 通信与计算实现掩盖的四项核心条件

传统逐算子独立发射模式下，执行通信或激活时整卡 AIC 完全闲置，执行矩阵乘时整卡 AIV 完全闲置。MegaMoE 得以将三类开销重叠掩盖，依赖硬件正交性与软件编排的四层协同：

1. **物理单元正交并行（硬件前提）**：在同一持久核内同时运行 AIC worker 与 AIV worker，无需退出核函数或触发全核 `SyncAll`，为“AIC 算矩阵的同时 AIV 做通信与激活”提供物理并发通道；
2. **去除全专家屏障，改为单专家级事件触发（依赖解耦）**：标准 EP 的 `AlltoAll` 构成全专家同步屏障，所有专家全部收齐数据后才能启动首个矩阵乘；MegaMoE 将同步粒度下沉至单专家完成事件，只要专家 0 的 Dispatch credit 率先齐备，AIC 立即启动 `GMM1(0)`，无需等待专家 1、2、3 的通信结束；
3. **RATR 专家优先 + compact 双向交错（时序错峰）**：
   - 若通信按 Peer 优先推进，各专家数据会在相近时刻才全部到齐，前期 AIC 仍将空等；RATR 将通信重排为**专家优先**，主动制造最早就绪专家以尽早填满 AIC 流水；
   - compact 路径进一步在 Cube 侧将 `D0` 提前至 `U1` 之后，在 Vector 侧交错排布 `Dispatch / SwiGLU / Combine` 并辅以 `vector_ready_queue` 动态跳过未就绪槽位，形成**三重重叠**：后续专家 `Dispatch` 掩盖于早期专家 `GMM1`、当前专家 `SwiGLU` 掩盖于相邻专家 `GMM1/GMM2`、早期专家 `Combine` 掩盖于后续专家 `GMM1/GMM2`；
4. **掩盖成立的客观边界**：
   - **依赖约束**：同一专家内部仍严格串行，重叠完全来自**跨专家错峰**，要求单卡本地专家数 $E_{\mathrm{local}} \ge 2$；
   - **AIV 内部资源共享**：`Dispatch`、`SwiGLU` 与 `Combine` 均运行于同一批 AIV 物理核并共享 HBM/通信通路，三者在 AIV 侧存在调度与带宽竞争，并非零开销并发；
   - **计算窗口阈值**：当每专家 Token 数极少时，单个 `GMM` 计算耗时短于通信与固定事件同步开销，难以完全覆盖通信延迟；随着 Token 规模增大（大 M 场景），矩阵计算窗口扩张，异构重叠收益显著放大。

### 4.2 Dispatch / Combine 调度：RATR 专家优先与 Rank 轮转

**RATR（Rank-Aware Tile Reorder）** 在 `scheduler/scheduler.py:39–53` 中对 Dispatch 与 Combine 两段通信队列执行分层重排，排序键为三元组：

$$(\text{本地专家}\; e,\;\; \text{组内通信描述符序号}\; t,\;\; \text{轮转位置}\; k), \qquad \mathrm{peer} = (k + r_{\mathrm{id}}) \bmod N_{\mathrm{ep}}$$

- **外层专家优先（Expert-Major）**：push 模式下，各源 Rank 优先发送每个目标 Rank 的本地专家 0 所需 Token，随后依次推进专家 1、2、3（此处“专家 0”指各卡本地编号而非全局专家 0），从而尽早凑齐早期专家的全部输入以触发计算；
- **内层 Rank 轮转**：将不同源 Rank 对目标 Peer 的访问起点错开（以 $N_{\mathrm{ep}}=4$ 为例，Rank 0 按 `0→1→2→3`、Rank 1 按 `1→2→3→0`、Rank 2 按 `2→3→0→1`、Rank 3 按 `3→0→1→2` 轮转），缓解多源同时涌向同一目标节点的链路竞争；
- **通信切分语义与层级界定**：源码中将组内通信描述符序号命名为 `tile`（对应通信调度索引而非 GMM 内部矩阵分块）。在普通通信路径中，每个 `peer–expert` 组按固定 Token 行数（`dispatch_split` / `combine_split`）切分；在 **compact PUT** 路径中，`t` 对应组内逻辑通信 lane，按运行时实际有效行数 $M$ 与 lane 数 $L$ 划分连续行区间（名义每段 $\lceil M / L \rceil$ 行，尾段截断或为空，lane 不与物理 AIV 一一绑定）。

> **机制边界**：RATR 约束的是通信描述符优先级，不设立“专家 0 全部发送完毕才允许专家 1 启动”的全局屏障；多 AIV 并发执行下，不同专家的通信窗口可以重叠，且空传输描述符同样发布完成 credit。

### 4.3 专家编排：基础队列、compact 逐专家流水与 Vector 就绪选择

前向数据依赖 DAG 固定为 `Dispatch → GMM1 (up_proj) → SwiGLU → GMM2 (down_proj) → Combine`，运行队列决定跨专家的调度次序（`schedule_policy.py:120–131`、`plan.py:177–221`）。记 `U = GMM1`、`D = GMM2`，以单卡 4 个本地专家为例，不同调度路径的 Cube 队列对比如下：

| 调度路径 | 启用条件 | 四专家 Cube 队列 |
| --- | --- | --- |
| **基础逐专家队列** | `compact` 未启用，且 `batch_experts = False` | `U0 → U1 → U2 → U3 → D0 → D1 → D2 → D3` |
| **compact 逐专家流水** | push 模式、`intermediate_size < 2048`、`compact_graph` 成功且 `batch_experts = False` | `U0 → U1 → D0 → U2 → D1 → U3 → D2 → D3` |
| **专家批处理** | 内部 `batch_experts` 策略启用 | 按阶段合并专家任务，不采用上述逐专家交错 |

compact 路径的核心收益在于 **Cube 与 Vector 的双向交错**：
1. **Cube 侧交错（提前 `D0`）**：每追加 `U_e` 后立即追加前一专家的 `D_{e-1}`，将 `D0` 从全部 `GMM1` 之后提前至 `U1` 之后，显著缩短早期专家的结果驻留时间，为提前回传创造前置条件；
2. **Vector 侧交错队列**：记 `P = Dispatch`、`A = SwiGLU`、`C = Combine`，四专家 Vector 静态编排序列为：
   ```text
   P0 → P1 → A0 → P2 → A1 → C0 → P3 → A2 → C1 → A3 → C2 → C3
   ```
   （保留各专家内部 RATR 通信顺序，并将通信与激活按专家交错排布）；
3. **Vector 就绪选择（`vector_ready_queue`）**：compact 将通信与激活任务收敛为持久 lane 以减少描述符开销，并配套启用就绪队列——每个 AIV worker 在分配给自身的子队列内向前扫描最多 256 个槽位，跳过依赖尚未就绪的任务优先执行已就绪任务（不执行跨 worker 工作窃取，也不支持抢占）；Cube 核仍按固定步长顺序推进并等待依赖。

### 4.4 专家级事件依赖与重叠边界

通信任务虽按行区间切分，但**跨阶段流水以“专家（Expert）”为单位触发**——单个通信分片到达不会直接启动该专家的 `GMM1`，只有当前专家来自全部源 Rank 的 Dispatch 描述符均完成、事件计数达到阈值后，下游消费者才具备执行条件：

$$\mathrm{Dispatch}(e) \longrightarrow \mathrm{GMM1}(e) \longrightarrow \mathrm{SwiGLU}(e) \longrightarrow \mathrm{GMM2}(e) \longrightarrow \mathrm{Combine}(e)$$

| 下游消费者 | 触发完成的专家级事件条件 |
| --- | --- |
| `GMM1(e)` | 专家 $e$ 来自全部 $N_{\mathrm{ep}}$ 个 Rank 的 Dispatch credit 齐备（阈值为 $N_{\mathrm{ep}}$ 乘以单 peer–expert 组描述符数，含空传输描述符） |
| `SwiGLU(e)` | 专家 $e$ 的 `GMM1` 全部 `num_cube_cores` 个 Cube 生产者任务完成 |
| `GMM2(e)` | 专家 $e$ 的全部激活任务（普通路径为激活行块，compact 路径为激活 lane）完成 |
| `Combine(e)` | 专家 $e$ 的 `GMM2` 完成即可独立启动回传，**无需等待所有专家的 `GMM2` 全部结束** |

工程实现中的三项关键边界约束：
- **显式内存序保障**：PUT 路径在数据传输完成并执行 Fence 后发布远端完成信号，GMM 与激活由运行时更新本地事件计数，确保消费者读取的均为已完成写入的数据；
- **可重叠区间与资源竞争**：早期专家 `GMM1` 可与后续专家 `Dispatch` 重叠；当前专家 `SwiGLU` 可与其他专家 `GMM1/GMM2` 重叠；已完成专家的 `Combine` 可与后续专家 `GMM1/GMM2` 重叠。同一专家内部依赖链严格串行，且 AIV 上的通信与激活共享物理核与内存带宽，存在资源竞争；
- **局部回传与完整输出边界**：此处 `Combine(e)` 指单专家计算结果的跨卡回传（结合 `D0` 提前、Vector 交错与 RATR 分散回传压力）；整体前向调用仍需等待终止同步，最终 Token 顺序恢复与 Top-K 归并位于外围路径。

### 4.5 MegaMoE compact 四专家流水时序

下图展示单卡 4 个本地专家在 compact 路径下的典型重叠时序（采用 `Dispatch / GMM1 / SwiGLU / GMM2 / Combine = 1 / 4 / 2 / 4 / 1 ms` 的教学假设，用于展示依赖兼容的专家级重叠形态；每条色块代表专家级聚合阶段而非单个通信分片，时间轴省略启动、同步轮询与外围算子，不作为实测耗时依据）：

![MegaMoE compact 四专家通信计算重叠流水图](./assets/18-MegaMoE-compact四专家流水.png)

*图 19：MegaMoE compact 逐专家流水示意（基于 `mindspore-ai/hyper-multicore` 固定提交源码重绘，示意总长 34 ms）。图中清晰呈现三类异构并行重叠：AIV Dispatch 掩盖于早期专家 AIC GMM1 之下、AIV SwiGLU 与 AIC 矩阵乘并发、以及早期专家（专家 0 / 1 / 2）的 AIV Combine 在后续专家 GMM1/GMM2 执行期间提前启动并分散回传。*

---

## 五、核心术语与全链路口径速查

| 术语 / 算子 | 统一工程口径与职责界定 |
| --- | --- |
| `AlltoAll` / `AlltoAllV` | 纯置换集合通信原语：只搬移数据、不做算术归约、完全无损可逆；与 `AllReduce` / `ReduceScatter` 等归约类原语相对 |
| 全链路两次跨卡通信 | 仅 `AlltoAll Dispatch`（步骤 7）与 `AlltoAll Combine`（步骤 11 前半）触发跨卡传输，其余 4 次 `Permute` / `Unpermute` 均为本地显存重排 |
| `input_splits` / `output_splits` | `input_splits` 为本 Rank 发往各目标 Rank 的发送分段声明；`output_splits` 为从各 Rank 收回的分段声明；非对称路由下二者数值不等 |
| `Permute 1` / `Permute 2` | `Permute 1` 位于 Dispatch 之前，按目标 Rank 打包至连续发送缓冲；`Permute 2` 位于 Dispatch 之后，按本地专家编号分组供计算使用 |
| `Unpermute 2` / `Unpermute 1` | `Unpermute 2` 位于 Combine 之前，还原来源 Rank 发送顺序以对齐通信布局；`Unpermute 1` 位于 Combine 之后，恢复原始 Token 顺序供加权聚合 |
| `tokens_per_expert` | `Permute 2` 的产物，表示本地各专家实际分得的 Token 数，作为 `Grouped GEMM` 的动态变长分段边界，各卡各步均动态变化 |
| 路由权重与加权聚合 | Router 经 Softmax 取 Top-K 后需执行局部重归一化，在 Combine 回收后通过 `scatter_add_` 对同一 Token 的 $K$ 路输出加权求和 |

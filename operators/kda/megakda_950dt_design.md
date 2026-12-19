# MegaKDA（Ascend 950DT / Arch35）融合架构与工程设计文档

> **目标平台**：Ascend 950PR / 950DT（Atlas A5，`ascend950`，`arch35 / DAV_3510`），CANN `≥ 9.2.0`  
> **核心理念**：**与 910C 共享同一套 `hyper-multicore` 上层调度与 SHMEM 通信底座，底层切换 `arch35`（`L0C→UB` + `regbase` + 原生 MXFP8）**  
> **锁定上游基线**：`flashserve/flash-linear-attention-npu` 稳定版 **`v26.11.0-release`**（`commit: b2155d74d3e925c540c4b80d27e8d75846549214`）+ `cann/catlass`（`commit: 41bf90da655bba3c66d0acd7e00abe33960ecfd6`）+ `cann/ops-nn`（`v9.2.0` MXFP8）+ `cann/ops-tensor`（`blaze`）

---

## 1. 950DT 硬件特性与技术路线选型

### 1.1 Ascend 950DT（`arch35`）相比 910C（`arch22`）的三大代际变化

1. **片上 `L0C → UB` 直通通路（`CopyL0CToUB`）**：Cube 算完中间矩阵无需像 910C 那样 `FixPipe → GM → MTE2 → UB` 绕行 HBM，KDA 算子内部 GM 访存大幅削减。
2. **原生 `regbase` 向量指令与更高算力密度**：`flashserve` 的 `arch35` KDA 核及 `causal_conv1d(_bwd)` 全面采用 `regbase` 指令，且 `chunk_kda_bwd_finalize/arch35` 已原生融合 Q/K L2Norm 反向（比 910C 更省一个外围算子）。
3. **原生 MXFP8 矩阵引擎（计算访存比进一步提升）**：外围 `QKVg Proj`、`OutProj` 及其反向 `dX / dW` 可全面启用 MXFP8（复用 `hyper-multicore` 现有 `arch35` `blaze_bmm` + `mx_quant`）。随着单卡矩阵计算耗时大幅缩短，大张量 `Transpose`、量化访存、kernel launch 气泡及同步 HCCL CP 通信在整层耗时中的占比显著上升。

---

### 1.2 950DT 技术方案对比

| 方案 | 技术组合 | 兼容 `hyper-multicore` 单持久核 | 适用场景与定位 |
| :--- | :--- | :---: | :--- |
| **方案 A（训练主推 / 双代统一）** | **`hyper-multicore` + `flashserve v26.11.0` `arch35` 拆解件套 + HP `arch35` MXFP8 Proj/Quant + SHMEM CP** | **支持（与 910C 共享上层框架）** | **大集群长上下文训练（CP=8/16）**、中短序列整层融合，以及需同时覆盖 910C + 950DT 的统一训练底座 |
| **方案 B（单卡快启 & 性能基线）** | **CANN `ops-transformer 9.3.0` 官方 `FlashKDA` + `FlashKDAGrad` + `MaskedCausalConv1d`** | **不支持**（见 §1.3 兼容性分析） | **950DT 单卡 / 小 CP 低维护成本快速部署**，同时作为方案 A 的官方 SOTA 性能基线 |
| **方案 C（推理特化）** | Prefill：`flashserve` 950 专属 `chunk_kda_fwd_fused` (`chunk_size=32`)；<br>Decode：`ops-transformer 9.3.0` `kda_input_proj`（MXFP8）+ `recurrent_kda/arch35` | 推理场景建议采用融合算子 + ACLGraph | 950DT 线上低延迟推理（Prefill + Decode） |

---

### 1.3 官方 `FlashKDA / FlashKDAGrad` 与 `hyper-multicore` 的兼容性约束分析

源码核验 `cann/ops-transformer 9.3.0` 的 `attention/flash_kda/op_dsl/arch35/flash_kda_persistent.py` 与 `attention/flash_kda_grad/op_dsl/flash_kda_grad_persistent.py`，确认其与 `hyper-multicore` 单持久核调度存在 **3 项底层约束冲突**：

1. **工具链与代码形态差异**：`hyper-multicore` 要求将子算子以 **AscendC C++ `__aicore__ inline` 头文件**形式 `#include` 进同一个 `worker_kernel.cpp`，由 `bisheng` 编译进单个 `__global__` 持久核；而 `FlashKDA / FlashKDAGrad` 基于 **`cannbotdsl`（Python DSL，`cannbotdsl.aot.export` / `@jit`）** 直接生成独立设备二进制，不提供可供 C++ 内联的 `op_kernel/` 源码。
2. **Persistent 调度控制权冲突**：`FlashKDA / FlashKDAGrad` 内部自带独占全卡的 Persistent 调度器（独立解析 `flash_kda_metadata`、接管全卡 `get_block_idx/num` 并使用 `onchip_rewind` 同步），硬件上不支持在 `KernelWorkerBase` 持久核内部动态拉起另一个 `__global__` 持久核。
3. **跨算子与通信重叠受限**：若在 PyTorch 层将其作为外部独立算子串联（`HP_Proj → 退出持久核 → FlashKDA → 重新进核 → HP_Norm`），既引入多次核间落盘与同步开销，又无法按 Head-Group 切分以实现与 `MXFP8 Proj`、`dW` 和 `CP SHMEM` 的核内并发重叠。

---

### 1.4 整层性能收益评估与边界分析

评估需分别对照**两类基线**以及**是否存在大 CP 通信瓶颈**：

- **对照基线 1（纯 `flashserve` `arch35` ACLNN 串联 + HCCL）**：同源数学核对比框架编排效率，收益均为正向净增益。
- **对照基线 2（官方 `FlashKDA / FlashKDAGrad` + 独立外围层 + HCCL）**：
  - **核心拆解损耗**：`FlashKDA` 单 kernel Persistent 可将部分片上状态驻留而减少 HBM 写回；方案 A 为支持 Head-Group 切分与 CP 注入，采用 `flashserve` 拆解三件套，段间中间量需落盘 GM/L2，**纯 KDA Core 本体预计较 `FlashKDA/Grad` 存在 8%~15% 性能损耗**（折合整层约 `-4% ~ -8%`）。
  - **外围与通信补偿**：通过 **MXFP8 切片流水 + 反向 `dW` 调度至 `secondary` 窗口填补 AIV 空泡 + 整层零 `Transpose` + SHMEM 异步 CP 掩盖**，在大 CP 与中短序列场景下可显著反超。

| 950DT 场景（整层前向 + 反向） | 方案 A vs 纯 `flashserve` (ACLNN+HCCL) | 方案 A vs 官方 `FlashKDA/Grad` (ACLNN+HCCL) | 选型结论 |
| :--- | :---: | :---: | :--- |
| **大 CP 训练（核心优势场景）**<br>`CP=8 / 16`, 每卡 `4K~16K` | **+25% ~ 45%+** | **+18% ~ 35%** | **优先采用方案 A**（高算力下 HCCL 通信暴露占比扩大，HP 异步掩盖收益显著） |
| **单卡中短序列**<br>`CP=1, T=2K~4K` | **+20% ~ 32%** | **+12% ~ 20%** | **推荐方案 A**（消除 35~40 次 launch 气泡、冗余 `Transpose` 并实现 `dW` 重叠） |
| **单卡长序列 / 通信已由上层掩盖**<br>`CP=1, T≥16K`（或微批次双流已掩盖通信） | **+12% ~ 20%** | **+3% ~ 10%（基本持平）** | **单一此场景优先采用官方 `FlashKDA/Grad`**，工程投入产出比更高 |
| **910C + 950DT 跨代双平台交付** | 统一架构覆盖两代芯片 | 官方 `FlashKDA` 不支持 910C | **方案 A 综合维护成本最优** |

---

## 2. 方案 A 核心架构与 950DT 专属重叠机制

方案 A 在软件分层（前端 `MegaKda` / 后端 Graph / 共享 Arena & SHMEM / 设备 `KernelWorkerBase`）和依赖管理上与 **`MegaMoE (arch35 MXFP8)` 完全对齐**，针对 950DT 重点构建 **4 项融合与重叠机制**：

### 2.1 四项核心优化机制

1. **「MXFP8 量化 × 投影 BMM」核内切片流水**
   - 直接复用 `hyper-multicore` 既有的 `arch35` 补丁 `mx_quant_logical_workers.patch` 与 `blaze_bmm_logical_workers.patch`。
   - 按 Token-Block / Head-Group 切分：AIV 完成第 $k$ 块 `GatedRMSNorm + DynamicMxQuant` 输出低精度激活与 scale 后即刻触发 GM Event，AIC 随即启动 `QuantBMM (OutProj)` 消费（优先命中 L2 Cache），同时 AIV 并行量化第 $k+1$ 块，避免整张量化激活的 HBM 往返。
2. **反向权重梯度 `dW` 调度至 `ReadyWindow` `secondary` 候选窗口**
   - KDA 反向包含较多纯 AIV 阶段（`GatedRMSNormGrad`、`CausalConv1dGrad (regbase)`、`dh0 Zero`、`dA_log/d_dt_bias Reduce`）以及 CP 等待窗口。
   - `OutProj` 与 `QKVg Proj` 的权重梯度 **`dW`（纯 AIC MXFP8 BMM）** 不阻塞反向激活梯度主链路。沿用 `MegaMoE` 调度模式，将 `dW` 挂入 `worker_ready_queue.h` 的 **`secondary` 候选窗口**——当 AIC 主窗口等待 AIV 或 CP 通信时，调度器自动调度 AIC 执行 `dW`，有效消除 Cube 空泡。
3. **核内 `L0C→UB` 直通与外围零 `Transpose` 衔接**
   - 独立调用 `flashserve` ACLNN 时，L2 层在 `BSND ↔ BNSD` 间插入 8~10 次大张量 `Transpose`（16K 序列下带来 6~8 GB 额外 HBM 访存，抵消部分 `L0C→UB` 收益）。
   - 接入 HP 后，`CausalConv1d (regbase)`、`GatedRMSNorm`、`DynamicMxQuant` 直接以 head-major (`BNSD/NTD`) 衔接 `flashserve` `arch35` 核，彻底消除外围 `Transpose`。
4. **大 CP 仿射摘要 `(A, b)` 与 HP SHMEM 单向三角异步掩盖**
   - 复用 `flashserve` 的 `pre_process_{fwd,bwd}_kernel_merged/arch35` 计算本地仿射摘要 `hm = [He | M]` / `dhm = [E_r | P_r]`，并复用 `merge_fwd_bwd_kernel/arch35` 执行本地合并；
   - **以 HP SHMEM 替代同步 HCCL AllGather**：由 HP AIV 发起 **SHMEM 单向三角异步 `put_signal`**（仅发送至需要该摘要的下游 rank，Rank 0 仅发送 $H_{e,0}$ 而不发送 $M_0$），`Group 0` 发起通信的同时 AIC/AIV 继续计算 `Group 1..G-1` 与反向 `dW`，可掩盖 **60%~85%** 的 CP 通信耗时。

### 2.2 全链路四轨重叠架构图

```mermaid
flowchart LR
    subgraph FWD["950DT 前向四轨流水（按 Head-Group / Token-Block 切分）"]
        F0["DynamicMxQuant<br/>纯 AIV (HP MXFP8)"] --> F1["QKVg/Beta Proj<br/>纯 AIC (MXFP8 BMM)"]
        F1 --> F2["CausalConv1d<br/>纯 AIV (flashserve regbase)"]
        F2 --> F3["chunk_kda_fwd_prepare<br/>MIX 1:2 (arch35 L0C→UB)"]
        F3 --> F4["CP PreProcessFwd + SHMEM<br/>MIX + 异步 AIV put_signal"]
        F4 --> F5["chunk_fwd_h (USE_GK=1)<br/>MIX 1:2 (arch35 L0C→UB)"]
        F5 --> F6["chunk_kda_fwd_finalize<br/>纯 AIC / 可选 MIX (arch35)"]
        F6 --> F7["GatedRMSNorm + MxQuant<br/>纯 AIV (HP 切片流水)"]
        F7 --> F8["OutProj<br/>纯 AIC (MXFP8 BMM)"]
    end

    subgraph BWD["950DT 反向四轨流水（含 secondary 窗口填 dW）"]
        B1["OutProj dX<br/>纯 AIC (MXFP8)"] --> B2["GatedRMSNormGrad<br/>纯 AIV (HP)"]
        B2 --> B3["chunk_kda_bwd_prepare<br/>MIX 1:2 (arch35 L0C→UB)"]
        B3 --> B4["CP PreProcessBwd + SHMEM<br/>MIX + 异步 AIV put_signal"]
        B4 --> B5["dh0 Zero (AIV)<br/>+ bwd_dhu (MIX arch35)"]
        B5 --> B6["chunk_kda_bwd_finalize<br/>MIX 1:2 (内置 L2Norm 反向)"]
        B6 --> B7["dA_log/dt_bias Reduce + ConvGrad<br/>纯 AIV (regbase)"]
        B7 --> B8["QKVg Proj dX<br/>纯 AIC (MXFP8)"]
        DW["OutProj dW & QKVg Proj dW<br/>纯 AIC 挂入 secondary 候选窗口"]
    end

    F6 -. "AIC 执行 FwdFinalize/OutProj<br/>AIV 并发执行 Norm/MxQuant/Conv" .-> F7
    DW -. "AIC 主窗口等待 AIV/CP 时<br/>自动调度执行 dW" .-> B7
```

### 2.3 整层各模块与 HyperMulticore（HP）优势利用矩阵

在 950DT（`arch35`）整层 KDA 中，将各子模块按“HP 增量收益来源”与“上游算子本体能力”进行精确边界划分：

| 整层模块 / 阶段 | 可利用的 HP 核心机制 | 收益类型与作用方式 | 收益归属判定 |
| :--- | :--- | :--- | :---: |
| **`GatedRMSNorm + DynamicMxQuant` 与 `OutProj / QKVg Proj`（MXFP8）** | Token-Block 切分 + GM 原子事件核内接力 | 复用 `MegaMoE MXFP8` 切片流水：AIV 完成当前块量化与 scale 生成后立即触发 AIC `QuantBMM` 消费，提升 L2 Cache 命中率并消除整张量化激活的 HBM 往返 | **HP 950DT 核心增量收益** |
| **反向权重梯度 `OutProj dW`、`QKVg Proj dW`（MXFP8）** | `ReadyWindow` 的 `secondary` 候选窗口 | 利用 `dW` 与激活梯度主链路无阻塞依赖的特性，在 AIC 等待 `GatedRMSNormGrad`、`Conv1dGrad`、`Reduce` 或 CP 通信期间自动填充执行，显著提高 Cube 利用率 | **HP 950DT 核心增量收益** |
| **整层布局衔接与任务发射（`Proj ↔ Conv ↔ KDA ↔ Norm`）** | 单持久核内统一 Arena 与 head-major 衔接 | 消除外围 8~10 次大张量 `Transpose`（16K 下减少 6~8 GB HBM 冗余搬运）及 35~40 次独立 launch 气泡，与 `arch35` 内部 `L0C→UB` 直通形成双重带宽压缩 | **HP 核心增量收益** |
| **CP 跨卡仿射摘要传输（`[He \| M]` / `[E_r \| P_r]`）** | Head-Group 切片 + AIV 单边异步 SHMEM `put_signal` | 替代同步阻塞的 HCCL AllGather；高算力芯片上通信占比更高，按 Head-Group 三轨重叠可掩盖 60%~85% CP 通信延迟 | **HP 核心增量收益（大 CP 决定性优势）** |
| **`FwdFinalize`（`USE_AIV_INPUT_MOVER=false`）与外围纯 AIV 算子（`Conv1d regbase`、`Norm`、`Reduce`）** | 独立 AIC / AIV 显式队列并发调度 | 纯 AIC 阶段释放全部 AIV 执行前/后置向量算子与 SHMEM 传输，消除单算子串行导致的半卡闲置 | **HP 核心增量收益** |
| **`dh0 Zero`、`dA_log/d_dt_bias Reduce` 尾部处理** | GM 事件汇聚（`all_event_counters`） | 剥离 `bwd_dhu`（L452）与 `bwd_finalize`（L109）的全核 `SyncAll`，拆分为独立纯 AIV Task 接入 DAG，保证子核并发安全 | **HP 架构使能收益** |
| **高频迭代调度开销控制** | `RuntimeConfig` 静态构图 NPU 常驻缓存 | 同核数与 Head 拓扑下仅首步构图，后续 step 仅执行张量绑址、事件清零与轻量 tiling 更新 | **HP 运行时开销优势** |
| **5 个 KDA 核心 MIX 1:2 算子本体**（`arch35` `FwdPrepare`、`FwdH`、`BwdPrepare`、`BwdDhu`、`BwdFinalize`） | `AIMixTaskSpec` 逻辑核切片与 1:2 物理绑定承载 | 算子内部 `L0C→UB`、`regbase` 及内置 Q/K L2Norm 反向由 `flashserve` `arch35` 源码提供；HP 负责将其纳入整层多核编排，但不提升单算子本体算力上限 | **上游算子本体性能（HP 负责复用与编排）** |

---

## 3. 调度引擎协同与 `arch35` 同步安全契约

### 3.1 直接复用 `hyper-multicore` 现有调度栈（构图一次、常驻缓存）

- **静态构图与缓存**：沿用 `ComputeGraph → AIMixTaskSpec / FillConfig → build_runtime_config → install_worker_queues / install_strided_worker_queues → serialize_runtime_config`，按 `(device, direction, cubes, cp, rank, replay, heads)` 缓存常驻 NPU 的只读 `uint8` 调度表；**训练数万步仅第 1 步构图，后续 step 只绑张量地址、清零 `all_event_counters`、轻算动态 tiling**。
- **MIX 1:2 展开与汇聚**：沿用现有 `hyper_multicore/tasks/aimix.py` 机制——每个 MIX 阶段自动展开成 `num_groups` 个 Cube 描述符 + `2 * num_groups` 个 Vector 描述符，分别落入物理同组 `(c, 2c, 2c+1)` 的 `cube_task_indices` / `vector_task_indices`，下游事件阈值设为 `3 * K` 完成 3 路汇聚。
- **对外接口形态**：与 `MegaMoE` / 910C 一致，每个方向只暴露 **1 个 `aclnn` 接口**（`aclnnHyperMegaKda` / `aclnnHyperMegaKdaGrad`），通过 out-of-tree `TORCH_LIBRARY(hyper_multicore)` 绑定，上层以 `MegaKda(nn.Module)` 透明接入 PyTorch / MindSpeed，无需改动 `torch_npu` 或 `op-plugin`。

### 3.2 `arch35` 专属同步安全边界（防死锁与防 Flag 串扰）

1. **禁止两个 MIX 任务之间乱序（Order-Locking）**：同一物理核组 `(c, 2c, 2c+1)` 的所有 MIX 任务必须以完全一致的顺序放入 `primary` 窗口且不可越位跳过；只有纯 AIC 的 `dW` / `OutProj` 等非 MIX 任务可以挂入 `secondary` 窗口乱序填泡。
2. **核验 `arch35` 的 `CrossCoreSetFlag<0x4>` / `<0x2>` 同步域**：
   - 经源码核验，`flashserve v26.11.0-release` 的 `arch35` KDA 核（`fwd_prepare`、`fwd_h`、`bwd_dhu` 等）广泛使用 `<0x4>`（A5 子块级 AIC↔AIV 配对模式）和 `<0x2>`。
   - **M1 强制门禁**：必须在 950DT 实机用 `msSanitizer --tool=synccheck` 实测“多组 MIX 并发 + 部分核跑纯 AIC `dW` / 纯 AIV `Conv/SHMEM`”场景，确认 `<0x4>` 严格局限于物理同组 `1 AIC + 2 AIV` 不跨 Core 广播，且每个算子退出前 Flag 严格配平并执行 `PipeBarrier<PIPE_ALL>()`。
3. **AIC 原子加走标量原生路径**：`worker_kernel.h:362-366` 已对 `arch35` 做过专门适配——AIC 端 `TriggerEvent` 直接走 `AscendC::AtomicAdd<int32_t>`（无需 arch22 的 L1 中转），事件通知延迟更低。

---

## 4. `flashserve v26.11.0-release` (`arch35`) 精准 Patch 清单

**依赖引入策略**：严禁整仓搬运，完全沿用 `hyper-multicore` 的 `dependencies.lock.json` + `_export_git_tree` 按需导出机制：
- 锁定 `flash_linear_attention_npu`（`tag: v26.11.0-release`，`commit: b2155d74d3e925c540c4b80d27e8d75846549214`），**仅导出下表算子的 `op_kernel/`（剔除 `arch22/`、`arch92/`、`op_host/op_api/`、`tests/`）**；
- 锁定 `catlass`（`commit: 41bf90da655bba3c66d0acd7e00abe33960ecfd6`，仅导出 `include/`）；
- 复用 `hyper-multicore` 现有 `ops-nn v9.2.0 (mxfp8)` 与 `ops-tensor (blaze)` 依赖锁。

### 4.1 `arch35` 逐算子精准改动表（行号已按 `b2155d74` 核准）

| 序号 | 算子 & 目标文件（`fla/ops/ascendc/...`） | 核型 | `arch35` 精确改动点（源码已定位） | `SyncAll` 处理 | 备注 |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **A1** | **`chunk_kda_fwd_prepare`**<br>`kda/chunk_kda_fwd_prepare/op_kernel/{chunk_kda_fwd_prepare_kernel.h, arch35/*}` | MIX 1:2 | `arch35/{cube,vec}.h` 无直接 `GetBlockIdx`，仅在外壳入口替换核号为 `(logical_core, logical_count)` + workspace 切 HP Arena | **0 处** | 内置 L2Norm/Gate/BetaSigmoid |
| **A2** | **`chunk_fwd_h`** (`USE_GK=1`)<br>`gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch35/chunk_fwd_h_{cube,vec}.h` | MIX 1:2 | Cube **L35-36**、Vec **L342-343** 逻辑核化；workspace 切 Arena | **0 处** | L0C→UB 直通 |
| **A3** | **`chunk_kda_fwd_finalize`**<br>`kda/chunk_kda_fwd_finalize/op_kernel/{chunk_kda_fwd_finalize_cube.h, arch35/chunk_kda_fwd_finalize_vec.h}` | **纯 AIC 或 MIX** | 逻辑核化；支持通过模板参数 `USE_AIV_INPUT_MOVER` 切换纯 AIC（释放 AIV 掩盖 Norm）或 MIX | **0 处** | A/B 实测选优 |
| **A4** | **`chunk_kda_bwd_prepare`**<br>`kda/chunk_kda_bwd_prepare/op_kernel/arch35/chunk_kda_bwd_prepare_{cube,vector}.h` | MIX 1:2 | Cube **L60-61**、Vec **L141-142** 逻辑核化；workspace 切 Arena | **0 处** | `CopyL0CToUB` 直通 |
| **A5** | **`chunk_gated_delta_rule_bwd_dhu`** (`USE_GK=1`)<br>`gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/arch35/chunk_gated_delta_rule_bwd_dhu_{cube,vector}.h` | MIX 1:2 | ① Cube **L126-127**、Vec **L455-456** 逻辑核化；<br>② **剥离 Vec L428-453 的 `dh0` 清零与 `SyncAll<true>()`（L452）** | **1 处（L452 必拆）**：改前置纯 AIV Zero Task | 同步回移植变长空序列修复 |
| **A6** | **`chunk_kda_bwd_finalize`**<br>`kda/chunk_kda_bwd_finalize/op_kernel/{chunk_kda_bwd_finalize.cpp, arch35/chunk_kda_bwd_finalize_{cube,vector}.h}` | MIX 1:2 | ① Cube **L60-61**、Vec **L1120-1121** 逻辑核化；<br>② **剥离外壳 `chunk_kda_bwd_finalize.cpp:L109` 的 `SyncAll<true>()`** 及尾部参数梯度归约 | **1 处（外壳 L109 必拆）**：改后继纯 AIV Reduce Task | **已原生融 Q/K L2Norm 反向** |
| **A7** | **`causal_conv1d` & `causal_conv1d_bwd`**<br>`gdn/gdn_preprocess/causal_conv1d*/op_kernel/arch35/causal_conv1d*_regbase.h` | **纯 AIV** | 入口逻辑核化（`regbase` 内部无 `GetBlockIdx` 与 `SyncAll`） | **0 处** | 纯 AIV，直接填 Proj 空隙 |
| **A8** *(可选)* | **`chunk_kda_bwd_recompute`** & **`cp/pre_process_{fwd,bwd}_kernel_merged`** (`arch35/`) | MIX 1:2 | 同款逻辑核化，按需开启省显存重算与 CP 摘要 | 按需核验 | CP 摘要后接 HP SHMEM |

### 4.2 910C（`arch22`）+ 950DT（`arch35`）双代同源编译设计

- **上层 0 分叉**：`MegaKda` Python 模块、CP SHMEM 协议、Head-Group 调度生成器、GM Event 拓扑在两代芯片上共用同一套代码；
- **底层编译宏分流**：
  - `assemble_multicore_source.py` 根据 `--architecture arch22 | arch35` 分别导出对应目录与 Patch；
  - `worker_kernel.cpp` 通过 `#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)` 切换包含 `arch35/` 与 MXFP8 Proj 适配器，实现**一次维护、两代交付**。

---

## 5. 分阶段实施计划与验收门禁（约 3~4 周）

### Milestone 0：950DT 双基线评估与立项门禁（2 天）
- **任务**：在 950DT 实机分别裸跑 ① `flashserve v26.11.0-release` 拆解三件套；② CANN 9.3.0 官方 `FlashKDA + FlashKDAGrad`（`B=1, T=4K/16K, H=32/96, K=V=128, C=64, BF16`），用 `msopprof` 量化核心单算子差距与整层 `Transpose` / MXFP8 / HCCL 占比。
- **决策 Gate**：确认 `flashserve` 拆解版与官方 `FlashKDA/Grad` 核心差距在 **15% 以内**（且目标业务含大 CP 或双代交付需求），正式放行 M1。

### Milestone 1：`arch35` MIX + `secondary` 并发安全验证（4 天）
- **任务**：
  1. 复用 910C 已打通的 `AIMixTaskSpec` + `WorkerQueues`，打通 **A1（MIX `FwdPrepare/arch35`）+ A3（纯 AIC `FwdFinalize`）+ HP `blaze_bmm`（MXFP8）** 混跑 Demo；
  2. 在 950DT 开启 `msSanitizer --tool=synccheck` 与 `memcheck`，重点验证 `arch35` `<0x4>` / `<0x2>` 在多核组并发与 `secondary` 窗口插队下的安全性。
- **准出 Gate**：`synccheck` **0 死锁、0 跨核 Flag 串扰、0 越界**；A1/A3 输出与 M0 Golden 一致。

### Milestone 2：950DT 单卡整层前向闭环（4 天）
- **任务**：合入 **A2（`chunk_fwd_h/arch35`）**、**A7（`causal_conv1d_regbase`）** 及 HP `arch35` `DynamicMxQuant + BlazeBMM (QKVg/OutProj)` + `GatedRMSNorm`；实测对比 A3 的 `USE_AIV_INPUT_MOVER = true/false` 两种模式，打通定长与变长路径。
- **准出 Gate**：端到端前向精度对齐 Golden；整层零 `Transpose`；相对纯 `flashserve` 串联前向提速 **≥ 15%**。

### Milestone 3：950DT 单卡整层反向闭环 + `dW` `secondary` 重叠（5 天）
- **任务**：
  1. 合入 **A4（`bwd_prepare`）**、**A5（`bwd_dhu` 去 L452 `SyncAll`）**、**A6（`bwd_finalize` 去 L109 `SyncAll`，启用内置 L2Norm 反向）**、**A7（`causal_conv1d_bwd_regbase`）**；
  2. 将 `OutProj dW` 与 `QKVg Proj dW`（MXFP8 BMM）挂入 `secondary` 候选窗口，实测 Cube 利用率提升；按需合入 `bwd_recompute`。
- **准出 Gate**：全套 7 路核心梯度 + Conv/Norm/Proj 梯度精度达标；`synccheck` 0 异常；`msopprof` 验证 `dW` 有效填平 AIV 空泡。

### Milestone 4：950DT 大 CP（CP=8/16）SHMEM 三轨掩盖与双代收口（5 天）
- **任务**：
  1. 接入 **A8（`cp/pre_process_{fwd,bwd}_kernel_merged/arch35`）**，用 HP SHMEM 单向三角异步 `put_signal` 替换 HCCL AllGather，编排 `Prepare/PreProcess ∥ SHMEM ∥ dW` 三轨并发；
  2. 跑通 CP=4 / CP=8 / CP=16 端到端对标（vs 纯 `flashserve + HCCL` 及 vs 官方 `FlashKDA/Grad + HCCL`），完成 50 轮确定性回归与 CI 接入。
- **准出 Gate**：CP16 前反向精度与单卡等价；相对官方 `FlashKDA/Grad + HCCL` 整层实现 **≥ 18%~30%** 端到端加速。

---

## 6. 风险台账（950DT 专项）

| 风险项 | 严重度 | 触发点 | 应对措施 |
| :--- | :---: | :--- | :--- |
| **`arch35` `<0x4>` 跨核同步域冲突** | 高 | 多 Head-Group 同时跑不同 MIX 任务 | M1 首周即用 950DT 实机 `synccheck` 压测；若某处 `<0x4>` 存在跨 Core 影响，局部替换为 `<0x2>` 或隔离调度 |
| **MXFP8 量化误差叠加 KDA 长序列递推** | 中 | `QKVg Proj` 量化精度影响 KDA 状态累积 | 仅外围 `QKVg / OutProj` 矩阵乘走 MXFP8，KDA 核心内部 `gk / state / dA_log` 严格保持 BF16 + FP32 累加，与 `flashserve` 标杆对齐 |
| **核心拆解相对 `FlashKDA` 单核劣势过大** | 中 | M0 实测若拆解三件套比 `FlashKDA` 慢超过 20% | 若 M0 出现该情况，单卡长序列场景及时止损改走方案 B，方案 A 聚焦大 CP 集群与 910C 场景 |
| **`dW` 挂 `secondary` 窗口抢占主路径 L2 Cache** | 低中 | 大 GEMM `dW` 刷掉 KDA 核心热数据 | 通过 `candidate_depth` 与 `SetL2CacheHint(CACHE_MODE_DISABLE)` 控制 `dW` 的 L2 污染（`flashserve` 核已自带流式 hint） |

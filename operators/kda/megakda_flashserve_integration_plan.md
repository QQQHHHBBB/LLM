# MegaKDA（910C / Arch22）接入 `flashserve` 算子库与 `hyper-multicore` 详细实施计划

> **目标平台**：Atlas A2 / A3（`ascend910b` / `ascend910_93`，`arch22 / DAV_2201`），CANN `9.1.0` / `9.2.0`（`v26.11.0-release` 要求 A2/A3 ≥ `8.5.2`；不编 950 MXFP8 时 CANN `9.1.0` 即可编译与运行）  
> **核心理念**：**“框架层只做编排与重叠，数学核最大程度复用开源已验证 AscendC”**  
> **锁定上游基线**：`flashserve/flash-linear-attention-npu` 稳定版 **`v26.11.0-release`**（`commit: b2155d74d3e925c540c4b80d27e8d75846549214`，`tree: ed441b115df81fd9235c3d9eee9c27655a0d8d1d`，`2026-12-15`）+ `cann/catlass`（`commit: 41bf90da655bba3c66d0acd7e00abe33960ecfd6` 纯头文件）+ `cann/ops-nn` + `cann/ops-transformer` + `hyper-multicore`

---

## 1. 架构决策与总体路线

### 1.1 前反向统一采用 `flashserve` 拆解版与混搭 `ops-transformer` 的架构对比

| 决策维度 | 混搭 `ops-transformer` 前向 + `flashserve` 反向 | **统一采用 `flashserve` 拆解版前反向（推荐）** |
| :--- | :--- | :--- |
| **910C (`arch22`) 内部同步** | `ops-transformer` `ChunkKdaFwd` 为单体四段串行，段间含 **3~4 次全核 `SyncAll<false>()`**，子核并发必 hang，且无法在段间插入 CP 通信 | 天然拆分为 `Prepare` / `FwdH` / `Finalize` 三个独立 `arch22` 算子，**前向三段 0 次 `SyncAll`**，段间天然可插入 CP 摘要与 SHMEM 通信 |
| **910C 异构重叠红利** | `Finalize` 绑定在单体 kernel 内部 | `flashserve` 的 `chunk_kda_fwd_finalize` 在 `arch22` 下为**纯 AIC（Cube-Only）**，零 AIV 占用，释放全部 AIV 与 `GatedRMSNorm` / `Conv1d` / SHMEM 并发 |
| **L2Norm / Beta 融合与缓存闭环** | `ops-transformer` 不含 `use_qk_l2norm_in_kernel`、`use_beta_sigmoid_in_kernel` 及 `q_rstd/k_rstd/beta_eff` 输出，混搭需强行关闭并外置 | `chunk_kda_fwd_prepare` 按 `backward_mode="save"/"recompute"` 原生输出反向所需全套中间量，**前反向数值与布局 100% 闭环** |
| **维护代码量** | 需手拆 `ops-transformer` 单体 kernel 并维护两套中间量适配 | 仅需维护 **6 个轻量逻辑核 Patch + 1 个框架 `TASK_AICORE_MIX` 原语 + 极少量胶水 AIV（<400 行）** |

> [!IMPORTANT]
> **全链路数值与接口契约（锁定口径，避免前反向错位）**  
> 1. 精度与形状：`q/k/v/attn_out/h` 主张量 `BF16`；`gk/final_state/A_log/dt_bias/dA_log/d_dt_bias` 为 `FP32`；固定 `K = V = 128, chunk_size = 64`。  
> 2. Gate 语义：`safe_gate = True`，`use_gate_in_kernel = True`，`use_exp2 = True`，`lower_bound ∈ [-5, 0)`，`state_v_first = False`（状态末两维 `[K, V]`）。  
> 3. 内部计算布局：KDA 核心阶段统一保持 **head-major（`BNSD` / `NTD`）**，由 `QKVg Proj` 输出 / `GatedRMSNorm` 输入侧吸收转置，消除 `aclnn` L2 层的额外 `Transpose` kernel 开销。

### 1.2 整层性能收益量化评估（相对纯 `flashserve` ACLNN + HCCL）

**核心结论**：仅封装纯 KDA Core 收益有限（2%~6%）；在「KDA 整层（Proj/Conv/Norm + 消除 `Transpose`）+ CP SHMEM 异步通信掩盖」粒度下构建 MegaKernel，可获得显著端到端收益（单卡整层 **15%~25%**，多卡 CP 整层 **25%~45%+**）。

- **4 项主要收益来源**：
  1. **消除大张量 `Transpose` 冗余访存**：`flashserve` 公开接口接收 `BSND/TND`，L2 层对 `q/k/v/g/beta/dO` 等多次插入 `l0op::Transpose` 转换为内部 `BNSD/NTD`；以 `B=1, T=16K, H=96, D=128, BF16` 计，单张量 402 MB，前反向 8~10 次转置带来 **6~8 GB 额外 HBM 访存（~4–5 ms）**。Mega 整层内部保持 head-major，可直接消除该开销。
  2. **纯 AIC 与纯 AIV 异构掩盖**：`QKVg Proj`、`OutProj`、`FwdFinalize`（910C 纯 AIC）、`ProjGrad` 跑 Cube 时，AIV 100% 空转；`Conv1d(_bwd)`、`GatedRMSNorm(_bwd)`、`dh0 Zero`、`dA_log/dt_bias Reduce` 跑 Vector 时，AIC 100% 空转。按 Head-Group 重叠编排可掩盖外围 AIV 耗时 **60%~85%**。
  3. **消除 35~40 次独立 Kernel Launch 与 2 次全核 `SyncAll` 气泡**：单层前反向可省下 **0.4~1.0 ms** 调度与同步气泡（短序列/小分片下尤为显著）。
  4. **多卡 CP 异步通信掩盖（最大红利）**：纯 `flashserve` 的 CP 需全卡退出 kernel 后同步调 HCCL AllGather（整卡干等）；HP 改为按 Head-Group 切分 + SHMEM 单边异步 `put_signal`，可把 **60%~85%** 的 CP 通信藏进其余 Head-Group 的计算中。
- **客观天花板**：KDA 核心的 5 个 MIX 算子（`FwdPrepare`/`FwdH`/`BwdPrepare`/`BwdDhu`/`BwdFinalize`）本体已是高优 1:2 C-V 流水，Mega 不会改变单算子内部算力上限。

| 业务场景（910C / Atlas A3，前向 + 反向整层） | 纯 `flashserve` (ACLNN + HCCL) 主要瓶颈 | Mega 核心收益构成 | **理论整层提速预估** |
| :--- | :--- | :--- | :---: |
| **场景 A：单卡中短序列**<br>`CP=1, T=2K~4K, H=32~96` | 35+ kernel 气泡 + 多次 `Transpose` + 外围 Conv/Norm 占比高 | 消气泡 + 消 `Transpose` + `Proj/FwdFinalize` 掩盖外围 AIV | **18% ~ 30%** |
| **场景 B：单卡长序列**<br>`CP=1, T=16K~32K, H=96` | KDA MIX 核心占 65%~75%，但 `Transpose` 与外围 AIV 仍有 20%~25% 空间 | 消 `Transpose`（~8%~12%）+ 外围 C-V 掩盖（~5%~10%）+ 去 `SyncAll` | **12% ~ 22%** |
| **场景 C：多卡 CP 训练（核心发力点）**<br>`CP=8 / CP=16, 每卡 4K~16K` | HCCL AllGather 阻塞整卡 + 上述单卡全部开销 | **SHMEM 异步三轨掩盖 CP 通信** + 消 `Transpose` + 外围 C-V 掩盖 | **25% ~ 45%+**<br>（CP 越大收益越高） |
| **反例：仅包纯 KDA Core**<br>`CP=1, 无外围层, 输入已是 BNSD` | 几乎全部是 `flashserve` 内部 MIX 计算 | 仅省 5~6 次 launch + 2 次 `SyncAll` | **2% ~ 6%**（不建议） |

---

## 2. 全链路 DAG 与三轨异构重叠编排

在 `hyper-multicore` 持久核内，将全卡 AI Core 按 **Head-Group（如 4~8 个 Head 一组，或动态切片）** 划分，把算子分为 **4 种执行轨** 进行流水重叠：

- **纯 AIC 轨**：`QKVg Proj`、`OutProj`、**`KDA FwdFinalize`（910C 专属优势）**、反向对应 `MatmulGrad`
- **MIX 1:2 轨**：`FwdPrepare`、`FwdH`、`BwdPrepare`、`BwdDhu`、`BwdFinalize`、`CP PreProcess`
- **纯 AIV 轨**：`CausalConv1d(_bwd)`、`GatedRMSNorm(_bwd)`、`dh0 Zero`、`dA_log/d_dt_bias Reduce`、CP 仿射前缀和/逆序合并
- **SHMEM 轨（AIV 发起单边异步）**：CP 前向/反向边界状态 `put_signal` + 轮询就绪

```mermaid
flowchart LR
    subgraph FWD["前向流水（按 Head-Group 切分并发）"]
        F1["QKVg Proj<br/>纯 AIC (CANN)"] --> F2["CausalConv1d<br/>纯 AIV (CANN/轻量)"]
        F2 --> F3["chunk_kda_fwd_prepare<br/>MIX 1:2 (flashserve)"]
        F3 --> F4["CP PreProcessFwd + SHMEM<br/>MIX/AIV (flashserve + HP)"]
        F4 --> F5["chunk_fwd_h (USE_GK=1)<br/>MIX 1:2 (flashserve)"]
        F5 --> F6["chunk_kda_fwd_finalize<br/>纯 AIC (flashserve)"]
        F6 --> F7["GatedRMSNorm<br/>纯 AIV (CANN/轻量)"]
        F7 --> F8["OutProj<br/>纯 AIC (CANN)"]
    end

    subgraph BWD["反向流水（按 Head-Group 切分并发）"]
        B1["OutProjGrad<br/>纯 AIC"] --> B2["GatedRMSNormGrad<br/>纯 AIV"]
        B2 --> B3["chunk_kda_bwd_prepare<br/>MIX 1:2 (flashserve)"]
        B3 --> B4["CP PreProcessBwd + SHMEM<br/>MIX/AIV (flashserve + HP)"]
        B4 --> B5["dh0 Zero (纯 AIV)<br/>+ bwd_dhu (MIX 1:2)"]
        B5 --> B6["chunk_kda_bwd_finalize<br/>MIX 1:2 (去 SyncAll)"]
        B6 --> B7["dA_log/dt_bias Reduce<br/>纯 AIV (HP 轻量)"]
        B6 --> B8["Conv1dGrad + QKVgProjGrad<br/>AIV + AIC"]
    end

    F6 -. "AIC 执行 G0 Finalize<br/>AIV 并发执行 G0 Norm / G1 Conv" .-> F7
    B7 -. "AIV 归约参数梯度<br/>AIC 并发执行 QKVgProjGrad" .-> B8
```

### 2.1 整层各模块与 HyperMulticore（HP）优势利用矩阵

在 910C（`arch22`）整层 KDA 中，不同模块对 HP 能力的依赖与收益贡献存在明确分工：

| 整层模块 / 阶段 | 可利用的 HP 核心机制 | 收益类型与作用方式 | 收益归属判定 |
| :--- | :--- | :--- | :---: |
| **`QKVg Proj`、`OutProj` 与 `FwdFinalize`（910C 纯 AIC）** | 持久核事件驱动 + 独立 AIC/AIV 队列并发 | 在 AIC 执行矩阵乘与 `FwdFinalize` 期间，AIV 同步执行相邻 Head-Group 的 `CausalConv1d`、`GatedRMSNorm` 及参数归约，消除异构硬件空转 | **HP 核心增量收益** |
| **反向权重梯度 `dW`（`QKVg/OutProj dW`）** | `ReadyWindow` 的 `secondary` 候选窗口 | `dW` 不阻塞激活梯度主链路，挂入 `secondary` 窗口后，在 AIC 等待 AIV 或 CP 通信期间自动填充执行，提升 Cube 利用率 | **HP 核心增量收益** |
| **跨阶段布局衔接（`Proj → Conv → KDA → Norm`）** | 单持久核内统一 Arena 与 head-major 约定 | 消除 `flashserve` 独立 ACLNN 接口在 `BSND ↔ BNSD` 间插入的 8~10 次大张量 `Transpose`（16K 下减少 6~8 GB HBM 冗余访存）及 35~40 次 kernel launch 气泡 | **HP 核心增量收益** |
| **CP 跨卡状态传输（前向 `[He \| M]`、反向 `[E_r \| P_r]`）** | Head-Group 切片 + AIV 发起 SHMEM 单向三角异步 `put_signal` | 替代同步阻塞全卡的 HCCL AllGather；`Group 0` 发出单向多播的同时，AIC/AIV 继续计算 `Group 1..G-1`，掩盖 60%~85% CP 通信延迟 | **HP 核心增量收益（多卡最大贡献）** |
| **尾部清理与归约（`dh0 Zero`、`dA_log/d_dt_bias Reduce`）** | GM 原子事件计数器（`all_event_counters`） | 剥离上游 `bwd_dhu` 与 `bwd_finalize` 内的全核 `SyncAll`，改由独立纯 AIV Task 与事件接力完成，避免子核并发死锁并消除全片栅栏尾拖 | **HP 架构使能收益** |
| **高频重复迭代（训练数万步调用）** | `RuntimeConfig` 静态构图常驻 NPU 缓存 + 逐 step 动态绑址 | 仅首次构图并拷贝调度表，后续 step 仅绑定张量指针、清零事件计数器并轻量更新 tiling，实现零 Host 构图开销 | **HP 运行时开销优势** |
| **5 个 KDA 核心 MIX 1:2 算子本体**（`FwdPrepare`、`FwdH`、`BwdPrepare`、`BwdDhu`、`BwdFinalize`） | `AIMixTaskSpec` 逻辑核化与 1:2 物理绑定承载 | 算子内部 Cube-Vector 乒乓流水与 `<0x2>` 同步由 `flashserve` 源码保证；HP 提供的是**按 Head-Group 切分核组的并发容器**，不改变单算子本体算力上限 | **上游算子本体性能（HP 负责复用与编排）** |

---

## 3. 核心工程设计

### 3.1 `hyper-multicore` 框架层改造：补齐 `TASK_AICORE_MIX`

核验现状：`hyper_multicore/ops/runtime/runtime_config.hpp#L61-L65` 已经预留了 `TaskAiCoreType::TASK_AICORE_MIX = 3`，且 `hyper_multicore/ops/runtime/worker_kernel.h#L142-L144` 已支持 `explicit_queues_`。补齐 MIX 原语的改动高度收敛，集中在 4 处：

1. **调度器与队列校验放行 `TASK_AICORE_MIX`**
   - **C++ 运行时校验**（`runtime_config.hpp:534-545` `areWorkerQueuesValid`）：允许 `cube_queue[c]` 和 `vec_queue[2*c], vec_queue[2*c+1]` 均包含 `TASK_AICORE_MIX` 类型任务。
   - **Python 调度器**（`hyper_multicore/scheduler/scheduler.py`、`worker_queues.py`）：新增 `add_mix_task(core_group, ...)` 接口——给定占用的物理 AI Core 集合 `C = {c_0, ..., c_{K-1}}`，自动生成逻辑核映射 `logical_core = 0..K-1, logical_count = K`，并向 `cube_queue[c_i]`、`vec_queue[2*c_i]`、`vec_queue[2*c_i + 1]` 同步插入配对任务描述符（共享同一 `wait_event`；仅由其中一个子核或按 3 路汇聚触发后继 `ready_event`）。
2. **`worker_kernel.h` 执行分发**
   - 在 `KernelWorkerBase` 主循环中，当 `task_desc.task_aicore_type == TASK_AICORE_MIX` 时：
     - AIC 端（`#ifdef HMC_RUNTIME_CUBE`）执行对应算子的 `CubeProcess(logical_core, logical_count, ...)`；
     - AIV 端（`#ifndef HMC_RUNTIME_CUBE`）执行对应算子的 `VectorProcess(logical_core, logical_count, sub_block_idx, ...)`，其中 `sub_block_idx = worker_id & 1` 固定对应物理 `GetSubBlockIdx()`。
   - **完成事件汇聚规则**：MIX 任务必须等 **1 AIC + 2 AIV 全部完成**后才视为该逻辑 Tile 完成（可在 `all_event_num_triggers` 计数中将每个 MIX Tile 记为 3 次 trigger，复用现有 `TriggerEvent` 零新增硬件同步）。
3. **硬件 Flag 零冲突契约（关键安全边界）**
   - **隔离原则**：HP 框架层继续坚持纯 GM 原子事件同步，**绝对不触碰硬件 `CrossCoreSetFlag / WaitFlag`（ID 0~15）**。
   - **多组并发安全性**：经源码核验，`flashserve` 的 6 个 KDA 核心 `arch22` 算子内部全部使用 `mode = 0x2`（单 AI Core 本地 1 AIC ↔ 2 AIV 硬件信号）。在 C220 架构下，不同 AI Core 的 `mode = 0x2` 通道物理隔离，因此**多个 Head-Group 并行跑不同 MIX 算子，或部分核跑 MIX、另一部分核跑纯 AIC/AIV 算子，绝不会发生硬件 Flag 串扰**。
   - **Clean-Exit 约束**：每个 MIX 算子退出前，其内部所有 `CrossCoreSetFlag / WaitFlag` 必须严格配平，并在 `ExecuteComputeKernel` 返回前执行 `AscendC::PipeBarrier<PIPE_ALL>()`，杜绝残留信号污染后续任务。
4. **`CP PreProcessFwd` 的 `mode = 0x4` 专项处理**
   - 核验发现 `cp/pre_process_fwd_kernel_merged/op_kernel/arch22/pre_process_fwd_kernel_merged_{cube,vector}.h` 使用了 `CrossCoreSetFlag<0x4>` / `CrossCoreWaitFlag<0x4>`。
   - **处置方案**：在 M4 接入 CP 时，先确认 `<0x4>` 是否仅用于单 Core 内或会跨 Core 干扰；若跨 Core 干扰，要么将其替换为 `<0x2>` 本地同步，要么在调度约束中将该任务标记为同片无并发 `<0x4>` 互斥区。

---

### 3.2 `flashserve` 依赖引入机制（按需子树导出）与精准 Patch 清单

**依赖策略：坚决不将 `flashserve` 整仓代码拷入 `hyper-multicore`**，完全沿用现有 `hyper_multicore/_build/dependencies.lock.json` + `hyper_multicore/_build/prepare_dependencies.py` + `hyper_multicore/_build/assemble_multicore_source.py#L189-L218` 的 **“锁远端 commit + 构建期 `_export_git_tree` 按子树按需导出 + 隔离目录打 Patch”** 管线：

- **仓内存储极简**：`hyper-multicore` 仅新增 `dependencies.lock.json` 中的两项锁条目：① `flash_linear_attention_npu`（`tag: v26.11.0-release`、`commit: b2155d74d3e925c540c4b80d27e8d75846549214`、`tree: ed441b115df81fd9235c3d9eee9c27655a0d8d1d`）；② `catlass` 纯头文件仓（`https://gitcode.com/cann/catlass.git`，`commit: 41bf90da655bba3c66d0acd7e00abe33960ecfd6`，仅导出 `include/`，确保在 CANN `9.1.0` 上 `catlass/*` 与 `tla/*` 100% 编译一致；离线/内网构建通过 `--source-dir` 指向本地或内部镜像仓）；外加 `hyper_multicore/ops/patches/` 下的 6~8 个轻量 `.patch` 文件。
- **头文件依赖扫描已核验（干净无耦合）**：6 个 `arch22` 核心算子的 `#include` 仅指向**各自目录下的 `op_kernel/` 头文件**以及标准 CANN/CATLASS 头（`catlass/*`、`tla/*`、`lib/matmul_intf.h`、`adv_api/utils/init_global_memory.h`），**零依赖 `flashserve` 仓内的 Python、ACLNN、测试或其它算子公共目录**。构建期 `_export_git_tree` 只需导出以下 6~8 个算子的 `op_kernel/`（剔除 `arch35/` 与 `arch92/`）即可独立编通。

共维护 **6 个核心 Patch + 2 个可选 Patch**（以下行号均已按 **`v26.11.0-release` (`b2155d74`)** 源码核准）：

| 序号 | 算子 & 目标文件（`fla/ops/ascendc/...`） | 核型 | 精确改动点（基于 `v26.11.0-release` 已定位） | `SyncAll` 处理 | 预计行数 |
| :---: | :--- | :---: | :--- | :--- | :---: |
| **P1** | **`chunk_kda_fwd_prepare`**<br>`kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_{cube,vector}.h` | MIX 1:2 | ① Cube L390 (`GetBlockIdx()`)、Vec L671 (`GetBlockIdx()/sub`) 逻辑核化；workspace 切 HP arena；<br>② **兼容性回移植**：Vec L36 `CacheMode::CACHE_MODE_DISABLE` 补全 `AscendC::` 前缀，避免命名空间冲突 | 无 | ~35 行 |
| **P2** | **`chunk_fwd_h`** (`USE_GK=1`)<br>`gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_{cube,vec}.h` | MIX 1:2 | Cube L34-35、Vec L26-27 逻辑核化；暴露 `USE_GK=true, USE_EXP2=true, STATE_V_FIRST=false` 模板入口；workspace 切 arena | 无 | ~35 行 |
| **P3** | **`chunk_kda_fwd_finalize`**<br>`kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_cube.h` | **纯 AIC** | 仅替换 `GetBlockIdx/Num` → `(logical_core, logical_count)`；`arch22` 下 `kUseAivInputMover=false`，零 AIV 依赖 | 无 | ~20 行 |
| **P4** | **`chunk_kda_bwd_prepare`**<br>`kda/chunk_kda_bwd_prepare/op_kernel/arch22/chunk_kda_bwd_prepare_{cube,vector}.h` | MIX 1:2 | Cube L43、Vec L31-32 逻辑核化；workspace 切 arena | 无 | ~30 行 |
| **P5** | **`chunk_gated_delta_rule_bwd_dhu`** (`USE_GK=1`)<br>`gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/chunk_gated_delta_rule_bwd_dhu_{cube,vector}.h` | MIX 1:2 | ① Cube L114-115、Vec L169-170 逻辑核化；<br>② **剥离 Vec L142-167 的 `dh0` 清零与 `SyncAll<true>()`（L166）**；<br>③ **缺陷回移植**：合并 `v26.12.0` 中 3 行变长空序列 `CopyEmptySequenceDh0` 修复 | **必拆**：改为 HP 前置纯 AIV Zero Task | ~50 行 |
| **P6** | **`chunk_kda_bwd_finalize`**<br>`kda/chunk_kda_bwd_finalize/op_kernel/arch22/chunk_kda_bwd_finalize.h` | MIX 1:2 | ① L51 / L410 / L412 / L445 逻辑核化；<br>② **剥离 L443 `SyncAll<true>()` 及尾部 `dA_log / d_dt_bias` 归约**，直接导出每核局部部分和 | **必拆**：改为 HP 后继纯 AIV Reduce Task | ~55 行 |
| **P7** *(可选)* | **`chunk_kda_bwd_recompute`**<br>`kda/chunk_kda_bwd_recompute/op_kernel/chunk_kda_bwd_recompute_{cube,vector}.h` | MIX 1:2 | Cube L80-82、Vec L70 逻辑核化（仅开启 `disable_recompute=false` 省显存模式时需要） | 无 | ~30 行 |
| **P8** *(CP 可选)* | **`pre_process_{fwd,bwd}_kernel_merged`**<br>`cp/pre_process_{fwd,bwd}_kernel_merged/op_kernel/arch22/*` | MIX 1:2 | 逻辑核化 + 核查/替换 `pre_process_fwd` 中的 `<0x4>` 同步模式 | 需实机确认 `<0x4>` | ~60 行 |

> [!TIP]
> **Host Tiling 轻量化复用策略**  
> 不把 `flashserve` 庞大的 `aclnn` L2/L0 代码整套编译进 HP，而是直接复用其 `*_tiling_data.h` 结构体定义，在 HP Host 侧（`hyper_megakda` tiling 构建函数）按 Head-Group 计算每个子任务的 `TilingData` 并打包进 HP `TaskDesc` 附加参数区；所有算子的临时 workspace 统一在 HP Arena 中按生命周期复用（前向结束即释放或复用为反向 workspace）。

---

### 3.3 外围算子复用与极简自写边界

遵循“能复用绝不手写”原则，整个 MegaKDA 仅需极少量自写纯 AIV 胶水核（总计 < 400 行）：

| 模块 | 来源 | 说明 |
| :--- | :--- | :--- |
| `QKVg Proj` / `OutProj` 及反向 GEMM | **复用** `ops-transformer` / HP 现有 GEMM | 已有逻辑核 Patch，直接拼入纯 AIC 轨 |
| `CausalConv1d` / `CausalConv1dGrad` | **复用** `ops-nn` 或 `flashserve/gdn_preprocess` | 若 `flashserve` `arch22` 缺失正向常规路径，直接复用 PR #89 已有轻量 ShortConv AIV 核（已验证通过） |
| `GatedRMSNorm` / `GatedRMSNormGrad` | **复用** `ops-nn` RMSNorm（已有 HP patch）+ 门控融合，或复用 PR #89 已有 AIV 核 | 纯 AIV，刚好填满 `FwdFinalize`（纯 AIC）与 `OutProj` 间隙 |
| `dh0 Zero` & `dA_log / d_dt_bias Reduce` | **极简自写纯 AIV（~100 行）** | 替代 P5/P6 剥离掉的两个 `SyncAll` 尾巴；按 Head 并行 Vector 归约（告别单核标量循环，兼顾精度与性能） |
| CP 前缀和 / 逆序合并 + SHMEM 收发 | **复用 PR #89 SHMEM 通信引擎 + 极简合并核（~200 行）** | 接在 `pre_process_{fwd,bwd}_kernel_merged` 之后，吃上 HP 单边异步通信掩盖 |

---

## 4. 分阶段实施路线图（共 5 个 Milestone，约 3~4 周）

> [!NOTE]
> **核心执行顺序原则（问题解耦）**：严格遵守 **「先通 `TASK_AICORE_MIX` 框架 + 1 个 MIX（P1）与 1 个纯 AIC（P3）冒烟过 `synccheck` → 再批量导出剩余算子打 Patch」**，把“框架调度 Bug（死锁 / Flag 泄漏）”与“单算子逻辑核化 / 布局 Bug”彻底隔离。

### Milestone 0：基线建立与规格冻结（2 天）
- **任务**：
  1. 在 910C 实机独立编译 `flashserve` 稳定版 **`v26.11.0-release`（`b2155d74`）**，跑通单卡 `B=1, T=4K/16K, H=32/96, K=V=128, C=64, BF16` 的 `Fwd(Prepare→FwdH→Finalize)` + `Bwd(Prepare→Dhu→Finalize)` 与变长 `cu_seqlens` 用例。
  2. 用 `msopprof` 采集 6 个独立算子的设备耗时（逐算子拆解）与端到端基线，并保存 Golden 输入输出张量（含前反向全套梯度）。
  3. 明确验证 `use_qk_l2norm_in_kernel`、`use_beta_sigmoid_in_kernel` 在 A2/A3 `Finalize` 上的精确开关组合。
- **准出 Gate**：`flashserve` 独立前反向精度与 PyTorch 参考实现对齐，形成可复现的基线报表。

### Milestone 1：`hyper-multicore` `TASK_AICORE_MIX` 框架原语打通（4 天）
- **任务**：
  1. 修改 `runtime_config.hpp`、`worker_kernel.h` 及 Python `scheduler.py` / `worker_queues.py`，实现 `TASK_AICORE_MIX` 1:2 物理绑定派发与 3 路完成事件汇聚。
  2. 先打 **P3（纯 AIC `chunk_kda_fwd_finalize`）** 与 **P1（MIX `chunk_kda_fwd_prepare`）** 两个最小 Patch，跑通“1 个纯 AIC + 1 个 MIX”子核并发 Demo（例如前一半核跑 `FwdPrepare`，后一半核跑 `FwdFinalize` / 模拟 AIV 负载）。
  3. 在 910C 上开启 `msSanitizer --tool=synccheck` 与 `memcheck` 做压力测试（单核组、多核组、混跑纯 AIC/AIV、连续 100 轮循环）。
- **准出 Gate**：`synccheck` **0 死锁、0 未配平 Flag、0 越界**；P1/P3 输出与 Milestone 0 Golden 逐位一致（或误差 < 1e-6）。

### Milestone 2：单卡 KDA 前向全链路集成（4 天）
- **任务**：
  1. 合入 **P2（`chunk_fwd_h`）**，打通 HP 单核内 `QKVg Proj → Conv1d → FwdPrepare → FwdH → FwdFinalize → GatedRMSNorm → OutProj` 全链路。
  2. 接入 Head-Group 切分调度，实现核心重叠：`FwdFinalize (纯 AIC) ∥ GatedRMSNorm / 下组 Conv (纯 AIV)`。
  3. 同步验证定长 (`BNSD`) 与变长 (`NTD + cu_seqlens`) 两条路径。
- **准出 Gate**：单卡前向端到端精度全部通过；`msopprof` 实测相对 Milestone 0 独立算子串联（含 `Transpose` + launch 间隙）显著提速（目标 **≥ 15%~20%**）。

### Milestone 3：单卡 KDA 反向全链路集成（5 天）
- **任务**：
  1. 合入 **P4（`bwd_prepare`）**、**P5（`bwd_dhu` 去 `SyncAll`）**、**P6（`bwd_finalize` 去 `SyncAll`）**，补齐前置 `dh0 Zero` 和后继 `dA_log/d_dt_bias Reduce` 纯 AIV Task。
  2. 跑通 `disable_recompute=true`（零重算高速路径）全链路，核对 `dq, dk, dv, d_beta, d_g, dA_log, d_dt_bias` 全部 7 路梯度与 Golden 误差。
  3. 按需合入 **P7（`bwd_recompute`）**，打通 `disable_recompute=false` 省显存模式。
  4. 编排反向异构重叠：`dA_log/d_dt_bias Reduce + Conv1dGrad (纯 AIV) ∥ QKVg ProjGrad (纯 AIC)`。
- **准出 Gate**：全套反向梯度满足训练精度门禁（BF16 相对误差/余弦相似度达标，`dA_log/d_dt_bias` 确定性可复现）；`synccheck` 0 告警/0 死锁；端到端前+反向相对非融合基线达成预期加速。

### Milestone 4：CP 接入、三轨全重叠调优与收敛（5 天）
- **任务**：
  1. 接入 **P8（`pre_process_{fwd,bwd}_kernel_merged`）**，重点核验并消除 `pre_process_fwd` 的 `<0x4>` 跨核同步风险（改 `<0x2>` 或隔离调度）。
  2. 将 `PreProcessFwd/Bwd` 输出的 `[h|m]` / `[E_r|P_r]` 直接对接 HP 的 SHMEM 单边异步 `put_signal` 与 Head-Group 流水（参考已有设计文档 `megakda_head_group_design.md` 中的 AIC/AIV/SHMEM 三轨掩盖策略）。
  3. 进行多卡 CP=4 / CP=8 / CP=16 端到端压测、显存峰值审计与 50 轮二进制确定性回归。
  4. 清理临时开关，沉淀完整 `dependencies.lock.json`、Patch 文件、CI 单元测试及架构文档。
- **准出 Gate**：CP16 前反向精度与单卡等价；CP 通信净暴露大幅压缩；全部单元测试与 `synccheck` 纳入 CI 门禁。

---

## 5. 风险台账与应对策略

| 风险项 | 严重度 | 触发场景 | 预防与兜底方案 |
| :--- | :---: | :--- | :--- |
| **MIX 算子退出残留未配平 Flag** | 高 | 某边界分支（如尾 chunk / 空序列）提前 `return` 导致 `SetFlag/WaitFlag` 次数不齐，拖垮后续任务 | M1 阶段强制全覆盖 `cu_seqlens` 尾块/空段 + `msSanitizer synccheck`；必要时在 Patch 出口统一补齐尾包配对 |
| **`pre_process_fwd` 的 `<0x4>` 干扰并发核** | 中高 | CP 摘要核与其它 MIX 任务同卡并发 | M4 优先将 `<0x4>` 改为 `<0x2>`；若硬件指令依赖无法改，则兜底用调度栅栏隔离该任务（或退回复用 PR #89 已有轻量状态摘要核） |
| **A2/A3 `Finalize` 未融 Q/K L2Norm 反向** | 中 | 模型开启 `use_qk_l2norm_in_kernel=true` 时，A2/A3 `flashserve` 反向未内嵌 L2Norm 反向 | 统一把 Q/K L2Norm 前反向抽成 HP 内独立纯 AIV 小算子（夹在 `Conv1d` 与 `Prepare` 之间），且顺便填补 AIC 间隙 |
| **多算子拼接导致中间 GM 读写膨胀** | 中 | `disable_recompute=true` 下保存大量 head-major 中间量（`gk, w, u, qg, kg, v_new, Aqk, Akk, h`） | 默认支持 `backward_mode="recompute"`（接入 P7），按序列长度自动切换 `save` / `recompute` 档位平衡显存与算力 |
| **与 PR #89 现有代码的演进冲突** | 低 | PR #89 已手写完整前反向并持续迭代 | 建议作为 **独立演进分支 / 模块（如 `hyper_megakda_v2` 或 `reuse_backend`）** 并行验证，待 M2/M3 实机数据跑出后，与 PR #89 做同配置 A/B 对比再决定替换策略 |

---

## 6. 建议的下一步启动动作

如你认可这份计划，建议按以下顺序直接启动：
1. **确认约束条件**：确认目标模型是否固定 `K=V=128, C=64`，以及是否需要首期支持 `disable_recompute=false`（P7）与 CP（P8）。
2. **启动 Milestone 1 设计细化**：先输出 `TASK_AICORE_MIX` 在 `runtime_config.hpp` / `worker_kernel.h` / `scheduler.py` 的具体数据结构与派发伪代码，以及 **P1 + P3** 的首版 Patch 草案。

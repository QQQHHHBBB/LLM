# LLM 技术笔记与架构演进

系统整理大语言模型（LLM）领域的深度技术文档，涵盖**模型架构、大规模训练、推理系统与底层算子优化**。

## 目录结构

```text
LLM/
├── architecture/       # 模型架构与核心机制（注意力机制、MoE、位置编码等）
├── training/           # 大规模预训练、长上下文训练、分布式并行（TP/PP/CP/ZeRO）等
├── inference/          # 推理引擎、KV Cache 优化、PagedAttention、量化与投机解码等
└── operators/          # 底层算子与内核实现（FlashAttention、Triton、FLA/CUDA 内核等）
```

## 文档索引

### 1. 模型架构 (`architecture/`)

| 文档 | 核心主题 | 状态 |
| --- | --- | --- |
| [大语言模型注意力机制的三条演进路线](./architecture/attention/LLM注意力的三条路线.md) | 稠密压缩（MHA/GQA/MQA/MLA）、动态稀疏（DeepSeek-V3.2 DSA / Qwen3.8-Flash-Next QSA）、循环式线性注意力与 SSM（核化线性 / DeltaNet / Gated DeltaNet / KDA / Mamba-2） | 已完成 |

### 2. 训练 (`training/`)

*持续更新中（分布式并行、长上下文训练、稳定性与优化器等）。*

### 3. 推理 (`inference/`)

*持续更新中（KV Cache 管理、Continuous Batching、量化部署与投机解码等）。*

### 4. 算子与内核 (`operators/`)

| 文档 | 核心主题 | 状态 |
| --- | --- | --- |
| [MegaKDA（910C / Arch22）接入 `flashserve` 算子库与 `hyper-multicore` 详细实施计划](./operators/kda/megakda_flashserve_integration_plan.md) | 910C (`arch22`) KDA 前反向与 CP 全链路复用 `flashserve v26.11.0-release`、`TASK_AICORE_MIX` 1:2 物理绑定与硬件 Flag 隔离、Head-Group 三轨重叠编排、收益量化评估与 5 阶段实施计划 | 已完成 |
| [MegaKDA（Ascend 950DT / Arch35）融合架构与工程设计文档](./operators/kda/megakda_950dt_design.md) | Ascend 950DT (`arch35`) 方案 A/B/C 选型与 `FlashKDA` 兼容性剖析、MXFP8 切片流水 + `secondary` 窗口填 `dW` + 零 `Transpose` + SHMEM CP 异步掩盖架构、`flashserve v26.11.0-release` `arch35` 精准 Patch 清单与 M0~M4 计划 | 已完成 |

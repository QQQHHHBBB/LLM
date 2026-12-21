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

| 文档 | 核心主题 | 状态 |
| --- | --- | --- |
| [PyTorch DataLoader 数据读取全链路解析](./training/dataloader/PyTorch_DataLoader数据读取全链路解析.md) | 索引分发（Sampler / BatchSampler / Megatron 分布式采样）、Worker 解耦与共享内存零拷贝边界、预取在途任务模型与队头阻塞量化、Pin Memory 旁路线程与 CUDA 独立流重叠编排、`IterableDataset` 分片收尾与源码索引 | 已完成 |
| [语音训练数据负载均衡优化方案](./training/data_load_balancing/语音训练数据负载均衡优化方案.md) | 音文双维长度异构下的 Encoder/Decoder Padding 与 DP 慢卡成因、双键排序（`audio_len ↑, token_len ↑`）机制、全量分组 Shuffle 与最终落地的 **GBS 内双键排序**（单步梯度等价、Loss/GradNorm 稳定、兼顾随机性与性能）及分布式 `BatchSampler` 参考实现 | 已完成 |
| [MoE 与专家并行（EP）：架构原理、十一步执行全流程与系统优化](./training/moe_ep/MoE与专家并行EP原理与优化.md) | 稀疏激活与动态 Top-K 路由、负载均衡损失、671B 显存约束与 AlltoAll 原语、固定算例（`T=5/E=8/K=2/EP=4`）十一步算子推演（Permute/Grouped GEMM/Unpermute），以及 MegaMoE（`hyper-multicore`）RATR 专家优先通信、专家级事件依赖与 compact 四专家通算重叠流水 | 已完成 |

### 3. 推理 (`inference/`)

*持续更新中（KV Cache 管理、Continuous Batching、量化部署与投机解码等）。*

### 4. 算子与内核 (`operators/`)

| 文档 | 核心主题 | 状态 |
| --- | --- | --- |
| [MegaKDA（910C / Arch22）接入 `flashserve` 算子库与 `hyper-multicore` 详细实施计划](./operators/kda/megakda_flashserve_integration_plan.md) | 910C (`arch22`) KDA 前反向与 CP 全链路复用 `flashserve v26.11.0-release`、`TASK_AICORE_MIX` 1:2 物理绑定与硬件 Flag 隔离、Head-Group 三轨重叠编排、收益量化评估与 5 阶段实施计划 | 已完成 |
| [MegaKDA（Ascend 950DT / Arch35）融合架构与工程设计文档](./operators/kda/megakda_950dt_design.md) | Ascend 950DT (`arch35`) 方案 A/B/C 选型与 `FlashKDA` 兼容性剖析、MXFP8 切片流水 + `secondary` 窗口填 `dW` + 零 `Transpose` + SHMEM CP 异步掩盖架构、`flashserve v26.11.0-release` `arch35` 精准 Patch 清单与 M0~M4 计划 | 已完成 |

# PyTorch DataLoader 数据读取全链路解析：从磁盘字节到 GPU 显存的异步流水线

> 本文基于 PyTorch 主分支源码（`torch/utils/data/`、`torch/multiprocessing/reductions.py`）与 Megatron-LM 采样器实现（`megatron/training/datasets/data_samplers.py`）逐文件核验整理，系统剖析单个样本从磁盘字节到训练循环可用显存张量的完整链路，以及框架在进程、队列、共享内存、锁页内存与计算流五个层面的工程设计。
>
> 关键词：`异步预取` · `在途任务数上限` · `共享内存零拷贝` · `pin memory` · `主进程 / worker 解耦` · `H2D 与计算重叠` · `队头阻塞` · `in_order` · `IterableDataset 分片`

---

## 目录

- [一、全链路总览：三个阶段与系统设计目标](#一全链路总览三个阶段与系统设计目标)
- [二、索引分发层：Sampler → BatchSampler → Round-Robin](#二索引分发层sampler--batchsampler--round-robin)
- [三、Worker 子进程：解耦实现、共享内存与生命周期](#三worker-子进程解耦实现共享内存与生命周期)
- [四、异步机制原理：预取、在途任务模型与吞吐边界](#四异步机制原理预取在途任务模型与吞吐边界)
- [五、Pin Memory 与流级编排：锁页内存、旁路线程与 H2D 重叠](#五pin-memory-与流级编排锁页内存旁路线程与-h2d-重叠)
- [六、IterableDataset 多进程分片与收尾协议](#六iterabledataset-多进程分片与收尾协议)
- [七、完整 Epoch 推演与大规模训练工程指南](#七完整-epoch-推演与大规模训练工程指南)
- [八、PyTorch DataLoader 源码导览与关键行号索引](#八pytorch-dataloader-源码导览与关键行号索引)

### 配图索引

| 图 | 位置 | 内容 |
| --- | --- | --- |
| 图 1 | §1 | DataLoader 全链路架构（三阶段、进程边界） |
| 图 2 | §1.2 | 数据形态的五个阶段 |
| 图 3 | §1.3 | `num_workers == 0` 同步串行与 `num_workers > 0` 异步流水线对比 |
| 图 4 | §1.4、§5.5 | H2D 与计算重叠：三条时间线、流级编排与吞吐条件 |
| 图 5 | §2.1 | Megatron 的 `batch_sampler`：`data_sharding=True` 下的 DP 桶切分机制 |
| 图 6 | §2.2 | Sampler → Round-Robin → 重排缓冲的完整拓扑 |
| 图 7 | §3.1–3.2 | Worker 启动四要点与主循环五步 |
| 图 8 | §3.3 | `collate_fn` 调用点与 `default_collate` 类型分派 |
| 图 9 | §3.4–3.5 | 共享内存句柄传输与完整 pickle 对比；进程重建与复用 |
| 图 10 | §4 | 预取模型：三个状态量、在途任务数曲线与 `_task_info` 两态机 |
| 图 11 | §4.6 | 掩盖失效的四种典型症状、根因与处置 |
| 图 12 | §5 | Pin Memory 的两条 DMA 路径与主进程旁路线程 |
| 图 13 | §7.1 | 4 Worker × 20 Batch 完整 Epoch 时间线（预热、乱序重排与队头阻塞） |
| 图 14 | §7.2 | 多进程数据加载六类常见误用与工程处置 |
| 图 15 | §8 | `torch/utils/data/` 源码分层地图 |

---

## 一、全链路总览：三个阶段与系统设计目标

PyTorch 的数据供给架构是一条**生产者—消费者流水线**。主进程（训练侧）作为唯一消费者，`num_workers` 个子进程作为并行生产者，两者通过队列解耦。整条链路划分为三个阶段：

![PyTorch DataLoader 数据读取全链路（以音频训练为例：磁盘 → Worker 并行生产 → 汇聚重排 → H2D → 训练）](./assets/dataloader-pipeline.png)

*图 1：DataLoader 全链路架构（以音频训练为例；阶段②中的“读取→解码→特征提取→collate”在文本/图像场景下分别对应“二进制切片/mmap→tokenize→packing/pad”或“图像解码→数据增强→resize”）。图中虚线表示进程边界。*

### 1.1 三阶段职责划分

| 阶段 | 执行体 | 核心职责 | 阶段产物 |
| --- | --- | --- | --- |
| ① 索引分发 | 主进程 | Sampler 决定访问顺序 → BatchSampler 切分批索引 → Round-Robin 投递到各 worker 专属队列 | `index_queue[w]` 中的 `(send_idx, [i, j, k, ...])` |
| ② 并行生产 | Worker 子进程 | `__getitem__` / `__getitems__` 读取样本 → 解码与预处理 → `collate_fn` 组装 batch | `(send_idx, batch_tensor)` 投入共享结果队列 |
| ③ 汇聚交付 | 主进程 | 乱序重排 → 可选旁路线程 pin memory → H2D 拷贝 → 训练循环消费 | 设备显存上的 batch 张量 |

### 1.2 数据形态的五个阶段

![数据形态的五个阶段：磁盘字节流 → CPU 样本对象 → CPU 张量 batch → 锁页内存 → 显存张量](./assets/fig02-data-form-evolution.png)

*图 2：数据形态演进的五个阶段。依次为磁盘字节流（索引仅存路径与 key）、CPU 样本对象（在 `__getitem__` 阶段真正读出字节并解码）、CPU 张量 batch（经 collate 叠加批维）、锁页内存（page-locked，支持 DMA 直传）与显存张量（供训练计算消费）。*

该链路遵循一条核心设计原则：**`Dataset` 对象仅持有轻量级句柄或元数据，不预加载数据本体**。例如在音频训练中，索引文件通常为 `jsonl`，每行仅记录 `zarr.zip` 路径与样本 key；在大语言模型预训练中（如 Megatron `IndexedDataset`），主进程仅加载 `.idx` 偏移索引并通过只读 `mmap` 映射 `.bin` 数据文件。样本字节延迟至 worker 执行 `__getitem__` 时按需读取，这使得包含数百万条样本的 `Dataset` 对象能够以极低的内存与序列化成本跨进程分发至各 worker。

### 1.3 迭代器分发：`num_workers == 0` 与 `num_workers > 0`

DataLoader 的入口分发由 `__iter__` 与 `_get_iterator` 两层协作完成（`torch/utils/data/dataloader.py:436-441, 495-509`）：

```python
# torch/utils/data/dataloader.py:436-441
def _get_iterator(self) -> _BaseDataLoaderIter:
    if self.num_workers == 0:
        return _SingleProcessDataLoaderIter(self)
    else:
        self.check_worker_number_rationality()
        return _MultiProcessingDataLoaderIter(self)

# torch/utils/data/dataloader.py:495-509
def __iter__(self) -> _BaseDataLoaderIter:
    if self.persistent_workers and self.num_workers > 0:
        if self._iterator is None:
            self._iterator = self._get_iterator()
        else:
            self._iterator._reset(self)   # 复用既有 worker 进程，仅重置采样与预取状态
        return self._iterator
    else:
        return self._get_iterator()
```

两者的本质区别在于**是否存在独立的异步流水线**，同时 `__iter__` 承载了 `persistent_workers=True` 时的迭代器复用逻辑：

![同一处分叉出的两条路径：同步串行与异步流水线](./assets/fig03-single-vs-multi.png)

*图 3：单进程同步路径与多进程异步流水线的逐项对照。左侧 `num_workers == 0` 不存在任务队列、预取窗口与旁路 pin 线程，数据读取与 GPU 计算严格串行；右侧 `num_workers > 0` 为每个 worker 建立专属输入队列并启用预取与旁路 pin 线程，使数据生产与 GPU 计算在时间轴上重叠。*

仅当 `num_workers > 0` 时，数据供给才从训练循环的串行前序步骤转变为并发执行的异步流水线。

### 1.4 三条时间线与掩盖目标

单个训练 step 涉及三条可并行的执行时间线：

![H2D 与计算重叠：三条时间线、流级编排与吞吐条件](./assets/fig11-overlap.png)

*图 4：数据供给与 GPU 计算的重叠性能模型。上栏展示 worker CPU 生产、主进程汇聚交付与 GPU 执行三条时间线；中栏对比默认同流串行与独立拷贝流并行两种 H2D 编排；下栏给出稳态掩盖的吞吐不等式 $W/T_w \ge 1/T_{step}$。*

“掩盖”（overlap）的目标是**使两条 CPU 时间线及 H2D 搬运与 GPU 计算时间线充分重叠**：只要下一批数据在计算流需要之前就位，数据供给延迟便不进入关键路径，单步耗时完全由计算决定。后文 §2–§3 剖析生产端并行化，§4 量化吞吐条件与缓冲深度，§5 阐述锁页内存与流级异步编排。

---

## 二、索引分发层：Sampler → BatchSampler → Round-Robin

### 2.1 顺序与批切分的职责分离

`DataLoader.__init__` 在构造期完成两层组装：`sampler` 决定样本访问顺序，`batch_sampler` 在其上按批切分索引（`dataloader.py:400-415`）。迭代期间由 `_auto_collation`（`batch_sampler is not None`）与 `_index_sampler` 两个属性统一决定每次拉取批索引还是单样本索引（`dataloader.py:511-525`）。当用户提供 `batch_size` 且未提供自定义 `batch_sampler` 时，`DataLoader` 自动构造 `BatchSampler(sampler, batch_size, drop_last)`。

`BatchSampler.__iter__`（`torch/utils/data/sampler.py:335-345`）严格按需惰性切批：
- `drop_last=True`：将同一个 `sampler_iter` 引用复制 `batch_size` 份并传给 `zip(*args, strict=False)`，天然丢弃不足一批的尾部样本；
- `drop_last=False`：循环调用 `itertools.islice(sampler_iter, self.batch_size)`，直至迭代器耗尽。

两个需要区分的工程细节：
- **`shuffle=True` 的随机性机制**：`RandomSampler` 实例在 `DataLoader.__init__` 中只创建一次；每个 epoch 开始时，`_BaseDataLoaderIter._reset()` 重新调用 `iter(self._index_sampler)` 触发 `RandomSampler.__iter__()`（`sampler.py:161-183`），由 `torch.randperm(n, generator=generator)` 生成新的随机排列。`prefetch_factor` 仅控制提前派发深度，不改变采样顺序。
- **惰性消费与预取窗口的边界**：`_next_index()` 每次仅从 `self._sampler_iter` 拉取一个批次（`dataloader.py:717-718`），不会在 epoch 开头物化全量批次列表。需注意在 `num_workers > 0` 模式下，由于预取机制会提前派发最多 $D = P \times W$（即 `prefetch_factor × num_workers`）个在途批次，若训练循环中途 `break`，最多会产生不超过 $D$ 个批次的额外索引消费与后台读取。

#### 分布式训练实践：Megatron 的合并式 `batch_sampler`

标准 `Sampler → BatchSampler` 分层隐含了一个前提：切批过程无需感知进程拓扑。在数据并行（DP）训练中，每个 global micro-batch 步由 $mbs \times dp$ 个样本构成，DP rank $r$ 仅需消费属于自身的那 $mbs$ 个样本。Megatron-LM 因此将顺序决定与 DP 分片合并为单一的 `batch_sampler` 传入 `DataLoader`（`megatron/training/datasets/data_samplers.py:45-146`）：
- `dataloader_type='single'` 使用顺序采样器 `MegatronPretrainingSampler`（`data_samplers.py:148`），每个 rank 按连续切片 `[r * mbs, (r+1) * mbs)` 取样；
- `dataloader_type='cyclic'` 使用随机采样器 `MegatronPretrainingRandomSampler`（`data_samplers.py:311`），直接以 `batch_sampler` 身份每次 `yield` 本 rank 的 $mbs$ 个索引。

`MegatronPretrainingRandomSampler.__iter__`（`data_samplers.py:354-397`）同时解决了对齐、无通信同步洗牌与断点续训三项需求：
1. **尾部截断对齐**：剔除 `last_batch_size = total_samples % (mbs * dp)`，得到 `active_total_samples`，确保每轮 epoch 步数跨所有 DP rank 严格一致；
2. **零通信确定性洗牌**：通过 `torch.Generator().manual_seed(self.epoch)` 播种——种子仅依赖 `epoch` 而不含 `rank` 偏移，各 rank 无需任何通信广播即可获得完全一致的随机排列；
3. **精确断点续训**：根据已消费样本数反推 `epoch = consumed_samples // active_total_samples` 与 `current_epoch_samples = consumed_samples % active_total_samples`，跳过前缀偏移直接恢复迭代；
4. **两种分片策略**：
   - `data_sharding=True`（默认）：将有效样本按 DP 划分为 $dp$ 个连续桶，每桶大小 `bucket_size = (total // (mbs * dp)) * mbs`，rank $r$ 仅在其专属桶 `[r * bucket_size, (r+1) * bucket_size)` 内按同一 `randperm(bucket_size)` 洗牌读取，显著提升磁盘/页缓存局部性；
   - `data_sharding=False`：对 `full_bucket_size` 执行全局 `randperm`，各 rank 按步长切片 `idx_range_active[rank :: dp]` 交错取样，换取单 epoch 内的全局混合度。

此外，`build_pretraining_data_loader`（`data_samplers.py:135-146`）还显式构建独立的 `loader_generator` 传入 `DataLoader(generator=loader_generator)`，避免 `_BaseDataLoaderIter.__init__` 从全局默认 CPU RNG 抽取 `_base_seed` 而破坏检查点恢复后的随机数状态一致性。

![Megatron 的 batch_sampler：data_sharding=True 下的 DP 桶切分机制](./assets/fig04-megatron-sampler.png)

*图 5：`data_sharding=True` 模式下 `MegatronPretrainingRandomSampler` 的索引切分示意（算例取 $total=24, dp=4, mbs=2$）。数据集先切分为 4 个连续桶，桶内共享同一 `randperm(6)` 排列，随后每 2 个索引组装为一个 micro-batch 交付给对应 DP rank。*

### 2.2 Round-Robin 投递与单向扇出/扇入拓扑

任务分发层的解耦机制是**消除 worker 之间的任务抢占锁竞争**。`_MultiProcessingDataLoaderIter.__init__` 为每个 worker 创建独立的 `index_queue`（`dataloader.py:1178-1185`）：

```python
for i in range(self._num_workers):
    index_queue = multiprocessing_context.Queue()
    index_queue.cancel_join_thread()   # 防止主进程退出时阻塞于队列后台发送线程 join
    ...
```

任务派发位于 `_try_put_index`（`dataloader.py:1571-1601`）：

```python
max_tasks = self._prefetch_factor * self._num_workers
if self._tasks_outstanding >= max_tasks:
    raise AssertionError("Number of outstanding tasks exceeded maximum allowed tasks")
index = self._next_index()  # StopIteration 时直接返回，进入收尾阶段

for _ in range(self._num_workers):
    worker_queue_idx = next(self._worker_queue_idx_cycle)
    if self._workers_status[worker_queue_idx]:
        if self._in_order:
            break
        elif self._workers_num_tasks[worker_queue_idx] < max_tasks // sum(self._workers_status):
            break           # in_order=False 时跳过已满载的慢 worker，按余量派发
else:
    return

self._index_queues[worker_queue_idx].put((self._send_idx, index))
self._task_info[self._send_idx] = (worker_queue_idx,)
self._workers_num_tasks[worker_queue_idx] += 1
self._tasks_outstanding += 1
self._send_idx += 1
```

源码核验需明确两个关键语义：
1. **`_workers_status[w]` 的准确含义**：该标志位表示 worker `w` 在**当前 epoch 内是否仍可接收任务**（`dataloader.py:1285-1292`）。对 Map-style 数据集它通常保持为 `True`（仅当某 worker 异常退出被 `_try_get_data` 标记为不可用时才置 `False`）；对 `IterableDataset`，某 worker 耗尽其流式分片后会置为 `False`，避免主进程继续向其派发无效任务。
2. **单向扇出 + 单向扇入拓扑**：
   - 下行方向：一 worker 一队列，主进程作为唯一生产者按 `itertools.cycle(range(num_workers))` 轮询投递，worker 之间对输入队列零锁竞争；
   - 上行方向：所有 worker 共同写入同一条 `worker_result_queue`，主进程作为唯一消费者读取。由于多进程并行耗时不同且 `mp.Queue` 不保证跨生产者顺序，到达顺序与派发顺序解耦，需借助 `_task_info` 在消费侧重排（见 §4.3）。

![索引分发与环形投递拓扑：下行扇出与上行扇入](./assets/fig05-roundrobin.png)

*图 6：从 Sampler 到 `_task_info` 的完整拓扑。左侧为主进程索引派发链路，中间为 4 条独立 `index_queue` 与 4 个并行 worker，右侧为汇聚的 `worker_result_queue` 与主进程重排缓冲。队列 $w$ 接收批次 $B_w, B_{w+4}, \dots$，周期等于 `num_workers`。*

---

## 三、Worker 子进程：解耦实现、共享内存与生命周期

### 3.1 启动时机与四项实现细节

Worker 子进程并非在 `DataLoader(...)` 构造时创建，而是在**首次迭代触发 `_MultiProcessingDataLoaderIter.__init__`** 时启动（`dataloader.py:1178-1231`）：

```python
dataset_holder = [self._dataset]
w = multiprocessing_context.Process(
    target=_utils.worker._worker_loop,
    args=(self._dataset_kind, dataset_holder, index_queue, self._worker_result_queue,
          self._workers_done_event, self._auto_collation, self._collate_fn, self._drop_last,
          self._base_seed, self._worker_init_fn, i, self._num_workers,
          self._persistent_workers, self._shared_seed),
)
w.daemon = True
w.start()
self._index_queues.append(index_queue)
self._workers.append(w)
```

四项关键实现细节：
1. **`daemon = True` 与孤儿进程防护**：设置为守护进程后，主进程在正常退出或抛出未捕获异常时，Python `multiprocessing._exit_function` 会以 `SIGTERM` 终止子进程而非无限期阻塞 `join`。若主进程遭遇 `SIGKILL` 强制终止，守护进程自动清理不会执行，此时由 worker 内部的 `ManagerWatchdog` 兜底退出（见 §3.2）。
2. **启动上下文与平台差异**：`multiprocessing_context` 默认使用 `torch.multiprocessing`（`dataloader.py:1154-1157`）。Linux 传统默认为 `fork`，macOS 与 Windows 默认为 `spawn`；针对 **Python 3.14+ 将非 macOS POSIX 默认启动方式改为 `forkserver`** 所带来的可序列化约束，源码在 `w.start()` 外捕获 `(TypeError, AttributeError, PicklingError)` 并给出切换 `'fork'` 或修复 pickling 的告警提示（`dataloader.py:1214-1228`）。
3. **`dataset_holder = [self._dataset]` 引用释放**：数据集通过单元素列表传入 worker，`_worker_loop` 入口立即执行 `dataset = dataset_holder.pop()`（`worker.py:262`）。该设计的目的是让 **worker 进程内的 `Process` 对象（`self._args`）不再持久持有 `dataset` 引用**（`dataloader.py:1185`），避免 worker 后续对 `dataset` 重新绑定（如 `IterDataPipe` 的 `apply_random_seed`）或释放资源时被 `Process._args` 阻碍回收。
4. **先启动后注册**：仅在 `w.start()` 成功后才将进程句柄加入 `self._workers`（`dataloader.py:1229-1230`），防止启动阶段异常后 `__del__` 对未启动进程调用 `join()` 触发 `AssertionError: can only join a started process`。

### 3.2 `_worker_loop`：子进程主循环与隔离机制

Worker 主循环（`torch/utils/data/_utils/worker.py:244-402`）分为五个阶段：

```python
# 1) 信号与线程环境隔离
dataset = dataset_holder.pop()
signal_handling._set_worker_signal_handlers()   # 注册 C 级 SIGSEGV/SIGBUS/SIGFPE/SIGTERM 诊断处理
torch.multiprocessing._set_thread_name("pt_data_worker")
torch.set_num_threads(1)                        # 限制 PyTorch 内部算子线程池为单线程

# 2) 随机数隔离（全局 base_seed + worker_id 派生）
seed = base_seed + worker_id
random.seed(seed)
torch.manual_seed(seed)
if HAS_NUMPY:
    np.random.seed(_generate_state(base_seed, worker_id))  # SeedSequence 混合为 4×uint32

# 3) 暴露 WorkerInfo 上下文并执行用户 worker_init_fn
_worker_info = WorkerInfo(id=worker_id, num_workers=num_workers, seed=seed, dataset=dataset)
if init_fn is not None:
    init_fn(worker_id)

# 4) 构建 fetcher（__getitem__ 与 collate_fn 的实际执行者）
fetcher = _DatasetKind.create_fetcher(dataset_kind, dataset, auto_collation, collate_fn, drop_last)

# 5) 监控主进程存活的主循环
watchdog = ManagerWatchdog()
while watchdog.is_alive():
    r = index_queue.get(timeout=MP_STATUS_CHECK_INTERVAL)   # 5.0 s 超时轮询
    ...
    idx, index = r
    data = fetcher.fetch(index)          # 磁盘 IO + 解码预处理 + collate 均在此处执行
    data_queue.put((idx, data))
    del data, idx, index, r              # 及时释放引用，降低共享内存与物理内存驻留
```

各隔离机制的工程作用与源码边界：

| 隔离项 | 工程作用 | 源码细节与工程约束 |
| --- | --- | --- |
| 独立子进程 | 绕过 Python GIL，并行化解码、tokenize、STFT/Mel、图像增强等 CPU 密集任务 | `fork` 模式下 worker 不可初始化 CUDA；Megatron 的 `_worker_init_fn` 甚至主动关闭继承的 `/dev/nvidia*` 文件描述符（`data_samplers.py:27-34`） |
| `torch.set_num_threads(1)` | 避免 `num_workers × PyTorch 线程池` 引发 CPU 线程超额订阅 | **仅约束 PyTorch 内部线程池**（`dataloader.py:573-577`），不限制 NumPy/OpenBLAS/MKL/OpenCV/FFmpeg 等第三方库，需通过环境变量或 `worker_init_fn` 显式限制 |
| `base_seed` 与 `_generate_state` | 保证各 worker 随机增强互不重复且可复现 | `base_seed` 在 `_BaseDataLoaderIter.__init__` 生成一次（`dataloader.py:693-697`）；NumPy 采用类 `SeedSequence` 的 `_generate_state`（`worker.py:192-241`）将 64 位种子混洗为 4 个 `uint32`，既规避 32 位越界又避免与 Python `random`（同为 MT19937）发生状态碰撞；注意 `persistent_workers=True` 跨 epoch 时不会重设 worker 随机种子，而是延续上一轮 RNG 状态 |
| `ManagerWatchdog` | 主进程被 `SIGKILL` 异常终止时，worker 自行退出避免成为孤儿进程 | Unix 通过轮询 `os.getppid() != self.manager_pid` 检测（`worker.py:64-72`）；Windows 通过 `OpenProcess` + `WaitForSingleObject` 监控父进程句柄（`worker.py:32-60`） |
| 双向信号处理 | 快速暴露子进程致命崩溃并防止主进程永久挂起 | Worker 侧 `_set_worker_signal_handlers` 捕获 `SIGSEGV/SIGBUS/SIGFPE/SIGTERM` 向 stderr 输出诊断信息后恢复默认处理；**主进程侧** `_set_worker_pids` + `_set_SIGCHLD_handler`（`signal_handling.py:54-80`）在收到 `SIGCHLD` 时立即调用 C 级 `_error_if_any_worker_fails()`（内部 `waitid(..., WNOHANG)`）向主进程抛错 |
| `ExceptionWrapper` | 将子进程内的 Python 异常连同原始调用栈跨进程回传至主进程 | 在 `_process_data` 中调用 `data.reraise()`（`dataloader.py:1603-1608`）；初始化阶段的异常会暂存至 `init_exception` 并在收到首个任务时回传（`worker.py:315-318, 370-372`） |

![worker 子进程：启动四要点与主循环五步](./assets/fig06-worker-loop.png)

*图 7：Worker 子进程启动四要点与 `_worker_loop` 主循环五步流程。磁盘读取、样本预处理与批组装全部汇聚于步骤⑤的 `fetcher.fetch(index)`。*

### 3.3 `__getitem__` 与 `collate_fn`：实际调用点与默认组装行为

`_utils/fetch.py` 定义抽象基类 `_BaseDatasetFetcher` 及其两个具体实现类：`_MapDatasetFetcher`（`fetch.py:48-57`）与 `_IterableDatasetFetcher`（`fetch.py:21-45`）。Map-style 数据集的抓取逻辑如下：

```python
class _MapDatasetFetcher(_BaseDatasetFetcher):
    def fetch(self, possibly_batched_index):
        if self.auto_collation:
            if hasattr(self.dataset, "__getitems__") and self.dataset.__getitems__:
                data = self.dataset.__getitems__(possibly_batched_index)   # 批量读取协议
            else:
                data = [self.dataset[idx] for idx in possibly_batched_index]
        else:
            data = self.dataset[possibly_batched_index]
        return self.collate_fn(data)
```

数据读取、样本变换与批组装完全发生在 worker 子进程的 `fetcher.fetch()` 内部，不占用主进程训练循环时间。对于数据库、对象存储或压缩包索引等高随机读延迟介质，在 `Dataset` 上实现 `__getitems__(self, indices)` 批量接口可将多次单样本请求合并为一次批量读取。

未指定自定义 `collate_fn` 时（`dataloader.py:418-423`）：
- 自动批处理模式（`_auto_collation == True`）默认使用 `default_collate`（`_utils/collate.py:340-401`），基于 `default_collate_fn_map` 执行类型分派并递归堆叠；
- 禁用自动批处理模式（`batch_size=None` 且 `batch_sampler=None`）默认使用 `default_convert`（`_utils/collate.py:23-108`），仅将 NumPy 数组递归转换为 `torch.Tensor` 而不新增批维。

`default_collate` 的类型分派约定及两个易忽略细节：
- `torch.Tensor` 走 `collate_tensor_fn`，`np.ndarray` 先 `torch.as_tensor` 再递归走张量堆叠；`float` 转为 `torch.float64`，`int` 转为 `torch.int64`；`str`/`bytes` 原样返回列表；`Mapping` 按 key 递归；`NamedTuple` 保留具名元组类型；
- **普通 `tuple` 返回 `list`**：出于向后兼容，`collate.py:213-217` 对非 `NamedTuple` 的普通 `tuple` 按位置 `zip(*batch)` 转置递归后返回 `list`（例如 `[(x0, y0), (x1, y1)]` 输出 `[x_batch, y_batch]`）；
- **扩展方式**：对自定义数据结构，可通过 `default_collate_fn_map.update({CustomType: custom_fn})` 注册处理器，或通过 `collate(batch, collate_fn_map=custom_map)` 定制，无需重写整套递归逻辑。

![collate_fn 的调用点与 default_collate 的类型分派](./assets/fig07-collate-dispatch.png)

*图 8：`fetcher.fetch()` 的分支路径与 `default_collate` 的递归类型分派表。底部以音频样本 `(audio_features, label)` 为例展示批维的生成过程（注：普通 `tuple` 经 `default_collate` 转置递归后外层容器转为 `list`，`NamedTuple` 则保持原类型）。*

### 3.4 跨进程传输：共享内存、零拷贝边界与 Linux FD 上限

CPU 张量经 `multiprocessing.Queue` 跨进程传输时，PyTorch 在 `torch/multiprocessing/reductions.py` 中向 `ForkingPickler` 注册了自定义归约函数 `reduce_tensor` 与 `reduce_storage`（`reductions.py:602-657`），通过共享内存句柄而非字节流 pickle 传递底层存储。但**“是否真正零拷贝”取决于张量进入队列前是否已处于共享内存**：

1. **`default_collate` 的预分配优化（真正避免额外拷贝）**：在 `_utils/collate.py:269-275` 中，`collate_tensor_fn` 检测到运行于 worker 子进程（`get_worker_info() is not None`）时，会直接分配共享内存存储并作为 `torch.stack` 的目标缓冲区 `out`：
   ```python
   if torch.utils.data.get_worker_info() is not None:
       numel = sum(x.numel() for x in batch)
       storage = elem._typed_storage()._new_shared(numel, device=elem.device)
       out = elem.new(storage).resize_(len(batch), *list(elem.size()))
   return torch.stack(batch, 0, out=out)
   ```
   因此，样本堆叠的结果直接落入共享内存，后续 `data_queue.put()` 仅传递句柄与元数据，**不再产生堆内存到共享内存的二次拷贝**。
2. **自定义 `collate_fn` 或 `batch_size=None` 返回普通 CPU 张量（存在一次向共享内存的搬运）**：若自定义 `collate_fn`（如变长序列 padding）在普通私有堆上创建了 batch 张量（未调用 `.share_memory_()` 或 `_new_shared`），`reduce_storage` 调用 `_share_fd_cpu_()` / `_share_filename_cpu_()` 时，底层仍须分配共享内存块并将张量数据拷贝一份进入 `/dev/shm`，随后传递句柄，接收方 `mmap` 同一物理页（峰值内存短时可达 2×，直至原私有缓冲释放）。
3. **非张量 Python 对象（退化为完整 pickle）**：大型 Python 字典、嵌套列表或自定义对象无法走共享内存归约路径，会退化为完整的 pickle 序列化与管道字节流拷贝，迅速成为主进程反序列化瓶颈。

**两种共享策略与系统级限制（`reductions.py:549-628`、`dataloader.py:1351-1404`）**：

| 共享策略 | 底层机制 | 适用平台与默认行为 | 典型工程限制 |
| --- | --- | --- | --- |
| `file_descriptor` | 在 `/dev/shm` 创建共享内存文件后立即 `unlink`，通过 `AF_UNIX` socket（`SCM_RIGHTS` / `DupFd`）传递文件描述符 | Linux 默认（macOS 不支持，`reductions.py:551-553`） | 在途张量数较多时易触及进程打开文件数上限 `ulimit -n`，触发 `RuntimeError: Too many open files` 或 `received 0 items of ancdata`（`dataloader.py:1363-1374`） |
| `file_system` | 使用 `/dev/shm/torch_*` 命名文件 + `torch_shm_manager` 进程维护引用计数 | macOS 默认；Linux 可通过 `torch.multiprocessing.set_sharing_strategy('file_system')` 切换 | 不消耗文件描述符，但若进程被 `SIGKILL` 异常强杀，可能在 `/dev/shm` 残留未回收文件 |

在容器化训练环境中，Docker 默认 `/dev/shm` 大小常仅为 `64 MB`；一旦 worker 在共享内存中分配的总 batch 体积超出上限，将直接触发 `SIGBUS`（Bus error）导致 worker 崩溃，部署时必须按 `num_workers × prefetch_factor × 单 batch 字节数` 的数倍余量挂载足够大的 `/dev/shm`（例如 `--shm-size=64g` 或宿主共享内存）。

### 3.5 进程生命周期：`persistent_workers` 与有序关闭协议

在默认配置（`persistent_workers=False`）下，每个 epoch 耗尽或迭代器被回收时都会调用 `_shutdown_workers()`（`dataloader.py:1646-1720`）。为避免队列损坏或退出挂起，源码严格按**先停旁路线程、再停 worker 进程**的顺序执行关闭：

1. **终止 `pin_memory_thread`（若启用）**：置位 `_pin_memory_thread_done_event` → 向 `_worker_result_queue` 投入 `(None, None)` 唤醒阻塞中的线程 → `join()` → 对 `_worker_result_queue` 执行 `cancel_join_thread()` 与 `close()`；
2. **优雅终止 worker**：置位 `_workers_done_event` → 向每个 worker 的 `index_queue` 投入 `None`（worker 收到后退出主循环并在 `done_event.is_set()` 分支对 `data_queue` 执行 `cancel_join_thread()` + `close()`）→ 主进程逐个 `w.join(timeout=5.0)` → 对各 `index_queue` 执行 `cancel_join_thread()` 与 `close()`；
3. **强制兜底回收**：移除 C 侧注册的 worker PID 列表后，调用 `_terminate_then_kill(self._workers, 5.0)`（`dataloader.py:794-821`），对仍存活的 worker 先统一发 `SIGTERM` 并在共享 5 s 超时内等待，若仍未退出再统一发 `SIGKILL`。

开启 `persistent_workers=True` 后，epoch 切换不再销毁进程，而是在 `DataLoader.__iter__()` 中复用 `self._iterator` 并调用 `_reset()`，通过 `_ResumeIteration` 完成双向握手（`dataloader.py:1300-1312`、`worker.py:338-354`）：

```python
# 主进程（_MultiProcessingDataLoaderIter._reset）
for idx in range(self._num_workers):
    self._index_queues[idx].put(_utils.worker._ResumeIteration(self._shared_seed))
resume_iteration_cnt = self._num_workers
while resume_iteration_cnt > 0:
    return_idx, return_data = self._get_data()  # 顺带排空上一 epoch 未消费完的残留 batch
    if isinstance(return_idx, _utils.worker._ResumeIteration):
        resume_iteration_cnt -= 1

# worker（_worker_loop）
if isinstance(r, _ResumeIteration):
    data_queue.put((r, None))                   # 回送确认信号
    iteration_end = False
    fetcher = _DatasetKind.create_fetcher(dataset_kind, dataset, auto_collation, collate_fn, drop_last)
    continue
```

需特别注意两点工程细节：
- **`worker_init_fn` 仅在进程启动时执行一次**：`_ResumeIteration` 仅重建 `fetcher`（对 `IterableDataset` 会重新调用 `iter(dataset)`），**不会**再次调用 `worker_init_fn`，也不会重置 worker 的 Python/NumPy/Torch 随机数种子；
- **`atexit` 有序关闭保障**：当 `persistent_workers=True` 且 `pin_memory=True` 时，迭代器通过 `WeakSet` 注册 `_clean_up_persistent_workers_atexit`（`dataloader.py:1261-1262, 1722-1741`）。由于 Python `atexit` 按后进先出（LIFO）顺序执行，该钩子在 `_utils._set_python_exit_flag` 与 `multiprocessing` 底层资源释放之前运行，确保 `pin_memory_thread` 先于守护 worker 退出，防止退出阶段读到损坏队列数据。

![跨进程传输与进程生命周期：共享内存句柄与完整 pickle 对比；重建与复用](./assets/fig08-shm-lifecycle.png)

*图 9：跨进程数据传输与进程生命周期对照。上排对比 CPU 张量共享内存句柄传输与普通 Python 对象完整 pickle 拷贝；下排对比默认每 epoch 销毁重建与 `persistent_workers=True` 的 `_ResumeIteration` 常驻复用。*

---

## 四、异步机制原理：预取、在途任务模型与吞吐边界

DataLoader 多进程异步的核心是通过队列将“生产”与“消费”在时间上错位，并借助三个状态计数器与一张任务记账表精确追踪所有未交付批次（`dataloader.py:1275-1284`）：

| 状态量 | 含义 |
| --- | --- |
| `_send_idx` | 下一个待派发的任务序号（单调递增，等于本 epoch 已派发任务总数） |
| `_rcvd_idx` | 下一个期望**按顺序**交付给训练循环的任务序号 |
| `_tasks_outstanding` | 已派发但尚未经 `_get_data()` 取回主进程的任务数 |
| `_task_info` | 映射 `task_idx -> (worker_id,)`（在途未取回）或 `(worker_id, data)`（已取回主进程但因乱序暂存待交付） |

恒等关系：`self._tasks_outstanding == sum(1 for v in self._task_info.values() if len(v) == 1)`。

![预取模型：三个状态量、在途任务数曲线与 _task_info 两态机](./assets/fig09-watermark.png)

*图 10：预取机制的核心状态机。左栏列出三个计数器与预取窗口深度 $D = P \times W$（`prefetch_factor × num_workers`）；中栏展示预热爬坡、稳态恒定与采样耗尽收尾三个阶段；右栏展示 `_task_info[idx]` 的两态转换与 `in_order` 开关对应的交付分支。*

### 4.1 预热阶段：初始化填充预取窗口

在 `_MultiProcessingDataLoaderIter._reset()` 末尾，主进程一次性派发 $D = P \times W$（`prefetch_factor × num_workers`）个任务（`dataloader.py:1314-1316`）：

```python
# prime the prefetch loop
for _ in range(self._prefetch_factor * self._num_workers):
    self._try_put_index()
```

这就是 `prefetch_factor` 的完整实现语义：它不创建额外预取线程，而是**设定未交付窗口上限 $D$ 并在迭代启动时预填充任务队列**。参数约束方面（`dataloader.py:290-298, 1149-1152`）：
- `num_workers == 0` 时禁止指定 `prefetch_factor`（必须为 `None`）；
- `num_workers > 0` 时默认 `prefetch_factor = 2`（即总窗口 $2W$），且在 `_MultiProcessingDataLoaderIter.__init__` 中强制断言 `self._prefetch_factor > 0`（因此实际有效值须为正整数 $\ge 1$）。

### 4.2 稳态阶段：消费一笔，回填一笔与真实不变式

主进程每成功向训练循环交付一个 batch，便在 `_process_data` 中立即回填一个新任务（`dataloader.py:1603-1608`）：

```python
def _process_data(self, data, worker_idx):
    self._workers_num_tasks[worker_idx] -= 1
    self._try_put_index()                      # 交付 1 批 → 补充 1 批
    if isinstance(data, ExceptionWrapper):
        data.reraise()
    return data
```

源码核验需要澄清一个常被忽略的**稳态不变式细节**：稳态下（采样器未耗尽前）**恒等于 $D$ 的是未交付总批数 `len(self._task_info)`**，满足：

$$
\underbrace{N_{\mathrm{outstanding}}}_{\text{在途未取回（len == 1）}} + \underbrace{N_{\mathrm{buffered}}}_{\text{主进程乱序暂存（len == 2）}} = D
$$

- 当所有批次按序到达（或 `in_order=False`）时，$N_{\mathrm{buffered}} = 0$，`_tasks_outstanding` 稳定维持在 $D$；
- 当 `in_order=True` 且发生乱序到达时，先到达的后续批次会在 `_next_data` 中使 `_tasks_outstanding` 递减 1 并转存入 `_task_info[idx] = (worker_id, data)`，**此时不会调用 `_process_data` 和 `_try_put_index()`**。因此，在严重队头阻塞期间，其余 $D-1$ 个批次全部完成并积压在 `_task_info` 中，`_tasks_outstanding` 会一路降至 **1**（仅剩慢批次在途），不仅主进程阻塞，**其余 $W-1$ 个空闲 worker 也会因无法获得新任务派发而一并停转**，直至慢批次到达并连续弹出缓存批次时才重新回填。

### 4.3 交付顺序：`_task_info` 重排缓冲与 `in_order=False`

`_next_data()`（`dataloader.py:1508-1569`）负责按序重排或乱序直出：

```python
if len(self._task_info[self._rcvd_idx]) == 2:      # 期望批次已暂存于重排缓冲
    worker_id, data = self._task_info.pop(self._rcvd_idx)
    self._rcvd_idx += 1
    return self._process_data(data, worker_id)

idx, data = self._get_data()                        # 否则从 _data_queue 阻塞读取
self._tasks_outstanding -= 1
...
if idx != self._rcvd_idx:
    if not self._in_order:
        worker_id = self._task_info.pop(idx)[0]     # in_order=False：完成即交付，不缓存
        return self._process_data(data, worker_id)
    self._task_info[idx] += (data,)                 # in_order=True：暂存等待前序批次
else:
    worker_id = self._task_info.pop(idx)[0]
    self._rcvd_idx += 1
    return self._process_data(data, worker_id)
```

- `in_order=True`（默认）：交付顺序与 `BatchSampler` 严格一致，保障训练确定性与可复现性，代价是可能产生队头阻塞；
- `in_order=False`（`dataloader.py:209-210, 274, 1559-1563`）：取消 FIFO 重排，完成即交付；同时在 `_try_put_index`（`dataloader.py:1585-1590`）中启用**按容量派发**——仅当 `self._workers_num_tasks[w] < max_tasks // sum(self._workers_status)` 时才向 worker `w` 投递，从而**跳过已满载的慢 worker**，避免任务在慢 worker 队列上持续积压。源码文档明确警示：`in_order=False` 会破坏可复现性，并在样本耗时与类别/长度相关的不均衡数据集上引入训练分布偏斜（`dataloader.py:239-240`）。

### 4.4 主进程唯一阻塞点与存活检测

主进程消费侧的唯一阻塞调用位于 `_try_get_data` 中的 `self._data_queue.get(timeout=timeout)`（`dataloader.py:1318-1375, 1473-1506`），依据 `loader.timeout` 分两种模式：
- **`timeout == 0`（默认）**：循环以 `MP_STATUS_CHECK_INTERVAL = 5.0` s（`_utils/__init__.py:19`）为超时执行保活轮询。每次超时均检查各 worker 是否存活（若启用 `pin_memory=True`，同步检查 `self._pin_memory_thread.is_alive()`），发现异常退出立即抛出 `RuntimeError`。在 Linux/macOS 上，由于主进程还注册了 `SIGCHLD` 处理器，worker 崩溃通常会立即被捕获而无需等待 5 s；在 Windows 上，5 s 轮询是检测 worker 崩溃的唯一机制。
- **`timeout > 0`**：仅执行一次带用户设定超时的 `_try_get_data(self._timeout)`，超时未取到批次即直接抛出 `RuntimeError: DataLoader timed out after ... seconds`。

### 4.5 稳态掩盖条件：吞吐不等式与三段瓶颈

记 $T_w$ 为单个 worker 生产一个 batch 的平均耗时（读盘 + 解码 + collate），$W$ 为 worker 进程数（`num_workers`），$P$ 为预取因子（`prefetch_factor`），$T_{\mathrm{pin}}$ 为旁路线程单批次锁页拷贝耗时，$T_{\mathrm{H2D}}$ 为 DMA 传输耗时，$T_{\mathrm{step}}$ 为训练侧单步计算时间，$D = P \times W$ 为缓冲深度。

稳态下数据供给不进入关键路径，需要同时满足**并行生产速率、串行锁页速率与搬运速率**三重约束：

$$\frac{W}{T_w} \ge \frac{1}{T_{\mathrm{step}}} \quad\Longleftrightarrow\quad T_{\mathrm{step}} \ge \frac{T_w}{W}$$

$$\text{且启用锁页内存时}\quad T_{\mathrm{pin}} \le T_{\mathrm{step}} \qquad \text{启用独立流重叠时}\quad T_{\mathrm{H2D}} \le T_{\mathrm{step}}$$

两条核心结论：
1. **缓冲深度 $D$ 不提升稳态吞吐，仅吸收短期抖动**：稳态吞吐由 $W / T_w$、$1 / T_{pin}$ 与 $1 / T_{step}$ 决定；盲目调大 `prefetch_factor` 只会线性增加 `/dev/shm` 与主机内存占用（以及打开文件描述符数），无法解决生产速率不足的根本瓶颈。
2. **单线程 `pin_memory` 同样可能构成串行瓶颈**：即使增加 `num_workers` 使 $W / T_w$ 远超 $1 / T_{step}$，主进程内始终只有**单条**单线程运行的 `pt_data_pin` 线程负责将共享内存张量拷贝至锁页内存。在超大 batch 或多模态高分辨率输入场景下，若 $T_{pin} > T_{step}$，主进程依然会阻塞于 `_data_queue.get()`。

### 4.6 掩盖失效的四种典型症状与队头阻塞量化

![掩盖失效的四种典型症状、根因与处置，以及队头阻塞量化](./assets/fig12-symptoms.png)

*图 11：数据供给掩盖失效的症状诊断路径与队头阻塞量化示意。排查顺序为先判定并行生产吞吐是否充足，再判定锁页拷贝与 H2D 搬运是否落入计算关键路径。*

关于 `in_order=True` 下的队头阻塞时长量化：设某慢批次 $k$ 耗时 $T_{slow} \gg T_w$，其余批次正常耗时 $T_w$。

**稳态情形**：当第 $k$ 批在交付第 $k-D$ 批时被派发，流水线中排在第 $k$ 批之前的待执行步骤共计 $D$ 步（正在执行的第 $k-D$ 步与队列中已派发的 $k-D+1 \dots k-1$ 共 $D-1$ 步）。设第 $k$ 批在 worker 队列中的排队等待时间为 $T_{queue}$，则主进程阻塞时长为：

$$
\Delta_{\mathrm{steady}} \approx \max\Big(0,\; T_{\mathrm{queue}} + T_{\mathrm{slow}} - D \cdot T_{\mathrm{step}}\Big)
$$

若按图 11 的稳态松弛近似（将慢批相对常规批的额外耗时记为 $T_{\mathrm{slow}} - T_w$，缓冲区其余 $D-1$ 个已就绪批次提供 $(D-1)\cdot T_{\mathrm{step}}$ 的掩盖窗口），则简化为 $\Delta \approx \max\big(0,\; T_{\mathrm{slow}} - (T_w + (D-1)\cdot T_{\mathrm{step}})\big)$。

**冷启动情形**：若慢批次出现在 epoch 初始预热窗口内的第 $k$ 个位置（$0 \le k < D$，例如图 13 中的 $B_1$），排在其前的仅有 $k$ 个批次，后续已完成的批次 $k+1 \dots D-1$ 只能暂存于 `_task_info` 而无法提前交付 GPU，此时掩盖窗口仅为 $k \cdot T_{\mathrm{step}}$。

由此可见，增大 $D$ 仅能通过扩大缓冲窗口推迟阻塞发生时刻，代价是更多已完成 batch 驻留内存；根本治理手段是**均衡单批次处理时间**（如按序列长度/分辨率分桶采样、离线预处理耗时算子），或在允许非确定性的场景下评估 `in_order=False`。

---

## 五、Pin Memory 与流级编排：锁页内存、旁路线程与 H2D 重叠

### 5.1 锁页内存与 DMA 传输机制

加速器（如 CUDA GPU）的 DMA 引擎直接操作物理内存地址，要求宿主端源内存页固定不可被操作系统换出或迁移。普通可分页（pageable）内存不满足该前提，驱动在执行 H2D 拷贝前必须先由 CPU 将数据搬运至一块临时的驱动级锁页中转缓冲，再由 DMA 引擎搬往显存。该中转拷贝对调用线程表现为**同步阻塞**，直至宿主侧中转完成 CPU 才得以返回。

![Pin Memory：两条 DMA 路径与主进程旁路线程](./assets/fig10-pin-memory.png)

*图 12：可分页内存与锁页内存的两条 DMA 路径对比（左）及主进程旁路 pin 线程架构（右）。可分页内存必须经过驱动临时锁页缓冲中转；锁页内存由 DMA 引擎直传，支持真正的异步拷贝。*

| 维度 | 可分页内存（Pageable） | 锁页内存（Page-locked / Pinned） |
| --- | --- | --- |
| DMA 路径 | 不可直传，驱动需经临时锁页缓冲中转 | DMA 引擎直接访问物理页搬运 |
| `non_blocking=True` 行为 | CPU 侧同步阻塞至中转拷贝结束，异步参数无法生效 | 走 `cudaMemcpyAsync`，提交后 CPU 立即返回 |
| 分配与释放开销 | 低，常规虚拟内存分配 | 高，调用 `cudaHostAlloc` / `cudaHostFree` 一类路径并锁定真实物理内存 |
| 内存压力 | 可被 OS 换出 | 不可换出，过量分配会压缩 OS 页缓存甚至引发主机 OOM |

因此，`pin_memory=True` 是 **`tensor.to(device, non_blocking=True)` 实现宿主侧非阻塞的先决条件**。

### 5.2 主进程旁路线程：`_pin_memory_loop`

当 `pin_memory=True` 且 `torch.accelerator.is_available()` 为真（且非 MPS 后端）时，`_MultiProcessingDataLoaderIter.__init__` 在主进程内启动一条独立的守护线程（`dataloader.py:1233-1255`）：

```python
self._pin_memory_thread_done_event = threading.Event()
self._data_queue = queue.Queue()          # 同进程线程安全队列，无跨进程序列化开销
current_device_id = torch.accelerator.current_device_index()
pin_memory_thread = threading.Thread(
    target=_utils.pin_memory._pin_memory_loop,
    args=(self._worker_result_queue, self._data_queue,
          current_device_id, self._pin_memory_thread_done_event, self._pin_memory_device),
)
pin_memory_thread.daemon = True
pin_memory_thread.start()
# 未启用 pin_memory 时直接穿透：self._data_queue = self._worker_result_queue
```

线程循环体位于 `_utils/pin_memory.py:18-52`：

```python
def _pin_memory_loop(in_queue, out_queue, device_id, done_event, device) -> None:
    torch.set_num_threads(1)                              # 线程局部设置，避免锁页拷贝抢占训练 CPU 核
    torch.multiprocessing._set_thread_name("pt_data_pin")
    torch.accelerator.set_device_index(device_id)

    def do_one_step() -> None:                            # 独立作用域确保每轮迭代后及时释放对象引用
        r = in_queue.get(timeout=MP_STATUS_CHECK_INTERVAL)
        idx, data = r
        if not done_event.is_set() and not isinstance(data, ExceptionWrapper):
            try:
                data = pin_memory(data, device)           # 从 /dev/shm 拷贝至新分配的锁页内存
            except Exception:
                data = ExceptionWrapper(where=f"in pin memory thread for device {device_id}")
            r = (idx, data)
        while not done_event.is_set():
            try:
                out_queue.put(r, timeout=MP_STATUS_CHECK_INTERVAL)
                break
            except queue.Full:
                continue

    while not done_event.is_set():
        do_one_step()
```

四项架构设计细节：
1. **线程而非进程**：CUDA 上下文不支持跨 `fork` 继承，且锁页分配与内存拷贝在 C++/驱动层释放 GIL，使用主进程内线程可直接共享当前设备上下文；
2. **旁路执行与共享内存衔接**：worker 将 batch 写入 `/dev/shm` 后，`pt_data_pin` 线程在后台将其拷贝至锁页内存并投入进程内 `queue.Queue`，使锁页拷贝延迟隐藏在 GPU 计算时间线中，并在拷贝完成后释放 `/dev/shm` 句柄；
3. **`do_one_step()` 作用域隔离**：将单次取数与锁页封装于独立函数，保证上一批次的局部变量在阻塞等待下一批次之前即被垃圾回收，避免多持有一份锁页内存；
4. **异常回传与背压循环**：`pin_memory()` 内部异常同样封装为 `ExceptionWrapper` 传回主线程重抛；`out_queue.put` 包裹在 `while not done_event.is_set()` 中，防止队列满时无法响应退出信号。

### 5.3 `pin_memory()` 的递归分派与短路保护

`pin_memory(data, device=None)`（`_utils/pin_memory.py:55-108`）按以下优先级递归处理容器结构：

```python
def pin_memory(data, device=None):
    if isinstance(data, torch.Tensor):
        return data.pin_memory()
    if hasattr(data, "pin_memory"):            # 自定义 batch 类扩展钩子
        return data.pin_memory()
    if isinstance(data, (str, bytes)):         # 必须位于 Sequence 判定之前
        return data
    ...                                        # Mapping / tuple(NamedTuple) / Sequence 递归处理
```

两项工程注意点：
- **`str` / `bytes` 必须短路**：两者均继承自 `collections.abc.Sequence`。若不提前短路，对 `str` 迭代单字符仍得 `str` 将引发无限递归（`RecursionError`）；对 `bytes` 迭代则会逐字节拆解为 `int`，产生 $O(L)$ 的高额 Python 循环开销。
- **自定义 Batch 协议**：若自定义 `collate_fn` 返回封装类对象（如 `BatchContainer`），只需在该类上实现 `def pin_memory(self):` 方法即可无缝接入旁路锁页线程。

### 5.4 平台与单进程边界条件

- **MPS 后端强制关闭**：在 Apple Silicon MPS 后端上，`pin_memory=True` 会被 `_BaseDataLoaderIter.__init__` 强制置为 `False` 并输出告警（`dataloader.py:682-689`）；
- **`pin_memory_device` 参数已废弃**：框架统一采用 `torch.accelerator.current_accelerator()` 作为锁页目标设备，显式传入 `pin_memory_device` 会触发废弃告警并被忽略（`dataloader.py:653-665`）；
- **单进程同步锁页**：当 `num_workers == 0` 且 `pin_memory=True` 时，`_SingleProcessDataLoaderIter._next_data()` 在主线程内同步调用 `pin_memory()`（`dataloader.py:786-791`），无旁路线程掩盖，拷贝延迟直接计入步时间。

### 5.5 从锁页内存到 H2D 重叠：`non_blocking`、独立流编排与 `record_stream`

锁页内存本身仅构成异步传输的前提，实现真正的 **GPU 侧 H2D 与计算重叠** 必须同时满足三个条件：

1. **源张量锁页 + `non_blocking=True`**：确保触发 `cudaMemcpyAsync` 且宿主线程立即返回；
2. **拷贝与计算分离至不同 CUDA 流**：`tensor.to(device, non_blocking=True)` 默认入队至**当前默认计算流**。同一 CUDA 流上的操作严格 FIFO 串行执行——即使 CPU 提前返回，GPU 仍按 `[H2D_k] → [compute_k] → [H2D_{k+1}] → [compute_{k+1}]` 顺序排队。**需特别澄清**：若仅在默认流上提前拉取下一批并执行 `.to(device, non_blocking=True)`，能够掩盖的只是 CPU 侧 `next(loader)` 与算子发射开销，**无法让 GPU 的 H2D DMA 与当前步计算引擎并发**；唯有引入独立的 `copy_stream`，才能驱动 GPU 拷贝引擎（Copy Engine）与计算引擎（SM）并行执行。
3. **双缓冲发射顺序与 `record_stream` 内存生命周期保护**：跨流传递张量时，必须在消费流上对接收到的张量调用 `record_stream(default_stream)`。原因在于 PyTorch CUDA 缓存分配器按**分配流（`copy_stream`）**追踪显存回收时机；一旦 `copy_stream` 完成 H2D 且 Python 引用在计算流尚未算完前被释放，分配器会误判该显存块已空闲并将其重新分配给下一批 H2D，引发静默数据覆写。

正确的双缓冲独立流预取范式如下：

```python
copy_stream = torch.cuda.Stream(device)
default_stream = torch.cuda.current_stream(device)
data_iter = iter(loader)

def prefetch_to_device(cpu_batch):
    if cpu_batch is None:
        return None
    with torch.cuda.stream(copy_stream):
        return cpu_batch.to(device, non_blocking=True)

# 1) 预加载第 0 批至独立拷贝流
next_batch = prefetch_to_device(next(data_iter, None))

while next_batch is not None:
    # 2) 计算流等待当前批次 H2D 完成（GPU 侧 event 同步，不阻塞 CPU）
    default_stream.wait_stream(copy_stream)
    cur_batch = next_batch
    # 3) 告知 CUDA 缓存分配器：cur_batch 正在 default_stream 上被使用，避免提前回收
    cur_batch.record_stream(default_stream)

    # 4) 在启动当前步计算前，往 copy_stream 异步发射下一批 H2D
    next_batch = prefetch_to_device(next(data_iter, None))

    # 5) 在 default_stream 上执行前反向计算，与 copy_stream 上的 H2D(next_batch) 并发重叠
    train_step(cur_batch)
```

---

## 六、IterableDataset 多进程分片与收尾协议

在大规模预训练（万亿 token 流式语料、WebDataset、对象存储分片读取）场景下，随机索引往往不可行，通常采用 `IterableDataset` 流式读取。PyTorch 源码中对该路径做了专门的协议适配，与 Map-style 数据集存在四项核心差异。

### 6.1 虚拟无限采样器与 Fetcher 行为

- **采样器限制**：`DataLoader.__init__` 禁止为 `IterableDataset` 传入自定义 `sampler`、`batch_sampler` 或 `shuffle=True`（`IterDataPipe` 除外），并自动绑定 `_InfiniteConstantSampler`（不断 `yield None`，`dataloader.py:100-109, 326-403`）；
- **流式攒批**：`_IterableDatasetFetcher.fetch(possibly_batched_index)`（`_utils/fetch.py:21-45`）持有 `self.dataset_iter = iter(dataset)`，在 `auto_collation=True` 时忽略传入的 `None` 元素值，仅以 `possibly_batched_index` 的长度（即 `batch_size`）为循环次数连续调用 `next(self.dataset_iter)` 攒够一批，再交给 `collate_fn`。一旦耗尽且 `len(data) == 0` 或满足 `drop_last and len(data) < batch_size`，则抛出 `StopIteration`。

### 6.2 分布式与多 Worker 联合分片

`DataLoader` 将 `IterableDataset` 完整传递给每个 worker 后，**不会自动切分底层数据流**。若用户未在 `Dataset.__iter__()` 中显式分片，每个 DP rank 的每个 worker 都会重复读取全量数据，导致样本重复 `world_size × num_workers` 倍。

标准工程做法是在 `__iter__` 中结合 `torch.distributed` 与 `torch.utils.data.get_worker_info()` 计算全局分片编号：

```python
class ShardedIterableDataset(torch.utils.data.IterableDataset):
    def __init__(self, shard_files: list[str]):
        self.shard_files = shard_files

    def __iter__(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            global_worker_id, total_workers = rank, world_size
        else:
            global_worker_id = rank * worker_info.num_workers + worker_info.id
            total_workers = world_size * worker_info.num_workers

        # 按全局 worker 编号对文件分片做确定性切分
        my_shards = self.shard_files[global_worker_id::total_workers]
        for shard in my_shards:
            yield from read_shard(shard)
```

### 6.3 异构耗尽与 `_IterableDatasetStopIteration` 收尾协议

不同 worker 分片长度往往不完全一致，部分 worker 会早于其余 worker 耗尽。为此 PyTorch 设计了独立的单 worker 退出协议（`worker.py:378-386`、`dataloader.py:1546-1556`）：

1. 某 worker 在 `fetcher.fetch()` 捕获 `StopIteration` 后，置局部标志 `iteration_end = True`（防止后续排队索引重复触发读取），向 `data_queue` 发送 `(idx, _IterableDatasetStopIteration(worker_id))`；
2. 主进程在 `_next_data()` 收到该标记后：
   - 若 `persistent_workers=True`：仅置 `self._workers_status[worker_id] = False`（保持进程存活等待下轮 `_ResumeIteration`）；
   - 若 `persistent_workers=False`：调用 `_mark_worker_as_unavailable(worker_id)` 向该 worker 投递 `None` 并置位 `False`；
   - 随即调用 `_try_put_index()` 将空出的任务槽位重派给其他仍活跃的 worker；
3. 主进程在 `_next_data()` 顶部推进 `_rcvd_idx` 时，自动跳过并清理已归属不可用 worker 且无数据的 `_task_info` 条目（`dataloader.py:1517-1528`）；当所有 worker 均耗尽且无有效 `_rcvd_idx` 时，优雅结束本 epoch 并抛出 `StopIteration`。

### 6.4 `len(dataloader)` 启发式估计约束

对于实现了 `__len__` 的 `IterableDataset`，`len(dataloader)` 仅按 `len(dataset) / batch_size`（配合 `drop_last` 向上或向下取整）给出启发式估计（`dataloader.py:527-557`）。在多 worker 场景下，由于各 worker 分片的尾部零头分别凑批或分别丢弃，实际产出批数可能大于或小于估计值；若实际迭代产出的样本/批次数超出曾经调用 `len(dataloader)` 返回的值，`_BaseDataLoaderIter.__next__` 会发出多进程未正确分片的告警（`dataloader.py:731-747`）。因此在大规模流式训练中，应基于步数（`max_steps`）与消费 token 数而非 `len(dataloader)` 规划学习率调度。

---

## 七、完整 Epoch 推演与大规模训练工程指南

### 7.1 完整 Epoch 时间线走查

以 `100` 条样本、`batch_size=5`、`num_workers=4`、`prefetch_factor=2`（共 20 个 batch，窗口深度 $D=8$，`in_order=True`）为例，完整呈现预热派发、乱序重排与队头阻塞三个典型阶段：

![4 worker × 20 batch 完整时间线：预热派发、乱序重排与队头阻塞](./assets/fig13-timeline.png)

*图 13：4 Worker × 20 Batch 完整 Epoch 状态演化示意。① $t=0$ 一次性向 4 条 `index_queue` 预热派发 8 个批次，同一 worker 相邻两批序号间隔等于 `num_workers=4`；② 到达顺序为 `B0, B2, B3, B1` 时，`B2`/`B3` 暂存于 `_task_info` 待 `B1` 到达后按 `B0, B1, B2, B3` 顺序交付（注：在 `T5`/`T6` 命中缓存弹出 `B2`/`B3` 时，`_process_data` 会同步回填派发 `(10, B10) → w2` 与 `(11, B11) → w3`）；③ 若 `B1` 因单样本耗时异常延长至 10 s，其余 worker 产出的批次全部积压于 `_task_info`，直至窗口耗尽后主进程阻塞且 GPU 空闲。*

### 7.2 六类常见工程误用与核验修正

![多进程数据加载六类常见误用、后果与正确实践](./assets/fig14-pitfalls.png)

*图 14：DataLoader 多进程模式下的六类典型误用与处置方案汇总。*

针对图 14 第 6 项（`persistent_workers=True` 下的跨 epoch 残留状态），结合源码核验需补充一条关键约束：**`worker_init_fn` 仅在 worker 进程首次启动时执行一次，`_ResumeIteration` 跨 epoch 复用时不会重新调用 `worker_init_fn`**（`worker.py:306-354`）。因此：
- 对 `IterableDataset`，应将每轮 epoch 需要重置的可变状态放在 `Dataset.__iter__()` 中初始化（每次 `_ResumeIteration` 重建 fetcher 时都会重新调用 `iter(dataset)`）；
- 对 Map-style `Dataset`，应保持对象本身无状态，或将 epoch 感知逻辑绑定至采样器索引/显式传递的 epoch 编号。

### 7.3 大规模 LLM / 多模态训练调优检查表

在千卡级预训练与多模态训练中，除上述误用外，还需重点排查以下系统级陷阱：

| 检查维度 | 典型问题与底层成因 | 工程优化配置 |
| --- | --- | --- |
| **Fork 写时复制（CoW）内存膨胀** | 在 `fork` 模式下，主进程若在 `Dataset` 中持有大型 Python `list` / `dict`（如数百万条字符串路径），worker 访问元素会修改 PyObject 的引用计数（`ob_refcnt`），触发 Linux 写时复制导致每个 worker 各自复制一份数百 MB 至数 GB 内存 | 将索引表存储为连续的 NumPy 数组、PyArrow 表、内存映射文件（`mmap` / `.idx`）或只读字节偏移数组，避免在 `Dataset` 中存放海量 Python 对象 |
| **共享内存 `/dev/shm` 与 `SIGBUS`** | 容器默认 `/dev/shm` 为 64 MB，worker 经 `default_collate` 预分配共享张量时空间耗尽直接触发 `SIGBUS` | 按 `num_workers × prefetch_factor × 单 batch 字节数 × 4` 以上预留 `/dev/shm`，K8s 中配置 `emptyDir.medium: Memory` 足够限额 |
| **文件描述符 `ulimit -n` 与 `EMFILE`** | Linux 默认 `file_descriptor` 策略下，大量在途张量（尤其多字段字典 batch）会耗尽进程 FD 上限 | 调高 `ulimit -n 65535`；若仍受限，可在确保优雅退出前提下切换 `set_sharing_strategy('file_system')` |
| **第三方库 CPU 线程超额订阅** | `torch.set_num_threads(1)` 不影响 NumPy / OpenBLAS / MKL / OpenCV / FFmpeg / Tokenizer Rust 线程池，导致 `W × M` 线程激烈抢占 CPU 核 | 在进程启动前设置 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`TOKENIZERS_PARALLELISM=false`，并在 `worker_init_fn` 中按需设 `cv2.setNumThreads(0)` |
| **单线程 `pin_memory` 瓶颈** | 大 batch 场景下，单条 `pt_data_pin` 线程将共享内存张量拷贝至锁页内存的耗时超过 $T_{step}$ | 对超大张量实测开启与关闭 `pin_memory` 的吞吐对比；必要时减少单批冗余字段、采用紧凑 dtype（如 `int32` token id 替代 `int64`）后再在 GPU 侧转换 |
| **合理设置 `num_workers` 与 `prefetch_factor`** | 过多 worker 加剧 CPU 上下文切换与内存占用，过大 `prefetch_factor` 不提升稳态吞吐却放大内存与延迟 | 单卡进程通常从 `num_workers = 4~8`（总 worker 数不超过节点可用物理核数）、`prefetch_factor = 2~4` 起步，结合 Nsight Systems / PyTorch Profiler 观测 `enumerate(DataLoader)` 耗时占比逐步调优 |

---

## 八、PyTorch DataLoader 源码导览与关键行号索引

![PyTorch torch/utils/data/ 源码分层地图](./assets/fig15-source-map.png)

*图 15：`torch/utils/data/` 核心模块三层架构地图。按进程边界清晰拆分为入口与调度层（主进程）、子进程执行层（worker 进程）以及批组装、锁页与信号监控支撑层。*

下表汇总 PyTorch 主分支（`pytorch/pytorch` `main`）及 Megatron-LM 主分支核心实现的文件与行号位置，便于对照走读：

| 模块文件 | 核心类 / 函数 | 关键行号 | 职责概要 |
| --- | --- | --- | --- |
| `torch/utils/data/dataloader.py` | `DataLoader.__init__` | `L266–L434` | 参数校验、Sampler/BatchSampler 组装、默认 `collate_fn` / `default_convert` 绑定 |
| `torch/utils/data/dataloader.py` | `DataLoader._get_iterator` / `__iter__` | `L436–L441`, `L495–L509` | 单/多进程迭代器分叉及 `persistent_workers` 复用入口 |
| `torch/utils/data/dataloader.py` | `_BaseDataLoaderIter.__init__` / `_next_index` | `L621–L718` | `pin_memory` 设备探测、MPS 禁用、`base_seed` 生成与惰性取索引 |
| `torch/utils/data/dataloader.py` | `_SingleProcessDataLoaderIter._next_data` | `L786–L791` | 单进程同步抓取与同步 `pin_memory` |
| `torch/utils/data/dataloader.py` | `_terminate_then_kill` | `L794–L821` | `SIGTERM` + 共享超时 + `SIGKILL` 两阶段兜底终止 |
| `torch/utils/data/dataloader.py` | `_MultiProcessingDataLoaderIter.__init__` | `L1136–L1271` | 创建专属 `index_queue`、启动 worker 与 `pin_memory_thread`、注册 `SIGCHLD` 与 `atexit` |
| `torch/utils/data/dataloader.py` | `_MultiProcessingDataLoaderIter._reset` | `L1273–L1316` | 重置计数器、`_ResumeIteration` 握手与预热填充 $D$ 个任务 |
| `torch/utils/data/dataloader.py` | `_try_get_data` / `_get_data` | `L1318–L1375`, `L1473–L1506` | 主进程队列阻塞读取、5 s 保活轮询、worker/pin 线程存活检查与 `EMFILE` 诊断 |
| `torch/utils/data/dataloader.py` | `_next_data` / `_try_put_index` / `_process_data` | `L1508–L1608` | 乱序重排缓冲、`in_order=False` 按容量派发、回填机制与 `IterableDataset` 收尾 |
| `torch/utils/data/dataloader.py` | `_shutdown_workers` | `L1646–L1720` | 先停 `pin_memory_thread`、再停 worker 的有序关闭流程 |
| `torch/utils/data/sampler.py` | `RandomSampler` / `BatchSampler` | `L117–L186`, `L288–L356` | `randperm` 洗牌、`zip`（`drop_last=True`）与 `islice`（`drop_last=False`）惰性切批 |
| `torch/utils/data/_utils/worker.py` | `ManagerWatchdog` / `_generate_state` / `_worker_loop` | `L32–L72`, `L192–L241`, `L244–L402` | 父进程监控、NumPy 种子混洗、子进程隔离初始化与主循环 |
| `torch/utils/data/_utils/fetch.py` | `_IterableDatasetFetcher` / `_MapDatasetFetcher` | `L21–L57` | 流式攒批、`__getitems__` 批量协议与 `collate_fn` 调用 |
| `torch/utils/data/_utils/collate.py` | `default_convert` / `collate` / `collate_tensor_fn` / `default_collate` | `L23–L108`, `L118–L276`, `L340–L401` | 类型分派表、worker 内 `_new_shared` 预分配零拷贝堆叠 |
| `torch/utils/data/_utils/pin_memory.py` | `_pin_memory_loop` / `pin_memory` | `L18–L108` | 旁路锁页线程、`do_one_step` 作用域释放、`str`/`bytes` 短路与递归锁页 |
| `torch/utils/data/_utils/signal_handling.py` | `_set_SIGCHLD_handler` | `L54–L80` | 主进程 `SIGCHLD` 信号注册与 C 侧 `_error_if_any_worker_fails` 回调 |
| `torch/utils/data/_utils/__init__.py` | `MP_STATUS_CHECK_INTERVAL` / `_set_python_exit_flag` | `L19`, `L45–L50` | 5.0 s 状态轮询常量与解释器退出标志 |
| `torch/multiprocessing/reductions.py` | `reduce_tensor` / `reduce_storage` / `rebuild_storage_*` | `L222–L443`, `L549–L628` | CPU 共享内存归约（`file_descriptor` 与 `file_system`）及设备 IPC 句柄重建 |
| `megatron/training/datasets/data_samplers.py` | `build_pretraining_data_loader` / `MegatronPretrainingRandomSampler` | `L45–L146`, `L311–L397` | Megatron 分布式合并式 `batch_sampler`、桶切分洗牌与独立 `loader_generator` 隔离 |

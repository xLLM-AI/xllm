---
title: "代码架构与请求流程"
---

扩散推理的调用链与支持边界见 [DiT 架构与能力矩阵](/zh/dev_guide/dit_architecture/)。

## 第一次阅读，从这些文件开始

建议按以下顺序阅读，先看列出的函数及其直接调用的代码，再深入具体平台的实现。

| 顺序 | 代码入口 | 帮你回答的问题 |
| --- | --- | --- |
| 1 | [`xllm/entrypoints/xllm.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/entrypoints/xllm.cpp)：`main()`、`serve_language_model()` | 配置、master 和 HTTP 服务如何连接起来？ |
| 2 | [`chat_service_impl.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/api_service/chat_service_impl.cpp)：`ChatServiceImpl::process_async_impl()` | 聊天消息如何转换为内部请求，并绑定输出回调？ |
| 3 | [`llm_master.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/distributed_runtime/llm_master.cpp)：`LLMMaster::handle_request()`、`run()` | 请求如何进入调度器？谁在驱动调度循环？ |
| 4 | [`continuous_scheduler.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/scheduler/continuous_scheduler.cpp)：`ContinuousSchedulerBase::step()` | 一轮批次如何被调度、执行并处理结果？ |
| 5 | [`llm_engine.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/distributed_runtime/llm_engine.cpp)：`LLMEngine::step()` | 批次如何发送到各个 worker，执行结果如何汇总？ |
| 6 | [`llm_worker_impl.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/llm_worker_impl.cpp)：`LLMWorkerImpl::step_internal()` | 模型执行、logits 计算和 token 采样发生在哪里？ |

第一遍先沿着未启用投机解码、PD 分离和调度重叠的路径阅读。这些功能是在基本流程
上增加分支，理解主流程后再展开会更容易。

## 先认识代码中的几个概念

| 概念 | 在本页中的含义 | 源码入口 |
| --- | --- | --- |
| Token、prefill、decode | Tokenizer 将文本转换成 token ID。Prefill 处理输入提示词；decode 复用已有计算状态，继续生成输出。Chunked prefill 把提示词拆到多个调度轮次处理。 | [`tokenizer/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/framework/tokenizer)、[`scheduler_policy.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/scheduler/scheduler_policy.cpp) |
| `Request` | 一次推理请求，包含生成参数、输出回调以及一个或多个 sequence。 | [`request.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/request.h)、[`request_state.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/request_state.h) |
| `Sequence` | 一条持续增长的 token 序列，记录生成进度、停止状态和缓存状态。同一个请求可以有多个候选序列。 | [`sequence.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/sequence.h) |
| `Batch`、`BatchGroup` | `Batch` 是一次执行步骤选中的工作集合；`BatchGroup` 汇总该步骤中各个数据并行（DP）rank 的 batch。 | [`batch.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/batch/batch.h)、[`batch_group.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/batch/batch_group.h) |
| Rank 与并行方式 | Rank 标识并行执行中的参与者。DP 将请求工作分配到不同组；张量并行（TP）把模型的张量计算拆分到多个 rank；专家并行（EP）分布部署混合专家模型中的专家。 | [`parallel_state/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/framework/parallel_state) |
| Continuous batching（连续批处理） | 调度器每轮重新选择工作，让新请求加入、已完成请求退出。一个 batch 的成员不会在整个请求生命周期内保持固定。 | [`continuous_scheduler.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/scheduler/continuous_scheduler.h) |
| KV cache、block、prefix cache | KV cache 保存可复用的注意力状态；block manager 分配和回收缓存容量；prefix cache 让满足复用条件的请求共享已缓存的提示词前缀。 | [`kv_cache/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/kv_cache)、[`block/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/framework/block)、[`prefix_cache/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/kv_cache/prefix) |
| Logits 与采样 | Logits 是模型对词表中各 token 给出的分数；采样根据生成参数，从这些分数中选择下一个 token。 | [`sampling/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/framework/sampling) |
| Master、engine、worker、executor | Master 连接请求处理与调度；engine 协调各 worker 执行批次；worker 管理设备上的执行；其中的 executor 选择模型的执行方式。 | [`distributed_runtime/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/distributed_runtime)、[`runtime/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/runtime) |

## 仓库目录导航

下面只列出用于定位代码的主要目录，并非完整文件清单。C++ 可执行程序的入口是
源码目录内的 **`xllm/entrypoints/xllm.cpp`**。

```text
.
├── launch_server.py                       # xllm 命令入口，按模型选择服务
├── xllm/
│   ├── __main__.py                        # python -m xllm 入口
│   ├── entrypoints/
│   │   ├── xllm.cpp                       # C++ 可执行程序入口
│   │   ├── launch_args.py                 # 通用命令行参数与 JSON 配置解析
│   │   ├── server_process.py              # rank 分配与进程管理
│   │   ├── launch_server.py               # 启动原生 LLM/VLM 服务
│   │   └── spawn_worker/                  # Worker 进程入口
│   ├── server/                            # HTTP 服务生命周期与路由注册
│   ├── api_service/                       # 请求解析、校验与响应构造
│   ├── core/
│   │   ├── common/                        # 公共类型、选项、指标与辅助定义
│   │   ├── distributed_runtime/           # Master、engine、worker RPC 与协同管理
│   │   ├── scheduler/                     # 队列、调度策略与输出处理
│   │   ├── framework/                     # 推理数据结构与公共机制
│   │   │   ├── config/                    # 分类配置与命令行选项
│   │   │   ├── request/                   # 请求、序列与停止状态
│   │   │   ├── batch/                     # 批次与模型输入构造
│   │   │   ├── block/                     # 组合缓存与运行时分配适配器
│   │   │   ├── kv_cache/                  # 依赖模型的线性状态恢复适配器
│   │   │   ├── model/                     # 模型接口与输入输出类型
│   │   │   ├── model_loader/              # 模型配置与 checkpoint 加载
│   │   │   │   └── weight/                # 权重资源、分配策略与传输
│   │   │   ├── tokenizer/                 # 文本与 token 转换
│   │   │   ├── chat_template/             # 聊天消息转换为模型提示词
│   │   │   ├── sampling/                  # Token 采样与约束解码
│   │   │   ├── parallel_state/            # 并行分组与通信状态
│   │   │   ├── eplb/                      # 专家并行负载均衡
│   │   │   ├── transfer/                  # 共用字节传输、会话与内存注册
│   │   │   └── allocator/                 # 通用内存能力与页预算记账
│   │   │       ├── virtual_memory/        # 通用物理页与虚拟映射
│   │   │       └── torch/                 # 映射字节区域上的 tensor 视图
│   │   ├── kv_cache/                      # 缓存领域：布局、存储、块、前缀与传输
│   │   ├── runtime/                       # Worker、本地资源与模型 executor
│   │   ├── layers/                        # C++ 神经网络层
│   │   ├── kernels/                       # 设备算子实现与封装
│   │   ├── platform/                      # 设备、流、内存与通信接口
│   │   └── util/                          # 辅助工具
│   ├── models/                            # C++ 模型注册与实现
│   │   ├── llm/                           # 语言模型及 Python 模型桥接
│   │   └── vlm/                           # 视觉语言模型
│   ├── python/                            # Python 模型执行
│   │   ├── models/                        # Python 模型定义
│   │   ├── model_executor/                # 执行协调与 eager/graph runner
│   │   ├── attention/                     # 注意力后端与元数据
│   │   ├── model_loader/                  # 权重加载与切分
│   │   ├── layers/                        # Python 神经网络层
│   │   └── distributed/                   # 模型内部的集合通信
│   ├── processors/                        # 多模态输入预处理
│   ├── parser/                            # 推理过程输出解析器
│   ├── function_call/                     # 工具调用解析器
│   ├── proto/                             # 服务与内部 RPC 协议定义
│   ├── pybind/                            # 面向用户的 Python 推理 API 与 C++ 绑定
│   ├── compiler/                          # 算子编译与 AOT 构建工具
│   └── auto_config/                       # 按模型和硬件生成启动配置
├── xllm-omni/                             # 扩散模型推理
│   ├── entrypoints/                       # 模型识别、Python 启动与 C++ 服务入口
│   ├── server/                            # 图像和视频路由及服务生命周期
│   ├── core/                              # 调度、执行和分布式运行时
│   └── python/dit/                        # 扩散模型及 pipeline
├── xllm-kernel/                           # 模型算子与独立测试
│   ├── python/xllm_kernel/cuda/           # CUDA 算子
│   ├── python/xllm_kernel/ops/            # 算子契约、TileLang、Triton 和设备绑定
│   └── csrc/npu/                          # NPU 原生实现与共享代码
├── examples/                              # 离线推理示例
├── tests/                                 # C++、Python 测试及设备测试
├── scripts/                               # 构建、测试、启动与开发辅助脚本
├── tools/                                 # 转换、张量比较与 profiling 工具
├── third_party/                           # 外部依赖与算子库
├── docs/                                  # 中英文文档站点
├── CMakeLists.txt                         # C++ 构建配置
└── setup.py                               # Python 打包与构建入口
```

## KV cache 与虚拟内存的边界

内存基础能力同时服务 KV cache 和权重。各类资源的映射与分配策略归各自模块管理，
本地资源由 runtime 持有，共享预算、跨 worker 操作及模型休眠、唤醒由分布式层协调。
图中实线表示“使用或持有”，虚线表示接口实现或尚待拆分的耦合。

```mermaid
flowchart TB
  subgraph runtime["runtime"]
    worker["WorkerImpl<br/>组装与注入"]
    resources["WorkerMemoryResources<br/>本地设备与资源生命周期"]
  end

  blocks["framework/block<br/>组合 manager 与分页适配器"]

  subgraph distributed["distributed_runtime"]
    residency["ModelResidencyCoordinator<br/>模型初始化、休眠与唤醒"]
    coordination["DistributedVmmCoordinator<br/>共享 KV/权重预算、worker 选择与派发"]
    rpc["WorkerMemory<br/>client、service、server"]
  end

  subgraph cache["core/kv_cache"]
    policy["layout、block 与 prefix<br/>KV 策略与状态"]
    pages["storage / VmmKVPageAllocatorImpl<br/>页队列、预分配与 block 到页换算"]
    backend["storage / KVCachePageBackend<br/>容量预留与映射接口"]
    ports["storage 与 transfer 接口<br/>页分配、tensor 分配、内存 provider"]
    storage["storage / VmmKVRegistry<br/>本地 KV 映射与分页 tensor 分配"]
    kvtransfer["transfer<br/>内存 provider、KV peer/layout 状态<br/>重分片与缓存传输"]
  end

  subgraph framework["framework"]
    weight["model_loader/weight<br/>WeightVirtualMemoryManager、store<br/>分配策略与权重传输"]
    tensor["allocator/torch<br/>映射内存上的 tensor 视图"]
    shared["allocator<br/>WorkerPhysicalPageBudget / GlobalVirtualMemoryRegion"]
    memory["allocator/virtual_memory<br/>物理页与字节映射"]
    transport["transfer<br/>Mooncake 字节传输<br/>会话与内存注册"]
  end

  remaining["framework/request / Sequence<br/>framework/config 与 runtime options"]
  worker --> resources
  worker --> blocks
  worker --> storage
  worker --> kvtransfer
  residency --> coordination
  residency -->|worker 生命周期操作| worker
  coordination --> pages
  coordination --> rpc
  coordination -->|本地执行| resources
  coordination --> shared
  rpc --> resources
  resources --> storage
  resources --> weight
  resources --> shared
  blocks --> policy
  blocks --> ports
  pages -.->|实现页分配接口| ports
  pages --> backend
  coordination -.->|实现映射后端| backend
  storage -.->|实现 tensor 分配接口| ports
  kvtransfer -.->|实现内存 provider| ports
  storage --> tensor
  tensor --> memory
  shared --> memory
  weight --> memory
  weight --> shared
  weight --> transport
  kvtransfer --> storage
  kvtransfer --> shared
  kvtransfer --> transport
  policy -.-> remaining
```

`framework/allocator/virtual_memory` 提供 `PhysicalPage`、`PhysicalPagePool`、
`MappedVirtualMemoryRegion` 和 `SharedPhysicalPageMapping`。映射区域管理字节、物理页与虚拟地址，
tensor 的 shape、dtype 和视图构造放在 `framework/allocator/torch`；返回的 tensor
视图不拥有底层区域。通用内存代码不负责 KV 布局、权重策略或模型生命周期。
`GlobalVirtualMemoryRegion` 是带生命周期 lease 的共享映射 facade。传输注册及注册期间
持有的映射 lease 属于 `framework/transfer`，该模块没有 KV 或 distributed-runtime
目标依赖。

`core/kv_cache/storage` 保存 `VmmKVRegions` 和 `VmmKVRegistry`，
负责各模型本地的缓存映射及物理偏移查询。`VmmKVTensorAllocator` 使用注入的
registry 实现 `KVTensorAllocator`。`core/kv_cache/transfer` 中的
`create_vmm_kv_transfer_provider` 使用该 registry 和注入的 `GlobalVirtualMemoryRegion`
创建 `VmmKVTransferProvider`。`WorkerImpl` 提供这些依赖，具体缓存后端使用
通用分配能力，不依赖分布式协调器。

`framework/model_loader/weight` 管理 `WeightVirtualMemoryManager`、`ModelWeightStore`、
`WeightAllocation` 和权重传输适配器，使用构造时传入的物理页池和共享映射，负责
权重预留的所有权、连续或分散映射、区域内分配及清理。权重传输与 KV 传输共同使用
Mooncake 字节传输。KV manifest、peer 状态和重分片 plan 仍属于
`core/kv_cache/transfer`，由 `MooncakeKVTransferEngine` 等类管理。

`runtime/WorkerMemoryResources` 持有本地 KV registry 和 `WeightVirtualMemoryManager`，
管理设备初始化、物理页池以及本地资源的创建与清理。它是独立的构建目标，
不依赖 `runtime` 聚合目标、RPC 或 distributed-runtime。
`distributed_runtime/WorkerMemoryClient`、`WorkerMemoryService` 和
`WorkerMemoryServer` 负责跨 worker 请求；service 只调用本地资源，
不反向进入分布式协调器。

`core/kv_cache/storage/VmmKVPageAllocatorImpl` 管理 KV 页队列、预分配和
block 到虚拟页的换算，实现 `VmmKVPageAllocator`。它通过注入的
`KVCachePageBackend` 请求容量预留及 map/unmap，不包含权重策略或 RPC。
map/unmap 接收每层 K/V 区域内的字节偏移，由 allocator 将虚拟页 ID 乘以页大小得到。
`KVCacheManagerFactory` 将页分配接口经 pool 和组合 manager 注入
`VmmKVBlockManager`，block 适配器不访问分布式单例。

`DistributedVmmCoordinator` 实现该 backend，持有分页 allocator，使用通用的
`WorkerPhysicalPageBudget` 记账，并选择目标 worker、派发本地或 RPC 操作。
模型初始化、休眠与唤醒由 `ModelResidencyCoordinator` 组织；KV 和权重的共同预算
在唤醒时由分布式协调器以一个预算事务原子预留。初次以唤醒状态初始化时，先预留
权重容量，后续 KV 页分配再从同一共享预算扣账。休眠先冻结 KV 分配和回收，等待预分配及执行中的
映射结束，再改变映射与权重生命周期，避免预算释放与后台映射交错。
分页策略归 KV cache，跨资源事务及分布式执行归 distributed-runtime。

Block 值类型编译为 `kv_cache_block_types`，供 request 和 prefix cache 使用；
缓存领域叶子编译为 `kv_cache_block`；framework 中的组合与分配适配器组成
`block` 聚合目标。这是渐进的边界调整：缓存 block 策略仍操作 `Sequence`，
容量估算仍读取 framework 配置与 runtime options，也仍有模型专属缓存策略。
这些策略和输入边界需要后续切片，才能把 `core/kv_cache` 视为完全独立的领域模块。

`proto/mooncake_transfer_engine.proto` 暂时作为兼容桥：保留原有 service 和 method
名称，共用同一个 listener。通用传输服务处理 session RPC，把 cache RPC 转发给
KV 扩展 service，不解释其消息。schema 仍包含 KV 消息，因此当前拆分消除了 C++
领域与构建目标依赖，协议层尚未完全分离。

`enable_vmm_kvcache` 选择虚拟 KV Cache 后端，`enable_vmm_weights` 选择 VMM
权重加载并隐式启用 manual loader。两者默认为 `false`，可以独立启用：仅启用
KV VMM 时继续使用配置的权重加载器，仅启用权重 VMM 时继续使用物理 KV Cache。
任一开关启用后都会初始化共享 VMM 资源，并应用 VMM 配置；两者同时启用时共享
物理页池和页预算。模型休眠、唤醒和 fork 需要 `enable_vmm_weights=true`。文本解码器在两种加载模式下均支持权重 VMM。多模态模型使用权重 VMM 时需要 Python 实现。仅启用权重 VMM 时要求 `vmm_elastic=true`，避免固定权重页池占用物理 KV Cache 所需的显存。

任一 VMM 开关启用且 `nnodes > 1` 时，rank 0 在 `worker_memory_master_node_addr`
监听，收集各 worker 的内存 RPC 服务地址。各 worker 在此注册自己的服务地址，
rank 0 再连接这些地址，派发内存操作。这套注册服务独立于 `master_node_addr`
配置的执行 worker 注册服务。显式 CLI 参数优先于 JSON 配置。

### 弹性虚拟 KV

`enable_vmm_kvcache=false` 继续使用原有物理 cache 实现。任一 VMM 开关启用后，
`vmm_elastic=true` 使用按需物化的物理页：启动时只建立稳定页 ID 和虚拟地址，
活跃 KV 映射及权重预留才分配物理句柄。KV 页最后一个 block 归还后才解除映射并
释放物理 backing；活跃页、padding block、权重及持有传输 lease 的页仍被固定。
只有对应 VMM 开关启用的资源才使用这些页。`vmm_elastic=false` 使用固定整体驻留的 VMM 池。

弹性 VMM 在启动容量估算、虚拟地址 arena 预留和物理页增长时均忽略
`max_memory_utilization`，显式配置为 `0.75` 等值也不生效。稳定虚拟地址最多可
覆盖设备总显存，受可选的 `max_cache_size` 字节配额约束，并扣除池外预留。KV 与权重页
共享该配额，`max_cache_size=0` 表示不设字节配额。启动容量依据当时可用的显存，
因此混合注意力常驻状态按初始化时的可用显存估算，不按未来虚拟容量估算。状态
字节数会从页池预算中扣除；状态分配后，其驻留量已计入实时显存占用。启动时只
激活当时可用的槽位；分配需求增长时自动激活更多槽位，已有页地址保持不变。
每次物理增长均检查实时空闲显存和执行余量，因此池外显存释放后，可扩张到超过
启动槽位数。固定 VMM 及原有物理 cache 保持正数 ratio 和固定容量。

弹性 VMM 遵循已配置的 graph 或 eager 预热行为，不增加 VMM 专用预热。物理页按需
增长，受当前空闲显存、已观察到的执行峰值及显式 reserve 约束。worker 在执行期间
持续采样。原生 NPU/CUDA/ILU/MUSA caching allocator 提供统计时，分配检查使用其
历史最大保留量与当前
保留量的差值作为恢复余量，再加上 `vmm_memory_reserve_bytes`。已驻留的 cache
已经计入 driver 已用显存；cache 释放后仍保留恢复空间。池外显存释放后若执行产生
更大峰值，预留会相应提高；本地记录的峰值不会随外部统计重置而降低。其他 allocator
后端保留“driver 空闲字节 + 池已提交字节”的保守最低水位策略，这可能同时预留
池外释放的显存。上述检查无法预测未观测的执行形状，以及绕过 caching allocator
直接分配的 SDK buffer；这些额外余量需要根据设备实测配置。显式 reserve 在启动
阶段也生效。

请求准入根据模型实际缓存布局，将 token 需求换算为 block，也计入 target/draft
张量。准入和 DP 选择取目标 worker 的最小实时容量，并受共享预留账本约束。
新的 chunked-prefill 请求按完整 prompt 占用与已有预留之和检查，decode 则随
token 生成继续分配 block，不会提前为每个请求的整个生命周期预留最大可能输出。
复合 block manager 还会分配 MTP embedding 与混合注意力循环状态槽位；任一
资源分配失败都会回滚暂存的 block，推迟新请求。并发数随请求长度、前缀复用和
实时显存变化，并受调度器配置及状态槽位限制，无需单独估算一个固定的 VMM 并发数。

实际映射在创建物理页前及发布前复核设备预算，检查失败时释放未发布的 handle，
已有映射保持不变。allocator 与 driver 采样并非原子快照；持续并发显存变化仍需显式
余量保护，也可能导致分配失败。KV 与权重的 prepare/commit/abort 对全部参与 worker
补偿完成后才归还失败分配的账本。回滚无法确认时直接终止，避免复用所有权不明确的页。

当前 Mooncake 协议整段注册稠密共享 arena，尚不能注册稀疏弹性 extent。KV 与权重
注册显式要求 backing 完全驻留，注册撤销前一直持有 lease。PD KV 传输及远端权重
传输请设置 `--vmm_elastic=false`。新增容量查询和映射事务 RPC 要求 master 与
worker 同步升级。

本次本地资源、分布式协调器与 RPC C++ 类的拆分保持 protobuf 字段编号：
`proto/model_memory_dist.proto` 使用 `ModelMemoryDist` 服务和
`GetVirtualKVCacheOffsets` 方法。该方法服务于虚拟内存 KV 后端，返回共享物理页池
映射中的字节偏移，而非模型本地 tensor 视图内的偏移。heartbeat 的 JSON 字段为
`virtual_memory_info`。这些协议名称与旧 xtensor 版本不同，master、worker 和外部
heartbeat 消费方需要一起升级，不能混用重命名前后的 RPC 路由。

阅读时先区分**状态、调度、执行**：`framework/` 定义请求、批次、缓存和模型接口；
`scheduler/` 决定下一轮运行哪些工作；`distributed_runtime/` 和 `runtime/` 负责
派发并执行这些工作；`models/` 或 `python/models/` 中的模型描述网络计算。

## 跟踪一次聊天请求

### 启动阶段

仓库根目录的 [`launch_server.py`](https://github.com/xLLM-AI/xllm/blob/main/launch_server.py)
统一处理 `xllm serve` 和 `python -m xllm serve`，在创建各个 rank 前识别模型。
wheel 将这个入口安装为 `xllm.launch_server`。两类服务共用参数解析和进程管理逻辑。
聊天模型由 [`xllm/entrypoints/launch_server.py`](https://github.com/xLLM-AI/xllm/blob/main/xllm/entrypoints/launch_server.py)
启动原生 `xllm` 程序。`server_main()` 初始化通用配置，[`serve_language_model()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/entrypoints/xllm.cpp)
直接创建 `LLMMaster`。文本模型和多模态模型共用这个入口，由它建立 engine、scheduler、tokenizer
和 request factory。`master.run()` 启动循环，提供服务的 rank 通过
[`server/xllm_server_api.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/server/xllm_server_api.cpp)
启动 `APIService`。

### 请求与响应流程

下面是文本生成的逻辑流程。它跨越队列、worker 通信和响应回调，并非一个同步调用栈。
调度器会重复执行其中的计算步骤，直到生成结束。

```text
POST /v1/chat/completions
  -> HTTP route / APIService / ChatServiceImpl
  -> LLMMaster / LLMRequestFactory
       messages -> chat template -> prompt -> token IDs -> Request
  -> ContinuousSchedulerBase / SchedulerPolicy
       choose sequences and token budgets -> BatchGroup
  -> LLMEngine
       build inputs -> dispatch to worker ranks
  -> LLMWorkerImpl / Executor
       model forward -> logits -> sampling -> token results
  -> update sequences / RequestOutputDispatcher
       token IDs -> text -> RequestOutput
  -> ChatServiceImpl callback -> JSON response or SSE stream
```

1. **接收并解析请求。** 路由在 `server/xllm_server_api.cpp` 中注册。
   [`api_service.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/api_service/api_service.cpp)、
   [`openai_request.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/api_service/openai_request.cpp)
   和 [`chat_request_decoder.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/api_service/chat_request_decoder.cpp)
   处理 HTTP 请求体、规范化、参数校验及内部协议转换。`ChatServiceImpl` 选择模型
   master，准备聊天消息、生成参数和输出回调。

2. **构造推理请求。** `LLMMaster::handle_request()` 把工作交给请求线程池。
   [`LLMRequestFactory`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/llm_request_factory.cpp)
   应用聊天模板，对提示词分词并校验，创建请求和序列状态。随后 master 调用
   `scheduler_->add_request()` 将请求加入调度器。

3. **选择下一轮执行的工作。** `ContinuousSchedulerBase` 管理请求队列和执行循环。
   [`scheduler_policy.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/scheduler/scheduler_policy.cpp)
   中的 `PrefillFirstPolicy`、`DecodeFirstPolicy` 和 `UnifiedPolicy` 负责组批，
   考虑 token/序列预算与缓存容量。想了解哪些请求会一起执行，应继续阅读策略文件；
   策略选择与调度循环本身是分开的。

4. **构造输入并派发。** `LLMEngine::step()` 为各 DP batch 准备输入，通过
   [`WorkerClient`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/worker_client.h)
   派发给 worker。定位 token 位置、序列长度和缓存映射等问题时，先阅读
   [`batch/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/framework/batch)，
   尤其是 `ForwardInputBuilder`，再进入模型层。

5. **执行模型并采样。** `LLMWorkerImpl::step_internal()` 调用
   [`Executor`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/executor.cpp)，
   获取模型输出和 logits，并通过
   [`sampling/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/framework/sampling)
   选择输出 token。Executor 选择 C++ 或 Python 执行实现，具体边界见下一节。

6. **返回结果，继续生成或结束。** Engine 的执行结果用于更新序列状态；调度器
   处理批次输出和完成状态；
   [`RequestOutputDispatcher`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/scheduler/request_output_dispatcher.cpp)
   生成解码后的 `RequestOutput` 并调用回调。聊天服务将结果组织成完整 JSON 响应，
   或 Server-Sent Events（SSE）流。配置了推理过程或工具调用解析器时，它们也会
   参与输出处理。停止条件见
   [`stopping_checker.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/stopping_checker.h)，
   资源释放则继续跟踪调度器与缓存管理器。

## C++ 与 Python 模型执行路径

两条路径共用上面的 HTTP 服务和调度流程。`--model_impl=python` 选择 Python
模型执行，而请求、调度、缓存管理、worker 协调与采样仍由 C++ 负责。

| 关注点 | C++ 模型路径 | Python 模型路径 |
| --- | --- | --- |
| 选择方式 | `model_impl` 为空，或 `--model_impl=native` | `--model_impl=python`，同时需要模型和平台支持 |
| 模型入口 | [`models/model_registry.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/model_registry.h)，可从 [`models/llm/qwen3.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/llm/qwen3.h) 开始阅读 | [`models/llm/py_causal_lm.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/llm/py_causal_lm.cpp)、[`python/registry.py`](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/registry.py) 与 [`python/models/qwen3.py`](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/models/qwen3.py) |
| 执行方式 | [`core/runtime/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/runtime) 中的基础 executor 和设备专用 executor | [`py_executor_impl.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/py_executor_impl.cpp) 桥接到 [`ModelExecutor`](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/model_executor/executor.py) 及其 runner |
| 层与算子 | `core/layers/`、`core/kernels/`、`core/platform/`、`xllm-kernel/csrc/npu/` | `python/layers/`、`python/attention/`、`xllm-kernel/python/xllm_kernel/cuda/`、`xllm-kernel/python/xllm_kernel/ops/` |
| 权重加载 | `core/framework/model_loader/`、`core/framework/state_dict/` 及模型/层的 loader | C++ 模型桥接、`python/model_loader/` 及模型自身的加载逻辑 |

跟踪配置时，请区分三个选择：

- **模型识别**由 `launch_server.py` 发起。已注册的扩散模型交给 Omni 服务。
  对其他模型，`resolve_checkpoint_model()` 根据模型配置和注册信息选择加载模式。
  文本和多模态请求共用 `LLMMaster` 和 `LLMEngine`。`--language_model_only` 可跳过多模态组件的加载。
- **模型实现**（`native` 或 `python`）决定模型执行路径，从
  `core/runtime/executor.cpp` 和
  [`model_config.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/config/model_config.cpp)
  开始查看。
- **硬件与执行模式**决定可用的设备算子和 eager/graph executor。Python 路径中，
  `--enable_graph=true` 在 NPU 上选择 ACL Graph，在 CUDA 上选择 CUDA Graph。
  若使用 Inductor 运行 `torch.compile`，在 JSON 中设置 `"enable_torch_compile": true`，
  并关闭 `enable_graph`。两个开关默认都为 `false`，使用 eager 执行。

`xllm/pybind/` 提供面向用户的 Python 推理 API，例如
[`examples/generate.py`](https://github.com/xLLM-AI/xllm/blob/main/examples/generate.py)
使用的接口；`xllm/python/` 实现模型执行。使用 Python 推理 API 本身并不意味着
选择了 Python 模型实现。

更详细的说明见
[C++ 服务框架与 Python 模型执行](/zh/design/cpp_framework_python_model_architecture/)、
[图执行与显存复用](/zh/design/graph_mode_design/)以及
[`xllm/python/` 包说明](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/README_zh.md)。

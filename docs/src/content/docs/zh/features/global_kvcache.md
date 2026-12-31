---
title: "全局多级 KV Cache"
sidebar:
  order: 51
---

## 背景

长上下文推理在自回归解码过程中需要持续读取历史 KV Cache。随着模型规模和上下文窗口增长，设备显存容量和带宽会成为主要瓶颈。仅使用 Device Cache 时，即使相同前缀已经被其他请求或其他 xLLM 实例计算过，冷请求仍然需要重新执行 Prefill。

xLLM 将 Device Prefix Cache 扩展为三级缓存：

| 层级 | 用途 | 生命周期 |
|---|---|---|
| Device HBM | 当前 Forward 使用的最低延迟 KV | 设备本地 |
| Host Cache | Pinned CPU 内存中的传输缓冲区和可复用 Host Prefix Cache | xLLM 进程 |
| Global KV Store | 跨 xLLM 进程和重启复用的 KV 对象 | Mooncake 或独立 LMCache 服务 |

请求首先探测 Host Prefix Cache。缺失的完整 Block 可以从 Global KV Store 读取到预分配的 Host Block，再按层恢复到 HBM，从而跳过已命中前缀的重复计算。已完成的 HBM Block 会异步写回 Host，随后写入 Global KV Store。

Scheduler 向共享的 Global KV Store 查询本地缺失的前缀。被选中 DP 的 Worker 在同一 Store 注册各自的 Host 地址并执行 Get 和 Put。普通 Host 副本各自填充；使用共享 Fabric storage 时，每个物理分片只由该 DP 内负责写入它的 Worker 填充。

NPU Python LLM 支持在 eager 和 ACL graph 下使用 Host Cache 与 Global KV Store。GLM 与 Qwen3.5 系列 Python decoder 的 eager prefill 都在消费层读取前等待对应的一组 Host KV。Qwen 的 full attention 和 linear attention 共用这个等待点，后续层的换入可以与前面层的计算重叠。其余 Python 模型和 graph replay 仍保留整批 target/draft reload 依赖。

## 架构

部署中可以包含以下组件：

- **etcd**：注册计算实例并同步服务元数据。
- **xLLM Service**：路由请求并管理 Fused 或 PD 分离实例。
- **KVCacheManager** 管理设备分区。HostKVConnector 负责 Host 的恢复、备份和发布。Store 读取期间，HierarchyCacheConnector 持有请求和预留的 Host 目标页。GlobalKVConnector 负责 Store 读写、读锁和写入快照。
- **HierarchyKVTransfer**：统一注册主模型与 Draft 模型缓存域，创建 Host Cache，并执行 Host↔Device 拷贝。
- **KVCacheStore** 按缓存域和并行分片将逻辑块映射到存储对象。
- **xLLM Worker** 执行推理、Host 和设备间的拷贝，以及针对本地 Host 内存的 Store Get/Put。
- **Global KV Store** 可选择 Mooncake 或 LMCache。

服务级整体架构如下：

![xLLM 全局多级KV Cache](../../assets/globalkvcache_architecture.png)

## 统一缓存域与 Store 键

`HierarchyKVTransfer` 支持注册多个缓存域。普通推理只注册主模型缓存域；投机解码会把主模型和 Draft 模型注册到同一个 Transfer 实例，并共享同一个 Host 传输布局与 `KVCacheStore`：

| 缓存域 | `CacheRole` | Store `key_component` |
|---|---|---|
| 主模型 | `TARGET` | 固定为 `main` |
| 内置 Draft | `DRAFT` | `spec_draft::<algorithm>::embedded` |
| 独立 Draft 模型 | `DRAFT` | `spec_draft::<algorithm>::<目录名>::<规范化路径摘要>` |

每个缓存域使用独立的 xLLM 键。Mooncake 将每个组件存成一个对象。LMCache 把同一页中分片归属一致的组件打包成一个对象，读取后分别校验 xLLM 键摘要。Qwen MTP 的普通注意力页同时包含主模型和 Draft 的 KV。Linear checkpoint 保存每个 TP rank 上的主模型状态。

当前对象键使用 `xllm-kv-v3` 命名空间。概念上由以下字段组成：

```text
非 MLA：xllm-kv-v3 + model_id + key_component + tp_size
                   + block_type + tp_rank + 可选 KV 分片字段
                   + schema_hash + block_hash

MLA：   xllm-kv-v3 + model_id + key_component + mla
                   + block_type + 可选 KV 分片字段
                   + schema_hash + block_hash
```

- `model_id` 是主模型命名空间，主模型和 Draft 模型对象都会包含它。
- `key_component` 区分主模型、投机算法和 Draft 模型来源。
- 非 MLA 缓存使用 `tp_size`、`tp_rank`、`kv_split_size`、`kv_split_rank` 和 `block_type` 隔离不同并行拓扑、Rank、KV 分片和缓存类型。
- MLA KV Cache 使用固定的 `mla` 标识，不包含 `tp_size` 或 `tp_rank`；仅在 `kv_split_size > 1` 时追加 `kv:<kv_split_size>:<kv_split_rank>:` 字段，未分片时保留既有对象键格式。`kv_split_size=1` 时 KV 未切分，所有 Rank 读取同一个对象且只有 TP Rank 0 写入；启用 KV split 后，每个 KV split rank 读写自己的 Store 对象。
- `kv_split_size` 是有效的 KV 分片数，`kv_split_rank` 是当前 Worker 所属的分片编号。配置为 `0` 时有效值沿用 `cp_size`；配置为 `1` 时不切分 KV，`kv_split_rank` 固定为 `0`。
- `schema_hash` 由单个 Block 内各 Tensor 的 role、dtype 和除 Host Block 数量之外的 shape 生成。因此只调整 `host_blocks_factor` 不会改变对象键，但缓存布局变化会自动进入新的键空间。
- `block_hash` 是对应 Token Block 的 128 位内容哈希。

一个逻辑块是否可用取决于该 DP 的所有必需缓存域及分片。Scheduler 对读取结果取交集，在连续命中范围内选择可用的 Linear checkpoint 或完整的滑动窗口，然后发布 Host 前缀。

### KV split 与 Store

KV split 与 Global KV Store 可以同时启用。Store 会把每个逻辑 Block 按 `kv_split_size` 和 `kv_split_rank` 映射到独立的对象键，因此不同 KV shard 不会互相覆盖，也不会把一个 shard 的命中误判为完整 KV。Prefill 从 Store 恢复时，只有本次请求所需的 Worker group 和所有注册缓存域都命中，Block 才会挂载到 Host Prefix Cache。

对 MLA 缓存，未切分时仍由 TP Rank 0 负责写入公共对象；切分后每个 KV shard 由一个副本负责写入自己的对象。对投机解码，主模型和 Draft 模型仍然使用独立的 `key_component`，每个缓存域还会分别按 KV split 拆分，因此缺少任一 Draft shard 都会使对应逻辑 Block 视为未命中。

`kv_split_size` 的可用取值由后端、模型和并行拓扑校验决定。常规 CP 配置下，`K` 应为正数并满足该后端要求（通常为 `cp_size` 的因子）；`0` 表示沿用 `cp_size`，`1` 表示不切分。如果期望不同实例复用同一批 Store 对象，它们必须使用一致的模型身份、缓存布局和有效 split 拓扑；不同 split 拓扑会进入不同键空间，不会交叉命中。

## Block 流转

Fused 实例和 PD 分离中的 Prefill 实例使用完整的 Store 准入、Host 恢复和写回流程。Decode 也保持 Store 开启，用于自身的 Host/Store 写回；但 Decode 的请求准入仍然只探测 Device Prefix。启用投机解码时，下图中的一次逻辑 Block 操作会同时覆盖主模型和 Draft 模型中支持该 `BlockType` 的缓存域。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant A as HierarchyCacheConnector
    participant G as GlobalKVConnector
    participant H as HostKVConnector
    participant W as TP Workers
    participant M as Global KV Store
    S->>A: prefetch
    A->>H: 保留可复用页，列出缺页
    opt Host 存在缺页
        A->>G: 查询缺失区间
        alt Mooncake
            G->>M: BatchIsExist
        else LMCache
            G->>M: Lookup
            G->>M: 用 QueryPrefetchStatus 查询预取结果
        end
        A->>H: 仅为选中范围内的缺页预留空间
        A->>G: 提交写入预留页的读取任务
        G->>W: 读取已确认前缀
        W->>M: 获取所需分片
        M-->>W: 填入预留的 Host 页
        W-->>G: 报告读取结果
        G-->>A: 释放读锁后返回命中结果和 Worker 是否已停止写入
        A->>H: 发布有效前缀，回收未用页或隔离仍可能被写入的页
    end
    S->>H: 为实际批次提交恢复
    H->>W: H2D
    W->>W: Forward 等待其恢复依赖
    H->>W: D2H
    W-->>H: 所有必需分片完成写回
    H->>H: 发布 Host 前缀
    H->>G: write_snapshot
    par 快照在 Put 完成前持有 Host 页
        G->>W: write snapshot
        W->>M: Put
        M-->>W: Put completed
        W-->>G: Release snapshot reference
    and 本地重放
        H->>W: H2D
    end
```

## 投机解码缓存

启用投机解码并配置 Host Cache 时，`SpeculativeWorkerImpl` 会让 Target Worker 和 Draft Worker 复用同一个 `HierarchyKVTransfer`。两个缓存域必须共享同一条 producer stream，注册完成后再统一创建 Host Cache、Host 传输器和 `KVCacheStore`。

统一缓存域带来以下行为：

- G2H 预取同时恢复主模型和 Draft 模型所需的组件。任一必需组件缺失时，该逻辑 Block 都按 miss 处理，避免只恢复主模型而让 Draft 状态不完整。
- H2D 和 D2H 请求会分别生成 `target_mappings` 与 `draft_mappings`，但在同一 `batch_id` 和 Layer Synchronizer 下推进。
- D2H 将两个缓存域复制到 Host。H2G 通过 `KVCacheStore` 按所选后端的对象布局写入快照。
- Draft 键自动包含投机算法和 Draft 来源。更换 Draft 路径会产生新键；若在原路径原地替换权重，应同时更换 `model_id`。

普通非投机推理仍只注册 `main` 缓存域，行为与此前单域 Store 一致。

## PD 分离

在 PD 分离场景中，Global KV Store 准入和 Host→HBM 恢复发生在 **Prefill** 实例。Decode 会在 Prefill 开始前预分配目标 Device Block，并且在请求准入时只探测 Device Prefix Cache；Decode 不会 mount Host alias、从 Store 获取 prefix 或调度 Host→Device 恢复。Decode 仍需开启 Store 并配置 Host Cache 容量，用于自身的写回流程。

```mermaid
sequenceDiagram
    autonumber

    participant Client as Client / xLLM Service
    participant PSched as PREFILL Scheduler
    participant PBlock as PREFILL BlockManager
    participant PWorker as PREFILL Workers
    participant Store as Global KV Store
    participant Host as PREFILL Host Cache
    participant PHBM as PREFILL HBM
    participant DService as DECODE Service / Scheduler
    participant DBlock as DECODE BlockManager
    participant KVTransfer as PD KV Transfer（Mooncake）
    participant DHBM as DECODE HBM

    rect rgb(235, 245, 255)
        Note over Client,PHBM: 阶段一：PREFILL admission 与 Store 恢复

        Client->>PSched: add_request(request, decode_address)
        PSched->>PBlock: prefetch_from_storage(request)
        PBlock->>Store: 查询 Host 缺失区间
        PBlock->>PWorker: Read available prefix
        PWorker->>Store: Get required shards
        Store-->>Host: 填充各必需分片
        PBlock->>PBlock: 校验命中范围并发布 Host 前缀
        PBlock-->>PSched: Prefetch 完成
        PSched->>PSched: enqueue_ready_request → PREFILL dispatch queue
    end

    rect rgb(250, 240, 255)
        Note over PSched,DHBM: 阶段二：先在 DECODE 预分配目标 blocks

        PSched->>DService: AddNewRequests(prompt metadata)
        DService->>DBlock: reserve_pd_receive(DECODE sequence)
        DBlock->>DHBM: 仅探测 Device Prefix Cache
        DBlock->>DHBM: 为未命中部分分配 Device blocks
        Note over Store,DBlock: DECODE 准入不获取 Host/Store prefix，也不安排 H2D restore<br/>Store 仍为 DECODE 写回保持开启
        DBlock-->>DService: allocation success
        DService->>DService: 收集 D block IDs + remote_shared_num
        DService-->>PSched: allocation response

        PSched->>PSched: 保存 TransferKVInfo
        PSched->>PSched: transfer cursor 跳过 D-side shared prefix
        PSched->>PSched: request 写入 PREFILL request_queue
    end

    rect rgb(240, 255, 240)
        Note over PSched,DHBM: 阶段三：PREFILL Forward 与 P→D KV 传输

        PSched->>PBlock: allocate PREFILL sequence
        PBlock->>Host: 使用已 mount 的 Store/Host prefix
        PBlock->>PHBM: 分配 Device blocks
        PBlock->>PBlock: 构建 Host→HBM restore plan
        PSched->>PBlock: transfer_blocks(batches)
        PBlock->>PWorker: 注册 H2D plan + batch_id
        PSched->>PWorker: PREFILL Forward
        Note over PWorker,PHBM: Forward 按 batch_id 挂载 LayerSynchronizer<br/>并等待所需的 H2D events

        alt PUSH
            PWorker->>KVTransfer: push_kv_blocks_async(P local → D remote)
            Note over PWorker,KVTransfer: 与 PREFILL 按 layer 同步推进<br/>并跳过 D-side shared blocks
            KVTransfer->>PHBM: 读取已计算的 PREFILL KV
            KVTransfer->>DHBM: Push 到预分配的 Decode blocks
            PWorker->>PWorker: Forward 返回前等待 KV push 完成
            PWorker-->>PSched: Forward output / first token

            PSched->>DService: FirstGeneration(token, mode=PUSH)
            DService->>DService: append first token，不执行 PULL
            DService->>DService: enqueue Decode request
            DService-->>PSched: FirstGeneration success
        else PULL
            PWorker-->>PSched: Forward output / first token
            PSched->>DService: FirstGeneration(token + P source metadata, mode=PULL)
            DService->>KVTransfer: pull_kv_blocks(P source → D destination)
            KVTransfer->>PHBM: 读取 PREFILL KV
            KVTransfer->>DHBM: 写入 Decode blocks / recurrent state
            KVTransfer-->>DService: pull success
            DService->>DService: pull 成功后才 enqueue Decode request
            DService-->>PSched: FirstGeneration success
        end

        PSched->>PBlock: FirstGeneration 成功后 cache_prefill_blocks
        PSched->>PBlock: deallocate PREFILL sequence
        Note over PBlock,Store: PREFILL 随后走通用异步 D2H→Host→Store 写回流程
    end

    rect rgb(255, 245, 235)
        Note over DService,DHBM: 阶段四：DECODE 执行

        DService->>DHBM: Decode Forward 使用 Device blocks
        DService-->>Client: Token stream
    end
```

调度路径通过 `kv_cache_transfer_mode` 支持 `PUSH` 和 `PULL`。Prefill 和 Decode 选择同一个 Store 后端。使用 Mooncake 时，为两个角色设置不重叠的 `kv_store_config.local_hostname` 基础端口区间。使用 LMCache 时，两个角色指向同一服务发现地址。

## 部署

### kv_store_config

不传此参数时关闭 Global KV Store。启用时设置 `--enable_prefix_cache=true` 和大于 1 的 `--host_blocks_factor`，并用一个 JSON 对象替换 `--enable_kvcache_store` 和各个 `--store_*` 参数。配置文件中使用嵌套对象。命令行传入的对象整体覆盖文件中的对象。

| 字段 | 含义 |
|---|---|
| `backend` | 默认 `mooncake`，也可选 `lmcache` |
| `endpoint` | 必填。填写 Mooncake master 地址、etcd 高可用入口或 LMCache HTTP 服务发现地址。LMCache 使用 `host:port` 格式 |
| `protocol`、`rdma_devices` | 传输协议默认 `tcp`。选用 `rdma` 时可指定以逗号分隔的 Host HCA 列表 |
| `local_hostname`、`metadata_server` | Mooncake 客户端地址和元数据服务地址 |
| `max_inflight_lookups` | 仅 LMCache 使用。每个调度器可同时查询并持有读锁的前缀数上限，取正整数，默认 128 |

在 Fabric Host KV 使用 HugeTLB 大页且传输协议为 Host RDMA 时，启动 xLLM 前在推理端设置 `RDMAV_HUGEPAGES_SAFE=1`。这样 [libibverbs](https://man7.org/linux/man-pages/man3/ibv_fork_init.3.html) 注册 Host 内存时会识别实际页大小。

### LMCache

所有实例填同一个 HTTP 地址 `host:port`，省略 `http://`。

```bash
--enable_prefix_cache=true --host_blocks_factor=4 \
--kv_store_config='{"backend":"lmcache","endpoint":"cache:8080"}'
```

#### 启动 LMCache 服务

昇腾镜像需包含 LMCache 和 LMCache-Ascend v0.5.9、Mooncake Transfer Engine。在存储端分别启动两个进程，`CACHE_HOST` 填 Worker 可达的存储 IP，`/data` 挂载支持直接 I/O 的可写卷。

```bash
lmcache coordinator --host 127.0.0.1 --port 8090 --chunk-size 128 &

MC_TE_PROTOCOL=tcp MC_FORCE_TCP=1 MC_TCP_BIND_ADDRESS="$CACHE_HOST" \
lmcache server --host "$CACHE_HOST" --port 5555 --http-host "$CACHE_HOST" --http-port 8080 \
  --coordinator-url http://127.0.0.1:8090 --coordinator-advertise-ip "$CACHE_HOST" \
  --p2p-rpc-port 5556 --p2p-advertise-url "$CACHE_HOST:5557" --p2p-transfer-engine mooncake_te \
  --transport grpc --grpc-server-mode sync --supported-transfer-mode engine_driven \
  --chunk-size 128 --hash-algorithm blake3 --l1-size-gb 12 --no-l1-use-lazy --eviction-policy LRU \
  --l2-adapter '{"type":"fs_native","base_path":"/data","use_odirect":true}'
```

- 同机可加 `--shm-name global_kv`，与 Worker 共享 IPC 命名空间，`/dev/shm` 须容纳 L1。
- 使用 Host RDMA 时，两端开放 verbs 设备，服务端将 TCP 环境变量换为 `MC_TE_PROTOCOL=rdma`、`MC_TE_DEVICE` 和 `MC_GID_INDEX`，xLLM 配置 `"protocol":"rdma"`。

#### 多盘部署

多个 `fs_native` 默认写副本。分盘用单个 [NIXL POSIX](https://github.com/LMCache/LMCache/blob/v0.5.9/docs/source/mp/l2_storage/nixl_native.rst) 适配器。首次写入前将 `/data/index/00` 至 `ff` 的 256 个目录用软链接轮流指向各卷的子目录，重启时保持映射。用下列参数替换 `fs_native`。

```bash
--l2-adapter '{"type":"nixl_native","backend":"POSIX","num_workers":8,"backend_params":{"file_path":"/data/index","use_direct_io":"true","shard_dirs":"true"}}'
```

### Mooncake 前置条件

- 编译并安装 [xLLM](/zh/getting_started/quick_start/)。
- 使用服务路由或 PD 分离时，安装 [xLLM Service](/zh/xllm_service/getting_started/)。
- 编译或安装 Mooncake Store 的 `mooncake_master` 和 `mooncake_client`。
- 预留足够的 Host 内存。Mooncake Store 要求 `--enable_prefix_cache=true` 且 `--host_blocks_factor > 1`。

如果缺少 Mooncake 依赖或所需的 Go 工具链，请先使用 root 权限安装，再执行构建：

```bash
sudo bash -c 'cd third_party/Mooncake && bash dependencies.sh -y'
```

构建 xLLM 和随仓库提供的 Mooncake 二进制时，默认启用 Mooncake etcd 高可用后端：

```bash
MAX_JOBS=32 SKIP_EXPORT=1 \
  python setup.py build --device npu
cmake --build build/cmake.linux-aarch64-cpython-311 \
  --target mooncake_master mooncake_client -j32
```

可直接复用的 HA master、独立 Store client 和 xLLM 参数脚本位于 `scripts/kvcache_store/`。

### 启动最小 Mooncake Store

下面的 TCP 示例使用 Mooncake P2P handshake，因此不需要额外启动 Transfer Engine metadata service：

```bash
export MC_STORE_CLUSTER_ID=xllm-mooncake

mooncake_master \
  --rpc_address=0.0.0.0 \
  --rpc_port=50051
```

至少启动一个持有存储资源的 Store client：

```bash
mooncake_client \
  --host=0.0.0.0:50053 \
  --port=50052 \
  --global_segment_size=4GB \
  --master_server_address=127.0.0.1:50051 \
  --metadata_server=P2PHANDSHAKE \
  --protocol=tcp
```

### 启动 Mooncake Store 高可用集群

先启动可供所有 Mooncake master 访问的 etcd 集群。然后在每个 master 节点启动一个实例；所有实例使用相同的 etcd endpoints 和 `cluster_id`，但 `rpc_address` 必须是各自可达的地址：

```bash
mooncake_master \
  --enable_ha=true \
  --ha_backend_type=etcd \
  --ha_backend_connstring="10.0.0.1:2379;10.0.0.2:2379;10.0.0.3:2379" \
  --cluster_id=xllm-mooncake \
  --rpc_address=10.0.1.11 \
  --rpc_port=50051
```

Store client 和 xLLM 不再绑定单个 master 地址，而是通过 etcd 自动发现并跟随当前 leader：

```bash
export MC_STORE_CLUSTER_ID=xllm-mooncake
MOONCAKE_HA_ENTRY='etcd://10.0.0.1:2379;10.0.0.2:2379;10.0.0.3:2379'

mooncake_client \
  --host=0.0.0.0:50053 \
  --port=50052 \
  --global_segment_size=4GB \
  --master_server_address="${MOONCAKE_HA_ENTRY}" \
  --metadata_server=P2PHANDSHAKE \
  --protocol=tcp

xllm serve /path/to/model \
  --enable_prefix_cache=true \
  --host_blocks_factor=4 \
  --kv_store_config='{"backend":"mooncake","endpoint":"'"${MOONCAKE_HA_ENTRY}"'","metadata_server":"P2PHANDSHAKE","local_hostname":"127.0.0.1:12345"}'
```

`kv_store_config.endpoint` 的 `etcd://` 前缀用于选择 HA leader-discovery 后端；后面的 endpoint 列表不带 `http://` 前缀。自定义 `cluster_id` 时，所有 Mooncake master、Store client 和 xLLM 进程都必须使用相同的 `MC_STORE_CLUSTER_ID`。

### 启动 etcd 与 xLLM Service

服务路由和 PD 分离需要该步骤；单独启动 Fused xLLM 时不要求使用 xLLM Service：

```bash
./etcd \
  --listen-peer-urls=http://0.0.0.0:10999 \
  --listen-client-urls=http://0.0.0.0:10998
```

```bash
xllm-service \
  --etcd_addr=127.0.0.1:10998 \
  --http_server_port=28888 \
  --rpc_server_port=28889 \
  --tokenizer_path=/path/to/tokenizer_config_dir/
```

### Fused xLLM 示例

```bash
xllm serve /path/to/model \
  --model_id=my-model-revision-v1 \
  --enable_prefix_cache=true \
  --host_blocks_factor=4 \
  --kv_store_config='{"backend":"mooncake","endpoint":"127.0.0.1:50051","metadata_server":"P2PHANDSHAKE","local_hostname":"127.0.0.1:12345"}' \
  --prefetch_batch_size=8 \
  --prefetch_timeout=30000
```

Worker 的 Store 客户端端口为 `kv_store_config.local_hostname` 的基础端口加 Worker rank。Scheduler 的查询客户端使用 Worker 端口范围之后的第一个端口。

使用 RDMA 时，设置 `"protocol":"rdma"`。可通过 `"rdma_devices":"mlx5_0,mlx5_1"` 为 xLLM Store client 指定 HCA，留空则由 Mooncake 自动发现。初始化失败仍按 RDMA 失败处理，不会回退到 TCP。xLLM 不读取 `DEVICE_NAMES`；独立 `mooncake_client` 使用自身的 `--device_names` 参数。

启用投机解码时不需要额外配置 Draft Store namespace。xLLM 会自动为 Draft 缓存生成独立的 `key_component`。未设置 `--model_id` 时，xLLM 会使用模型路径的末级名称；生产环境仍建议显式提供稳定且能标识模型版本的 `--model_id`。

### PD 分离示例

两个角色都需要正常配置 [PD 分离](/zh/features/disagg_pd/)参数并开启 Store。Prefill 和 Decode 必须使用不同的 `kv_store_config.local_hostname` 基础端口：

```bash
xllm serve /path/to/model \
  --enable_disagg_pd=true \
  --instance_role=PREFILL \
  --kv_cache_transfer_mode=PUSH \
  --enable_prefix_cache=true \
  --host_blocks_factor=4 \
  --kv_store_config='{"backend":"mooncake","endpoint":"127.0.0.1:50051","metadata_server":"P2PHANDSHAKE","local_hostname":"127.0.0.1:12345"}'
```

如果 Prefill 使用的后端和模型支持 KV split，可以在同一命令中加入例如下面的并行配置：

```text
--cp_size=4 \
--kv_split_size=2
```

这里的 `2` 表示 KV 在两个 split rank 间分片；每个 shard 会使用独立的 Store key。Decode 端是否启用 KV split 以及使用何种拓扑，取决于其自身的后端和模型支持情况；若拓扑不同，将使用不同的 Store key 空间。

Decode 使用不同的本地 endpoint 区间开启 Store：

```bash
xllm serve /path/to/model \
  --enable_disagg_pd=true \
  --instance_role=DECODE \
  --kv_cache_transfer_mode=PUSH \
  --enable_prefix_cache=true \
  --host_blocks_factor=4 \
  --kv_store_config='{"backend":"mooncake","endpoint":"127.0.0.1:50051","metadata_server":"P2PHANDSHAKE","local_hostname":"127.0.0.1:13345"}'
```

所有 `KVCacheStoreConfig` 参数参见 [CLI 参数说明](/zh/cli_reference/)。

## 正确性与运维说明

- 同一逻辑块的所有必需缓存域和分片均读取成功后，该块才参与 Host 命中计算。
- `prefetch_timeout` 到期后会停止下发新的预取 batch，但请求准入仍会等待在途 Get 完成；`0` 表示无限等待。
- H2D registration 不等待物理拷贝。Forward 通过 `batch_id` 挂载 `LayerSynchronizer`，并在对应计算层等待；Scheduler 不会收到 H2D-complete 回调。
- 写回时，Host Prefix 是否发布只取决于所有参与 Worker 的 D2H 是否成功。Mooncake `BatchPut` 是 best-effort；Store 部分写入失败只记录日志，不会使已经成功的 Host copy 失效。
- Put 按对象键去重。同一批次内每个对象只写一次，已存在对象也计入成功。
- 当前 Store 键版本为 `xllm-kv-v3`。Host Block 容量不参与 `schema_hash`，但 Tensor role、dtype、单 Block shape、TP 拓扑、`kv_split_size`、`kv_split_rank`、`BlockType` 和缓存域身份都会隔离键空间。有效 `kv_split_size` 为 1 时保持既有 Store 对象兼容；大于 1 时使用独立键空间。默认值 0 沿用 `cp_size`，因此 `cp_size > 1` 的实例升级后不会命中旧的未分片键，将重新写入分片对象。
- 权重内容本身不会自动进入对象键。每次主模型或 Draft 模型权重、量化方式或其他可能影响 KV 数值的配置变化时，都应使用新的 `model_id`，并按需轮换或清理旧 Store namespace。
- Prefill 和 Decode 在同机运行时使用不同的 Store 客户端端口。

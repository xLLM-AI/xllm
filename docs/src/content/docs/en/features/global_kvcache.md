---
title: "Global Multi-Level KV Cache"
sidebar:
  order: 51
---

## Background

Long-context inference repeatedly reads historical KV cache during autoregressive decoding. As model sizes and context windows grow, device memory capacity and bandwidth become major constraints. A device-only cache also makes a cold request recompute a prefix even when the same prefix was produced by an earlier request or another xLLM instance.

xLLM extends the device prefix cache into a three-level hierarchy:

| Tier | Purpose | Lifetime |
|---|---|---|
| Device HBM | Lowest-latency KV used by the current forward pass | Device-local |
| Host cache | Pinned CPU-memory staging and reusable host prefix cache | xLLM process |
| Global KV Store | KV shared across xLLM processes and restarts | Mooncake or an independent LMCache server |

A request first checks the Host prefix cache. Missing full blocks can be fetched from Global KV Store into preallocated Host blocks, restored to HBM layer by layer, and reused without recomputing the matched prefix. Completed HBM blocks are asynchronously copied back to Host memory and then written to Global KV Store.

The scheduler looks up the missing prefix in the shared Global KV Store. The workers of the selected DP group register their local Host memory with that Store and perform the Get and Put operations. Ordinary Host replicas each receive their own copy. For shared Fabric storage, only the worker that owns a component writes its physical Host shard during a Get.

NPU Python LLMs can use Host Cache and Global KV Store with eager execution and ACL graphs. During eager prefill, GLM and the Qwen3.5-family Python decoder wait for each Host KV copy group at the layer that reads it. Qwen waits before both full attention and linear attention, so later layers can reload while earlier layers compute. Other Python models and graph replay retain whole-batch target/draft reload dependencies.

## Architecture

The deployment can contain the following components:

- **etcd**: Registers compute instances and synchronizes service metadata.
- **xLLM Service**: Routes requests and manages fused or disaggregated Prefill/Decode instances.
- **KVCacheManager** manages device partitions. HostKVConnector handles Host restores, write-back and publication. HierarchyCacheConnector retains the request and reserved Host pages during Store reads. GlobalKVConnector manages Store I/O, read locks and write snapshots.
- **HierarchyKVTransfer**: Registers target and draft cache domains, creates Host caches, and performs Host-to-Device and Device-to-Host copies.
- **KVCacheStore** maps each logical block to Store objects by cache domain and parallel shard.
- **xLLM Worker** executes inference, Host-to-device and device-to-Host copies, and Store Get/Put on local Host memory.
- **Global KV Store** provides shared storage through Mooncake or LMCache.

The service-level architecture is shown below:

![xLLM Global Multi-Level KV Cache](../../assets/globalkvcache_architecture.png)

## Unified Cache Domains and Store Keys

`HierarchyKVTransfer` supports multiple registered cache domains. Normal inference registers only the target-model domain. Speculative decoding registers the target and draft models with the same transfer instance so they share one Host-transfer layout and one `KVCacheStore`:

| Cache domain | `CacheRole` | Store `key_component` |
|---|---|---|
| Target model | `TARGET` | Fixed to `main` |
| Embedded draft | `DRAFT` | `spec_draft::<algorithm>::embedded` |
| Separate draft model | `DRAFT` | `spec_draft::<algorithm>::<directory-name>::<normalized-path-digest>` |

Each cache domain has its own xLLM key. Mooncake stores each component in a separate object. LMCache packs components with the same shard ownership into one object per page and checks each component against its xLLM key digest. A Qwen MTP attention page holds both target and draft KV. A Linear checkpoint contains the target state on each TP rank.

The current object-key namespace is `xllm-kv-v3`. Conceptually, a key contains the following fields:

```text
Non-MLA: xllm-kv-v3 + model_id + key_component + tp_size
                      + block_type + tp_rank + optional KV split fields
                      + schema_hash + block_hash

MLA:     xllm-kv-v3 + model_id + key_component + mla
                      + block_type + optional KV split fields
                      + schema_hash + block_hash
```

- `model_id` is the target-model namespace and is included in both target and draft objects.
- `key_component` separates the target model, speculative algorithm, and draft-model source.
- Non-MLA caches use `tp_size`, `tp_rank`, `kv_split_size`, `kv_split_rank`, and `block_type` to isolate different parallel topologies, ranks, KV shards, and cache types.
- MLA KV cache uses a fixed `mla` marker and contains neither `tp_size` nor `tp_rank`. The `kv:<kv_split_size>:<kv_split_rank>:` field is appended only when `kv_split_size > 1`; unsharded caches keep the existing object-key format. With `kv_split_size=1` the KV is not split: every rank reads the same object and only TP rank 0 writes. When KV split is enabled, each KV split rank reads and writes its own Store object.
- `kv_split_size` is the effective number of KV shards and `kv_split_rank` is the shard index of the current worker. When set to `0`, the effective value follows `cp_size`; when set to `1`, KV is not split and `kv_split_rank` is pinned to `0`.
- `schema_hash` is derived from each tensor's role, dtype, and per-block shape, excluding the number of Host blocks. Changing only `host_blocks_factor` therefore does not change object keys, while a cache-layout change automatically selects a new key space.
- `block_hash` is the 128-bit content hash of the corresponding token block.

A logical block requires successful reads of all required domains and shards for its DP group. The scheduler intersects the results, selects a valid linear checkpoint or complete sliding window within the continuous prefix and publishes the accepted Host blocks.

### KV split and Store

KV split and Global KV Store can be enabled at the same time. The Store maps each logical block to an independent object key by `kv_split_size` and `kv_split_rank`, so different KV shards never overwrite each other and a hit on a single shard is never mistaken for a complete KV. When Prefill restores from the Store, a block is mounted into the Host Prefix Cache only when the worker group required by this request and all registered cache domains hit.

For MLA caches, the shared object is still written by TP rank 0 when unsharded; once sharded, each KV shard is written by one replica that owns it. For speculative decoding, the target and draft models still use separate `key_component` values, and each cache domain is further split by KV split, so a missing draft shard makes the corresponding logical block a miss.

The allowed `kv_split_size` values are validated by the backend, model, and parallel topology. Under a normal CP configuration, `K` must be positive and satisfy the backend's requirement (typically a divisor of `cp_size`); `0` follows `cp_size` and `1` disables splitting. To reuse the same Store objects across instances, they must use an identical model identity, cache layout, and effective split topology; different split topologies enter different key spaces and never cross-hit.

## Block Lifecycle

Fused instances and the Prefill side of disaggregated PD use the complete Store admission, Host restore, and write-back path. Decode keeps Store enabled for its Host/Store write-back path, while its request-admission path remains Device-prefix-only. With speculative decoding enabled, each logical block operation in the following diagram covers every target or draft cache domain that supports its `BlockType`.

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant A as HierarchyCacheConnector
    participant G as GlobalKVConnector
    participant H as HostKVConnector
    participant W as TP Workers
    participant M as Global KV Store
    S->>A: prefetch
    A->>H: Pin reusable pages and identify gaps
    opt Missing Host pages
        A->>G: Look up missing ranges
        alt Mooncake
            G->>M: BatchIsExist
        else LMCache
            G->>M: Lookup
            G->>M: QueryPrefetchStatus until ready
        end
        A->>H: Reserve only the selected missing pages
        A->>G: Submit reads for reserved pages
        G->>W: Get confirmed prefix
        W->>M: Get required shards
        M-->>W: Fill reserved Host pages
        W-->>G: Report completed reads
        G-->>A: Return hits and worker quiescence after releasing read locks
        A->>H: Publish the valid prefix, release unused pages or quarantine unconfirmed writes
    end
    S->>H: Submit restore for admitted batch
    H->>W: H2D
    W->>W: Forward waits for its restore dependency
    H->>W: D2H
    W-->>H: All required shards saved
    H->>H: Publish Host prefix
    H->>G: write_snapshot
    par Snapshot holds Host pages through Put
        G->>W: write snapshot
        W->>M: Put
        M-->>W: Put completed
        W-->>G: Release snapshot reference
    and Local replay
        H->>W: H2D
    end
```

## Speculative-Decoding Cache

When speculative decoding and the Host cache are enabled, `SpeculativeWorkerImpl` makes the target and draft workers reuse one `HierarchyKVTransfer`. Both cache domains must share the same producer stream. After registration is finalized, xLLM creates their Host caches, Host-transfer implementation, and `KVCacheStore` together.

The unified cache domains have the following behavior:

- G2H prefetch restores both target and draft components. If a required component is missing, the logical block is treated as a miss so xLLM never restores an incomplete draft state.
- H2D and D2H requests create separate `target_mappings` and `draft_mappings`, but advance under the same `batch_id` and layer synchronizer.
- D2H copies both cache domains to Host. H2G writes a snapshot through `KVCacheStore` using the selected backend’s object layout.
- Draft keys automatically include the speculative algorithm and draft source. Changing the draft path selects new keys. If weights are replaced in place at the same path, change `model_id` as well.

Normal non-speculative inference still registers only the `main` cache domain and retains the previous single-domain behavior.

## Disaggregated PD

In disaggregated PD, Global KV Store admission and Host-to-HBM restore run on the **Prefill** instance. The Decode instance allocates destination Device blocks before Prefill starts and only probes its Device Prefix Cache during admission; it does not mount Host aliases, fetch a prefix from Store, or schedule Host-to-Device restoration. Decode still enables Store and Host cache capacity for its write-back path.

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
    participant KVTransfer as PD KV Transfer (Mooncake)
    participant DHBM as DECODE HBM

    rect rgb(235, 245, 255)
        Note over Client,PHBM: Phase 1: PREFILL admission and Store restore

        Client->>PSched: add_request(request, decode_address)
        PSched->>PBlock: prefetch_from_storage(request)
        PBlock->>Store: Look up missing Host ranges
        PBlock->>PWorker: Read available prefix
        PWorker->>Store: Get required shards
        Store-->>Host: Fill required shards
        PBlock->>PBlock: Validate hits and publish Host prefix
        PBlock-->>PSched: Prefetch complete
        PSched->>PSched: enqueue_ready_request to PREFILL dispatch queue
    end

    rect rgb(250, 240, 255)
        Note over PSched,DHBM: Phase 2: allocate Decode destinations first

        PSched->>DService: AddNewRequests(prompt metadata)
        DService->>DBlock: reserve_pd_receive(DECODE sequence)
        DBlock->>DHBM: Probe Device Prefix Cache only
        DBlock->>DHBM: Allocate blocks for the missing suffix
        Note over Store,DBlock: DECODE admission does not fetch Host/Store prefix or schedule H2D restore<br/>Store remains enabled for DECODE write-back
        DBlock-->>DService: Allocation success
        DService->>DService: Collect D block IDs and remote_shared_num
        DService-->>PSched: Allocation response

        PSched->>PSched: Save TransferKVInfo
        PSched->>PSched: Advance transfer cursor past D-side shared prefix
        PSched->>PSched: Enqueue request into PREFILL request_queue
    end

    rect rgb(240, 255, 240)
        Note over PSched,DHBM: Phase 3: PREFILL forward and P-to-D KV transfer

        PSched->>PBlock: Allocate PREFILL sequence
        PBlock->>Host: Use mounted Store/Host prefix
        PBlock->>PHBM: Allocate Device blocks
        PBlock->>PBlock: Build Host-to-HBM restore plan
        PSched->>PBlock: transfer_blocks(batches)
        PBlock->>PWorker: Register H2D plan and batch_id
        PSched->>PWorker: PREFILL Forward
        Note over PWorker,PHBM: Forward attaches LayerSynchronizer by batch_id<br/>and waits for the required H2D events

        alt PUSH
            PWorker->>KVTransfer: push_kv_blocks_async(P local to D remote)
            Note over PWorker,KVTransfer: Transfer advances layer by layer with PREFILL<br/>and skips D-side shared blocks
            KVTransfer->>PHBM: Read computed PREFILL KV
            KVTransfer->>DHBM: Push into preallocated Decode blocks
            PWorker->>PWorker: Wait for KV push before returning Forward
            PWorker-->>PSched: Forward output / first token

            PSched->>DService: FirstGeneration(token, mode=PUSH)
            DService->>DService: Append first token without PULL
            DService->>DService: Enqueue Decode request
            DService-->>PSched: FirstGeneration success
        else PULL
            PWorker-->>PSched: Forward output / first token
            PSched->>DService: FirstGeneration(token + P source metadata, mode=PULL)
            DService->>KVTransfer: pull_kv_blocks(P source to D destination)
            KVTransfer->>PHBM: Read PREFILL KV
            KVTransfer->>DHBM: Write Decode blocks and recurrent state
            KVTransfer-->>DService: Pull success
            DService->>DService: Enqueue only after pull succeeds
            DService-->>PSched: FirstGeneration success
        end

        PSched->>PBlock: cache_prefill_blocks after FirstGeneration succeeds
        PSched->>PBlock: Deallocate PREFILL sequence
        Note over PBlock,Store: PREFILL then uses the common asynchronous D2H-to-Host-to-Store write-back path
    end

    rect rgb(255, 245, 235)
        Note over DService,DHBM: Phase 4: DECODE execution

        DService->>DHBM: Decode Forward uses Device blocks
        DService-->>Client: Token stream
    end
```

The scheduler supports `PUSH` and `PULL` through `kv_cache_transfer_mode`. Use the same Store backend on Prefill and Decode. For Mooncake, set disjoint `kv_store_config.local_hostname` base-port ranges. For LMCache, point both roles at the same discovery endpoint.

## Deployment

### kv_store_config

Omit this option to disable Global KV Store. To enable it, set `--enable_prefix_cache=true`, choose `--host_blocks_factor` greater than 1 and pass one JSON object. This replaces `--enable_kvcache_store` and the individual `--store_*` flags. In a configuration file use a nested object. A command-line object overrides the entire file object.

| Field | Meaning |
|---|---|
| `backend` | `mooncake` (default) or `lmcache` |
| `endpoint` | Required. Mooncake master or etcd HA entry, or LMCache HTTP discovery address in `host:port` form |
| `protocol`, `rdma_devices` | `tcp` (default) or `rdma`, with an optional comma-separated list of Host HCAs for RDMA |
| `local_hostname`, `metadata_server` | Mooncake client address and metadata service |
| `max_inflight_lookups` | LMCache only. Positive per-scheduler limit on outstanding prefixes, default 128 |

When using Host RDMA with Fabric Host KV on HugeTLB pages, set `RDMAV_HUGEPAGES_SAFE=1` in the xLLM environment before launch. This lets [libibverbs](https://man7.org/linux/man-pages/man3/ibv_fork_init.3.html) account for the actual page size when registering Host memory.

### LMCache

Point all instances at the same HTTP `host:port` without `http://`.

```bash
--enable_prefix_cache=true --host_blocks_factor=4 \
--kv_store_config='{"backend":"lmcache","endpoint":"cache:8080"}'
```

#### Start the LMCache service

Use an Ascend image with LMCache and LMCache-Ascend v0.5.9 and Mooncake Transfer Engine. Run both processes on the storage host. Set `CACHE_HOST` to its reachable IP and mount a writable direct-I/O volume at `/data`.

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

- For local Workers, add `--shm-name global_kv`, share the IPC namespace and size `/dev/shm` for L1.
- For Host RDMA, expose verbs devices on both sides. Replace the TCP settings with `MC_TE_PROTOCOL=rdma`, `MC_TE_DEVICE` and `MC_GID_INDEX`. Set `"protocol":"rdma"` in xLLM.

#### Multiple volumes

Multiple `fs_native` adapters replicate writes by default. To distribute objects, use one [NIXL POSIX](https://github.com/LMCache/LMCache/blob/v0.5.9/docs/source/mp/l2_storage/nixl_native.rst) adapter. Before writing, symlink the 256 directories `/data/index/00` through `ff` round-robin to subdirectories on the volumes. Preserve the mapping across restarts. Use this option in place of `fs_native`.

```bash
--l2-adapter '{"type":"nixl_native","backend":"POSIX","num_workers":8,"backend_params":{"file_path":"/data/index","use_direct_io":"true","shard_dirs":"true"}}'
```

### Mooncake prerequisites

- Build and install [xLLM](/en/getting_started/quick_start/).
- Install [xLLM Service](/en/xllm_service/getting_started/) when service routing or disaggregated PD is required.
- Build or install the Mooncake Store `mooncake_master` and `mooncake_client` binaries.
- Reserve enough Host memory. Mooncake Store requires `--enable_prefix_cache=true` and `--host_blocks_factor > 1`.

If Mooncake dependencies or the required Go toolchain are missing, install them with root privileges before building:

```bash
sudo bash -c 'cd third_party/Mooncake && bash dependencies.sh -y'
```

Mooncake's etcd-backed high availability backends are enabled by default when building xLLM and the bundled Mooncake binaries:

```bash
MAX_JOBS=32 SKIP_EXPORT=1 \
  python setup.py build --device npu
cmake --build build/cmake.linux-aarch64-cpython-311 \
  --target mooncake_master mooncake_client -j32
```

Ready-to-use HA master, independent Store client, and xLLM argument scripts are available under `scripts/kvcache_store/`.

### Start a Minimal Mooncake Store

The following TCP example uses Mooncake's P2P handshake, so no separate Transfer Engine metadata service is required:

```bash
export MC_STORE_CLUSTER_ID=xllm-mooncake

mooncake_master \
  --rpc_address=0.0.0.0 \
  --rpc_port=50051
```

Start at least one resource-owning Store client:

```bash
mooncake_client \
  --host=0.0.0.0:50053 \
  --port=50052 \
  --global_segment_size=4GB \
  --master_server_address=127.0.0.1:50051 \
  --metadata_server=P2PHANDSHAKE \
  --protocol=tcp
```

### Start a High-Availability Mooncake Store Cluster

First start an etcd cluster reachable by every Mooncake master. Then start one master instance on each master node. All instances use the same etcd endpoints and `cluster_id`, while `rpc_address` must identify the reachable address of that specific instance:

```bash
mooncake_master \
  --enable_ha=true \
  --ha_backend_type=etcd \
  --ha_backend_connstring="10.0.0.1:2379;10.0.0.2:2379;10.0.0.3:2379" \
  --cluster_id=xllm-mooncake \
  --rpc_address=10.0.1.11 \
  --rpc_port=50051
```

Store clients and xLLM use etcd to discover and follow the current leader instead of binding to one master address:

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

The `etcd://` prefix in `kv_store_config.endpoint` selects the HA leader-discovery backend. Do not add `http://` to the endpoint list after that prefix. When using a custom `cluster_id`, every Mooncake master, Store client, and xLLM process must use the same `MC_STORE_CLUSTER_ID`.

### Start etcd and xLLM Service

This step is required for service routing and disaggregated PD, but not for a standalone fused xLLM process:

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

### Fused xLLM Example

```bash
xllm serve /path/to/model \
  --model_id=my-model-revision-v1 \
  --enable_prefix_cache=true \
  --host_blocks_factor=4 \
  --kv_store_config='{"backend":"mooncake","endpoint":"127.0.0.1:50051","metadata_server":"P2PHANDSHAKE","local_hostname":"127.0.0.1:12345"}' \
  --prefetch_batch_size=8 \
  --prefetch_timeout=30000
```

The Worker Store endpoints use the port in `kv_store_config.local_hostname` plus the Worker rank. The scheduler lookup client uses the next port after those Worker ports.

For RDMA, set `"protocol":"rdma"`. Use `"rdma_devices":"mlx5_0,mlx5_1"` to select HCAs for the xLLM Store client, or leave it empty for Mooncake auto-discovery. Initialization failures remain RDMA failures and never fall back to TCP. xLLM does not read `DEVICE_NAMES`; the standalone `mooncake_client` uses its own `--device_names` option.

Speculative decoding does not require a separate draft Store namespace. xLLM automatically generates a distinct `key_component` for the draft cache. If `--model_id` is omitted, xLLM uses the final component of the model path; production deployments should still provide a stable `--model_id` that identifies the model version.

### Disaggregated PD Example

Use the normal [Disaggregated PD](/en/features/disagg_pd/) flags and enable Store on both roles. Use different `kv_store_config.local_hostname` base ports for Prefill and Decode:

```bash
xllm serve /path/to/model \
  --enable_disagg_pd=true \
  --instance_role=PREFILL \
  --kv_cache_transfer_mode=PUSH \
  --enable_prefix_cache=true \
  --host_blocks_factor=4 \
  --kv_store_config='{"backend":"mooncake","endpoint":"127.0.0.1:50051","metadata_server":"P2PHANDSHAKE","local_hostname":"127.0.0.1:12345"}'
```

If the backend and model used by Prefill support KV split, the same command can include a parallel configuration such as:

```text
--cp_size=4 \
--kv_split_size=2
```

Here `2` means the KV is sharded across two split ranks; each shard uses its own Store key. Whether Decode enables KV split, and with which topology, depends on its own backend and model support; a different topology uses a different Store key space.

Enable Store on Decode with a different local endpoint range:

```bash
xllm serve /path/to/model \
  --enable_disagg_pd=true \
  --instance_role=DECODE \
  --kv_cache_transfer_mode=PUSH \
  --enable_prefix_cache=true \
  --host_blocks_factor=4 \
  --kv_store_config='{"backend":"mooncake","endpoint":"127.0.0.1:50051","metadata_server":"P2PHANDSHAKE","local_hostname":"127.0.0.1:13345"}'
```

See the [CLI Reference](/en/cli_reference/) for all `KVCacheStoreConfig` parameters.

## Correctness and Operational Notes

- Only blocks with complete reads across all required cache domains and shards contribute to a Host hit.
- `prefetch_timeout` stops issuing new prefetch batches after the timeout, but admission still waits for in-flight Gets to finish. `0` waits indefinitely.
- H2D registration does not wait for the physical copy. Forward attaches a `LayerSynchronizer` using `batch_id` and waits at the corresponding layers. The Scheduler receives no H2D-complete callback.
- Host Prefix publication depends only on successful D2H completion from every participating Worker. Mooncake `BatchPut` is best-effort; a partial Store write failure is logged but does not invalidate an already successful Host copy.
- Put groups duplicate object keys within the batch. An object that already exists counts as a successful write.
- The current Store key version is `xllm-kv-v3`. Host-block capacity is excluded from `schema_hash`, while tensor role, dtype, per-block shape, TP topology, `kv_split_size`, `kv_split_rank`, `BlockType`, and cache-domain identity isolate the key space. An effective `kv_split_size` of 1 keeps existing Store object compatibility; values greater than 1 use a separate key space. The default of 0 follows `cp_size`, so instances with `cp_size > 1` will not hit old unsharded keys after upgrading and will rewrite sharded objects.
- Weight contents are not automatically encoded in object keys. Use a new `model_id` whenever target or draft weights, quantization, or any other setting that can change KV values is updated, and rotate or clean the old Store namespace as needed.
- Colocated Prefill and Decode instances require distinct Store client endpoints.

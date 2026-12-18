# Global KV Store with LMCache

Use an independent [LMCache v0.5.9 MP server](https://github.com/LMCache/LMCache/tree/v0.5.9/lmcache/v1/multiprocess)
with [LMCache-Ascend v0.5.9](https://github.com/LMCache/LMCache-Ascend/releases/tag/v0.5.9).
All xLLM instances use a single discovery endpoint. Only the storage host
needs the LMCache packages, coordinator and data mounts. The server owns
allocation, locking, eviction and persistence. gRPC carries control messages.
Workers transfer KV data through Mooncake Transfer Engine (TE) or a local
mapping of the server's L1 pool.

## Build the standalone Ascend image

The example uses two Host RDMA interfaces, one on each machine. Build
the service with the CPU-only TE wheel to avoid initializing Ascend Direct.
From the xLLM repository root, prepare release archives and hcomm headers
for the CANN version of the A3 image.

```bash
set -euo pipefail
build_dir=$(mktemp -d)
git clone --depth 1 --branch v0.5.9 https://github.com/LMCache/LMCache.git "$build_dir/core"
git clone --depth 1 --branch v0.5.9 https://github.com/LMCache/LMCache-Ascend.git "$build_dir/ascend"
git clone --depth 1 --branch v9.2.1 https://gitcode.com/cann/hcomm.git "$build_dir/hcomm"
context="$build_dir/context"
mkdir -p "$context/LMCache" "$context/LMCache-Ascend/third_party/hcomm"
git -C "$build_dir/core" archive HEAD | tar -x -C "$context/LMCache"
git -C "$build_dir/ascend" archive HEAD | tar -x -C "$context/LMCache-Ascend"
git -C "$build_dir/hcomm" archive HEAD | tar -x -C "$context/LMCache-Ascend/third_party/hcomm"
docker build --build-arg HOST_RDMA=1 -t local/global-kv-lmcache:0.5.9-a3 -f docker/Dockerfile.lmcache-ascend "$context"
```

The base image supplies PyTorch and torch_npu. Run both storage processes
without exposing any NPU. LMCache uses CPU tensors and Host network interfaces.
xLLM owns device memory and Fabric H2D/D2H. The server option
`--max-gpu-workers` sizes the [gRPC affinity thread pool](https://github.com/LMCache/LMCache/blob/v0.5.9/lmcache/v1/multiprocess/transport/grpc_impl/server_base.py#L54-L57).

## Start the official services

Set `LMCACHE_BIND_HOST` to the storage node's reachable IP and `STORE_VOLUME`
to a persistent directory. This example uses a trusted network. The
coordinator required by P2P is local to the storage node. Set `STORE_HCA` and
`STORE_VERBS_DEVICE` to the storage Host NIC and its verbs device, for
example `mlx5_0` and `/dev/infiniband/uverbs0`. Set `MC_GID_INDEX` in each
container if required by that host's RoCE network.

```bash
image=local/global-kv-lmcache:0.5.9-a3
mkdir -p "$STORE_VOLUME"
docker run -d --rm --runtime=runc --network=host --name lmcache-coordinator \
  --entrypoint lmcache "$image" coordinator \
  --host 127.0.0.1 --port 8090 --chunk-size 128

docker run --rm --runtime=runc --network=host --name lmcache-store \
  --mount "type=bind,src=$STORE_VOLUME,dst=/data" \
  --device="$STORE_VERBS_DEVICE" --device=/dev/infiniband/rdma_cm --ulimit memlock=-1:-1 \
  -e OMP_NUM_THREADS=1 -e MC_TE_PROTOCOL=rdma -e MC_TE_DEVICE="$STORE_HCA" -e MC_GID_INDEX \
  -e MC_TCP_BIND_ADDRESS="$LMCACHE_BIND_HOST" "$image" \
  --host "$LMCACHE_BIND_HOST" --port 5555 \
  --http-host "$LMCACHE_BIND_HOST" --http-port 8080 \
  --coordinator-url http://127.0.0.1:8090 --coordinator-advertise-ip "$LMCACHE_BIND_HOST" \
  --p2p-rpc-port 5556 --p2p-advertise-url "$LMCACHE_BIND_HOST:5557" \
  --p2p-transfer-engine mooncake_te \
  --transport grpc --grpc-server-mode sync --max-cpu-workers 8 --max-gpu-workers 8 \
  --supported-transfer-mode engine_driven --chunk-size 128 \
  --l1-size-gb 12 --no-l1-use-lazy --eviction-policy LRU \
  --l2-adapter '{"type":"fs_native","base_path":"/data","use_odirect":true}'
```

## Configure xLLM

For Host RDMA with the Fabric HugeTLB allocator, export
[`RDMAV_HUGEPAGES_SAFE=1`](https://man7.org/linux/man-pages/man3/ibv_fork_init.3.html)
in the xLLM environment before starting the Workers. This lets libibverbs
use the mapping's actual page size for fork protection. Otherwise registration
can fail with `EINVAL` when a tensor ends partway through a huge page.

```bash
--enable_prefix_cache=true --host_blocks_factor=4 --enable_fabric_host_kv=true \
--kv_store_config='{"backend":"lmcache","endpoint":"cache:8080","protocol":"rdma","rdma_devices":"mlx5_0"}' \
--prefetch_timeout=120000 \
--vmodule=global_kv_connector=1,hierarchy_kv_transfer=1,host_store_prefetch=1,lmcache_client=1,lmcache_store_backend=1
```

Replace `cache:8080` with the HTTP `host:port`, without a URL scheme.
xLLM reads `/config` at initialization. The discovery service, MP gRPC
(5555), P2P gRPC (5556), the TE handshake (5557) and TE's negotiated
ports must be reachable and refer to the same server and L1 pool. Use
fixed nonzero MP and P2P RPC ports. Restart clients after restarting this
server so that they register against the new pool. Omit `kv_store_config`
to disable Store. If the object omits `backend`, xLLM selects Mooncake.

The optional `max_inflight_lookups` field in `kv_store_config` is a positive
integer, defaulting to `128` per scheduler. A logical prefix holds one slot
across all ranges and shards until the Workers finish and the Prefetcher
releases its locks and closes its sessions. Excess lookups queue without
blocking releases.

Each scheduler also budgets L1 bytes using the capacity and
`prefetch_inflight_watermark` from `/config`. LMCache
[admits individual lookups in order](https://github.com/LMCache/LMCache/blob/v0.5.9/lmcache/v1/distributed/storage_controllers/prefetch_controller.py#L1220-L1288).
To keep a queued attention lookup from blocking the checkpoint of an
already pinned prefix, xLLM counts all missing pages and at most one
Linear checkpoint together, including distinct shards and L1 alignment.
A prefix larger than this budget runs alone. Size the watermark for the
largest complete restore, since a follow-up lookup must fit alongside
the locks already held. Schedulers do not coordinate their budgets across
instances. Leave space for other readers and writes on a shared server.

### Data transport

- **Host RDMA** uses the command above and requires a verbs-capable Host
  interface at each end. `HOST_RDMA=1` installs
  `mooncake-transfer-engine-non-cuda==0.3.13`. Give the xLLM container
  access to its local verbs device and `rdma_cm`, and allow memory registration.
  Set `rdma_devices` to the Worker's HCA list. An empty list enables discovery.
  Both TE peers must use the same protocol. A device-side RoCE port requires
  NPU access and cannot serve as the storage Host NIC in this deployment.
- **Same host** can use the [official shared L1 pool](https://github.com/LMCache/LMCache/blob/v0.5.9/docs/source/mp/deployment.rst#L357-L390).
  Set `--shm-name global_kv` on the server, retain `--no-l1-use-lazy`
  and give both containers access to the same `/dev/shm`, e.g. `--ipc=host`.
  Provision enough shared memory for L1. When the local and peer addresses
  match and registration advertises a pool, the Worker maps it and performs
  one CPU copy per Host segment. Mapping failure fails initialization.
  Remote Workers still use TE against that server. The Worker's
  `[GlobalKV][StoreEngine]` log shows the configured discovery endpoint.
  Check `[LMCache] transport=` for the actual transport (`shm`, `tcp` or `rdma`).
- **Without Host RDMA**, omit the verbs devices and memlock option, and
  replace the server's TE protocol, HCA and GID options with
  `-e MC_TE_PROTOCOL=tcp -e MC_FORCE_TCP=1`. Set
  `--kv_store_config='{"backend":"lmcache","endpoint":"cache:8080"}'`.
  A local shared pool still takes precedence. The default server image
  (`HOST_RDMA=0`) needs `MC_FORCE_TCP=1` to avoid device initialization.

### Storage

Set the same native chunk size on the server and coordinator. It must divide
every registered xLLM page stride. Size L1 for simultaneous prefetches and
writes across all ranks. [fs_native](https://github.com/LMCache/LMCache/blob/v0.5.9/docs/source/mp/l2_storage/fs_native.rst)
uses padded buffers for direct I/O. Keep alignment (default 4,096 bytes)
and `use_odirect` consistent across restarts.

Each `fs_native` adapter adds one directory. The v0.5.9
[built-in policies](https://github.com/LMCache/LMCache/blob/v0.5.9/docs/source/mp/l2_storage/index.rst)
write every object to all adapters and read it from the first hit.
Different objects can load in parallel when they reside on different
adapters. Adding complete replicas therefore does not stripe a prefix.

### Distribute objects across volumes

The optional [NIXL POSIX adapter](https://github.com/LMCache/LMCache/blob/v0.5.9/docs/source/mp/l2_storage/nixl_native.rst)
supports two hash-prefix directories per object. Build the server image
with `--build-arg NIXL_POSIX=1`. Before the first write, assign the 256
top-level directories to the volumes. For example, set `CACHE_INDEX` to
an empty index directory and `VOL0` through `VOL3` to existing, writable
directories on four filesystems.

```bash
volumes=("$VOL0" "$VOL1" "$VOL2" "$VOL3")
mkdir -p "$CACHE_INDEX"
mounts=(--mount "type=bind,src=$CACHE_INDEX,dst=/data/index")
for i in "${!volumes[@]}"; do
  mounts+=(--mount "type=bind,src=${volumes[i]},dst=/data/disk$i")
done
for ((b=0; b<256; ++b)); do
  i=$((b % ${#volumes[@]}))
  printf -v bucket '%02x' "$b"
  mkdir -p "${volumes[i]}/$bucket"
  ln -s "../disk$i/$bucket" "$CACHE_INDEX/$bucket"
done
```

In the server command, replace the single data mount with
`"${mounts[@]}"` and use one adapter:

```bash
--l2-adapter '{"type":"nixl_native","backend":"POSIX","num_workers":8,"backend_params":{"file_path":"/data/index","use_direct_io":"true","shard_dirs":"true"}}'
```

Keep this directory mapping on restart. Each value is one file on one
volume. Blocks of a long prefix can be read in parallel from several
volumes. The mapping balances hash buckets, so byte counts can differ.
No volume configuration is passed to xLLM.

## Read and write protocol

The [v0.5.9 protobuf definitions](https://github.com/LMCache/LMCache/tree/v0.5.9/lmcache/v1/transport/grpc/protos)
are in [proto/](proto/). CMake qualifies the import of `common.proto` to
avoid a descriptor collision. The wire fields and RPC names are unchanged.

1. Workers register an engine-driven layout per block type. The layout
   binds the xLLM model and ordered cache schemas. Each page shard occupies
   one LMCache object. A target and draft that share a page are locked,
   transferred and committed together. MLA replicas share a key. Linear
   state keeps every TP shard. Use identical model identities and
   layouts on writers and readers, including the canonical path of any
   external draft model.
2. Successful D2H publishes a Host snapshot and pins it for asynchronous
   write-back. `P2PReserveWrite` returns offsets for objects the Worker may
   write. `P2PFinishWrite` commits or abandons the reservation. A committed
   object is readable from L1. The server flushes to L2 asynchronously.
3. Host pins local hits first. A full hit skips remote lookup and reads.
   For each missing attention interval the Prefetcher sends `Lookup` with
   the whole token history and the interval's start and end. An initial
   16,384-token Host hit sets `start=16384`. After acknowledgement the
   Prefetcher calls `QueryPrefetchStatus` immediately. A missing count means
   pending. The next check runs after 1 ms, doubling up to 16 ms, with one
   status RPC in flight per range. A present count is final, including zero.
   One `prefetch_timeout` covers the executor queue, admission slots, L1
   capacity, all missing ranges, status polls and checkpoint probes. Zero
   disables the deadline. On timeout or cancellation, xLLM stops probing
   and releases any locks and sessions before returning. Cleanup RPCs
   have their own timeout. The first missing dependency bounds the search.
4. A Linear group uses `recurrent=true` and `window_chunks=1`. The Prefetcher checks
   the last native chunk at the attention limit across all TP shards.
   A miss moves the check back by one checkpoint interval. For a 2,048-token
   interval and a 128-token native chunk, the first check at 32,768 covers
   `[32640, 32768)`. This keeps LMCache's prefetch memory estimate to the
   size of one checkpoint. Workers fetch only the chosen checkpoint.
5. Host reserves missing destinations. Workers use `P2PLookupAndLock` and
   `P2PQueryLookupResults` for the selected objects. The
   [mooncake_te handshake](https://github.com/LMCache/LMCache/blob/v0.5.9/lmcache/v1/distributed/transfer_channel/impl/mooncake_te_impl.py)
   supplies the session and L1 base address. TE reads and writes registered
   Host segments directly. A local mapping uses the same offsets. Neither
   path builds a contiguous xLLM payload. Workers release their locks via
   `P2PUnlockObjects`. The Prefetcher releases lookup locks and sessions
   via `FreeLookupLocks` and `EndSession` before publication. Fabric H2D
   restores the admitted prefix from Host.

The server computes a BLAKE3 chain over big-endian token IDs. Workers use
the same chain for P2P object keys. The cache salt starts with xLLM's hash
seed. Each image changes the salt from the first page that sees it onward.
Lookup splits at salt changes and Host hits. Workers can transfer pages
with different salts in one batch. Text-only keys are unchanged. Pages
stored with the previous request-wide image salt need to be repopulated.

Qwen MTP restores target and draft attention together. The draft consumes
`[1, N+1)`, so the client sends this range and salts it with token 0.
Target Linear uses `[0, N)`.

Each LMCache object is a `uint8` tensor of shape `[1, 1, page_bytes]`.
Its components follow xLLM registration order. Each starts with its own
16-byte xLLM key digest and contains its Host segments in tensor-role order.
TE or the shared mapping addresses the segments directly, without a staging
copy.

A disk prefetch failure can appear as a shorter usable prefix in v0.5.9.
xLLM honors that boundary. An explicit RPC failure, a missing object after
lookup, a short transfer or an invalid offset, size or key digest prevents
publication of **every new page** in the read. Existing Host hits remain valid.

## Verify a cold restore

1. Use a fresh namespace. Wait for `[GlobalKV][OffloadPut]` on every writer
   rank, confirm that L2 writes have drained via `/status`, and stop the writer.
2. Restart storage with the same L2 directory, evict file pages and run a
   new reader. Check actual disk bytes. `[LMCache][Lookup]` includes disk
   prefetch. `[LMCache][Retrieve]` separates control RPC time and data
   transfer time. Check `[GlobalKV][PrefetchGet]` and `[HostKV][ReloadSubmit]`
   per rank, output text and MTP counters. Evict the HBM prefix and confirm
   that a full Host hit skips both remote operations.
3. For Qwen3.8-27B BF16, TP4, MTP3, a 32,768-token restore reads 256 target
   and 256 draft components in 256 attention objects, plus one Linear shard
   per rank. The 1,028 objects carry 2,435,645,440 KV bytes and 32,832 bytes
   of key digests for 2,052 components. The 4 KiB aligned file total is
   2,439,856,128 bytes.

For the service tests, set `XLLM_TEST_LMCACHE_ADDRESS` to the HTTP
`host:port` and optionally `XLLM_TEST_LMCACHE_PROTOCOL=rdma` and
`XLLM_TEST_LMCACHE_RDMA_DEVICES` to select the client HCA list. Run
`LMCacheStoreTest.*` in `kv_cache_store_test` with a 128-token server chunk.
Service cases skip when the address is unset.

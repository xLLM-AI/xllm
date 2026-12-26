---
title: "Code Architecture and Request Flow"
---

For diffusion inference, see [DiT Architecture and Capability Matrix](/en/dev_guide/dit_architecture/).

## Start with these files

Follow this order on your first pass. Read the named functions and their
immediate callees before exploring platform-specific implementations.

| Order | Entry point | Question it answers |
| --- | --- | --- |
| 1 | [`xllm/entrypoints/xllm.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/entrypoints/xllm.cpp): `main()`, `serve_language_model()` | How are configuration, the master, and the HTTP service connected? |
| 2 | [`chat_service_impl.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/api_service/chat_service_impl.cpp): `ChatServiceImpl::process_async_impl()` | How do chat messages become an internal request with an output callback? |
| 3 | [`llm_master.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/distributed_runtime/llm_master.cpp): `LLMMaster::handle_request()`, `run()` | How does a request enter the scheduler, and what drives the scheduling loop? |
| 4 | [`continuous_scheduler.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/scheduler/continuous_scheduler.cpp): `ContinuousSchedulerBase::step()` | How is one batch scheduled, executed, and processed? |
| 5 | [`llm_engine.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/distributed_runtime/llm_engine.cpp): `LLMEngine::step()` | How does a batch reach the workers, and how are their results collected? |
| 6 | [`llm_worker_impl.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/llm_worker_impl.cpp): `LLMWorkerImpl::step_internal()` | Where do model execution, logits, and token sampling happen? |

For the first read, follow the path without speculative decoding, PD
disaggregation, or scheduling overlap. These features add branches to the
same basic flow; you do not need to understand them to locate the main path.

## Concepts used in the code

| Concept | Meaning in this guide | Source entry |
| --- | --- | --- |
| Token, prefill, decode | A tokenizer converts text into token IDs. Prefill processes prompt tokens; decode extends the output using previously computed state. Chunked prefill splits a prompt across scheduling steps. | [`tokenizer/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/framework/tokenizer), [`scheduler_policy.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/scheduler/scheduler_policy.cpp) |
| `Request` | One inference request, including generation settings, output callbacks, and one or more sequences. | [`request.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/request.h), [`request_state.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/request_state.h) |
| `Sequence` | One evolving token sequence, with its generation progress, stopping state, and cache state. Multiple candidates can belong to one request. | [`sequence.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/sequence.h) |
| `Batch`, `BatchGroup` | A `Batch` contains work selected for one execution step. A `BatchGroup` holds the batches for the data-parallel (DP) ranks in that step. | [`batch.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/batch/batch.h), [`batch_group.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/batch/batch_group.h) |
| Rank and parallelism | A rank identifies a participant in parallel execution. DP distributes request work across groups; tensor parallelism (TP) splits model tensor computation across ranks; expert parallelism (EP) distributes mixture-of-experts model experts. | [`parallel_state/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/framework/parallel_state) |
| Continuous batching | The scheduler selects work again on each step, allowing new requests to join while completed requests leave. A batch is not fixed for the full lifetime of its requests. | [`continuous_scheduler.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/scheduler/continuous_scheduler.h) |
| KV cache, block, prefix cache | The KV cache stores attention state for reuse. Block managers allocate and reclaim cache capacity; prefix caching allows compatible requests to reuse cached prompt prefixes. | [`kv_cache/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/kv_cache), [`block/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/framework/block), [`prefix_cache/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/kv_cache/prefix) |
| Logits and sampling | Logits are the model's scores for vocabulary tokens. Sampling applies generation settings to choose the next token from those scores. | [`sampling/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/framework/sampling) |
| Master, engine, worker, executor | The master connects request handling and scheduling; the engine coordinates batch execution across workers; a worker manages device-side execution; its executor selects how the model runs. | [`distributed_runtime/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/distributed_runtime), [`runtime/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/runtime) |

## Repository map

This is a navigation map, not an exhaustive file listing. The C++ executable
entry is **`xllm/entrypoints/xllm.cpp`**, inside the source directory.

```text
.
├── launch_server.py                       # Public CLI and model selection
├── xllm/
│   ├── __main__.py                        # python -m xllm entry
│   ├── entrypoints/
│   │   ├── xllm.cpp                       # C++ executable entry
│   │   ├── launch_args.py                 # Shared CLI arguments and JSON configuration
│   │   ├── server_process.py              # Rank assignment and process supervision
│   │   ├── launch_server.py               # Native LLM/VLM server startup
│   │   └── spawn_worker/                  # Worker process entry
│   ├── server/                            # HTTP server lifecycle and route registration
│   ├── api_service/                       # Request parsing, validation, and responses
│   ├── core/
│   │   ├── common/                        # Shared types, options, metrics, and helpers
│   │   ├── distributed_runtime/           # Masters, engines, worker RPC and coordination
│   │   ├── scheduler/                     # Queues, scheduling policies, output processing
│   │   ├── framework/                     # Inference data structures and shared mechanisms
│   │   │   ├── config/                    # Configuration categories and CLI options
│   │   │   ├── request/                   # Request, sequence, and stopping state
│   │   │   ├── batch/                     # Batches and model input builders
│   │   │   ├── block/                     # Composite cache and runtime allocation adapters
│   │   │   ├── kv_cache/                  # Model-aware linear-state restore adapter
│   │   │   ├── model/                     # Model interfaces and input/output types
│   │   │   ├── model_loader/              # Model configuration and checkpoint loading
│   │   │   │   └── weight/                # Weight resources, allocation policy and transfer
│   │   │   ├── tokenizer/                 # Text and token conversion
│   │   │   ├── chat_template/             # Chat messages to model prompts
│   │   │   ├── sampling/                  # Token sampling and constrained decoding
│   │   │   ├── parallel_state/            # Parallel groups and communication state
│   │   │   ├── eplb/                      # Expert parallel load balancing
│   │   │   ├── transfer/                  # Shared byte transport, sessions and registration
│   │   │   └── allocator/                 # Generic memory facilities and page budget accounting
│   │   │       ├── virtual_memory/        # Generic physical pages and virtual mappings
│   │   │       └── torch/                 # Tensor views over mapped byte regions
│   │   ├── kv_cache/                      # Cache domain: layout, storage, blocks, prefixes, transfer
│   │   ├── runtime/                       # Workers, local resources and model executors
│   │   ├── layers/                        # C++ neural-network layers
│   │   ├── kernels/                       # Device operator implementations and wrappers
│   │   ├── platform/                      # Devices, streams, memory, and communication APIs
│   │   └── util/                          # Supporting utilities
│   ├── models/                            # C++ model registration and implementations
│   │   ├── llm/                           # Language models and Python model bridge
│   │   └── vlm/                           # Vision-language models
│   ├── python/                            # Python model execution
│   │   ├── models/                        # Python model definitions
│   │   ├── model_executor/                # Execution coordination and eager/graph runners
│   │   ├── attention/                     # Attention backends and metadata
│   │   ├── model_loader/                  # Weight loading and sharding
│   │   ├── layers/                        # Python neural-network layers
│   │   └── distributed/                   # Model-side collectives
│   ├── processors/                        # Multimodal input preprocessing
│   ├── parser/                            # Reasoning-output parsers
│   ├── function_call/                     # Tool-call parsers
│   ├── proto/                             # Service and internal RPC schemas
│   ├── pybind/                            # Python-facing inference API and C++ bindings
│   ├── compiler/                          # Kernel compilation and AOT build tooling
│   └── auto_config/                       # Model/hardware-based launch configuration
├── xllm-omni/                             # Diffusion inference
│   ├── entrypoints/                       # Model selection, Python launcher and C++ entry
│   ├── server/                            # Image and video routes and server lifecycle
│   ├── core/                              # Scheduling, inference and distributed execution
│   └── python/dit/                        # Diffusion models and pipelines
├── xllm-kernel/                           # Model operators and standalone tests
│   ├── python/xllm_kernel/cuda/           # CUDA operators
│   ├── python/xllm_kernel/ops/            # Contracts, TileLang, Triton and backend bindings
│   └── csrc/npu/                          # Native NPU operators and shared code
├── examples/                              # Offline inference examples
├── tests/                                 # C++ and Python tests, including device tests
├── scripts/                               # Build, test, launch, and development helpers
├── tools/                                 # Conversion, tensor comparison, and profiling tools
├── third_party/                           # External dependencies and operator libraries
├── docs/                                  # Bilingual documentation site
├── CMakeLists.txt                         # C++ build configuration
└── setup.py                               # Python packaging and build entry
```

## KV cache and virtual memory boundaries

The memory facilities serve both KV cache and weights. Resource-specific
mapping and allocation policy stay with each resource. Runtime owns local
resources; distributed coordination manages shared budgets, worker operations,
and model sleep/wakeup. In the diagram, a solid arrow means "uses or owns";
a dashed arrow marks interface implementation or a coupling that remains to
be separated.

```mermaid
flowchart TB
  subgraph runtime["runtime"]
    worker["WorkerImpl<br/>composition and injection"]
    resources["WorkerMemoryResources<br/>local device and resource lifecycle"]
  end

  blocks["framework/block<br/>composite managers and paged adapter"]

  subgraph distributed["distributed_runtime"]
    residency["ModelResidencyCoordinator<br/>model initialization, sleep and wakeup"]
    coordination["DistributedVmmCoordinator<br/>shared KV/weight budget, worker selection and dispatch"]
    rpc["WorkerMemory<br/>client, service and server"]
  end

  subgraph cache["core/kv_cache"]
    policy["layout, block and prefix<br/>KV policy and state"]
    pages["storage / VmmKVPageAllocatorImpl<br/>page queues, preallocation and block-to-page conversion"]
    backend["storage / KVCachePageBackend<br/>capacity reservation and mapping interface"]
    ports["storage and transfer interfaces<br/>page allocator, tensor allocator, memory provider"]
    storage["storage / VmmKVRegistry<br/>local KV mappings and paged tensor allocation"]
    kvtransfer["transfer<br/>memory provider, KV peer/layout state<br/>resharding and cache transfer"]
  end

  subgraph framework["framework"]
    weight["model_loader/weight<br/>WeightVirtualMemoryManager, store<br/>allocation policy and weight transfer"]
    tensor["allocator/torch<br/>mapped-memory tensor views"]
    shared["allocator<br/>WorkerPhysicalPageBudget / GlobalVirtualMemoryRegion"]
    memory["allocator/virtual_memory<br/>physical pages and byte mappings"]
    transport["transfer<br/>Mooncake byte transport<br/>sessions and memory registration"]
  end

  remaining["framework/request / Sequence<br/>framework/config and runtime options"]
  worker --> resources
  worker --> blocks
  worker --> storage
  worker --> kvtransfer
  residency --> coordination
  residency -->|worker lifecycle operations| worker
  coordination --> pages
  coordination --> rpc
  coordination -->|local execution| resources
  coordination --> shared
  rpc --> resources
  resources --> storage
  resources --> weight
  resources --> shared
  blocks --> policy
  blocks --> ports
  pages -.->|implements page allocator| ports
  pages --> backend
  coordination -.->|implements mapping backend| backend
  storage -.->|implements tensor allocator| ports
  kvtransfer -.->|implements memory provider| ports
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

`framework/allocator/virtual_memory` provides `PhysicalPage`, `PhysicalPagePool`,
`MappedVirtualMemoryRegion` and `SharedPhysicalPageMapping`. A mapped region
manages bytes, physical pages and virtual addresses. Tensor shape, dtype and view
creation live in `framework/allocator/torch`; the returned tensor view does not own the
region. Generic memory code has no KV layout, weight policy or model lifecycle
responsibilities. `GlobalVirtualMemoryRegion` is a shared mapping facade with lifetime
leases. Transport registration and its retained mapping lease belong to
`framework/transfer`, which has no KV or distributed-runtime target dependency.

`core/kv_cache/storage` owns `VmmKVRegions` and
`VmmKVRegistry`, including model-local cache mappings and physical
offset lookup. `VmmKVTensorAllocator` uses an injected registry to
implement `KVTensorAllocator`. In `core/kv_cache/transfer`,
`create_vmm_kv_transfer_provider` uses that registry and an injected
`GlobalVirtualMemoryRegion` to create a `VmmKVTransferProvider`.
`WorkerImpl` supplies these dependencies. Concrete cache backends consume
generic allocation facilities without depending on distributed coordination.

`framework/model_loader/weight` owns `WeightVirtualMemoryManager`, `ModelWeightStore`,
`WeightAllocation` and the weight transfer adapter. It manages weight
reservation ownership, contiguous or fragmented mappings, suballocation
and cleanup using a physical-page pool and shared mapping supplied at
construction. Both weight transfer and KV transfer use the shared Mooncake
byte transport. KV manifests, peer state and resharding plans remain in
`core/kv_cache/transfer`, including `MooncakeKVTransferEngine`.

`runtime/WorkerMemoryResources` owns the local KV registry and
`WeightVirtualMemoryManager`, managing device initialization, the physical page pool,
and local resource creation and cleanup. Its separate build target does not
depend on the `runtime` aggregate, RPC or distributed-runtime targets.
`distributed_runtime/WorkerMemoryClient`, `WorkerMemoryService` and
`WorkerMemoryServer` handle requests between workers. The service invokes
local resources without calling back into distributed coordination.

`core/kv_cache/storage/VmmKVPageAllocatorImpl` owns KV page queues,
preallocation and block-to-virtual-page conversion, implementing
`VmmKVPageAllocator`. An injected `KVCachePageBackend` supplies capacity
reservation and map/unmap operations; the allocator has no weight policy or
RPC code. Map/unmap receive byte offsets within each layer's K/V region,
computed by the allocator as virtual page ID times page size.
`KVCacheManagerFactory` injects the page allocator interface through
pools and composite managers into `VmmKVBlockManager`, whose block
adapter does not access a distributed singleton.

`DistributedVmmCoordinator` implements that backend, owns the paged
allocator, accounts for capacity through generic `WorkerPhysicalPageBudget`, and
selects workers to dispatch local or RPC operations. `ModelResidencyCoordinator`
organizes model initialization, sleep and wakeup. Distributed coordination
atomically reserves the combined KV and weight budget in one transaction
during wakeup. On initial awake startup, weights reserve capacity first;
later KV page allocations debit the same shared budget. Suspension
first freezes KV allocation and recycling and drains preallocation and
in-flight mappings before changing mappings and the weight lifecycle. This
prevents capacity release from racing with background mapping work. KV cache
owns page policy; distributed-runtime owns cross-resource transactions and
execution across workers.

Block value types form `kv_cache_block_types`, used by request and prefix
cache. Cache domain leaves are compiled by `kv_cache_block`; framework
composition and allocation adapters form the `block` aggregate target.
This is an incremental boundary change: cache block policies still operate
on `Sequence`, capacity estimation still reads framework configuration and
runtime options, and model-specific cache policies remain. Those policy and
input boundaries need further slices before `core/kv_cache` can be treated as
a fully independent domain module.

The protobuf schema `proto/mooncake_transfer_engine.proto` remains a
compatibility bridge: it retains the existing service and method names on
one listener. The generic transport serves session RPCs and forwards cache
RPCs to a KV extension service without interpreting their messages. The
schema still contains KV messages, so this boundary removes C++ domain and
target dependencies rather than completing protocol separation.

`enable_vmm_kvcache` selects the virtual KV Cache backend, while
`enable_vmm_weights` selects VMM weight loading and implies the manual loader.
Both default to `false` and can be enabled independently: KV-only VMM keeps
the configured weight loader, and weight-only VMM keeps physical KV Cache.
Shared VMM resources and settings are initialized when either flag is enabled;
enabling both shares their pool and page budget. Model sleep, wakeup and fork
require `enable_vmm_weights=true`.

When either VMM flag is enabled with `nnodes > 1`, rank 0 listens on
`worker_memory_master_node_addr` to collect worker memory RPC server endpoints.
Each worker registers its endpoint there, and rank 0 connects to those endpoints
to dispatch memory operations. This registration service is separate from the
execution worker registration service configured by `master_node_addr`.
Explicit CLI settings override JSON configuration.

### Elastic virtual KV

`enable_vmm_kvcache=false` keeps the original physical-cache implementation.
When either VMM flag is enabled, `vmm_elastic=true` selects demand-backed physical
pages. The pool reserves stable page IDs and virtual addresses at startup, but
commits physical handles only for active KV mappings and weight reservations.
Idle KV pages are unmapped and their backing is released after their last block
is returned; live pages, the padding block, weights, and transfer leases remain
pinned. Only the consumers enabled by the two VMM flags use these pages.
`vmm_elastic=false` uses a fixed, eagerly resident VMM arena. Weight VMM supports text decoders in both loading modes. Multimodal models require the Python implementation for weight VMM. Weight-only VMM requires `vmm_elastic=true`; a fixed weight pool would consume the memory needed by the physical KV Cache.

Elastic VMM ignores `max_memory_utilization` for startup sizing, virtual arena
reservation, and physical growth, including explicitly configured values such
as `0.75`. The stable virtual arena can cover total device memory, subject to
the optional `max_cache_size` byte quota and allocations reserved outside the
pool. KV and weight pages share this quota; `max_cache_size=0` leaves it unset.
Startup capacity uses currently available memory, so resident hybrid states
are sized against memory available at initialization rather than future virtual
capacity. Their bytes are deducted from the pool budget; once allocated, they
already reduce live free memory. Only the initially available slots are
activated at startup; allocations activate more slots as demand grows, without
relocating live pages. Every physical growth checks live free memory and
execution headroom. Memory released outside the pool can therefore enable
growth beyond the startup slot count. Fixed VMM and the original physical
cache retain their positive ratio and fixed capacity.

Elastic VMM follows the configured graph or eager warmup behavior without
additional VMM-specific warmup. Physical backing grows on demand, with growth
constrained by current free memory, observed execution peaks, and the explicit
reserve. Worker execution samples and allocation checks continue to use native
NPU/CUDA/ILU/MUSA caching-allocator residency statistics when available. The pool
preserves the difference between the highest recorded allocator reservation and
its current reservation, plus
`vmm_memory_reserve_bytes`. Resident caches are already charged against driver
free memory, while released caches retain room to recover. A later larger
allocator peak raises this reserve even after memory is released outside the
pool. Local peak tracking survives external resets of allocator statistics.
Other allocator backends retain the conservative minimum of driver-free bytes
plus committed pool bytes; this can also reserve memory released outside the
pool. These checks cannot predict unobserved execution shapes or SDK buffers
allocated directly outside the caching allocator. Configure the extra reserve
from device measurements for those cases; it also applies during bootstrap.

Admission converts request token demand to blocks using the actual model cache
layout, including target/draft tensors. Admission and DP selection use the
minimum live capacity of the target workers, bounded by the shared reservation
ledger. Fresh chunked-prefill admission checks the full prompt footprint along
with existing reservations; decode allocates more blocks as tokens are
generated. It does not reserve the maximum possible output for each request's
entire lifetime. The composite block manager also allocates MTP embedding and
hybrid recurrent-state slots; a failed resource allocation rolls back staged
blocks and defers the new request. Concurrency varies with request lengths,
prefix reuse, and live memory within configured scheduler and state-slot
limits, rather than a separate fixed VMM concurrency estimate.

Mapping checks the device budget before allocating backing and again before
publishing the new pages. A failed check releases unpublished handles and
leaves existing mappings intact.
Allocator and driver samples are separate observations; continuous concurrent
memory changes still require explicit reserve and can cause allocation failure.
KV and weight prepare/commit/abort operations compensate
every participant before a failed allocation returns its ledger reservation.
An unacknowledged rollback is fatal because page ownership is uncertain.

The current Mooncake protocol registers one dense shared arena and cannot
register sparse elastic extents. KV and weight registration explicitly require
fully resident backing and hold a lease until registration is retired. Use
`--vmm_elastic=false` for PD KV transfer and remote weight transfer. Master and
workers must be upgraded together for the new memory-capacity and mapping
transaction RPCs.

Splitting the local resource, distributed coordinator and RPC C++ classes
preserves protobuf field numbers. `proto/model_memory_dist.proto` uses the
`ModelMemoryDist` service and `GetVirtualKVCacheOffsets` method. The method serves
the virtual-memory KV backend and returns byte offsets in the shared physical-page
pool mapping, rather than offsets in model-local tensor views. The heartbeat JSON
field is `virtual_memory_info`.
These protocol names differ from the former xtensor version. Upgrade masters,
workers and external heartbeat consumers together; RPC routes from before
and after that rename cannot be mixed.

The most useful distinction is between **state**, **scheduling**, and
**execution**: `framework/` defines requests, batches, caches, and model
interfaces; `scheduler/` decides what runs next; `distributed_runtime/` and
`runtime/` dispatch and execute that work. A model in `models/` or
`python/models/` describes the network computation.

## Follow one chat request

### Startup

[`launch_server.py`](https://github.com/xLLM-AI/xllm/blob/main/launch_server.py)
in the repository root handles `xllm serve` and `python -m xllm serve`.
The wheel installs this file as `xllm.launch_server`. Both services share
argument parsing and process supervision. The launcher selects a service
before starting any ranks. For a chat model, [`xllm/entrypoints/launch_server.py`](https://github.com/xLLM-AI/xllm/blob/main/xllm/entrypoints/launch_server.py)
launches the native `xllm` executable. `server_main()` initializes the shared
configuration. [`serve_language_model()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/entrypoints/xllm.cpp)
constructs `LLMMaster` for text and multimodal models. The master sets up the
engine, scheduler, tokenizer, and request factory. `master.run()` starts its loop.
The serving rank starts `APIService` through
[`server/xllm_server_api.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/server/xllm_server_api.cpp).

### Request and response flow

The following is the logical flow for text generation. Queueing, worker
communication, and response callbacks mean it is not one synchronous call
stack. The scheduler repeats the execution step until generation finishes.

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

1. **Accept and parse the request.** The route is registered in
   `server/xllm_server_api.cpp`.
   [`api_service.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/api_service/api_service.cpp),
   [`openai_request.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/api_service/openai_request.cpp),
   and [`chat_request_decoder.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/api_service/chat_request_decoder.cpp)
   handle the HTTP body, normalization, validation, and decoding into the
   internal protocol. `ChatServiceImpl` selects the model master and prepares
   messages, generation parameters, and an output callback.

2. **Construct the inference request.** `LLMMaster::handle_request()` hands
   work to its request thread pool.
   [`LLMRequestFactory`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/llm_request_factory.cpp)
   applies the chat template, tokenizes and validates the prompt, and creates
   request/sequence state. The master then calls `scheduler_->add_request()`.

3. **Choose work for the next step.** `ContinuousSchedulerBase` manages the
   request queues and execution loop.
   [`scheduler_policy.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/scheduler/scheduler_policy.cpp)
   contains the batch-assembly policies: `PrefillFirstPolicy`,
   `DecodeFirstPolicy`, and `UnifiedPolicy`. They consider token/sequence
   budgets and cache capacity. Read this file when investigating which
   requests run together; policy selection is separate from the loop itself.

4. **Prepare inputs and dispatch.** `LLMEngine::step()` prepares inputs for
   the DP batches and dispatches them through
   [`WorkerClient`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/worker_client.h).
   To inspect token positions, sequence lengths, and cache mappings, follow
   [`batch/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/framework/batch),
   especially `ForwardInputBuilder`, rather than starting in a model layer.

5. **Run the model and sample.** `LLMWorkerImpl::step_internal()` invokes
   [`Executor`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/executor.cpp),
   obtains model outputs and logits, and uses
   [`sampling/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/framework/sampling)
   to select output tokens. The executor chooses the C++ or Python execution
   implementation; the next section shows that boundary.

6. **Return output and continue or finish.** Engine results update sequence
   state. The scheduler processes batch output and completion;
   [`RequestOutputDispatcher`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/scheduler/request_output_dispatcher.cpp)
   produces decoded `RequestOutput` values and invokes callbacks. The chat
   service formats a complete JSON response or Server-Sent Events (SSE).
   Reasoning and tool-call parsers participate when configured. Follow
   [`stopping_checker.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/stopping_checker.h)
   for stop conditions, and the scheduler/cache managers for resource release.

## C++ and Python model execution

The HTTP service and scheduling flow above are shared. `--model_impl=python`
selects Python model execution while requests, scheduling, cache management,
worker coordination, and sampling remain in C++.

| Area | C++ model path | Python model path |
| --- | --- | --- |
| Selection | Empty `model_impl` or `--model_impl=native` | `--model_impl=python`, subject to model/platform support |
| Model entry | [`models/model_registry.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/model_registry.h) and [`models/llm/qwen3.h`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/llm/qwen3.h) as a reading example | [`models/llm/py_causal_lm.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/llm/py_causal_lm.cpp), [`python/registry.py`](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/registry.py), and [`python/models/qwen3.py`](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/models/qwen3.py) |
| Execution | [`core/runtime/`](https://github.com/xLLM-AI/xllm/tree/main/xllm/core/runtime): base and device-specific executors | [`py_executor_impl.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/py_executor_impl.cpp) bridges to [`ModelExecutor`](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/model_executor/executor.py) and its runners |
| Layers and operators | `core/layers/`, `core/kernels/`, `core/platform/`, `xllm-kernel/csrc/npu/` | `python/layers/`, `python/attention/`, `xllm-kernel/python/xllm_kernel/cuda/`, `xllm-kernel/python/xllm_kernel/ops/` |
| Weights | `core/framework/model_loader/`, `core/framework/state_dict/`, and model/layer loaders | The C++ model bridge plus `python/model_loader/` and model-specific loading |

Keep three choices separate when tracing configuration:

- **Model detection** starts in `launch_server.py`, which routes registered
  diffusion pipelines to Omni. For other models, `resolve_checkpoint_model()`
  checks the checkpoint and the model registry. Text and multimodal requests
  share `LLMMaster` and `LLMEngine`. `--language_model_only` skips multimodal loading.
- **Model implementation** (`native` or `python`) chooses the model execution
  path. Start at `core/runtime/executor.cpp` and
  [`model_config.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/config/model_config.cpp).
- **Hardware and execution mode** determine which device operators and eager
  or graph executors can be used. For Python, `--enable_graph=true` selects
  ACL Graph on NPU or CUDA Graph on CUDA. To use `torch.compile` with Inductor,
  set `"enable_torch_compile": true` in the JSON configuration and keep
  `enable_graph` disabled. Both options default to `false` for eager execution.

`xllm/pybind/` is the Python-facing inference API, used by examples such as
[`examples/generate.py`](https://github.com/xLLM-AI/xllm/blob/main/examples/generate.py).
`xllm/python/` implements model execution. Calling the Python inference API
does not by itself select a Python model implementation.

For more detail, read the
[C++ Serving and Python Model Execution](/en/design/cpp_framework_python_model_architecture/),
[Graph Execution and Memory Reuse](/en/design/graph_mode_design/), and the
[`xllm/python/` package guide](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/README.md).

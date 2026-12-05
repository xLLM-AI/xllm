/* Copyright 2025-2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/runtime/worker_impl.h"

#include <ATen/Parallel.h>
#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <gflags/gflags.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>

#if defined(USE_NPU)
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#elif defined(USE_MLU)
#include <framework/core/caching_allocator.h>
#elif defined(USE_CUDA) || defined(USE_ILU)
#include <c10/cuda/CUDACachingAllocator.h>
#endif

#include <future>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/global_flags.h"
#include "common/metrics.h"
#include "core/common/constants.h"
#include "core/common/flash_comm1_context.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config_validation.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/profile_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/eplb/eplb_utils.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/seq_lens.h"
#include "core/framework/speculative/draft_config.h"
#include "core/kv_cache/layout/kv_cache_estimation.h"
#include "core/platform/platform.h"
#if defined(USE_NPU)
#include "core/platform/npu/npu_profiler.h"
#include "core/platform/npu/npu_torch_profiler.h"
#include "platform/npu/device_capture_lock.h"
#elif defined(USE_CUDA) || defined(USE_DCU) || defined(USE_MUSA)
#include "platform/torch_profiler.h"
#endif
#if defined(USE_CUDA)
#include "platform/cuda_profiler.h"
#endif
#include "core/framework/allocator/global_virtual_memory_region.h"
#include "core/framework/allocator/virtual_memory/physical_page_pool.h"
#include "core/framework/model_loader/model_loader.h"
#include "core/kv_cache/layout/kv_cache_layout_policy.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "core/kv_cache/storage/linear_state_restore.h"
#include "core/kv_cache/storage/linear_state_slot_table.h"
#include "core/kv_cache/storage/static_kv_tensor_allocator.h"
#include "core/kv_cache/storage/vmm_kv_tensor_allocator.h"
#include "core/kv_cache/transfer/vmm_kv_transfer_factory.h"
#include "core/runtime/worker_memory_resources.h"
#include "core/runtime/worker_rendezvous.h"
#include "framework/model/model_params_view.h"
#include "runtime/forward_params.h"
#if defined(USE_NPU)
#include "layers/npu/loader/rolling_weight_buffer.h"
#endif
#include "core/common/types.h"
#include "core/framework/model/model_type.h"
#include "core/util/tensor_helper.h"
#include "core/util/tensor_options.h"
#include "util/threadpool.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {

// Limit CPU thread contention while ranks load weights concurrently.
class ScopedAtenLoadThreads {
 public:
  ScopedAtenLoadThreads() : prev_threads_(at::get_num_threads()) {
    if (prev_threads_ != 1) {
      torch::set_num_threads(/*num_threads=*/1);
    }
  }

  ~ScopedAtenLoadThreads() {
    if (prev_threads_ != 1) {
      torch::set_num_threads(prev_threads_);
    }
  }

  ScopedAtenLoadThreads(const ScopedAtenLoadThreads&) = delete;
  ScopedAtenLoadThreads& operator=(const ScopedAtenLoadThreads&) = delete;

 private:
  int32_t prev_threads_;
};

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_CUDA) || \
    defined(USE_MUSA)
struct LinearStateInputRows {
  std::vector<int32_t> cached_tokens;
  int64_t active_rows = 0;
  bool empty_shard = false;
};
#endif

#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MUSA)
// NPU, CUDA, and MUSA workers carry the same host attention views, so they
// derive linear-state rows identically. NPU and MUSA models also read back
// parallel.query_start_loc.
LinearStateInputRows get_host_linear_state_rows(
    const ModelParamsView& input_params) {
  // Early-return on dummy/empty-shard inputs. Under dp>1, an empty shard is
  // padded with a fake token by worker_impl but its GDN-related tensors
  // (attention.device.kv_cache_tokens_nums etc.) are left undefined. Reading
  // them below would raise a c10::Error at gt_Scalar. The condition mirrors
  // the is_dummy branch of AttentionMetadataBuilder::build in
  // core/layers/common/attention_metadata_builder.cpp.
  if (input_params.meta.q_max_seq_len == 0 ||
      input_params.meta.num_sequences == 0) {
    return {{}, 0, /*empty_shard=*/true};
  }
  const std::vector<int32_t>& host_q_seq_lens =
      input_params.attention.host.q_seq_lens;
  const int64_t num_reqs = host_q_seq_lens.empty()
                               ? input_params.meta.num_sequences
                               : static_cast<int64_t>(host_q_seq_lens.size());

#if defined(USE_NPU) || defined(USE_MUSA)
  util::fill_query_start_loc(
      input_params.parallel.query_start_loc,
      Slice<int32_t>(host_q_seq_lens, static_cast<size_t>(num_reqs)));
#endif

  const std::vector<int32_t>& cached_tokens =
      input_params.attention.host.kv_cache_tokens_nums;
  CHECK(!cached_tokens.empty())
      << "linear-state input requires host kv cache token counts";
  int64_t active_rows = num_reqs;
#if defined(USE_MUSA)
  // Decode graph padding has query rows for the bucket but recurrent-state
  // metadata only for real sequences. Spec-verify intentionally expands each
  // logical row, so retain its repeated-row mask behavior.
  const int64_t cached_row_count = static_cast<int64_t>(cached_tokens.size());
  if (input_params.meta.batch_forward_type.is_decode() &&
      input_params.meta.q_max_seq_len <= 1 && num_reqs > cached_row_count) {
    active_rows = cached_row_count;
  }
#endif
  return {cached_tokens, active_rows, /*empty_shard=*/false};
}
#endif

#if defined(USE_MLU)
LinearStateInputRows get_mlu_linear_state_rows(
    const ModelParamsView& input_params) {
  const std::vector<int32_t>& cached_tokens =
      input_params.attention.host.kv_cache_tokens_nums;
  const std::vector<int32_t>& host_q_seq_lens =
      input_params.attention.host.q_seq_lens;
  const int64_t sequence_rows = static_cast<int64_t>(cached_tokens.size());
  const int64_t active_rows =
      input_params.attention.host.kpool_query_lens.empty()
          ? static_cast<int64_t>(host_q_seq_lens.size())
          : static_cast<int64_t>(
                input_params.attention.host.kpool_query_lens.size());
  const int64_t slot_rows =
      static_cast<int64_t>(input_params.embedding.linear_state_ids.size());

  // A data-parallel worker may receive an empty shard during graph warmup.
  if (sequence_rows == 0 && active_rows == 0 && slot_rows == 0) {
    input_params.embedding.linear_state_ids = {kPaddingLinearStateId};
    return {{}, 0, /*empty_shard=*/true};
  }

  CHECK(sequence_rows > 0 && active_rows > 0 &&
        active_rows % sequence_rows == 0)
      << "invalid MLU linear-state input row counts: sequence_rows="
      << sequence_rows << ", active_rows=" << active_rows
      << ", slot_rows=" << slot_rows;
  // Spec verification expands rows but keeps a sequence-scoped validity mask.
  CHECK(slot_rows == active_rows ||
        (slot_rows == sequence_rows &&
         input_params.meta.batch_forward_type.is_decode() &&
         input_params.meta.q_max_seq_len > 1))
      << "invalid MLU linear-state slot layout: sequence_rows=" << sequence_rows
      << ", active_rows=" << active_rows << ", slot_rows=" << slot_rows;
  return {cached_tokens, active_rows, /*empty_shard=*/false};
}
#endif

bool is_dp_driver(const ParallelArgs& parallel_args) {
  const int32_t tp_size = parallel_args.world_size() /
                          (parallel_args.dp_size() * parallel_args.cp_size());
  return parallel_args.dp_size() > 1 &&
         parallel_args.rank() % (tp_size * parallel_args.cp_size()) == 0;
}

}  // namespace

WorkerImpl::WorkerImpl(const ParallelArgs& parallel_args,
                       const torch::Device& device,
                       const runtime::Options& options,
                       bool is_input_release_deferred)
    : options_(options),
      driver_(parallel_args.rank() == 0),
      dp_driver_(is_dp_driver(parallel_args)),
      schedule_overlap_(
          is_driver(),
          options.eplb_worker_config().enabled,
          options.enable_schedule_overlap() || is_input_release_deferred),
      device_(device),
      parallel_args_(parallel_args) {
  parallel_args_.eplb_worker_config(options_.eplb_worker_config());
  device_.set_device();
  device_.init_device_context();
  threadpool_.schedule([this]() mutable { device_.set_device(); });
  prepare_stream_ = device_.get_stream_from_pool();
  compute_stream_ = device_.current_stream();

#if defined(USE_NPU)
  if (::xllm::LoadConfig::get_instance().enable_vmm_weights() &&
      !::xllm::KVCacheConfig::get_instance().vmm_elastic()) {
    // Construct the memory owners before the shared transport so registered
    // regions remain alive until the transport stops during process shutdown.
    WorkerMemoryResources::get_instance();
    weight_transfer_ = std::make_unique<MooncakeWeightTransfer>(
        options_.transfer_listen_port(), device_.unwrap());
    if (!weight_transfer_->initialize()) {
      LOG(ERROR) << "Failed to initialize MooncakeWeightTransfer";
    }
    if (!weight_transfer_->register_global_virtual_memory_region()) {
      LOG(ERROR) << "Failed to register GlobalVirtualMemoryRegion";
    }
  }

  worker_rendezvous_ =
      std::make_unique<WorkerRendezvous>(kv_transfer_, weight_transfer_);
#else
  worker_rendezvous_ = std::make_unique<WorkerRendezvous>(kv_transfer_);
#endif
}

WorkerImpl::~WorkerImpl() {
  drain_pending_execution();
  if (hierarchy_kv_transfer_ != nullptr) {
    hierarchy_kv_transfer_->shutdown();
  }
  if (kv_transfer_ != nullptr) {
    kv_transfer_->drain();
  }
}

void WorkerImpl::initialize_eplb(const ModelContext& context) {
  if (options_.eplb_worker_config().enabled) {
    const auto& args = context.get_model_args();
    const auto& parallel_args = context.get_parallel_args();
    const int32_t num_layers = args.n_layers() - args.first_k_dense_replace();
    const int32_t eplb_device_num = eplb::effective_device_num(
        parallel_args.world_size(), parallel_args.ep_size());
    const int32_t num_device_experts = eplb::local_physical_experts_num(
        args.n_routed_experts(),
        eplb_device_num,
        options_.eplb_worker_config().redundant_experts_num);
    // TODO: support virtual memory.
    expert_load_data_ = torch::zeros(
        {num_layers, num_device_experts},
        torch::TensorOptions().dtype(torch::kInt64).device(device_));
    // MTP draft MoE layers still write to their own load buffer, but only
    // the target reports loads and consumes EPLB prepare/update commands.
    if (!options_.is_draft_engine()) {
      eplb_executor_ = std::make_unique<EplbExecutor>(*model_, device_);
    }
  }
}

void WorkerImpl::prepare_expert_input(ExpertInput& input) const {
  if (expert_load_data_.defined()) {
    // Python/TORCH models also record loads without NPU mapping metadata.
    input.expert_load_data = expert_load_data_;
  }
}

void WorkerImpl::begin_shutdown() { schedule_overlap_.shutdown(); }

void WorkerImpl::drain_pending_execution() {
  if (worker_execution_drained_) {
    return;
  }
  begin_shutdown();
  folly::Promise<folly::Unit> barrier;
  auto future = barrier.getFuture();
  threadpool_.schedule([barrier = std::move(barrier)]() mutable {
    barrier.setValue(folly::unit);
  });
  std::move(future).get();

  // Destruction may run on an RPC thread with a different current device.
  device_.set_device();
  CHECK_EQ(compute_stream_->synchronize(), 0);
  CHECK_EQ(prepare_stream_->synchronize(), 0);
  worker_execution_drained_ = true;
}

bool WorkerImpl::has_request_state_cache() const {
  return std::any_of(
      kv_caches_.begin(), kv_caches_.end(), [](const KVCache& cache) {
        return cache.has_request_state();
      });
}

KVCacheCreateOptions WorkerImpl::shared_kv_cache_layout() const {
  CHECK(static_kv_cache_allocator_ != nullptr);
  KVCacheCreateOptions layout;
  layout.tensor_allocator(static_kv_cache_allocator_)
      .full_block_slot_table(static_full_block_slots_)
      .static_layout(std::shared_ptr<const StaticKVLayout>(
          static_kv_cache_allocator_, &static_kv_cache_allocator_->layout()));
  return layout;
}

void WorkerImpl::configure_shared_kv_allocation(
    const KVCacheShape& kv_cache_shape,
    KVCacheCreateOptions& create_options,
    bool use_huge_page_allocator) {
  if (KVCacheConfig::get_instance().enable_shared_kv_cache()) {
    CHECK(!use_huge_page_allocator &&
          create_options.tensor_allocator() == nullptr &&
          kv_transfer_ == nullptr)
        << "Shared KV cache owns its static allocator and does not support "
           "huge pages or cache transfer.";
    auto allocator =
        create_static_kv_tensor_allocator(kv_cache_shape, create_options);
    const StaticKVLayout& layout = allocator->layout();
    static_full_block_slots_ = std::make_shared<LinearStateSlotTable>(
        layout.num_slots(), layout.full_layer_count(), device_.unwrap());
    create_options
        .linear_state_slot_table(std::make_shared<LinearStateSlotTable>(
            layout.num_slots(), layout.num_linear_groups(), device_.unwrap()))
        .full_block_slot_table(static_full_block_slots_)
        .static_layout(
            std::shared_ptr<const StaticKVLayout>(allocator, &layout));
    static_kv_cache_allocator_ = allocator;
    create_options.tensor_allocator(std::move(allocator));
  }
}

void WorkerImpl::allocate_kv_cache_storage(const KVCacheShape& kv_cache_shape,
                                           bool use_huge_page_allocator,
                                           const KVCacheCreateOptions* layout) {
  CHECK(model_ != nullptr) << "Model is not initialized.";
  CHECK(kv_caches_.empty()) << "KV caches are already initialized.";

  auto tensor_allocator = layout ? layout->tensor_allocator() : nullptr;
  const bool has_grouped_cache = kv_cache_shape.has_grouped_cache_layout();
  if (has_grouped_cache) {
    CHECK(!::xllm::KVCacheConfig::get_instance().enable_vmm_kvcache())
        << "Grouped KV cache layout does not support VirtualMemory cache.";
  }
  const auto& args = context_.get_model_args();
  const int64_t num_layers = args.n_layers();
  KVCacheCreateOptions layout_options =
      layout ? *layout : get_kv_cache_create_options(args);
  if (layout == nullptr) {
    layout_options.indexer_cache_enabled_layers(
        resolve_indexer_cache_enabled_layers(args));
  }
  const bool enable_linear_attention = layout_options.enable_linear_attention();
  const bool enable_lighting_indexer = args.index_n_heads() > 0;
  const int32_t layerwise_split_size = parallel_args_.layerwise_split_size();
  std::vector<bool> layer_cache_owned;
  if (layerwise_split_size > 1) {
    const int32_t split_rank = parallel_args_.rank() % layerwise_split_size;
    layer_cache_owned.reserve(num_layers);
    for (int64_t layer_id = 0; layer_id < num_layers; ++layer_id) {
      layer_cache_owned.emplace_back(!is_full_attention_layer(args, layer_id) ||
                                     layer_id % layerwise_split_size ==
                                         split_rank);
    }
  }
  auto indexer_cache_enabled_layers =
      std::move(layout_options).indexer_cache_enabled_layers();

  // Check if KV cache quantization is enabled
  // "auto" (default): cache dtype aligns with model dtype (no quantization)
  // "int8": enables INT8 quantization
  const bool enable_kv_cache_quant = options_.kv_cache_dtype() == "int8";

  const bool enable_indexer_cache_quant =
      options_.indexer_cache_dtype() == "int8";
  if (enable_lighting_indexer) {
    CHECK_EQ(kv_cache_shape.has_index_cache_scale_shape(),
             enable_indexer_cache_quant)
        << "Indexer cache shape and worker quantization config must agree.";
  }

  if (enable_kv_cache_quant) {
#if !defined(USE_MLU)
    // GLM-5.2 SFA C8 is the only MLA path plumbed for packed int8 KV cache on
    // non-MLU backends. Anything else on non-MLU still hard-fails.
    if (!util::enable_mla_packed_c8(enable_kv_cache_quant, args.model_type())) {
      LOG(FATAL) << util::kNonMluKvCacheQuantRejectMsg << " got \""
                 << args.model_type() << "\".";
    }
#endif
    // Check for unsupported scenarios
    if (options_.enable_disagg_pd()) {
      LOG(FATAL) << "KV Cache quantization is not supported in PD "
                    "disaggregation mode.";
    }
  }

  // Parse mamba_ssm_dtype if specified for linear attention layers.
  torch::ScalarType ssm_dtype = dtype_;
  if (enable_linear_attention) {
    ssm_dtype = resolve_ssm_dtype(args.mamba_ssm_dtype(), dtype_);
  }

  if (::xllm::KVCacheConfig::get_instance().enable_vmm_kvcache()) {
    CHECK(tensor_allocator == nullptr)
        << "Virtual memory KV cache cannot use another tensor allocator.";
    std::vector<bool> kv_layer_owned;
    if (enable_linear_attention) {
      kv_layer_owned.reserve(static_cast<size_t>(num_layers));
      for (int64_t layer_id = 0; layer_id < num_layers; ++layer_id) {
        kv_layer_owned.emplace_back(
            !is_linear_attention_layer(layer_id,
                                       layout_options.full_attention_interval(),
                                       layout_options.layer_types()));
      }
    }
    tensor_allocator = create_vmm_kv_tensor_allocator(
        WorkerMemoryResources::get_instance().kv_cache_memory(),
        options_.model_id(),
        num_layers,
        indexer_cache_enabled_layers,
        std::move(kv_layer_owned));
  }

  KVCacheCreateOptions create_options;
  create_options.device(device_)
      .dtype(options_.kv_cache_dtype() == "fp8_e4m3" ? torch::kFloat8_e4m3fn
                                                     : dtype_)
      .conv_dtype(dtype_)
      .ssm_dtype(ssm_dtype)
      .num_layers(num_layers)
      .full_attention_interval(layout_options.full_attention_interval())
      .layer_types(std::move(layout_options).layer_types())
      .model_id(options_.model_id())
      .model_type(args.model_type())
      .enable_vmm_kvcache(
          ::xllm::KVCacheConfig::get_instance().enable_vmm_kvcache())
      .enable_linear_attention(enable_linear_attention)
      .enable_lighting_indexer(enable_lighting_indexer)
      .layer_cache_owned(std::move(layer_cache_owned))
      .indexer_cache_enabled_layers(std::move(indexer_cache_enabled_layers))
      .enable_kv_cache_quant(enable_kv_cache_quant)
      .enable_indexer_cache_quant(enable_indexer_cache_quant)
      .tensor_allocator(std::move(tensor_allocator))
      .block_size(options_.block_size())
      .head_dim(args.head_dim())
      .index_head_dim(args.index_head_dim())
      .compress_ratios(args.compress_ratios())
      .kv_source_layer_ids(args.kv_source_layer_ids());
#if defined(USE_NPU)
  create_options.enable_kv_cache_huge_page_allocator(use_huge_page_allocator);
#endif
  if (layout == nullptr) {
    configure_shared_kv_allocation(
        kv_cache_shape, create_options, use_huge_page_allocator);
  } else {
    create_options.static_layout(layout->static_layout())
        .shared_draft_cache(layout->shared_draft_cache())
        .full_block_slot_table(layout->full_block_slot_table());
    static_full_block_slots_ = create_options.full_block_slot_table();
  }

  allocate_kv_caches(kv_caches_, kv_cache_shape, create_options);
  init_hierarchy_kv_transfer(kv_cache_shape, create_options);
}

bool WorkerImpl::allocate_kv_cache(const KVCacheShape& kv_cache_shape) {
  allocate_kv_cache_storage(kv_cache_shape);

  status_ = Status::READY;
  return true;
}

void WorkerImpl::allocate_kv_cache(const KVCacheShape& shape,
                                   const KVCacheCreateOptions& layout,
                                   std::shared_ptr<KVTransfer> transfer) {
  kv_transfer_ = std::move(transfer);
  allocate_kv_cache_storage(shape, kv_transfer_ != nullptr, &layout);
  status_ = Status::READY;
}

void WorkerImpl::register_kv_transfer(const KVCacheShape& kv_cache_shape) {
  kv_transfer_->configure_cache_layout(
      parallel_args_, context_.get_model_args(), options_.block_size(), false);
  kv_transfer_->register_kv_cache(kv_caches_, kv_cache_shape, dtype_);
}

bool WorkerImpl::allocate_kv_cache_with_transfer(
    const KVCacheShape& kv_cache_shape) {
  CHECK(model_ != nullptr) << "Model is not initialized.";
  CHECK(kv_caches_.empty()) << "KV caches are already initialized.";

  const ModelArgs& model_args = context_.get_model_args();
  std::unique_ptr<VmmKVTransferProvider> memory_provider;
#if defined(USE_NPU)
  if (::xllm::KVCacheConfig::get_instance().enable_vmm_kvcache()) {
    memory_provider = create_vmm_kv_transfer_provider(
        WorkerMemoryResources::get_instance().kv_cache_memory(),
        GlobalVirtualMemoryRegion::get_instance());
  }
#endif
  kv_transfer_ = KVTransferFactory::create(options_.transfer_listen_port(),
                                           device_,
                                           model_args.model_type(),
                                           options_.model_id(),
                                           std::move(memory_provider));
  if (kv_transfer_ == nullptr) {
    LOG(ERROR) << "Failed to create KV cache transfer backend.";
    return false;
  }
  kv_transfer_->initialize(device_.index());

#if defined(USE_MLU)
  constexpr bool use_huge_page_allocator = false;
#else
  constexpr bool use_huge_page_allocator = true;
#endif
  allocate_kv_cache_storage(kv_cache_shape, use_huge_page_allocator);
  register_kv_transfer(kv_cache_shape);

  status_ = Status::READY;
  return true;
}

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
bool WorkerImpl::allocate_kv_cache_with_transfer(
    std::shared_ptr<KVTransfer> kv_transfer,
    const KVCacheShape& kv_cache_shape) {
  CHECK(model_ != nullptr) << "Model is not initialized.";
  CHECK(kv_caches_.empty()) << "KV caches are already initialized.";

  kv_transfer_ = kv_transfer;

  allocate_kv_cache_storage(kv_cache_shape, /*use_huge_page_allocator=*/true);

  register_kv_transfer(kv_cache_shape);

  status_ = Status::READY;
  return true;
}
#endif

void WorkerImpl::get_cache_info(uint64_t& cluster_id,
                                std::string& addr,
                                uint16_t& port) {
  cluster_id = 0;
  addr.clear();
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
  if (kv_transfer_) {
    kv_transfer_->get_cache_info(cluster_id, addr);
  }
#endif
  port = options_.transfer_listen_port();
}

bool WorkerImpl::link_cluster(const std::vector<uint64_t>& cluster_ids,
                              const std::vector<std::string>& addrs,
                              const std::vector<uint16_t>& ports) {
  return worker_rendezvous_->link_cluster(cluster_ids, addrs, ports);
}

bool WorkerImpl::unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                                const std::vector<std::string>& addrs,
                                const std::vector<uint16_t>& ports) {
  return worker_rendezvous_->unlink_cluster(cluster_ids, addrs, ports);
}

bool WorkerImpl::link_p2p(const std::string& remote_addr) {
  return worker_rendezvous_->link_p2p(remote_addr);
}

bool WorkerImpl::unlink_p2p(const std::string& remote_addr) {
  return worker_rendezvous_->unlink_p2p(remote_addr);
}

std::tuple<int64_t, int64_t> WorkerImpl::estimate_kv_cache_capacity() {
  CHECK(model_ != nullptr) << "Model is not initialized.";
  size_t torch_cache = 0;
  size_t torch_largest_block = 0;
  int32_t device_id = device_.index();
  Device::empty_cache(device_id);
#if defined(USE_NPU)
  // get torch's cache memory size
  c10_npu::NPUCachingAllocator::cacheInfo(
      device_id, &torch_cache, &torch_largest_block);
#endif
  const auto available_memory = device_.free_memory();
  const auto total_memory = device_.total_memory();
  return {available_memory + torch_cache, total_memory};
}

void WorkerImpl::process_group_test() {
  device_.set_device();

  // create random tensors
  const auto options = torch::dtype(torch::kHalf).device(device_);
  torch::Tensor tensor = torch::randn({10, 10}, options);
  // call allreduce
  parallel_state::reduce(tensor, parallel_args_.process_group_);
  // call allgather
  parallel_state::gather(tensor, parallel_args_.process_group_);
}

bool WorkerImpl::can_prepare_npu_graph_decode_input(
    const BatchInputMeta& meta) const {
  return can_prepare_without_compute_stream_wait() &&
         enable_schedule_overlap() &&
         (meta.batch_forward_type.is_mixed() ||
          (meta.batch_forward_type.is_decode() && meta.q_max_seq_len <= 1));
}

bool WorkerImpl::can_prepare_without_compute_stream_wait() const {
#if defined(USE_NPU)
  return options_.enable_graph() && options_.enable_graph_double_buffer() &&
         (options_.backend() == "llm" || options_.backend() == "vlm");
#else
  return false;
#endif
}

bool WorkerImpl::can_skip_npu_graph_decode_sync(
    const BatchInputMeta& meta) const {
#if defined(USE_NPU)
  return meta.batch_forward_type.is_decode() &&
         can_prepare_npu_graph_decode_input(meta) &&
         options_.kv_cache_transfer_mode() != "PUSH";
#else
  (void)meta;
  return false;
#endif
}

folly::SemiFuture<std::tuple<int64_t, int64_t>>
WorkerImpl::estimate_kv_cache_capacity_async() {
  folly::Promise<std::tuple<int64_t, int64_t>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    const auto output = this->estimate_kv_cache_capacity();
    promise.setValue(output);
  });
  return future;
}

torch::Tensor WorkerImpl::remap_logits_indices(
    const torch::Tensor& logits_indices,
    const ParallelInput& parallel_input,
    const torch::Tensor& hidden_states) const {
  const auto& dp_token_counts = parallel_input.dp_global_token_nums;
  const int64_t hidden_num_rows = hidden_states.size(/*dim=*/0);
  if (dp_token_counts.size() <= 1 || hidden_num_rows == 0) {
    return logits_indices;
  }

  const auto& mapping = context_.get_parallel_args().mapping_data();
  const auto attn_dp = mapping.find(/*key=*/"attnDp");
  if (attn_dp == mapping.end()) {
    return logits_indices;
  }
  const auto rank = attn_dp->find(/*key=*/"rank");
  if (rank == attn_dp->end()) {
    return logits_indices;
  }

  const int64_t dp_rank = rank->get<int64_t>();
  CHECK_GE(dp_rank, 0) << "invalid attnDp rank";
  CHECK_LT(dp_rank, static_cast<int64_t>(dp_token_counts.size()))
      << "attnDp rank exceeds dp_global_token_nums";

  const int64_t local_selected_rows = logits_indices.numel();
  const int64_t local_token_count = dp_token_counts[dp_rank];
  if (hidden_num_rows == local_token_count ||
      hidden_num_rows == local_selected_rows) {
    return logits_indices;
  }

  const int64_t dp_offset = std::accumulate(
      dp_token_counts.begin(), dp_token_counts.begin() + dp_rank, int64_t{0});

  const auto& padding_idx =
      parallel_input.dp_ep_padding_data.lm_head_skip_padding_token_indices();
  const int64_t padding_size = padding_idx.defined() ? padding_idx.numel() : 0;
  const bool remap_padding = padding_size > 0 && hidden_num_rows > padding_size;
  if (dp_offset == 0 && !remap_padding) {
    return logits_indices;
  }

  const auto cpu_index_options =
      torch::dtype(/*dtype=*/torch::kLong).device(/*device=*/torch::kCPU);
  const auto selected_cpu = logits_indices.to(cpu_index_options);
  const int64_t max_logical_selected =
      selected_cpu.max().item<int64_t>() + dp_offset;
  if (remap_padding && max_logical_selected < padding_size) {
    return padding_idx.to(cpu_index_options)
        .index_select(/*dim=*/0, selected_cpu + dp_offset)
        .to(torch::dtype(logits_indices.scalar_type())
                .device(hidden_states.device()),
            /*non_blocking=*/false)
        .contiguous();
  }

  if (dp_offset == 0 || max_logical_selected >= hidden_num_rows) {
    return logits_indices;
  }

  torch::Tensor remapped =
      logits_indices.to(hidden_states.device(), /*non_blocking=*/false)
          .contiguous();
  return (remapped + dp_offset).to(remapped.scalar_type()).contiguous();
}

ModelOutput WorkerImpl::forward_model(const torch::Tensor& tokens,
                                      const torch::Tensor& positions,
                                      ModelParamsView& params) {
#if defined(USE_NPU)
  if (!params.meta.host_writeback.empty()) {
    CHECK(hierarchy_kv_transfer_ != nullptr);
    auto producer = device_.current_stream();
    auto writeback = hierarchy_kv_transfer_->start_prefill_writeback(
        hierarchy_kv_cache_role_.value_or(
            HierarchyKVTransfer::CacheRole::TARGET),
        params,
        *producer);
    if (writeback) {
      auto prior = std::exchange(params.parallel.layer_synchronizer, writeback);
      auto output =
          model_executor_->forward(tokens, positions, kv_caches_, params);
      CHECK(output.hidden_states.defined())
          << "Prefill failed during Host writeback";
      writeback->finish();
      params.parallel.layer_synchronizer = std::move(prior);
      return output;
    }
  }
#endif
  return model_executor_->forward(tokens, positions, kv_caches_, params);
}

void WorkerImpl::prepare_linear_state_cache(const ModelParamsView& params) {
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_CUDA) || \
    defined(USE_MUSA)
  bool reads_distinct_state = false;
#if defined(USE_NPU)
  const ModelArgs& args = context_.get_model_args();
  const bool is_python_model =
      ModelConfig::is_python_model_impl(context_.get_model_impl());
  reads_distinct_state =
      (is_python_model && is_glm5_next_target_model_type(args.model_type()) &&
       params.meta.batch_forward_type.no_decode()) ||
      (!is_python_model && is_qwen3_5_target_model_type(args.model_type()));
#endif
  restore_linear_state_slots(kv_caches_,
                             params.embedding.linear_state_ids,
                             params.embedding.linear_state_read_ids,
                             params.linear_state_validity_mask,
                             reads_distinct_state);
#endif
}

template <typename Input>
void WorkerImpl::prepare_schedule_overlap(const Input& input) {
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_CUDA) || \
    defined(USE_MUSA)
  if (has_request_state_cache()) {
    c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
    CHECK(compute_stream_->wait_event(input.runtime.metadata_ready_event))
        << "failed to wait input metadata ready event on compute stream";
    prepare_linear_state_cache(ModelParamsView(input.input_params));
  }
#else
  (void)input;
#endif
}

template <typename Input>
void WorkerImpl::finalize_no_sync_output(ForwardOutput& output,
                                         const Input& input,
                                         ForwardCompletion completion) {
  if (completion == ForwardCompletion::CALLER_RETAINS_INPUT) {
    return;
  }
  output.retained_inputs.emplace_back(std::make_shared<Input>(input.clone()));
  if (completion == ForwardCompletion::RECORD_EVENT) {
    output.ready_event = device_.current_stream()->record_event_or_sync();
  }
}

template <typename Input>
std::optional<ForwardOutput> WorkerImpl::step_for_schedule_overlap_impl(
    const Input& input,
    const std::function<void()>& prepare_sampling) {
  prepare_schedule_overlap(input);
  // Composite workers own their phase dispatch in step(). Leaf workers
  // override this method when they can expose a no-sync forward boundary.
  if (prepare_sampling) {
    prepare_sampling();
  }
  return step(input);
}

std::optional<ForwardOutput> WorkerImpl::step_for_schedule_overlap(
    const LlmForwardInput& input,
    const std::function<void()>& prepare_sampling) {
  return step_for_schedule_overlap_impl(input, prepare_sampling);
}

#if defined(USE_NPU)
bool WorkerImpl::uses_npu_dp_ep_padding() const {
  const ParallelArgs& parallel_args = context_.get_parallel_args();
  return !parallel_args.mapping_data().empty() &&
         parallel_args.cp_size() <= 1 &&
         (parallel_args.dp_size() > 1 || parallel_args.ep_size() > 1);
}

DpEpPaddingData WorkerImpl::build_dp_ep_padding_data(
    const std::vector<int32_t>& token_sizes,
    const std::vector<int32_t>& raw_token_sizes,
    bool is_prefill) const {
  DpEpPadding padding(make_cpu_tensor(token_sizes),
                      raw_token_sizes.empty()
                          ? torch::Tensor()
                          : make_cpu_tensor(raw_token_sizes),
                      context_.get_model_args().num_experts_per_tok(),
                      context_.get_parallel_args().mapping_data(),
                      device_,
                      dtype_,
                      is_prefill);
  return padding.build();
}

void WorkerImpl::prepare_dp_ep_padding(const ModelParamsView& params) const {
  const auto& meta = params.meta;
  params.parallel.dp_ep_padding_data = build_dp_ep_padding_data(
      params.parallel.dp_global_token_nums,
      params.parallel.raw_dp_global_token_nums,
      meta.batch_forward_type.no_decode() ||
          (meta.batch_forward_type.is_decode() && meta.q_max_seq_len > 1));
}

#endif

void WorkerImpl::initialize_shared_full_blocks(
    const std::vector<int32_t>& full_block_rows,
    const std::vector<uint64_t>& full_block_lease_epochs,
    Stream& prepare_stream) {
  if (static_kv_cache_allocator_ == nullptr || full_block_rows.empty() ||
      !static_kv_cache_allocator_->needs_full_block_initialization(
          full_block_rows, full_block_lease_epochs)) {
    return;
  }
  c10::StreamGuard stream_guard = prepare_stream.set_stream_guard();
  // Reused rows may still be read by the preceding batch. A caller on the
  // compute stream already orders those reads before initialization.
  if (prepare_stream.get_stream()->unwrap() !=
      compute_stream_->get_stream()->unwrap()) {
    prepare_stream.wait_stream(*compute_stream_);
  }
  static_kv_cache_allocator_->initialize_full_blocks(full_block_rows,
                                                     full_block_lease_epochs);
}

std::optional<ForwardOutput> WorkerImpl::step(
    const DiTForwardInput& /*inputs*/) {
  LOG(FATAL) << "Native DiT input requires a DiT worker";
  return std::nullopt;
}

folly::SemiFuture<std::optional<ForwardOutput>> WorkerImpl::step_async(
    const DiTForwardInput& /*inputs*/) {
  LOG(FATAL) << "Native DiT input requires a DiT worker";
  return folly::makeSemiFuture(std::optional<ForwardOutput>{});
}

std::optional<ForwardOutput> WorkerImpl::execute_no_sync_on_stream(
    const LlmForwardInput& /*input*/,
    Stream& /*compute_stream*/,
    ForwardCompletion /*completion*/,
    const std::function<void()>& /*prepare_sampling*/) {
  LOG(FATAL) << "execute_no_sync_on_stream is not supported by this worker";
  return std::nullopt;
}

template <typename Input>
void build_dummy_forward_input(Input& input,
                               int32_t query_width,
                               const ModelContext& context) {
  const torch::Device device = context.get_tensor_options().device();
  auto token_options = input.token_ids.defined()
                           ? input.token_ids.options()
                           : torch::TensorOptions().dtype(torch::kInt32);
  auto position_options = input.positions.defined()
                              ? input.positions.options()
                              : torch::TensorOptions().dtype(torch::kInt32);
  input.token_ids = torch::ones({query_width}, token_options.device(device));
  input.positions = torch::arange(query_width, position_options.device(device));
  input.input_params.embedding.linear_state_indices = torch::zeros(
      {query_width}, token_options.dtype(torch::kInt32).device(device));
  if (ModelConfig::is_python_model_impl(context.get_model_impl())) {
    auto& execution_batch = input.input_params.meta.execution_batch;
    execution_batch.num_reqs = 0;
    execution_batch.num_tokens = query_width;
    execution_batch.num_scheduled_tokens.clear();
    execution_batch.num_computed_tokens.clear();
    execution_batch.is_prefilling.clear();
    execution_batch.query_start_loc = {0};
  }
}

template <typename Input>
void WorkerImpl::prepare_dummy_input(Input& input) {
  const auto& params = input.input_params;
  if (params.meta.num_sequences == 0 &&
      (!input.token_ids.defined() || input.token_ids.numel() == 0) &&
      !params.meta.batch_forward_type.is_empty() &&
      (parallel_args_.dp_size() > 1 || parallel_args_.ep_size() > 1 ||
       !parallel_args_.mapping_data().empty())) {
    build_dummy_forward_input(input, /*query_width=*/1, context_);
  }
}

// Inline worker hooks call these specializations from other translation units.
template void WorkerImpl::prepare_dummy_input(LlmForwardInput& input);
template void WorkerImpl::prepare_dummy_input(VlmForwardInput& input);

std::shared_ptr<const JsonObjectGrammar> WorkerImpl::ensure_json_object_grammar(
    bool reasoning_enabled) {
  CHECK(tokenizer_ != nullptr)
      << "JSON object grammar requires a worker tokenizer";
  std::lock_guard<std::mutex> lock(json_object_grammar_mutex_);
  std::shared_ptr<const JsonObjectGrammar>* grammar =
      reasoning_enabled ? &json_reasoning_grammar_ : &json_object_grammar_;
  if (*grammar != nullptr) {
    return *grammar;
  }
  std::string error;
  *grammar = JsonObjectGrammar::create_from_tokenizer(
      *tokenizer_,
      context_.get_model_args().eos_token_id(),
      context_.get_model_args().stop_token_ids(),
      context_.get_model_args().vocab_size(),
      reasoning_enabled,
      &error);
  if (*grammar == nullptr) {
    LOG(ERROR) << "Failed to create JSON object grammar"
               << (reasoning_enabled ? " (reasoning)" : "") << ": " << error;
  }
  return *grammar;
}

template <typename Input>
void WorkerImpl::restore_json_object_states(Input& input) {
  std::vector<JsonObjectGrammarState> states;
  states.reserve(input.json_object_state_snapshots.size());
  for (const auto& snapshot : input.json_object_state_snapshots) {
    if (!snapshot.enabled) {
      states.emplace_back();
      continue;
    }

    std::shared_ptr<const JsonObjectGrammar> grammar =
        ensure_json_object_grammar(snapshot.reasoning_enabled);
    CHECK(grammar != nullptr) << "Failed to restore JSON object grammar";

    JsonObjectGrammarState state = grammar->restore_state(snapshot);
    CHECK(state.is_valid())
        << "Serialized JSON object grammar state is invalid";
    states.emplace_back(std::move(state));
  }
  input.json_object_states = std::move(states);
  input.json_object_state_snapshots.clear();
}

template <typename Input>
void WorkerImpl::prepare_work_before_execute(const Input& input,
                                             Input& processed_input,
                                             Stream* prepare_stream,
                                             bool record_ready_event) {
  if (!input.json_object_state_snapshots.empty()) {
    auto restored_input = input.clone();
    restore_json_object_states(restored_input);
    prepare_work_before_execute(
        restored_input, processed_input, prepare_stream, record_ready_event);
    return;
  }
  Stream& stream =
      prepare_stream == nullptr ? *prepare_stream_ : *prepare_stream;
#if defined(USE_NPU)
  // Serialize prepare-stream H2D copies with ACL graph capture.
  std::optional<std::unique_lock<std::mutex>> lock_guard;
  if (options_.enable_graph()) {
    lock_guard.emplace(
        npu::DeviceCaptureLock::get_instance().get_lock(device_.index()));
  }
#endif
  c10::StreamGuard stream_guard = stream.set_stream_guard();
  if (enable_schedule_overlap() && !can_prepare_without_compute_stream_wait()) {
    stream.wait_stream(*compute_stream_);
  }
  CHECK(stream.wait_event(input.runtime.metadata_ready_event))
      << "failed to wait input metadata ready event on worker prepare stream";

  processed_input = input.to(device_, dtype_);
  // Packed RPC/SHM inputs may deserialize JSON snapshots during Input::to.
  if (processed_input.json_object_states.empty() &&
      !processed_input.json_object_state_snapshots.empty()) {
    restore_json_object_states(processed_input);
  }
  move_tensor_to_device_if_needed(processed_input.token_ids, device_);
  move_tensor_to_device_if_needed(processed_input.positions, device_);
  move_tensor_to_device_if_needed(
      processed_input.sampling_params.logits_indices(), device_);

  auto& params = processed_input.input_params;
  params.meta.num_speculative_tokens = options_.num_speculative_tokens();
  prepare_model_input(processed_input);
  if (params.meta.num_sequences != 0 ||
      (processed_input.token_ids.defined() &&
       processed_input.token_ids.numel() != 0)) {
    const auto& full_block_rows = params.embedding.full_block_slot_rows;
    const auto& linear_state_rows = params.embedding.linear_state_slot_rows;
    if (static_kv_cache_allocator_ != nullptr &&
        (!full_block_rows.empty() || !linear_state_rows.empty())) {
      const auto shared_cache = std::find_if(
          kv_caches_.begin(), kv_caches_.end(), [](const KVCache& cache) {
            return cache.is_static_shared();
          });
      CHECK(shared_cache != kv_caches_.end());
      if (!full_block_rows.empty()) {
        initialize_shared_full_blocks(
            full_block_rows, params.embedding.full_block_lease_epochs, stream);
        shared_cache->update_full_block_rows(full_block_rows);
      }
      shared_cache->update_linear_state_slots(linear_state_rows);
    }
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_CUDA) || \
    defined(USE_MUSA)
    ModelParamsView execution_params(params);
#if defined(USE_NPU)
    const auto& meta = params.meta;
    if (context_.get_model_args().enable_mla() &&
        (meta.batch_forward_type.is_chunked_prefill() ||
         (meta.batch_forward_type.is_decode() && meta.q_max_seq_len > 1))) {
      prepare_mla_prefixcache_inputs(execution_params);
    }

    if (owns_npu_parallel_input_prepare() && uses_npu_dp_ep_padding()) {
      prepare_dp_ep_padding(execution_params);
    }
    prepare_expert_input(execution_params.expert);
#endif

    if (has_request_state_cache()) {
#if defined(USE_MLU)
      const auto rows = get_mlu_linear_state_rows(execution_params);
#else
      const auto rows = get_host_linear_state_rows(execution_params);
#endif
      if (rows.empty_shard) {
        execution_params.linear_state_validity_mask.clear();
      } else {
        execution_params.linear_state_validity_mask =
            build_linear_state_mask(rows.cached_tokens, rows.active_rows);
      }
      // Overlap restores in the worker thread on compute_stream_, after the
      // preceding chunk finishes writing its live slots.
      if (!enable_schedule_overlap()) {
        prepare_linear_state_cache(execution_params);
      }
    }
#if defined(USE_NPU)
    if (can_prepare_npu_graph_decode_input(params.meta)) {
      model_executor_->prepare_graph_input(processed_input.token_ids,
                                           processed_input.positions,
                                           kv_caches_,
                                           execution_params);
    }
#endif
#endif
  }

  processed_input.runtime.metadata_ready_event =
      record_ready_event ? stream.record_event_or_sync() : nullptr;
}

void WorkerImpl::observe_execution_memory(bool is_warmup) {
  const auto& cache_config = KVCacheConfig::get_instance();
  if ((!cache_config.enable_vmm_kvcache() &&
       !LoadConfig::get_instance().enable_vmm_weights()) ||
      !cache_config.vmm_elastic()) {
    return;
  }
  if (is_warmup) {
    CHECK(compute_stream_ != nullptr);
    CHECK_EQ(compute_stream_->synchronize(), 0)
        << "Failed to finish elastic VMM execution warmup";
  }
  PhysicalPagePool::get_instance().observe_execution_memory();
}

template <typename Input>
folly::SemiFuture<std::optional<ForwardOutput>> WorkerImpl::step_async_impl(
    const Input& input) {
  Input input_on_device;

  prepare_work_before_execute(input, input_on_device);

  folly::Promise<std::optional<ForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this,
                        input = std::move(input_on_device),
                        promise = std::move(promise)]() mutable {
    set_hierarchy_layer_synchronizer(input.input_params);

    std::optional<ForwardOutput> output;
    if (enable_schedule_overlap()) {
      output = schedule_overlap_.execute(*this, input);
    } else {
      output = this->step(input);
      observe_execution_memory(input.input_params.meta.is_graph_warmup);
      if (output.has_value()) {
        output->is_graph_warmup = input.input_params.meta.is_graph_warmup;
      }
    }
#if defined(USE_NPU)
    if (!input.input_params.meta.host_writeback.empty() &&
        !hierarchy_kv_cache_role_.has_value()) {
      // The enclosing step has enqueued target and draft copies on the same
      // Fabric stream. This event certifies the worker's full share.
      hierarchy_kv_transfer_->record_writeback_completion(
          input.input_params.meta.batch_id);
    }
#endif
    promise.setValue(std::move(output));
  });
  return future;
}

ForwardOutput WorkerImpl::get_last_step_result() {
  return schedule_overlap_.consume();
}

folly::SemiFuture<folly::Unit> WorkerImpl::process_group_test_async() {
  folly::Promise<folly::Unit> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    this->process_group_test();
    promise.setValue();
  });
  return future;
}

folly::SemiFuture<bool> WorkerImpl::init_model_async(
    const std::string& model_weights_path,
    int32_t random_seed,
    MasterStatus master_status) {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this,
                        model_weights_path,
                        random_seed,
                        master_status,
                        promise = std::move(promise)]() mutable {
    auto status =
        this->init_model(model_weights_path, random_seed, master_status);
    promise.setValue(status);
  });

  return future;
}

bool WorkerImpl::virtual_memory_sleep(MasterStatus master_status) {
  // The memory for kvcache and model weights from hbm is released by the
  // virtual memory manager;
  if (master_status == MasterStatus::LIGHT_SLEEP) {
    // only load model weights to host memory.
    auto model_loader =
        ModelLoader::create(model_weights_path_, options_.backend());
    model_->lazy_load_model(std::move(model_loader));
  } else if (master_status == MasterStatus::DEEP_SLEEP) {
    // only release model weights from host memory.
    model_->free_model_weights();
  }
  return true;
}

bool WorkerImpl::sleep(MasterStatus master_status, uint64_t transition_id) {
  return residency_state_.sleep(
      master_status, transition_id, [this, master_status]() {
        return virtual_memory_sleep(master_status);
      });
}

bool WorkerImpl::start_profile() {
  const auto& cfg = ProfileConfig::get_instance();
  LOG(INFO) << "Starting profiling with backend: " << cfg.profile_backend();
#if defined(USE_NPU)
  if (cfg.profile_backend() != "ascend" && cfg.profile_backend() != "torch") {
    LOG(ERROR) << "NPU profiling requires --profile_backend=torch or ascend.";
    return false;
  }
  const std::string profile_dir = cfg.profile_dir();
  const bool use_torch = cfg.profile_backend() == "torch";
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [this, profile_dir, use_torch, promise = std::move(promise)]() mutable {
        promise.setWith([this, &profile_dir, use_torch]() {
          // Drain torch_npu's host dispatch queue as well as device streams.
          c10_npu::device_synchronize();
          if (use_torch) {
            return NpuTorchProfiler::get_instance().start(
                profile_dir, device_.index(), parallel_args_.rank());
          }
          return NpuProfiler::get_instance().start(profile_dir,
                                                   device_.index());
        });
      });
  return std::move(future).get();
#elif defined(USE_CUDA)
  if (cfg.profile_backend() == "cuda") {
    // Capture-range only; requires the server to run under nsys.
    return CudaProfiler::get_instance().start();
  }
  LOG(ERROR) << "Unsupported CUDA profiling backend: " << cfg.profile_backend();
  return false;
#elif defined(USE_DCU) || defined(USE_MUSA)
  // Default "torch" backend records in-process via Kineto. CPU-op capture uses
  // thread-local callbacks, so enable it on the compute thread that runs the
  // forward pass rather than on the RPC handler thread.
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([promise = std::move(promise)]() mutable {
    promise.setValue(TorchProfiler::get_instance().start());
  });
  return std::move(future).get();
#else
  LOG(ERROR) << "Profiling is not supported on this platform.";
  return false;
#endif
}

bool WorkerImpl::stop_profile() {
  const auto& cfg = ProfileConfig::get_instance();
  LOG(INFO) << "Stopping profiling with backend: " << cfg.profile_backend();
#if defined(USE_NPU)
  if (cfg.profile_backend() != "ascend" && cfg.profile_backend() != "torch") {
    LOG(ERROR) << "NPU profiling requires --profile_backend=torch or ascend.";
    return false;
  }
  const bool use_torch = cfg.profile_backend() == "torch";
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [this, use_torch, promise = std::move(promise)]() mutable {
        promise.setWith([this, use_torch]() {
          c10_npu::device_synchronize();
          if (use_torch) {
            return NpuTorchProfiler::get_instance().stop(device_.index());
          }
          return NpuProfiler::get_instance().stop(device_.index());
        });
      });
  return std::move(future).get();
#elif defined(USE_CUDA)
  if (cfg.profile_backend() == "cuda") {
    return CudaProfiler::get_instance().stop();
  }
  LOG(ERROR) << "Unsupported CUDA profiling backend: " << cfg.profile_backend();
  return false;
#elif defined(USE_DCU) || defined(USE_MUSA)
  const std::string profile_dir = cfg.profile_dir();
  const int32_t rank = parallel_args_.rank();
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [profile_dir, rank, promise = std::move(promise)]() mutable {
        promise.setValue(TorchProfiler::get_instance().stop(profile_dir, rank));
      });
  return std::move(future).get();
#else
  LOG(ERROR) << "Profiling is not supported on this platform.";
  return false;
#endif
}

bool WorkerImpl::wakeup(const WakeupOptions& options) {
  return residency_state_.wakeup(options, [this, &options]() {
    if (!options.remote_addrs.empty()) {
#if defined(USE_NPU)
      return wakeup_from_remote_weights(options);
#else
      LOG(ERROR) << "Remote weight wakeup only supports npu device.";
      return false;
#endif
    }

    if (options.master_status == MasterStatus::LIGHT_SLEEP) {
      model_->reload_model_weights();
    } else if (options.master_status == MasterStatus::DEEP_SLEEP) {
      load_model(ModelLoader::create(model_weights_path_, options_.backend()));
    }
    return true;
  });
}

#if defined(USE_NPU)
bool WorkerImpl::wakeup_from_remote_weights(const WakeupOptions& options) {
  if (options.src_weight_segments.size() != options.remote_addrs.size()) {
    LOG(ERROR) << "remote_addrs and src_weight_segments size mismatch: "
               << options.remote_addrs.size() << " vs "
               << options.src_weight_segments.size();
    return false;
  }

  auto& memory_resources = WorkerMemoryResources::get_instance();
  const std::optional<WeightAllocationInfo> weight_allocation =
      memory_resources.get_weight_allocation_info(options_.model_id());
  if (!weight_allocation.has_value() ||
      weight_allocation->base_ptr == nullptr ||
      weight_allocation->num_pages == 0) {
    LOG(ERROR) << "Weight region not initialized for model "
               << options_.model_id();
    return false;
  }

  auto& global_virtual_memory_region =
      GlobalVirtualMemoryRegion::get_instance();
  if (!global_virtual_memory_region.is_initialized()) {
    LOG(ERROR) << "GlobalVirtualMemoryRegion not initialized";
    return false;
  }
  if (!weight_transfer_) {
    LOG(ERROR) << "MooncakeWeightTransfer not initialized";
    return false;
  }

  // Destination is always contiguous (local allocation).
  uint64_t dst_base_offset =
      reinterpret_cast<uintptr_t>(weight_allocation->base_ptr) -
      reinterpret_cast<uintptr_t>(global_virtual_memory_region.base_vaddr());
  for (size_t i = 0; i < options.remote_addrs.size(); ++i) {
    const auto& segments = options.src_weight_segments[i];
    uint64_t dst_offset = dst_base_offset;
    // Pull each segment from source, writing sequentially to destination.
    for (const auto& seg : segments) {
      if (!weight_transfer_->pull_weights(
              options.remote_addrs[i], seg.offset, dst_offset, seg.size)) {
        LOG(ERROR) << "Failed to pull remote weight segment from "
                   << options.remote_addrs[i] << ", src_offset=" << seg.offset
                   << ", size=" << seg.size;
        return false;
      }
      dst_offset += seg.size;
    }
  }

  model_->reload_model_weights_from_device();
  return true;
}
#endif

// initialize model, cache manager. async call
bool WorkerImpl::init_model(const std::string& model_weights_path,
                            int32_t random_seed,
                            MasterStatus master_status) {
  return residency_state_.initialize(
      master_status, [this, &model_weights_path, random_seed, master_status]() {
        device_.set_seed(random_seed);
        auto loader =
            ModelLoader::create(model_weights_path, options_.backend());
        auto tokenizer = loader->tokenizer();
        auto context = load_model_config(
            loader->model_args(), loader->quant_args(), tokenizer.get());
        return init_model_impl(std::move(loader),
                               std::move(context),
                               std::move(tokenizer),
                               master_status);
      });
}

bool WorkerImpl::init_model(std::unique_ptr<ModelLoader> loader,
                            ModelContext context,
                            std::unique_ptr<Tokenizer> tokenizer,
                            int32_t random_seed,
                            MasterStatus master_status) {
  return residency_state_.initialize(master_status, [&]() {
    device_.set_seed(random_seed);
    return init_model_impl(std::move(loader),
                           std::move(context),
                           std::move(tokenizer),
                           master_status);
  });
}

ModelContext WorkerImpl::load_model_config(ModelArgs args,
                                           const QuantArgs& quant_args,
                                           Tokenizer* tokenizer) {
  validate_shared_kv_cache_config(args, options_, parallel_args_);
  const bool embedding_mode = options_.task_type() == "embed";
  args.embedding_mode(embedding_mode);
  torch::ScalarType dtype = util::parse_dtype(args.dtype(), device_);

  if (tokenizer) {
    const int64_t tokenizer_vocab_size = tokenizer->vocab_size();
    int64_t model_vocab_size = args.vocab_size();
    // use tokenizer vocab size if model vocab size is not set
    if (model_vocab_size <= 0) {
      LOG(WARNING)
          << "Model vocab size is not set, using tokenizer vocab size: "
          << tokenizer_vocab_size;
      args.vocab_size(tokenizer_vocab_size);
    } else if (tokenizer_vocab_size > model_vocab_size) {
      LOG(WARNING) << "Unsafe vocab mismatch: tokenizer: "
                   << tokenizer_vocab_size << ", model: " << model_vocab_size;
    }
  }
  if (options_.enable_speculative_decode() && !options_.is_draft_engine() &&
      SpeculativeConfig::is_block_diffusion_algorithm(
          options_.speculative_algorithm())) {
    apply_block_diffusion_target_config(args,
                                        options_.draft_model_path().value());
  }
  if (embedding_mode && !args.layers_to_capture().empty()) {
    options_.enable_graph_aux_hidden_states(/*value=*/true);
  }
  // create model context
  auto tensor_options = torch::dtype(dtype).device(device_);
  ModelContext context(
      parallel_args_,
      args,
      quant_args,
      tensor_options,
      options_.num_speculative_tokens(),
      options_.enable_chunked_prefill(),
      ModelBatchLimits{.max_tokens_per_batch = options_.max_tokens_per_batch(),
                       .max_seqs_per_batch = options_.max_seqs_per_batch()},
      options_.enable_fia_decode(),
      options_.is_draft_engine(),
      options_.speculative_algorithm());
  context.set_model_impl(options_.model_impl());
  context.set_extension_impl(options_.extension_impl());
  context.set_model_id(options_.model_id());
  FlashComm1Options flash_comm1_options;
  flash_comm1_options.enable_flashcomm1 = options_.enable_flashcomm1();
  flash_comm1_options.min_prefill_tokens =
      options_.flashcomm1_min_prefill_tokens();
  flash_comm1_options.enable_mmrs_fusion = options_.enable_mmrs_fusion();
  flash_comm1_options.mmrs_comm_mode = options_.mmrs_comm_mode();
  context.set_flash_comm1_options(flash_comm1_options);

  return context;
}

bool WorkerImpl::init_model_impl(std::unique_ptr<ModelLoader> model_loader,
                                 ModelContext context,
                                 std::unique_ptr<Tokenizer> tokenizer,
                                 MasterStatus master_status) {
  model_weights_path_ = model_loader->model_weights_path();
  context_ = std::move(context);
  parallel_args_ = context_.get_parallel_args();
  dtype_ = context_.get_tensor_options().dtype().toScalarType();
  tokenizer_ = std::move(tokenizer);
  // init model, create model executor
  bool status = this->init_model(context_);
  if (!status) {
    LOG(ERROR) << "init_model failed";
    return false;
  }

  if (tokenizer_) {
    if (ensure_json_object_grammar(/*reasoning_enabled=*/false) == nullptr) {
      LOG(WARNING) << "JSON object grammar warmup failed; will retry lazily";
    }
    if (ensure_json_object_grammar(/*reasoning_enabled=*/true) == nullptr) {
      LOG(WARNING) << "JSON reasoning grammar warmup failed; will retry lazily "
                      "on demand";
    }
  }

  int32_t tp_world_size = parallel_args_.world_size();
  if (parallel_args_.tp_group_) {
    tp_world_size = parallel_args_.tp_group_->world_size();
  }

  const int32_t prev_threads = torch::get_num_threads();
  LOG(INFO) << "Temporarily setting ATen threads to 1 during weight loading"
            << ", tp_world_size=" << tp_world_size
            << ", prev_threads=" << prev_threads;
  {
    ScopedAtenLoadThreads scoped_load_threads;
    if (master_status == MasterStatus::WAKEUP) {
      this->load_model(std::move(model_loader));
    } else if (master_status == MasterStatus::LIGHT_SLEEP) {
      this->lazy_load_model(std::move(model_loader));
    }
  }

  LOG(INFO) << "Weight loading completed, restored ATen threads="
            << torch::get_num_threads();

  status_ = Status::LOADED;
  return true;
}

torch::Tensor WorkerImpl::select_hidden_states_for_embedding(
    const ModelOutput& model_output) const {
  if (context_.get_model_args().layers_to_capture().empty()) {
    return model_output.hidden_states;
  }
  CHECK(model_output.aux_hidden_states.defined())
      << "Captured hidden states are required but the model did not return "
         "aux_hidden_states";
  return model_output.aux_hidden_states;
}

void WorkerImpl::load_model(std::unique_ptr<ModelLoader> loader) {
  CHECK(model_ != nullptr) << "Model is not initialized.";

  model_->load_model(std::move(loader));
}

void WorkerImpl::lazy_load_model(std::unique_ptr<ModelLoader> loader) {
  CHECK(model_ != nullptr) << "Model is not initialized.";
  model_->lazy_load_model(std::move(loader));
}

folly::SemiFuture<bool> WorkerImpl::allocate_kv_cache_async(
    const KVCacheShape& kv_cache_shape) {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [this, kv_cache_shape, promise = std::move(promise)]() mutable {
        const bool success = this->allocate_kv_cache(kv_cache_shape);
        promise.setValue(success);
      });
  return future;
}

folly::SemiFuture<bool> WorkerImpl::allocate_kv_cache_with_transfer_async(
    const KVCacheShape& kv_cache_shape) {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [this, kv_cache_shape, promise = std::move(promise)]() mutable {
        const bool success =
            this->allocate_kv_cache_with_transfer(kv_cache_shape);
        promise.setValue(success);
      });
  return future;
}

folly::SemiFuture<bool> WorkerImpl::pull_kv_blocks_async(
    uint64_t src_cluster_id,
    const std::string& src_addr,
    const std::vector<KVTransferMapping>& mappings) {
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
  return kv_transfer_->pull_kv_blocks_async(src_cluster_id, src_addr, mappings);
#else
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  (void)src_cluster_id;
  (void)src_addr;
  (void)mappings;
  promise.setValue(false);
  return future;
#endif
}

uint32_t WorkerImpl::transfer_kv_blocks(
    const uint64_t batch_id,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  if (hierarchy_kv_transfer_ != nullptr) {
    if (!block_transfer_info.empty() &&
        block_transfer_info.front().transfer_type == TransferType::D2H) {
      // Schedule-overlap can deliver the D2H RPC before the preceding forward
      // task has enqueued its kernels. Queue D2H on the same single-threaded
      // worker executor so it runs after that forward; the hierarchy transfer
      // then makes its copy stream wait on compute_stream_. H2D must remain on
      // the RPC thread because it is registered before the matching forward.
      auto result = std::make_shared<std::promise<uint32_t>>();
      std::future<uint32_t> future = result->get_future();
      threadpool_.schedule(
          [this, batch_id, block_transfer_info, result]() mutable {
            try {
              result->set_value(hierarchy_kv_transfer_->transfer_kv_blocks(
                  batch_id, block_transfer_info));
            } catch (...) {
              result->set_exception(std::current_exception());
            }
          });
      return future.get();
    }
    return hierarchy_kv_transfer_->transfer_kv_blocks(batch_id,
                                                      block_transfer_info);
  }
  return 0;
}

bool WorkerImpl::wait_for_kv_blocks_transfer(uint64_t batch_id,
                                             bool writeback) {
  if (!hierarchy_kv_transfer_) {
    return false;
  }
  return writeback ? hierarchy_kv_transfer_->wait_for_writeback(batch_id)
                   : hierarchy_kv_transfer_->wait_for_load(batch_id);
}

uint32_t WorkerImpl::transfer_kv_blocks(
    const uint64_t batch_id,
    Slice<BlockTransferInfo>& block_transfer_info) {
  if (hierarchy_kv_transfer_ != nullptr) {
    return hierarchy_kv_transfer_->transfer_kv_blocks(batch_id,
                                                      block_transfer_info);
  }
  return 0;
}

std::shared_ptr<HierarchyKVTransfer>
WorkerImpl::create_hierarchy_kv_transfer() {
  CHECK_GT(options_.host_blocks_factor(), 1.0)
      << "Hierarchy KV cache transfer requires Host cache blocks.";
  CHECK_GT(options_.dp_size(), 0u);
  CHECK_EQ(options_.world_size() % options_.dp_size(), 0u);
  CHECK_GT(options_.cp_size(), 0u);
  const uint32_t dp_local_size =
      static_cast<uint32_t>(options_.world_size() / options_.dp_size());
  CHECK_EQ(dp_local_size % options_.cp_size(), 0u);
  const bool mlu_overlap = options_.cp_size() > 1 &&
                           Platform::uses_model_cp_sharding() &&
                           Platform::is_mlu();
  const uint32_t tp_size =
      mlu_overlap ? dp_local_size : dp_local_size / options_.cp_size();
  CHECK_GT(tp_size, 0u);
  const auto& parallel_args = context_.get_parallel_args();
  const int32_t worker_rank = parallel_args.rank();
  CHECK_GE(worker_rank, 0);
  const uint32_t worker_id = static_cast<uint32_t>(worker_rank);
  const int32_t kv_split_size = parallel_args.kv_split_size_effective();
  CHECK_GT(kv_split_size, 0);
  CHECK_EQ(dp_local_size % kv_split_size, 0U);
  const uint32_t dp_local_rank = worker_id % dp_local_size;
  // Pure DCP interleaves shards; PCP groups each shard's replicas contiguously.
  const uint32_t kv_replica_rank =
      options_.cp_size() == 1 ? dp_local_rank / kv_split_size
                              : dp_local_rank % (dp_local_size / kv_split_size);
  HierarchyKVTransfer::Options transfer_options;
  transfer_options.world_group = parallel_args.process_group_;
  transfer_options.workers_per_dp(dp_local_size)
      .tp_rank(worker_id % tp_size)
      .tp_size(tp_size)
      .kv_split_size(kv_split_size)
      .kv_split_rank(parallel_args.kv_split_rank())
      .dp_local_rank(dp_local_rank)
      .kv_replica_rank(kv_replica_rank)
      .layers(context_.get_model_args().n_layers())
      .host_blocks_factor(options_.host_blocks_factor())
      .enable_fabric_host_kv(options_.enable_fabric_host_kv())
      .layers_wise_copy_batchs(options_.layers_wise_copy_batchs())
      .enable_mla(options_.enable_mla())
      .enable_kvcache_store(options_.enable_kvcache_store())
      .store_backend(options_.store_backend())
      .store_protocol(options_.store_protocol())
      .store_rdma_devices(options_.store_rdma_devices())
      .store_master_server_address(options_.store_master_server_address())
      .store_metadata_server(options_.store_metadata_server())
      .store_local_hostname(options_.store_local_hostname())
      .store_namespace(options_.model_id())
      .store_worker_id(worker_id);
  return std::make_shared<HierarchyKVTransfer>(transfer_options, device_);
}

void WorkerImpl::bind_hierarchy_kv_transfer(
    std::shared_ptr<HierarchyKVTransfer> transfer,
    HierarchyKVTransfer::CacheRole role,
    const Stream* producer_stream,
    std::string store_key_component) {
  CHECK(producer_stream != nullptr) << "Producer stream must not be null.";
  set_hierarchy_kv_transfer(std::move(transfer));
  hierarchy_kv_cache_role_ = role;
  hierarchy_kv_cache_producer_stream_ = producer_stream;
  hierarchy_kv_cache_store_key_component_ = std::move(store_key_component);
}

void WorkerImpl::register_hierarchy_kv_cache(
    HierarchyKVTransfer& transfer,
    HierarchyKVTransfer::CacheRole role,
    const Stream* producer_stream) {
  CHECK(hierarchy_kv_transfer_context_.has_value())
      << "Hierarchy KV cache transfer context is not initialized.";
  CHECK(producer_stream != nullptr) << "Producer stream must not be null.";
  CHECK(!kv_caches_.empty()) << "kv_caches is not initialized.";

  HierarchyKVTransfer::CacheRegistration registration;
  registration.role = role;
  registration.enable_mla = context_.get_model_args().enable_mla();
  registration.device_kv_caches = &kv_caches_;
  registration.kv_cache_shape = hierarchy_kv_transfer_context_->kv_cache_shape;
  registration.create_options = hierarchy_kv_transfer_context_->create_options;
  const auto& model = context_.get_model_args();
  const auto& parallel = context_.get_parallel_args();
  auto& layout = registration.tensor_layout;
  layout.tp_size =
      parallel.world_size() / parallel.dp_size() / parallel.cp_size();
  layout.tp_rank = parallel.rank() % layout.tp_size;
  layout.kv_head_count = model.n_kv_heads().value_or(model.n_heads());
  layout.linear_key_head_count = model.linear_num_key_heads();
  layout.linear_value_head_count = model.linear_num_value_heads();
  layout.linear_key_head_dim = model.linear_key_head_dim();
  layout.linear_ssm_checkpoint_stride =
      registration.kv_cache_shape.linear_ssm_checkpoint_stride();
  layout.enable_mla = model.enable_mla();
  registration.producer_stream = producer_stream;
  registration.store_key_component = hierarchy_kv_cache_store_key_component_;

  transfer.register_cache(std::move(registration));
}

void WorkerImpl::set_hierarchy_kv_transfer(
    std::shared_ptr<HierarchyKVTransfer> transfer) {
  CHECK(transfer != nullptr) << "Hierarchy KV cache transfer must not be null.";
  CHECK(hierarchy_kv_transfer_ == nullptr)
      << "Hierarchy KV cache transfer is already initialized.";
  hierarchy_kv_transfer_ = std::move(transfer);
}

std::shared_ptr<HierarchyKVTransfer> WorkerImpl::get_hierarchy_kv_transfer()
    const {
  return hierarchy_kv_transfer_;
}

void WorkerImpl::clear_hierarchy_kv_transfer() {
  hierarchy_kv_transfer_.reset();
  hierarchy_kv_cache_role_.reset();
  hierarchy_kv_cache_producer_stream_ = nullptr;
  hierarchy_kv_cache_store_key_component_.clear();
}

template <typename Params>
void WorkerImpl::set_hierarchy_layer_synchronizer(Params& input_params) {
  CHECK(!input_params.meta.requires_host_restore ||
        hierarchy_kv_transfer_ != nullptr)
      << "Missing Host restore manager at batch_id="
      << input_params.meta.batch_id;
  if (hierarchy_kv_transfer_ != nullptr) {
    ModelParamsView execution_params(input_params);
    hierarchy_kv_transfer_->bind_load_synchronizer(
        execution_params,
        hierarchy_kv_cache_role_.value_or(
            HierarchyKVTransfer::CacheRole::TARGET));
  }
}

StoreKeyHits WorkerImpl::prefetch_kv_blocks(
    Slice<BlockTransferInfo>& block_transfer_info) {
  if (hierarchy_kv_transfer_ == nullptr) {
    return folly::makeUnexpected(
        std::string("Store prefetch has no Host cache"));
  }
  return hierarchy_kv_transfer_->prefetch_kv_blocks(block_transfer_info);
}

void WorkerImpl::init_hierarchy_kv_transfer(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& kv_cache_create_options) {
  CHECK(!hierarchy_kv_transfer_context_.has_value())
      << "Hierarchy KV cache transfer context is already initialized.";
  hierarchy_kv_transfer_context_.emplace(
      HierarchyKVTransferContext{kv_cache_shape, kv_cache_create_options});
  if (options_.enable_kvcache_store()) {
    CHECK_GT(options_.host_blocks_factor(), 1.0)
        << "KV cache Store requires Host cache blocks.";
  }
  if (options_.host_blocks_factor() <= 1.0) {
    return;
  }

  if (hierarchy_kv_transfer_ == nullptr) {
    std::shared_ptr<HierarchyKVTransfer> transfer =
        create_hierarchy_kv_transfer();
    register_hierarchy_kv_cache(*transfer,
                                HierarchyKVTransfer::CacheRole::TARGET,
                                compute_stream_.get());
    CHECK(transfer->finalize_registration());
    set_hierarchy_kv_transfer(std::move(transfer));
    return;
  }

  CHECK(hierarchy_kv_cache_role_.has_value())
      << "Pre-bound hierarchy KV cache transfer is missing a cache role.";
  CHECK(hierarchy_kv_cache_producer_stream_ != nullptr)
      << "Pre-bound hierarchy KV cache transfer is missing a producer stream.";
  register_hierarchy_kv_cache(*hierarchy_kv_transfer_,
                              hierarchy_kv_cache_role_.value(),
                              hierarchy_kv_cache_producer_stream_);
}
#if defined(USE_NPU)
void WorkerImpl::prepare_mla_prefixcache_inputs(
    const ModelParamsView& input_params) {
  const bool has_prefixcache_metadata =
      input_params.meta.num_sequences > 0 &&
      input_params.attention.device.kv_cache_tokens_nums.defined() &&
      input_params.attention.device.kv_cache_tokens_nums.numel() > 0 &&
      input_params.attention.device.q_seq_lens.defined() &&
      input_params.attention.device.q_seq_lens.numel() > 0;
  if (!has_prefixcache_metadata) {
    return;
  }
  const auto& q_seq_lens = input_params.attention.host.q_seq_lens;
  const auto& cached_tokens = input_params.attention.host.kv_cache_tokens_nums;
  const int32_t sum_prefix =
      std::accumulate(cached_tokens.begin(), cached_tokens.end(), int32_t{0});
  input_params.attention.device.history_compressed_kv =
      torch::empty({sum_prefix, context_.get_model_args().kv_lora_rank()},
                   torch::TensorOptions().dtype(dtype_).device(device_));

  input_params.attention.device.history_k_rope =
      torch::empty({sum_prefix, context_.get_model_args().qk_rope_head_dim()},
                   torch::TensorOptions().dtype(dtype_).device(device_));

  input_params.attention.device.ring_cur_seqlen =
      torch::stack({input_params.attention.device.q_seq_lens,
                    input_params.attention.device.q_seq_lens})
          .to(device_);

  input_params.attention.device.ring_cache_seqlen =
      torch::stack(
          {input_params.attention.device.q_seq_lens,
           input_params.attention.device.kv_cache_tokens_nums.to(device_)})
          .to(device_);

  input_params.attention.host.ring_cur_seqlen = q_seq_lens;
  input_params.attention.host.ring_cur_seqlen.insert(
      input_params.attention.host.ring_cur_seqlen.end(),
      q_seq_lens.begin(),
      q_seq_lens.end());
  input_params.attention.host.ring_cache_seqlen = q_seq_lens;
  input_params.attention.host.ring_cache_seqlen.insert(
      input_params.attention.host.ring_cache_seqlen.end(),
      cached_tokens.begin(),
      cached_tokens.end());
}
#endif

folly::SemiFuture<std::optional<ForwardOutput>> WorkerImpl::step_async(
    const LlmForwardInput& input) {
  return step_async_impl(input);
}

folly::SemiFuture<std::optional<ForwardOutput>> WorkerImpl::step_async(
    const VlmForwardInput& input) {
  return step_async_impl(input);
}

std::optional<ForwardOutput> WorkerImpl::step(
    const LlmForwardInput& /*input*/) {
  LOG(FATAL) << "LLM input requires an LLM worker";
  return std::nullopt;
}

std::optional<ForwardOutput> WorkerImpl::step(
    const VlmForwardInput& /*input*/) {
  LOG(FATAL) << "VLM input requires a VLM worker";
  return std::nullopt;
}

std::optional<ForwardOutput> WorkerImpl::execute_no_sync_on_stream(
    const VlmForwardInput& /*input*/,
    Stream& /*compute_stream*/,
    ForwardCompletion /*completion*/,
    const std::function<void()>& /*prepare_sampling*/) {
  LOG(FATAL) << "execute_no_sync_on_stream is not supported by this worker";
  return std::nullopt;
}

std::optional<ForwardOutput> WorkerImpl::step_for_schedule_overlap(
    const VlmForwardInput& input,
    const std::function<void()>& prepare_sampling) {
  return step_for_schedule_overlap_impl(input, prepare_sampling);
}

template void build_dummy_forward_input(LlmForwardInput&,
                                        int32_t,
                                        const ModelContext&);
template void build_dummy_forward_input(VlmForwardInput&,
                                        int32_t,
                                        const ModelContext&);
template void WorkerImpl::set_hierarchy_layer_synchronizer(LlmModelParams&);
template void WorkerImpl::set_hierarchy_layer_synchronizer(VlmModelParams&);
template void WorkerImpl::prepare_schedule_overlap(const LlmForwardInput&);
template void WorkerImpl::prepare_schedule_overlap(const VlmForwardInput&);
template void WorkerImpl::finalize_no_sync_output(ForwardOutput&,
                                                  const LlmForwardInput&,
                                                  ForwardCompletion);
template void WorkerImpl::finalize_no_sync_output(ForwardOutput&,
                                                  const VlmForwardInput&,
                                                  ForwardCompletion);
template void WorkerImpl::prepare_work_before_execute(const LlmForwardInput&,
                                                      LlmForwardInput&,
                                                      Stream*,
                                                      bool);
template void WorkerImpl::prepare_work_before_execute(const VlmForwardInput&,
                                                      VlmForwardInput&,
                                                      Stream*,
                                                      bool);

}  // namespace xllm

/* Copyright 2026 The xLLM Authors.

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

#include "runtime/draft_model_spec_worker_impl.h"

#include <absl/strings/ascii.h>
#include <absl/strings/escaping.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <mutex>
#include <system_error>
#include <tuple>
#include <utility>

#include "common/metrics.h"
#include "core/common/constants.h"
#include "core/common/types.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/framework/multimodal/content_hash.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/embedding_cache.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/kv_cache_estimation.h"
#include "core/kv_cache/layout/kv_cache_layout_policy.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/storage/static_kv_tensor_allocator.h"
#include "core/kv_cache/transfer/hierarchy_kv_transfer.h"
#include "core/kv_cache/transfer/kv_transfer.h"
#include "core/platform/npu/device_capture_lock.h"
#include "core/platform/platform.h"
#include "core/runtime/forward_params.h"
#include "core/util/tensor_helper.h"
#include "models/model_registry.h"
#include "runtime/llm_worker_impl.h"
#include "runtime/worker_memory_resources.h"
#include "util/hash_util.h"
#include "util/utils.h"

namespace xllm {

#if defined(USE_NPU)
void DraftModelSpecWorkerImpl::prepare_draft_padding(
    ModelParams& params,
    bool acquire_graph_capture_lock) {
  if (!draft_impl_->uses_npu_dp_ep_padding()) {
    return;
  }
  const auto& meta = params.meta;
  const auto& tokens = params.parallel.dp_global_token_nums;
  const auto& raw_tokens = params.parallel.raw_dp_global_token_nums;
  bool is_prefill = meta.batch_forward_type.no_decode();
  if (meta.batch_forward_type.is_decode()) {
    is_prefill = meta.q_max_seq_len > 1;
    const auto& scheduled_tokens = raw_tokens.empty() ? tokens : raw_tokens;
    const auto& dp_is_decode = params.parallel.dp_is_decode;
    if (!is_prefill && scheduled_tokens.size() > 1 &&
        scheduled_tokens.size() == dp_is_decode.size()) {
      is_prefill = !std::ranges::equal(scheduled_tokens,
                                       dp_is_decode,
                                       [](int32_t token_count, int32_t decode) {
                                         return token_count == 0 || decode != 0;
                                       });
    }
  }
  if (!is_prefill) {
    if (const auto* cached = dp_ep_padding_cache_.find(tokens, raw_tokens)) {
      params.parallel.dp_ep_padding_data = *cached;
      return;
    }
  }
  {
    std::optional<std::unique_lock<std::mutex>> capture_lock_guard;
    // Draft preparation can overlap target capture even when the draft is
    // eager.
    if (acquire_graph_capture_lock && (impl_->options().enable_graph() ||
                                       draft_impl_->options().enable_graph())) {
      capture_lock_guard.emplace(
          npu::DeviceCaptureLock::get_instance().get_lock(
              draft_impl_->device().index()));
    }
    params.parallel.dp_ep_padding_data =
        draft_impl_->build_dp_ep_padding_data(tokens, raw_tokens, is_prefill);
  }
  if (!is_prefill) {
    dp_ep_padding_cache_.insert(
        tokens, raw_tokens, params.parallel.dp_ep_padding_data);
  }
}

#endif

namespace {

int64_t get_dp_local_tp_size(const ParallelArgs& parallel_args) {
  const int64_t dp_size = std::max<int64_t>(parallel_args.dp_size(), 1);
  const int64_t cp_size = std::max<int64_t>(parallel_args.cp_size(), 1);
  return std::max<int64_t>(parallel_args.world_size() / dp_size / cp_size, 1);
}

KVCacheEstimateOptions make_kv_cache_estimate_options(
    const ModelContext& context,
    const runtime::Options& options,
    int64_t cache_size_in_bytes) {
  const ModelArgs& model_args = context.get_model_args();
  const int64_t dp_local_tp_size =
      get_dp_local_tp_size(context.get_parallel_args());
  const int64_t n_heads = model_args.n_heads();
  const int64_t n_kv_heads = model_args.n_kv_heads().value_or(n_heads);

  KVCacheEstimateOptions estimate_options;
  estimate_options.cache_namespace = options.cache_namespace();
  estimate_options.dtype = context.get_tensor_options().dtype().toScalarType();
  estimate_options.kv_cache_dtype = options.kv_cache_dtype();
  estimate_options.indexer_cache_dtype = options.indexer_cache_dtype();
  estimate_options.use_npu_nz_layout = use_npu_nz_kv_cache_layout(
      model_args.model_type(), options.enable_prefix_cache());
  estimate_options.cache_size_in_bytes = cache_size_in_bytes;
  estimate_options.block_size = options.block_size();
  estimate_options.kv_split_size =
      context.get_parallel_args().kv_split_size_effective();
  estimate_options.world_size = dp_local_tp_size;
  estimate_options.n_local_kv_heads =
      std::max<int64_t>(n_kv_heads / dp_local_tp_size, 1);
  if (has_linear_attention_layers(model_args)) {
    estimate_options.n_local_linear_k_heads = std::max<int64_t>(
        model_args.linear_num_key_heads() / dp_local_tp_size, 1);
    estimate_options.n_local_linear_v_heads = std::max<int64_t>(
        model_args.linear_num_value_heads() / dp_local_tp_size, 1);
  }
  estimate_options.max_seqs_per_batch =
      static_cast<int64_t>(options.max_seqs_per_batch());
  estimate_options.num_speculative_tokens = options.num_speculative_tokens();
  estimate_options.max_tokens_per_batch =
      static_cast<int64_t>(options.max_tokens_per_batch());
  estimate_options.max_tokens_per_chunk_for_prefill =
      static_cast<int64_t>(options.max_tokens_per_chunk_for_prefill());
  estimate_options.max_linear_state_cache_slots =
      options.max_linear_state_cache_slots();
  estimate_options.linear_state_cache_block_limit =
      get_npu_linear_state_cache_block_limit(model_args.model_type());
  estimate_options.enable_chunked_prefill = options.enable_chunked_prefill();
  estimate_options.enable_schedule_overlap = options.enable_schedule_overlap();
  estimate_options.enable_prefix_cache =
      options.enable_prefix_cache() &&
      !KVCacheConfig::get_instance().enable_vmm_kvcache();
  estimate_options.enable_disagg_pd = options.enable_disagg_pd();
  estimate_options.instance_role = options.instance_role();
  estimate_options.dp_size = options.dp_size();
  estimate_options.enable_dp_fair_token_budget =
      options.enable_dp_fair_token_budget();
  return estimate_options;
}

}  // namespace

DraftModelSpecWorkerImpl::DraftModelSpecWorkerImpl(
    const ParallelArgs& parallel_args,
    const torch::Device& device,
    const runtime::Options& options,
    WorkerType worker_type,
    ParallelArgs draft_parallel_args,
    const runtime::Options& draft_opts)
    : SpeculativeWorkerImpl(
          parallel_args,
          device,
          options,
          [&options] {
            runtime::Options target_opts = options;
            target_opts
                .cache_namespace(/*cache_namespace=*/CacheNamespace::MAIN)
                .enable_graph_aux_hidden_states(
                    /*enable_graph_aux_hidden_states=*/true);
            return target_opts;
          }(),
          worker_type),
      draft_impl_([&] {
        draft_parallel_args.layerwise_split_size(/*value=*/1);
        auto& mapping = draft_parallel_args.mapping_data();
        if (mapping.contains(/*key=*/"attnLayerwiseSplit")) {
          auto& split = mapping["attnLayerwiseSplit"];
          split["group_size"] = 1;
          split["rank"] = 0;
          split["rankIds"] = std::vector<uint32_t>{
              static_cast<uint32_t>(draft_parallel_args.rank())};
        }
        auto prepare_input = [this](ForwardInput& input) {
          ::xllm::prepare_dummy_input(input, *draft_impl_);
#if defined(USE_NPU)
          prepare_draft_padding(input.input_params,
                                !draft_impl_->options().enable_graph());
#endif
        };
        return std::make_unique<
            SpeculativeModelWorkerImpl<LLMWorkerImpl, decltype(prepare_input)>>(
            std::move(prepare_input),
            &impl_->context_,
            draft_parallel_args,
            device,
            draft_opts,
            parallel_args.dp_size() > 1);
      }()) {
}

DraftModelSpecWorkerImpl::~DraftModelSpecWorkerImpl() {
  drain_pending_execution();
  // Stop asynchronous transfers before draft_impl_ releases its KV cache.
  if (hierarchy_kv_transfer_ != nullptr) {
    hierarchy_kv_transfer_->shutdown();
  }
}

void DraftModelSpecWorkerImpl::drain_pending_execution() {
  SpeculativeWorkerImpl::drain_pending_execution();
  draft_impl_->drain_pending_execution();
}

bool DraftModelSpecWorkerImpl::init_model(const std::string& model_weights_path,
                                          int32_t random_seed,
                                          MasterStatus master_status) {
  bool result;
  if (impl_->get_status() == WorkerImpl::Status::UNINITIALIZED) {
    result = SpeculativeWorkerImpl::init_model(
        model_weights_path, random_seed, master_status);
  } else {
    CHECK_EQ(draft_impl_->get_status(), WorkerImpl::Status::UNINITIALIZED);
    result = draft_impl_->WorkerImpl::init_model(
        model_weights_path, random_seed, master_status);
  }
  if (impl_->get_status() == WorkerImpl::Status::LOADED) {
    context_ = impl_->context_;
  }
  if (result && draft_impl_->get_status() == WorkerImpl::Status::LOADED) {
    auto& draft_model = *draft_impl_->get_causal_lm();
    auto& target_model = *impl_->get_causal_lm();
    const auto draft_vocab_size =
        draft_impl_->context_.get_model_args().draft_vocab_size();
    const auto target_vocab_size =
        impl_->context_.get_model_args().vocab_size();
    CHECK(draft_vocab_size == target_vocab_size ||
          draft_model.has_own_lm_head())
        << "A reduced-vocabulary draft must provide its own lm_head.";
    draft_vocab_ = DraftVocabMapping(
        draft_model.d2t(), draft_vocab_size, target_vocab_size, device_);
    draft_model.rotate_context_projection(target_model);
    draft_model.share_target_embed_and_head(target_model);
  }
  return result;
}

std::shared_ptr<const ModelCacheLayout>
DraftModelSpecWorkerImpl::resolve_cache_layout(
    const KVCacheShape& shape,
    std::optional<bool> use_npu_nz_layout,
    CacheNamespace cache_namespace) const {
  if (cache_namespace == CacheNamespace::SPEC_DRAFT) {
    return draft_impl_->resolve_cache_layout(
        shape, use_npu_nz_layout, cache_namespace);
  }
  return impl_->resolve_cache_layout(shape, use_npu_nz_layout, cache_namespace);
}

KVCacheShape DraftModelSpecWorkerImpl::draft_kv_cache_shape(
    const KVCacheShape& target_kv_cache_shape) const {
  const ParallelArgs& draft_parallel_args =
      draft_impl_->context_.get_parallel_args();
  const int64_t draft_world_size =
      target_kv_cache_shape.has_grouped_cache_layout()
          ? -1
          : get_dp_local_tp_size(draft_parallel_args);
  KVCacheCapacity draft_capacity;
  draft_capacity.kv_split_size(draft_parallel_args.kv_split_size_effective())
      .enable_indexer_cache_quant(
          draft_impl_->options().indexer_cache_dtype() == "int8");
  const ModelArgs& draft_model_args = draft_impl_->context_.get_model_args();
  return build_speculative_draft_kv_cache_shape(
      target_kv_cache_shape,
      draft_capacity,
      draft_model_args,
      options_.block_size(),
      draft_world_size,
      options_.kv_cache_dtype(),
      use_npu_nz_kv_cache_layout(draft_model_args.model_type(),
                                 draft_impl_->options().enable_prefix_cache()));
}

std::tuple<int64_t, int64_t>
DraftModelSpecWorkerImpl::estimate_kv_cache_capacity() {
  const auto [target_cache_bytes, target_total_bytes] =
      impl_->estimate_kv_cache_capacity();
  const auto [draft_cache_bytes, draft_total_bytes] =
      draft_impl_->estimate_kv_cache_capacity();
  const int64_t cache_size_in_bytes =
      std::min(target_cache_bytes, draft_cache_bytes);
  const int64_t total_memory = std::min(target_total_bytes, draft_total_bytes);

  const ModelArgs& target_model_args = impl_->context_.get_model_args();
  if (!is_deepseek_v4_family(target_model_args.model_type())) {
    return {cache_size_in_bytes, total_memory};
  }

  const ModelArgs& draft_model_args = draft_impl_->context_.get_model_args();
  KVCacheEstimateOptions target_estimate_options =
      make_kv_cache_estimate_options(
          impl_->context_, impl_->options(), cache_size_in_bytes);
  const KVCacheEstimateOptions draft_estimate_options =
      make_kv_cache_estimate_options(
          draft_impl_->context_, draft_impl_->options(), cache_size_in_bytes);
  target_estimate_options.draft_model_args = &draft_model_args;
  target_estimate_options.draft_options = &draft_estimate_options;

  const KVCacheCapacity capacity = ::xllm::estimate_kv_cache_capacity(
      target_model_args, target_estimate_options);
  return {capacity.cache_size_in_bytes(), total_memory};
}

void DraftModelSpecWorkerImpl::prepare_hierarchy_kv_transfers() {
  if (options_.host_blocks_factor() <= 1.0) {
    return;
  }

  const auto target_transfer = impl_->get_hierarchy_kv_transfer();
  const auto draft_transfer = draft_impl_->get_hierarchy_kv_transfer();
  auto unified_transfer =
      hierarchy_kv_transfer_ ? hierarchy_kv_transfer_ : target_transfer;
  if (unified_transfer == nullptr) {
    unified_transfer =
        draft_transfer ? draft_transfer
                       : impl_->create_hierarchy_kv_transfer(*compute_stream_);
  }

  if (target_transfer == nullptr) {
    impl_->bind_hierarchy_kv_transfer(
        unified_transfer, /*role=*/HierarchyKVTransfer::CacheRole::TARGET);
  } else {
    CHECK_EQ(target_transfer.get(), unified_transfer.get())
        << "Speculative target worker hierarchy KV cache transfer changed "
           "unexpectedly.";
  }

  if (draft_transfer == nullptr) {
    std::string store_key_component =
        "spec_draft::" +
        absl::AsciiStrToLower(options_.speculative_algorithm()) + "::";
    const std::filesystem::path path(options_.draft_model_path().value_or(""));
    if (path.empty()) {
      store_key_component += "embedded";
    } else {
      const auto normalized_path = path.lexically_normal();
      const std::string model_name =
          normalized_path.filename().generic_string();
      std::error_code error;
      const auto canonical_path =
          std::filesystem::weakly_canonical(path, error);
      const XXH3Key hash = hash_string(
          (error ? normalized_path : canonical_path).generic_string());
      store_key_component += model_name.empty() ? "checkpoint" : model_name;
      store_key_component += "::";
      store_key_component += absl::BytesToHexString(absl::string_view(
          reinterpret_cast<const char*>(hash.data), sizeof(hash.data)));
    }
    draft_impl_->bind_hierarchy_kv_transfer(
        unified_transfer,
        HierarchyKVTransfer::CacheRole::DRAFT,
        std::move(store_key_component));
  } else {
    CHECK_EQ(draft_transfer.get(), unified_transfer.get())
        << "Speculative draft worker hierarchy KV cache transfer changed "
           "unexpectedly.";
  }

  if (hierarchy_kv_transfer_ == nullptr) {
    set_hierarchy_kv_transfer(std::move(unified_transfer));
  }
}

void DraftModelSpecWorkerImpl::finalize_hierarchy_kv_transfers() {
  if (options_.host_blocks_factor() <= 1.0) {
    return;
  }

  CHECK(hierarchy_kv_transfer_ != nullptr)
      << "Speculative hierarchy KV cache transfer is not prepared.";
  if (!hierarchy_kv_transfer_->registration_finalized()) {
    hierarchy_kv_transfer_->finalize_registration();
  }
}

void DraftModelSpecWorkerImpl::allocate_draft_kv_cache(
    const KVCacheAllocation& allocation,
    const std::shared_ptr<KVTransfer>& transfer) {
  const auto& shape = allocation.shape;
  KVCacheCreateOptions layout;
  if (shape.shared_draft_layers() > 0) {
    const auto shared = impl_->shared_kv_cache_layout();
    layout.static_layout(shared.static_layout())
        .shared_draft_cache(/*value=*/true)
        .full_block_slot_table(shared.full_block_slot_table())
        .tensor_allocator(create_static_draft_kv_tensor_allocator(
            std::static_pointer_cast<StaticKVTensorAllocator>(
                shared.tensor_allocator())));
  }
  draft_impl_->allocate_kv_cache(allocation, layout, transfer);
  if (transfer) {
    transfer->configure_cache_layout(draft_impl_->context_.get_parallel_args(),
                                     draft_impl_->cache_layout());
    transfer->register_kv_cache(draft_impl_->kv_caches(),
                                shape,
                                draft_impl_->dtype(),
                                /*cache_namespace=*/CacheNamespace::SPEC_DRAFT);
  }
}

void DraftModelSpecWorkerImpl::prepare_shared_pd_kv_transfer() {
#if defined(USE_NPU) || defined(USE_MLU)
  if (!kv_transfer_) {
    auto transfer =
        KVTransferFactory::create(options_.transfer_listen_port(), device_);
    transfer->initialize();
    kv_transfer_ = std::move(transfer);
  }
#endif
}

void DraftModelSpecWorkerImpl::finish_kv_cache_allocation(int64_t blocks) {
  if (KVCacheConfig::get_instance().enable_vmm_kvcache()) {
    const auto& target_model_id = impl_->context_.get_model_id();
    const auto& draft_model_id = draft_impl_->context_.get_model_id();
    if (target_model_id != draft_model_id) {
      CHECK(WorkerMemoryResources::get_instance()
                .kv_cache_memory()
                .bind_mapping_group(target_model_id,
                                    {target_model_id, draft_model_id}));
    }
  }

  finalize_hierarchy_kv_transfers();
  embedding_cache_ = std::make_unique<EmbeddingCache>(blocks);
}

bool DraftModelSpecWorkerImpl::allocate_pools(
    const KVCacheAllocation& allocation,
    bool with_transfer) {
  const auto& key_shape = allocation.shape.key_cache_shape();
  CHECK(!key_shape.empty()) << "Missing planned KV cache capacity.";
  if (embedding_cache_) {
    return true;
  }

  const Status target_status = impl_->get_status();
  const Status draft_status = draft_impl_->get_status();
  CHECK(target_status == Status::LOADED || target_status == Status::READY);
  CHECK(draft_status == Status::LOADED || draft_status == Status::READY);
  if (with_transfer && target_status == Status::READY &&
      draft_status == Status::LOADED) {
    CHECK(kv_transfer_)
        << "Target KV cache must be registered on the draft transfer.";
  }
  auto draft = allocation.draft;
  if (!draft && draft_status == Status::LOADED) {
    // Shape-only peers predate explicit draft allocations.
    auto shape = draft_kv_cache_shape(allocation.shape);
    auto layout = draft_impl_->resolve_cache_layout(
        shape, std::nullopt, CacheNamespace::SPEC_DRAFT);
    if (!layout || !shape.matches_layout(*layout)) {
      LOG(ERROR) << "Cannot reproduce the legacy draft cache layout";
      return false;
    }
    draft = std::make_shared<KVCacheAllocation>(
        KVCacheAllocation{std::move(shape), std::move(layout)});
  }
  if (draft && !allocation.can_bind_draft(*draft)) {
    LOG(ERROR) << "Draft KV cache cannot use the target's cache pages";
    return false;
  }
  prepare_hierarchy_kv_transfers();
  if (with_transfer) {
    prepare_shared_pd_kv_transfer();
  }

  if (target_status == Status::LOADED &&
      !(with_transfer
            ? SpeculativeWorkerImpl::allocate_kv_cache_with_transfer(allocation)
            : SpeculativeWorkerImpl::allocate_kv_cache(allocation))) {
    return false;
  }
  if (draft_status == Status::LOADED) {
    allocate_draft_kv_cache(*draft, with_transfer ? kv_transfer_ : nullptr);
  }
  finish_kv_cache_allocation(key_shape.front());
  return true;
}

std::optional<ForwardOutput> DraftModelSpecWorkerImpl::step(
    const ForwardInput& input) {
  if (draft_impl_->uses_shared_static_kv_cache()) {
    const auto& embedding = input.input_params.embedding;
    // Decode can execute draft before target. Initialize their common leases
    // here so a newly admitted draft page cannot expose previous Linear state.
    // The compute stream orders this after preceding target/draft consumers.
    impl_->initialize_shared_full_blocks(embedding.full_block_slot_rows,
                                         embedding.full_block_lease_epochs,
                                         *compute_stream_);
  }
  return SpeculativeWorkerImpl::step(input);
}

bool DraftModelSpecWorkerImpl::allocate_kv_cache(
    const KVCacheAllocation& allocation) {
  return allocate_pools(allocation, /*with_transfer=*/false);
}

#if defined(USE_NPU) || defined(USE_MLU)
bool DraftModelSpecWorkerImpl::allocate_kv_cache_with_transfer(
    const KVCacheAllocation& allocation) {
  return allocate_pools(allocation, /*with_transfer=*/true);
}
#endif

bool DraftModelSpecWorkerImpl::use_orthogonal_cp_consensus() const {
  return parallel_args_.cp_size() > 1 && parallel_args_.tp_group_ != nullptr &&
         parallel_args_.cp_group_ != nullptr &&
         parallel_args_.cp_group_ != parallel_args_.tp_group_;
}

// TP covers one CP shard. Broadcast along both axes within the DP replica.
void DraftModelSpecWorkerImpl::broadcast_spec_tokens(
    torch::Tensor& tokens) const {
  if (use_orthogonal_cp_consensus()) {
    sync_sampling_tensor(tokens, parallel_args_.tp_group_);
    sync_sampling_tensor(tokens, parallel_args_.cp_group_);
    return;
  }

  sync_sampling_tensor(tokens,
                       parallel_args_.tp_group_ != nullptr
                           ? parallel_args_.tp_group_
                           : parallel_args_.process_group_);
}

void DraftModelSpecWorkerImpl::maybe_broadcast_spec_tokens(
    torch::Tensor& tokens,
    SamplingMode sampling_mode) const {
  if (use_orthogonal_cp_consensus() ||
      ((Platform::is_npu() || Platform::is_mlu()) &&
       sampling_mode != SamplingMode::GREEDY)) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    broadcast_spec_tokens(tokens);
  }
}

bool DraftModelSpecWorkerImpl::prepare_model_decode_continuation(
    ForwardInput& /*inputs*/,
    const ForwardOutput& /*prior_output*/) {
  return true;
}

void DraftModelSpecWorkerImpl::prepare_verify_token_ids(
    ForwardInput& validate_input,
    const torch::Tensor& draft_token_ids) {
  const auto num_val_tokens = draft_token_ids.size(/*dim=*/1) + 1;
  validate_input.token_ids
      .view({draft_token_ids.size(/*dim=*/0), num_val_tokens})
      .slice(/*dim=*/1, /*start=*/1)
      .copy_(draft_token_ids, /*non_blocking=*/true);
  validate_input.runtime.device_tensors_ready = true;
}

std::optional<ForwardOutput> DraftModelSpecWorkerImpl::run_draft_forward(
    const ForwardInput& input,
    ForwardInput& draft_forward_input,
    Stream* prepare_stream) {
  Stream* input_stream =
      prepare_stream ? prepare_stream : compute_stream_.get();
  draft_impl_->prepare_work_before_execute(
      input,
      draft_forward_input,
      input_stream,
      input_stream != compute_stream_.get());
  auto& params = draft_forward_input.input_params;
  if (params.parallel.layer_wise_load_synchronizer) {
    draft_impl_->set_hierarchy_layer_synchronizer(params);
  }
  return draft_impl_->execute_no_sync_on_stream(
      draft_forward_input,
      *compute_stream_,
      /*completion=*/ForwardCompletion::CALLER_RETAINS_INPUT);
}

ForwardOutput DraftModelSpecWorkerImpl::run_target_forward(
    const ForwardInput& validate_input,
    ForwardInput& target_forward_input,
    Stream* prepare_stream) {
  auto output =
      step_target_async(validate_input, target_forward_input, prepare_stream)
          .value();
  auto& embeddings = output.sample_output.embeddings;
  if (embeddings.defined()) {
    const int64_t num_verify_tokens = options_.num_speculative_tokens() + 1;
    embeddings =
        embeddings.view({-1, num_verify_tokens, embeddings.size(/*dim=*/-1)});
  }
  return output;
}

ForwardOutput DraftModelSpecWorkerImpl::run_target_prefill(
    const ForwardInput& input,
    ForwardInput& processed_input,
    ForwardCompletion completion) {
  AUTO_COUNTER(speculative_execution_latency_seconds_target);
  const auto& embedding = input.input_params.embedding;
  const auto num_samples = input.sampling_params.num_sample_seqs();
  if (num_samples > 0) {
    CHECK_EQ(embedding.embedding_ids.size(), static_cast<size_t>(num_samples));
    CHECK_EQ(embedding.request_ids.size(), embedding.embedding_ids.size());
  }
  auto output = step_target_async(
                    input, processed_input, prepare_stream_.get(), completion)
                    .value();
  if (num_samples > 0) {
    CHECK(output.sample_output.next_tokens.sizes().equals({num_samples}))
        << "prefill requires one target token per sampled row";
  }
  return output;
}

Slice<int64_t> DraftModelSpecWorkerImpl::prepare_target_prefill_output(
    ForwardOutput& output) {
  auto& sample = output.sample_output;
  output.next_tokens_host =
      to_cpu_contiguous(sample.next_tokens, /*dtype=*/torch::kInt64);
  sample.embeddings = sample.selected_embeddings.detach();
  sample.selected_embeddings = torch::Tensor();
  return tensor_slice<int64_t>(output.next_tokens_host);
}

void DraftModelSpecWorkerImpl::validate_decode_input(
    const ForwardInput& input) const {
  const auto& params = input.input_params;
  const auto& embedding = params.embedding;
  CHECK_EQ(embedding.embedding_ids.size(),
           static_cast<size_t>(params.meta.num_sequences));
  CHECK_EQ(embedding.request_ids.size(), embedding.embedding_ids.size());
  CHECK_GE(input.token_ids_host.numel(), params.meta.num_sequences);
}

void DraftModelSpecWorkerImpl::update_decode_step_input(
    ForwardInput& input,
    const std::vector<EmbeddingCache::DecodeState>& last_states) const {
  const bool enable_overlap = enable_schedule_overlap();
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  const Slice<int32_t> input_token_ids = tensor_slice(input.token_ids_host);
  const Slice<int32_t> input_positions = tensor_slice(input.positions_host);
  const auto host_options = torch::TensorOptions()
                                .dtype(/*dtype=*/torch::kInt32)
                                .device(/*device=*/torch::kCPU)
                                .pinned_memory(/*pinned_memory=*/true);
  auto tokens = torch::empty({num_sequences}, host_options);
  auto positions = torch::empty({num_sequences}, host_options);
  auto* token_data = tokens.mutable_data_ptr<int32_t>();
  auto* position_data = positions.mutable_data_ptr<int32_t>();
  auto& kv_seq_lens = input.input_params.attention.host.kv_seq_lens;

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    int32_t token = input_token_ids[seq_id];
    int32_t position = input_positions[seq_id];
    if (enable_overlap && token < 0) {
      const auto& state = last_states[seq_id];
      token = std::max(state.token_id, /*b=*/0);
      position += state.position_offset;
      kv_seq_lens[seq_id] += state.position_offset;
    }
    token_data[seq_id] = token;
    position_data[seq_id] = position;
  }

  kv_seq_lens.resize(num_sequences);
  input.token_ids_host = std::move(tokens);
  input.positions_host = std::move(positions);
  input.runtime.input_host_buffer_has_layout = false;
  input.runtime.device_tensors_ready = false;
}

torch::Tensor DraftModelSpecWorkerImpl::acquire_accepted_tokens_host_buffer(
    const torch::Tensor& accepted_tokens) {
  const int64_t required_capacity = accepted_tokens.numel();
  const torch::ScalarType dtype = accepted_tokens.scalar_type();
  if (enable_schedule_overlap()) {
    constexpr size_t kHostPoolCapacity = 4;
    auto& pool = accepted_tokens_host_pool_;
    auto available = pool.end();
    for (auto buffer = pool.begin(); buffer != pool.end(); ++buffer) {
      if (buffer->storage().use_count() != 1) {
        continue;
      }
      if (buffer->scalar_type() == dtype &&
          buffer->numel() >= required_capacity) {
        return buffer->narrow(/*dim=*/0, /*start=*/0, required_capacity)
            .view(accepted_tokens.sizes());
      }
      if (available == pool.end()) {
        available = buffer;
      }
    }
    auto buffer = torch::empty({required_capacity},
                               accepted_tokens.options()
                                   .device(torch::kCPU)
                                   .pinned_memory(/*pinned_memory=*/true));
    if (available != pool.end()) {
      *available = buffer;
    } else if (pool.size() < kHostPoolCapacity) {
      pool.emplace_back(buffer);
    }
    return buffer.view(accepted_tokens.sizes());
  }
  const bool needs_allocation =
      !accepted_tokens_host_buffer_.defined() ||
      accepted_tokens_host_buffer_.scalar_type() != dtype ||
      accepted_tokens_host_buffer_.numel() < required_capacity;
  if (needs_allocation) {
    const int64_t configured_capacity =
        static_cast<int64_t>(options_.max_seqs_per_batch()) *
        (static_cast<int64_t>(options_.num_speculative_tokens()) + 1);
    const int64_t capacity = std::max(required_capacity, configured_capacity);
    accepted_tokens_host_buffer_ = torch::empty(
        {capacity},
        accepted_tokens.options().device(torch::kCPU).pinned_memory(true));
  }

  return accepted_tokens_host_buffer_
      .narrow(/*dim=*/0, /*start=*/0, required_capacity)
      .view(accepted_tokens.sizes());
}

void DraftModelSpecWorkerImpl::set_decode_cache_slots(
    AttentionDeviceInput& attention,
    const torch::Tensor& cache_positions,
    int32_t block_size) {
  const auto& block_tables = attention.block_tables;
  const auto& shared_block_tables = attention.shared_full_block_table;
  auto& slots = attention.new_cache_slots;
  if (!block_tables.defined() || block_tables.size(/*dim=*/1) == 0) {
    slots =
        torch::zeros({cache_positions.numel()},
                     cache_positions.options().dtype(/*dtype=*/torch::kInt));
    if (shared_block_tables.defined()) {
      attention.shared_full_slot_mapping = torch::full_like(slots, kPadSlotId);
    }
    return;
  }

  const auto block_indices = torch::floor_divide(cache_positions, block_size);
  const auto padding = block_indices.lt(/*other=*/0) |
                       block_indices.ge(block_tables.size(/*dim=*/1));
  const auto columns = block_indices.masked_fill(padding, /*value=*/0);
  const auto offsets =
      cache_positions.remainder(block_size).to(/*dtype=*/torch::kInt);
  const auto gather_pages = [&](const torch::Tensor& tables) {
    return tables.slice(/*dim=*/0, /*start=*/0, cache_positions.size(/*dim=*/0))
        .gather(/*dim=*/1, columns);
  };
  const auto pages = gather_pages(block_tables);
  slots = (pages * block_size + offsets)
              .masked_fill_(padding | pages.lt(/*other=*/0), /*value=*/0)
              .to(/*dtype=*/torch::kInt)
              .flatten();
  if (shared_block_tables.defined()) {
    // Logical page zero is writable scratch for ordinary storage. Shared read
    // tables redirect it to immutable padding, so those writes must be skipped.
    const auto shared_pages = gather_pages(shared_block_tables);
    attention.shared_full_slot_mapping =
        (shared_pages * block_size + offsets)
            .masked_fill_(
                padding | pages.le(/*other=*/0) | shared_pages.lt(/*other=*/0),
                kPadSlotId)
            .to(/*dtype=*/torch::kInt)
            .flatten();
  }
}

bool DraftModelSpecWorkerImpl::is_draft_prelaunch_enabled() const {
  return SpeculativeConfig::is_draft_prelaunch_enabled(
      options_.speculative_draft_prelaunch_mode());
}

bool DraftModelSpecWorkerImpl::is_continuous_draft_prelaunch_enabled() const {
  return SpeculativeConfig::is_continuous_draft_prelaunch(
      options_.speculative_draft_prelaunch_mode());
}

bool DraftModelSpecWorkerImpl::has_active_dp_tokens(const ForwardInput& input) {
  const auto& parallel = input.input_params.parallel;
  const auto& scheduled_tokens = parallel.raw_dp_global_token_nums.empty()
                                     ? parallel.dp_global_token_nums
                                     : parallel.raw_dp_global_token_nums;
  if (!scheduled_tokens.empty()) {
    return std::ranges::any_of(scheduled_tokens,
                               [](int32_t count) { return count > 0; });
  }
  return input.input_params.meta.num_sequences > 0;
}

bool DraftModelSpecWorkerImpl::all_dp_ranks_pure_decode(
    const ForwardInput& input) {
  const auto& params = input.input_params;
  const auto& meta = params.meta;
  if (!meta.batch_forward_type.is_decode()) {
    return false;
  }
  const auto& parallel = params.parallel;
  const auto& scheduled_tokens = parallel.raw_dp_global_token_nums.empty()
                                     ? parallel.dp_global_token_nums
                                     : parallel.raw_dp_global_token_nums;
  if (scheduled_tokens.empty()) {
    return meta.q_max_seq_len <= 1;
  }
  const auto& dp_is_decode = parallel.dp_is_decode;
  if (dp_is_decode.size() != scheduled_tokens.size()) {
    return scheduled_tokens.size() == 1 && meta.q_max_seq_len <= 1;
  }
  return std::ranges::equal(scheduled_tokens,
                            dp_is_decode,
                            [](int32_t token_count, int32_t is_decode) {
                              return token_count == 0 || is_decode != 0;
                            });
}

bool DraftModelSpecWorkerImpl::dp_json_allows_draft_prelaunch(
    const ForwardInput& input) {
  if (!input.json_object_states.empty() ||
      !input.json_object_state_snapshots.empty()) {
    return false;
  }
  const auto& active = input.input_params.parallel.dp_global_json_object_active;
  return std::ranges::none_of(active, [](int32_t flag) { return flag != 0; });
}

bool DraftModelSpecWorkerImpl::dp_max_kv_within_position_limit(
    const ForwardInput& input,
    int32_t max_position,
    int32_t margin) {
  if (max_position <= margin) {
    return false;
  }
  const int32_t limit = max_position - margin;
  const auto& params = input.input_params;
  const auto& dp_kv_max = params.parallel.dp_global_kv_max_seq_lens;
  if (!dp_kv_max.empty() && std::ranges::max(dp_kv_max) > limit) {
    return false;
  }
  const int32_t batch_size = params.meta.num_sequences;
  if (batch_size > 0 && static_cast<size_t>(batch_size) <=
                            params.attention.host.kv_seq_lens.size()) {
    const Slice<int32_t> kv_lengths(params.attention.host.kv_seq_lens,
                                    batch_size);
    if (std::ranges::max(kv_lengths) > limit) {
      return false;
    }
  }
  return true;
}

bool DraftModelSpecWorkerImpl::dp_batch_generations_match(
    const std::vector<uint64_t>& expected_generations,
    const ForwardInput& input) {
  if (expected_generations.empty()) {
    return false;
  }
  return expected_generations ==
         input.input_params.parallel.dp_global_batch_generations;
}

bool DraftModelSpecWorkerImpl::dp_kv_block_headroom_sufficient(
    const ForwardInput& input,
    int32_t required_tokens) {
  const auto& headroom =
      input.input_params.parallel.dp_global_kv_block_headroom;
  if (headroom.empty()) {
    return false;
  }
  return std::ranges::min(headroom) >= required_tokens;
}

}  // namespace xllm

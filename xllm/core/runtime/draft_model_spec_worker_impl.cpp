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

#include "core/common/types.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/framework/multimodal/content_hash.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/draft_config.h"
#include "core/framework/speculative/embedding_cache.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/kv_cache_estimation.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/storage/static_kv_tensor_allocator.h"
#include "core/kv_cache/transfer/hierarchy_kv_transfer.h"
#include "core/kv_cache/transfer/mooncake_kv_transfer.h"
#include "core/platform/npu/device_capture_lock.h"
#include "core/runtime/vlm_forward_params.h"
#include "core/util/tensor_helper.h"
#include "framework/model_loader/model_loader.h"
#include "models/model_registry.h"
#include "runtime/llm_worker_impl.h"
#include "runtime/worker_memory_resources.h"
#include "util/hash_util.h"
#include "util/utils.h"

namespace xllm {

ParallelArgs configure_draft_parallel_args(ParallelArgs parallel_args) {
  parallel_args.layerwise_split_size(1);
  auto& mapping = parallel_args.mapping_data();
  if (mapping.contains("attnLayerwiseSplit")) {
    auto& split = mapping["attnLayerwiseSplit"];
    split["group_size"] = 1;
    split["rank"] = 0;
    split["rankIds"] =
        std::vector<uint32_t>{static_cast<uint32_t>(parallel_args.rank())};
  }
  return parallel_args;
}

template <typename TargetInput>
KVCacheCreateOptions
DraftModelSpecWorkerImpl<TargetInput>::build_draft_kv_cache_layout(
    const KVCacheShape& shape) const {
  const ModelArgs& args = draft_impl_->context_.get_model_args();
  const int64_t num_layers = args.n_layers();
  KVCacheCreateOptions layout;
  if (!shape.has_kpool_tail_shape()) {
    layout = get_kv_cache_create_options(args);
    layout.indexer_cache_enabled_layers(
        resolve_indexer_cache_enabled_layers(args));
  }
  if (shape.shared_draft_layers() > 0) {
    const auto shared = impl_->shared_kv_cache_layout();
    CHECK_EQ(shared.static_layout()->draft_layer_count(), num_layers);
    CHECK(kv_transfer_ == nullptr && !shape.has_grouped_cache_layout() &&
          !layout.enable_linear_attention() && args.index_n_heads() == 0 &&
          draft_impl_->options().kv_cache_dtype() != "int8" &&
          draft_impl_->options().indexer_cache_dtype() != "int8")
        << "Static shared draft storage requires ordinary Full-only layers";
    layout.static_layout(shared.static_layout())
        .shared_draft_cache(true)
        .full_block_slot_table(shared.full_block_slot_table())
        .tensor_allocator(create_static_draft_kv_tensor_allocator(
            std::static_pointer_cast<StaticKVTensorAllocator>(
                shared.tensor_allocator())));
  }
  return layout;
}

#if defined(USE_NPU)
template <typename TargetInput>
void DraftModelSpecWorkerImpl<TargetInput>::prepare_draft_padding(
    LlmModelParams& params,
    bool acquire_graph_capture_lock) {
  if (!draft_impl_->uses_npu_dp_ep_padding()) {
    return;
  }
  const auto& meta = params.meta;
  const bool is_prefill =
      meta.batch_forward_type.no_decode() ||
      (meta.batch_forward_type.is_decode() && meta.q_max_seq_len > 1);
  const auto& tokens = params.parallel.dp_global_token_nums;
  const auto& raw_tokens = params.parallel.raw_dp_global_token_nums;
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
    torch::ScalarType dtype,
    int64_t cache_size_in_bytes) {
  const ModelArgs& model_args = context.get_model_args();
  const int64_t dp_local_tp_size =
      get_dp_local_tp_size(context.get_parallel_args());
  const int64_t n_heads = model_args.n_heads();
  const int64_t n_kv_heads = model_args.n_kv_heads().value_or(n_heads);

  KVCacheEstimateOptions estimate_options;
  estimate_options.dtype = dtype;
  estimate_options.kv_cache_dtype = options.kv_cache_dtype();
  estimate_options.indexer_cache_dtype = options.indexer_cache_dtype();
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
  estimate_options.is_draft_engine = options.is_draft_engine();
  estimate_options.enable_chunked_prefill = options.enable_chunked_prefill();
  estimate_options.enable_schedule_overlap = options.enable_schedule_overlap();
  const KVCacheConfig& kv_cache_config = KVCacheConfig::get_instance();
  estimate_options.enable_prefix_cache =
      kv_cache_config.enable_prefix_cache() &&
      !kv_cache_config.enable_vmm_kvcache();
  estimate_options.enable_disagg_pd = options.enable_disagg_pd();
  estimate_options.instance_role = options.instance_role();
  estimate_options.dp_size = options.dp_size();
  estimate_options.enable_dp_fair_token_budget =
      options.enable_dp_fair_token_budget();
  return estimate_options;
}

}  // namespace

template <typename TargetInput>
DraftModelSpecWorkerImpl<TargetInput>::DraftModelSpecWorkerImpl(
    const ParallelArgs& parallel_args,
    const torch::Device& device,
    const runtime::Options& options,
    WorkerType worker_type,
    const ParallelArgs& draft_parallel_args,
    const runtime::Options& draft_opts)
    : SpeculativeWorkerImpl<TargetInput>(
          parallel_args,
          device,
          options,
          [&options] {
            runtime::Options target_opts = options;
            target_opts.is_draft_engine(/*is_draft_engine=*/false)
                .enable_graph_aux_hidden_states(
                    /*enable_graph_aux_hidden_states=*/true);
            return target_opts;
          }(),
          worker_type),
      draft_impl_([&] {
        auto prepare_input = [this](LlmForwardInput& input) {
          ::xllm::prepare_dummy_input(input, *draft_impl_);
#if defined(USE_NPU)
          prepare_draft_padding(input.input_params);
#endif
        };
        return std::make_unique<
            SpeculativeModelWorkerImpl<LLMWorkerImpl,
                                       LlmForwardInput,
                                       decltype(prepare_input)>>(
            std::move(prepare_input),
            draft_parallel_args,
            device,
            draft_opts,
            parallel_args.dp_size() > 1);
      }()) {
}

template <typename TargetInput>
DraftModelSpecWorkerImpl<TargetInput>::~DraftModelSpecWorkerImpl() {
  drain_pending_execution();
  // Stop asynchronous transfers before draft_impl_ releases its KV cache.
  if (hierarchy_kv_transfer_ != nullptr) {
    hierarchy_kv_transfer_->shutdown();
  }
}

template <typename TargetInput>
void DraftModelSpecWorkerImpl<TargetInput>::drain_pending_execution() {
  SpeculativeWorkerImpl<TargetInput>::drain_pending_execution();
  draft_impl_->drain_pending_execution();
}

template <typename TargetInput>
bool DraftModelSpecWorkerImpl<TargetInput>::init_model(
    const std::string& model_weights_path,
    int32_t random_seed,
    MasterStatus master_status) {
  bool result;
  if (impl_->get_status() == WorkerImpl::Status::UNINITIALIZED) {
    result = SpeculativeWorkerImpl<TargetInput>::init_model(
        model_weights_path, random_seed, master_status);
  } else {
    CHECK_EQ(draft_impl_->get_status(), WorkerImpl::Status::UNINITIALIZED);
    const auto& options = draft_impl_->options();
    auto loader = ModelLoader::create(
        model_weights_path,
        options.backend(),
        build_draft_model_args_adapter(options.speculative_algorithm(),
                                       options.model_impl()));
    auto context = draft_impl_->load_model_config(
        loader->model_args(), loader->quant_args(), /*tokenizer=*/nullptr);
    result = draft_impl_->WorkerImpl::init_model(std::move(loader),
                                                 std::move(context),
                                                 /*tokenizer=*/nullptr,
                                                 random_seed,
                                                 master_status);
  }
  if (impl_->get_status() == WorkerImpl::Status::LOADED) {
    context_ = impl_->context_;
    target_verify_mode_ = mtp_async::classify_target_spec_verify_mode(
        context_.get_model_args().model_type(),
        ModelConfig::is_python_model_impl(context_.get_model_impl()));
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

template <typename TargetInput>
KVCacheShape DraftModelSpecWorkerImpl<TargetInput>::draft_kv_cache_shape(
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
  return build_speculative_draft_kv_cache_shape(
      target_kv_cache_shape,
      draft_capacity,
      draft_impl_->context_.get_model_args(),
      options_.block_size(),
      draft_world_size,
      options_.kv_cache_dtype());
}

template <typename TargetInput>
std::tuple<int64_t, int64_t>
DraftModelSpecWorkerImpl<TargetInput>::estimate_kv_cache_capacity() {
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
          impl_->context_, impl_->options(), dtype_, cache_size_in_bytes);
  const KVCacheEstimateOptions draft_estimate_options =
      make_kv_cache_estimate_options(draft_impl_->context_,
                                     draft_impl_->options(),
                                     dtype_,
                                     cache_size_in_bytes);
  target_estimate_options.draft_model_args = &draft_model_args;
  target_estimate_options.draft_options = &draft_estimate_options;

  const KVCacheCapacity capacity = ::xllm::estimate_kv_cache_capacity(
      target_model_args, target_estimate_options);
  return {capacity.cache_size_in_bytes(), total_memory};
}

template <typename TargetInput>
void DraftModelSpecWorkerImpl<TargetInput>::prepare_hierarchy_kv_transfers() {
  if (options_.host_blocks_factor() <= 1.0) {
    return;
  }

  const auto target_transfer = impl_->get_hierarchy_kv_transfer();
  const auto draft_transfer = draft_impl_->get_hierarchy_kv_transfer();
  auto unified_transfer =
      hierarchy_kv_transfer_ ? hierarchy_kv_transfer_ : target_transfer;
  if (unified_transfer == nullptr) {
    unified_transfer =
        draft_transfer ? draft_transfer : impl_->create_hierarchy_kv_transfer();
  }

  if (target_transfer == nullptr) {
    impl_->bind_hierarchy_kv_transfer(unified_transfer,
                                      HierarchyKVTransfer::CacheRole::TARGET,
                                      compute_stream_.get(),
                                      /*store_key_component=*/"main");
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
        compute_stream_.get(),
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

template <typename TargetInput>
void DraftModelSpecWorkerImpl<TargetInput>::finalize_hierarchy_kv_transfers() {
  if (options_.host_blocks_factor() <= 1.0) {
    return;
  }

  CHECK(hierarchy_kv_transfer_ != nullptr)
      << "Speculative hierarchy KV cache transfer is not prepared.";
  if (!hierarchy_kv_transfer_->registration_finalized()) {
    CHECK(hierarchy_kv_transfer_->finalize_registration());
  }
}

template <typename TargetInput>
EmbeddingCache::Retention
DraftModelSpecWorkerImpl<TargetInput>::embedding_retention() const {
  return EmbeddingCache::Retention::TOKENS_ONLY;
}

template <typename TargetInput>
bool DraftModelSpecWorkerImpl<TargetInput>::allocate_pools(
    const KVCacheShape& kv_cache_shape,
    absl::FunctionRef<bool(WorkerImpl&, const KVCacheShape&)> allocate) {
  const WorkerImpl::Status target_status = impl_->get_status();
  const bool bind_vmm_group =
      KVCacheConfig::get_instance().enable_vmm_kvcache() &&
      target_status == WorkerImpl::Status::LOADED &&
      draft_impl_->get_status() == WorkerImpl::Status::LOADED &&
      impl_->context_.get_model_id() != draft_impl_->context_.get_model_id();
  bool target_allocated = true;
  if (target_status == WorkerImpl::Status::LOADED) {
    target_allocated = allocate(*impl_, kv_cache_shape);
  } else {
    CHECK_EQ(target_status, WorkerImpl::Status::READY);
  }
  if (draft_impl_->get_status() == WorkerImpl::Status::LOADED) {
    const auto shape = draft_kv_cache_shape(kv_cache_shape);
    draft_impl_->allocate_kv_cache(
        shape, build_draft_kv_cache_layout(shape), kv_transfer_);
    if (kv_transfer_) {
      kv_transfer_->configure_cache_layout(
          draft_impl_->context_.get_parallel_args(),
          draft_impl_->context_.get_model_args(),
          draft_impl_->options().block_size(),
          true);
      kv_transfer_->register_kv_cache_spec(
          draft_impl_->kv_caches(), shape, draft_impl_->dtype());
    }
  } else {
    CHECK_EQ(draft_impl_->get_status(), WorkerImpl::Status::READY);
  }

  embedding_cache_ = std::make_unique<EmbeddingCache>(
      kv_cache_shape.key_cache_shape()[0], embedding_retention());
  if (target_allocated) {
    if (bind_vmm_group) {
      // The scheduler's block IDs address both caches. Bind their mappings
      // before the master reserves its first (padding) page group.
      CHECK(WorkerMemoryResources::get_instance()
                .kv_cache_memory()
                .bind_mapping_group(impl_->context_.get_model_id(),
                                    {impl_->context_.get_model_id(),
                                     draft_impl_->context_.get_model_id()}));
    }
    finalize_hierarchy_kv_transfers();
  }
  return target_allocated;
}

template <typename TargetInput>
std::optional<ForwardOutput> DraftModelSpecWorkerImpl<TargetInput>::step(
    const TargetInput& input) {
  if (draft_impl_->uses_shared_static_kv_cache()) {
    const auto& cache_state = input.input_params.cache_state_;
    // Decode can execute draft before target. Initialize their common leases
    // here so a newly admitted draft page cannot expose previous Linear state.
    // The compute stream orders this after preceding target/draft consumers.
    impl_->initialize_shared_full_blocks(cache_state.full_block_slot_rows,
                                         cache_state.full_block_lease_epochs,
                                         *compute_stream_);
  }
  return SpeculativeWorkerImpl<TargetInput>::step(input);
}

template <typename TargetInput>
bool DraftModelSpecWorkerImpl<TargetInput>::allocate_kv_cache(
    const KVCacheShape& kv_cache_shape) {
  prepare_hierarchy_kv_transfers();
  return allocate_pools(kv_cache_shape,
                        [](WorkerImpl& worker, const KVCacheShape& shape) {
                          return worker.allocate_kv_cache(shape);
                        });
}

#if defined(USE_NPU) || defined(USE_MLU)
template <typename TargetInput>
bool DraftModelSpecWorkerImpl<TargetInput>::allocate_kv_cache_with_transfer(
    const KVCacheShape& kv_cache_shape) {
  prepare_hierarchy_kv_transfers();
  if (kv_transfer_ == nullptr) {
    kv_transfer_ = std::make_shared<MooncakeKVTransferDefault>(
        device_.index(),
        options_.transfer_listen_port(),
        device_,
        context_.get_model_args().model_type());
    kv_transfer_->initialize(device_.index());
  }
  return allocate_pools(
      kv_cache_shape, [this](WorkerImpl& worker, const KVCacheShape& shape) {
        return worker.allocate_kv_cache_with_transfer(kv_transfer_, shape);
      });
}
#endif

template <typename TargetInput>
bool DraftModelSpecWorkerImpl<TargetInput>::use_orthogonal_cp_consensus()
    const {
  return parallel_args_.cp_size() > 1 && parallel_args_.tp_group_ != nullptr &&
         parallel_args_.cp_group_ != nullptr &&
         parallel_args_.cp_group_ != parallel_args_.tp_group_;
}

// TP covers one CP shard. Broadcast along both axes within the DP replica.
template <typename TargetInput>
void DraftModelSpecWorkerImpl<TargetInput>::broadcast_spec_tokens(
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

template <typename TargetInput>
void DraftModelSpecWorkerImpl<TargetInput>::maybe_broadcast_spec_tokens(
    torch::Tensor& tokens,
    SamplingMode sampling_mode) const {
  if (use_orthogonal_cp_consensus() ||
      (context_.get_optimization_config().enable_spec_token_broadcast &&
       sampling_mode != SamplingMode::GREEDY)) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    broadcast_spec_tokens(tokens);
  }
}

template <typename TargetInput>
bool DraftModelSpecWorkerImpl<TargetInput>::prepare_model_decode_continuation(
    TargetInput& /*inputs*/,
    const ForwardOutput& /*prior_output*/) {
  return true;
}

template <typename TargetInput>
void DraftModelSpecWorkerImpl<TargetInput>::prepare_verify_token_ids(
    TargetInput& validate_input,
    const torch::Tensor& draft_token_ids) {
  const auto num_val_tokens = draft_token_ids.size(/*dim=*/1) + 1;
  validate_input.token_ids
      .view({draft_token_ids.size(/*dim=*/0), num_val_tokens})
      .slice(/*dim=*/1, /*start=*/1)
      .copy_(draft_token_ids, /*non_blocking=*/true);
  validate_input.runtime.device_tensors_ready = true;
}

template <typename TargetInput>
template <typename Input>
std::optional<ForwardOutput>
DraftModelSpecWorkerImpl<TargetInput>::step_no_sync(
    WorkerImpl& worker,
    const Input& input,
    Input& processed_input,
    Stream* prepare_stream,
    WorkerImpl::ForwardCompletion completion) {
  Stream& compute_stream = *compute_stream_;
  Stream& input_stream = prepare_stream ? *prepare_stream : compute_stream;
  worker.prepare_work_before_execute(
      input, processed_input, &input_stream, &input_stream != &compute_stream);
  if (&worker == draft_impl_.get() &&
      processed_input.input_params.parallel.layer_wise_load_synchronizer) {
    worker.set_hierarchy_layer_synchronizer(processed_input.input_params);
  }
  return worker.execute_no_sync_on_stream(
      processed_input, compute_stream, completion);
}

template <typename TargetInput>
std::optional<ForwardOutput>
DraftModelSpecWorkerImpl<TargetInput>::run_draft_forward(
    const LlmForwardInput& input,
    LlmForwardInput& draft_forward_input,
    Stream* prepare_stream) {
  return step_no_sync(*draft_impl_, input, draft_forward_input, prepare_stream);
}

template <typename TargetInput>
ForwardOutput DraftModelSpecWorkerImpl<TargetInput>::run_target_forward(
    const TargetInput& validate_input,
    TargetInput& target_forward_input,
    Stream* prepare_stream) {
  auto output =
      step_no_sync(*impl_, validate_input, target_forward_input, prepare_stream)
          .value();
  auto& embeddings = output.sample_output.embeddings;
  if (embeddings.defined()) {
    const int64_t num_verify_tokens = options_.num_speculative_tokens() + 1;
    embeddings = embeddings.view(
        {validate_input.sampling_params.num_sample_seqs() / num_verify_tokens,
         num_verify_tokens,
         embeddings.size(/*dim=*/-1)});
  }
  return output;
}

template <typename TargetInput>
std::vector<int32_t>
DraftModelSpecWorkerImpl<TargetInput>::read_accepted_prefix_lengths(
    const TargetInput& input) const {
  const auto& embedding_ids = input.speculative_.embedding_ids_;
  if (embedding_cache_ && !embedding_ids.empty()) {
    return embedding_cache_->read_accepted_prefix_lengths(embedding_ids,
                                                          input.request_ids);
  }
  return std::vector<int32_t>(input.input_params.meta.num_sequences,
                              /*value=*/1);
}

template <typename TargetInput>
std::optional<ForwardOutput>
DraftModelSpecWorkerImpl<TargetInput>::finalize_step_output(
    ForwardOutput output,
    std::optional<SampleOutput> verify_output,
    const std::vector<JsonObjectGrammarState>& json_object_states) const {
  if (!this->enable_schedule_overlap() && !this->is_driver() &&
      !this->options_.eplb_worker_config().enabled) {
    return make_transfer_failure_output(std::move(output.failed_request_ids));
  }
  if (verify_output) {
    return finalize_verify_output(
        std::move(output), std::move(*verify_output), json_object_states);
  }
  return output;
}

template <typename TargetInput>
int32_t DraftModelSpecWorkerImpl<TargetInput>::logical_block_size() const {
  return options_.block_size() * parallel_args_.kv_split_size_effective();
}

template <typename TargetInput>
void DraftModelSpecWorkerImpl<TargetInput>::update_decode_step_input(
    TargetInput& input,
    const std::vector<EmbeddingCache::DecodeState>& last_states) const {
  const bool enable_cache_correction = this->enable_schedule_overlap();
  const bool chunked_verify =
      target_verify_mode_ != mtp_async::TargetSpecVerifyMode::GENERIC;
  const bool positions_decoupled =
      !impl_->context_.get_model_args().rope_scaling_mrope_section().empty();
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  CHECK_EQ(last_states.size(), static_cast<std::size_t>(num_sequences))
      << "decode context state count mismatch";

  std::vector<int32_t> token_ids_vec;
  std::vector<int32_t> positions_vec;
  std::vector<int32_t> kv_seq_lens_vec;
  token_ids_vec.reserve(num_sequences);
  positions_vec.reserve(num_sequences);
  kv_seq_lens_vec.reserve(static_cast<std::size_t>(num_sequences));

  const Slice<int32_t> input_token_ids = tensor_slice(input.token_ids_host);
  const Slice<int32_t> input_positions = tensor_slice(input.positions_host);
  const torch::Tensor& block_tables =
      input.input_params.attention.host.block_tables;
  const bool clamp_active =
      chunked_verify && block_tables.defined() && block_tables.dim() == 2;
  const int32_t verify_lens = options_.num_speculative_tokens() + 1;
  const int32_t allocated_kv_len =
      clamp_active
          ? static_cast<int32_t>(block_tables.size(1)) * logical_block_size()
          : 0;
  const int32_t max_valid_position = allocated_kv_len - verify_lens;

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    const EmbeddingCache::DecodeState& state = last_states[seq_id];
    const int32_t input_token_id = input_token_ids[seq_id];
    const bool input_is_fake_token = input_token_id < 0;
    const bool rewrite_fake_token =
        enable_cache_correction && input_is_fake_token;
    const bool use_cache_correction = rewrite_fake_token && state.valid;
    const int32_t position_offset =
        use_cache_correction ? state.position_offset : 0;
    int32_t current_position = input_positions[seq_id] + position_offset;
    int32_t current_kv_len =
        input.input_params.attention.host.kv_seq_lens[seq_id] + position_offset;
    int32_t expected_kv_len =
        positions_decoupled ? current_kv_len : current_position + 1;
    if (clamp_active && seq_id < block_tables.size(0)) {
      if (current_position > max_valid_position) {
        CHECK_GE(max_valid_position, 0)
            << "decode context block table is too small for validation, "
            << "seq_id=" << seq_id << ", allocated_kv_len=" << allocated_kv_len
            << ", verify_lens=" << verify_lens;
        CHECK_LE(current_position - max_valid_position, verify_lens)
            << "decode context position exceeds allocated blocks, seq_id="
            << seq_id << ", current_position=" << current_position
            << ", current_kv_len=" << current_kv_len
            << ", allocated_kv_len=" << allocated_kv_len;
        current_position = max_valid_position;
        expected_kv_len = current_position + 1;
        current_kv_len = std::min(current_kv_len, expected_kv_len);
      }
    }
    if (chunked_verify) {
      if (current_kv_len < expected_kv_len) {
        CHECK_LE(expected_kv_len - current_kv_len, verify_lens)
            << "decode context kv_len lag is too large, seq_id=" << seq_id
            << ", current_position=" << current_position
            << ", current_kv_len=" << current_kv_len;
        current_kv_len = expected_kv_len;
      } else if (current_kv_len > expected_kv_len) {
        // The first decode can carry the prompt KV length with position zero.
        current_position = current_kv_len - 1;
      }
    } else {
      CHECK_EQ(expected_kv_len, current_kv_len)
          << "decode context position/kv_len mismatch, seq_id=" << seq_id
          << ", current_position=" << current_position
          << ", current_kv_len=" << current_kv_len;
    }

    token_ids_vec.emplace_back(rewrite_fake_token ? state.token_id
                                                  : input_token_id);
    positions_vec.emplace_back(current_position);
    kv_seq_lens_vec.emplace_back(current_kv_len);
  }

  input.token_ids_host = make_pinned_cpu_tensor(token_ids_vec);
  input.positions_host = make_pinned_cpu_tensor(positions_vec);
  input.input_params.attention.host.kv_seq_lens = std::move(kv_seq_lens_vec);
  input.runtime.input_host_buffer_has_layout = false;
  input.runtime.device_tensors_ready = false;
}

template std::optional<ForwardOutput> DraftModelSpecWorkerImpl<
    LlmForwardInput>::step_no_sync(WorkerImpl&,
                                   const LlmForwardInput&,
                                   LlmForwardInput&,
                                   Stream*,
                                   WorkerImpl::ForwardCompletion);
template std::optional<ForwardOutput> DraftModelSpecWorkerImpl<
    VlmForwardInput>::step_no_sync(WorkerImpl&,
                                   const LlmForwardInput&,
                                   LlmForwardInput&,
                                   Stream*,
                                   WorkerImpl::ForwardCompletion);
template std::optional<ForwardOutput> DraftModelSpecWorkerImpl<
    VlmForwardInput>::step_no_sync(WorkerImpl&,
                                   const VlmForwardInput&,
                                   VlmForwardInput&,
                                   Stream*,
                                   WorkerImpl::ForwardCompletion);

template class DraftModelSpecWorkerImpl<LlmForwardInput>;
template class DraftModelSpecWorkerImpl<VlmForwardInput>;

}  // namespace xllm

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

#include "acl_graph_executor_impl.h"

#include <c10/core/Device.h>
#include <c10/core/TensorOptions.h>
#include <glog/logging.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>

#include "core/framework/config/speculative_config.h"
#ifdef TORCH_HIGHER_THAN_PTA6
#include <torch_npu/csrc/framework/OpCommand.h>
#else
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#endif
#include "core/common/metrics.h"
#include "core/kernels/npu/npu_ops_api.h"
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"
#include "core/kernels/ops_api.h"
#include "core/kv_cache/layout/kv_shard_layout.h"
#include "core/platform/device.h"
#include "core/platform/npu/acl_graph_task_update_context.h"
#include "core/runtime/acl_graph_bucket_policy.h"
#include "core/runtime/graph_execution_input.h"
#include "core/util/utils.h"
#include "platform/npu/device_capture_lock.h"
#include "runtime/decode_graph_bucket.h"

namespace xllm::npu {

namespace {
constexpr uint64_t kSpecVerifyGraphKeyMask = 1ull << 63;
constexpr uint64_t kSpecVerifyBucketMask = (1ull << 16) - 1;
constexpr uint64_t kSpecVerifyFieldMask = (1ull << 16) - 1;
constexpr uint64_t kSpecVerifyExpandedBlockMask = (1ull << 15) - 1;
constexpr uint64_t kStaticGraphTaskHashSeed = 0x6a09e667f3bcc909ull;
constexpr size_t kMaxStaticMtpGraphVariantsPerSlot = 16;
constexpr uint64_t kMlaGraphKeyMask = 1ull << 62;
constexpr uint64_t kMlaGraphKeyPayloadMask = (1ull << 62) - 1;

std::optional<StaticGraphTaskSignature> make_static_graph_task_signature(
    const ModelParams& params) {
  if (params.parallel.query_start_loc.size() != 2 ||
      params.embedding.linear_state_ids.size() != 1 ||
      params.num_accepted_tokens_host.size() != 1) {
    return std::nullopt;
  }
  return StaticGraphTaskSignature{
      .linear_state_id = params.embedding.linear_state_ids.front(),
      .num_accepted_tokens = params.num_accepted_tokens_host.front(),
      .query_start_loc_begin = params.parallel.query_start_loc.front(),
      .query_start_loc_end = params.parallel.query_start_loc.back(),
  };
}

StaticGraphTaskSignature make_static_graph_task_signature(
    const SpecVerifyGraphTaskSignal& signal) {
  return StaticGraphTaskSignature{
      .linear_state_id = signal.linear_state_id,
      .num_accepted_tokens = signal.num_accepted_tokens,
      .query_start_loc_begin = 0,
      .query_start_loc_end = signal.spec_width,
  };
}

void reset_capture_linear_state_to_padding(ModelParams& params) {
  if (params.embedding.linear_state_ids.empty()) {
    return;
  }
  std::fill(params.embedding.linear_state_ids.begin(),
            params.embedding.linear_state_ids.end(),
            kPaddingLinearStateId);
  CHECK(params.embedding.linear_state_indices.defined())
      << "ACL graph capture requires persistent linear-state indices.";
  CHECK_EQ(params.embedding.linear_state_indices.numel(),
           static_cast<int64_t>(params.embedding.linear_state_ids.size()))
      << "ACL graph capture linear-state host/device sizes must match.";
  params.embedding.linear_state_indices.fill_(kPaddingLinearStateId);
  std::fill(params.embedding.linear_state_read_ids.begin(),
            params.embedding.linear_state_read_ids.end(),
            kPaddingLinearStateId);
  if (params.embedding.linear_state_read_indices.defined()) {
    params.embedding.linear_state_read_indices.fill_(kPaddingLinearStateId);
  }
  params.linear_state_validity_mask.assign(
      params.embedding.linear_state_ids.size(), 0);
}

bool is_qwen3_5_dp_graph_step_supported(const ModelArgs& args,
                                        const runtime::Options& options,
                                        const ModelParams& params) {
  const std::vector<int32_t>& dp_token_nums =
      params.parallel.dp_global_token_nums;
  if (!is_qwen3_5_target_model_type(args.model_type()) ||
      dp_token_nums.size() <= 1) {
    return true;
  }

  const std::vector<int32_t>& raw_dp_token_nums =
      params.parallel.raw_dp_global_token_nums;
  if (!raw_dp_token_nums.empty() &&
      raw_dp_token_nums.size() != dp_token_nums.size()) {
    return false;
  }

  const std::vector<int32_t>& graph_dp_token_nums =
      raw_dp_token_nums.empty() ? dp_token_nums : raw_dp_token_nums;
  const int32_t num_tokens = graph_dp_token_nums.front();
  return !options.enable_graph_mode_decode_no_padding() && num_tokens > 0 &&
         std::ranges::all_of(graph_dp_token_nums, [num_tokens](int32_t count) {
           return count == num_tokens;
         });
}

std::optional<StaticGraphTaskSignature> static_mtp_graph_task_signature(
    const ModelParams& params,
    uint32_t bucket_num_tokens,
    const runtime::Options& options) {
  const int64_t spec_width = params.meta.q_max_seq_len;
  if (options.enable_fia_decode() ||
      params.graph.expanded_kv_seq_lens_vec.empty() ||
      !params.graph.input_tokens_override.defined() ||
      params.meta.num_sequences != 1 || bucket_num_tokens != spec_width ||
      !kernel::npu::tilelang::has_spec_verify_graph_update_specialization(
          spec_width, options.block_size())) {
    return std::nullopt;
  }
  return make_static_graph_task_signature(params);
}

uint64_t mix_graph_key(uint64_t hash, uint64_t value) {
  value += 0x9e3779b97f4a7c15ull;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
  value ^= value >> 31;
  return hash ^ (value + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2));
}

constexpr uint64_t paged_attention_plan_bucket_unchecked(int64_t max_kv,
                                                         int64_t block_size) {
  const uint64_t block =
      static_cast<uint64_t>((max_kv + block_size - 1) / block_size);
  // Keep the exact block endpoint separate. This preserves a conservative
  // boundary for vendor plans that may switch strategy on aligned lengths,
  // while reducing cold classifications from every token to at most two per
  // block.
  const uint64_t is_block_endpoint = max_kv % block_size == 0 ? 1 : 0;
  return (block << 1) | is_block_endpoint;
}

static_assert(paged_attention_plan_bucket_unchecked(127, 128) == 2);
static_assert(paged_attention_plan_bucket_unchecked(128, 128) == 3);
static_assert(paged_attention_plan_bucket_unchecked(129, 128) == 4);
static_assert(paged_attention_plan_bucket_unchecked(255, 128) == 4);
static_assert(paged_attention_plan_bucket_unchecked(256, 128) == 5);
static_assert(paged_attention_plan_bucket_unchecked(257, 128) == 6);

uint64_t paged_attention_plan_bucket(int64_t max_kv, int64_t block_size) {
  CHECK_GT(max_kv, 0);
  CHECK_GT(block_size, 0);
  return paged_attention_plan_bucket_unchecked(max_kv, block_size);
}

uint64_t grouped_decode_graph_key(uint32_t bucket_num_tokens,
                                  uint64_t num_tokens,
                                  uint64_t num_requests,
                                  uint64_t request_page_columns = 0,
                                  uint64_t token_page_columns = 0) {
  const uint64_t query_width = num_tokens / num_requests;
  const uint64_t tail_tokens = bucket_num_tokens % query_width;
  const uint64_t padded_num_requests =
      bucket_num_tokens / query_width + static_cast<uint64_t>(tail_tokens != 0);
  // The native token bucket may end with a shorter padding request.
  if (request_page_columns == 0) {
    const uint64_t key = kSpecVerifyGraphKeyMask | (padded_num_requests << 32) |
                         bucket_num_tokens;
    return tail_tokens == 0 ? key : mix_graph_key(key, tail_tokens);
  }
  CHECK_LE(bucket_num_tokens, kSpecVerifyBucketMask);
  CHECK_LE(padded_num_requests, kSpecVerifyFieldMask);
  CHECK_LE(request_page_columns, kSpecVerifyFieldMask);
  CHECK_LE(token_page_columns, kSpecVerifyExpandedBlockMask);
  const uint64_t key = kSpecVerifyGraphKeyMask | (token_page_columns << 48) |
                       (request_page_columns << 32) |
                       (padded_num_requests << 16) | bucket_num_tokens;
  return tail_tokens == 0 ? key : mix_graph_key(key, tail_tokens);
}

uint64_t static_mtp_graph_task_key(uint64_t base_key,
                                   const StaticGraphTaskSignature& signature) {
  uint64_t hash = mix_graph_key(kStaticGraphTaskHashSeed, base_key);
  hash = mix_graph_key(hash, static_cast<uint64_t>(signature.linear_state_id));
  hash =
      mix_graph_key(hash, static_cast<uint64_t>(signature.num_accepted_tokens));
  hash = mix_graph_key(hash,
                       static_cast<uint64_t>(signature.query_start_loc_begin));
  hash =
      mix_graph_key(hash, static_cast<uint64_t>(signature.query_start_loc_end));
  // Retain the spec-verify namespace bit. A signature comparison on replay
  // guards correctness even in the astronomically unlikely event of a hash
  // collision.
  return hash | kSpecVerifyGraphKeyMask;
}

std::pair<torch::Tensor, torch::Tensor> find_attention_plan_kv_cache(
    const std::vector<KVCache>& kv_caches) {
  for (const auto& cache : kv_caches) {
    auto k_cache = cache.get_k_cache();
    auto v_cache = cache.get_v_cache();
    if (k_cache.defined() && v_cache.defined() && k_cache.numel() > 0 &&
        v_cache.numel() > 0) {
      return {std::move(k_cache), std::move(v_cache)};
    }
  }
  return {torch::Tensor(), torch::Tensor()};
}

std::optional<std::array<const void*, 11>> spec_verify_input_addresses(
    const torch::Tensor& positions,
    const ModelParams& params) {
  // The graph key fixes tensor view shapes; this address list protects their
  // backing storage. Fixed-capacity packed buffers keep the corresponding
  // strides stable across replay generations.
  const std::array<const torch::Tensor*, 11> sources = {
      &params.graph.input_tokens_override,
      &positions,
      &params.attention.device.q_seq_lens,
      &params.attention.device.kv_seq_lens,
      &params.attention.device.new_cache_slots,
      &params.attention.device.block_tables,
      &params.embedding.linear_state_indices,
      &params.embedding.linear_state_read_indices,
      &params.attention.device.q_cu_seq_lens,
      &params.graph.expanded_kv_seq_lens,
      &params.graph.expanded_block_tables};
  std::array<const void*, 11> addresses;
  for (size_t i = 0; i < sources.size(); ++i) {
    if (!sources[i]->defined()) {
      return std::nullopt;
    }
    addresses[i] = sources[i]->data_ptr();
  }
  return addresses;
}

ModelOutput forward_eager(CausalLM* model,
                          const torch::Tensor& tokens,
                          const torch::Tensor& positions,
                          std::vector<KVCache>& kv_cache,
                          const ModelParams& params) {
  GraphExecutionInput input(params);
  if (params.enable_graph || params.attn_metadata != nullptr) {
    auto& eager_params = input.mutable_params();
    eager_params.enable_graph = false;
    eager_params.attn_metadata.reset();
  }
  return model->forward(params.graph.input_tokens_override.defined()
                            ? params.graph.input_tokens_override
                            : tokens,
                        positions,
                        kv_cache,
                        input.params());
}

void hash_graph_key_value(uint64_t& hash, uint64_t value) {
  constexpr uint64_t kFnvPrime = 1099511628211ull;
  for (int32_t i = 0; i < 8; ++i) {
    hash ^= (value >> (i * 8)) & 0xffull;
    hash *= kFnvPrime;
  }
}

uint64_t get_mla_graph_key(uint32_t bucket_num_tokens,
                           int32_t capture_kv_seq_len_bucket) {
  constexpr uint64_t kFnvOffsetBasis = 1469598103934665603ull;
  uint64_t hash = kFnvOffsetBasis;
  hash_graph_key_value(hash, bucket_num_tokens);
  hash_graph_key_value(hash, static_cast<uint64_t>(capture_kv_seq_len_bucket));

  return kMlaGraphKeyMask | (hash & kMlaGraphKeyPayloadMask);
}
}  // namespace

void AclGraph::capture(CausalLM* model,
                       const runtime::Options& options,
                       const torch::Tensor& tokens,
                       const torch::Tensor& positions,
                       const ModelParams& params,
                       std::vector<KVCache>& kv_cache,
                       uint32_t bucket_num_tokens,
                       c10_npu::MempoolId_t graph_pool) {
  const uint32_t actual_num_tokens =
      static_cast<uint32_t>(tokens.size(/*dim=*/0));
  CHECK_GE(bucket_num_tokens, actual_num_tokens);
  num_tokens_ = bucket_num_tokens;
  const auto static_graph_task_signature =
      static_mtp_graph_task_signature(params, bucket_num_tokens, options);

  auto& tensor_options = model->options();

  c10_npu::npuSynchronizeDevice();

  // Begin graph capture using NPUGraph mempool for temporary tensor management
  // Get current NPU stream from libtorch NPU API
  aclrtStream stream =
      c10_npu::getCurrentNPUStream(tensor_options.device().index()).stream();

  // For hybrid models (e.g., qwen3_next with mixed GDN/full_attention layers),
  // we need to find the first Full Attention layer to get the correct kv_cache.
  // GDN layers have empty key_cache_/value_cache_ while Full Attention layers
  // have valid kv caches. Using layer 0's cache directly would be incorrect
  // if layer 0 is a GDN layer.
  auto [k_cache, v_cache] = find_attention_plan_kv_cache(kv_cache);
  auto graph_params = persistent_param_.update(tokens,
                                               k_cache,
                                               v_cache,
                                               positions,
                                               params,
                                               num_tokens_,
                                               /*return_capture_params=*/true,
                                               /*skip_token_update=*/false,
                                               /*for_capture=*/true);

  // Use the returned ModelParams for graph capture
  CHECK(graph_params.has_value()) << "update() should return ModelParams when "
                                     "return_capture_params=true";
  if (model->is_hybrid_linear_attention()) {
    reset_capture_linear_state_to_padding(graph_params.value());
  }
  const bool can_update_paged_attention =
      model->is_hybrid_linear_attention() &&
      params.graph.input_tokens_override.defined() &&
      actual_num_tokens == bucket_num_tokens &&
      actual_num_tokens == static_cast<uint32_t>(params.meta.num_sequences) *
                               params.meta.q_max_seq_len &&
      kernel::npu::tilelang::has_spec_verify_graph_update_specialization(
          params.meta.q_max_seq_len, options.block_size());
  const auto spec_verify_attention_plan =
      can_update_paged_attention
          ? persistent_param_.paged_attention_plan_descriptor(actual_num_tokens)
          : std::nullopt;
  int64_t spec_verify_kv_split_core_count = 0;
  if (spec_verify_attention_plan) {
    spec_verify_kv_split_core_count = static_cast<int64_t>(
        spec_verify_attention_plan->normalized_tiling.at(static_cast<size_t>(
            spec_verify_attention_plan->layout.kv_split_core_count_offset)));
    if (spec_verify_kv_split_core_count > 0) {
      spec_verify_input_addresses_at_capture_ =
          spec_verify_input_addresses(positions, params);
    }
  }
  if (spec_verify_input_addresses_at_capture_) {
    graph_input_tokens_ = params.graph.input_tokens_override;
    spec_verify_block_size_ = options.block_size();
    spec_verify_kv_split_core_count_ = spec_verify_kv_split_core_count;
    spec_verify_paged_attention_tiling_layout_ =
        spec_verify_attention_plan->layout;
    const int64_t paged_attention_tiling_words = static_cast<int64_t>(
        spec_verify_attention_plan->normalized_tiling.size());
    CHECK_GT(paged_attention_tiling_words, 0);
    CHECK_LE(paged_attention_tiling_words,
             persistent_param_.tiling_data().numel());
    graph_paged_attention_tiling_data_ =
        persistent_param_.tiling_data().clone();
    // The paged-attention launch and the TileLang dynamic update must target
    // storage owned by this graph. A slot's persistent tiling tensor is shared
    // by every graph variant and can be overwritten while another variant is
    // still replaying.
    graph_params->graph.tiling_data = graph_paged_attention_tiling_data_;
    graph_params->graph.expanded_tiling_data =
        graph_paged_attention_tiling_data_;
  }
  prepare_model_graph_metadata(
      model,
      persistent_param_.persistent_positions(num_tokens_),
      graph_params.value());
  if (graph_paged_attention_tiling_data_.defined()) {
    // Raw TileLang launches are not replayed by the captured ACL graph. Run
    // the initial tiling update on the producer stream and let the existing
    // stream synchronization complete it before capture begins.
    update_spec_verify_attention_tiling(graph_params.value());
  }

  if (model->is_hybrid_linear_attention()) {
    graph_task_context_ = std::make_shared<AclGraphTaskUpdateContext>();
    graph_task_context_->begin_capture();
    graph_params->graph.acl_graph_task_update_context = graph_task_context_;
  }
  // Synchronize stream to ensure all data is copied to graph persistent buffers
  aclrtSynchronizeStream(stream);

  // Acquire device-level lock to prevent prepare_work_before_execute from
  // executing simultaneously, which would trigger synchronous operations
  // that conflict with capture mode
  auto device_idx = tensor_options.device().index();
  Device::empty_cache(device_idx);

  bool need_restore_stream = false;
  graph_stream_ = stream;

  // capture lock scope
  {
    auto& capture_lock =
        ::xllm::npu::DeviceCaptureLock::get_instance().get_lock(device_idx);
    std::lock_guard<std::mutex> lock_guard(capture_lock);

    if (c10_npu::getCurrentNPUStream(device_idx) ==
        c10_npu::getDefaultNPUStream(device_idx)) {
      c10_npu::setCurrentNPUStream(capture_stream_.value());
      aclrtSynchronizeStream(capture_stream_.value().stream());
      graph_stream_ = capture_stream_.value().stream();
      need_restore_stream = true;
    }
    VLOG(kGraphExecutorLogVerboseLevel)
        << "ACL graph capture begin, bucket_num_tokens=" << bucket_num_tokens
        << ", actual_num_tokens=" << actual_num_tokens;

    // Reuse one pool per graph slot so bucket captures can share allocator
    // storage while the double-buffer slots remain independent.
    bool capture_started = false;
    try {
      graph_.capture_begin(
          graph_pool,
          aclmdlRICaptureMode::ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL);
      capture_started = true;
      // Execute forward pass - NPUGraph mempool manages temporary tensors
      auto forward_result =
          model->forward(graph_input_tokens_.defined()
                             ? graph_input_tokens_
                             : persistent_param_.persistent_tokens(num_tokens_),
                         {persistent_param_.persistent_positions(num_tokens_)},
                         kv_cache,
                         {graph_params.value()});

      persistent_param_.set_hidden_states(forward_result.hidden_states);
      if (options.enable_graph_aux_hidden_states() &&
          forward_result.aux_hidden_states.defined()) {
        persistent_param_.set_aux_hidden_states(
            forward_result.aux_hidden_states);
      }
      graph_.capture_end();
      capture_started = false;
    } catch (...) {
      if (capture_started) {
        try {
          graph_.capture_end();
        } catch (const std::exception& cleanup_error) {
          LOG(ERROR) << "ACL graph capture_end during cleanup failed: "
                     << cleanup_error.what();
        } catch (...) {
          LOG(ERROR) << "ACL graph capture_end during cleanup failed.";
        }
        graph_.reset();
      }
      if (need_restore_stream) {
        c10_npu::setCurrentNPUStream(
            c10_npu::getDefaultNPUStream(tensor_options.device().index()));
      }
      throw;
    }
    if (graph_task_context_ != nullptr) {
      graph_task_context_->end_capture();
    }
    if (need_restore_stream) {
      c10_npu::setCurrentNPUStream(
          c10_npu::getDefaultNPUStream(tensor_options.device().index()));
    }
  }
  // Capture uses padding state; replay real inputs once after capture finishes.
  aclrtSynchronizeStream(graph_stream_);
  first_hybrid_replay_after_capture_ = model->is_hybrid_linear_attention();
  replay(model, tokens, positions, kv_cache, params);
  static_graph_task_signature_ = static_graph_task_signature;
}

void AclGraph::replay_and_update_task_params(const ModelParams& params,
                                             bool update_causal_conv1d_tasks) {
  auto& causal_conv1d_tasks = graph_task_context_->causal_conv1d_tasks;
  auto& fused_infer_attention_tasks =
      graph_task_context_->fused_infer_attention_tasks;

  const bool has_causal_conv1d_tasks =
      update_causal_conv1d_tasks && !causal_conv1d_tasks.empty();
  const bool has_fused_infer_attention_tasks =
      !fused_infer_attention_tasks.empty();
  if (!has_causal_conv1d_tasks && !has_fused_infer_attention_tasks) {
    graph_.replay();
    return;
  }

  const auto& state_ids = params.embedding.linear_state_ids;
  if (has_causal_conv1d_tasks) {
    const auto& query_start_loc = params.parallel.query_start_loc;
    CHECK_EQ(query_start_loc.size(), state_ids.size() + 1)
        << "causal_conv1d cache indices must be sequence-scoped";
    CHECK_EQ(query_start_loc.back(),
             causal_conv1d_tasks.front().x.size(/*dim=*/0))
        << "causal_conv1d query offsets must cover the captured input";
    if (!params.num_accepted_tokens_host.empty()) {
      CHECK_EQ(params.num_accepted_tokens_host.size(), state_ids.size())
          << "causal_conv1d requires one accepted-token count per sequence";
    }
  }

  c10::ArrayRef<int32_t> kv_lengths;
  size_t graph_batch_size = 0;
  if (has_fused_infer_attention_tasks) {
    const auto& first_task = fused_infer_attention_tasks.front();
    graph_batch_size = static_cast<size_t>(first_task.query.size(/*dim=*/0));
    const auto& token_kv_lengths = params.graph.expanded_kv_seq_lens_vec;
    kv_lengths = first_task.dcp_size > 1 || token_kv_lengths.empty()
                     ? params.attention.host.kv_seq_lens
                     : token_kv_lengths;
    CHECK_LE(kv_lengths.size(), graph_batch_size)
        << "FIA graph update KV lengths exceed captured query tokens";
  }

  c10_npu::NPUStream update_stream = update_stream_.value();
  graph_.replay();
  c10_npu::NPUStreamGuard stream_guard(update_stream);
  std::vector<int64_t> linear_state_indices_host;
  if (has_causal_conv1d_tasks) {
    linear_state_indices_host.assign(state_ids.begin(), state_ids.end());
  }
  std::vector<int64_t> actual_seq_lengths_kv;
  if (has_fused_infer_attention_tasks) {
    actual_seq_lengths_kv.resize(graph_batch_size, /*value=*/1);
    std::copy(
        kv_lengths.begin(), kv_lengths.end(), actual_seq_lengths_kv.begin());
    const auto& first_task = fused_infer_attention_tasks.front();
    if (first_task.dcp_size > 1) {
      const KVShardLayout layout(
          static_cast<int32_t>(first_task.key.size(/*dim=*/1)),
          first_task.dcp_size,
          first_task.dcp_rank);
      for (int64_t& length : actual_seq_lengths_kv) {
        length = layout.local_token_count(length);
      }
    }
  }
  auto update_causal_conv1d_task = [&](CausalConv1dGraphTask& task) {
    c10_npu::graph_task_update_begin(update_stream, task.handle);
    xllm::kernel::causal_conv1d_out(
        task.output,
        task.x,
        task.weight,
        task.conv_state,
        /*bias_opt=*/std::nullopt,
        torch::IntArrayRef(params.parallel.query_start_loc),
        torch::IntArrayRef(linear_state_indices_host),
        /*initial_state_mode_opt=*/torch::IntArrayRef(),
        torch::IntArrayRef(params.num_accepted_tokens_host),
        kCausalConv1dActivationSilu,
        kCausalConv1dGraphPadSlotId,
        kCausalConv1dRunModeUpdate);
    c10_npu::graph_task_update_end(update_stream);
    task.event->record(update_stream);
  };

  auto update_fused_infer_attention_task =
      [&](FusedInferAttentionGraphTask& task) {
        const auto& signature =
            *graph_task_context_->fused_infer_attention_workspace_signature;
        c10_npu::graph_task_update_begin(update_stream, task.handle);
        kernel::npu::npu_fused_infer_attention_decode_out(
            task.query,
            task.key,
            task.value,
            task.block_table,
            signature.actual_seq_lengths,
            actual_seq_lengths_kv,
            signature.scale,
            graph_task_context_->fused_infer_attention_workspace,
            task.output,
            task.softmax_lse);
        c10_npu::graph_task_update_end(update_stream);
        task.event->record(update_stream);
      };

  size_t causal_conv1d_index =
      update_causal_conv1d_tasks ? 0 : causal_conv1d_tasks.size();
  size_t fused_infer_attention_index = 0;
  while (causal_conv1d_index < causal_conv1d_tasks.size() ||
         fused_infer_attention_index < fused_infer_attention_tasks.size()) {
    const bool causal_conv1d_available =
        causal_conv1d_index < causal_conv1d_tasks.size();
    const bool fused_infer_attention_available =
        fused_infer_attention_index < fused_infer_attention_tasks.size();
    const bool update_causal_conv1d =
        causal_conv1d_available &&
        (!fused_infer_attention_available ||
         causal_conv1d_tasks[causal_conv1d_index].capture_order <
             fused_infer_attention_tasks[fused_infer_attention_index]
                 .capture_order);
    if (update_causal_conv1d) {
      update_causal_conv1d_task(causal_conv1d_tasks[causal_conv1d_index]);
      ++causal_conv1d_index;
    } else {
      update_fused_infer_attention_task(
          fused_infer_attention_tasks[fused_infer_attention_index]);
      ++fused_infer_attention_index;
    }
  }
}

AclGraph::~AclGraph() {
  if (graph_stream_ != nullptr) {
    aclrtSynchronizeStream(graph_stream_);
  } else if (capture_stream_.has_value()) {
    aclrtSynchronizeStream(capture_stream_.value().stream());
  }
  if (replay_done_event_ != nullptr) {
    aclrtDestroyEvent(replay_done_event_);
    replay_done_event_ = nullptr;
  }
  if (replay_input_ready_event_ != nullptr) {
    aclrtDestroyEvent(replay_input_ready_event_);
    replay_input_ready_event_ = nullptr;
  }
}

AclGraph::AclGraph(GraphPersistentParam& persistent_param,
                   c10::DeviceIndex device_index,
                   const c10_npu::NPUStream& capture_stream)
    : persistent_param_(persistent_param) {
  capture_stream_ = capture_stream;
  update_stream_ = c10_npu::getStreamFromPool(true, device_index);
  CHECK_EQ(aclrtCreateEventWithFlag(&replay_input_ready_event_, ACL_EVENT_SYNC),
           ACL_SUCCESS)
      << "Failed to create ACL graph replay input-ready event";
  CHECK_EQ(aclrtCreateEventWithFlag(&replay_done_event_, ACL_EVENT_SYNC),
           ACL_SUCCESS)
      << "Failed to create ACL graph replay completion event";
  VLOG(kGraphExecutorLogVerboseLevel)
      << "Initialized capture_stream"
      << ", id: " << capture_stream_.value().id()
      << ", device_index: " << static_cast<int32_t>(device_index);
}

void AclGraph::make_graph_wait_for_current_stream(aclrtStream current_stream) {
  CHECK_NE(graph_stream_, nullptr) << "graph_stream is not initialized";
  CHECK_NE(replay_input_ready_event_, nullptr)
      << "replay_input_ready_event is not initialized";
  if (current_stream == graph_stream_) {
    return;
  }
  CHECK_EQ(aclrtRecordEvent(replay_input_ready_event_, current_stream),
           ACL_SUCCESS)
      << "aclrtRecordEvent(replay_input_ready_event) failed";
  CHECK_EQ(aclrtStreamWaitEvent(graph_stream_, replay_input_ready_event_),
           ACL_SUCCESS)
      << "aclrtStreamWaitEvent(graph_stream, replay_input_ready_event) failed";
}

void AclGraph::make_current_stream_wait_for_graph(aclrtStream current_stream) {
  CHECK_NE(graph_stream_, nullptr) << "graph_stream is not initialized";
  CHECK_NE(replay_done_event_, nullptr)
      << "replay_done_event is not initialized";
  CHECK_EQ(aclrtRecordEvent(replay_done_event_, graph_stream_), ACL_SUCCESS)
      << "aclrtRecordEvent(replay_done_event) failed";
  if (current_stream != graph_stream_) {
    CHECK_EQ(aclrtStreamWaitEvent(current_stream, replay_done_event_),
             ACL_SUCCESS)
        << "aclrtStreamWaitEvent(current_stream, replay_done_event) failed";
  }
}

void AclGraph::prepare_model_graph_metadata(CausalLM* model,
                                            const torch::Tensor& positions,
                                            ModelParams& params) {
  CHECK(model != nullptr) << "ACL graph model must not be null";
  if (!model->requires_graph_forward_metadata()) {
    return;
  }
  if (!model_graph_metadata_state_) {
    model_graph_metadata_state_ = model->create_graph_forward_metadata_state();
    CHECK(model_graph_metadata_state_)
        << "ACL graph metadata state must be initialized during capture";
  }
  model->prepare_graph_forward_metadata(
      model_graph_metadata_state_.get(), positions, params);
  CHECK(params.attn_metadata)
      << "model graph metadata preparation did not populate attn_metadata";
}

void AclGraph::update_spec_verify_attention_tiling(const ModelParams& params) {
  kernel::npu::tilelang::spec_verify_attention_tiling_update(
      params.graph.expanded_kv_seq_lens,
      graph_paged_attention_tiling_data_,
      spec_verify_paged_attention_tiling_layout_.value(),
      params.meta.q_max_seq_len,
      spec_verify_block_size_,
      params.meta.kv_max_seq_len,
      spec_verify_kv_split_core_count_);
}

ModelOutput AclGraph::replay(CausalLM* model,
                             const torch::Tensor& tokens,
                             const torch::Tensor& positions,
                             std::vector<KVCache>& kv_cache,
                             const ModelParams& params) {
  const uint32_t actual_num_tokens =
      static_cast<uint32_t>(tokens.size(/*dim=*/0));
  CHECK_LE(actual_num_tokens, num_tokens_)
      << "num_tokens mismatch: expected <= " << num_tokens_ << ", got "
      << actual_num_tokens;

  // Update persistent parameters with new input data
  // Note: tiling_data is updated in update() if needed - for hybrid models
  // (e.g., qwen3_next with mixed GDN/attention layers), tiling should only
  // be updated when Full Attention layers are involved, which is determined
  // by k_cache being valid and non-empty
  const bool needs_graph_metadata = model->requires_graph_forward_metadata() ||
                                    model->is_hybrid_linear_attention();
  const bool has_fia_tasks =
      graph_task_context_ != nullptr &&
      !graph_task_context_->fused_infer_attention_tasks.empty();
  const bool replay_inputs_prepared =
      replay_inputs_prepared_.exchange(false, std::memory_order_acq_rel);
  const bool static_tasks_signaled =
      static_graph_task_signature_.has_value() &&
      static_tasks_signaled_.exchange(
          /*desired=*/false, std::memory_order_acq_rel);
  const bool can_use_prepared_inputs =
      replay_inputs_prepared && params.graph.input_tokens_override.defined() &&
      !needs_graph_metadata;
  std::optional<ModelParams> graph_params;
  const ModelParams* spec_verify_params = nullptr;
  if (graph_paged_attention_tiling_data_.defined()) {
    if (spec_verify_input_addresses(positions, params) !=
        spec_verify_input_addresses_at_capture_) {
      LOG_FIRST_N(ERROR, 1)
          << "Falling back to eager speculative verification because graph "
             "input source storage moved after capture.";
      COUNTER_INC(num_model_execution_total_eager);
      return forward_eager(model, tokens, positions, kv_cache, params);
    }
    // Raw TileLang launches require an explicit metadata refresh.
    persistent_param_.update_spec_verify_inputs(positions, params);
    update_spec_verify_attention_tiling(params);
    spec_verify_params = &params;
    if (!params.num_accepted_tokens.defined()) {
      graph_params.emplace(params.clone());
      graph_params->num_accepted_tokens_host.assign(params.meta.num_sequences,
                                                    /*value=*/1);
    }
  } else if (can_use_prepared_inputs) {
    persistent_param_.update_tokens(tokens, params, num_tokens_);
  } else {
    auto [k_cache, v_cache] = find_attention_plan_kv_cache(kv_cache);
    auto updated_graph_params =
        persistent_param_.update(tokens,
                                 k_cache,
                                 v_cache,
                                 positions,
                                 params,
                                 num_tokens_,
                                 needs_graph_metadata,
                                 /*skip_token_update=*/false,
                                 /*for_capture=*/false,
                                 /*update_paged_attention_plan=*/
                                 !has_fia_tasks);
    if (updated_graph_params.has_value()) {
      graph_params.emplace(std::move(*updated_graph_params));
    }
    if (needs_graph_metadata) {
      CHECK(graph_params.has_value())
          << "ACL graph replay requires persistent params for graph metadata";
      prepare_model_graph_metadata(
          model,
          persistent_param_.persistent_positions(num_tokens_),
          graph_params.value());
    }
  }

  aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

  const bool has_dcp_fused_infer_attention_tasks =
      has_fia_tasks &&
      graph_task_context_->fused_infer_attention_tasks.front().dcp_size > 1;
  // The first hybrid replay must wait for real inputs to replace capture
  // padding.
  if (graph_paged_attention_tiling_data_.defined() ||
      has_dcp_fused_infer_attention_tasks ||
      first_hybrid_replay_after_capture_) {
    make_graph_wait_for_current_stream(stream);
  }
  first_hybrid_replay_after_capture_ = false;
  if (graph_task_context_ == nullptr) {
    graph_.replay();
  } else {
    const ModelParams* replay_params =
        graph_params ? &*graph_params : spec_verify_params;
    CHECK(replay_params != nullptr)
        << "ACL graph task updates require the current model parameters";
    const bool use_static_graph_tasks =
        static_tasks_signaled &&
        static_graph_task_signature_ ==
            make_static_graph_task_signature(*replay_params);
    replay_and_update_task_params(
        *replay_params,
        /*update_causal_conv1d_tasks=*/!use_static_graph_tasks);
  }
  make_current_stream_wait_for_graph(stream);

  // Return the actual num_tokens portion of ModelOutput
  // Note: aux_hidden_states handling is done in AclGraphExecutorImpl::run()
  // since replay() doesn't have access to options
  return ModelOutput(persistent_param_.hidden_states(actual_num_tokens));
}

void AclGraph::prepare_replay_inputs(const torch::Tensor& tokens,
                                     const torch::Tensor& positions,
                                     std::vector<KVCache>& kv_cache,
                                     const ModelParams& params) {
  const uint32_t actual_num_tokens =
      static_cast<uint32_t>(tokens.size(/*dim=*/0));
  CHECK_LE(actual_num_tokens, num_tokens_)
      << "num_tokens mismatch: expected <= " << num_tokens_ << ", got "
      << actual_num_tokens;
  auto [k_cache, v_cache] = find_attention_plan_kv_cache(kv_cache);
  persistent_param_.update(tokens,
                           k_cache,
                           v_cache,
                           positions,
                           params,
                           num_tokens_,
                           /*return_capture_params=*/false,
                           /*skip_token_update=*/true);
  replay_inputs_prepared_.store(true, std::memory_order_release);
}

void AclGraph::prepare_static_mtp_graph_tasks(
    const StaticGraphTaskSignature& signature,
    const c10_npu::NPUStream& signal_stream) {
  if (static_graph_task_signature_ != signature ||
      graph_task_context_ == nullptr) {
    return;
  }
  c10_npu::NPUStreamGuard stream_guard(signal_stream);
  for (auto& task : graph_task_context_->causal_conv1d_tasks) {
    task.event->record(signal_stream);
  }
  static_tasks_signaled_.store(/*desired=*/true, std::memory_order_release);
}

AclGraphExecutorImpl::AclGraphExecutorImpl(CausalLM* model,
                                           const ModelArgs& args,
                                           const torch::Device& device,
                                           const runtime::Options& options)
    : model_(model),
      args_(args),
      device_(device),
      options_(options),
      num_decode_tokens_per_req_(SpeculativeConfig::num_decode_tokens_per_req(
          options.num_speculative_tokens(),
          options.speculative_algorithm(),
          options.is_draft_engine())) {
  const bool is_hybrid_linear_attention = model->is_hybrid_linear_attention();
  const bool supports_mla_graph_kv_bucketing =
      model->supports_mla_graph_kv_bucketing();
  graph_slot_count_ = options_.enable_graph_double_buffer() ? 2 : 1;
  for (int32_t slot_idx = 0; slot_idx < graph_slot_count_; ++slot_idx) {
    GraphSlot& slot = graph_slots_[slot_idx];
    slot.persistent_param =
        std::make_unique<GraphPersistentParam>(args_,
                                               device_,
                                               options_,
                                               is_hybrid_linear_attention,
                                               supports_mla_graph_kv_bucketing);
    slot.graph_pool = c10_npu::graph_pool_handle();
  }
}

bool AclGraphExecutorImpl::supports_graph_input(
    const ModelParams& params) const {
  if (!params.meta.batch_forward_type.is_decode() || args_.n_layers() == 1) {
    return false;
  }
  if (params.meta.q_max_seq_len <= 1) {
    return true;
  }
  if (!model_->is_hybrid_linear_attention() || options_.cp_size() > 1 ||
      !params.attention.host.is_causal) {
    return false;
  }

  const auto& query_lengths = params.attention.host.q_seq_lens;
  const auto num_tokens = params.graph.expanded_kv_seq_lens_vec.size();
  return !query_lengths.empty() &&
         num_tokens == query_lengths.size() * params.meta.q_max_seq_len &&
         std::ranges::all_of(query_lengths, [&](int32_t length) {
           return length == params.meta.q_max_seq_len;
         });
}

ModelOutput AclGraphExecutorImpl::run(const torch::Tensor& tokens,
                                      const torch::Tensor& positions,
                                      std::vector<KVCache>& kv_caches,
                                      ModelParams& params) {
  auto run_eager = [&]() {
    return forward_eager(model_, tokens, positions, kv_caches, params);
  };
  if (!supports_graph_input(params)) {
    VLOG(kGraphExecutorLogVerboseLevel)
        << "ACL graph does not support this input layout";
    COUNTER_INC(num_model_execution_total_eager);
    return run_eager();
  }
  const bool has_query_groups = params.meta.q_max_seq_len > 1;
  if (model_->supports_mla_graph_kv_bucketing() &&
      options_.enable_speculative_decode() && !options_.is_draft_engine() &&
      SpeculativeConfig::is_eagle3_algorithm(
          options_.speculative_algorithm())) {
    LOG_FIRST_N(WARNING, 1)
        << "Falling back to eager mode for MLA Eagle3 target validation; the "
           "ACL graph path is not adapted for Eagle3 aux hidden-state "
           "validation yet.";
    COUNTER_INC(num_model_execution_total_eager);
    return run_eager();
  }

  const std::vector<int32_t>& dp_token_nums =
      params.parallel.dp_global_token_nums;
  if (!is_qwen3_5_dp_graph_step_supported(args_, options_, params)) {
    const std::vector<int32_t>& raw_dp_token_nums =
        params.parallel.raw_dp_global_token_nums;
    // Qwen3.5 DP graph is currently validated only with decode padding.
    // No-padding changes graph bucketing and MTP input updates, so a locally
    // prewarmed graph does not establish cross-rank replay compatibility.
    const bool decode_no_padding =
        options_.enable_graph_mode_decode_no_padding();
    LOG_FIRST_N(WARNING, 1)
        << "Falling back to eager mode because DP ACL graph requires a "
           "balanced, non-empty token distribution with decode padding. "
           "dp_global_token_nums="
        << dp_token_nums << ", raw_dp_global_token_nums=" << raw_dp_token_nums
        << ", decode_no_padding=" << decode_no_padding;
    COUNTER_INC(num_model_execution_total_eager);
    return run_eager();
  }

  if (!has_query_groups && dp_token_nums.size() > 1) {
    if (params.parallel.dp_is_decode.size() !=
        params.parallel.dp_global_token_nums.size()) {
      LOG_FIRST_N(WARNING, 1)
          << "Falling back to eager mode because dp_is_decode size ("
          << params.parallel.dp_is_decode.size()
          << ") does not match dp_global_token_nums size ("
          << params.parallel.dp_global_token_nums.size()
          << "); ACL graph decode requires valid DP forward metadata. "
          << "dp_global_token_nums=" << params.parallel.dp_global_token_nums
          << ", dp_is_decode=" << params.parallel.dp_is_decode;
      COUNTER_INC(num_model_execution_total_eager);
      return run_eager();
    }

    if (std::ranges::any_of(params.parallel.dp_is_decode,
                            [](int32_t flag) { return flag == 0; })) {
      LOG_FIRST_N(WARNING, 1)
          << "Falling back to eager mode because not all DP ranks are in "
             "decode phase; ACL graph decode requires all DP ranks to be "
             "decode to avoid using prefill or chunked-prefill token counts "
             "as graph bucket size. dp_global_token_nums="
          << params.parallel.dp_global_token_nums
          << ", dp_is_decode=" << params.parallel.dp_is_decode;
      COUNTER_INC(num_model_execution_total_eager);
      return run_eager();
    }
  }

  // For DP, all ranks use the largest rank-local token count as the graph key;
  // a local shard can be empty on some ranks.
  const uint32_t n_tokens = tokens.size(/*dim=*/0);
  const uint32_t max_local_num_tokens =
      dp_token_nums.size() > 1 ? util::max(dp_token_nums) : n_tokens;
  const uint32_t local_batch_size = n_tokens / num_decode_tokens_per_req_;
  const uint32_t max_local_batch_size =
      max_local_num_tokens / num_decode_tokens_per_req_;

  // Large decode batches create too many/too large ACL graphs and may OOM.
  // Fall back to eager mode when batch size exceeds the safety threshold.
  // Use max_local_batch_size so all DP ranks make the same decision and stay
  // in sync on HCCL collectives.
  const uint32_t decode_batch_size_limit = static_cast<uint32_t>(
      std::max<int32_t>(1, options_.acl_graph_decode_batch_size_limit()));
  if (max_local_batch_size > decode_batch_size_limit) {
    LOG_FIRST_N(WARNING, 1)
        << "Falling back to eager mode because decode local batch_size (max="
        << max_local_batch_size << ", local=" << local_batch_size << ") > "
        << decode_batch_size_limit
        << "; ACL graph is disabled for this request size to avoid OOM. "
        << "This message is logged only once. "
        << "Monitor counter 'num_model_execution_total_eager' for frequency.";
    COUNTER_INC(num_model_execution_total_eager);
    return run_eager();
  }

  const uint32_t bucket_num_tokens =
      static_cast<uint32_t>(runtime::get_decode_graph_token_bucket(
          max_local_num_tokens,
          options_.enable_graph_mode_decode_no_padding()));

  const auto max_seq_len = args_.max_position_embeddings();
  if (params.meta.kv_max_seq_len > max_seq_len) {
    LOG_FIRST_N(WARNING, 1)
        << "Falling back to eager mode because kv_max_seq_len ("
        << params.meta.kv_max_seq_len << ") > max_seq_len (" << max_seq_len
        << "). This message is logged only once. "
        << "Monitor counter 'num_model_execution_total_eager' for frequency.";
    COUNTER_INC(num_model_execution_total_eager);
    return run_eager();
  }

  uint64_t graph_key = get_graph_key(bucket_num_tokens, params);
  int32_t slot_idx = 0;
  {
    std::lock_guard<std::mutex> lock(graph_slots_mutex_);
    slot_idx = next_replay_slot_;
    next_replay_slot_ = (next_replay_slot_ + 1) % graph_slot_count_;
    last_started_replay_slot_ = slot_idx;
    auto& slot = graph_slots_[slot_idx];
    slot.is_prepared = false;
  }
  auto& active_slot = graph_slots_[slot_idx];
  auto& active_persistent_param = *active_slot.persistent_param;

  std::optional<StaticGraphTaskSignature> static_mtp_signature;
  if (has_query_groups && params.graph.input_tokens_override.defined()) {
    uint64_t attention_plan_class = 0;
    const auto& kv_lengths = params.graph.expanded_kv_seq_lens_vec;
    const uint64_t lookup_key =
        mix_graph_key(graph_key,
                      paged_attention_plan_bucket(std::ranges::max(kv_lengths),
                                                  options_.block_size()));
    if (auto plan_class = find_spec_verify_attention_plan_class(lookup_key)) {
      attention_plan_class = *plan_class;
    } else {
      // Cold path for a previously unseen KV block bucket. Run ATB Setup to
      // classify its immutable tiling plan, then reuse any graph already
      // captured for that plan class.
      auto [k_cache, v_cache] = find_attention_plan_kv_cache(kv_caches);
      auto descriptor =
          active_persistent_param.classify_spec_verify_paged_attention_plan(
              n_tokens, k_cache, v_cache, params);
      if (!descriptor.has_value()) {
        LOG_FIRST_N(ERROR, 1)
            << "Falling back to eager speculative verification because the "
               "paged-attention tiling layout cannot be classified safely.";
        COUNTER_INC(num_model_execution_total_eager);
        return run_eager();
      }
      std::lock_guard<std::mutex> lock(graph_slots_mutex_);
      auto descriptor_it =
          std::find(spec_verify_attention_plan_descriptors_.begin(),
                    spec_verify_attention_plan_descriptors_.end(),
                    descriptor.value());
      if (descriptor_it == spec_verify_attention_plan_descriptors_.end()) {
        spec_verify_attention_plan_descriptors_.push_back(
            std::move(descriptor.value()));
        attention_plan_class = spec_verify_attention_plan_descriptors_.size();
      } else {
        attention_plan_class =
            static_cast<uint64_t>(
                std::distance(spec_verify_attention_plan_descriptors_.begin(),
                              descriptor_it)) +
            1;
      }
      auto [it, inserted] = spec_verify_attention_plan_classes_.emplace(
          lookup_key, attention_plan_class);
      CHECK(inserted || it->second == attention_plan_class)
          << "paged-attention plan class changed for one KV block bucket";
      attention_plan_class = it->second;
    }
    if (!options_.enable_fia_decode() ||
        !is_qwen3_5_target_model_type(args_.model_type())) {
      graph_key = mix_graph_key(graph_key, attention_plan_class);
    }
    static_mtp_signature =
        static_mtp_graph_task_signature(params, bucket_num_tokens, options_);
    if (static_mtp_signature) {
      graph_key = static_mtp_graph_task_key(graph_key, *static_mtp_signature);
    }
  }

  std::shared_ptr<AclGraph> replay_graph;
  {
    std::lock_guard<std::mutex> lock(graph_slots_mutex_);
    auto it = active_slot.graphs.find(graph_key);
    if (it != active_slot.graphs.end()) {
      replay_graph = it->second;
    }
  }

  if (replay_graph != nullptr) {
    if (params.parallel.layer_wise_load_synchronizer != nullptr) {
      CHECK(params.parallel.layer_wise_load_synchronizer
                ->wait_all_on_current_stream())
          << "failed to wait for Host cache loads before ACL graph replay";
    }
    // Replay the existing graph
    VLOG(kGraphExecutorLogVerboseLevel)
        << "AclGraphExecutorImpl::run() in replay mode";
    ModelOutput result =
        replay_graph->replay(model_, tokens, positions, kv_caches, params);
    // Handle aux_hidden_states based on options
    if (options_.enable_graph_aux_hidden_states()) {
      torch::Tensor aux_hidden_states =
          active_persistent_param.aux_hidden_states(n_tokens);
      if (aux_hidden_states.defined() && aux_hidden_states.numel() > 0) {
        return ModelOutput(
            result.hidden_states, torch::Tensor(), aux_hidden_states);
      }
    }
    return result;
  }

  if (!has_query_groups && options_.enable_graph_mode_decode_no_padding()) {
    const uint32_t dp_size =
        static_cast<uint32_t>(std::max<int32_t>(1, options_.dp_size()));
    const uint32_t max_graph_batch_size =
        acl_graph_max_global_batch_size(static_cast<uint32_t>(std::max<int32_t>(
                                            1, options_.max_seqs_per_batch())),
                                        decode_batch_size_limit,
                                        dp_size);
    if (!is_acl_graph_decode_capture_allowed(max_local_batch_size,
                                             max_graph_batch_size,
                                             dp_size,
                                             params.meta.is_graph_warmup,
                                             num_decode_tokens_per_req_)) {
      LOG_FIRST_N(WARNING, 1)
          << "Falling back to eager mode because no ACL graph was prewarmed "
             "for no-padding decode batch_size="
          << max_local_batch_size << " (local=" << local_batch_size
          << ", max_graph_batch_size=" << max_graph_batch_size
          << ", dp_size=" << dp_size
          << "). Runtime capture is limited to graph warmup buckets to "
             "prevent unbounded graph memory growth. This message is logged "
             "only once. Monitor counter 'num_model_execution_total_eager' "
             "for frequency.";
      COUNTER_INC(num_model_execution_total_eager);
      return run_eager();
    }
  }

  // Graph doesn't exist for this bucket num_tokens, try to create it lazily
  if (!active_slot.graph_capture_stream.has_value()) {
    active_slot.graph_capture_stream =
        c10_npu::getStreamFromPool(/*isHighPriority=*/true, device_.index());
  }
  auto graph =
      std::make_shared<AclGraph>(active_persistent_param,
                                 device_.index(),
                                 active_slot.graph_capture_stream.value());
  VLOG(kGraphExecutorLogVerboseLevel)
      << "AclGraphExecutorImpl::run() in capture mode";
  graph->capture(model_,
                 options_,
                 tokens,
                 positions,
                 params,
                 kv_caches,
                 bucket_num_tokens,
                 active_slot.graph_pool);
  LOG(INFO) << "Lazy capturing ACL graph for bucket num_tokens: "
            << bucket_num_tokens << " (actual num_tokens: " << n_tokens
            << ") done";

  {
    std::lock_guard<std::mutex> lock(graph_slots_mutex_);
    if (static_mtp_signature) {
      while (active_slot.static_mtp_graph_keys.size() >=
             kMaxStaticMtpGraphVariantsPerSlot) {
        const uint64_t evicted_key = active_slot.static_mtp_graph_keys.front();
        active_slot.static_mtp_graph_keys.pop_front();
        active_slot.graphs.erase(evicted_key);
      }
      active_slot.static_mtp_graph_keys.push_back(graph_key);
    }
    // shared_ptr keeps a replay/prepare that already left the map alive if a
    // later capture evicts this static variant.
    active_slot.graphs[graph_key] = graph;
  }

  torch::Tensor hidden_states = active_persistent_param.hidden_states(n_tokens);
  if (options_.enable_graph_aux_hidden_states()) {
    torch::Tensor aux_hidden_states =
        active_persistent_param.aux_hidden_states(n_tokens);
    if (aux_hidden_states.defined() && aux_hidden_states.numel() > 0) {
      return ModelOutput(hidden_states, torch::Tensor(), aux_hidden_states);
    }
  }
  return ModelOutput(hidden_states);
}

void AclGraphExecutorImpl::prepare_graph_input(const torch::Tensor& tokens,
                                               const torch::Tensor& positions,
                                               std::vector<KVCache>& kv_caches,
                                               const ModelParams& params) {
  if (graph_slot_count_ <= 1 || model_->requires_graph_forward_metadata() ||
      model_->is_hybrid_linear_attention() || !supports_graph_input(params) ||
      !is_qwen3_5_dp_graph_step_supported(args_, options_, params)) {
    return;
  }
  if (params.parallel.dp_global_token_nums.size() > 1) {
    if (params.parallel.dp_is_decode.size() !=
        params.parallel.dp_global_token_nums.size()) {
      return;
    }
    if (std::ranges::any_of(params.parallel.dp_is_decode,
                            [](int32_t flag) { return flag == 0; })) {
      return;
    }
  }
  if (params.meta.kv_max_seq_len > args_.max_position_embeddings()) {
    return;
  }
  uint32_t graph_num_tokens = tokens.size(/*dim=*/0);
  if (params.parallel.dp_global_token_nums.size() > 1) {
    graph_num_tokens = util::max(params.parallel.dp_global_token_nums);
  }
  if (graph_num_tokens == 0) {
    return;
  }
  const uint32_t bucket_num_tokens =
      static_cast<uint32_t>(runtime::get_decode_graph_token_bucket(
          graph_num_tokens, options_.enable_graph_mode_decode_no_padding()));
  const uint64_t graph_key = get_graph_key(bucket_num_tokens, params);

  std::shared_ptr<AclGraph> graph;
  {
    std::lock_guard<std::mutex> lock(graph_slots_mutex_);
    if (last_started_replay_slot_ < 0) {
      return;
    }
    const int32_t prepare_slot =
        (last_started_replay_slot_ + 1) % graph_slot_count_;
    auto& slot = graph_slots_[prepare_slot];
    if (slot.is_prepared) {
      return;
    }
    auto it = slot.graphs.find(graph_key);
    if (it == slot.graphs.end()) {
      return;
    }
    graph = it->second;
    slot.is_prepared = true;
  }
  graph->prepare_replay_inputs(tokens, positions, kv_caches, params);
}

void AclGraphExecutorImpl::prepare_static_mtp_graph_tasks(
    const SpecVerifyGraphTaskSignal& signal,
    const Stream& signal_stream) {
  if (options_.enable_fia_decode() || !model_->is_hybrid_linear_attention() ||
      graph_slot_count_ != 1 ||
      !kernel::npu::tilelang::has_spec_verify_graph_update_specialization(
          signal.spec_width, options_.block_size()) ||
      signal.block_table_width < 1 ||
      signal.block_table_width > kSpecVerifyExpandedBlockMask ||
      signal.max_kv_seq_len < 1) {
    return;
  }
  const uint64_t bucket_num_tokens = static_cast<uint64_t>(signal.spec_width);
  const uint64_t width = static_cast<uint64_t>(signal.block_table_width);
  const uint64_t packed_key =
      grouped_decode_graph_key(static_cast<uint32_t>(bucket_num_tokens),
                               bucket_num_tokens,
                               /*num_requests=*/1,
                               width,
                               width);
  const uint64_t lookup_key =
      mix_graph_key(packed_key,
                    paged_attention_plan_bucket(signal.max_kv_seq_len,
                                                options_.block_size()));
  auto attention_plan_class = find_spec_verify_attention_plan_class(lookup_key);
  if (!attention_plan_class.has_value()) {
    return;
  }
  const uint64_t base_key =
      mix_graph_key(packed_key, attention_plan_class.value());
  const auto signature = make_static_graph_task_signature(signal);
  const uint64_t graph_key = static_mtp_graph_task_key(base_key, signature);
  std::shared_ptr<AclGraph> graph;
  {
    std::lock_guard<std::mutex> lock(graph_slots_mutex_);
    auto& graphs = graph_slots_[0].graphs;
    auto it = graphs.find(graph_key);
    if (it == graphs.end()) {
      return;
    }
    graph = it->second;
  }
  graph->prepare_static_mtp_graph_tasks(signature, *signal_stream.get_stream());
}

std::optional<uint64_t>
AclGraphExecutorImpl::find_spec_verify_attention_plan_class(
    uint64_t lookup_key) {
  std::lock_guard<std::mutex> lock(graph_slots_mutex_);
  auto it = spec_verify_attention_plan_classes_.find(lookup_key);
  if (it == spec_verify_attention_plan_classes_.end()) {
    return std::nullopt;
  }
  return it->second;
}

uint64_t AclGraphExecutorImpl::get_graph_key(uint32_t bucket_num_tokens,
                                             const ModelParams& params) const {
  if (params.meta.q_max_seq_len > 1) {
    const auto num_tokens = params.graph.expanded_kv_seq_lens_vec.size();
    const auto num_requests = params.attention.host.q_seq_lens.size();
    if (params.graph.input_tokens_override.defined()) {
      CHECK(params.attention.device.block_tables.defined());
      CHECK(params.graph.expanded_block_tables.defined());
      return grouped_decode_graph_key(
          bucket_num_tokens,
          num_tokens,
          num_requests,
          static_cast<uint64_t>(
              params.attention.device.block_tables.size(/*dim=*/1)),
          static_cast<uint64_t>(
              params.graph.expanded_block_tables.size(/*dim=*/1)));
    }
    return grouped_decode_graph_key(
        bucket_num_tokens, num_tokens, num_requests);
  }
  if (model_->supports_mla_graph_kv_bucketing()) {
    const int32_t capture_kv_seq_len_bucket =
        get_mla_capture_kv_seq_len_bucket(params, options_);
    return get_mla_graph_key(bucket_num_tokens, capture_kv_seq_len_bucket);
  }
  return bucket_num_tokens;
}

}  // namespace xllm::npu

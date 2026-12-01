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

#include "core/runtime/mtp_worker_impl.h"

#include <c10/core/StreamGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/common/constants.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/eplb/eplb_utils.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/kv_cache/layout/kv_cache_estimation.h"
#if defined(USE_NPU)
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"
#include "core/runtime/acl_graph_persistent_param.h"
#endif
#include "core/common/types.h"
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/draft_extend_input.h"
#include "core/framework/speculative/mtp_async_input_builder.h"
#include "core/framework/speculative/mtp_async_state.h"
#include "core/framework/speculative/mtp_json_object_state.h"
#include "core/framework/speculative/rejection_sampler.h"
#include "core/layers/common/dsa_topk_share_plan.h"
#include "core/layers/common/expanded_decode_metadata_builder.h"
#include "core/platform/platform.h"
#include "core/util/tensor_helper.h"
#include "runtime/llm_worker_impl.h"
#include "util/pretty_print.h"
#include "util/slice.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {
using mtp_async::TargetSpecVerifyMode;

constexpr size_t kMaxPendingTargetContexts = 2;
constexpr int64_t kMaxSpecVerifyGraphUpdateBlockTableWidth = (1 << 15) - 1;

torch::Tensor clone_host_tensor(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return tensor;
  }
  CHECK(tensor.device().is_cpu()) << "expected a CPU host tensor";
  return clone_contiguous_detached_tensor(tensor);
}

// The pageable memcpy avoids launching an ATen copy team on every TP rank.
void snapshot_host_block_table(torch::Tensor& table) {
  if (!table.defined()) {
    return;
  }
  if (table.device().is_cpu() && table.layout() == torch::kStrided &&
      table.dim() == 2 && table.scalar_type() == torch::kInt32 &&
      table.is_contiguous() && !table.is_neg() && !table.is_conj()) {
    torch::Tensor snapshot = torch::empty(
        table.sizes(), table.options().pinned_memory(/*pinned_memory=*/false));
    if (table.numel() != 0) {
      std::memcpy(snapshot.data_ptr(), table.data_ptr(), table.nbytes());
    }
    table = std::move(snapshot);
  } else {
    table = clone_host_tensor(table);
  }
}

void check_mtp_decode_states(
    const std::vector<EmbeddingCache::DecodeState>& states,
    const std::vector<std::string>& request_ids,
    const torch::Tensor& token_ids_host,
    bool allow_overlap_fake_token) {
  CHECK(!request_ids.empty())
      << "MTP decode requires request ids for bootstrap state validation";
  CHECK_GE(token_ids_host.numel(), static_cast<int64_t>(states.size()))
      << "MTP decode token/state count mismatch";

  Slice<int32_t> token_ids = tensor_slice(token_ids_host);
  for (int32_t i = 0; i < static_cast<int32_t>(states.size()); ++i) {
    const EmbeddingCache::DecodeState& state = states[i];
    const int32_t token_id = token_ids[i];
    CHECK(state.valid) << "MTP decode missing target state, request_id="
                       << request_ids[i];
    if (token_id < 0) {
      CHECK(allow_overlap_fake_token)
          << "MTP decode fake token is only allowed with schedule overlap, "
          << "request_id=" << request_ids[i];
      continue;
    }
    CHECK_EQ(state.token_id, token_id)
        << "MTP decode target state token mismatch, request_id="
        << request_ids[i];
  }
}

}  // namespace

template <typename TargetInput>
runtime::Options MTPWorkerImpl<TargetInput>::draft_options(
    const runtime::Options& options) {
  runtime::Options draft_options = options;
  if (KVCacheConfig::get_instance().enable_vmm_kvcache()) {
    draft_options.model_id(options.model_id() + "::mtp_draft");
  }
  draft_options.backend("llm")
      .enable_schedule_overlap(false)
      .is_draft_engine(true)
      .enable_graph_aux_hidden_states(true);
  return draft_options;
}

template <typename TargetInput>
MTPWorkerImpl<TargetInput>::MTPWorkerImpl(const ParallelArgs& parallel_args,
                                          const torch::Device& device,
                                          const runtime::Options& options,
                                          WorkerType worker_type)
    : MTPWorkerImpl<TargetInput>(
          parallel_args,
          device,
          options,
          MTPWorkerImpl<TargetInput>::draft_options(options),
          worker_type) {}

template <typename TargetInput>
MTPWorkerImpl<TargetInput>::MTPWorkerImpl(const ParallelArgs& parallel_args,
                                          const torch::Device& device,
                                          const runtime::Options& options,
                                          const runtime::Options& draft_opts,
                                          WorkerType worker_type)
    : DraftModelSpecWorkerImpl<TargetInput>(
          parallel_args,
          device,
          options,
          worker_type,
          configure_draft_parallel_args([&] {
            if (!options.enable_mtp_draft_body_tp1()) {
              return parallel_args;
            }
            CHECK(parallel_args.single_rank_group_ != nullptr)
                << "MTP draft body TP1 requires a single-rank process group";
            ParallelArgs draft_args = parallel_args;
            draft_args.kv_transfer_groups_ = parallel_args.kv_transfer_groups();
            draft_args.rank(0)
                .world_size(1)
                .dp_size(1)
                .ep_size(1)
                .cp_size(1)
                .tp_size(1)
                .sp_size(1);
            draft_args.mapping_data(nlohmann::json{});
            draft_args.process_group_ = parallel_args.single_rank_group_;
            draft_args.dp_local_process_group_ =
                parallel_args.single_rank_group_;
            draft_args.lm_head_group_ = parallel_args.tp_group_;
            draft_args.tp_group_ = parallel_args.single_rank_group_;
            draft_args.cp_group_ = parallel_args.single_rank_group_;
            draft_args.moe_ep_group_ = parallel_args.single_rank_group_;
            draft_args.moe_tp_group_ = parallel_args.single_rank_group_;
            return draft_args;
          }()),
          draft_opts),
      pd_draft_position_offset_(options.enable_disagg_pd() ? -1 : 0) {}

template <typename TargetInput>
MTPWorkerImpl<TargetInput>::~MTPWorkerImpl() {
  this->drain_pending_execution();
}

template <typename TargetInput>
bool MTPWorkerImpl<TargetInput>::init_model(
    const std::string& model_weights_path,
    int32_t random_seed,
    MasterStatus master_status) {
  if (!DraftModelSpecWorkerImpl<TargetInput>::init_model(
          model_weights_path, random_seed, master_status)) {
    return false;
  }

  if (draft_impl_->get_status() == WorkerImpl::Status::LOADED) {
    const std::string& draft_model_type =
        draft_impl_->context_.get_model_args().model_type();
    combined_draft_execution_path_ =
        mtp_async::classify_combined_draft_execution_path(draft_model_type);
#if defined(USE_NPU) || defined(USE_MLU)
    const bool native_models =
        !ModelConfig::is_python_model_impl(context_.get_model_impl()) &&
        !ModelConfig::is_python_model_impl(
            draft_impl_->context_.get_model_impl());
    const bool glm5_replay = is_glm5_next_family(draft_model_type);
    full_target_replay_ = glm5_replay;
#if defined(USE_MLU)
    full_target_replay_ =
        full_target_replay_ ||
        (native_models && is_qwen3_5_mtp_model_type(draft_model_type));
#endif
    if (full_target_replay_) {
      const auto& target_type = context_.get_model_args().model_type();
      const bool compatible_target =
          glm5_replay ? is_glm5_next_target_model_type(target_type)
                      : is_qwen3_5_target_model_type(target_type);
      CHECK(native_models && compatible_target)
          << "Incompatible draft context update: target=" << target_type
          << ", draft=" << draft_model_type
          << ", verify_mode=" << static_cast<int32_t>(target_verify_mode_);
    }
#endif
    draft_prefix_policy_ = mtp_async::classify_draft_prefix_policy(
        target_verify_mode_, combined_draft_execution_path_);
    const int64_t placeholder_size = get_embedding_placeholder_size();
    embedding_placeholder_ =
        placeholder_size > 0
            ? torch::zeros({placeholder_size},
                           torch::dtype(dtype_).device(device_))
            : torch::Tensor();
  }
#if defined(USE_NPU)
  if (target_verify_mode_ == TargetSpecVerifyMode::EXPANDED_VERIFY) {
    CHECK_EQ(::xllm::KernelConfig::get_instance().npu_kernel_backend(), "TORCH")
        << "Qwen3.5 MTP only supports NPU Torch backend";
  }
#endif
  return true;
}

template <typename TargetInput>
int64_t MTPWorkerImpl<TargetInput>::get_embedding_placeholder_size() const {
  return mtp_hidden_state_width(impl_->context_.get_model_args());
}

template <typename TargetInput>
KVCacheShape MTPWorkerImpl<TargetInput>::draft_kv_cache_shape(
    const KVCacheShape& target_kv_cache_shape) const {
  if (options_.enable_mtp_draft_body_tp1() ||
      KVCacheConfig::get_instance().enable_vmm_kvcache() ||
      target_kv_cache_shape.shared_draft_layers() > 0) {
    return DraftModelSpecWorkerImpl<TargetInput>::draft_kv_cache_shape(
        target_kv_cache_shape);
  }
  return target_kv_cache_shape;
}

template <typename TargetInput>
EmbeddingCache::Retention MTPWorkerImpl<TargetInput>::embedding_retention()
    const {
  return full_target_replay_ ? EmbeddingCache::Retention::REPLAY
                             : EmbeddingCache::Retention::LAST_TWO;
}

template <typename TargetInput>
std::optional<int64_t>
MTPWorkerImpl<TargetInput>::verify_replay_block_table_width(
    const TargetInput& input) const {
#if defined(USE_NPU)
  const torch::Tensor& block_tables =
      input.input_params.attention.host.block_tables;
  const int64_t num_sequences = input.input_params.meta.num_sequences;
  const auto& target_options = impl_->options();
  if (!target_options.enable_graph() ||
      !target_options.enable_graph_mode_decode_no_padding() ||
      ModelConfig::is_python_model_impl(context_.get_model_impl()) ||
      target_verify_mode_ != TargetSpecVerifyMode::EXPANDED_VERIFY) {
    return std::nullopt;
  }
  const auto is_compatible = [num_sequences](const torch::Tensor& table) {
    return table.defined() && table.dim() == 2 &&
           table.size(/*dim=*/0) == num_sequences &&
           table.size(/*dim=*/1) > 0 && table.scalar_type() == torch::kInt32;
  };
  const auto& model_block_tables = input.input_params.multi_block_tables;
  const bool compatible =
      block_tables.defined()
          ? is_compatible(block_tables)
          : !model_block_tables.empty() &&
                std::ranges::all_of(model_block_tables, is_compatible);
  if (!compatible) {
    return std::nullopt;
  }
  const int64_t block_table_width =
      npu::speculative_verify_block_table_capacity(
          impl_->context_.get_model_args().max_position_embeddings(),
          logical_block_size());
  if (block_tables.defined()) {
    CHECK_LE(block_tables.size(/*dim=*/1), block_table_width)
        << "block table width exceeds the model position capacity";
  }
  if (block_table_width > kMaxSpecVerifyGraphUpdateBlockTableWidth ||
      !kernel::npu::tilelang::has_spec_verify_graph_update_specialization(
          static_cast<int64_t>(options_.num_speculative_tokens()) + 1,
          options_.block_size())) {
    return std::nullopt;
  }
  return block_table_width;
#else
  (void)input;
  return std::nullopt;
#endif
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::finalize_forward(
    ForwardOutput& output,
    ForwardInputs forward_inputs) {
  if (enable_schedule_overlap()) {
    output.retained_inputs.emplace_back(
        std::make_shared<ForwardInputs>(std::move(forward_inputs)));
    output.ready_event = compute_stream_->record_event_or_sync();
    return;
  }
  const int32_t ret = compute_stream_->synchronize();
  CHECK_EQ(ret, 0) << "failed to synchronize speculative compute stream, ret="
                   << ret;
}

template <typename TargetInput>
std::optional<ForwardOutput> MTPWorkerImpl<TargetInput>::step_empty(
    const TargetInput& input) {
  const bool extend_after_verify = pd_draft_position_offset_ != 0 &&
                                   !input.input_params.meta.is_graph_warmup;
  const bool use_prelaunched_first_draft =
      !extend_after_verify &&
      input.input_params.meta.batch_forward_type.is_decode() &&
      can_use_combined_first_draft() && pending_draft_context_matches(input);
  if (pending_draft_context_.output.has_value() &&
      !use_prelaunched_first_draft) {
    // The preceding validation may have speculatively submitted draft-0 before
    // the scheduler learned that the batch had finished.  Keep its graph/input
    // buffers alive until the queued work completes, then discard the result.
    // This is a batch-exit slow path and is never taken in steady decode.
    const int32_t ret = compute_stream_->synchronize();
    CHECK_EQ(ret, 0) << "failed to drain final MTP draft prelaunch, ret="
                     << ret;
    pending_draft_context_ = PendingDraftContext();
  }
  flush_pending_target_context();

  if (!input.input_params.meta.batch_forward_type.is_decode()) {
    ForwardInputs forward_inputs;
    forward_inputs.draft_forward_inputs.resize(/*count=*/1);
    LlmForwardInput draft_input =
        make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
    auto output = this->step_no_sync(*impl_,
                                     input,
                                     forward_inputs.target_forward_input,
                                     prepare_stream_.get());
    auto draft_output =
        this->run_draft_forward(draft_input,
                                forward_inputs.draft_forward_inputs.front(),
                                prepare_stream_.get());
    if (draft_output.has_value()) {
      append_failed_request_ids(*output,
                                std::move(draft_output->failed_request_ids));
    }
    clear_all_output_embeddings(*output);
    finalize_forward(*output, std::move(forward_inputs));
    return output;
  } else {
    const int32_t num_speculative_tokens = options_.num_speculative_tokens();
    const int32_t replay_width =
        full_target_replay_ ? num_speculative_tokens + 1 : 2;
    ForwardInputs forward_inputs;
    forward_inputs.draft_forward_inputs.resize(num_speculative_tokens);
    std::vector<ForwardOutput> draft_outputs;
    draft_outputs.reserve(num_speculative_tokens);

    const auto run_empty_draft = [&](int32_t draft_index) {
      auto draft_input = make_llm_draft_input(
          input, draft_impl_->uses_shared_static_kv_cache());
      if (draft_index == 0) {
        scale_decode_parallel_token_counts(draft_input.input_params,
                                           replay_width);
      }
      draft_outputs.emplace_back(
          this->run_draft_forward(
                  draft_input,
                  forward_inputs.draft_forward_inputs[draft_index],
                  prepare_stream_.get())
              .value());
    };

    if (use_prelaunched_first_draft) {
      draft_outputs.emplace_back(
          std::move(pending_draft_context_.output.value()));
      forward_inputs.draft_forward_inputs.front() =
          std::move(pending_draft_context_.prepared_input);
      pending_draft_context_ = PendingDraftContext();
    } else if (!extend_after_verify) {
      run_empty_draft(/*draft_index=*/0);
    }

    for (int32_t i = 1; i < num_speculative_tokens; ++i) {
      run_empty_draft(i);
    }

    TargetInput new_input = input.clone();
    scale_decode_parallel_token_counts(new_input.input_params,
                                       num_speculative_tokens + 1);
    auto output = this->step_no_sync(*impl_,
                                     new_input,
                                     forward_inputs.target_forward_input,
                                     prepare_stream_.get())
                      .value();
    if (extend_after_verify) {
      run_empty_draft(/*draft_index=*/0);
    }
    for (ForwardOutput& draft_output : draft_outputs) {
      append_failed_request_ids(output,
                                std::move(draft_output.failed_request_ids));
    }
    clear_all_output_embeddings(output);
    finalize_forward(output, std::move(forward_inputs));
    if (!extend_after_verify && can_prelaunch_next_first_draft(input)) {
      LlmForwardInput next_first_draft_input = make_llm_draft_input(
          input, draft_impl_->uses_shared_static_kv_cache());
      scale_parallel_token_counts(next_first_draft_input.input_params.parallel,
                                  replay_width);
      submit_pending_first_draft(input, std::move(next_first_draft_input));
    }
    return output;
  }
}

template <typename TargetInput>
std::optional<ForwardOutput> MTPWorkerImpl<TargetInput>::step_prefill(
    const TargetInput& input) {
  flush_pending_target_context();
  if (uses_verifier_conditioned_draft_prefix()) {
    for (const int32_t embedding_id :
         input.input_params.embedding.embedding_ids) {
      draft_prefix_contexts_.erase(embedding_id);
    }
  }

  Timer target_timer;
  ForwardInputs forward_inputs;
  forward_inputs.draft_forward_inputs.resize(/*count=*/1);

  // run the target model to get first token and hidden states
  auto output = this->step_no_sync(*impl_,
                                   input,
                                   forward_inputs.target_forward_input,
                                   prepare_stream_.get())
                    .value();
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              target_timer.elapsed_seconds());

  // MTP path that depends on hidden states.
  LlmForwardInput prefill_input;
  prepare_prefill_inputs(input, prefill_input);

  // prepare input for draft model
  auto& embeddings = output.sample_output.embeddings;
  check_draft_input_embedding(embeddings, "prefill");

  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    // Target prefill seeds the MTP decode cache. Under orthogonal CP x TP each
    // CP shard samples independently unless this token is synchronized across
    // both axes; caching divergent tokens makes the first decode input disagree
    // with the non-driver CP shard's DecodeState.
    maybe_broadcast_spec_tokens(output.sample_output.next_tokens,
                                input.sampling_params.sampling_mode());
    if (embeddings.defined()) {
      prefill_input.input_params.embedding.input_embedding = embeddings.clone();
    }
    if (output.sample_output.next_tokens.defined()) {
      prefill_input.runtime.device_tensors_ready = false;
      torch::Tensor replacement_cpu = to_cpu_contiguous(
          output.sample_output.next_tokens.flatten(), torch::kInt);
      int32_t* token_ids = prefill_input.token_ids_host.data_ptr<int32_t>();
      const size_t num_token_ids =
          static_cast<size_t>(prefill_input.token_ids_host.numel());
      Slice<int32_t> replacement_ids = tensor_slice(replacement_cpu);

      size_t replacement_idx = 0;
      for (size_t i = 0; i < num_token_ids; ++i) {
        if (token_ids[i] != -1) {
          continue;
        }
        CHECK_LT(replacement_idx, replacement_ids.size())
            << "not enough speculative replacement tokens";
        token_ids[i] = replacement_ids[replacement_idx++];
      }
      CHECK_EQ(replacement_idx, replacement_ids.size())
          << "unused speculative replacement tokens";

      prefill_input.token_ids = safe_to(prefill_input.token_ids_host,
                                        prefill_input.token_ids.options(),
                                        /*non_blocking=*/true);
      prefill_input.runtime.device_tensors_ready = true;
    }
    if (embeddings.defined() || output.sample_output.next_tokens.defined()) {
      CHECK(compute_stream_->wait_event(
          prefill_input.runtime.metadata_ready_event))
          << "failed to wait speculative metadata ready event";
      prefill_input.runtime.metadata_ready_event =
          compute_stream_->record_event_or_sync();
    }
  }
  // generate kv cache for draft model
  Timer draft_timer;
  ForwardOutput draft_output =
      this->run_draft_forward(prefill_input,
                              forward_inputs.draft_forward_inputs.front(),
                              prepare_stream_.get())
          .value();
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());

  if (input.sampling_params.num_sample_seqs() > 0) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    const auto instance_role = options_.instance_role();
    if (pd_draft_position_offset_ != 0 &&
        instance_role == InstanceRole::PREFILL) {
      clear_all_output_embeddings(output);
    } else {
      prepare_first_draft_inputs(*embedding_cache_, input, output);
    }
    if (pd_draft_position_offset_ != 0) {
      auto& draft_sample = draft_output.sample_output;
      maybe_broadcast_spec_tokens(
          draft_sample.next_tokens,
          prefill_input.sampling_params.sampling_mode());
      EagleDraftInput draft_input{
          draft_sample.next_tokens.to(/*dtype=*/torch::kInt),
          std::move(draft_sample.embeddings),
          options_.enable_probabilistic_draft() ? std::move(draft_output.logits)
                                                : torch::Tensor()};
      if (instance_role != InstanceRole::PREFILL) {
        cache_eagle_draft_input(input.input_params.embedding,
                                draft_input,
                                /*mtp_topk_state=*/nullptr);
      }
      if (instance_role.can_serve_prefill()) {
        output.sample_output.eagle_draft_input_ = std::move(draft_input);
      }
    }
  } else {
    clear_all_output_embeddings(output);
  }

  append_failed_request_ids(output, std::move(draft_output.failed_request_ids));
  finalize_forward(output, std::move(forward_inputs));

  return finalize_step_output(std::move(output));
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::prepare_prefill_inputs(
    const TargetInput& input,
    LlmForwardInput& prefill_input) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  prefill_input =
      make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
  prepare_draft_sampling(options_.enable_probabilistic_draft(),
                         prefill_input.sampling_params);
  prefill_input = prefill_input.to(device_, dtype_);
  prefill_input.runtime.metadata_ready_event.reset();
  // Draft prefill consumes target hidden states, not vision inputs.
  auto& input_params = prefill_input.input_params;
  // The Qwen draft is a pure full-attention model; without this cleanup the
  // target's recurrent slot metadata makes MTP prefill enter a stateful path
  // it has neither a validity mask nor a recurrent cache for.
  // Full-attention KPool drafts still own per-request compression tails.
  if (!draft_impl_->has_request_state_cache()) {
    input_params.clear_linear_attention_state();
  }
  auto& extra_token_ids = input_params.embedding.extra_token_ids;

  const torch::Tensor& token_ids = input.token_ids_host;
  Slice<int32_t> tokens_ids_slice = tensor_slice(token_ids);

  int32_t start_idx = 0;
  std::vector<int32_t> new_token_ids;
  new_token_ids.reserve(token_ids.numel());
  for (int32_t i = 0; i < input_params.meta.num_sequences; ++i) {
    int32_t q_len = input_params.attention.host.q_seq_lens[i];
    Slice<int32_t> tokens_ids_slice_i =
        tokens_ids_slice.slice(start_idx + 1, start_idx + q_len);
    start_idx += q_len;
    new_token_ids.insert(new_token_ids.end(),
                         tokens_ids_slice_i.begin(),
                         tokens_ids_slice_i.end());
    new_token_ids.emplace_back(extra_token_ids[i]);
  }
  prefill_input.runtime.device_tensors_ready = false;
  prefill_input.token_ids_host = make_pinned_cpu_tensor(new_token_ids);
  prefill_input.token_ids = safe_to(prefill_input.token_ids_host,
                                    prefill_input.positions.options(),
                                    /*non_blocking=*/true);
  prefill_input.runtime.device_tensors_ready = true;
  prefill_input.runtime.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::cache_eagle_draft_input(
    const ModelEmbeddingInput& embedding,
    EagleDraftInput draft_input,
    MtpTopkStatePtr mtp_topk_state) {
  auto batch = std::make_shared<EagleDraftBatch>(std::move(draft_input),
                                                 std::move(mtp_topk_state));
  const size_t batch_size = embedding.embedding_ids.size();
  for (size_t batch_index = 0; batch_index < batch_size; ++batch_index) {
    eagle_draft_inputs_.insert_or_assign(
        embedding.embedding_ids[batch_index],
        CachedEagleDraftInput{
            embedding.request_ids[batch_index], batch_index, batch});
  }
}

template <typename TargetInput>
ForwardOutput MTPWorkerImpl<TargetInput>::take_eagle_draft_output(
    const ModelEmbeddingInput& embedding,
    bool keep_logits) {
  const auto& wire = embedding.eagle_draft_input_;
  const size_t batch_size = embedding.embedding_ids.size();
  const auto& transferred_indices = embedding.eagle_draft_input_indices_;
  ForwardOutput output;
  auto& sample = output.sample_output;
  if (transferred_indices.size() == batch_size) {
    sample.next_tokens = wire.draft_token_ids_.to(
        torch::dtype(/*dtype=*/torch::kInt64).device(device_),
        /*non_blocking=*/true);
    sample.embeddings =
        safe_to(wire.draft_hidden_states_, device_, /*non_blocking=*/true);
    if (keep_logits) {
      output.logits =
          safe_to(wire.draft_logits_, device_, /*non_blocking=*/true);
    }
    return output;
  }

  std::vector<CachedEagleDraftInput> cached_inputs(batch_size);
  std::shared_ptr<const EagleDraftBatch> common_batch;
  bool same_batch = transferred_indices.empty();
  bool in_order = true;
  auto next_transferred = transferred_indices.begin();
  for (size_t batch_index = 0; batch_index < batch_size; ++batch_index) {
    if (next_transferred != transferred_indices.end() &&
        static_cast<size_t>(*next_transferred) == batch_index) {
      ++next_transferred;
      eagle_draft_inputs_.erase(embedding.embedding_ids[batch_index]);
      continue;
    }
    auto node =
        eagle_draft_inputs_.extract(embedding.embedding_ids[batch_index]);
    CHECK(!node.empty() &&
          node.mapped().request_id_ == embedding.request_ids[batch_index])
        << "Missing Eagle draft input for "
        << embedding.request_ids[batch_index];
    auto& cached = cached_inputs[batch_index] = std::move(node.mapped());
    if (!common_batch) {
      common_batch = cached.batch_;
    }
    same_batch = same_batch && cached.batch_ == common_batch;
    in_order = in_order && cached.batch_index_ == batch_index;
  }

  if (same_batch) {
    const auto& draft_input = common_batch->draft_input_;
    if (in_order && static_cast<int64_t>(batch_size) ==
                        draft_input.draft_token_ids_.size(/*dim=*/0)) {
      sample.next_tokens =
          draft_input.draft_token_ids_.to(/*dtype=*/torch::kInt64);
      sample.embeddings = draft_input.draft_hidden_states_;
      if (keep_logits) {
        output.logits = draft_input.draft_logits_;
      }
      output.mtp_topk_state = common_batch->mtp_topk_state_;
    } else {
      std::vector<int64_t> cached_indices;
      cached_indices.reserve(batch_size);
      for (const auto& cached : cached_inputs) {
        cached_indices.emplace_back(cached.batch_index_);
      }
      const auto index = async_h2d_tensor(
          cached_indices,
          torch::dtype(/*dtype=*/torch::kInt64).device(device_));
      sample.next_tokens =
          draft_input.draft_token_ids_.index_select(/*dim=*/0, index)
              .to(/*dtype=*/torch::kInt64);
      sample.embeddings =
          draft_input.draft_hidden_states_.index_select(/*dim=*/0, index);
      if (keep_logits) {
        output.logits =
            draft_input.draft_logits_.index_select(/*dim=*/0, index);
      }
      if (common_batch->mtp_topk_state_ != nullptr) {
        output.mtp_topk_state =
            common_batch->mtp_topk_state_->index_select_rows(index);
      }
    }
    return output;
  }

  const auto transferred = wire.to(device_);
  std::vector<torch::Tensor> tokens, hidden, logits;
  tokens.reserve(batch_size);
  hidden.reserve(batch_size);
  int64_t transferred_index = 0;
  for (const auto& cached : cached_inputs) {
    auto draft_input =
        cached.batch_ ? cached.batch_->draft_input_.select(cached.batch_index_)
                      : transferred.select(transferred_index++);
    tokens.emplace_back(std::move(draft_input.draft_token_ids_));
    hidden.emplace_back(std::move(draft_input.draft_hidden_states_));
    if (keep_logits) {
      logits.emplace_back(std::move(draft_input.draft_logits_));
    }
  }
  sample.next_tokens = torch::cat(tokens).to(/*dtype=*/torch::kInt64);
  sample.embeddings = torch::cat(hidden);
  if (keep_logits) {
    output.logits = torch::cat(logits);
  }
  return output;
}

template <typename TargetInput>
std::optional<ForwardOutput> MTPWorkerImpl<TargetInput>::step_decode(
    const TargetInput& raw_input) {
  TargetInput input = raw_input.clone();
  if (target_verify_mode_ != TargetSpecVerifyMode::GENERIC) {
    input.token_ids_host = clone_host_tensor(input.token_ids_host);
    input.positions_host = clone_host_tensor(input.positions_host);
    auto& host = input.input_params.attention.host;
    host.shared_full_block_table =
        clone_host_tensor(host.shared_full_block_table);
    host.shared_full_slot_mapping =
        clone_host_tensor(host.shared_full_slot_mapping);
    snapshot_host_block_table(host.block_tables);
    for (auto& table : input.input_params.multi_block_tables) {
      snapshot_host_block_table(table);
    }
  }
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  const auto& embedding_input = raw_input.input_params.embedding;
  auto& embedding = input.input_params.embedding;
  embedding.eagle_draft_input_ = {};
  embedding.eagle_draft_input_indices_.clear();
  const SamplingMode draft_sampling_mode =
      options_.enable_probabilistic_draft()
          ? input.sampling_params.sampling_mode()
          : SamplingMode::GREEDY;
  const bool keep_draft_logits = draft_sampling_mode != SamplingMode::GREEDY &&
                                 !input.sampling_params.seeds().defined();
  const bool reuse_mtp_topk_state = layer::is_mtp_dsa_topk_reuse_enabled(
      draft_impl_->context_.get_model_args());
  const bool use_eagle_draft_input = pd_draft_position_offset_ != 0 &&
                                     !input.input_params.meta.is_graph_warmup;
  const bool combined_first_draft = can_use_combined_first_draft();
  const bool use_prelaunched_first_draft = !use_eagle_draft_input &&
                                           combined_first_draft &&
                                           pending_draft_context_matches(input);
  static const PendingTargetContext empty_context;
  const PendingTargetContext& target_context =
      pending_target_context_queue_.empty()
          ? empty_context
          : pending_target_context_queue_.back();
  const bool matching_device_target_context =
      target_context.failed_rows.empty() &&
      target_context.accepted_tokens.defined() &&
      target_context.embedding_ids ==
          input.input_params.embedding.embedding_ids &&
      target_context.request_ids == input.input_params.embedding.request_ids;
  const bool use_device_target_context =
      combined_first_draft && matching_device_target_context &&
      device_target_context_ready_for_batch(input);
  // Keep these tensors alive if flush_pending_target_context clears the queue.
  const torch::Tensor accepted_tokens = target_context.accepted_tokens;
  const torch::Tensor target_hidden_states =
      target_context.target_hidden_states_;
  const torch::Tensor target_base_positions = target_context.base_positions;
  const torch::Tensor target_base_kv_seq_lens = target_context.base_kv_seq_lens;
  if (pending_draft_context_.output.has_value() &&
      !use_prelaunched_first_draft) {
    // A batch transition invalidates the speculative prelaunch.  Drain it
    // before releasing its graph/input buffers; this slow path is outside
    // steady decode and preserves cache/buffer lifetime correctness.
    const int32_t ret = compute_stream_->synchronize();
    CHECK_EQ(ret, 0) << "failed to drain stale MTP draft prelaunch, ret="
                     << ret;
    pending_draft_context_ = PendingDraftContext();
  }
  if (!use_device_target_context) {
    // Batch transitions are uncommon in steady decode.  Materialize the most
    // recent target state only for that fallback; the normal path below never
    // synchronizes the worker thread with the NPU.
    flush_pending_target_context();
    if (matching_device_target_context) {
      // The first target-context publication for a new batch establishes the
      // scheduler's corrected position/KV base. Subsequent publications can
      // derive that base fully on device without waiting for the scheduler.
      device_context_ready_embedding_ids_ =
          input.input_params.embedding.embedding_ids;
      device_context_ready_request_ids_ =
          input.input_params.embedding.request_ids;
    } else if (!device_target_context_ready_for_batch(input)) {
      device_context_ready_embedding_ids_.clear();
      device_context_ready_request_ids_.clear();
    }
  }
  std::vector<ForwardOutput> draft_outputs;
  LlmForwardInput current_draft_input, next_step_input;
  TargetInput validate_input;
  ForwardInputs forward_inputs;
  forward_inputs.draft_forward_inputs.resize(num_speculative_tokens);
  // Records before the validate tail so its phases stay out of this window.
  Timer draft_timer;

  const bool prepare_first_draft =
      !use_eagle_draft_input && !use_prelaunched_first_draft;
  if (!use_device_target_context) {
    const auto last_states = embedding_cache_->read_decode_states(
        embedding_input.embedding_ids, embedding_input.request_ids);
    if (!use_eagle_draft_input && !input.input_params.meta.is_graph_warmup) {
      check_mtp_decode_states(last_states,
                              embedding_input.request_ids,
                              input.token_ids_host,
                              enable_schedule_overlap());
    }
    update_decode_step_input(input, last_states);
    if (prepare_first_draft) {
      if (uses_verifier_conditioned_draft_prefix()) {
        prepare_draft_prefix(input, last_states, current_draft_input);
      } else {
        prepare_draft_extend_inputs(input, last_states, current_draft_input);
      }
    }
  }

  if (prepare_first_draft && use_device_target_context) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();

    if (uses_verifier_conditioned_draft_prefix()) {
      prepare_draft_prefix(input, {}, current_draft_input);
    } else {
      prepare_first_draft_template(input,
                                   current_draft_input,
                                   /*wait_for_compute_stream=*/true);
      CHECK(compute_stream_->wait_event(
          current_draft_input.runtime.metadata_ready_event))
          << "failed to wait speculative metadata ready event";
      current_draft_input.runtime.metadata_ready_event.reset();

      mtp_async::prepare_next_draft_from_accepted_state(
          current_draft_input,
          input,
          accepted_tokens,
          target_hidden_states,
          embedding_placeholder_,
          target_base_positions,
          target_base_kv_seq_lens,
          /*rebuild_expanded_decode_metadata=*/true,
          logical_block_size(),
          pd_draft_position_offset_);
    }
  }

  const auto materialize_pending_target_host_state = [&]() {
    flush_pending_target_context();
    std::vector<EmbeddingCache::DecodeState> resolved_states =
        embedding_cache_->read_decode_states(
            input.input_params.embedding.embedding_ids,
            input.input_params.embedding.request_ids);
    // The scheduler input contains the conservative overlap placeholder.
    // Force cache correction before comparing it with the accepted target.
    input.token_ids_host = torch::full_like(input.token_ids_host, -1);
    update_decode_step_input(input, resolved_states);
    check_mtp_decode_states(resolved_states,
                            input.input_params.embedding.request_ids,
                            input.token_ids_host,
                            /*allow_overlap_fake_token=*/false);
  };

  draft_outputs.reserve(num_speculative_tokens);
  MtpTopkStatePtr mtp_topk_state;
  for (int32_t draft_idx = 0; draft_idx < num_speculative_tokens; ++draft_idx) {
    const bool is_final_draft = draft_idx == num_speculative_tokens - 1;
    if (is_final_draft) {
      prepare_static_mtp_graph_tasks_before_final_draft(input);
    }
    if (reuse_mtp_topk_state) {
      current_draft_input.input_params.mtp_topk_state = mtp_topk_state;
    }
    std::optional<ForwardOutput> draft_output_opt;
    const bool first_draft = draft_idx == 0;
    const bool use_cached_draft = first_draft && use_eagle_draft_input;
    if (use_cached_draft) {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      draft_output_opt =
          take_eagle_draft_output(embedding_input, keep_draft_logits);
    } else if (first_draft && use_prelaunched_first_draft) {
      draft_output_opt = std::move(pending_draft_context_.output);
      forward_inputs.draft_forward_inputs[draft_idx] =
          std::move(pending_draft_context_.prepared_input);
      pending_draft_context_ = PendingDraftContext();
    } else {
      draft_output_opt = this->run_draft_forward(
          current_draft_input, forward_inputs.draft_forward_inputs[draft_idx]);
    }

    CHECK(draft_output_opt.has_value())
        << "draft output is empty in speculative step";

    if (first_draft &&
        (use_device_target_context || use_prelaunched_first_draft)) {
      // The next draft forward is already queued behind target validation.
      // It can start immediately when rejection sampling finishes while the
      // worker materializes the accepted state for later draft/target metadata
      // on CPU.  This synchronization is therefore outside the NPU critical
      // path rather than sitting between target and draft launches.
      materialize_pending_target_host_state();
    }

    // Overlap next-step input preparation with async draft forward.
    if (is_final_draft) {
      prepare_validate_inputs(metadata_template, validate_input);
    } else {
      prepare_draft_inputs(input, next_step_input, draft_idx + 1);
    }

    ForwardOutput& draft_output =
        draft_outputs.emplace_back(std::move(*draft_output_opt));
    SampleOutput& draft_sample = draft_output.sample_output;
    {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      if (reuse_mtp_topk_state) {
        const auto& state = draft_output.mtp_topk_state;
        const auto& draft_sampling_params =
            forward_inputs.draft_forward_inputs[draft_idx].sampling_params;
        const int64_t num_seqs =
            state == nullptr ? 0 : draft_sampling_params.num_sample_seqs();
        if (num_seqs != 0 && state->num_rows() != num_seqs) {
          const auto& selected_indices = draft_sampling_params.logits_indices();
          const auto index =
              selected_indices
                  .to(torch::dtype(torch::kLong).device(state->device()))
                  .contiguous();
          mtp_topk_state = state->index_select_rows(index);
        } else {
          mtp_topk_state = state;
        }
      }
      if (!keep_draft_logits) {
        draft_output.logits.reset();
      }
      if (!use_cached_draft) {
        maybe_broadcast_spec_tokens(draft_sample.next_tokens,
                                    draft_sampling_mode);
      }
      this->draft_vocab_.draft_id_to_target_id(draft_sample.next_tokens,
                                               &draft_output.logits);
    }
    if (is_final_draft) {
      continue;
    }

    current_draft_input = std::move(next_step_input);
    const auto draft_token_ids = draft_sample.next_tokens.flatten();
    CHECK_EQ(draft_token_ids.numel(),
             current_draft_input.input_params.meta.num_sequences)
        << "draft token count must match num_sequences";
    {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      current_draft_input.token_ids_host = torch::Tensor();
      current_draft_input.token_ids =
          draft_token_ids.to(current_draft_input.token_ids.options(),
                             /*non_blocking=*/true);
      current_draft_input.runtime.device_tensors_ready = true;
    }
    current_draft_input.input_params.embedding.input_embedding =
        draft_sample.embeddings;
  }
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());
  return run_validate(
      input, draft_outputs, validate_input, std::move(forward_inputs));
}

template <typename TargetInput>
std::optional<ForwardOutput> MTPWorkerImpl<TargetInput>::run_validate(
    const TargetInput& input,
    std::vector<ForwardOutput>& draft_outputs,
    TargetInput& validate_input,
    ForwardInputs forward_inputs) {
  Timer target_timer;
  const int64_t num_val_tokens =
      static_cast<int64_t>(options_.num_speculative_tokens()) + 1;

  std::vector<torch::Tensor> draft_token_steps;
  draft_token_steps.reserve(draft_outputs.size());
  std::vector<torch::Tensor> draft_logits_by_step;
  torch::Tensor draft_token_ids;
  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    CHECK(compute_stream_->wait_event(
        validate_input.runtime.metadata_ready_event))
        << "failed to wait speculative metadata ready event";
    validate_input.runtime.metadata_ready_event.reset();

    for (const ForwardOutput& draft_output : draft_outputs) {
      draft_token_steps.push_back(
          draft_output.sample_output.next_tokens.flatten());
    }

#if defined(USE_NPU)
    const bool use_fused_verify_token_update =
        validate_input.input_params.graph.input_tokens_override.defined() &&
        kernel::npu::tilelang::has_spec_verify_token_update_specialization(
            num_val_tokens);
#else
    constexpr bool use_fused_verify_token_update = false;
#endif
    const bool has_json = !input.json_object_states.empty();
    draft_token_ids = !use_fused_verify_token_update || has_json
                          ? torch::stack(draft_token_steps, /*dim=*/1)
                          : torch::Tensor();
    if (has_json) {
      validate_input.sampling_params.filter_bitmask() =
          build_json_object_filter_bitmask(
              detail::replay_draft_states(input.json_object_states,
                                          draft_token_ids),
              device_);
    }

    if (use_fused_verify_token_update) {
#if defined(USE_NPU)
      if (!graph_token_ids_.defined()) {
        const int64_t capacity = std::max<int64_t>(
            /*a=*/8,
            static_cast<int64_t>(options_.max_seqs_per_batch()) *
                num_val_tokens);
        graph_token_ids_ =
            torch::empty({capacity}, validate_input.token_ids.options());
      }
      kernel::npu::tilelang::spec_verify_token_update(
          validate_input.token_ids, draft_token_steps, graph_token_ids_);
      validate_input.token_ids = graph_token_ids_.narrow(
          /*dim=*/0, /*start=*/0, validate_input.token_ids.numel());
      validate_input.input_params.graph.input_tokens_override =
          validate_input.token_ids;
#endif
    } else {
      this->prepare_verify_token_ids(validate_input, draft_token_ids);
    }

    if (draft_outputs.front().logits.defined()) {
      draft_logits_by_step.reserve(draft_outputs.size());
      for (const ForwardOutput& draft_output : draft_outputs) {
        draft_logits_by_step.emplace_back(draft_output.logits);
      }
    }
  }
  auto target_output = this->run_target_forward(
      validate_input, forward_inputs.target_forward_input);
  const auto& target_hidden_states = target_output.sample_output.embeddings;
  for (ForwardOutput& draft_output : draft_outputs) {
    append_failed_request_ids(target_output,
                              std::move(draft_output.failed_request_ids));
  }
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              target_timer.elapsed_seconds());

  const int32_t batch_size = input.input_params.meta.num_sequences;

  const bool extend_after_verify = pd_draft_position_offset_ != 0 &&
                                   !input.input_params.meta.is_graph_warmup;
  const bool prelaunch_next_first_draft = can_prelaunch_next_first_draft(input);
  LlmForwardInput next_first_draft_input;
  if (prelaunch_next_first_draft) {
    // This input is independent of the accepted token.  Prepare it on the
    // auxiliary stream while target verification is still executing; the
    // compute stream consumes it through a device-side event after rejection
    // sampling, with no host synchronization.
    prepare_first_draft_template(input,
                                 next_first_draft_input,
                                 /*wait_for_compute_stream=*/false);
    next_first_draft_input.skip_sampling_for_logits_only = false;
  }

  // verify the proposals with target and update the batch
  SampleOutput val_output;
  {
    AUTO_COUNTER(speculative_execution_latency_seconds_validation);
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    // Lift the JSON grammar masks (installed at full validate width) onto
    // the request params: the mask is the one per-token verify field (see
    // the verify transforms in rejection_sample), because its
    // per-sequence grammar state advances with each speculative token.
    SamplingParameters verify_params = input.sampling_params;
    if (verify_params.min_token_positions().defined()) {
      // Overlap can leave the scheduler's generated count behind accepted
      // tokens. Use the corrected target positions; rejection sampling applies
      // the candidate and bonus offsets within each verify row.
      // KV lengths count text and visual tokens uniformly. mRoPE coordinates
      // can have three axes and a prompt-dependent offset, so they cannot
      // determine how many output tokens have already been committed.
      torch::Tensor first_positions;
      if constexpr (std::is_same_v<TargetInput, VlmForwardInput>) {
        const torch::Tensor& lengths =
            validate_input.input_params.attention.device.kv_seq_lens;
        if (lengths.numel() == batch_size) {
          first_positions = lengths - num_val_tokens;
        } else {
          first_positions = lengths.view({batch_size, num_val_tokens})
                                .select(/*dim=*/1, /*index=*/0) -
                            1;
        }
      } else {
        first_positions =
            validate_input.positions.view({batch_size, num_val_tokens})
                .select(/*dim=*/1, /*index=*/0);
      }
      verify_params.min_tokens_remaining() =
          verify_params.min_token_positions() - first_positions;
    }
    if (validate_input.sampling_params.filter_bitmask().defined()) {
      verify_params.filter_bitmask() =
          validate_input.sampling_params.filter_bitmask();
    }
    if (!draft_token_ids.defined()) {
      draft_token_ids = torch::stack(draft_token_steps, /*dim=*/1);
    }
    const auto draft_logits =
        draft_logits_by_step.empty()
            ? torch::Tensor()
            : torch::stack(draft_logits_by_step, /*dim=*/1);
    val_output = xllm::rejection_sample(
        verify_params, draft_token_ids, draft_logits, target_output.logits);
  }

  const torch::Tensor& validate_positions = validate_input.positions;
  const torch::Tensor& validate_kv_seq_lens =
      validate_input.input_params.attention.device.kv_seq_lens;
  torch::Tensor accepted_tokens_host =
      acquire_accepted_tokens_host_buffer(val_output.next_tokens);
  torch::Tensor base_positions;
  torch::Tensor base_kv_seq_lens;
  StreamEventPtr target_context_ready_event;
  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();

    maybe_broadcast_spec_tokens(val_output.next_tokens,
                                input.sampling_params.sampling_mode());

    base_positions = validate_positions.view({batch_size, num_val_tokens})
                         .select(/*dim=*/1, /*index=*/0)
                         .contiguous();
    base_kv_seq_lens = mtp_async::extract_target_base_kv_seq_lens(
        validate_kv_seq_lens,
        batch_size,
        num_val_tokens,
        target_verify_mode_ != TargetSpecVerifyMode::GENERIC);

    if (uses_verifier_conditioned_draft_prefix()) {
      retain_draft_prefix(input,
                          val_output.next_tokens,
                          target_hidden_states,
                          base_positions,
                          base_kv_seq_lens);
    }

    accepted_tokens_host.copy_(val_output.next_tokens,
                               /*non_blocking=*/true);
    // The event covers consensus, base-state derivation, and the D2H copy.
    target_context_ready_event = compute_stream_->record_event();
  }
  if (target_context_ready_event == nullptr) {
    const int32_t ret = compute_stream_->synchronize();
    CHECK_EQ(ret, 0) << "failed to synchronize MTP target context, ret=" << ret;
  }
  std::vector<size_t> failed_sequence_rows;
  if (!input.json_object_states.empty()) {
    CHECK_EQ(input.sample_sequence_ids.size(), input.json_object_states.size())
        << "MTP JSON sequence ids must match grammar state rows";
    CHECK_EQ(input.input_params.embedding.embedding_ids.size(),
             input.json_object_states.size())
        << "MTP JSON embedding ids must match grammar state rows";
    CHECK(target_context_ready_event == nullptr ||
          target_context_ready_event->synchronize())
        << "failed to wait for accepted MTP tokens before JSON replay";

    const auto mismatches = detail::find_json_token_mismatches(
        input.json_object_states, accepted_tokens_host);
    std::unordered_set<std::string> failed_sequence_ids;
    failed_sequence_ids.reserve(input.json_object_errors.size() +
                                target_output.json_object_errors.size() +
                                mismatches.size());
    for (const JsonObjectOutputError& error : input.json_object_errors) {
      CHECK(!error.sample_sequence_id.empty())
          << "MTP JSON input error requires a sampled sequence id";
      failed_sequence_ids.emplace(error.sample_sequence_id);
    }
    for (const JsonObjectOutputError& error :
         target_output.json_object_errors) {
      CHECK(!error.sample_sequence_id.empty())
          << "MTP JSON output error requires a sampled sequence id";
      failed_sequence_ids.emplace(error.sample_sequence_id);
    }
    for (const JsonTokenMismatch& mismatch : mismatches) {
      const std::string& sample_sequence_id =
          input.sample_sequence_ids[mismatch.sequence_index];
      CHECK(!sample_sequence_id.empty())
          << "MTP JSON mismatch requires a sampled sequence id";
      LOG(ERROR) << "MTP JSON accepted output replay mismatch: sequence_id="
                 << sample_sequence_id
                 << ", token_offset=" << mismatch.token_offset
                 << ", token_id=" << mismatch.token_id
                 << ", committed_tokens=" << mismatch.committed_tokens
                 << ", state_fingerprint=" << mismatch.state_fingerprint;
      if (failed_sequence_ids.emplace(sample_sequence_id).second) {
        target_output.json_object_errors.push_back(
            {sample_sequence_id,
             "accepted MTP output violates json_object grammar, token_id=" +
                 std::to_string(mismatch.token_id)});
      }
    }
    failed_sequence_rows.reserve(failed_sequence_ids.size());
    for (size_t sequence_index = 0;
         sequence_index < input.sample_sequence_ids.size();
         ++sequence_index) {
      if (failed_sequence_ids.contains(
              input.sample_sequence_ids[sequence_index])) {
        failed_sequence_rows.emplace_back(sequence_index);
      }
    }
    CHECK_EQ(failed_sequence_rows.size(), failed_sequence_ids.size())
        << "MTP JSON errors must reference sampled rows in the current batch";
  }
  const auto& embedding = input.input_params.embedding;
  const bool has_failed_sequence_rows = !failed_sequence_rows.empty();
  if (uses_verifier_conditioned_draft_prefix() && !extend_after_verify) {
    for (const size_t row : failed_sequence_rows) {
      draft_prefix_contexts_.erase(embedding.embedding_ids[row]);
    }
  }
  // Overlap mode hands the verify tokens back still on device (the device copy
  // feeds the next step's input update); expose the staged host snapshot so
  // metrics and serialization reuse it instead of issuing a second D2H.
  if (enable_schedule_overlap()) {
    target_output.next_tokens_host = accepted_tokens_host;
  }
  PendingTargetContext context{
      .generation = next_pending_target_generation_++,
      .embedding_ids = input.input_params.embedding.embedding_ids,
      .request_ids = input.input_params.embedding.request_ids,
      .accepted_tokens = val_output.next_tokens,
      .accepted_tokens_host = accepted_tokens_host,
      .target_hidden_states_ = target_hidden_states,
      .base_positions = base_positions,
      .base_kv_seq_lens = base_kv_seq_lens,
      .failed_rows = extend_after_verify ? std::vector<size_t>{}
                                         : std::move(failed_sequence_rows),
      .ready_event = target_context_ready_event,
  };
  if (pending_target_context_queue_.size() >= kMaxPendingTargetContexts) {
    flush_pending_target_context(/*keep_latest=*/kMaxPendingTargetContexts - 1);
  }
  pending_target_context_queue_.emplace_back(std::move(context));
  if (prelaunch_next_first_draft &&
      (extend_after_verify || !has_failed_sequence_rows)) {
    // Submit the next iteration's first draft before returning to the
    // scheduler.  This is the actual asynchronous boundary: scheduler/host
    // accepted-state work can no longer sit between target validation and the
    // next draft launch.
    CHECK(target_hidden_states.defined());

    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    CHECK(compute_stream_->wait_event(
        next_first_draft_input.runtime.metadata_ready_event))
        << "failed to wait speculative metadata ready event";
    next_first_draft_input.runtime.metadata_ready_event.reset();

    // Each layer writes repair KV before attending the current row.
    mtp_async::prepare_next_draft_from_accepted_state(
        next_first_draft_input,
        input,
        val_output.next_tokens,
        target_hidden_states,
        embedding_placeholder_,
        base_positions,
        base_kv_seq_lens,
        /*rebuild_expanded_decode_metadata=*/false,
        logical_block_size(),
        pd_draft_position_offset_);

    if (!extend_after_verify) {
      submit_pending_first_draft(input, std::move(next_first_draft_input));
    }
  }

  if (extend_after_verify) {
    Timer draft_timer;
    if (!prelaunch_next_first_draft) {
      if (uses_verifier_conditioned_draft_prefix()) {
        prepare_draft_prefix(input, {}, next_first_draft_input);
      } else {
        flush_pending_target_context(/*keep_latest=*/1);
        write_target_context(pending_target_context_queue_.back());
        const auto states = embedding_cache_->read_decode_states(
            embedding.embedding_ids, embedding.request_ids);
        auto extend_source = input.clone();
        auto& host = extend_source.input_params.attention.host;
        extend_source.positions_host = clone_host_tensor(input.positions_host);
        const int32_t num_axes =
            extend_source.positions_host.dim() == 2
                ? extend_source.positions_host.size(/*dim=*/0)
                : 1;
        auto* positions =
            extend_source.positions_host.template data_ptr<int32_t>();
        std::vector<int32_t> tokens;
        tokens.reserve(batch_size);
        for (int32_t batch_index = 0; batch_index < batch_size; ++batch_index) {
          const auto& state = states[batch_index];
          const int32_t accepted_len = state.position_offset + 1;
          tokens.emplace_back(state.token_id);
          host.kv_seq_lens[batch_index] += accepted_len;
          for (int32_t axis = 0; axis < num_axes; ++axis) {
            positions[axis * batch_size + batch_index] += accepted_len;
          }
        }
        extend_source.token_ids_host = make_pinned_cpu_tensor(tokens);
        prepare_draft_extend_inputs(
            extend_source, states, next_first_draft_input);
      }
    }
    auto draft_output_opt = this->run_draft_forward(
        next_first_draft_input, forward_inputs.draft_forward_inputs.front());
    auto& draft_output = draft_output_opt.value();
    auto& sample = draft_output.sample_output;
    {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      maybe_broadcast_spec_tokens(
          sample.next_tokens,
          next_first_draft_input.sampling_params.sampling_mode());
      auto mtp_topk_state = std::move(draft_output.mtp_topk_state);
      if (mtp_topk_state != nullptr &&
          mtp_topk_state->num_rows() != batch_size) {
        const auto& indices = forward_inputs.draft_forward_inputs.front()
                                  .sampling_params.logits_indices();
        mtp_topk_state = mtp_topk_state->index_select_rows(
            indices
                .to(torch::dtype(/*dtype=*/torch::kLong)
                        .device(mtp_topk_state->device()))
                .contiguous());
      }
      cache_eagle_draft_input(embedding,
                              {std::move(sample.next_tokens),
                               std::move(sample.embeddings),
                               options_.enable_probabilistic_draft()
                                   ? std::move(draft_output.logits)
                                   : torch::Tensor()},
                              std::move(mtp_topk_state));
      for (const size_t batch_index : failed_sequence_rows) {
        const auto id = embedding.embedding_ids[batch_index];
        eagle_draft_inputs_.erase(id);
        draft_prefix_contexts_.erase(id);
      }
    }
    if (has_failed_sequence_rows) {
      auto& pending = pending_target_context_queue_.back();
      pending.failed_rows = std::move(failed_sequence_rows);
      pending.host_context_written_ = false;
    }
    append_failed_request_ids(target_output,
                              std::move(draft_output.failed_request_ids));
    COUNTER_ADD(speculative_execution_latency_seconds_draft,
                draft_timer.elapsed_seconds());
  }
  if (enable_schedule_overlap()) {
    target_output.ready_event = target_context_ready_event;
    if (extend_after_verify) {
      target_output.inputs_consumed_event_ =
          compute_stream_->record_event_or_sync();
    }
    target_output.retained_inputs.emplace_back(
        std::make_shared<ForwardInputs>(std::move(forward_inputs)));
  } else {
    if (extend_after_verify) {
      finalize_forward(target_output, std::move(forward_inputs));
    }
    flush_pending_target_context();
    target_output.ready_event.reset();
    val_output.next_tokens = std::move(accepted_tokens_host);
  }

  return finalize_step_output(std::move(target_output),
                              std::move(val_output),
                              input.json_object_states);
}

template <typename TargetInput>
torch::Tensor MTPWorkerImpl<TargetInput>::acquire_accepted_tokens_host_buffer(
    const torch::Tensor& accepted_tokens) {
  const int64_t required_capacity = accepted_tokens.numel();
  CHECK_GT(required_capacity, 0) << "accepted tokens must not be empty";
  const torch::ScalarType dtype = accepted_tokens.scalar_type();
  if (enable_schedule_overlap()) {
    auto& pool = accepted_tokens_host_pool_;
    // Retained views keep storage leased through compute and serialization.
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
    } else if (pool.size() < kMaxPendingTargetContexts + 2) {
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

template <typename TargetInput>
bool MTPWorkerImpl<TargetInput>::device_target_context_ready_for_batch(
    const TargetInput& input) const {
  return device_context_ready_embedding_ids_ ==
             input.input_params.embedding.embedding_ids &&
         device_context_ready_request_ids_ ==
             input.input_params.embedding.request_ids;
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::write_target_context(
    PendingTargetContext& pending) {
  if (pending.host_context_written_) {
    return;
  }
  CHECK(pending.ready_event == nullptr || pending.ready_event->synchronize())
      << "failed to wait for pending MTP target context generation "
      << pending.generation;
  embedding_cache_->write_target_context(pending.embedding_ids,
                                         pending.request_ids,
                                         pending.accepted_tokens_host,
                                         pending.target_hidden_states_,
                                         pending.failed_rows);
  pending.host_context_written_ = true;
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::flush_pending_target_context(
    size_t keep_latest) {
  while (pending_target_context_queue_.size() > keep_latest) {
    write_target_context(pending_target_context_queue_.front());
    pending_target_context_queue_.pop_front();
  }
}

template <typename TargetInput>
bool MTPWorkerImpl<TargetInput>::uses_verifier_conditioned_draft_prefix()
    const {
#if defined(USE_NPU)
  return draft_prefix_policy_ ==
             mtp_async::DraftPrefixPolicy::VERIFIER_CONDITIONED_FIRST_PASS &&
         ModelConfig::is_python_model_impl(context_.get_model_impl()) &&
         KernelConfig::get_instance().npu_kernel_backend() == "TORCH" &&
         parallel_args_.dp_size() == 1 && parallel_args_.cp_size() == 1 &&
         parallel_args_.kv_split_size_effective() == 1 &&
         options_.num_speculative_tokens() >= 1 &&
         options_.num_speculative_tokens() <= 16;
#else
  return false;
#endif
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::retain_draft_prefix(
    const TargetInput& input,
    const torch::Tensor& accepted_tokens,
    const torch::Tensor& target_hidden_states,
    const torch::Tensor& base_positions,
    const torch::Tensor& base_kv_seq_lens) {
  const auto& embedding = input.input_params.embedding;
  const int64_t batch_size = embedding.embedding_ids.size();
  const int64_t width = accepted_tokens.size(/*dim=*/1);
  CHECK_EQ(embedding.request_ids.size(), embedding.embedding_ids.size());
  CHECK_EQ(accepted_tokens.size(/*dim=*/0), batch_size);
  const torch::Tensor& block_tables =
      input.input_params.attention.host.block_tables;
  CHECK_EQ(block_tables.dim(), 2);
  const int64_t kv_capacity = block_tables.size(1) * logical_block_size();
  // Snapshot before any following body can reuse the verifier output pool.
  // Views of these owned copies survive both Host materialization and reorder.
  const torch::Tensor tokens = accepted_tokens.clone();
  const torch::Tensor hidden = target_hidden_states.clone();
  const torch::Tensor positions = base_positions.clone();
  const torch::Tensor kv_lengths = base_kv_seq_lens.clone();
  for (int64_t row = 0; row < batch_size; ++row) {
    DraftPrefixContext context;
    context.request_id = embedding.request_ids[row];
    context.tokens = tokens.select(/*dim=*/0, row);
    context.hidden = hidden.select(/*dim=*/0, row);
    context.base_position = positions.select(/*dim=*/0, row);
    context.base_kv_seq_len = kv_lengths.select(/*dim=*/0, row);
    // input was materialized before building this verifier. Preserve its
    // complete S-row bound rather than deriving capacity from next turn's
    // possibly unmaterialized scheduler placeholder or accepted-token count.
    const int64_t host_base_kv =
        static_cast<int64_t>(input.input_params.attention.host
                                 .kv_seq_lens[static_cast<size_t>(row)]);
    CHECK_GT(host_base_kv, 0);
    const int64_t host_upper = host_base_kv + width - 1;
    CHECK_LE(host_upper, kv_capacity)
        << "Verifier prefix exceeds the reserved KV capacity";
    CHECK_LE(host_upper, std::numeric_limits<int32_t>::max());
    context.host_kv_upper_bound = static_cast<int32_t>(host_upper);
    draft_prefix_contexts_.insert_or_assign(embedding.embedding_ids[row],
                                            std::move(context));
  }
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::prepare_draft_prefix(
    const TargetInput& input,
    const std::vector<EmbeddingCache::DecodeState>& bootstrap_states,
    LlmForwardInput& draft_input) {
  const auto& embedding = input.input_params.embedding;
  const int32_t batch_size = input.input_params.meta.num_sequences;
  const int32_t width = options_.num_speculative_tokens() + 1;
  CHECK_EQ(embedding.embedding_ids.size(), static_cast<size_t>(batch_size));
  CHECK_EQ(embedding.request_ids.size(), static_cast<size_t>(batch_size));
  CHECK(input.input_params.multi_block_tables.empty());
  {
    c10::StreamGuard guard = prepare_stream_->set_stream_guard();
    draft_input =
        make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
    prepare_draft_sampling(options_.enable_probabilistic_draft(),
                           draft_input.sampling_params);
    draft_input.runtime.metadata_ready_event.reset();
    draft_input.runtime.device_tensors_ready = false;
    auto& params = draft_input.input_params;
    params.clear_linear_attention_state();
    params.mtp_topk_state.reset();
    layer::ExpandedDecodeMetadataBuilder::reset_expanded_decode_metadata(
        ModelParamsView(params));
    const DecodeBatchContext batch_context = make_decode_batch_context(input);
    const int32_t block_size = logical_block_size();
    const int64_t kv_capacity = std::min<int64_t>(
        static_cast<int64_t>(batch_context.block_table_stride) * block_size,
        std::numeric_limits<int32_t>::max());
    DecodeBuildBuffers buffers;
    const int32_t token_count = batch_size * width;
    prepare_decode_buffers(buffers,
                           batch_context,
                           static_cast<size_t>(token_count),
                           /*emit_kv_len=*/true,
                           /*emit_block_tables=*/true);
    for (int32_t seq_id = 0; seq_id < batch_size; ++seq_id) {
      const int64_t raw_kv_seq_len =
          input.input_params.attention.host.kv_seq_lens[seq_id];
      CHECK_GT(raw_kv_seq_len, 0);
      int64_t cached_upper = 0;
      const auto found =
          draft_prefix_contexts_.find(embedding.embedding_ids[seq_id]);
      if (found != draft_prefix_contexts_.end() &&
          found->second.request_id == embedding.request_ids[seq_id]) {
        cached_upper = found->second.host_kv_upper_bound;
      }
      CHECK_LE(std::max(raw_kv_seq_len + width - 1, cached_upper), kv_capacity)
          << "Verifier-conditioned draft prefix exceeds the reserved KV "
             "capacity";
      for (int32_t row = 0; row < width; ++row) {
        const int64_t host_upper = std::max(raw_kv_seq_len + row, cached_upper);
        DecodeTokenInput token_input;
        token_input.req_id = seq_id;
        token_input.position_offset = row;
        token_input.kv_len_offset =
            static_cast<int32_t>(host_upper - raw_kv_seq_len);
        append_decode_token(batch_context, token_input, block_size, buffers);
      }
    }
    build_decode_input(draft_input, buffers, device_);
    scale_parallel_token_counts(params.parallel, width);
    draft_input.runtime.metadata_ready_event =
        prepare_stream_->record_event_or_sync();
  }

  c10::StreamGuard guard = compute_stream_->set_stream_guard();
  CHECK(compute_stream_->wait_event(draft_input.runtime.metadata_ready_event))
      << "failed to wait speculative metadata ready event";
  draft_input.runtime.metadata_ready_event.reset();
  std::vector<torch::Tensor> tokens, hidden, positions, kv_lengths;
  tokens.reserve(batch_size);
  hidden.reserve(batch_size);
  positions.reserve(batch_size);
  kv_lengths.reserve(batch_size);
  const auto host_tokens = tensor_slice(input.token_ids_host);
  const auto host_positions = tensor_slice(input.positions_host);
  const auto token_options = input.token_ids.options();
  const auto& placeholder = embedding_placeholder_;
  for (int32_t row = 0; row < batch_size; ++row) {
    const auto found =
        draft_prefix_contexts_.find(embedding.embedding_ids[row]);
    if (found != draft_prefix_contexts_.end() &&
        found->second.request_id == embedding.request_ids[row]) {
      const auto& context = found->second;
      tokens.emplace_back(context.tokens);
      hidden.emplace_back(context.hidden);
      positions.emplace_back(context.base_position);
      kv_lengths.emplace_back(context.base_kv_seq_len);
      continue;
    }
    CHECK_EQ(bootstrap_states.size(), static_cast<size_t>(batch_size))
        << "Verifier-conditioned draft prefix is missing verifier context";
    const auto& state = bootstrap_states[row];
    CHECK(input.input_params.meta.is_graph_warmup || host_positions[row] > 0)
        << "Draft prefix bootstrap requires the preceding target position";
    auto row_tokens = torch::full({width}, -1, token_options);
    row_tokens.select(/*dim=*/0, /*index=*/0)
        .fill_(std::max(host_tokens[row], 0));
    const torch::Tensor source_hidden =
        state.embedding.defined() ? state.embedding : placeholder;
    auto row_hidden = torch::zeros({width, source_hidden.numel()},
                                   source_hidden.options().device(device_));
    row_hidden.select(/*dim=*/0, /*index=*/0)
        .copy_(source_hidden.reshape({-1}), /*non_blocking=*/true);
    tokens.emplace_back(std::move(row_tokens));
    hidden.emplace_back(std::move(row_hidden));
    positions.emplace_back(torch::full(
        {}, std::max(host_positions[row] - 1, 0), input.positions.options()));
    kv_lengths.emplace_back(
        torch::full({},
                    std::max(input.input_params.attention.host
                                     .kv_seq_lens[static_cast<size_t>(row)] -
                                 1,
                             1),
                    input.positions.options()));
  }
  mtp_async::prepare_draft_prefix_from_target(draft_input,
                                              torch::stack(tokens),
                                              torch::stack(hidden),
                                              torch::stack(positions),
                                              torch::stack(kv_lengths),
                                              logical_block_size());
  draft_input.runtime.metadata_ready_event =
      compute_stream_->record_event_or_sync();
}

template <typename TargetInput>
bool MTPWorkerImpl<TargetInput>::can_use_combined_first_draft() const {
#if defined(USE_NPU)
  if (!enable_schedule_overlap() ||
      draft_impl_->get_status() == WorkerImpl::Status::UNINITIALIZED) {
    return false;
  }

  const std::string& npu_backend =
      ::xllm::KernelConfig::get_instance().npu_kernel_backend();
  return device_.unwrap().is_privateuseone() &&
         mtp_async::supports_combined_draft_configuration(
             combined_draft_execution_path_,
             npu_backend,
             parallel_args_.dp_size());
#else
  return false;
#endif
}

template <typename TargetInput>
bool MTPWorkerImpl<TargetInput>::can_prelaunch_next_first_draft(
    const TargetInput& input) const {
  if (uses_verifier_conditioned_draft_prefix()) {
    // A verifier-conditioned prefix is the next admitted draft-0 forward,
    // including its LM head and current sampling controls. Do not submit the
    // old two-row repair ahead of that admission or sample it twice.
    return false;
  }
  if (!can_use_combined_first_draft()) {
    return false;
  }
  // Prelaunch runs inside collectives, so every DP rank must agree. Missing
  // or malformed global JSON presence fails closed for DP > 1.
  const int32_t dp_size = parallel_args_.dp_size();
  if (dp_size == 1) {
    if (!input.json_object_states.empty() ||
        !input.json_object_state_snapshots.empty()) {
      return false;
    }
  } else {
    const auto& global_presence =
        input.input_params.parallel.dp_global_json_object_active;
    if (dp_size <= 0 ||
        global_presence.size() != static_cast<size_t>(dp_size) ||
        !std::all_of(global_presence.begin(),
                     global_presence.end(),
                     [](int32_t active) { return active == 0; })) {
      return false;
    }
  }
  return device_target_context_ready_for_batch(input);
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::prepare_first_draft_template(
    const TargetInput& input,
    LlmForwardInput& combined_input,
    bool wait_for_compute_stream) {
  TargetInput metadata_template = input.clone();
  metadata_template.token_ids_host =
      clone_host_tensor(metadata_template.token_ids_host);
  metadata_template.positions_host =
      clone_host_tensor(metadata_template.positions_host);
  const int32_t next_draft_token_advance =
      options_.num_speculative_tokens() + 1;
  int32_t* template_positions =
      metadata_template.positions_host.template data_ptr<int32_t>();
  int32_t* template_tokens =
      metadata_template.token_ids_host.template data_ptr<int32_t>();
  auto& template_kv_lens =
      metadata_template.input_params.attention.host.kv_seq_lens;
  const int32_t num_sequences =
      metadata_template.input_params.meta.num_sequences;
  std::vector<EmbeddingCache::DecodeState> template_states(num_sequences);
  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    template_positions[seq_id] += next_draft_token_advance;
    template_kv_lens[seq_id] += next_draft_token_advance;
    if (template_tokens[seq_id] < 0) {
      template_tokens[seq_id] = 0;
    }
    auto& state = template_states[seq_id];
    state.valid = true;
    state.token_id = template_tokens[seq_id];
    state.embedding = embedding_placeholder_;
  }

  prepare_draft_extend_inputs(metadata_template,
                              template_states,
                              combined_input,
                              /*force_two_rows=*/true,
                              wait_for_compute_stream);
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::submit_pending_first_draft(
    const TargetInput& batch_identity_input,
    LlmForwardInput draft_input) {
  CHECK(!pending_draft_context_.output.has_value())
      << "MTP first-draft prelaunch was not consumed";
  pending_draft_context_.embedding_ids =
      batch_identity_input.input_params.embedding.embedding_ids;
  pending_draft_context_.request_ids =
      batch_identity_input.input_params.embedding.request_ids;
  pending_draft_context_.dp_global_token_nums =
      batch_identity_input.input_params.parallel.dp_global_token_nums;
  pending_draft_context_.dp_global_sequence_nums =
      batch_identity_input.input_params.parallel.dp_global_sequence_nums;
  pending_draft_context_.raw_dp_global_token_nums =
      batch_identity_input.input_params.parallel.raw_dp_global_token_nums;
  pending_draft_context_.dp_global_batch_generations =
      batch_identity_input.input_params.parallel.dp_global_batch_generations;
  pending_draft_context_.output = this->run_draft_forward(
      draft_input, pending_draft_context_.prepared_input);
  CHECK(pending_draft_context_.output.has_value())
      << "failed to prelaunch next MTP first draft";
}

template <typename TargetInput>
bool MTPWorkerImpl<TargetInput>::pending_draft_context_matches(
    const TargetInput& input) const {
  return pending_draft_context_.output.has_value() &&
         pending_draft_context_.embedding_ids ==
             input.input_params.embedding.embedding_ids &&
         pending_draft_context_.request_ids ==
             input.input_params.embedding.request_ids &&
         pending_draft_context_.dp_global_token_nums ==
             input.input_params.parallel.dp_global_token_nums &&
         pending_draft_context_.dp_global_sequence_nums ==
             input.input_params.parallel.dp_global_sequence_nums &&
         pending_draft_context_.raw_dp_global_token_nums ==
             input.input_params.parallel.raw_dp_global_token_nums &&
         pending_draft_context_.dp_global_batch_generations ==
             input.input_params.parallel.dp_global_batch_generations;
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::prepare_validate_inputs(
    const TargetInput& input,
    TargetInput& validate_input) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  validate_input = input.clone();
  validate_input.json_object_states.clear();
  validate_input.json_object_state_snapshots.clear();
  validate_input.runtime.metadata_ready_event.reset();
  validate_input.runtime.device_tensors_ready = false;
  validate_input.skip_sampling_for_logits_only = true;
  auto& input_params = validate_input.input_params;
  input_params.embedding.input_embedding = torch::Tensor();
  const int32_t num_sequences = input_params.meta.num_sequences;
  const int32_t num_val_tokens = options_.num_speculative_tokens() + 1;
  const int32_t total_num_val_tokens = num_sequences * num_val_tokens;
  const int32_t logical_block_size = this->logical_block_size();
  const auto replay_block_table_width = verify_replay_block_table_width(input);
  const bool chunked_verify =
      target_verify_mode_ != TargetSpecVerifyMode::GENERIC;
  DecodeBuildBuffers buf =
      expand_decode_inputs(input,
                           num_val_tokens,
                           logical_block_size,
                           /*retain_query_blocks=*/chunked_verify);

  if (impl_->has_request_state_cache()) {
    input_params.attention.host.kpool_query_lens =
        std::vector<int32_t>(num_sequences, num_val_tokens);
  }

  if (!replay_block_table_width) {
    set_token_position_tensors(
        validate_input, buf.out_token_ids, buf.out_positions);
  }
  build_decode_metadata(input_params, buf);
#if defined(USE_NPU)
  if (replay_block_table_width) {
    layer::ExpandedDecodeMetadataBuilder::update_expanded_decode_host_metadata(
        ModelParamsView(input_params));
    CHECK_EQ(input_params.graph.expanded_kv_seq_lens_vec.size(),
             static_cast<size_t>(total_num_val_tokens));
  }
#endif

  auto& validate_sampling_params = validate_input.sampling_params;
  clear_all_sampling_fields(validate_sampling_params);
  auto& validate_indices = validate_sampling_params.logits_indices();
#if defined(USE_NPU)
  if (replay_block_table_width &&
      input.sampling_params.sampling_mode() == SamplingMode::GREEDY &&
      input.sampling_params.num_sample_seqs() == 1) {
    validate_indices = mtp_validate_greedy_indices_.get(
        total_num_val_tokens,
        [&]() { return arange_indices(total_num_val_tokens, device_); });
  }
#endif
  if (!validate_indices.defined()) {
    validate_indices = arange_indices(total_num_val_tokens, device_);
  }

  scale_decode_parallel_token_counts(input_params, num_val_tokens);

  std::vector<int32_t> accepted_prefix_lengths;
  if (chunked_verify) {
    accepted_prefix_lengths =
        this->read_accepted_prefix_lengths(input.input_params);
    input_params.num_accepted_tokens_host.assign(
        accepted_prefix_lengths.begin(), accepted_prefix_lengths.end());
    if (!replay_block_table_width) {
      input_params.num_accepted_tokens = torch::tensor(
          accepted_prefix_lengths, validate_input.token_ids.options());
    }
  }

#if defined(USE_NPU)
  const bool use_expanded_attention =
      target_verify_mode_ == TargetSpecVerifyMode::EXPANDED_VERIFY;
  std::vector<int32_t> expanded_shared_full_pages;
  torch::Tensor expanded_shared_full_flat;
  int64_t shared_full_page_width = 0;
  const torch::Tensor& shared_full_source =
      input_params.attention.host.shared_full_block_table;
  if (use_expanded_attention && shared_full_source.defined()) {
    CHECK_EQ(shared_full_source.size(0), num_sequences);
    const int64_t active_width = shared_full_source.size(1);
    shared_full_page_width = replay_block_table_width.value_or(active_width);
    CHECK_LE(active_width, shared_full_page_width);
    expanded_shared_full_pages.assign(
        static_cast<size_t>(total_num_val_tokens * shared_full_page_width),
        input_params.attention.host.shared_full_read_padding_page);
    const int32_t* source = shared_full_source.template data_ptr<int32_t>();
    for (int64_t row = 0; row < total_num_val_tokens; ++row) {
      std::memcpy(
          expanded_shared_full_pages.data() + row * shared_full_page_width,
          source + (row / num_val_tokens) * active_width,
          static_cast<size_t>(active_width) * sizeof(int32_t));
    }
  }
  auto& block_tables = input_params.attention.host.block_tables;
  if (use_expanded_attention && !block_tables.defined()) {
    CHECK(!input_params.multi_block_tables.empty())
        << "missing model-managed block tables for spec verify";
    const int64_t block_table_capacity =
        replay_block_table_width
            ? *replay_block_table_width
            : npu::speculative_verify_block_table_capacity(
                  impl_->context_.get_model_args().max_position_embeddings(),
                  logical_block_size);
    const int64_t row_capacity =
        std::max(num_sequences, options_.max_seqs_per_batch());
    auto& control_block_tables = spec_verify_control_block_table_buffer_;
    if (!control_block_tables.defined() ||
        control_block_tables.size(/*dim=*/0) < row_capacity ||
        control_block_tables.size(/*dim=*/1) < block_table_capacity) {
      control_block_tables =
          torch::zeros({row_capacity, block_table_capacity},
                       torch::dtype(/*dtype=*/torch::kInt32)
                           .device(/*device=*/torch::kCPU)
                           .pinned_memory(/*pinned_memory=*/true));
    }
    block_tables =
        control_block_tables.narrow(/*dim=*/0, /*start=*/0, num_sequences)
            .narrow(/*dim=*/1, /*start=*/0, block_table_capacity);
  }
  if (replay_block_table_width) {
    AttentionInputView attention(input_params.attention);
    const int64_t active_block_table_width =
        attention.host.block_tables.size(1);
    const int64_t verify_block_table_width = *replay_block_table_width;
    if (active_block_table_width != verify_block_table_width) {
      torch::Tensor padded_block_tables = torch::zeros(
          {num_sequences, verify_block_table_width},
          attention.host.block_tables.options().device(torch::kCPU));
      padded_block_tables.narrow(1, 0, active_block_table_width)
          .copy_(attention.host.block_tables);
      attention.host.block_tables = std::move(padded_block_tables);
    }

    const bool initialize_stable_buffer =
        !spec_verify_attention_host_buffer_.defined();
    attention.attention_host_buffer = spec_verify_attention_host_buffer_;
    attention.attention_device_buffer = spec_verify_attention_device_buffer_;
    attention.attention_buffer_bytes = 0;
    attention.attention_buffer_capacity =
        spec_verify_attention_buffer_capacity_;
    attention.attention_buffer_owner = spec_verify_attention_buffer_owner_;

    torch::Tensor expanded_block_tables_flat;
    const std::vector<PackedAttentionIntInput> extra_int_inputs{
        {&buf.out_token_ids,
         &validate_input.token_ids_host,
         &validate_input.token_ids},
        {&buf.out_positions,
         &validate_input.positions_host,
         &validate_input.positions},
        {&accepted_prefix_lengths, nullptr, &input_params.num_accepted_tokens},
        {&input_params.graph.expanded_kv_seq_lens_vec,
         nullptr,
         &input_params.graph.expanded_kv_seq_lens},
        {.device_view = &expanded_block_tables_flat,
         .request_tensor = &attention.host.block_tables,
         .num_tokens_per_request = num_val_tokens},
        {&expanded_shared_full_pages, nullptr, &expanded_shared_full_flat}};
    attention.rebuild_device_buffer(
        device_,
        extra_int_inputs,
        initialize_stable_buffer ? AttentionBufferReusePolicy::GROWABLE
                                 : AttentionBufferReusePolicy::FIXED_CAPACITY);
    if (initialize_stable_buffer) {
      // Source views are part of the explicit replay contract. Reserve enough
      // packed storage for any configured decode batch before the first graph
      // captures their addresses, so a later larger batch cannot relocate the
      // buffer and invalidate an already captured variant.
      const uint64_t max_sequences =
          static_cast<uint64_t>(options_.max_seqs_per_batch());
      const uint64_t batch_scale =
          (max_sequences + static_cast<uint64_t>(num_sequences) - 1) /
          static_cast<uint64_t>(num_sequences);
      const uint64_t reserve_capacity =
          attention.attention_buffer_bytes * batch_scale;
      if (reserve_capacity > attention.attention_buffer_capacity) {
        attention.reserve_device_buffer_capacity(reserve_capacity, device_);
        attention.rebuild_device_buffer(
            device_,
            extra_int_inputs,
            AttentionBufferReusePolicy::FIXED_CAPACITY);
      }
    }
    spec_verify_attention_host_buffer_ = attention.attention_host_buffer;
    spec_verify_attention_device_buffer_ = attention.attention_device_buffer;
    spec_verify_attention_buffer_capacity_ =
        attention.attention_buffer_capacity;
    input_params.graph.expanded_block_tables = expanded_block_tables_flat.view(
        {total_num_val_tokens, verify_block_table_width});
    layer::ExpandedDecodeMetadataBuilder::populate_expanded_layout(
        ModelParamsView(input_params), logical_block_size);
    input_params.graph.input_tokens_override = validate_input.token_ids;
  } else {
    std::vector<PackedAttentionIntInput> extra_int_inputs;
    const auto& linear_state_ids = input_params.embedding.linear_state_ids;
    std::vector<int32_t> expanded_linear_state_ids;
    if (!linear_state_ids.empty() &&
        ModelConfig::is_python_model_impl(context_.get_model_impl())) {
      const auto* packed_linear_state_ids = &linear_state_ids;
      if (!use_expanded_attention) {
        CHECK_EQ(linear_state_ids.size(), static_cast<size_t>(num_sequences));
        expanded_linear_state_ids.reserve(total_num_val_tokens);
        for (int32_t state_id : linear_state_ids) {
          expanded_linear_state_ids.insert(
              expanded_linear_state_ids.end(), num_val_tokens, state_id);
        }
        packed_linear_state_ids = &expanded_linear_state_ids;
      }
      extra_int_inputs.push_back(
          {packed_linear_state_ids,
           nullptr,
           &input_params.embedding.linear_state_indices});
    }
    if (!expanded_shared_full_pages.empty()) {
      extra_int_inputs.push_back(
          {&expanded_shared_full_pages, nullptr, &expanded_shared_full_flat});
    }
    AttentionInputView(input_params.attention)
        .rebuild_device_buffer(device_, extra_int_inputs);
    if (use_expanded_attention) {
      layer::ExpandedDecodeMetadataBuilder::update_expanded_decode_metadata(
          ModelParamsView(input_params), logical_block_size);
    }
  }
  if (!expanded_shared_full_pages.empty()) {
    input_params.attention.device.shared_full_block_table =
        expanded_shared_full_flat.view(
            {total_num_val_tokens, shared_full_page_width});
  }
#else
  input_params.attention.rebuild_device_buffer(device_);
#endif
  validate_input.runtime.device_tensors_ready = true;
  validate_input.runtime.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::
    prepare_static_mtp_graph_tasks_before_final_draft(
        const TargetInput& input) {
#if defined(USE_NPU)
  const auto& params = input.input_params;
  const auto& embedding = params.embedding;
  const auto& kv_seq_lens = params.attention.host.kv_seq_lens;
  if (params.meta.num_sequences != 1 ||
      !params.attention.host.block_tables.defined() ||
      embedding.linear_state_ids.size() != 1 ||
      embedding.embedding_ids.size() != 1 || kv_seq_lens.size() != 1) {
    return;
  }
  auto* llm_target = dynamic_cast<LLMWorkerImpl*>(impl_.get());
  if (llm_target == nullptr) {
    return;
  }
  const auto replay_block_table_width = verify_replay_block_table_width(input);
  if (!replay_block_table_width) {
    return;
  }
  const auto accepted_prefix_lengths =
      embedding_cache_->read_accepted_prefix_lengths(embedding.embedding_ids,
                                                     embedding.request_ids);
  const int64_t num_speculative_tokens = options_.num_speculative_tokens();
  const SpecVerifyGraphTaskSignal signal{
      .linear_state_id = embedding.linear_state_ids.front(),
      .num_accepted_tokens = accepted_prefix_lengths.front(),
      .spec_width = num_speculative_tokens + 1,
      .block_table_width = *replay_block_table_width,
      .max_kv_seq_len = kv_seq_lens.front() + num_speculative_tokens,
  };
  llm_target->prepare_static_mtp_graph_tasks(signal, *compute_stream_);
#else
  (void)input;
#endif
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::prepare_draft_extend_inputs(
    const TargetInput& base_input,
    const std::vector<EmbeddingCache::DecodeState>& last_states,
    LlmForwardInput& extend_input,
    bool force_two_rows,
    bool wait_for_compute_stream) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  // Regular draft preparation may consume tensors produced by the previous
  // compute. The placeholder-only first-draft prelaunch has no such dependency.
  if (wait_for_compute_stream) {
    prepare_stream_->wait_stream(*compute_stream_);
  }
  extend_input = make_llm_draft_input(
      base_input, draft_impl_->uses_shared_static_kv_cache());
  prepare_draft_sampling(options_.enable_probabilistic_draft(),
                         extend_input.sampling_params);
  extend_input.runtime.metadata_ready_event.reset();
  if (full_target_replay_) {
    const int32_t uniform_width = options_.num_speculative_tokens() + 1;
    auto& input_params = extend_input.input_params;
    DecodeBatchContext batch_ctx = make_decode_batch_context(base_input);
    const torch::Tensor placeholder = embedding_placeholder_;
    const int32_t block_size = logical_block_size();
    // Replays the emitted target prefix at the positions of the target hidden
    // states, one position before the corresponding emitted tokens.
    const bool dp_enabled = parallel_args_.dp_size() > 1;
    auto& mask = input_params.expert.eplb_decode_token_mask;
    // Non-DP token-mask remap gathers each replay row back to its source
    // sequence and zeroes padding rows; skip the bookkeeping otherwise.
    const bool remap_token_mask = !dp_enabled && mask.defined();
    // MLU recurrent kernels skip writing KV when the slot is negative.
    const int32_t pad_slot_id = Platform::is_mlu() ? kPadSlotId : 0;
    CHECK_EQ(last_states.size(), static_cast<size_t>(batch_ctx.num_requests));
    DecodeBuildBuffers buffers;
    std::vector<torch::Tensor> embeddings;
    std::vector<int32_t> selected_rows;
    std::vector<int32_t> source_sequences;
    std::vector<int32_t> valid_rows;
    std::vector<int32_t> rotary;
    const int32_t capacity = batch_ctx.num_requests * uniform_width;
    prepare_decode_buffers(buffers,
                           batch_ctx,
                           static_cast<size_t>(capacity),
                           /*emit_kv_len=*/true,
                           /*emit_block_tables=*/true);
    embeddings.reserve(capacity);
    selected_rows.reserve(batch_ctx.num_requests);
    if (batch_ctx.num_rope_axes == 3) {
      rotary.resize(3 * capacity);
    }
    if (remap_token_mask) {
      source_sequences.reserve(capacity);
      valid_rows.reserve(capacity);
    }
    for (int32_t seq_id = 0; seq_id < batch_ctx.num_requests; ++seq_id) {
      const auto& state = last_states[seq_id];
      const int32_t span = static_cast<int32_t>(state.replay_token_ids.size());
      CHECK(state.valid || input_params.meta.is_graph_warmup)
          << "MTP replay requires target context";
      if (state.valid) {
        CHECK_GT(span, 0);
        CHECK_EQ(state.replay_token_ids.back(), batch_ctx.token_ids[seq_id]);
        CHECK(state.replay_embeddings.defined());
        CHECK_EQ(state.replay_embeddings.dim(), 2);
        CHECK_EQ(state.replay_embeddings.size(0), span);
        CHECK_GE(batch_ctx.positions[seq_id], span);
      }
      CHECK_GE(uniform_width, span);
      const int32_t padding = uniform_width - span;
      const auto stored_mrope =
          batch_ctx.num_rope_axes == 3 && state.replay_mrope_positions.defined()
              ? std::make_optional(
                    state.replay_mrope_positions.accessor<int32_t, 2>())
              : std::nullopt;
      for (int32_t row_id = 0; row_id < uniform_width; ++row_id) {
        const int32_t replay_id = row_id - padding;
        const bool valid = replay_id >= 0;
        DecodeTokenInput token_input;
        token_input.req_id = seq_id;
        token_input.token_id = valid ? state.replay_token_ids[replay_id] : 0;
        token_input.position_offset =
            valid ? replay_id - span : -batch_ctx.positions[seq_id];
        if (!valid) {
          token_input.cache_slot_override = pad_slot_id;
        }
        append_decode_token(batch_ctx, token_input, block_size, buffers);
        embeddings.emplace_back(
            valid ? state.replay_embeddings.select(0, replay_id) : placeholder);
        if (batch_ctx.num_rope_axes == 3 && valid) {
          const int32_t row_index = seq_id * uniform_width + row_id;
          if (stored_mrope) {
            const auto& stored = *stored_mrope;
            for (int32_t axis = 0; axis < 3; ++axis) {
              rotary[axis * capacity + row_index] = stored[axis][replay_id];
            }
          } else {
            for (int32_t axis = 0; axis < 3; ++axis) {
              rotary[axis * capacity + row_index] =
                  batch_ctx.positions[axis * batch_ctx.num_requests + seq_id] +
                  token_input.position_offset;
            }
          }
        }
        if (remap_token_mask) {
          source_sequences.emplace_back(seq_id);
          valid_rows.emplace_back(valid ? 1 : 0);
        }
      }
      selected_rows.emplace_back(static_cast<int32_t>(embeddings.size()) - 1);
    }
    const int32_t num_tokens =
        static_cast<int32_t>(buffers.out_positions.size());
    if (rotary.empty()) {
      build_decode_input(extend_input, buffers, device_);
    } else {
      set_token_position_tensors(extend_input, buffers.out_token_ids, rotary);
      extend_input.positions_host =
          extend_input.positions_host.view({3, num_tokens});
      extend_input.positions = extend_input.positions.view({3, num_tokens});
      build_decode_metadata(extend_input.input_params, buffers);
      extend_input.input_params.attention.rebuild_device_buffer(device_);
    }
    if (draft_impl_->has_request_state_cache()) {
      input_params.attention.host.kpool_query_lens.assign(
          batch_ctx.num_requests, uniform_width);
    } else {
      input_params.clear_linear_attention_state();
      input_params.num_accepted_tokens = torch::Tensor();
      input_params.num_accepted_tokens_host.clear();
    }
    input_params.attn_metadata.reset();
    for (auto& embedding : embeddings) {
      if (embedding.device() != device_) {
        embedding = embedding.to(device_);
      }
    }
    input_params.embedding.input_embedding = torch::stack(embeddings);

    if (!input_params.parallel.dp_global_token_nums.empty()) {
      if (dp_enabled) {
        scale_parallel_token_counts(input_params.parallel, uniform_width);
      } else if (input_params.parallel.dp_global_token_nums.size() == 1) {
        input_params.parallel.dp_global_token_nums[0] = num_tokens;
      }
    }
    if (dp_enabled) {
      mask = eplb::expand_decode_token_mask(mask, uniform_width);
    } else if (remap_token_mask) {
      auto source_rows =
          torch::tensor(source_sequences, torch::dtype(torch::kLong))
              .to(mask.device());
      auto valid_rows_tensor =
          torch::tensor(valid_rows, torch::dtype(torch::kInt))
              .to(mask.options());
      mask =
          mask.reshape({-1}).index_select(0, source_rows) * valid_rows_tensor;
    }
    auto& params = extend_input.sampling_params;
    torch::TensorOptions idx_options =
        params.logits_indices().defined()
            ? params.logits_indices().options()
            : torch::dtype(torch::kInt).device(device_);
    params.logits_indices() = async_h2d_tensor(selected_rows, idx_options);
    check_draft_input_embedding(input_params.embedding.input_embedding,
                                "target replay");
    extend_input.runtime.metadata_ready_event =
        prepare_stream_->record_event_or_sync();
    return;
  }
  auto& input_params = extend_input.input_params;
  const int32_t num_sequences = input_params.meta.num_sequences;

  const bool dp_enabled = parallel_args_.dp_size() > 1;
  CHECK_EQ(last_states.size(), static_cast<size_t>(num_sequences))
      << "draft extend state count mismatch";
  const std::string_view target_model_type =
      impl_->context_.get_model_args().model_type();
  const bool use_uniform_two_rows =
      force_two_rows || dp_enabled ||
      (Platform::is_npu() &&
       // Recurrent targets require a uniform verification width.
       (is_qwen3_5_target_model_type(target_model_type) ||
        is_glm5_next_target_model_type(target_model_type)) &&
       std::any_of(last_states.begin(),
                   last_states.end(),
                   [](const EmbeddingCache::DecodeState& state) {
                     return state.all_draft_accepted;
                   }));

  const int32_t logical_block_size = this->logical_block_size();
  DecodeBatchContext batch_ctx = make_decode_batch_context(base_input);
  DecodeBuildBuffers buf;
  prepare_decode_buffers(buf,
                         batch_ctx,
                         static_cast<size_t>(num_sequences) * 2,
                         /*emit_kv_len=*/true,
                         /*emit_block_tables=*/true);
  std::vector<torch::Tensor> expanded_embeddings;
  std::vector<int32_t> selected_row_idx;
  expanded_embeddings.reserve(num_sequences * 2);
  selected_row_idx.reserve(num_sequences);

  const auto& placeholder = embedding_placeholder_;
  CHECK(placeholder.defined())
      << "embedding placeholder must be initialized for fake draft context";
  const torch::Tensor empty_embedding;
  constexpr std::optional<int32_t> kPlaceholderCacheSlot = 0;

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    const int32_t min_offset = std::max(-batch_ctx.positions[seq_id],
                                        1 - batch_ctx.kv_seq_lens[seq_id]);
    const int32_t position_offset =
        std::max(pd_draft_position_offset_, min_offset);
    auto add_row = [&](int32_t token_id,
                       int32_t position_offset,
                       const torch::Tensor& embedding,
                       std::optional<int32_t> cache_slot_override =
                           std::nullopt) {
      DecodeTokenInput token_input;
      token_input.req_id = seq_id;
      token_input.token_id = token_id >= 0 ? token_id : 0;
      token_input.position_offset = position_offset;
      token_input.cache_slot_override = cache_slot_override;
      append_decode_token(batch_ctx, token_input, logical_block_size, buf);
      if (embedding.defined()) {
        expanded_embeddings.emplace_back(
            embedding.device() == device_ ? embedding : embedding.to(device_));
      } else {
        expanded_embeddings.emplace_back(placeholder);
      }
    };

    const auto& state = last_states[seq_id];
    const int32_t token_id = batch_ctx.token_ids[seq_id];
    const bool has_context = state.valid && state.token_id == token_id;
    const auto& embedding = has_context ? state.embedding : empty_embedding;
    if (use_uniform_two_rows || (has_context && state.all_draft_accepted)) {
      const bool has_previous = has_context && state.prev_token_id >= 0;
      add_row(has_previous ? state.prev_token_id : token_id,
              has_previous ? position_offset - 1
                           : std::max(position_offset - 1, min_offset),
              has_previous ? state.prev_embedding : embedding,
              /*cache_slot_override=*/
              has_previous ? std::nullopt : kPlaceholderCacheSlot);
    }

    selected_row_idx.emplace_back(
        static_cast<int32_t>(expanded_embeddings.size()));
    add_row(token_id, position_offset, embedding);
  }

  if (draft_impl_->has_request_state_cache()) {
    auto& spans = input_params.attention.host.kpool_query_lens;
    spans.clear();
    spans.reserve(num_sequences);
    int32_t begin = 0;
    for (const int32_t selected : selected_row_idx) {
      spans.emplace_back(selected + 1 - begin);
      begin = selected + 1;
    }
  }

  const int32_t num_query_tokens =
      static_cast<int32_t>(buf.out_positions.size());
  build_decode_input(extend_input, buf, device_);

  input_params.embedding.input_embedding = torch::stack(expanded_embeddings);
  check_draft_input_embedding(input_params.embedding.input_embedding,
                              "decode extend");

  if (!input_params.parallel.dp_global_token_nums.empty()) {
    if (dp_enabled) {
      constexpr int32_t num_query_tokens_per_request = 2;
      scale_parallel_token_counts(input_params.parallel,
                                  num_query_tokens_per_request);
    } else if (input_params.parallel.dp_global_token_nums.size() == 1) {
      input_params.parallel.dp_global_token_nums[0] = num_query_tokens;
    }
  }
  input_params.expert.eplb_decode_token_mask =
      eplb::expand_decode_token_mask(input_params.expert.eplb_decode_token_mask,
                                     num_query_tokens / num_sequences);

#if defined(USE_NPU)
  // The extend layout is the 2B cache variant during steady overlap decode.
  this->prepare_draft_padding(input_params,
                              /*acquire_graph_capture_lock=*/true);
#endif

  auto& params = extend_input.sampling_params;
  torch::TensorOptions idx_options =
      params.logits_indices().defined()
          ? params.logits_indices().options()
          : torch::dtype(torch::kInt).device(device_);
  if (use_uniform_two_rows) {
    params.logits_indices() = logits_indices_.get(num_sequences, [&]() {
      return torch::arange(/*start=*/1,
                           static_cast<int64_t>(num_sequences) * 2,
                           /*step=*/2,
                           idx_options);
    });
  } else {
    params.logits_indices() = async_h2d_tensor(selected_row_idx, idx_options);
  }
  extend_input.runtime.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
}

template <typename TargetInput>
void MTPWorkerImpl<TargetInput>::prepare_draft_inputs(
    const TargetInput& input,
    LlmForwardInput& draft_input,
    int32_t draft_step) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  draft_input =
      make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
  const bool uses_target_source_positions =
      full_target_replay_ || pd_draft_position_offset_ != 0;
  const bool uses_source_positions =
      uses_target_source_positions || uses_verifier_conditioned_draft_prefix();
  const int32_t position_offset = draft_step - uses_source_positions;
  if (uses_target_source_positions) {
    draft_input.input_params.attn_metadata.reset();
  }
  prepare_draft_sampling(options_.enable_probabilistic_draft(),
                         draft_input.sampling_params);
  draft_input.runtime.metadata_ready_event.reset();
  draft_input.runtime.device_tensors_ready = false;

  auto& input_params = draft_input.input_params;
  input_params.embedding.input_embedding = torch::Tensor();
  const int32_t num_sequences = input_params.meta.num_sequences;
  if (draft_impl_->has_request_state_cache()) {
    input_params.attention.host.kpool_query_lens.assign(num_sequences, 1);
  } else {
    input_params.clear_linear_attention_state();
    input_params.num_accepted_tokens = torch::Tensor();
    input_params.num_accepted_tokens_host.clear();
  }
  const int32_t logical_block_size = this->logical_block_size();
  DecodeBatchContext batch_ctx = make_decode_batch_context(input);
  DecodeBuildBuffers buf;
  prepare_decode_buffers(buf,
                         batch_ctx,
                         static_cast<size_t>(num_sequences),
                         /*emit_kv_len=*/true,
                         /*emit_block_tables=*/false);

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    DecodeTokenInput token_input;
    token_input.req_id = seq_id;
    token_input.position_offset = position_offset;
    token_input.append_token = false;
    append_decode_token(batch_ctx, token_input, logical_block_size, buf);
  }

  draft_input.positions_host = make_pinned_cpu_tensor(buf.out_positions);
  draft_input.positions = safe_to(draft_input.positions_host,
                                  draft_input.positions.options(),
                                  /*non_blocking=*/true);
  update_kv_lengths_and_slots(input_params, buf);
  if (target_verify_mode_ == TargetSpecVerifyMode::EXPANDED_VERIFY) {
    input_params.attention.host.q_cu_seq_lens =
        util::cu_num_tokens(input_params.attention.host.q_seq_lens);
  }
  input_params.attention.rebuild_device_buffer(device_);
#if defined(USE_NPU)
  // Later draft steps share the B cache variant.
  this->prepare_draft_padding(input_params,
                              /*acquire_graph_capture_lock=*/true);
#endif

  // Positions/KV metadata do not depend on the in-flight draft result. Prepare
  // them concurrently; token ids and embeddings are filled on compute_stream.
  draft_input.runtime.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
}

template class MTPWorkerImpl<LlmForwardInput>;
template class MTPWorkerImpl<VlmForwardInput>;

}  // namespace xllm

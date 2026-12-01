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
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/common/constants.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/eplb/eplb_utils.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#if defined(USE_NPU)
#include "core/kernels/npu/paged_attention_tiling_layout.h"
#include "core/kernels/npu/tilelang/mtp_prepare_next_draft.h"
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"
#include "core/runtime/acl_graph_persistent_param.h"
#endif
#include "core/common/types.h"
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/mtp_json_object_state.h"
#include "core/framework/speculative/rejection_sampler.h"
#include "core/layers/common/dsa_topk_share_plan.h"
#include "core/platform/platform.h"
#include "core/util/tensor_helper.h"
#include "runtime/llm_worker_impl.h"
#include "util/slice.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {
constexpr int64_t kMaxBoundDecodeBlockTableWidth = (1 << 15) - 1;

// The pageable memcpy avoids launching an ATen copy team on every TP rank.
void snapshot_host_tensor(torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return;
  }
  CHECK(tensor.device().is_cpu()) << "expected a CPU host tensor";
  if (tensor.layout() == torch::kStrided &&
      tensor.scalar_type() == torch::kInt32 && tensor.is_contiguous() &&
      !tensor.is_neg()) {
    torch::Tensor snapshot =
        torch::empty(tensor.sizes(),
                     tensor.options().pinned_memory(/*pinned_memory=*/false));
    if (tensor.numel() != 0) {
      std::memcpy(snapshot.data_ptr(), tensor.data_ptr(), tensor.nbytes());
    }
    tensor = std::move(snapshot);
  } else {
    tensor = clone_contiguous_detached_tensor(tensor);
  }
}

struct DecodeDeviceTensors {
  torch::Tensor token_ids_;
  torch::Tensor positions_;
  torch::Tensor kv_seq_lens_;
  torch::Tensor cache_slots_;
  torch::Tensor shared_cache_slots_;
};

void set_draft_device_tensors(ForwardInput& input,
                              DecodeDeviceTensors tensors) {
  input.token_ids = std::move(tensors.token_ids_);
  input.positions = std::move(tensors.positions_);
  auto& attention = input.input_params.attention.device;
  attention.kv_seq_lens = std::move(tensors.kv_seq_lens_);
  attention.new_cache_slots = std::move(tensors.cache_slots_);
  if (tensors.shared_cache_slots_.defined()) {
    attention.shared_full_slot_mapping = std::move(tensors.shared_cache_slots_);
  }
}

std::pair<torch::Tensor, torch::Tensor> decode_cache_slots(
    const torch::Tensor& block_tables,
    const torch::Tensor& shared_block_tables,
    const torch::Tensor& cache_positions,
    int32_t block_size) {
  if (!block_tables.defined()) {
    auto slots =
        torch::zeros({cache_positions.numel()},
                     cache_positions.options().dtype(/*dtype=*/torch::kInt));
    auto shared_slots = shared_block_tables.defined()
                            ? torch::full_like(slots, kPadSlotId)
                            : torch::Tensor();
    return {std::move(slots), std::move(shared_slots)};
  }

  const auto block_indices = torch::floor_divide(cache_positions, block_size);
  const auto block_offsets = cache_positions.remainder(block_size);
  const auto map_slots = [&](const torch::Tensor& tables) {
    const auto block_ids =
        tables.slice(/*dim=*/0, /*start=*/0, cache_positions.size(/*dim=*/0))
            .to(/*dtype=*/torch::kLong)
            .gather(/*dim=*/1, block_indices);
    return (block_ids * block_size + block_offsets)
        .to(/*dtype=*/torch::kInt)
        .flatten();
  };
  auto slots = map_slots(block_tables);
  torch::Tensor shared_slots;
  if (shared_block_tables.defined()) {
    // Logical page zero is writable scratch for ordinary storage. Shared read
    // tables redirect it to immutable padding, so those writes must be skipped.
    shared_slots = map_slots(shared_block_tables)
                       .masked_fill_(slots < block_size, kPadSlotId);
  }
  return {std::move(slots), std::move(shared_slots)};
}

}  // namespace

runtime::Options MTPWorkerImpl::draft_options(const runtime::Options& options) {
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

MTPWorkerImpl::MTPWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options,
                             WorkerType worker_type)
    : MTPWorkerImpl(parallel_args,
                    device,
                    options,
                    MTPWorkerImpl::draft_options(options),
                    worker_type) {}

MTPWorkerImpl::MTPWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options,
                             const runtime::Options& draft_opts,
                             WorkerType worker_type)
    : DraftModelSpecWorkerImpl(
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

MTPWorkerImpl::~MTPWorkerImpl() { this->drain_pending_execution(); }

bool MTPWorkerImpl::init_model(const std::string& model_weights_path,
                               int32_t random_seed,
                               MasterStatus master_status) {
  if (!DraftModelSpecWorkerImpl::init_model(
          model_weights_path, random_seed, master_status)) {
    return false;
  }

  if (draft_impl_->get_status() == WorkerImpl::Status::LOADED) {
    const std::string& draft_model_type =
        draft_impl_->context_.get_model_args().model_type();
#if defined(USE_NPU)
    const bool qwen3_5_torch_draft =
        is_qwen3_5_mtp_model_type(draft_model_type) &&
        options_.npu_kernel_backend() == "TORCH";
    supports_combined_first_draft_ =
        qwen3_5_torch_draft && enable_schedule_overlap() &&
        device_.unwrap().is_privateuseone() && parallel_args_.dp_size() == 1;
    use_verified_draft_prefix_ =
        qwen3_5_torch_draft &&
        ModelConfig::is_python_model_impl(context_.get_model_impl()) &&
        parallel_args_.dp_size() == 1 && parallel_args_.cp_size() == 1 &&
        parallel_args_.kv_split_size_effective() == 1 &&
        options_.num_speculative_tokens() <= 16;
#endif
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
          << ", draft=" << draft_model_type;
    }
#endif
    const int64_t placeholder_size = get_embedding_placeholder_size();
    embedding_placeholder_ =
        torch::zeros({placeholder_size}, torch::dtype(dtype_).device(device_));
  }
  return true;
}

void MTPWorkerImpl::check_draft_input_embedding(const torch::Tensor&,
                                                std::string_view) const {}

int64_t MTPWorkerImpl::get_embedding_placeholder_size() const {
  return mtp_hidden_state_width(impl_->context_.get_model_args());
}

KVCacheShape MTPWorkerImpl::draft_kv_cache_shape(
    const KVCacheShape& target_kv_cache_shape) const {
  if (options_.enable_mtp_draft_body_tp1() ||
      KVCacheConfig::get_instance().enable_vmm_kvcache() ||
      target_kv_cache_shape.shared_draft_layers() > 0) {
    return DraftModelSpecWorkerImpl::draft_kv_cache_shape(
        target_kv_cache_shape);
  }
  return target_kv_cache_shape;
}

EmbeddingCache::Retention MTPWorkerImpl::embedding_retention() const {
  return full_target_replay_ ? EmbeddingCache::Retention::REPLAY
                             : EmbeddingCache::Retention::LAST_TWO;
}

std::optional<int64_t> MTPWorkerImpl::decode_graph_block_table_capacity(
    const ForwardInput& input) const {
#if defined(USE_NPU)
  const torch::Tensor& block_tables =
      input.input_params.attention.host.block_tables;
  const int64_t num_sequences = input.input_params.meta.num_sequences;
  const auto& target_options = impl_->options();
  if (!target_options.enable_graph() ||
      !target_options.enable_graph_mode_decode_no_padding() ||
      !impl_->get_causal_lm()->is_hybrid_linear_attention() ||
      !kernel::npu::is_custom_paged_attention_block_size_aligned(
          options_.block_size()) ||
      !kernel::npu::tilelang::has_uniform_decode_token_packing(
          options_.num_speculative_tokens() + 1)) {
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
          : (!model_block_tables.empty() &&
             std::ranges::all_of(model_block_tables, is_compatible));
  if (!compatible) {
    return std::nullopt;
  }
  const int64_t block_table_width = npu::decode_block_table_capacity(
      impl_->context_.get_model_args().max_position_embeddings(),
      logical_block_size());
  if (block_tables.defined()) {
    CHECK_LE(block_tables.size(/*dim=*/1), block_table_width)
        << "block table width exceeds the model position capacity";
  }
  if (block_table_width > kMaxBoundDecodeBlockTableWidth) {
    return std::nullopt;
  }
  const auto& shared_full_table =
      input.input_params.attention.host.shared_full_block_table;
  if (shared_full_table.defined()) {
    CHECK_LE(shared_full_table.size(/*dim=*/1), block_table_width)
        << "shared full block table width exceeds the model position capacity";
  }
  return block_table_width;
#else
  (void)input;
  return std::nullopt;
#endif
}

void MTPWorkerImpl::finalize_forward(ForwardOutput& output,
                                     ForwardInputs&& forward_inputs) {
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

std::optional<ForwardOutput> MTPWorkerImpl::step_empty(
    const ForwardInput& input) {
  // Under PD handoff the first draft proposal is carried from the prefill
  // instance, so it must be produced only after this step's target forward.
  const bool extend_after_verify = pd_draft_position_offset_ != 0 &&
                                   !input.input_params.meta.is_graph_warmup;
  const bool use_prelaunched_first_draft =
      !extend_after_verify && reuse_prelaunched_first_draft(input);
  if (!use_prelaunched_first_draft && pending_draft_context_) {
    // The preceding validation may have speculatively submitted draft-0 before
    // the scheduler learned that the batch had finished.  Keep its graph/input
    // buffers alive until the queued work completes, then discard the result.
    // This is a batch-exit slow path and is never taken in steady decode.
    const int32_t ret = compute_stream_->synchronize();
    CHECK_EQ(ret, 0) << "failed to drain final MTP draft prelaunch, ret="
                     << ret;
    pending_draft_context_.reset();
  }
  flush_pending_target_context();

  if (!input.input_params.meta.batch_forward_type.is_decode()) {
    ForwardInputs forward_inputs;
    forward_inputs.draft_forward_inputs.resize(/*count=*/1);
    ForwardInput draft_input =
        make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
    auto output = this->step_no_sync(*impl_,
                                     input,
                                     forward_inputs.target_forward_input,
                                     prepare_stream_.get());
    this->run_draft_forward(draft_input,
                            forward_inputs.draft_forward_inputs.front(),
                            prepare_stream_.get());
    output->sample_output.clear_embeddings();
    finalize_forward(*output, std::move(forward_inputs));
    return output;
  }

  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  const int32_t replay_width =
      full_target_replay_ ? num_speculative_tokens + 1 : 2;
  ForwardInputs forward_inputs;
  forward_inputs.draft_forward_inputs.resize(num_speculative_tokens);
  std::shared_ptr<ForwardOutput> prelaunched_output;
  const auto run_empty_draft = [&](int32_t draft_index) {
    auto draft_input =
        make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
    if (draft_index == 0) {
      scale_decode_parallel_token_counts(draft_input.input_params,
                                         replay_width);
    }
    return this
        ->run_draft_forward(draft_input,
                            forward_inputs.draft_forward_inputs[draft_index],
                            prepare_stream_.get())
        .value();
  };
  if (use_prelaunched_first_draft) {
    auto& pending = *pending_draft_context_;
    forward_inputs.draft_forward_inputs.front() =
        std::move(pending.prepared_input);
    prelaunched_output =
        std::make_shared<ForwardOutput>(std::move(pending.output));
    pending_draft_context_.reset();
  } else if (!extend_after_verify) {
    run_empty_draft(/*draft_index=*/0);
  }
  if (num_speculative_tokens > 1) {
    for (int32_t i = 1; i < num_speculative_tokens; ++i) {
      run_empty_draft(i);
    }
  }

  ForwardInput new_input = input.clone();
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
  output.sample_output.clear_embeddings();
  if (prelaunched_output) {
    output.retained_inputs.emplace_back(std::move(prelaunched_output));
  }
  finalize_forward(output, std::move(forward_inputs));
  if (!extend_after_verify && can_prelaunch_next_first_draft(input)) {
    ForwardInput next_first_draft_input =
        make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
    scale_decode_parallel_token_counts(next_first_draft_input.input_params,
                                       replay_width);
    submit_pending_first_draft(input.input_params.parallel,
                               next_first_draft_input);
  }
  return output;
}

std::optional<ForwardOutput> MTPWorkerImpl::step_prefill(
    const ForwardInput& input) {
  const auto& input_params = input.input_params;
  const size_t num_sequences = input_params.meta.num_sequences;
  const Slice<int32_t> query_lengths(input_params.attention.host.q_seq_lens,
                                     num_sequences);
  const Slice<int32_t> extra_token_ids(input_params.embedding.extra_token_ids,
                                       num_sequences);
  const Slice<int32_t> token_ids = tensor_slice(input.token_ids_host);
  int64_t num_tokens = 0;
  for (const int32_t query_length : query_lengths) {
    CHECK_GT(query_length, 0) << "MTP prefill requires nonempty query rows";
    num_tokens += query_length;
  }
  CHECK_LE(static_cast<size_t>(num_tokens), token_ids.size())
      << "MTP prefill query lengths exceed the input token count";

  flush_pending_target_context();
  if (use_verified_draft_prefix_) {
    for (const int32_t embedding_id :
         input.input_params.embedding.embedding_ids) {
      draft_prefix_contexts_.erase(embedding_id);
    }
  }

  Timer target_timer;
  ForwardInputs forward_inputs;
  forward_inputs.draft_forward_inputs.resize(/*count=*/1);

  auto output = this->step_no_sync(*impl_,
                                   input,
                                   forward_inputs.target_forward_input,
                                   prepare_stream_.get())
                    .value();
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              target_timer.elapsed_seconds());

  const auto& embeddings = output.sample_output.embeddings;
  check_draft_input_embedding(embeddings, /*phase=*/"prefill");
  auto& next_tokens = output.sample_output.next_tokens;
  const bool has_next_tokens = next_tokens.defined();
  ForwardInput prefill_input =
      make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
  {
    c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
    prepare_draft_sampling(options_.enable_probabilistic_draft(),
                           prefill_input.sampling_params);
    if (!prefill_input.runtime.device_tensors_ready) {
      const bool unpack_input =
          prefill_input.runtime.input_host_buffer_has_layout;
      prefill_input = prefill_input.to(device_, dtype_);
      if (unpack_input && !draft_impl_->has_request_state_cache()) {
        prefill_input.input_params.clear_linear_attention_state();
      }
    }
    prefill_input.token_ids_host = torch::empty(
        {num_tokens},
        input.token_ids_host.options().pinned_memory(/*pinned_memory=*/true));
    int32_t* shifted_ids = prefill_input.token_ids_host.data_ptr<int32_t>();
    int64_t offset = 0;
    for (size_t row = 0; row < num_sequences; ++row) {
      const int32_t query_length = query_lengths[row];
      std::copy_n(token_ids.data() + offset + 1,
                  query_length - 1,
                  shifted_ids + offset);
      offset += query_length;
      shifted_ids[offset - 1] = extra_token_ids[row];
    }
    if (!has_next_tokens) {
      prefill_input.token_ids = safe_to(prefill_input.token_ids_host,
                                        prefill_input.positions.options(),
                                        /*non_blocking=*/true);
    }
    prefill_input.runtime.metadata_ready_event =
        prepare_stream_->record_event_or_sync();

    if (embeddings.defined() || has_next_tokens) {
      c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
      // CP shards must cache the same first token for overlap decode.
      maybe_broadcast_spec_tokens(next_tokens,
                                  input.sampling_params.sampling_mode());
      if (embeddings.defined()) {
        prefill_input.input_params.embedding.input_embedding =
            embeddings.clone();
      }
      if (has_next_tokens) {
        output.next_tokens_host =
            to_cpu_contiguous(next_tokens, /*dtype=*/torch::kInt64);
        const auto sampled_token_ids =
            tensor_slice<int64_t>(output.next_tokens_host);
        size_t replacement_idx = 0;
        for (int64_t i = 0; i < num_tokens; ++i) {
          if (shifted_ids[i] != -1) {
            continue;
          }
          CHECK_LT(replacement_idx, sampled_token_ids.size())
              << "not enough speculative replacement tokens";
          shifted_ids[i] =
              static_cast<int32_t>(sampled_token_ids[replacement_idx++]);
        }
        CHECK_EQ(replacement_idx, sampled_token_ids.size())
            << "unused speculative replacement tokens";
        prefill_input.token_ids = safe_to(prefill_input.token_ids_host,
                                          prefill_input.positions.options(),
                                          /*non_blocking=*/true);
      }
      CHECK(compute_stream_->wait_event(
          prefill_input.runtime.metadata_ready_event))
          << "failed to wait speculative metadata ready event";
      prefill_input.runtime.metadata_ready_event =
          compute_stream_->record_event_or_sync();
    }
  }

  Timer draft_timer;
  ForwardOutput draft_output =
      std::move(
          this->run_draft_forward(prefill_input,
                                  forward_inputs.draft_forward_inputs.front(),
                                  prepare_stream_.get()))
          .value();
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());

  if (input.sampling_params.num_sample_seqs() > 0) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    const auto instance_role = options_.instance_role();
    if (pd_draft_position_offset_ != 0 &&
        instance_role == InstanceRole::PREFILL) {
      // The PD prefill instance hands the first proposal to the decode
      // instance through the eagle draft input, not through the embedding
      // cache, so its selected hidden rows are not transported.
      output.sample_output.clear_embeddings();
    } else {
      this->write_target_prefill_context(input, output);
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
    output.sample_output.clear_embeddings();
  }

  if (pending_draft_context_) {
    output.retained_inputs.emplace_back(std::make_shared<PendingDraftContext>(
        std::move(*pending_draft_context_)));
    pending_draft_context_.reset();
  }
  finalize_forward(output, std::move(forward_inputs));

  return finalize_step_output(std::move(output));
}

void MTPWorkerImpl::cache_eagle_draft_input(const EmbeddingInput& embedding,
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

ForwardOutput MTPWorkerImpl::take_eagle_draft_output(
    const EmbeddingInput& embedding,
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

std::optional<ForwardOutput> MTPWorkerImpl::step_decode(
    const ForwardInput& raw_input) {
  CHECK(embedding_cache_ != nullptr) << "MTP embedding cache is not allocated";
  const auto& raw_params = raw_input.input_params;
  const auto& embedding = raw_params.embedding;
  const int32_t num_sequences = raw_params.meta.num_sequences;
  CHECK_EQ(embedding.embedding_ids.size(), static_cast<size_t>(num_sequences))
      << "MTP decode embedding ids must match sequence count";
  CHECK_EQ(embedding.request_ids.size(), embedding.embedding_ids.size())
      << "MTP decode request/embedding count mismatch";
  CHECK_GE(raw_input.token_ids_host.numel(), num_sequences)
      << "MTP decode token/state count mismatch";
  if (use_verified_draft_prefix_) {
    CHECK(raw_params.multi_block_tables.empty());
  }
  if (const auto& json_states = raw_input.json_object_states;
      !json_states.empty()) {
    CHECK_EQ(raw_input.sample_sequence_ids.size(), json_states.size())
        << "MTP JSON sequence ids must match grammar state rows";
    CHECK_EQ(embedding.embedding_ids.size(), json_states.size())
        << "MTP JSON embedding ids must match grammar state rows";
  }
  const auto graph_block_table_capacity =
      decode_graph_block_table_capacity(raw_input);
  // PD decode instances receive the first draft proposal carried from the
  // prefill instance instead of replaying the target context.
  const bool use_eagle_draft_input =
      pd_draft_position_offset_ != 0 && !raw_params.meta.is_graph_warmup;
  const bool use_prelaunched_first_draft =
      !use_eagle_draft_input && reuse_prelaunched_first_draft(raw_input);
  const auto& target_context = pending_target_context_;
  const bool matching_device_target_context =
      supports_combined_first_draft_ && target_context &&
      target_context->failed_sequence_indices_.empty() &&
      target_context->embedding_ids_ == embedding.embedding_ids &&
      target_context->request_ids_ == embedding.request_ids;
  const bool batch_context_ready =
      supports_combined_first_draft_ &&
      device_target_context_ready_for_batch(raw_input);
  const bool use_device_target_context =
      matching_device_target_context && batch_context_ready;
  // A carried PD proposal replaces both the replay and the host cache read,
  // so no decode-state correction is deferred for it.
  const bool defer_host_decode_update =
      !use_eagle_draft_input &&
      (use_device_target_context || use_prelaunched_first_draft);
  const bool validate_decode_states =
      defer_host_decode_update || !raw_params.meta.is_graph_warmup;
  ForwardInput input = raw_input.clone();
  if (graph_block_table_capacity || defer_host_decode_update ||
      !embedding.linear_state_ids.empty() ||
      impl_->get_causal_lm()->is_hybrid_linear_attention() ||
      (context_.get_model_args().index_n_heads() > 0 &&
       ModelConfig::is_python_model_impl(context_.get_model_impl()))) {
    snapshot_host_tensor(input.token_ids_host);
    snapshot_host_tensor(input.positions_host);
    auto& host = input.input_params.attention.host;
    snapshot_host_tensor(host.shared_full_block_table);
    snapshot_host_tensor(host.shared_full_slot_mapping);
    snapshot_host_tensor(host.block_tables);
    for (auto& table : input.input_params.multi_block_tables) {
      snapshot_host_tensor(table);
    }
  }
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  const auto& embedding_input = raw_input.input_params.embedding;
  auto& draft_embedding = input.input_params.embedding;
  draft_embedding.eagle_draft_input_ = {};
  draft_embedding.eagle_draft_input_indices_.clear();
  const SamplingMode draft_sampling_mode =
      options_.enable_probabilistic_draft()
          ? input.sampling_params.sampling_mode()
          : SamplingMode::GREEDY;
  const bool keep_draft_logits = draft_sampling_mode != SamplingMode::GREEDY &&
                                 !input.sampling_params.seeds().defined();
  const bool reuse_mtp_topk_state = layer::is_mtp_dsa_topk_reuse_enabled(
      draft_impl_->context_.get_model_args());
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
    } else if (supports_combined_first_draft_ && !batch_context_ready) {
      device_context_ready_embedding_ids_.clear();
      device_context_ready_request_ids_.clear();
    }
  }
  std::vector<ForwardOutput> draft_outputs;
  ForwardInput current_draft_input;
  ForwardInput target_decode_input;
  ForwardInputs forward_inputs;
  forward_inputs.draft_forward_inputs.resize(num_speculative_tokens);
  Timer draft_timer;

  // Under PD handoff the first proposal arrives with the request, so neither
  // the target decode history nor the replay of the first draft is needed.
  const bool prepare_first_draft =
      !use_eagle_draft_input && !use_prelaunched_first_draft;

  const auto resolve_host_decode_input = [&]() {
    if (use_device_target_context) {
      flush_pending_target_context();
    }
    auto states = embedding_cache_->read_decode_states(embedding.embedding_ids,
                                                       embedding.request_ids);
    if (validate_decode_states) {
      const auto token_ids = defer_host_decode_update
                                 ? Slice<int32_t>()
                                 : tensor_slice(input.token_ids_host);
      const bool allow_placeholder = enable_schedule_overlap();
      for (size_t i = 0; i < states.size(); ++i) {
        const auto& state = states[i];
        CHECK(state.valid) << "MTP decode missing target state, request_id="
                           << embedding.request_ids[i];
        if (!defer_host_decode_update) {
          const int32_t token_id = token_ids[i];
          CHECK(token_id == state.token_id ||
                (token_id < 0 && allow_placeholder))
              << "MTP decode target state token mismatch, request_id="
              << embedding.request_ids[i] << ", input=" << token_id
              << ", target=" << state.token_id;
        }
      }
    }
    if (defer_host_decode_update) {
      input.token_ids_host =
          torch::full_like(input.token_ids_host, /*fill_value=*/-1);
    }
    update_decode_step_input(input, states);
    correct_target_decode_positions(input);
    return states;
  };

  if (prepare_first_draft) {
    const auto last_states = use_device_target_context
                                 ? std::vector<EmbeddingCache::DecodeState>{}
                                 : resolve_host_decode_input();
    if (use_verified_draft_prefix_) {
      current_draft_input = prepare_draft_prefix(input, last_states);
    } else {
      prepare_stream_->wait_stream(*compute_stream_);
      current_draft_input = prepare_draft_extend_inputs(input, last_states);
      if (use_device_target_context) {
        c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
        prepare_draft_from_pending_target(
            current_draft_input, input.input_params, pd_draft_position_offset_);
      }
    }
  }

  draft_outputs.reserve(num_speculative_tokens);
  MtpTopkStatePtr mtp_topk_state;
  for (int32_t draft_idx = 0; draft_idx < num_speculative_tokens; ++draft_idx) {
    const bool is_final_draft = draft_idx == num_speculative_tokens - 1;
    if (is_final_draft && graph_block_table_capacity) {
      prepare_decode_graph_tasks_before_final_draft(input);
    }
    if (reuse_mtp_topk_state) {
      current_draft_input.input_params.mtp_topk_state = mtp_topk_state;
    }
    const bool first_draft = draft_idx == 0;
    const bool use_cached_draft = first_draft && use_eagle_draft_input;
    if (use_cached_draft) {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      draft_outputs.emplace_back(
          take_eagle_draft_output(embedding_input, keep_draft_logits));
    } else if (use_prelaunched_first_draft && first_draft) {
      auto& pending = *pending_draft_context_;
      forward_inputs.draft_forward_inputs.front() =
          std::move(pending.prepared_input);
      draft_outputs.emplace_back(std::move(pending.output));
      pending_draft_context_.reset();
    } else {
      auto draft_output = this->run_draft_forward(
          current_draft_input, forward_inputs.draft_forward_inputs[draft_idx]);
      CHECK(draft_output.has_value())
          << "draft output is empty in speculative step";
      draft_outputs.emplace_back(std::move(*draft_output));
    }

    ForwardOutput& draft_output = draft_outputs.back();
    SampleOutput& draft_sample = draft_output.sample_output;
    CHECK_EQ(draft_sample.next_tokens.numel(), num_sequences)
        << "draft token count must match num_sequences";
    if (!is_final_draft) {
      check_draft_input_embedding(draft_sample.embeddings, /*phase=*/"decode");
    }

    if (defer_host_decode_update && first_draft) {
      // Wait for host state after draft 0 is queued to keep the wait off the
      // NPU critical path.
      resolve_host_decode_input();
    }

    if (is_final_draft) {
      target_decode_input =
          prepare_decode_inputs(input, graph_block_table_capacity);
    } else {
      current_draft_input = prepare_draft_inputs(input, draft_idx);
    }

    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    if (reuse_mtp_topk_state && !is_final_draft) {
      const auto& state = draft_output.mtp_topk_state;
      const auto& draft_sampling_params =
          forward_inputs.draft_forward_inputs[draft_idx].sampling_params;
      const int64_t num_seqs =
          state == nullptr ? 0 : draft_sampling_params.num_sample_seqs();
      if (num_seqs != 0 && state->num_rows() != num_seqs) {
        const auto& selected_indices = draft_sampling_params.logits_indices();
        if (selected_indices.device().is_cpu()) {
          CHECK_GT(state->num_rows(), selected_indices.max().item<int64_t>())
              << "MTP selected top-k index exceeds top-k rows.";
        }
        const auto index = selected_indices
                               .to(torch::dtype(/*dtype=*/torch::kLong)
                                       .device(state->device()))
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
      // The carried proposal was already broadcast by the prefill instance.
      maybe_broadcast_spec_tokens(draft_sample.next_tokens,
                                  draft_sampling_mode);
    }
    this->draft_vocab_.draft_id_to_target_id(draft_sample.next_tokens,
                                             &draft_output.logits);
    draft_sample.next_tokens = draft_sample.next_tokens.flatten();
    if (!is_final_draft) {
      current_draft_input.token_ids_host = torch::Tensor();
      current_draft_input.token_ids =
          draft_sample.next_tokens.to(current_draft_input.token_ids.options(),
                                      /*non_blocking=*/true);
      current_draft_input.runtime.device_tensors_ready = true;
      current_draft_input.input_params.embedding.input_embedding =
          draft_sample.embeddings;
    }
  }
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());
  return run_validate(input,
                      draft_outputs,
                      std::move(target_decode_input),
                      std::move(forward_inputs));
}

std::optional<ForwardOutput> MTPWorkerImpl::run_validate(
    const ForwardInput& input,
    const std::vector<ForwardOutput>& draft_outputs,
    ForwardInput&& target_decode_input,
    ForwardInputs&& forward_inputs) {
  Timer target_timer;
  const bool has_json = !input.json_object_states.empty();
  const int32_t num_val_tokens = options_.num_speculative_tokens() + 1;

  std::vector<torch::Tensor> draft_token_steps;
  draft_token_steps.reserve(draft_outputs.size());
  std::vector<torch::Tensor> draft_logits_by_step;
  torch::Tensor draft_token_ids;
  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    CHECK(compute_stream_->wait_event(
        target_decode_input.runtime.metadata_ready_event))
        << "failed to wait speculative metadata ready event";
    target_decode_input.runtime.metadata_ready_event.reset();

    for (const ForwardOutput& draft_output : draft_outputs) {
      draft_token_steps.push_back(draft_output.sample_output.next_tokens);
    }

#if defined(USE_NPU)
    const bool use_fused_decode_token_update =
        target_decode_input.input_params.graph.input_tokens_override.defined();
#else
    constexpr bool use_fused_decode_token_update = false;
#endif
    draft_token_ids = !use_fused_decode_token_update || has_json
                          ? torch::stack(draft_token_steps, /*dim=*/1)
                          : torch::Tensor();
    if (has_json) {
      target_decode_input.sampling_params.filter_bitmask() =
          build_json_object_filter_bitmask(
              detail::replay_draft_states(input.json_object_states,
                                          draft_token_ids),
              device_);
    }

    if (use_fused_decode_token_update) {
#if defined(USE_NPU)
      if (!graph_token_ids_.defined()) {
        const int64_t capacity = std::max<int64_t>(
            /*a=*/8,
            static_cast<int64_t>(options_.max_seqs_per_batch()) *
                num_val_tokens);
        graph_token_ids_ =
            torch::empty({capacity}, target_decode_input.token_ids.options());
      }
      kernel::npu::tilelang::pack_uniform_decode_tokens(
          target_decode_input.token_ids, draft_token_steps, graph_token_ids_);
      target_decode_input.token_ids = graph_token_ids_.narrow(
          /*dim=*/0, /*start=*/0, target_decode_input.token_ids.numel());
      target_decode_input.input_params.graph.input_tokens_override =
          target_decode_input.token_ids;
#endif
    } else {
      this->prepare_verify_token_ids(target_decode_input, draft_token_ids);
    }

    if (draft_outputs.front().logits.defined()) {
      draft_logits_by_step.reserve(draft_outputs.size());
      for (const ForwardOutput& draft_output : draft_outputs) {
        draft_logits_by_step.emplace_back(draft_output.logits);
      }
    }
  }
  auto target_output = this->run_target_forward(
      target_decode_input, forward_inputs.target_forward_input);
  const auto& target_hidden_states = target_output.sample_output.embeddings;
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              target_timer.elapsed_seconds());

  const int32_t batch_size = input.input_params.meta.num_sequences;

  // PD decode instances extend the accepted state after verification instead
  // of reusing a prelaunched first draft built from the target replay.
  const bool extend_after_verify = pd_draft_position_offset_ != 0 &&
                                   !input.input_params.meta.is_graph_warmup;
  std::optional<ForwardInput> next_first_draft_input;
  if (!extend_after_verify && can_prelaunch_next_first_draft(input)) {
    next_first_draft_input.emplace(
        prepare_draft_extend_inputs(input, {}, /*advance_step=*/true));
  }

  const bool retain_device_context =
      supports_combined_first_draft_ || use_verified_draft_prefix_;
  const bool has_min_token_positions =
      input.sampling_params.min_token_positions().defined();
  const bool is_vlm = input.has_multimodal();
  torch::Tensor first_positions;
  if (retain_device_context || (has_min_token_positions && !is_vlm)) {
    first_positions =
        target_decode_input.positions.view({batch_size, num_val_tokens})
            .select(/*dim=*/1, /*index=*/0);
  }
  torch::Tensor request_kv_seq_lens;
  if (retain_device_context || (has_min_token_positions && is_vlm)) {
    request_kv_seq_lens =
        target_decode_input.input_params.attention.device.kv_seq_lens;
  }

  SampleOutput val_output;
  {
    AUTO_COUNTER(speculative_execution_latency_seconds_validation);
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    SamplingParameters verify_params = input.sampling_params;
    if (has_min_token_positions) {
      // Overlap can leave the scheduler's generated count behind accepted
      // tokens. Use the corrected target positions; rejection sampling applies
      // the candidate and bonus offsets within each verify row.
      if (is_vlm) {
        // mRoPE coordinates cannot count committed text and visual tokens.
        verify_params.min_tokens_remaining() =
            verify_params.min_token_positions() -
            (request_kv_seq_lens - num_val_tokens);
      } else {
        verify_params.min_tokens_remaining() =
            verify_params.min_token_positions() - first_positions;
      }
    }
    if (target_decode_input.sampling_params.filter_bitmask().defined()) {
      verify_params.filter_bitmask() =
          target_decode_input.sampling_params.filter_bitmask();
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

  torch::Tensor accepted_tokens_host =
      acquire_accepted_tokens_host_buffer(val_output.next_tokens);
  torch::Tensor base_positions;
  torch::Tensor base_kv_seq_lens;
  StreamEventPtr target_context_ready_event;
  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();

    maybe_broadcast_spec_tokens(val_output.next_tokens,
                                input.sampling_params.sampling_mode());

    if (retain_device_context) {
      base_positions = use_verified_draft_prefix_
                           ? clone_contiguous_detached_tensor(first_positions)
                           : first_positions.contiguous();
      base_kv_seq_lens = request_kv_seq_lens - (num_val_tokens - 1);
    }

    if (use_verified_draft_prefix_) {
      const auto& params = target_decode_input.input_params;
      const auto& embedding = params.embedding;
      const int64_t num_prefix_requests = embedding.embedding_ids.size();
      // The verifier output pool can reuse token and hidden-state storage.
      const auto& verified_tokens = val_output.next_tokens;
      const auto tokens = verified_tokens.scalar_type() == torch::kInt
                              ? verified_tokens.clone()
                              : verified_tokens.to(/*dtype=*/torch::kInt,
                                                   /*non_blocking=*/true);
      const auto hidden = target_hidden_states.clone();
      for (int64_t row = 0; row < num_prefix_requests; ++row) {
        draft_prefix_contexts_.insert_or_assign(
            embedding.embedding_ids[row],
            DraftPrefixContext{
                .request_id = embedding.request_ids[row],
                .tokens = tokens.select(/*dim=*/0, row),
                .hidden = hidden.select(/*dim=*/0, row),
                .base_position = base_positions.select(/*dim=*/0, row),
                .base_kv_seq_len = base_kv_seq_lens.select(/*dim=*/0, row),
                .host_kv_upper_bound = params.attention.host.kv_seq_lens[row],
            });
      }
    }

    accepted_tokens_host.copy_(val_output.next_tokens,
                               /*non_blocking=*/true);
    target_context_ready_event = compute_stream_->record_event_or_sync();
  }
  std::vector<size_t> failed_sequence_indices;
  if (has_json) {
    CHECK(target_context_ready_event == nullptr ||
          target_context_ready_event->synchronize())
        << "failed to wait for accepted MTP tokens before JSON replay";
    target_context_ready_event.reset();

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
    failed_sequence_indices.reserve(failed_sequence_ids.size());
    for (size_t sequence_index = 0;
         sequence_index < input.sample_sequence_ids.size();
         ++sequence_index) {
      if (failed_sequence_ids.contains(
              input.sample_sequence_ids[sequence_index])) {
        failed_sequence_indices.emplace_back(sequence_index);
      }
    }
    CHECK_EQ(failed_sequence_indices.size(), failed_sequence_ids.size())
        << "MTP JSON errors must reference sampled rows in the current batch";
  }
  const auto& verify_embedding = input.input_params.embedding;
  if (use_verified_draft_prefix_) {
    for (const size_t row : failed_sequence_indices) {
      draft_prefix_contexts_.erase(verify_embedding.embedding_ids[row]);
    }
  }
  if (extend_after_verify) {
    // PD decode extends the accepted state from the host cache: the first
    // proposal carried by the request has already been consumed, so the next
    // draft is produced after verification rather than prelaunched.
    Timer draft_timer;
    CHECK(target_context_ready_event == nullptr ||
          target_context_ready_event->synchronize())
        << "failed to wait for pending MTP target context";
    target_context_ready_event.reset();
    embedding_cache_->write_target_context(verify_embedding.embedding_ids,
                                           verify_embedding.request_ids,
                                           accepted_tokens_host,
                                           target_hidden_states,
                                           failed_sequence_indices);

    ForwardInput extend_input;
    if (use_verified_draft_prefix_) {
      extend_input = prepare_draft_prefix(input, {});
    } else {
      const auto states = embedding_cache_->read_decode_states(
          verify_embedding.embedding_ids, verify_embedding.request_ids);
      auto extend_source = input.clone();
      auto& host = extend_source.input_params.attention.host;
      extend_source.positions_host = input.positions_host.clone();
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
      extend_input = prepare_draft_extend_inputs(extend_source, states);
    }

    auto draft_output_opt = this->run_draft_forward(
        extend_input, forward_inputs.draft_forward_inputs.front());
    auto& draft_output = draft_output_opt.value();
    auto& sample = draft_output.sample_output;
    {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      maybe_broadcast_spec_tokens(sample.next_tokens,
                                  extend_input.sampling_params.sampling_mode());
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
      cache_eagle_draft_input(verify_embedding,
                              {std::move(sample.next_tokens),
                               std::move(sample.embeddings),
                               options_.enable_probabilistic_draft()
                                   ? std::move(draft_output.logits)
                                   : torch::Tensor()},
                              std::move(mtp_topk_state));
      for (const size_t batch_index : failed_sequence_indices) {
        const auto id = verify_embedding.embedding_ids[batch_index];
        eagle_draft_inputs_.erase(id);
        draft_prefix_contexts_.erase(id);
      }
    }
    COUNTER_ADD(speculative_execution_latency_seconds_draft,
                draft_timer.elapsed_seconds());
  }

  if (enable_schedule_overlap()) {
    if (extend_after_verify) {
      // The host context was already published above; the target decode
      // inputs are retained until the queued work consumes them.
      target_output.ready_event = target_context_ready_event;
      target_output.inputs_consumed_event_ =
          compute_stream_->record_event_or_sync();
    } else {
      const auto& pending =
          pending_target_context_.emplace(PendingTargetContext{
              .embedding_ids_ = std::move(verify_embedding.embedding_ids),
              .request_ids_ = std::move(verify_embedding.request_ids),
              .tokens_ = val_output.next_tokens,
              .hidden_ = target_hidden_states,
              .positions_ = std::move(base_positions),
              .kv_seq_lens_ = std::move(base_kv_seq_lens),
              .accepted_tokens_host_ = std::move(accepted_tokens_host),
              .failed_sequence_indices_ = std::move(failed_sequence_indices),
              .ready_event_ = target_context_ready_event,
          });
      target_output.next_tokens_host = pending.accepted_tokens_host_;
      if (next_first_draft_input) {
        c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
        prepare_draft_from_pending_target(*next_first_draft_input,
                                          input.input_params);
        submit_pending_first_draft(input.input_params.parallel,
                                   *next_first_draft_input);
      }
      target_output.ready_event = std::move(target_context_ready_event);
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

torch::Tensor MTPWorkerImpl::acquire_accepted_tokens_host_buffer(
    const torch::Tensor& accepted_tokens) {
  const int64_t required_capacity = accepted_tokens.numel();
  CHECK_GT(required_capacity, 0) << "accepted tokens must not be empty";
  const torch::ScalarType dtype = accepted_tokens.scalar_type();
  if (enable_schedule_overlap()) {
    constexpr size_t kHostPoolCapacity = 4;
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

bool MTPWorkerImpl::device_target_context_ready_for_batch(
    const ForwardInput& input) const {
  return device_context_ready_embedding_ids_ ==
             input.input_params.embedding.embedding_ids &&
         device_context_ready_request_ids_ ==
             input.input_params.embedding.request_ids;
}

void MTPWorkerImpl::flush_pending_target_context() {
  if (!pending_target_context_) {
    return;
  }
  PendingTargetContext pending = std::move(*pending_target_context_);
  pending_target_context_.reset();
  CHECK(pending.ready_event_ == nullptr || pending.ready_event_->synchronize())
      << "failed to wait for pending MTP target context";
  embedding_cache_->write_target_context(pending.embedding_ids_,
                                         pending.request_ids_,
                                         pending.accepted_tokens_host_,
                                         pending.hidden_,
                                         pending.failed_sequence_indices_);
}

ForwardInput MTPWorkerImpl::prepare_draft_prefix(
    const ForwardInput& input,
    const std::vector<EmbeddingCache::DecodeState>& bootstrap_states) {
  c10::StreamGuard prepare_guard = prepare_stream_->set_stream_guard();
  const DecodeBatchContext batch_context = make_decode_batch_context(input);
  const auto& embedding = input.input_params.embedding;
  const int32_t batch_size = batch_context.num_requests;
  const int32_t width = options_.num_speculative_tokens() + 1;
  const int32_t block_size = logical_block_size();
  std::vector<torch::Tensor> tokens(batch_size), hidden(batch_size),
      positions(batch_size), kv_lengths(batch_size);
  ForwardInput draft_input =
      make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
  prepare_draft_sampling(options_.enable_probabilistic_draft(),
                         draft_input.sampling_params);
  draft_input.runtime.metadata_ready_event.reset();
  {
    auto& params = draft_input.input_params;
    params.mtp_topk_state.reset();
    const int64_t kv_capacity = std::min<int64_t>(
        static_cast<int64_t>(batch_context.block_table_stride) * block_size,
        std::numeric_limits<int32_t>::max());
    DecodeBuildBuffers buffers;
    const int32_t token_count = batch_size * width;
    prepare_decode_buffers(buffers,
                           batch_context,
                           static_cast<size_t>(token_count),
                           /*emit_block_tables=*/false);
    buffers.out_q_seq_lens.assign(batch_size, width);
    buffers.out_kv_seq_lens.reserve(batch_size);
    for (int32_t seq_id = 0; seq_id < batch_size; ++seq_id) {
      const int64_t raw_kv_seq_len = batch_context.kv_seq_lens[seq_id];
      CHECK_GT(raw_kv_seq_len, 0);
      int64_t cached_upper = 0;
      const auto found =
          draft_prefix_contexts_.find(embedding.embedding_ids[seq_id]);
      if (found != draft_prefix_contexts_.end() &&
          found->second.request_id == embedding.request_ids[seq_id]) {
        const auto& prefix = found->second;
        cached_upper = prefix.host_kv_upper_bound;
        tokens[seq_id] = prefix.tokens;
        hidden[seq_id] = prefix.hidden;
        positions[seq_id] = prefix.base_position;
        kv_lengths[seq_id] = prefix.base_kv_seq_len;
      } else {
        CHECK(!bootstrap_states.empty())
            << "Verifier-conditioned draft prefix is missing verifier context";
        CHECK(input.input_params.meta.is_graph_warmup ||
              batch_context.positions[seq_id] > 0)
            << "Draft prefix bootstrap requires the preceding target position";
      }
      const int64_t host_upper =
          std::max(raw_kv_seq_len + width - 1, cached_upper);
      CHECK_LE(host_upper, kv_capacity)
          << "Verifier-conditioned draft prefix exceeds the reserved KV "
             "capacity";
      buffers.out_kv_seq_lens.emplace_back(host_upper);
      for (int32_t row = 0; row < width; ++row) {
        DecodeTokenInput token_input;
        token_input.req_id = seq_id;
        token_input.position_offset = row;
        append_decode_token(batch_context, token_input, block_size, buffers);
      }
    }
    build_decode_input(draft_input, buffers);
    CHECK(params.attention.device.block_tables.defined());
    CHECK_EQ(params.attention.device.block_tables.size(/*dim=*/0), batch_size);
    scale_parallel_token_counts(params.parallel, width);
    draft_input.runtime.metadata_ready_event =
        prepare_stream_->record_event_or_sync();
  }

  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  CHECK(compute_stream_->wait_event(draft_input.runtime.metadata_ready_event))
      << "failed to wait speculative metadata ready event";
  draft_input.runtime.metadata_ready_event.reset();
  const auto token_options =
      input.token_ids.options().dtype(/*dtype=*/torch::kInt);
  for (int32_t row = 0; row < batch_size; ++row) {
    if (tokens[row].defined()) {
      continue;
    }
    const auto& state = bootstrap_states[row];
    auto row_tokens = torch::full({width}, -1, token_options);
    row_tokens.select(/*dim=*/0, /*index=*/0)
        .fill_(std::max(batch_context.token_ids[row], /*b=*/0));
    const torch::Tensor source_hidden =
        state.embedding.defined() ? state.embedding : embedding_placeholder_;
    auto row_hidden = torch::zeros({width, source_hidden.numel()},
                                   source_hidden.options().device(device_));
    row_hidden.select(/*dim=*/0, /*index=*/0)
        .copy_(source_hidden.reshape({-1}), /*non_blocking=*/true);
    tokens[row] = std::move(row_tokens);
    hidden[row] = std::move(row_hidden);
    positions[row] =
        torch::full({},
                    std::max(batch_context.positions[row] - 1, /*b=*/0),
                    input.positions.options());
    kv_lengths[row] =
        torch::full({},
                    std::max(batch_context.kv_seq_lens[row] - 1, /*b=*/1),
                    input.positions.options());
  }
  const torch::Tensor verifier_tokens = torch::stack(tokens);
  const torch::Tensor verifier_hidden = torch::stack(hidden);
  const torch::Tensor verifier_positions = torch::stack(positions);
  const torch::Tensor verifier_kv_seq_lens = torch::stack(kv_lengths);
  const auto& attention = draft_input.input_params.attention.device;
  draft_input.input_params.embedding.input_embedding =
      verifier_hidden.flatten(/*start_dim=*/0, /*end_dim=*/1);

#if defined(USE_NPU)
  auto prepared = kernel::npu::try_mtp_prepare_draft_prefix(
      verifier_tokens,
      verifier_positions,
      verifier_kv_seq_lens,
      attention.block_tables,
      block_size,
      attention.shared_full_block_table);
  if (prepared.has_value()) {
    set_draft_device_tensors(
        draft_input,
        {.token_ids_ = std::move(prepared->token_ids),
         .positions_ = std::move(prepared->positions),
         .kv_seq_lens_ = std::move(prepared->kv_seq_lens),
         .cache_slots_ = std::move(prepared->cache_slots),
         .shared_cache_slots_ = std::move(prepared->shared_cache_slots)});
    draft_input.sampling_params.logits_indices() =
        std::move(prepared->logits_indices);
    draft_input.runtime.metadata_ready_event =
        compute_stream_->record_event_or_sync();
    return draft_input;
  }
#endif

  const torch::Tensor offsets = torch::arange(
      width, verifier_tokens.options().dtype(/*dtype=*/torch::kLong));
  const torch::Tensor prefix_positions =
      verifier_positions.to(/*dtype=*/torch::kLong).view({batch_size, 1}) +
      offsets;
  const torch::Tensor prefix_kv_lengths =
      verifier_kv_seq_lens.to(/*dtype=*/torch::kLong).view({batch_size, 1}) +
      offsets;
  const torch::Tensor cache_positions = prefix_kv_lengths - 1;
  auto [cache_slots, shared_cache_slots] =
      decode_cache_slots(attention.block_tables,
                         attention.shared_full_block_table,
                         cache_positions,
                         block_size);
  set_draft_device_tensors(
      draft_input,
      {.token_ids_ = verifier_tokens.clamp_min(/*min=*/0).flatten().to(
           draft_input.token_ids.options()),
       .positions_ =
           prefix_positions.flatten().to(draft_input.positions.options()),
       .kv_seq_lens_ = prefix_kv_lengths.select(/*dim=*/1, width - 1)
                           .to(attention.kv_seq_lens.options()),
       .cache_slots_ = std::move(cache_slots),
       .shared_cache_slots_ = std::move(shared_cache_slots)});
  const torch::Tensor lengths =
      verifier_tokens.ge(/*other=*/0)
          .sum(/*dim=*/1, /*keepdim=*/false, /*dtype=*/torch::kLong);
  draft_input.sampling_params.logits_indices() =
      (torch::arange(batch_size, lengths.options()) * width + lengths - 1)
          .to(/*dtype=*/torch::kInt);
  draft_input.runtime.metadata_ready_event =
      compute_stream_->record_event_or_sync();
  return draft_input;
}

void MTPWorkerImpl::prepare_draft_from_pending_target(
    ForwardInput& draft_input,
    const ModelParams& source,
    int32_t draft_position_offset) {
  const auto& verifier = *pending_target_context_;
  CHECK_EQ(verifier.tokens_.dim(), 2);
  const int64_t batch_size = verifier.tokens_.size(/*dim=*/0);
  const int64_t width = verifier.tokens_.size(/*dim=*/1);
  CHECK_GT(width, 0);
  CHECK_GE(verifier.positions_.numel(), batch_size);
  CHECK_GE(verifier.kv_seq_lens_.numel(), batch_size);
  CHECK_EQ(verifier.hidden_.dim(), 3);
  CHECK_EQ(verifier.hidden_.size(/*dim=*/0), batch_size);
  const int32_t block_size = logical_block_size();
  const auto& source_attention = source.attention.device;
  const bool use_block_tables = source.multi_block_tables.empty();
  CHECK(!use_block_tables || source_attention.block_tables.defined())
      << "invalid block tables for MTP draft preparation";
  CHECK(compute_stream_->wait_event(draft_input.runtime.metadata_ready_event))
      << "failed to wait speculative metadata ready event";
  draft_input.runtime.metadata_ready_event.reset();

#if defined(USE_NPU)
  if (use_block_tables) {
    auto output = kernel::npu::try_mtp_prepare_next_draft(
        verifier.tokens_,
        verifier.hidden_,
        embedding_placeholder_,
        verifier.positions_,
        verifier.kv_seq_lens_,
        source_attention.block_tables,
        block_size,
        source_attention.shared_full_block_table,
        draft_position_offset);
    if (output.has_value()) {
      set_draft_device_tensors(
          draft_input,
          {.token_ids_ = std::move(output->token_ids),
           .positions_ = std::move(output->positions),
           .kv_seq_lens_ = std::move(output->kv_seq_lens),
           .cache_slots_ = std::move(output->cache_slots),
           .shared_cache_slots_ = std::move(output->shared_cache_slots)});
      draft_input.input_params.embedding.input_embedding =
          std::move(output->embeddings);
      return;
    }
  }
#endif

  const auto accepted_lengths = verifier.tokens_.ge(/*other=*/0).sum(/*dim=*/1);
  const auto extend_offsets =
      torch::arange(/*start=*/-1, /*end=*/1, accepted_lengths.options());
  const auto draft_indices =
      ((accepted_lengths - 1).unsqueeze(/*dim=*/1) + extend_offsets)
          .clamp_min(/*min=*/0);
  const auto next_positions =
      verifier.positions_.flatten()
          .slice(/*dim=*/0, /*start=*/0, /*end=*/batch_size)
          .to(/*dtype=*/torch::kLong) +
      accepted_lengths + draft_position_offset;
  const auto next_kv_seq_lens =
      verifier.kv_seq_lens_.flatten()
          .slice(/*dim=*/0, /*start=*/0, /*end=*/batch_size)
          .to(/*dtype=*/torch::kLong) +
      accepted_lengths + draft_position_offset;
  const auto all_draft_accepted = accepted_lengths.eq(width);

  const auto draft_embeddings = verifier.hidden_.gather(
      /*dim=*/1,
      draft_indices.unsqueeze(/*dim=*/2).expand(
          {-1, -1, verifier.hidden_.size(/*dim=*/2)}));
  const auto gathered_previous_embeddings =
      draft_embeddings.select(/*dim=*/1, /*index=*/0);
  const auto previous_embeddings = torch::where(
      accepted_lengths.gt(/*other=*/1).view({batch_size, 1}),
      gathered_previous_embeddings,
      embedding_placeholder_.expand_as(gathered_previous_embeddings));
  const torch::Tensor positions =
      next_positions.unsqueeze(/*dim=*/1) + extend_offsets;
  // On rejection, redirect the shape-stabilizing repair row to a future
  // scratch position so it cannot overwrite valid draft KV state.
  const torch::Tensor current_cache_positions = next_kv_seq_lens - 1;
  const torch::Tensor previous_cache_positions =
      torch::where(all_draft_accepted,
                   current_cache_positions - 1,
                   current_cache_positions + 1);
  torch::Tensor cache_positions =
      torch::stack({previous_cache_positions, current_cache_positions},
                   /*dim=*/1);
  auto [cache_slots, shared_cache_slots] = decode_cache_slots(
      use_block_tables ? source_attention.block_tables : torch::Tensor(),
      source_attention.shared_full_block_table,
      cache_positions,
      block_size);
  set_draft_device_tensors(
      draft_input,
      {.token_ids_ = verifier.tokens_.gather(/*dim=*/1, draft_indices)
                         .flatten()
                         .to(draft_input.token_ids.options()),
       .positions_ = positions.flatten().to(draft_input.positions.options()),
       .kv_seq_lens_ = (next_kv_seq_lens.unsqueeze(/*dim=*/1) + extend_offsets)
                           .flatten()
                           .to(draft_input.input_params.attention.device
                                   .kv_seq_lens.options()),
       .cache_slots_ = std::move(cache_slots),
       .shared_cache_slots_ = std::move(shared_cache_slots)});
  draft_input.input_params.embedding.input_embedding =
      torch::stack({previous_embeddings,
                    draft_embeddings.select(/*dim=*/1, /*index=*/1)},
                   /*dim=*/1)
          .flatten(/*start_dim=*/0, /*end_dim=*/1);
}

bool MTPWorkerImpl::can_prelaunch_next_first_draft(
    const ForwardInput& input) const {
  return !use_verified_draft_prefix_ && supports_combined_first_draft_ &&
         input.json_object_states.empty() &&
         input.json_object_state_snapshots.empty() &&
         device_target_context_ready_for_batch(input);
}

void MTPWorkerImpl::submit_pending_first_draft(
    const ParallelInput& target_parallel,
    const ForwardInput& draft_input) {
  CHECK(!pending_draft_context_.has_value())
      << "MTP first-draft prelaunch was not consumed";
  auto& pending = pending_draft_context_.emplace();
  pending.dp_global_token_nums = target_parallel.dp_global_token_nums;
  pending.raw_dp_global_token_nums = target_parallel.raw_dp_global_token_nums;

  auto output = this->run_draft_forward(draft_input, pending.prepared_input);
  CHECK(output.has_value()) << "failed to prelaunch next MTP first draft";
  pending.output = std::move(*output);
}

bool MTPWorkerImpl::reuse_prelaunched_first_draft(const ForwardInput& input) {
  if (!pending_draft_context_) {
    return false;
  }
  const auto& pending = *pending_draft_context_;
  const auto& prepared = pending.prepared_input.input_params;
  const auto& params = input.input_params;
  const auto& parallel = params.parallel;
  if (params.meta.batch_forward_type.is_decode() &&
      prepared.embedding.embedding_ids == params.embedding.embedding_ids &&
      prepared.embedding.request_ids == params.embedding.request_ids &&
      pending.dp_global_token_nums == parallel.dp_global_token_nums &&
      prepared.parallel.dp_global_sequence_nums ==
          parallel.dp_global_sequence_nums &&
      pending.raw_dp_global_token_nums == parallel.raw_dp_global_token_nums) {
    return true;
  }

  // A stale draft still owns buffers referenced by the queued forward.
  const int32_t ret = compute_stream_->synchronize();
  CHECK_EQ(ret, 0) << "failed to drain stale MTP draft prelaunch";
  pending_draft_context_.reset();
  return false;
}

ForwardInput MTPWorkerImpl::prepare_decode_inputs(
    const ForwardInput& input,
    std::optional<int64_t> graph_block_table_capacity) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  ForwardInput target_decode_input = input.clone();
  target_decode_input.json_object_states.clear();
  target_decode_input.json_object_state_snapshots.clear();
  target_decode_input.runtime.metadata_ready_event.reset();
  target_decode_input.skip_sampling_for_logits_only = true;
  auto& input_params = target_decode_input.input_params;
  input_params.attn_metadata.reset();
  input_params.embedding.input_embedding = torch::Tensor();
  const int32_t num_sequences = input_params.meta.num_sequences;
  const int32_t num_val_tokens = options_.num_speculative_tokens() + 1;
  const int32_t total_num_val_tokens = num_sequences * num_val_tokens;
  const int32_t logical_block_size = this->logical_block_size();
#if defined(USE_NPU)
  const auto& linear_state_ids = input_params.embedding.linear_state_ids;
  const bool pack_linear_state_ids =
      !linear_state_ids.empty() &&
      ModelConfig::is_python_model_impl(context_.get_model_impl());
  if (pack_linear_state_ids) {
    CHECK_EQ(linear_state_ids.size(), static_cast<size_t>(num_sequences));
  }
#endif
  DecodeBuildBuffers buf =
      expand_decode_inputs(input, num_val_tokens, logical_block_size);

  const bool has_request_state = impl_->has_request_state_cache();
  if (!graph_block_table_capacity) {
    input_params.graph.input_tokens_override.reset();
    set_token_position_tensors(target_decode_input, buf);
  }
  build_decode_metadata(input_params, buf);

  auto& decode_sampling_params = target_decode_input.sampling_params;
  clear_all_sampling_fields(decode_sampling_params);
  auto& validate_indices = decode_sampling_params.logits_indices();
#if defined(USE_NPU)
  if (graph_block_table_capacity &&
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
  const bool uses_recurrent_state =
      !input_params.embedding.linear_state_ids.empty() ||
      impl_->get_causal_lm()->is_hybrid_linear_attention() || has_request_state;
  if (graph_block_table_capacity || uses_recurrent_state) {
    accepted_prefix_lengths = read_accepted_prefix_lengths(input.input_params);
    input_params.num_accepted_tokens_host.assign(
        accepted_prefix_lengths.begin(), accepted_prefix_lengths.end());
    if (!graph_block_table_capacity) {
      input_params.num_accepted_tokens = torch::tensor(
          accepted_prefix_lengths, target_decode_input.token_ids.options());
    }
  }

#if defined(USE_NPU)
  auto& block_tables = input_params.attention.host.block_tables;
  if (!block_tables.defined()) {
    const int64_t block_table_capacity =
        graph_block_table_capacity
            ? *graph_block_table_capacity
            : npu::decode_block_table_capacity(
                  impl_->context_.get_model_args().max_position_embeddings(),
                  logical_block_size);
    const int64_t row_capacity =
        std::max(num_sequences, options_.max_seqs_per_batch());
    auto& control_block_tables = decode_control_block_table_buffer_;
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
  if (graph_block_table_capacity) {
    AttentionInputView attention(input_params.attention);
    attention.attention_host_buffer = decode_graph_attention_host_buffer_;
    attention.attention_device_buffer = decode_graph_attention_device_buffer_;
    attention.attention_buffer_capacity =
        decode_graph_attention_host_buffer_.defined()
            ? decode_graph_attention_host_buffer_.numel()
            : 0;
    attention.attention_buffer_owner = decode_graph_attention_buffer_owner_;

    auto pad_table = [graph_block_table_capacity](torch::Tensor& table,
                                                  int32_t padding_page) {
      const int64_t missing_columns =
          *graph_block_table_capacity - table.size(/*dim=*/1);
      if (missing_columns > 0) {
        table = torch::constant_pad_nd(
            table, /*pad=*/{0, missing_columns}, padding_page);
      }
    };
    pad_table(attention.host.block_tables, /*padding_page=*/0);
    if (attention.host.shared_full_block_table.defined()) {
      pad_table(attention.host.shared_full_block_table,
                attention.host.shared_full_read_padding_page);
    }
    const std::vector<PackedAttentionIntInput> packed_inputs = {
        {&buf.out_token_ids,
         &target_decode_input.token_ids_host,
         &target_decode_input.token_ids},
        {&buf.out_positions,
         &target_decode_input.positions_host,
         &target_decode_input.positions},
        {&accepted_prefix_lengths, nullptr, &input_params.num_accepted_tokens}};
    const bool initialize = !attention.attention_host_buffer.defined();
    attention.rebuild_device_buffer(
        device_,
        packed_inputs,
        initialize ? AttentionBufferReusePolicy::GROWABLE
                   : AttentionBufferReusePolicy::FIXED_CAPACITY);
    if (initialize) {
      const uint64_t capacity =
          attention.attention_buffer_bytes *
          util::ceil_div(options_.max_seqs_per_batch(), num_sequences);
      if (capacity > attention.attention_buffer_capacity) {
        attention.reserve_device_buffer_capacity(capacity, device_);
        attention.rebuild_device_buffer(
            device_,
            packed_inputs,
            /*reuse_policy=*/AttentionBufferReusePolicy::FIXED_CAPACITY);
      }
    }
    decode_graph_attention_host_buffer_ = attention.attention_host_buffer;
    decode_graph_attention_device_buffer_ = attention.attention_device_buffer;
    input_params.graph.input_tokens_override = target_decode_input.token_ids;
  } else {
    std::vector<PackedAttentionIntInput> extra_int_inputs;
    if (pack_linear_state_ids) {
      extra_int_inputs.push_back(
          {&linear_state_ids,
           nullptr,
           &input_params.embedding.linear_state_indices});
    }
    AttentionInputView(input_params.attention)
        .rebuild_device_buffer(device_, extra_int_inputs);
  }
#else
  input_params.attention.rebuild_device_buffer(device_);
#endif
  target_decode_input.runtime.device_tensors_ready = true;
  target_decode_input.runtime.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
  return target_decode_input;
}

void MTPWorkerImpl::prepare_decode_graph_tasks_before_final_draft(
    const ForwardInput& input) {
#if defined(USE_NPU)
  if (auto* llm_target = dynamic_cast<LLMWorkerImpl*>(impl_.get())) {
    const auto& params = input.input_params;
    const auto& embedding = params.embedding;
    const auto& kv_seq_lens = params.attention.host.kv_seq_lens;
    if (params.meta.num_sequences != 1 ||
        !params.attention.host.block_tables.defined() ||
        embedding.linear_state_ids.size() != 1 || kv_seq_lens.size() != 1) {
      return;
    }
    const auto accepted_prefix_lengths =
        this->read_accepted_prefix_lengths(params);
    const int64_t num_speculative_tokens = options_.num_speculative_tokens();
    const DecodeGraphTaskSignal signal{
        .linear_state_id = embedding.linear_state_ids.front(),
        .num_accepted_tokens = accepted_prefix_lengths.front(),
        .max_kv_seq_len = kv_seq_lens.front() + num_speculative_tokens,
    };
    llm_target->prepare_decode_graph_tasks(signal, *compute_stream_);
  }
#else
  (void)input;
#endif
}

ForwardInput MTPWorkerImpl::prepare_draft_extend_inputs(
    const ForwardInput& base_input,
    const std::vector<EmbeddingCache::DecodeState>& last_states,
    bool advance_step) {
  const int32_t num_sequences = base_input.input_params.meta.num_sequences;
  const bool use_placeholder = last_states.empty();
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  ForwardInput extend_input = make_llm_draft_input(
      base_input, draft_impl_->uses_shared_static_kv_cache());
  prepare_draft_sampling(options_.enable_probabilistic_draft(),
                         extend_input.sampling_params);
  extend_input.runtime.metadata_ready_event.reset();
  auto& input_params = extend_input.input_params;
  auto& sampling = extend_input.sampling_params;
  const bool dp_enabled = parallel_args_.dp_size() > 1;
  const int32_t block_size = logical_block_size();
  const int32_t uniform_width =
      full_target_replay_ ? options_.num_speculative_tokens() + 1 : 2;
  auto set_uniform_logits_indices = [&] {
    sampling.logits_indices() = logits_indices_.get(num_sequences, [&] {
      return torch::arange(uniform_width - 1,
                           static_cast<int64_t>(num_sequences) * uniform_width,
                           uniform_width,
                           torch::dtype(/*dtype=*/torch::kInt).device(device_));
    });
  };
  if (full_target_replay_) {
    DecodeBatchContext batch_ctx = make_decode_batch_context(base_input);
    // Replays the emitted target prefix at the positions of the target hidden
    // states, one position before the corresponding emitted tokens.
    auto& mask = input_params.expert.eplb_decode_token_mask;
    // Non-DP token-mask remap gathers each replay row back to its source
    // sequence and zeroes padding rows; skip the bookkeeping otherwise.
    const bool remap_token_mask = !dp_enabled && mask.defined();
    // MLU recurrent kernels skip writing KV when the slot is negative.
    const int32_t pad_slot_id = Platform::is_mlu() ? kPadSlotId : 0;
    DecodeBuildBuffers buffers;
    std::vector<torch::Tensor> embeddings;
    std::vector<int32_t> source_sequences;
    std::vector<int32_t> valid_rows;
    auto& rotary = buffers.out_mrope_positions_;
    const int32_t num_tokens = batch_ctx.num_requests * uniform_width;
    prepare_decode_buffers(buffers,
                           batch_ctx,
                           static_cast<size_t>(num_tokens),
                           /*emit_block_tables=*/true);
    embeddings.reserve(num_tokens);
    if (batch_ctx.num_rope_axes == 3) {
      rotary.resize(3 * num_tokens);
    }
    if (remap_token_mask) {
      source_sequences.reserve(num_tokens);
      valid_rows.reserve(num_tokens);
    }
    for (int32_t seq_id = 0; seq_id < batch_ctx.num_requests; ++seq_id) {
      const auto& state = last_states[seq_id];
      const int32_t span = static_cast<int32_t>(state.replay_token_ids.size());
      CHECK(state.valid || input_params.meta.is_graph_warmup)
          << "MTP replay requires target context";
      if (state.valid) {
        CHECK_EQ(state.token_id, batch_ctx.token_ids[seq_id]);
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
        token_input.position_offset = valid ? replay_id - span : 0;
        if (!valid) {
          token_input.cache_slot_override = pad_slot_id;
        }
        append_decode_token(batch_ctx, token_input, block_size, buffers);
        embeddings.emplace_back(valid ? state.replay_embeddings[replay_id]
                                      : embedding_placeholder_);
        if (batch_ctx.num_rope_axes == 3 && valid) {
          const int32_t row_index = seq_id * uniform_width + row_id;
          if (stored_mrope) {
            const auto& stored = *stored_mrope;
            for (int32_t axis = 0; axis < 3; ++axis) {
              rotary[axis * num_tokens + row_index] = stored[axis][replay_id];
            }
          } else {
            for (int32_t axis = 0; axis < 3; ++axis) {
              rotary[axis * num_tokens + row_index] =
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
      append_decode_request(batch_ctx, seq_id, block_size, buffers);
    }
    build_decode_input(extend_input, buffers);
    if (!draft_impl_->has_request_state_cache()) {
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

    auto& token_counts = input_params.parallel.dp_global_token_nums;
    if (dp_enabled) {
      scale_decode_parallel_token_counts(input_params, uniform_width);
    } else if (token_counts.size() == 1) {
      token_counts.front() = num_tokens;
    }
    if (remap_token_mask) {
      auto source_rows =
          torch::tensor(source_sequences, torch::dtype(torch::kLong))
              .to(mask.device());
      auto valid_rows_tensor =
          torch::tensor(valid_rows, torch::dtype(torch::kInt))
              .to(mask.options());
      mask =
          mask.reshape({-1}).index_select(0, source_rows) * valid_rows_tensor;
    }
    check_draft_input_embedding(input_params.embedding.input_embedding,
                                "target replay");
    set_uniform_logits_indices();
    extend_input.runtime.metadata_ready_event =
        prepare_stream_->record_event_or_sync();
    return extend_input;
  }
  const std::string_view model_type =
      impl_->context_.get_model_args().model_type();
  const bool repair_partial =
      dp_enabled ||
      (Platform::is_npu() && (is_qwen3_5_target_model_type(model_type) ||
                              is_glm5_next_target_model_type(model_type)));
  const bool include_previous =
      use_placeholder || dp_enabled ||
      std::any_of(last_states.begin(),
                  last_states.end(),
                  [](const EmbeddingCache::DecodeState& state) {
                    return state.all_draft_accepted;
                  });
  const int32_t query_width = include_previous ? uniform_width : 1;

  DecodeBatchContext batch_ctx = make_decode_batch_context(base_input);
  DecodeBuildBuffers buf;
  prepare_decode_buffers(buf,
                         batch_ctx,
                         static_cast<size_t>(num_sequences) * query_width,
                         /*emit_block_tables=*/true);
  std::vector<torch::Tensor> expanded_embeddings;
  if (!use_placeholder) {
    expanded_embeddings.reserve(num_sequences * query_width);
  }

  static const EmbeddingCache::DecodeState placeholder_state;
  const int32_t placeholder_slot = Platform::is_mlu() ? kPadSlotId : 0;
  const int32_t position_advance =
      advance_step ? options_.num_speculative_tokens() + 1 : 0;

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
      token_input.position_offset = position_offset + position_advance;
      token_input.cache_slot_override = cache_slot_override;
      append_decode_token(batch_ctx, token_input, block_size, buf);
      if (use_placeholder) {
        return;
      }
      if (embedding.defined()) {
        expanded_embeddings.emplace_back(
            embedding.device() == device_ ? embedding : embedding.to(device_));
      } else {
        expanded_embeddings.emplace_back(embedding_placeholder_);
      }
    };

    const auto& state =
        use_placeholder ? placeholder_state : last_states[seq_id];
    const int32_t token_id = batch_ctx.token_ids[seq_id];
    const bool has_context = state.valid && state.token_id == token_id;
    const auto& embedding =
        has_context ? state.embedding : placeholder_state.embedding;
    if (include_previous) {
      const bool has_previous = has_context && state.prev_token_id >= 0 &&
                                (repair_partial || state.all_draft_accepted);
      add_row(has_previous ? state.prev_token_id : token_id,
              has_previous ? position_offset - 1
                           : std::max(position_offset - 1, min_offset),
              has_previous ? state.prev_embedding : embedding,
              has_previous ? std::nullopt
                           : std::optional<int32_t>(placeholder_slot));
    }

    add_row(token_id, position_offset, embedding);
    append_decode_request(batch_ctx, seq_id, block_size, buf);
  }

  const int32_t num_query_tokens =
      static_cast<int32_t>(buf.out_positions.size());
  build_decode_input(extend_input, buf);

  if (!use_placeholder) {
    input_params.embedding.input_embedding = torch::stack(expanded_embeddings);
    check_draft_input_embedding(input_params.embedding.input_embedding,
                                /*phase=*/"decode extend");
  }

  if (dp_enabled) {
    scale_decode_parallel_token_counts(input_params, query_width);
  } else {
    auto& token_counts = input_params.parallel.dp_global_token_nums;
    if (token_counts.size() == 1) {
      token_counts.front() = num_query_tokens;
    }
    auto& mask = input_params.expert.eplb_decode_token_mask;
    mask = eplb::expand_decode_token_mask(mask, query_width);
  }

#if defined(USE_NPU)
  // The extend layout is the 2B cache variant during steady overlap decode.
  this->prepare_draft_padding(input_params,
                              /*acquire_graph_capture_lock=*/true);
#endif

  if (include_previous) {
    set_uniform_logits_indices();
  } else {
    sampling.logits_indices() = torch::arange(
        num_sequences, torch::dtype(/*dtype=*/torch::kInt).device(device_));
  }
  extend_input.runtime.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
  return extend_input;
}

ForwardInput MTPWorkerImpl::prepare_draft_inputs(const ForwardInput& input,
                                                 int32_t draft_step) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  ForwardInput draft_input =
      make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
  // The first replay proposal consumed the target hidden at
  // current_position - 1. Recursive proposals advance from that draft
  // position, and the PD handoff proposal is also anchored on target
  // positions. Both must drop the replayed attention metadata.
  const bool uses_target_source_positions =
      full_target_replay_ || pd_draft_position_offset_ != 0;
  const bool uses_source_positions =
      uses_target_source_positions || use_verified_draft_prefix_;
  const int32_t position_offset = draft_step - uses_source_positions;
  if (uses_target_source_positions) {
    draft_input.input_params.attn_metadata.reset();
  }
  prepare_draft_sampling(options_.enable_probabilistic_draft(),
                         draft_input.sampling_params);
  draft_input.runtime.metadata_ready_event.reset();

  auto& input_params = draft_input.input_params;
  input_params.embedding.input_embedding = torch::Tensor();
  const int32_t num_sequences = input_params.meta.num_sequences;
  if (!draft_impl_->has_request_state_cache()) {
    input_params.num_accepted_tokens = torch::Tensor();
    input_params.num_accepted_tokens_host.clear();
  }
  const int32_t logical_block_size = this->logical_block_size();
  DecodeBatchContext batch_ctx = make_decode_batch_context(input);
  DecodeBuildBuffers buf;
  prepare_decode_buffers(buf,
                         batch_ctx,
                         static_cast<size_t>(num_sequences),
                         /*emit_block_tables=*/false,
                         /*emit_token=*/false);
  buf.out_kv_seq_lens.reserve(batch_ctx.num_requests);

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    DecodeTokenInput token_input;
    token_input.req_id = seq_id;
    token_input.position_offset = position_offset;
    append_decode_token(batch_ctx, token_input, logical_block_size, buf);
    append_decode_request(batch_ctx, seq_id, logical_block_size, buf);
  }

  set_token_position_tensors(draft_input, buf);
  update_kv_lengths_and_slots(input_params, buf);
  input_params.attention.rebuild_device_buffer(device_);
#if defined(USE_NPU)
  // Later draft steps share the B cache variant.
  this->prepare_draft_padding(input_params,
                              /*acquire_graph_capture_lock=*/true);
#endif

  draft_input.runtime.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
  return draft_input;
}

}  // namespace xllm

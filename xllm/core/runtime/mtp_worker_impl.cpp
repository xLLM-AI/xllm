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
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/common/constants.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_args.h"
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
#include "util/slice.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {

bool needs_draft_logits(bool probabilistic, const SamplingParameters& target) {
  return probabilistic && target.sampling_mode() != SamplingMode::GREEDY &&
         !target.seeds().defined();
}
constexpr int64_t kMaxBoundDecodeBlockTableWidth = (1 << 15) - 1;

MtpTopkStatePtr select_sampled_topk(const MtpTopkStatePtr& state,
                                    const torch::Tensor& indices) {
  if (!state || !indices.defined() || indices.numel() == 0 ||
      state->num_rows() == indices.numel()) {
    return state;
  }
  if (indices.device().is_cpu()) {
    CHECK_GT(state->num_rows(), indices.max().item<int64_t>())
        << "MTP selected top-k index exceeds top-k rows.";
  }
  return state->index_select_rows(
      indices.to(torch::dtype(/*dtype=*/torch::kLong).device(state->device()))
          .contiguous());
}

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

void set_draft_device_tensors(ForwardInput& input, auto& output) {
  input.token_ids = std::move(output.token_ids);
  input.positions = std::move(output.positions);
  auto& attention = input.input_params.attention.device;
  attention.kv_seq_lens = std::move(output.kv_seq_lens);
  attention.new_cache_slots = std::move(output.cache_slots);
  if (output.shared_cache_slots.defined()) {
    attention.shared_full_slot_mapping = std::move(output.shared_cache_slots);
  }
}

void set_decode_cache_slots(AttentionDeviceInput& attention,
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

}  // namespace

runtime::Options MTPWorkerImpl::draft_options(const runtime::Options& options) {
  runtime::Options draft_options = options.for_draft();
  if (KVCacheConfig::get_instance().enable_vmm_kvcache()) {
    draft_options.model_id(options.model_id() + "::mtp_draft");
  }
  draft_options.enable_graph_aux_hidden_states(/*value=*/true);
  return draft_options;
}

MTPWorkerImpl::MTPWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options)
    : MTPWorkerImpl(parallel_args,
                    device,
                    options,
                    MTPWorkerImpl::draft_options(options)) {}

MTPWorkerImpl::MTPWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options,
                             const runtime::Options& draft_opts)
    : DraftModelSpecWorkerImpl(
          parallel_args,
          device,
          options,
          [&] {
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
          }(),
          draft_opts) {}

MTPWorkerImpl::~MTPWorkerImpl() { this->drain_pending_execution(); }

bool MTPWorkerImpl::init_model(const std::string& model_weights_path,
                               int32_t random_seed,
                               MasterStatus master_status) {
  if (!DraftModelSpecWorkerImpl::init_model(
          model_weights_path, random_seed, master_status)) {
    return false;
  }

  if (draft_impl_->get_status() == WorkerImpl::Status::LOADED) {
    const auto& target_args = context_.get_model_args();
    if (draft_impl_->options().enable_graph() && Platform::is_npu() &&
        device_.unwrap().is_privateuseone() &&
        options_.npu_kernel_backend() == "TORCH" &&
        parallel_args_.dp_size() == 1) {
      if (target_args.rope_scaling_rope_type() != "mrope" &&
          has_linear_attention_layers(target_args) &&
          parallel_args_.cp_size() == 1 &&
          parallel_args_.kv_split_size_effective() == 1 &&
          options_.num_speculative_tokens() <= 16) {
        draft_extend_mode_ = DraftExtendMode::VERIFIER_PREFIX;
      } else if (enable_schedule_overlap()) {
        const auto& paired_target =
            draft_impl_->context_.get_model_args().combined_draft_target_type();
        if (paired_target.empty() ||
            (target_args.model_type() == paired_target &&
             ModelConfig::is_python_model_impl(context_.get_model_impl()) &&
             ModelConfig::is_python_model_impl(
                 draft_impl_->context_.get_model_impl()) &&
             options_.enable_graph())) {
          draft_extend_mode_ = DraftExtendMode::DEVICE;
        }
      }
    }
    const int64_t placeholder_size = get_embedding_placeholder_size();
    embedding_placeholder_ =
        torch::zeros({placeholder_size}, torch::dtype(dtype_).device(device_));
  }
  return true;
}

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
  first_draft_cache_.release(
      input.input_params.embedding.released_embedding_ids_);
  flush_pending_target_context();

  if (!input.input_params.meta.batch_forward_type.is_decode()) {
    ForwardInputs forward_inputs;
    forward_inputs.draft_forward_inputs.resize(/*count=*/1);
    ForwardInput draft_input =
        make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
    auto output =
        step_target_async(
            input, forward_inputs.target_forward_input, prepare_stream_.get())
            .value();
    run_draft_forward(draft_input,
                      forward_inputs.draft_forward_inputs.front(),
                      prepare_stream_.get());
    output.sample_output.clear_embeddings();
    finalize_forward(output, std::move(forward_inputs));
    return output;
  }

  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  ForwardInputs forward_inputs;
  forward_inputs.draft_forward_inputs.resize(num_speculative_tokens);
  const auto run_extend = [&] {
    auto draft_input =
        make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
    prepare_draft_extend_batch(
        draft_input,
        {},
        launch_draft_query_token_count_gather(/*num_tokens=*/0));
    run_draft_forward(draft_input,
                      forward_inputs.draft_forward_inputs.front(),
                      prepare_stream_.get())
        .value();
  };
  const bool warmup = input.input_params.meta.is_graph_warmup;
  if (warmup) {
    run_extend();
  }
  if (num_speculative_tokens > 1) {
    auto draft_input =
        make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
    pad_idle_dp_token_counts(draft_input.input_params.parallel,
                             /*query_width=*/1);
    for (int32_t i = 1; i < num_speculative_tokens; ++i) {
      this->run_draft_forward(draft_input,
                              forward_inputs.draft_forward_inputs[i],
                              prepare_stream_.get())
          .value();
    }
  }

  ForwardInput new_input = input.clone();
  scale_decode_parallel_token_counts(new_input.input_params,
                                     num_speculative_tokens + 1);
  auto output = this->step_target_async(new_input,
                                        forward_inputs.target_forward_input,
                                        prepare_stream_.get())
                    .value();
  if (!warmup) {
    run_extend();
  }
  output.sample_output.clear_embeddings();
  finalize_forward(output, std::move(forward_inputs));
  return output;
}

std::optional<ForwardOutput> MTPWorkerImpl::step_prefill(
    const ForwardInput& input) {
  first_draft_cache_.release(
      input.input_params.embedding.released_embedding_ids_);
  const auto& input_params = input.input_params;
  const size_t num_sequences = input_params.meta.num_sequences;
  const auto& embedding = input_params.embedding;
  const auto& q_cu_seq_lens = input_params.attention.host.q_cu_seq_lens;
  CHECK_LT(num_sequences, q_cu_seq_lens.size());
  const Slice<int32_t> extra_token_ids(embedding.extra_token_ids,
                                       num_sequences);
  const Slice<int32_t> token_ids = tensor_slice(input.token_ids_host);
  const auto num_tokens = q_cu_seq_lens[num_sequences];
  CHECK_LE(static_cast<size_t>(num_tokens), token_ids.size())
      << "MTP prefill query lengths exceed the input token count";

  const bool has_sampled_requests = input.sampling_params.num_sample_seqs() > 0;
  if (has_sampled_requests) {
    CHECK_EQ(
        static_cast<size_t>(std::ranges::count(extra_token_ids, /*value=*/-1)),
        embedding.embedding_ids.size())
        << "MTP prefill requires one replacement per sampled row";
  }
  flush_pending_target_context();
  ForwardInputs forward_inputs;
  forward_inputs.draft_forward_inputs.resize(/*count=*/1);
  auto output = run_target_prefill(input, forward_inputs.target_forward_input);

  const auto& embeddings = output.sample_output.embeddings;
  if (embeddings.defined()) {
    CHECK_EQ(embeddings.size(/*dim=*/-1), embedding_placeholder_.numel())
        << "Target hidden-state width does not match draft extend input";
  }
  ForwardInput prefill_input =
      make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
  Slice<int64_t> sampled_token_ids;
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
    for (size_t row = 0; row < num_sequences; ++row) {
      const int32_t start = q_cu_seq_lens[row];
      const int32_t end = q_cu_seq_lens[row + 1];
      std::copy_n(
          token_ids.data() + start + 1, end - start - 1, shifted_ids + start);
      shifted_ids[end - 1] = extra_token_ids[row];
    }
    if (!has_sampled_requests) {
      prefill_input.token_ids = safe_to(prefill_input.token_ids_host,
                                        prefill_input.positions.options(),
                                        /*non_blocking=*/true);
    }
    prefill_input.runtime.metadata_ready_event =
        prepare_stream_->record_event_or_sync();

    if (embeddings.defined() || has_sampled_requests) {
      c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
      if (embeddings.defined()) {
        prefill_input.input_params.embedding.input_embedding =
            embeddings.clone();
      }
      if (has_sampled_requests) {
        maybe_broadcast_spec_tokens(output.sample_output.next_tokens,
                                    input.sampling_params.sampling_mode());
        sampled_token_ids = prepare_target_prefill_output(output);
        size_t replacement_idx = 0;
        for (size_t seq_idx = 0; seq_idx < num_sequences; ++seq_idx) {
          if (extra_token_ids[seq_idx] == -1) {
            shifted_ids[q_cu_seq_lens[seq_idx + 1] - 1] =
                static_cast<int32_t>(sampled_token_ids[replacement_idx++]);
          }
        }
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
  auto& prepared = forward_inputs.draft_forward_inputs.front();
  auto draft_output =
      run_draft_forward(prefill_input, prepared, prepare_stream_.get()).value();
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());

  if (has_sampled_requests && !input_params.meta.is_graph_warmup) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    const auto role = options_.instance_role();
    auto& sample = draft_output.sample_output;
    CHECK_EQ(sample.next_tokens.numel(), embedding.embedding_ids.size());
    maybe_broadcast_spec_tokens(sample.next_tokens,
                                prepared.sampling_params.sampling_mode());
    if (options_.enable_disagg_pd() && role.can_serve_prefill()) {
      output.sample_output.eagle_draft_input_ = {
          sample.next_tokens.to(/*dtype=*/torch::kInt), sample.embeddings};
    }
    if (!options_.enable_disagg_pd() || role != InstanceRole::PREFILL) {
      embedding_cache_->write_prefill_target_context(
          embedding.embedding_ids, embedding.request_ids, sampled_token_ids);
      cache_first_draft(
          prepared,
          std::move(draft_output),
          needs_draft_logits(options_.enable_probabilistic_draft(),
                             input.sampling_params));
    }
  }
  output.sample_output.clear_embeddings();
  finalize_forward(output, std::move(forward_inputs));
  return finalize_step_output(std::move(output));
}

void MTPWorkerImpl::cache_first_draft(
    const ForwardInput& prepared_input,
    ForwardOutput&& output,
    bool keep_logits,
    std::span<const size_t> failed_sequence_indices) {
  const auto& embedding = prepared_input.input_params.embedding;
  auto& sample = output.sample_output;
  const bool multi_step = options_.num_speculative_tokens() > 1;
  first_draft_cache_.write(
      embedding,
      {{std::move(sample.next_tokens),
        multi_step ? std::move(sample.embeddings) : torch::Tensor()},
       multi_step ? select_sampled_topk(
                        output.mtp_topk_state,
                        prepared_input.sampling_params.logits_indices())
                  : nullptr,
       keep_logits ? std::move(output.logits) : torch::Tensor()},
      failed_sequence_indices);
}

std::optional<ForwardOutput> MTPWorkerImpl::step_decode(
    const ForwardInput& raw_input) {
  first_draft_cache_.release(
      raw_input.input_params.embedding.released_embedding_ids_);
  validate_decode_input(raw_input);
  const auto& raw_params = raw_input.input_params;
  const auto& embedding = raw_params.embedding;
  const int32_t num_sequences = raw_params.meta.num_sequences;
  if (const auto& json_states = raw_input.json_object_states;
      !json_states.empty()) {
    CHECK_EQ(raw_input.sample_sequence_ids.size(), json_states.size())
        << "MTP JSON sequence ids must match grammar state rows";
    CHECK_EQ(embedding.embedding_ids.size(), json_states.size())
        << "MTP JSON embedding ids must match grammar state rows";
  }
  const bool warmup = raw_params.meta.is_graph_warmup;
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  const auto graph_block_table_capacity =
      decode_graph_block_table_capacity(raw_input);
  flush_pending_target_context();
  const auto states = embedding_cache_->read_decode_states(
      embedding.embedding_ids, embedding.request_ids);
  if (!warmup) {
    const auto token_ids = tensor_slice(raw_input.token_ids_host);
    const bool overlap = enable_schedule_overlap();
    for (size_t i = 0; i < states.size(); ++i) {
      const int32_t token = token_ids[i];
      const int32_t cached = states[i].token_id;
      CHECK(token < 0 ? overlap && cached >= 0 : cached < 0 || token == cached)
          << "MTP decode target state mismatch, request_id="
          << embedding.request_ids[i];
    }
  }
  const bool keep_draft_logits = needs_draft_logits(
      options_.enable_probabilistic_draft(), raw_input.sampling_params);
  Timer draft_timer;
  std::vector<ForwardOutput> draft_outputs;
  draft_outputs.reserve(num_speculative_tokens);
  MtpTopkStatePtr mtp_topk_state;
  if (!warmup) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    if (!embedding.eagle_draft_input_indices_.empty()) {
      CHECK(compute_stream_->wait_event(raw_input.runtime.metadata_ready_event))
          << "Failed to wait for transferred MTP draft input";
    }
    auto proposal = first_draft_cache_.take(embedding, keep_draft_logits);
    auto& draft = draft_outputs.emplace_back();
    draft.sample_output.next_tokens = std::move(proposal.input_.token_ids_);
    draft.sample_output.embeddings = std::move(proposal.input_.hidden_states_);
    draft.logits = std::move(proposal.logits_);
    mtp_topk_state = std::move(proposal.topk_);
  }
  ForwardInput input = raw_input.clone();
  if (!embedding.linear_state_ids.empty() ||
      impl_->get_causal_lm()->is_hybrid_linear_attention() ||
      (context_.get_model_args().index_n_heads() > 0 &&
       ModelConfig::is_python_model_impl(context_.get_model_impl()))) {
    auto& host = input.input_params.attention.host;
    snapshot_host_tensor(host.shared_full_block_table);
    snapshot_host_tensor(host.shared_full_slot_mapping);
    snapshot_host_tensor(host.block_tables);
    for (auto& table : input.input_params.multi_block_tables) {
      snapshot_host_tensor(table);
    }
  }
  input.input_params.embedding.eagle_draft_input_ = {};
  input.input_params.embedding.eagle_draft_input_indices_.clear();
  ForwardInput current_draft_input;
  ForwardInput target_decode_input;
  ForwardInputs forward_inputs;
  forward_inputs.draft_forward_inputs.resize(num_speculative_tokens);
  update_decode_step_input(input, states);
  correct_target_decode_positions(input);
  if (warmup) {
    prepare_stream_->wait_stream(*compute_stream_);
    current_draft_input = prepare_draft_extend_inputs(input);
  }

  const bool reuse_mtp_topk_state = layer::is_mtp_dsa_topk_reuse_enabled(
      draft_impl_->context_.get_model_args());
  for (int32_t draft_idx = 0; draft_idx < num_speculative_tokens; ++draft_idx) {
    const bool is_final_draft = draft_idx == num_speculative_tokens - 1;
#if defined(USE_NPU)
    const auto& host_attention = input.input_params.attention.host;
    if (is_final_draft && graph_block_table_capacity && num_sequences == 1 &&
        host_attention.block_tables.defined() &&
        embedding.linear_state_ids.size() == 1 &&
        host_attention.kv_seq_lens.size() == 1) {
      const DecodeGraphTaskSignal signal{
          .linear_state_id = embedding.linear_state_ids.front(),
          .num_accepted_tokens = states.front().position_offset + 1,
          .max_kv_seq_len = int64_t{host_attention.kv_seq_lens.front()} +
                            num_speculative_tokens,
      };
      impl_->prepare_decode_graph_tasks(signal, *compute_stream_);
    }
#endif
    const bool cached = draft_idx == 0 && !warmup;
    if (!cached) {
      if (reuse_mtp_topk_state) {
        current_draft_input.input_params.mtp_topk_state = mtp_topk_state;
      }
      draft_outputs.emplace_back(
          run_draft_forward(current_draft_input,
                            forward_inputs.draft_forward_inputs[draft_idx])
              .value());
    }
    auto& draft_output = draft_outputs.back();
    auto& draft_sample = draft_output.sample_output;
    CHECK_EQ(draft_sample.next_tokens.numel(), num_sequences)
        << "draft token count must match num_sequences";

    if (is_final_draft) {
      target_decode_input =
          prepare_decode_inputs(input, states, graph_block_table_capacity);
    } else {
      current_draft_input = prepare_draft_inputs(input, draft_idx);
    }

    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    if (!cached) {
      const auto& sampling =
          forward_inputs.draft_forward_inputs[draft_idx].sampling_params;
      if (reuse_mtp_topk_state && !is_final_draft) {
        mtp_topk_state = select_sampled_topk(draft_output.mtp_topk_state,
                                             sampling.logits_indices());
      }
      if (!keep_draft_logits) {
        draft_output.logits.reset();
      }
      maybe_broadcast_spec_tokens(draft_sample.next_tokens,
                                  sampling.sampling_mode());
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
  return run_validate(
      input, draft_outputs, target_decode_input, std::move(forward_inputs));
}

std::optional<ForwardOutput> MTPWorkerImpl::run_validate(
    const ForwardInput& input,
    const std::vector<ForwardOutput>& draft_outputs,
    ForwardInput& target_decode_input,
    ForwardInputs&& forward_inputs) {
  Timer target_timer;
  const bool has_json = !input.json_object_states.empty();
  const int32_t num_val_tokens = options_.num_speculative_tokens() + 1;

  std::vector<torch::Tensor> draft_token_steps;
  draft_token_steps.reserve(draft_outputs.size());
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
  }
  auto target_output = this->run_target_forward(
      target_decode_input, forward_inputs.target_forward_input);
  const auto& target_hidden_states = target_output.sample_output.embeddings;
  CHECK_EQ(target_hidden_states.size(/*dim=*/-1),
           embedding_placeholder_.numel())
      << "Target hidden-state width does not match draft extend input";
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              target_timer.elapsed_seconds());

  const auto& params = input.input_params;
  const int32_t batch_size = params.meta.num_sequences;
  const bool extend = !params.meta.is_graph_warmup;
  const auto extend_mode =
      extend ? draft_extend_mode(input) : DraftExtendMode::HOST;
  const bool use_verifier_prefix =
      extend_mode == DraftExtendMode::VERIFIER_PREFIX;
  const bool retain_device_context = extend_mode != DraftExtendMode::HOST;
  std::optional<ForwardInput> next_first_draft_input;
  if (extend_mode == DraftExtendMode::DEVICE) {
    next_first_draft_input.emplace(prepare_draft_extend_inputs(input));
  }

  const bool has_min_token_positions =
      input.sampling_params.min_token_positions().defined();
  const bool use_mrope = target_decode_input.uses_mrope();
  torch::Tensor first_positions;
  if (retain_device_context || (has_min_token_positions && !use_mrope)) {
    const auto& positions = target_decode_input.positions;
    first_positions = (use_mrope ? positions[0] : positions)
                          .view({batch_size, num_val_tokens})
                          .select(/*dim=*/1, /*index=*/0);
  }
  const auto& request_kv_seq_lens =
      target_decode_input.input_params.attention.device.kv_seq_lens;

  SampleOutput val_output;
  {
    AUTO_COUNTER(speculative_execution_latency_seconds_validation);
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    SamplingParameters verify_params = input.sampling_params;
    if (has_min_token_positions) {
      // Overlap can leave the scheduler's generated count behind accepted
      // tokens. Use the corrected target positions; rejection sampling applies
      // the candidate and bonus offsets within each verify row.
      if (use_mrope) {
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
    torch::Tensor draft_logits;
    const auto with_logits = std::ranges::find_if(
        draft_outputs,
        [](const auto& output) { return output.logits.defined(); });
    if (with_logits != draft_outputs.end()) {
      std::vector<torch::Tensor> draft_logit_steps;
      draft_logit_steps.reserve(draft_outputs.size());
      for (const auto& draft_output : draft_outputs) {
        draft_logit_steps.push_back(
            draft_output.logits.defined()
                ? draft_output.logits
                : FirstDraftCache::deterministic_logits(
                      draft_output.sample_output.next_tokens,
                      with_logits->logits));
      }
      draft_logits = torch::stack(draft_logit_steps, /*dim=*/1);
    }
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
      base_positions = use_verifier_prefix
                           ? clone_contiguous_detached_tensor(first_positions)
                           : first_positions - 1;
      base_kv_seq_lens =
          request_kv_seq_lens -
          (use_verifier_prefix ? num_val_tokens - 1 : num_val_tokens);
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

    const auto mismatches = detail::find_json_token_mismatches(
        input.json_object_states, accepted_tokens_host);
    const size_t num_errors =
        input.json_object_errors.size() + mismatches.size();
    if (num_errors != 0) {
      std::unordered_set<std::string_view> failed_sequence_ids;
      failed_sequence_ids.reserve(num_errors);
      for (const auto& error : input.json_object_errors) {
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
      for (int32_t sequence_index = 0; sequence_index < batch_size;
           ++sequence_index) {
        if (failed_sequence_ids.contains(
                input.sample_sequence_ids[sequence_index])) {
          failed_sequence_indices.emplace_back(sequence_index);
        }
      }
      CHECK_EQ(failed_sequence_indices.size(), failed_sequence_ids.size())
          << "MTP JSON errors must reference sampled rows in the current batch";
    }
  }
  const auto& embedding = params.embedding;
  const bool overlap = enable_schedule_overlap();
  if (overlap) {
    target_output.next_tokens_host = accepted_tokens_host;
  }
  torch::Tensor host_prefix;
  if (overlap && retain_device_context) {
    auto& ids = target_decode_input.input_params.embedding;
    pending_target_context_.emplace(PendingTargetContext{
        .embedding_ids_ = std::move(ids.embedding_ids),
        .request_ids_ = std::move(ids.request_ids),
        .accepted_tokens_host_ = accepted_tokens_host,
        .failed_sequence_indices_ = failed_sequence_indices,
        .ready_event_ = target_context_ready_event,
    });
  } else {
    CHECK(has_json || !target_context_ready_event ||
          target_context_ready_event->synchronize())
        << "failed to wait for pending MTP target context";
    host_prefix =
        to_cpu_contiguous(accepted_tokens_host, /*dtype=*/torch::kInt64);
    embedding_cache_->write_target_context(embedding.embedding_ids,
                                           embedding.request_ids,
                                           host_prefix,
                                           failed_sequence_indices);
  }

  if (extend) {
    Timer draft_timer;
    ForwardInput extend_input;
    if (use_verifier_prefix) {
      extend_input = prepare_draft_prefix(input,
                                          val_output.next_tokens,
                                          target_hidden_states,
                                          base_positions,
                                          base_kv_seq_lens);
    } else if (next_first_draft_input) {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      extend_input = std::move(*next_first_draft_input);
      prepare_draft_from_verifier(extend_input,
                                  val_output.next_tokens,
                                  target_hidden_states,
                                  base_positions,
                                  base_kv_seq_lens);
    } else {
      prepare_stream_->wait_stream(*compute_stream_);
      extend_input =
          prepare_draft_extend_inputs(input, host_prefix, target_hidden_states);
    }
    auto& prepared = forward_inputs.draft_forward_inputs.front();
    auto draft = run_draft_forward(extend_input, prepared).value();
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    CHECK_EQ(draft.sample_output.next_tokens.numel(), batch_size);
    maybe_broadcast_spec_tokens(draft.sample_output.next_tokens,
                                prepared.sampling_params.sampling_mode());
    cache_first_draft(prepared,
                      std::move(draft),
                      needs_draft_logits(options_.enable_probabilistic_draft(),
                                         input.sampling_params),
                      overlap
                          ? std::span<const size_t>{}
                          : std::span<const size_t>(failed_sequence_indices));
    COUNTER_ADD(speculative_execution_latency_seconds_draft,
                draft_timer.elapsed_seconds());
  }

  if (overlap) {
    target_output.inputs_consumed_event_ =
        compute_stream_->record_event_or_sync();
    target_output.ready_event = std::move(target_context_ready_event);
    target_output.retained_inputs.emplace_back(
        std::make_shared<ForwardInputs>(std::move(forward_inputs)));
  } else {
    finalize_forward(target_output, std::move(forward_inputs));
    val_output.next_tokens = std::move(accepted_tokens_host);
  }
  return finalize_step_output(std::move(target_output),
                              std::move(val_output),
                              input.json_object_states);
}

torch::Tensor MTPWorkerImpl::acquire_accepted_tokens_host_buffer(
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

MTPWorkerImpl::DraftExtendMode MTPWorkerImpl::draft_extend_mode(
    const ForwardInput& input) const {
  const auto& params = input.input_params;
  if (!params.multi_block_tables.empty() || input.host_positions().dim() != 1 ||
      (draft_extend_mode_ == DraftExtendMode::DEVICE &&
       !params.attention.device.block_tables.defined())) {
    return DraftExtendMode::HOST;
  }
  return draft_extend_mode_;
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
                                         pending.failed_sequence_indices_);
}

ForwardInput MTPWorkerImpl::prepare_draft_prefix(
    const ForwardInput& input,
    const torch::Tensor& tokens,
    const torch::Tensor& hidden,
    const torch::Tensor& verifier_positions,
    const torch::Tensor& verifier_kv_seq_lens) {
  c10::StreamGuard prepare_guard = prepare_stream_->set_stream_guard();
  const int32_t batch_size = input.input_params.meta.num_sequences;
  const int32_t width = options_.num_speculative_tokens() + 1;
  const int32_t block_size = logical_block_size();
  ForwardInput draft_input =
      make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
  prepare_draft_sampling(options_.enable_probabilistic_draft(),
                         draft_input.sampling_params);
  auto& params = draft_input.input_params;
  params.mtp_topk_state.reset();
  params.attn_metadata.reset();
  auto buffers = expand_decode_inputs(input, width, block_size);
  build_decode_input(draft_input, buffers);
  scale_parallel_token_counts(params.parallel, width);
  compute_stream_->wait_stream(*prepare_stream_);
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  const auto verifier_tokens = tokens.to(/*dtype=*/torch::kInt);
  auto& attention = draft_input.input_params.attention.device;
  auto& extend_mask = draft_input.input_params.expert.eplb_decode_token_mask;
  torch::Tensor valid;
  if (extend_mask.defined()) {
    valid = verifier_tokens.ge(/*other=*/0);
    extend_mask =
        (extend_mask.reshape({batch_size, 1}) * valid.to(extend_mask.options()))
            .flatten();
  }
  params.embedding.input_embedding =
      hidden.flatten(/*start_dim=*/0, /*end_dim=*/1);

#if defined(USE_NPU)
  auto prepared = kernel::npu::try_mtp_prepare_draft_prefix(
      verifier_tokens,
      verifier_positions,
      verifier_kv_seq_lens,
      attention.block_tables,
      block_size,
      attention.shared_full_block_table);
  if (prepared.has_value()) {
    set_draft_device_tensors(draft_input, *prepared);
    draft_input.sampling_params.logits_indices() =
        std::move(prepared->logits_indices);
    draft_input.runtime.metadata_ready_event =
        compute_stream_->record_event_or_sync();
    return draft_input;
  }
#endif

  if (!valid.defined()) {
    valid = verifier_tokens.ge(/*other=*/0);
  }
  const torch::Tensor offsets = torch::arange(
      width, verifier_tokens.options().dtype(/*dtype=*/torch::kLong));
  const torch::Tensor prefix_positions =
      verifier_positions.to(/*dtype=*/torch::kLong).view({batch_size, 1}) +
      offsets;
  const torch::Tensor prefix_kv_lengths =
      verifier_kv_seq_lens.to(/*dtype=*/torch::kLong).view({batch_size, 1}) +
      offsets;
  const auto cache_positions =
      (prefix_kv_lengths - 1).masked_fill_(valid.logical_not(), /*value=*/-1);
  set_decode_cache_slots(attention, cache_positions, block_size);
  draft_input.token_ids = verifier_tokens.clamp_min(/*min=*/0).flatten().to(
      draft_input.token_ids.options());
  draft_input.positions =
      prefix_positions.flatten().to(draft_input.positions.options());
  attention.kv_seq_lens = prefix_kv_lengths.select(/*dim=*/1, width - 1)
                              .to(attention.kv_seq_lens.options());
  const auto lengths =
      valid.sum(/*dim=*/1, /*keepdim=*/false, /*dtype=*/torch::kLong);
  draft_input.sampling_params.logits_indices() =
      (torch::arange(batch_size, lengths.options()) * width + lengths - 1)
          .to(/*dtype=*/torch::kInt);
  draft_input.runtime.metadata_ready_event =
      compute_stream_->record_event_or_sync();
  return draft_input;
}

void MTPWorkerImpl::prepare_draft_from_verifier(
    ForwardInput& draft_input,
    const torch::Tensor& tokens,
    const torch::Tensor& hidden_states,
    const torch::Tensor& positions_base,
    const torch::Tensor& kv_base) {
  const int64_t width = tokens.size(/*dim=*/1);
  const int32_t block_size = logical_block_size();
  auto& attention = draft_input.input_params.attention.device;
  CHECK(compute_stream_->wait_event(draft_input.runtime.metadata_ready_event))
      << "failed to wait speculative metadata ready event";
  draft_input.runtime.metadata_ready_event.reset();

#if defined(USE_NPU)
  if (!context_.get_model_args().force_torch_first_draft()) {
    auto output = kernel::npu::try_mtp_prepare_next_draft(
        tokens,
        hidden_states,
        embedding_placeholder_,
        positions_base,
        kv_base,
        attention.block_tables,
        block_size,
        attention.shared_full_block_table);
    if (output.has_value()) {
      auto& mask = draft_input.input_params.expert.eplb_decode_token_mask;
      if (mask.defined()) {
        mask *= tokens.ge(/*other=*/0)
                    .flip(/*dims=*/{1})
                    .flatten()
                    .to(mask.options());
      }
      set_draft_device_tensors(draft_input, *output);
      draft_input.input_params.embedding.input_embedding =
          std::move(output->embeddings);
      return;
    }
  }
#endif

  const auto accepted_lengths = tokens.ge(/*other=*/0).sum(/*dim=*/1);
  const auto query_offsets = torch::arange(width, accepted_lengths.options());
  const auto indices =
      query_offsets - (width - accepted_lengths.unsqueeze(/*dim=*/1));
  const auto padding = indices.lt(/*other=*/0);
  const auto draft_indices = indices.clamp_min(/*min=*/0);
  const auto position_bases = positions_base.unsqueeze(/*dim=*/1);
  const auto kv_bases = kv_base.unsqueeze(/*dim=*/1);
  const auto positions = position_bases + draft_indices + 1;
  const auto cache_positions =
      (kv_bases + draft_indices).masked_fill_(padding, /*value=*/-1);
  set_decode_cache_slots(attention, cache_positions, block_size);
  draft_input.token_ids = tokens.gather(/*dim=*/1, draft_indices)
                              .masked_fill_(padding, /*value=*/0)
                              .flatten()
                              .to(draft_input.token_ids.options());
  draft_input.positions =
      positions.flatten().to(draft_input.positions.options());
  attention.kv_seq_lens =
      (kv_base + accepted_lengths).to(attention.kv_seq_lens.options());
  const auto hidden = hidden_states.gather(
      /*dim=*/1,
      draft_indices.unsqueeze(/*dim=*/2).expand(
          {-1, -1, hidden_states.size(/*dim=*/2)}));
  draft_input.input_params.embedding.input_embedding =
      torch::where(padding.unsqueeze(/*dim=*/2), embedding_placeholder_, hidden)
          .flatten(/*start_dim=*/0, /*end_dim=*/1);
  auto& mask = draft_input.input_params.expert.eplb_decode_token_mask;
  if (mask.defined()) {
    mask.masked_fill_(padding.flatten().to(mask.device()), /*value=*/0);
  }
}

ForwardInput MTPWorkerImpl::prepare_decode_inputs(
    const ForwardInput& input,
    std::span<const EmbeddingCache::DecodeState> states,
    std::optional<int64_t> graph_block_table_capacity) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  ForwardInput target_decode_input = input.clone();
  target_decode_input.json_object_states.clear();
  target_decode_input.runtime.metadata_ready_event.reset();
  target_decode_input.skip_sampling_for_logits_only = true;
  auto& input_params = target_decode_input.input_params;
  input_params.attn_metadata.reset();
  input_params.embedding.input_embedding = torch::Tensor();
  const int32_t num_sequences = input_params.meta.num_sequences;
  const int32_t num_val_tokens = options_.num_speculative_tokens() + 1;
  const int32_t total_num_val_tokens = num_sequences * num_val_tokens;
  const int32_t logical_block_size = this->logical_block_size();
  DecodeBuildBuffers buf =
      expand_decode_inputs(input, num_val_tokens, logical_block_size);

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
  const auto& embedding = input_params.embedding;
  const bool uses_recurrent_state =
      !embedding.linear_state_ids.empty() ||
      impl_->get_causal_lm()->is_hybrid_linear_attention() ||
      impl_->has_request_state_cache();
  if (uses_recurrent_state) {
    accepted_prefix_lengths.reserve(states.size());
    for (const auto& state : states) {
      accepted_prefix_lengths.emplace_back(state.position_offset + 1);
    }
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
        {!has_distinct_mrope_axes(buf) ? &buf.out_positions
                                       : &buf.out_mrope_positions_,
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
    if (has_distinct_mrope_axes(buf)) {
      target_decode_input.positions_host =
          target_decode_input.positions_host.view({3, total_num_val_tokens});
      target_decode_input.positions =
          target_decode_input.positions.view({3, total_num_val_tokens});
    }
    decode_graph_attention_host_buffer_ = attention.attention_host_buffer;
    decode_graph_attention_device_buffer_ = attention.attention_device_buffer;
    input_params.graph.input_tokens_override = target_decode_input.token_ids;
  } else {
    std::vector<PackedAttentionIntInput> extra_int_inputs;
    if (!embedding.linear_state_ids.empty() &&
        ModelConfig::is_python_model_impl(context_.get_model_impl())) {
      extra_int_inputs.push_back(
          {&embedding.linear_state_ids,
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

void MTPWorkerImpl::pad_idle_dp_token_counts(ParallelInput& parallel,
                                             int32_t query_width) const {
  if (ModelConfig::is_python_model_impl(
          draft_impl_->context_.get_model_impl())) {
    auto& token_counts = parallel.dp_global_token_nums;
    std::replace(
        token_counts.begin(), token_counts.end(), /*old_value=*/0, query_width);
  }
}

parallel_state::GatherAsyncCtx
MTPWorkerImpl::launch_draft_query_token_count_gather(int32_t num_tokens) {
  const auto& draft_parallel = draft_impl_->context_.get_parallel_args();
  if (draft_impl_->options().enable_graph() || draft_parallel.dp_size() == 1) {
    return {};
  }
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  return parallel_state::launch_gather(
      torch::tensor({num_tokens},
                    torch::dtype(/*dtype=*/torch::kInt).device(device_)),
      draft_parallel.dp_local_process_group_,
      std::vector<int32_t>(draft_parallel.dp_size(), /*value=*/1));
}

void MTPWorkerImpl::prepare_draft_extend_batch(
    ForwardInput& input,
    const std::vector<int32_t>& valid_tokens,
    parallel_state::GatherAsyncCtx token_count_gather) {
  auto& params = input.input_params;
  auto& parallel = params.parallel;
  auto& token_counts = parallel.dp_global_token_nums;
  auto& mask = params.expert.eplb_decode_token_mask;
  if (draft_impl_->options().enable_graph()) {
    c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
    const int32_t query_width = options_.num_speculative_tokens() + 1;
    scale_decode_parallel_token_counts(params, query_width);
    auto& raw_token_counts = parallel.raw_dp_global_token_nums;
    if (raw_token_counts.empty()) {
      raw_token_counts = token_counts;
    }
    pad_idle_dp_token_counts(parallel, query_width);
    if (!mask.defined()) {
      return;
    }
    if (parallel_args_.dp_size() == 1) {
      if (!valid_tokens.empty()) {
        mask.logical_and_(torch::tensor(valid_tokens, mask.options()));
      }
      return;
    }
    auto* dp_group = parallel_args_.dp_local_process_group_;
    const auto validity_options = mask.options().dtype(/*dtype=*/torch::kInt);
    auto validity = torch::zeros({mask.numel()}, validity_options);
    if (!valid_tokens.empty()) {
      const int64_t offset =
          std::accumulate(raw_token_counts.begin(),
                          raw_token_counts.begin() + dp_group->rank(),
                          int64_t{0});
      validity.narrow(/*dim=*/0, offset, valid_tokens.size())
          .copy_(torch::tensor(valid_tokens, validity_options));
    }
    dp_group->allreduce(validity);
    mask.logical_and_(validity);
    return;
  }

  if (token_count_gather.work.defined()) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    const auto counts =
        parallel_state::finish_gather(std::move(token_count_gather)).cpu();
    const auto ranks = tensor_slice(counts);
    token_counts.assign(ranks.begin(), ranks.end());
  } else {
    const int32_t num_sequences = params.meta.num_sequences;
    token_counts = {
        num_sequences == 0 ? 0 : static_cast<int32_t>(input.token_ids.numel())};
    parallel.dp_global_sequence_nums = {num_sequences};
    parallel.dp_is_decode.resize(token_counts.size());
  }
  std::ranges::transform(token_counts,
                         parallel.dp_global_sequence_nums,
                         parallel.dp_is_decode.begin(),
                         std::equal_to<>{});
  parallel.raw_dp_global_token_nums = token_counts;
  pad_idle_dp_token_counts(parallel, /*query_width=*/1);
  if (mask.defined()) {
    mask =
        torch::ones({std::accumulate(parallel.raw_dp_global_token_nums.begin(),
                                     parallel.raw_dp_global_token_nums.end(),
                                     int64_t{0})},
                    mask.options());
  }
}

ForwardInput MTPWorkerImpl::prepare_draft_extend_inputs(
    const ForwardInput& base_input,
    const torch::Tensor& accepted_tokens,
    const torch::Tensor& target_hidden) {
  const bool enable_graph = draft_impl_->options().enable_graph();
  const int32_t verify_len = options_.num_speculative_tokens() + 1;
  const auto batch_ctx = make_decode_batch_context(base_input);
  const auto& params = base_input.input_params;
  const bool use_placeholder =
      !accepted_tokens.defined() && !params.meta.is_graph_warmup;
  const int32_t placeholder_offset = use_placeholder ? verify_len - 1 : 0;
  std::vector<EmbeddingCache::DecodeState> states;
  const int64_t* tokens = nullptr;
  if (accepted_tokens.defined()) {
    tokens = accepted_tokens.const_data_ptr<int64_t>();
    states = embedding_cache_->read_decode_states(
        params.embedding.embedding_ids, params.embedding.request_ids);
  }
  int32_t num_tokens = batch_ctx.num_requests * (enable_graph ? verify_len : 1);
  if (!enable_graph) {
    for (const auto& state : states) {
      num_tokens += state.position_offset;
    }
  }
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  ForwardInput extend_input = make_llm_draft_input(
      base_input, draft_impl_->uses_shared_static_kv_cache());
  prepare_draft_sampling(options_.enable_probabilistic_draft(),
                         extend_input.sampling_params);
  auto token_count_gather = launch_draft_query_token_count_gather(num_tokens);
  auto& input_params = extend_input.input_params;
  const int32_t block_size = logical_block_size();
  DecodeBuildBuffers buffers;
  prepare_decode_buffers(buffers,
                         batch_ctx,
                         num_tokens,
                         /*emit_block_tables=*/true);
  std::vector<torch::Tensor> expanded_embeddings;
  auto& mask = input_params.expert.eplb_decode_token_mask;
  const bool mask_padding = enable_graph && mask.defined();
  std::vector<int32_t> mask_valid_tokens;
  if (!use_placeholder) {
    expanded_embeddings.reserve(2 * batch_ctx.num_requests);
    if (mask_padding) {
      mask_valid_tokens.reserve(num_tokens);
    }
  }
  const int32_t placeholder_slot = Platform::is_mlu() ? kPadSlotId : 0;
  for (int32_t seq_id = 0; seq_id < batch_ctx.num_requests; ++seq_id) {
    const int32_t accepted_len = tokens && states[seq_id].token_id >= 0
                                     ? states[seq_id].position_offset + 1
                                     : 0;
    const int32_t query_len =
        enable_graph ? verify_len : std::max(accepted_len, /*b=*/1);
    const int32_t leading_padding = query_len - accepted_len;
    if (!use_placeholder) {
      if (leading_padding != 0) {
        expanded_embeddings.emplace_back(
            embedding_placeholder_.expand({leading_padding, -1}));
      }
      if (accepted_len != 0) {
        expanded_embeddings.emplace_back(
            target_hidden[seq_id].narrow(/*dim=*/0, /*start=*/0, accepted_len));
      }
      if (mask_padding) {
        mask_valid_tokens.insert(
            mask_valid_tokens.end(), leading_padding, /*value=*/0);
        mask_valid_tokens.insert(
            mask_valid_tokens.end(), accepted_len, /*value=*/1);
      }
    }
    for (int32_t query_idx = 0; query_idx < query_len; ++query_idx) {
      const int32_t accepted_idx = query_idx - leading_padding;
      const bool valid = accepted_idx >= 0;
      DecodeTokenInput token_input;
      token_input.req_id = seq_id;
      token_input.token_id =
          valid
              ? static_cast<int32_t>(tokens[seq_id * verify_len + accepted_idx])
              : 0;
      token_input.position_offset = valid ? accepted_idx : placeholder_offset;
      if (!valid) {
        token_input.cache_slot_override = placeholder_slot;
      }
      append_decode_token(batch_ctx, token_input, block_size, buffers);
    }
    append_decode_request(batch_ctx, seq_id, block_size, buffers);
  }

  if (!use_placeholder) {
    input_params.embedding.input_embedding =
        expanded_embeddings.size() == 1
            ? expanded_embeddings.front().contiguous()
            : torch::cat(expanded_embeddings);
  }
  build_decode_input(extend_input, buffers);
  if (!draft_impl_->has_request_state_cache()) {
    input_params.num_accepted_tokens = torch::Tensor();
    input_params.num_accepted_tokens_host.clear();
  }
  input_params.attn_metadata.reset();
  prepare_draft_extend_batch(
      extend_input, mask_valid_tokens, std::move(token_count_gather));
  const auto& offsets = input_params.attention.device.q_cu_seq_lens;
  const auto last_query_indices = [&] {
    return offsets.slice(/*dim=*/0, /*start=*/1) - 1;
  };
  extend_input.sampling_params.logits_indices() =
      enable_graph
          ? logits_indices_.get(batch_ctx.num_requests, last_query_indices)
          : last_query_indices();
  extend_input.runtime.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
  return extend_input;
}

ForwardInput MTPWorkerImpl::prepare_draft_inputs(const ForwardInput& input,
                                                 int32_t draft_idx) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  ForwardInput draft_input =
      make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
  draft_input.input_params.attn_metadata.reset();
  prepare_draft_sampling(options_.enable_probabilistic_draft(),
                         draft_input.sampling_params);
  draft_input.runtime.metadata_ready_event.reset();

  auto& input_params = draft_input.input_params;
  input_params.embedding.input_embedding = torch::Tensor();
  pad_idle_dp_token_counts(input_params.parallel,
                           /*query_width=*/1);
  if (!draft_impl_->has_request_state_cache()) {
    input_params.num_accepted_tokens = torch::Tensor();
    input_params.num_accepted_tokens_host.clear();
  }
  const int32_t block_size = logical_block_size();
  const auto batch_ctx = make_decode_batch_context(input);
  DecodeBuildBuffers buf;
  prepare_decode_buffers(buf,
                         batch_ctx,
                         static_cast<size_t>(batch_ctx.num_requests),
                         /*emit_block_tables=*/false,
                         /*emit_token=*/false);
  buf.out_kv_seq_lens.reserve(batch_ctx.num_requests);

  for (int32_t seq_id = 0; seq_id < batch_ctx.num_requests; ++seq_id) {
    append_decode_token(batch_ctx,
                        {.req_id = seq_id, .position_offset = draft_idx},
                        block_size,
                        buf);
    append_decode_request(batch_ctx, seq_id, block_size, buf);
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

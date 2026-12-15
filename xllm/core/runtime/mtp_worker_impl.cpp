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
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/common/constants.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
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
  if (!block_tables.defined() || block_tables.size(/*dim=*/1) == 0) {
    auto slots =
        torch::zeros({cache_positions.numel()},
                     cache_positions.options().dtype(/*dtype=*/torch::kInt));
    auto shared_slots = shared_block_tables.defined()
                            ? torch::full_like(slots, kPadSlotId)
                            : torch::Tensor();
    return {std::move(slots), std::move(shared_slots)};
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
  auto slots = (pages * block_size + offsets)
                   .masked_fill_(padding | pages.lt(/*other=*/0), /*value=*/0)
                   .to(/*dtype=*/torch::kInt)
                   .flatten();
  torch::Tensor shared_slots;
  if (shared_block_tables.defined()) {
    // Logical page zero is writable scratch for ordinary storage. Shared read
    // tables redirect it to immutable padding, so those writes must be skipped.
    const auto shared_pages = gather_pages(shared_block_tables);
    shared_slots = (shared_pages * block_size + offsets)
                       .masked_fill_(padding | pages.le(/*other=*/0) |
                                         shared_pages.lt(/*other=*/0),
                                     kPadSlotId)
                       .to(/*dtype=*/torch::kInt)
                       .flatten();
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
    const bool uses_scalar_positions =
        target_args.rope_scaling_rope_type() != "mrope";
    const auto& draft_type =
        draft_impl_->context_.get_model_args().model_type();
    draft_position_offset_ =
        SpeculativeConfig::is_mtp_algorithm(options_.speculative_algorithm()) &&
                (is_glm5_next_family(draft_type) ||
                 is_qwen3_5_mtp_model_type(draft_type))
            ? -1
            : 0;
    use_verified_draft_prefix_ =
        supports_device_extend() && uses_scalar_positions &&
        has_linear_attention_layers(target_args) &&
        draft_position_offset_ == -1 && parallel_args_.cp_size() == 1 &&
        parallel_args_.kv_split_size_effective() == 1 &&
        options_.num_speculative_tokens() <= 16;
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
  drain_and_discard_first_draft();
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
  {
    auto draft_input =
        make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
    auto token_count_gather =
        launch_draft_query_token_count_gather(/*num_tokens=*/0);
    prepare_draft_extend_batch(draft_input, {}, std::move(token_count_gather));
    this->run_draft_forward(draft_input,
                            forward_inputs.draft_forward_inputs.front(),
                            prepare_stream_.get())
        .value();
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
  output.sample_output.clear_embeddings();
  finalize_forward(output, std::move(forward_inputs));
  return output;
}

std::optional<ForwardOutput> MTPWorkerImpl::step_prefill(
    const ForwardInput& input) {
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
  if (!draft_prefix_contexts_.empty()) {
    for (const int32_t embedding_id : embedding.embedding_ids) {
      draft_prefix_contexts_.erase(embedding_id);
    }
  }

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
  this->run_draft_forward(prefill_input,
                          forward_inputs.draft_forward_inputs.front(),
                          prepare_stream_.get())
      .value();
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());

  if (has_sampled_requests) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    torch::Tensor mrope_positions;
    const auto& positions = input.host_positions();
    if (uses_target_mrope_positions(positions)) {
      mrope_positions = positions.index_select(
          /*dim=*/1,
          to_cpu_contiguous(input.sampling_params.logits_indices(),
                            /*dtype=*/torch::kInt64));
    }
    embedding_cache_->write_prefill_target_context(
        embedding.embedding_ids,
        embedding.request_ids,
        sampled_token_ids,
        output.sample_output.embeddings,
        mrope_positions);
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

std::optional<ForwardOutput> MTPWorkerImpl::step_decode(
    const ForwardInput& raw_input) {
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
  const bool has_bootstrap = embedding.mtp_bootstrap_embeddings.defined();
  if (has_bootstrap) {
    const auto& bootstrap_request_indices = embedding.mtp_bootstrap_row_idxes;
    CHECK_EQ(embedding.mtp_bootstrap_embeddings.size(/*dim=*/0),
             static_cast<int64_t>(bootstrap_request_indices.size()));
    for (const int32_t request_index : bootstrap_request_indices) {
      CHECK_LT(static_cast<size_t>(request_index),
               embedding.embedding_ids.size())
          << "invalid MTP bootstrap row index";
    }
  }
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  const auto graph_block_table_capacity =
      decode_graph_block_table_capacity(raw_input);
  bool matching_device_target_context = false;
  bool batch_context_ready = false;
  if (can_prepare_draft_extend_on_device(raw_input)) {
    const auto& target_context = pending_target_context_;
    matching_device_target_context =
        target_context && target_context->positions_.defined() &&
        target_context->failed_sequence_indices_.empty() &&
        target_context->embedding_ids_ == embedding.embedding_ids &&
        target_context->request_ids_ == embedding.request_ids;
    batch_context_ready = device_target_context_ready_for_batch(raw_input);
  }
  const bool defer_host_decode_update =
      matching_device_target_context && batch_context_ready;
  ForwardInput input = raw_input.clone();
  if (defer_host_decode_update || !embedding.linear_state_ids.empty() ||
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
  if (!defer_host_decode_update) {
    drain_and_discard_first_draft();
    flush_pending_target_context();
    if (matching_device_target_context) {
      device_context_ready_embedding_ids_ =
          input.input_params.embedding.embedding_ids;
      device_context_ready_request_ids_ =
          input.input_params.embedding.request_ids;
    } else if (!batch_context_ready) {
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

  if (has_bootstrap) {
    const Slice<int32_t> token_ids = tensor_slice(input.token_ids_host);
    const auto& positions = input.host_positions();
    const bool use_mrope = uses_target_mrope_positions(positions);
    const auto& bootstrap_request_indices = embedding.mtp_bootstrap_row_idxes;
    const torch::Tensor bootstrap_embeddings =
        safe_to(embedding.mtp_bootstrap_embeddings,
                torch::dtype(dtype_).device(device_));
    for (size_t i = 0; i < bootstrap_request_indices.size(); ++i) {
      const int32_t request_index = bootstrap_request_indices[i];
      embedding_cache_->write_mtp_bootstrap_context(
          embedding.embedding_ids[request_index],
          embedding.request_ids[request_index],
          token_ids[request_index],
          bootstrap_embeddings.select(/*dim=*/0, i),
          use_mrope ? positions.select(/*dim=*/1, request_index)
                    : torch::Tensor());
    }
  }

  const auto resolve_host_decode_input = [&]() {
    if (defer_host_decode_update) {
      flush_pending_target_context();
    }
    auto states = embedding_cache_->read_decode_states(embedding.embedding_ids,
                                                       embedding.request_ids);
    if (defer_host_decode_update || !raw_params.meta.is_graph_warmup) {
      const auto token_ids = defer_host_decode_update
                                 ? Slice<int32_t>()
                                 : tensor_slice(input.token_ids_host);
      const bool allow_placeholder = enable_schedule_overlap();
      for (size_t i = 0; i < states.size(); ++i) {
        const auto& state = states[i];
        CHECK(!state.accepted_token_ids_.empty())
            << "MTP decode missing target state, request_id="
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

  if (!pending_draft_context_) {
    const auto last_states = defer_host_decode_update
                                 ? std::vector<EmbeddingCache::DecodeState>{}
                                 : resolve_host_decode_input();
    if (uses_device_verifier_prefix(raw_params)) {
      current_draft_input = prepare_draft_prefix(input, last_states);
    } else {
      prepare_stream_->wait_stream(*compute_stream_);
      current_draft_input = prepare_draft_extend_inputs(input, last_states);
      if (defer_host_decode_update) {
        c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
        prepare_draft_from_pending_target(current_draft_input);
      }
    }
  }

  draft_outputs.reserve(num_speculative_tokens);
  const bool reuse_mtp_topk_state = layer::is_mtp_dsa_topk_reuse_enabled(
      draft_impl_->context_.get_model_args());
  MtpTopkStatePtr mtp_topk_state;
  for (int32_t draft_idx = 0; draft_idx < num_speculative_tokens; ++draft_idx) {
    const bool is_final_draft = draft_idx == num_speculative_tokens - 1;
#if defined(USE_NPU)
    const auto& host_attention = input.input_params.attention.host;
    if (is_final_draft && graph_block_table_capacity && num_sequences == 1 &&
        host_attention.block_tables.defined() &&
        embedding.linear_state_ids.size() == 1 &&
        host_attention.kv_seq_lens.size() == 1) {
      if (auto* llm_target = dynamic_cast<LLMWorkerImpl*>(impl_.get())) {
        const auto accepted_prefix_lengths =
            embedding_cache_->read_accepted_prefix_lengths(
                embedding.embedding_ids, embedding.request_ids);
        const DecodeGraphTaskSignal signal{
            .linear_state_id = embedding.linear_state_ids.front(),
            .num_accepted_tokens = accepted_prefix_lengths.front(),
            .max_kv_seq_len = int64_t{host_attention.kv_seq_lens.front()} +
                              num_speculative_tokens,
        };
        llm_target->prepare_decode_graph_tasks(signal, *compute_stream_);
      }
    }
#endif
    if (reuse_mtp_topk_state) {
      current_draft_input.input_params.mtp_topk_state = mtp_topk_state;
    }
    if (pending_draft_context_) {
      auto& pending = *pending_draft_context_;
      forward_inputs.draft_forward_inputs.front() =
          std::move(pending.prepared_input);
      draft_outputs.emplace_back(std::move(pending.output));
      pending_draft_context_.reset();
    } else {
      draft_outputs.emplace_back(
          run_draft_forward(current_draft_input,
                            forward_inputs.draft_forward_inputs[draft_idx])
              .value());
    }

    ForwardOutput& draft_output = draft_outputs.back();
    SampleOutput& draft_sample = draft_output.sample_output;
    CHECK_EQ(draft_sample.next_tokens.numel(), num_sequences)
        << "draft token count must match num_sequences";

    if (defer_host_decode_update && draft_idx == 0) {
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

    const SamplingParameters& draft_sampling_params =
        forward_inputs.draft_forward_inputs[draft_idx].sampling_params;
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    if (reuse_mtp_topk_state && !is_final_draft) {
      const auto& state = draft_output.mtp_topk_state;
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
    if (draft_sampling_params.sampling_mode() == SamplingMode::GREEDY ||
        input.sampling_params.seeds().defined()) {
      draft_output.logits.reset();
    }
    maybe_broadcast_spec_tokens(draft_sample.next_tokens,
                                draft_sampling_params.sampling_mode());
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
  const bool use_verifier_prefix = uses_device_verifier_prefix(params);
  const bool use_device_extend = can_prepare_draft_extend_on_device(input);
  const bool retain_device_context = use_verifier_prefix || use_device_extend;
  std::optional<ForwardInput> next_first_draft_input;
  if (use_device_extend && !has_json &&
      device_target_context_ready_for_batch(input)) {
    const Slice<int32_t> kv_lengths(params.attention.host.kv_seq_lens,
                                    batch_size);
    const auto max_position =
        draft_impl_->context_.get_model_args().max_position_embeddings();
    if (std::ranges::max(kv_lengths) <= max_position - num_val_tokens) {
      next_first_draft_input.emplace(prepare_draft_extend_inputs(input, {}));
    }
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
    if (draft_outputs.front().logits.defined()) {
      std::vector<torch::Tensor> draft_logit_steps;
      draft_logit_steps.reserve(draft_outputs.size());
      for (const auto& draft_output : draft_outputs) {
        draft_logit_steps.push_back(draft_output.logits);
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
                           : first_positions.contiguous();
      const int32_t position_offset =
          use_verifier_prefix ? 0 : draft_position_offset_;
      if (position_offset != 0) {
        base_positions = base_positions + position_offset;
      }
      base_kv_seq_lens =
          request_kv_seq_lens - (num_val_tokens - 1 - position_offset);
    }

    if (use_verifier_prefix) {
      const auto& embedding = target_decode_input.input_params.embedding;

      // The verifier output pool can reuse token and hidden-state storage.
      const auto& verified_tokens = val_output.next_tokens;
      const auto tokens = verified_tokens.scalar_type() == torch::kInt
                              ? verified_tokens.clone()
                              : verified_tokens.to(/*dtype=*/torch::kInt,
                                                   /*non_blocking=*/true);
      const auto hidden = target_hidden_states.clone();
      for (int64_t row = 0; row < batch_size; ++row) {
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
  auto& embedding = target_decode_input.input_params.embedding;
  if (use_verifier_prefix) {
    for (const size_t row : failed_sequence_indices) {
      draft_prefix_contexts_.erase(embedding.embedding_ids[row]);
    }
  } else if (!draft_prefix_contexts_.empty()) {
    for (int32_t id : embedding.embedding_ids) {
      draft_prefix_contexts_.erase(id);
    }
  }
  if (enable_schedule_overlap()) {
    const auto& pending = pending_target_context_.emplace(PendingTargetContext{
        .embedding_ids_ = std::move(embedding.embedding_ids),
        .request_ids_ = std::move(embedding.request_ids),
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
      prepare_draft_from_pending_target(*next_first_draft_input);
      auto& pending_draft = pending_draft_context_.emplace();
      pending_draft.output = run_draft_forward(*next_first_draft_input,
                                               pending_draft.prepared_input)
                                 .value();
    }
    target_output.ready_event = std::move(target_context_ready_event);
    target_output.retained_inputs.emplace_back(
        std::make_shared<ForwardInputs>(std::move(forward_inputs)));
  } else {
    CHECK(target_context_ready_event == nullptr ||
          target_context_ready_event->synchronize())
        << "failed to wait for pending MTP target context";
    embedding_cache_->write_target_context(embedding.embedding_ids,
                                           embedding.request_ids,
                                           accepted_tokens_host,
                                           target_hidden_states,
                                           failed_sequence_indices);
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

bool MTPWorkerImpl::uses_target_mrope_positions(
    const torch::Tensor& positions) const {
  return positions.dim() == 2 && draft_position_offset_ == -1;
}

bool MTPWorkerImpl::uses_device_verifier_prefix(
    const ModelParams& params) const {
  return use_verified_draft_prefix_ && params.multi_block_tables.empty();
}

bool MTPWorkerImpl::supports_device_extend() const {
  return draft_impl_->options().enable_graph() && Platform::is_npu() &&
         device_.unwrap().is_privateuseone() &&
         options_.npu_kernel_backend() == "TORCH" &&
         parallel_args_.dp_size() == 1;
}

bool MTPWorkerImpl::can_prepare_draft_extend_on_device(
    const ForwardInput& input) const {
  const auto& params = input.input_params;
  return !use_verified_draft_prefix_ && enable_schedule_overlap() &&
         supports_device_extend() && input.host_positions().dim() == 1 &&
         params.multi_block_tables.empty() &&
         params.attention.device.block_tables.defined();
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
    buffers.out_q_cu_seq_lens_.reserve(batch_size + 1);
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
      buffers.out_q_cu_seq_lens_.emplace_back(buffers.out_positions.size());
    }
    build_decode_input(draft_input, buffers);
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
    const int32_t accepted_len = state.accepted_token_ids_.size();
    const int32_t prefix_len = std::max(accepted_len, /*b=*/1);
    auto row_tokens = torch::full({width}, -1, token_options);
    auto row_hidden = torch::zeros({width, embedding_placeholder_.numel()},
                                   embedding_placeholder_.options());
    if (accepted_len > 0) {
      row_tokens.narrow(/*dim=*/0, /*start=*/0, accepted_len)
          .copy_(make_pinned_cpu_tensor(state.accepted_token_ids_),
                 /*non_blocking=*/true);
      row_hidden.narrow(/*dim=*/0, /*start=*/0, accepted_len)
          .copy_(state.accepted_embeddings_, /*non_blocking=*/true);
    } else {
      row_tokens.select(/*dim=*/0, /*index=*/0)
          .fill_(std::max(batch_context.token_ids[row], /*b=*/0));
    }
    tokens[row] = std::move(row_tokens);
    hidden[row] = std::move(row_hidden);
    positions[row] = torch::full(
        {},
        std::max(batch_context.positions[row] - prefix_len, /*b=*/0),
        input.positions.options());
    kv_lengths[row] = torch::full(
        {},
        std::max(batch_context.kv_seq_lens[row] - prefix_len, /*b=*/1),
        input.positions.options());
  }
  const torch::Tensor verifier_tokens = torch::stack(tokens);
  const torch::Tensor verifier_positions = torch::stack(positions);
  const torch::Tensor verifier_kv_seq_lens = torch::stack(kv_lengths);
  const auto& attention = draft_input.input_params.attention.device;
  auto& extend_mask = draft_input.input_params.expert.eplb_decode_token_mask;
  torch::Tensor valid;
  if (extend_mask.defined()) {
    valid = verifier_tokens.ge(/*other=*/0);
    extend_mask =
        (extend_mask.reshape({batch_size, 1}) * valid.to(extend_mask.options()))
            .flatten();
  }
  const auto& first = hidden.front();
  bool contiguous = first.is_contiguous();
  for (int32_t request_idx = 1; contiguous && request_idx < batch_size;
       ++request_idx) {
    contiguous = hidden[request_idx].is_alias_of(first) &&
                 hidden[request_idx].storage_offset() ==
                     first.storage_offset() + request_idx * first.numel();
  }
  draft_input.input_params.embedding.input_embedding =
      contiguous ? first.as_strided({batch_size * first.size(/*dim=*/0),
                                     first.size(/*dim=*/1)},
                                    first.strides())
                 : torch::stack(hidden).flatten(/*start_dim=*/0, /*end_dim=*/1);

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
  const auto lengths =
      valid.sum(/*dim=*/1, /*keepdim=*/false, /*dtype=*/torch::kLong);
  draft_input.sampling_params.logits_indices() =
      (torch::arange(batch_size, lengths.options()) * width + lengths - 1)
          .to(/*dtype=*/torch::kInt);
  draft_input.runtime.metadata_ready_event =
      compute_stream_->record_event_or_sync();
  return draft_input;
}

void MTPWorkerImpl::prepare_draft_from_pending_target(
    ForwardInput& draft_input) {
  const auto& verifier = *pending_target_context_;
  const int64_t width = verifier.tokens_.size(/*dim=*/1);
  const int32_t block_size = logical_block_size();
  const auto& attention = draft_input.input_params.attention.device;
  CHECK(compute_stream_->wait_event(draft_input.runtime.metadata_ready_event))
      << "failed to wait speculative metadata ready event";
  draft_input.runtime.metadata_ready_event.reset();

#if defined(USE_NPU)
  {
    auto output = kernel::npu::try_mtp_prepare_next_draft(
        verifier.tokens_,
        verifier.hidden_,
        embedding_placeholder_,
        verifier.positions_,
        verifier.kv_seq_lens_,
        attention.block_tables,
        block_size,
        attention.shared_full_block_table);
    if (output.has_value()) {
      auto& mask = draft_input.input_params.expert.eplb_decode_token_mask;
      if (mask.defined()) {
        mask *= verifier.tokens_.ge(/*other=*/0)
                    .flip(/*dims=*/{1})
                    .flatten()
                    .to(mask.options());
      }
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
  const auto query_offsets = torch::arange(width, accepted_lengths.options());
  const auto indices =
      query_offsets - (width - accepted_lengths.unsqueeze(/*dim=*/1));
  const auto padding = indices.lt(/*other=*/0);
  const auto draft_indices = indices.clamp_min(/*min=*/0);
  const auto position_bases = verifier.positions_.unsqueeze(/*dim=*/1);
  const auto kv_bases = verifier.kv_seq_lens_.unsqueeze(/*dim=*/1);
  const auto positions = position_bases + draft_indices + 1;
  const auto cache_positions =
      (kv_bases + draft_indices).masked_fill_(padding, /*value=*/-1);
  auto [cache_slots, shared_cache_slots] =
      decode_cache_slots(attention.block_tables,
                         attention.shared_full_block_table,
                         cache_positions,
                         block_size);
  set_draft_device_tensors(
      draft_input,
      {.token_ids_ = verifier.tokens_.gather(/*dim=*/1, draft_indices)
                         .masked_fill_(padding, /*value=*/0)
                         .flatten()
                         .to(draft_input.token_ids.options()),
       .positions_ = positions.flatten().to(draft_input.positions.options()),
       .kv_seq_lens_ = (verifier.kv_seq_lens_ + accepted_lengths)
                           .to(attention.kv_seq_lens.options()),
       .cache_slots_ = std::move(cache_slots),
       .shared_cache_slots_ = std::move(shared_cache_slots)});
  const auto hidden = verifier.hidden_.gather(
      /*dim=*/1,
      draft_indices.unsqueeze(/*dim=*/2).expand(
          {-1, -1, verifier.hidden_.size(/*dim=*/2)}));
  draft_input.input_params.embedding.input_embedding =
      torch::where(padding.unsqueeze(/*dim=*/2), embedding_placeholder_, hidden)
          .flatten(/*start_dim=*/0, /*end_dim=*/1);
  auto& mask = draft_input.input_params.expert.eplb_decode_token_mask;
  if (mask.defined()) {
    mask.masked_fill_(padding.flatten().to(mask.device()), /*value=*/0);
  }
}

void MTPWorkerImpl::drain_and_discard_first_draft() {
  if (!pending_draft_context_) {
    return;
  }

  // A stale draft still owns buffers referenced by the queued forward.
  const int32_t ret = compute_stream_->synchronize();
  CHECK_EQ(ret, 0) << "failed to drain stale MTP draft prelaunch";
  pending_draft_context_.reset();
}

ForwardInput MTPWorkerImpl::prepare_decode_inputs(
    const ForwardInput& input,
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
    accepted_prefix_lengths = embedding_cache_->read_accepted_prefix_lengths(
        embedding.embedding_ids, embedding.request_ids);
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
    const std::vector<EmbeddingCache::DecodeState>& last_states) {
  const bool enable_graph = draft_impl_->options().enable_graph();
  const int32_t verify_len = options_.num_speculative_tokens() + 1;
  const bool use_placeholder = last_states.empty();
  const int32_t position_advance =
      use_placeholder && !pending_target_context_ ? verify_len : 0;
  const auto batch_ctx = make_decode_batch_context(base_input);
  int32_t num_tokens = 0;
  if (enable_graph) {
    num_tokens = batch_ctx.num_requests * verify_len;
  } else {
    for (const auto& state : last_states) {
      num_tokens +=
          std::max<int32_t>(state.accepted_token_ids_.size(), /*b=*/1);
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
  auto& rotary = buffers.out_mrope_positions_;
  if (batch_ctx.num_rope_axes == 3 ||
      std::ranges::any_of(last_states, [](const auto& state) {
        return state.prefill_mrope_position_.defined();
      })) {
    rotary.resize(3 * static_cast<size_t>(num_tokens));
  }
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
    const auto* state = use_placeholder ? nullptr : &last_states[seq_id];
    const int32_t accepted_len = state ? state->accepted_token_ids_.size() : 0;
    const int32_t query_len =
        enable_graph ? verify_len : std::max(accepted_len, /*b=*/1);
    const int32_t leading_padding = query_len - accepted_len;
    if (state != nullptr) {
      if (leading_padding != 0) {
        expanded_embeddings.emplace_back(
            embedding_placeholder_.expand({leading_padding, -1}));
      }
      if (accepted_len != 0) {
        expanded_embeddings.emplace_back(state->accepted_embeddings_);
      }
      if (mask_padding) {
        mask_valid_tokens.insert(
            mask_valid_tokens.end(), leading_padding, /*value=*/0);
        mask_valid_tokens.insert(
            mask_valid_tokens.end(), accepted_len, /*value=*/1);
      }
    }
    const int32_t* mrope_position =
        state && state->prefill_mrope_position_.defined()
            ? state->prefill_mrope_position_.const_data_ptr<int32_t>()
            : nullptr;
    for (int32_t query_idx = 0; query_idx < query_len; ++query_idx) {
      const int32_t accepted_idx = query_idx - leading_padding;
      const bool valid = accepted_idx >= 0;
      DecodeTokenInput token_input;
      token_input.req_id = seq_id;
      token_input.token_id =
          valid ? state->accepted_token_ids_[accepted_idx] : 0;
      token_input.position_offset =
          position_advance +
          (valid ? accepted_idx - accepted_len + 1 + draft_position_offset_
                 : 0);
      if (!valid) {
        token_input.cache_slot_override = placeholder_slot;
      } else if (!rotary.empty()) {
        const auto token_index = buffers.out_positions.size();
        for (int32_t axis = 0; axis < 3; ++axis) {
          const int32_t source_axis = axis % batch_ctx.num_rope_axes;
          rotary[axis * num_tokens + token_index] =
              mrope_position
                  ? mrope_position[axis]
                  : batch_ctx.positions[source_axis * batch_ctx.num_requests +
                                        seq_id] +
                        token_input.position_offset;
        }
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
  const int32_t position_offset = draft_idx + 1 + draft_position_offset_;
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  ForwardInput draft_input =
      make_llm_draft_input(input, draft_impl_->uses_shared_static_kv_cache());
  if (draft_position_offset_ != 0) {
    draft_input.input_params.attn_metadata.reset();
  }
  prepare_draft_sampling(options_.enable_probabilistic_draft(),
                         draft_input.sampling_params);
  draft_input.runtime.metadata_ready_event.reset();

  auto& input_params = draft_input.input_params;
  input_params.embedding.input_embedding = torch::Tensor();
  pad_idle_dp_token_counts(input_params.parallel,
                           /*query_width=*/1);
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

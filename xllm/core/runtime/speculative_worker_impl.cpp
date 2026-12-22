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

#include "core/runtime/speculative_worker_impl.h"

#include <algorithm>
#include <memory>
#include <utility>

#include "core/common/constants.h"
#include "core/common/types.h"
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/constrained/json_object_grammar.h"
#include "core/framework/eplb/eplb_utils.h"
#include "core/framework/model/model_args.h"
#include "core/kv_cache/layout/kv_cache_allocation.h"
#include "core/runtime/speculative_model_worker_impl.h"
#include "core/util/tensor_helper.h"
#include "core/util/utils.h"
#include "runtime/decode_graph_bucket.h"

namespace xllm {

void prepare_dummy_input(ForwardInput& input, const WorkerImpl& worker) {
  auto& params = input.input_params;
  const auto& context = worker.context_;
  const auto& parallel = context.get_parallel_args();
  if (params.meta.num_sequences != 0 ||
      params.meta.batch_forward_type.is_empty() ||
      (parallel.dp_size() <= 1 && parallel.ep_size() <= 1 &&
       parallel.mapping_data().empty())) {
    return;
  }
  int32_t query_width = context.num_decode_tokens_per_req();
  const auto& token_counts = params.parallel.dp_global_token_nums;
  if (token_counts.size() == static_cast<size_t>(parallel.dp_size())) {
    const auto* dp_group = parallel.dp_local_process_group_;
    const int32_t dp_rank = dp_group ? dp_group->rank() : 0;
    if (token_counts[dp_rank] > 0) {
      query_width = token_counts[dp_rank];
    }
  }
  if (query_width == 1 && input.token_ids.defined() &&
      input.token_ids.numel() != 0) {
    return;
  }
  build_dummy_forward_input(input, query_width, context);
  if (query_width == 1) {
    return;
  }
  params.embedding.input_embedding = torch::Tensor();
  params.embedding.linear_state_indices =
      params.embedding.linear_state_indices.narrow(
          /*dim=*/0, /*start=*/0, /*length=*/1);
  params.attn_metadata.reset();
  params.attention = {};
  if (params.meta.batch_forward_type.is_decode()) {
    DecodeBuildBuffers buffers;
    buffers.out_block_table_stride = 1;
    buffers.out_q_cu_seq_lens_ = {0, query_width};
    buffers.out_kv_seq_lens = {query_width};
    buffers.out_new_cache_slots.assign(query_width, kPadSlotId);
    buffers.out_block_tables = {kPaddingBlockId};
    buffers.out_paged_kv_indptr = {0, 1};
    buffers.out_paged_kv_indices = {kPaddingBlockId};
    buffers.out_paged_kv_last_page_len = {query_width};
    build_decode_metadata(params, buffers);
    params.meta.num_sequences = 0;
  } else {
    params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
    params.meta.q_max_seq_len = query_width;
    params.meta.kv_max_seq_len = query_width;
    params.attention.host.q_cu_seq_lens = {0, query_width};
    params.attention.host.kv_seq_lens = {query_width};
    params.attention.host.kv_cache_tokens_nums = {0};
    params.attention.host.new_cache_slots.assign(query_width, kPadSlotId);
    // Multi-token padding bypasses the one-token dummy path. Paged attention
    // still needs valid block addresses even though all writes are dropped.
    const int32_t logical_block_size =
        worker.options().block_size() * parallel.kv_split_size_effective();
    const int32_t num_blocks = util::ceil_div(query_width, logical_block_size);
    params.attention.host.block_tables =
        torch::full({1, num_blocks}, kPaddingBlockId, torch::kInt32);
  }
  params.attention.rebuild_device_buffer(context.get_tensor_options().device());
}

void scale_decode_parallel_token_counts(ModelParams& params,
                                        int32_t query_width) {
  scale_parallel_token_counts(params.parallel, query_width);
  params.expert.eplb_decode_token_mask = eplb::expand_decode_token_mask(
      params.expert.eplb_decode_token_mask, query_width);
}

SpeculativeWorkerImpl::SpeculativeWorkerImpl(const ParallelArgs& parallel_args,
                                             const torch::Device& device,
                                             const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options, parallel_args.dp_size() > 1) {
  auto target_options = options;
  if (options.draft_model_path()) {
    target_options.enable_graph_aux_hidden_states(true);
  }
  target_options.enable_schedule_overlap(/*enable_schedule_overlap=*/false);
  auto prepare_input = [this](ForwardInput& input) {
    ::xllm::prepare_dummy_input(input, *impl_);
#if defined(USE_NPU)
    if (!impl_->uses_npu_dp_ep_padding()) {
      return;
    }
    auto& params = input.input_params;
    const auto& tokens = params.parallel.dp_global_token_nums;
    const auto& raw_tokens = params.parallel.raw_dp_global_token_nums;
    const auto& target_options = impl_->options();
    const bool graph_decode =
        params.meta.batch_forward_type.is_decode() &&
        params.meta.q_max_seq_len <= 1 && target_options.enable_graph() &&
        tokens.size() > 1 &&
        params.parallel.dp_is_decode.size() == tokens.size() &&
        std::all_of(params.parallel.dp_is_decode.begin(),
                    params.parallel.dp_is_decode.end(),
                    [](int32_t decode) { return decode != 0; });
    if (graph_decode) {
      const int32_t max_tokens =
          *std::max_element(tokens.begin(), tokens.end());
      const int32_t bucket =
          static_cast<int32_t>(runtime::get_decode_graph_token_bucket(
              max_tokens,
              target_options.enable_graph_mode_decode_no_padding()));
      if (std::any_of(tokens.begin(), tokens.end(), [bucket](int32_t count) {
            return count != bucket;
          })) {
        const auto padded_tokens =
            runtime::get_decode_graph_dp_token_counts(tokens, bucket);
        params.parallel.dp_ep_padding_data = impl_->build_dp_ep_padding_data(
            padded_tokens,
            raw_tokens.empty() ? tokens : raw_tokens,
            /*is_prefill=*/false);
        return;
      }
    }
    impl_->prepare_dp_ep_padding(params);
#endif
  };
  impl_ =
      std::make_unique<SpeculativeModelWorkerImpl>(parallel_args,
                                                   device,
                                                   target_options,
                                                   parallel_args.dp_size() > 1,
                                                   std::move(prepare_input),
                                                   /*target_context=*/nullptr);
}

SpeculativeWorkerImpl::~SpeculativeWorkerImpl() {
  drain_pending_execution();
  // Draft-model subclasses shut down the shared transfer's threadpool first
  // (see ~DraftModelSpecWorkerImpl); this base only releases refs.
  impl_->clear_hierarchy_kv_transfer();
  clear_hierarchy_kv_transfer();
}

void SpeculativeWorkerImpl::drain_pending_execution() {
  WorkerImpl::drain_pending_execution();
  impl_->drain_pending_execution();
}

bool SpeculativeWorkerImpl::init_model(const std::string& model_weights_path,
                                       int32_t random_seed,
                                       MasterStatus master_status) {
  // Base class only loads the target model.
  bool result = true;
  if (impl_->get_status() == WorkerImpl::Status::UNINITIALIZED) {
    result = impl_->WorkerImpl::init_model(
        model_weights_path, random_seed, master_status);
    if (result) {
      dtype_ = impl_->dtype();
    }
  }
  return result;
}

bool SpeculativeWorkerImpl::allocate_kv_cache(
    const KVCacheAllocation& allocation) {
  return allocate_target_kv_cache(allocation, /*with_transfer=*/false);
}

bool SpeculativeWorkerImpl::allocate_kv_cache_with_transfer(
    const KVCacheAllocation& allocation) {
  return allocate_target_kv_cache(allocation, /*with_transfer=*/true);
}

void SpeculativeWorkerImpl::prepare_target_hierarchy_kv_transfer(
    std::shared_ptr<HierarchyKVTransfer> draft_transfer) {
  const auto target_transfer = impl_->get_hierarchy_kv_transfer();
  if (!hierarchy_kv_transfer_) {
    auto transfer = target_transfer ? target_transfer : draft_transfer;
    if (!transfer) {
      transfer = impl_->create_hierarchy_kv_transfer(*compute_stream_);
    }
    set_hierarchy_kv_transfer(std::move(transfer));
  }
  if (target_transfer) {
    CHECK_EQ(target_transfer.get(), hierarchy_kv_transfer_.get())
        << "Speculative target worker hierarchy KV cache transfer changed "
           "unexpectedly.";
  } else {
    impl_->bind_hierarchy_kv_transfer(hierarchy_kv_transfer_,
                                      HierarchyKVTransfer::CacheRole::TARGET);
  }
}

bool SpeculativeWorkerImpl::allocate_target_kv_cache(
    const KVCacheAllocation& allocation,
    bool with_transfer) {
  // A model-based draft pre-binds both caches and finalizes them together.
  // Suffix receives transfer RPCs here, but only its target owns KV tensors.
  const bool target_only_host_cache =
      options_.host_blocks_factor() > 1.0 && !hierarchy_kv_transfer_;
  if (target_only_host_cache) {
    prepare_target_hierarchy_kv_transfer(/*draft_transfer=*/nullptr);
  }
  bool allocated;
  if (!with_transfer) {
    allocated = impl_->allocate_kv_cache(allocation);
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
  } else if (kv_transfer_) {
    allocated =
        impl_->allocate_kv_cache_with_transfer(kv_transfer_, allocation);
#endif
  } else {
    allocated = impl_->allocate_kv_cache_with_transfer(allocation);
  }
  if (allocated && target_only_host_cache) {
    hierarchy_kv_transfer_->finalize_registration();
  }
  return allocated;
}

std::shared_ptr<const JsonObjectGrammar>
SpeculativeWorkerImpl::ensure_json_object_grammar(bool reasoning_enabled) {
  return impl_->ensure_json_object_grammar(reasoning_enabled);
}

std::optional<ForwardOutput> SpeculativeWorkerImpl::step(
    const ForwardInput& input) {
  auto& mutable_params = input.input_params;
  set_hierarchy_layer_synchronizer(mutable_params);
  const bool is_decode = mutable_params.meta.batch_forward_type.is_decode();
  bool run_speculative_decode = false;
  if (is_decode) {
    const auto& dp_token_nums = mutable_params.parallel.dp_global_token_nums;
    const auto& dp_is_decode = mutable_params.parallel.dp_is_decode;
    if (dp_is_decode.empty()) {
      run_speculative_decode = dp_token_nums.size() <= 1;
    } else if (dp_is_decode.size() == dp_token_nums.size()) {
      for (size_t i = 0; i < dp_is_decode.size(); ++i) {
        if (dp_token_nums[i] == 0) {
          continue;
        }
        run_speculative_decode = dp_is_decode[i] == 1;
        if (!run_speculative_decode) {
          break;
        }
      }
    }
  }
  if (input.input_params.meta.num_sequences == 0 ||
      input.token_ids.numel() == 0) {
    if (is_decode && !run_speculative_decode) {
      // Realign a non-speculative decode rank to EMPTY so every rank agrees
      // on the batch type. Only this branch needs its own copy.
      ForwardInput aligned_input = input.clone();
      aligned_input.input_params.meta.batch_forward_type =
          BatchForwardType::EMPTY;
      return step_empty(aligned_input);
    }
    return step_empty(input);
  }

  if (run_speculative_decode) {
    return step_decode(input);
  }
  return step_prefill(input);
}

ForwardOutput SpeculativeWorkerImpl::run_target_forward(
    const ForwardInput& input) {
  return impl_->step_async(input).get().value();
}

ForwardOutput finalize_verify_output(
    ForwardOutput target_output,
    SampleOutput val_output,
    const std::vector<JsonObjectGrammarState>& json_object_states) {
  CHECK(json_object_states.empty() ||
        json_object_states.size() >=
            static_cast<size_t>(val_output.next_tokens.size(/*dim=*/0)))
      << "verification constraint mask has fewer rows than tokens";
  auto& constrained_mask = target_output.verify_json_object_mask_.emplace();
  constrained_mask.reserve(json_object_states.size());
  for (const JsonObjectGrammarState& state : json_object_states) {
    constrained_mask.push_back(static_cast<char>(state.initialized()));
  }
  target_output.sample_output = std::move(val_output);
  return target_output;
}

std::optional<ForwardOutput> SpeculativeWorkerImpl::finalize_step_output(
    ForwardOutput output,
    std::optional<SampleOutput> verify_output,
    const std::vector<JsonObjectGrammarState>& json_object_states) const {
  if (!this->enable_schedule_overlap() && !this->is_driver() &&
      !this->options_.eplb_worker_config().enabled) {
    return std::nullopt;
  }
  if (verify_output) {
    return finalize_verify_output(
        std::move(output), std::move(*verify_output), json_object_states);
  }
  return output;
}

std::optional<ForwardOutput> SpeculativeWorkerImpl::step_target_async(
    const ForwardInput& input,
    ForwardInput& processed_input,
    Stream* prepare_stream,
    ForwardCompletion completion) {
  Stream* input_stream =
      prepare_stream ? prepare_stream : compute_stream_.get();
  impl_->prepare_work_before_execute(input,
                                     processed_input,
                                     input_stream,
                                     input_stream != compute_stream_.get());
  return impl_->execute_no_sync_on_stream(
      processed_input, *compute_stream_, completion);
}

int32_t SpeculativeWorkerImpl::logical_block_size() const {
  return options_.block_size() * parallel_args_.kv_split_size_effective();
}

void SpeculativeWorkerImpl::correct_target_decode_positions(
    ForwardInput& input) const {
  auto& attention = input.input_params.attention.host;
  const torch::Tensor& block_tables = attention.block_tables;
  const int64_t num_requests_with_blocks =
      block_tables.defined() && block_tables.dim() == 2
          ? block_tables.size(/*dim=*/0)
          : 0;
  const int32_t verify_lens = options_.num_speculative_tokens() + 1;
  const int32_t allocated_kv_len =
      num_requests_with_blocks == 0
          ? 0
          : static_cast<int32_t>(block_tables.size(/*dim=*/1)) *
                logical_block_size();
  const int32_t max_valid_position = allocated_kv_len - verify_lens;
  const bool positions_decoupled =
      !impl_->context_.get_model_args().rope_scaling_mrope_section().empty();
  auto* positions = input.positions_host.mutable_data_ptr<int32_t>();

  for (int32_t seq_id = 0; seq_id < input.input_params.meta.num_sequences;
       ++seq_id) {
    int32_t& position = positions[seq_id];
    int32_t& kv_len = attention.kv_seq_lens[seq_id];
    int32_t expected_kv_len = positions_decoupled ? kv_len : position + 1;
    if (seq_id < num_requests_with_blocks && position > max_valid_position) {
      CHECK_GE(max_valid_position, 0)
          << "decode context block table is too small for validation, "
          << "seq_id=" << seq_id << ", allocated_kv_len=" << allocated_kv_len
          << ", verify_lens=" << verify_lens;
      CHECK_LE(position - max_valid_position, verify_lens)
          << "decode context position exceeds allocated blocks, seq_id="
          << seq_id << ", current_position=" << position
          << ", current_kv_len=" << kv_len
          << ", allocated_kv_len=" << allocated_kv_len;
      position = max_valid_position;
      expected_kv_len = position + 1;
      kv_len = std::min(kv_len, expected_kv_len);
    }
    if (kv_len < expected_kv_len) {
      CHECK_LE(expected_kv_len - kv_len, verify_lens)
          << "decode context kv_len lag is too large, seq_id=" << seq_id
          << ", current_position=" << position << ", current_kv_len=" << kv_len;
      kv_len = expected_kv_len;
    } else if (kv_len > expected_kv_len) {
      position = kv_len - 1;
    }
  }
}

void SpeculativeWorkerImpl::prepare_validate_inputs(
    const ForwardInput& input,
    ForwardInput& validate_input,
    std::span<const int32_t> host_draft_tokens) {
  ForwardInput host_input = input.clone();
  host_input.runtime.metadata_ready_event.reset();
  std::vector<JsonObjectGrammarState> json_states =
      std::move(host_input.json_object_states);
  std::vector<JsonObjectGrammarSnapshot> json_snapshots =
      std::move(host_input.json_object_state_snapshots);
  clear_all_sampling_fields(host_input.sampling_params);
  validate_input = host_input.to(device_, dtype_);
  if (!host_input.runtime.device_tensors_ready &&
      host_input.runtime.input_host_buffer_has_layout) {
    clear_all_sampling_fields(validate_input.sampling_params);
  }
  validate_input.json_object_states = std::move(json_states);
  validate_input.json_object_state_snapshots = std::move(json_snapshots);
  validate_input.skip_sampling_for_logits_only = true;
  auto& input_params = validate_input.input_params;
  const int32_t num_val_tokens = options_.num_speculative_tokens() + 1;
  DecodeBuildBuffers buf =
      expand_decode_inputs(input, num_val_tokens, options_.block_size());
  if (!host_draft_tokens.empty()) {
    const int32_t num_draft_tokens = num_val_tokens - 1;
    for (int32_t sequence_index = 0;
         sequence_index < input.input_params.meta.num_sequences;
         ++sequence_index) {
      std::copy_n(
          host_draft_tokens.begin() + sequence_index * num_draft_tokens,
          num_draft_tokens,
          buf.out_token_ids.begin() + sequence_index * num_val_tokens + 1);
    }
  }
  build_decode_input(validate_input, buf);

  validate_input.sampling_params.logits_indices() =
      arange_indices(validate_input.token_ids.numel(), device_);

  scale_decode_parallel_token_counts(input_params, num_val_tokens);
}

}  // namespace xllm

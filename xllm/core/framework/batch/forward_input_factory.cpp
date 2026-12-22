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

#include "core/framework/batch/forward_input_factory.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>

#include "core/framework/batch/batch_group.h"
#include "core/framework/batch/shared_kv_mapping_tracker.h"
#include "core/framework/eplb/eplb_controller.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/framework/model/seq_lens.h"
#include "core/util/threadpool.h"
#include "core/util/utils.h"

namespace xllm {
namespace {

// Compute the decoder tail sizes from the scheduled batch before forward.
// All DP ranks can then skip the decoder together or join its MoE collectives
// without gathering row counts from the device.
template <typename Input>
std::vector<int32_t> decoder_replay_dp_token_counts(
    const std::vector<Input>& inputs,
    const std::vector<int32_t>& dp_token_counts) {
  if (inputs.size() == 1 ||
      std::none_of(inputs.begin(), inputs.end(), [](const Input& input) {
        return !input.input_params.meta.swa_replay.decoder_starts.empty();
      })) {
    return {};
  }

  std::vector<int32_t> counts = dp_token_counts;
  for (size_t rank = 0; rank < inputs.size(); ++rank) {
    const auto& params = inputs[rank].input_params;
    const auto& starts = params.meta.swa_replay.decoder_starts;
    if (starts.empty()) {
      // Decode-only ranks retain all their query rows. Idle ranks retain none.
      continue;
    }
    const auto& lengths = params.attention.host;
    const auto queries = util::q_seq_lens_view(lengths.q_cu_seq_lens);
    int32_t rows = 0;
    for (size_t seq = 0; seq < starts.size(); ++seq) {
      const int32_t query_len = queries[seq];
      const int32_t end = lengths.kv_seq_lens[seq];
      rows += std::clamp(end - std::max(0, starts[seq]), 0, query_len);
    }
    counts[rank] = rows;
  }
  return counts;
}

int32_t compute_kv_block_headroom(const Batch& batch,
                                  const ForwardInput& input,
                                  int32_t kv_split_size) {
  const auto& params = input.input_params;
  if (params.meta.num_sequences == 0) {
    return std::numeric_limits<int32_t>::max();
  }
  if (input.uses_mrope() || !params.multi_block_tables.empty() ||
      !params.attention.host.block_tables.defined() ||
      params.attention.host.block_tables.dim() != 2) {
    return 0;
  }
  const size_t num_seqs = static_cast<size_t>(params.meta.num_sequences);
  if (batch.size() < num_seqs ||
      params.attention.host.kv_seq_lens.size() < num_seqs) {
    return 0;
  }
  const int64_t split = std::max<int64_t>(1, kv_split_size);
  int32_t min_headroom = std::numeric_limits<int32_t>::max();
  for (size_t seq_idx = 0; seq_idx < num_seqs; ++seq_idx) {
    const Sequence* seq = batch[seq_idx];
    if (seq == nullptr) {
      return 0;
    }
    const auto blocks = seq->kv_state().blocks(BlockType::KV);
    if (blocks.empty() || blocks.front().size() == 0) {
      return 0;
    }
    const int64_t allocated_tokens =
        static_cast<int64_t>(blocks.size()) *
        static_cast<int64_t>(blocks.front().size()) * split;
    const int64_t used_tokens =
        static_cast<int64_t>(params.attention.host.kv_seq_lens[seq_idx]);
    const int64_t headroom = std::clamp<int64_t>(
        allocated_tokens - used_tokens, 0, std::numeric_limits<int32_t>::max());
    min_headroom = std::min(min_headroom, static_cast<int32_t>(headroom));
  }
  return min_headroom;
}

}  // namespace

ForwardInputFactory::ForwardInputFactory(ForwardInputFactoryOptions options)
    : options_(options) {
  CHECK_GT(options_.dp_size, 0);
  CHECK_GT(options_.cp_size, 0);
  CHECK_LE(options_.cp_size, std::numeric_limits<int32_t>::max());
  CHECK_GE(options_.input_options.kv_split_size, 0);
  if (options_.input_options.kv_split_size == 0) {
    options_.input_options.kv_split_size =
        static_cast<int32_t>(options_.cp_size);
  }
  dp_batch_identities_.resize(options_.dp_size);
  if (options_.enable_shared_kv_cache_deltas) {
    dp_shared_kv_mapping_trackers_.reserve(options_.dp_size);
    for (uint32_t rank = 0; rank < options_.dp_size; ++rank) {
      dp_shared_kv_mapping_trackers_.emplace_back(
          std::make_unique<SharedKVMappingTracker>());
    }
  }
  threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/16,
      /*cpu_binding=*/false,
      /*pool_name=*/"ForwardInputFactory.forward_input");
}

ForwardInputFactory::~ForwardInputFactory() = default;
ForwardInputFactory::ForwardInputFactory(ForwardInputFactory&&) noexcept =
    default;
ForwardInputFactory& ForwardInputFactory::operator=(
    ForwardInputFactory&&) noexcept = default;

bool ForwardInputFactory::create_inputs(BatchGroup& batches,
                                        const ModelArgs& model_args,
                                        std::vector<ForwardInput>& inputs) {
  CHECK_EQ(batches.size(), options_.dp_size)
      << "Split DP batch failed with dp_size as " << options_.dp_size
      << " and actual batch size as " << batches.size() << ".";

  for (const auto& mapping_tracker : dp_shared_kv_mapping_trackers_) {
    mapping_tracker->begin();
  }
  inputs.clear();
  PreparationState state;
  state.inputs.swap(inputs);
  state.inputs.reserve(options_.dp_size);
  state.dp_token_counts.resize(options_.dp_size);
  state.dp_sequence_counts.resize(options_.dp_size);
  state.dp_kv_max_seq_lens.resize(options_.dp_size);
  state.dp_is_decode.resize(options_.dp_size);
  state.dp_batch_generations.resize(options_.dp_size);
  state.dp_json_object_active.resize(options_.dp_size);
  state.dp_kv_block_headroom.resize(options_.dp_size);
  prepare_rank_inputs(batches, model_args, state);
  finalize_inputs(state);

  inputs = std::move(state.inputs);
  return state.is_graph_warmup;
}

void ForwardInputFactory::acknowledge_shared_kv_cache() {
  for (const auto& mapping_tracker : dp_shared_kv_mapping_trackers_) {
    mapping_tracker->acknowledge();
  }
}

void ForwardInputFactory::reset_shared_kv_mapping_tracker() {
  for (const auto& mapping_tracker : dp_shared_kv_mapping_trackers_) {
    mapping_tracker->reset();
  }
}

void ForwardInputFactory::set_eplb_controller(EplbController* controller) {
  eplb_controller_ = controller;
}

void ForwardInputFactory::prepare_rank_inputs(BatchGroup& batches,
                                              const ModelArgs& model_args,
                                              PreparationState& state) {
  const bool is_deepseek_v4 = is_deepseek_v4_family(model_args.model_type());
  for (uint32_t dp_rank = 0; dp_rank < options_.dp_size; ++dp_rank) {
    SharedKVMappingTracker* mapping_tracker =
        options_.enable_shared_kv_cache_deltas
            ? dp_shared_kv_mapping_trackers_[dp_rank].get()
            : nullptr;
    if (options_.input_options.use_vlm_transport && batches[dp_rank].empty()) {
      ForwardInput empty_input(/*is_multimodal=*/true);
      empty_input.input_params.meta.batch_forward_type = BatchForwardType();
      empty_input.input_params.meta.batch_id = UNINITIALIZED_BATCH_ID;
      state.inputs.emplace_back(std::move(empty_input));
    } else {
      state.inputs.emplace_back(
          batches[dp_rank].prepare_forward_input(model_args,
                                                 threadpool_.get(),
                                                 options_.input_options,
                                                 mapping_tracker));
    }
    const auto& input = state.inputs[dp_rank];
    const auto& meta = input.input_params.meta;
    const BatchForwardType& current_forward_type = meta.batch_forward_type;
    const int64_t actual_scheduled_tokens = input.host_token_ids().numel();
    if (is_deepseek_v4) {
      CHECK_LE(actual_scheduled_tokens, options_.max_tokens_per_batch)
          << "DSV4 actual scheduled tokens exceed max_tokens_per_batch used "
             "for SWA cache allocation. This can make the shared SWA burst "
             "pool smaller than the block/table consumer needs and may cause "
             "SWA KV rows to be overwritten or read from the wrong position. "
             "Please increase --max_tokens_per_batch, reduce scheduler token "
             "load, or check chunked-prefill padding. Details: dp_rank="
          << dp_rank << ", actual_scheduled_tokens=" << actual_scheduled_tokens
          << ", max_tokens_per_batch=" << options_.max_tokens_per_batch
          << ", q_max_seq_len=" << meta.q_max_seq_len
          << ", kv_max_seq_len=" << meta.kv_max_seq_len
          << ", batch_forward_type=" << current_forward_type.to_string();
    }
    state.dp_token_counts[dp_rank] =
        static_cast<int32_t>(actual_scheduled_tokens);
    state.dp_sequence_counts[dp_rank] = meta.num_sequences;
    state.dp_kv_max_seq_lens[dp_rank] = meta.kv_max_seq_len;
    const bool is_decode = current_forward_type.is_decode();
    if (!current_forward_type.is_empty()) {
      if (state.batch_forward_type.is_empty()) {
        state.batch_forward_type = current_forward_type;
      }
      state.all_non_empty_batches_are_decode &= is_decode;
    }
    state.is_graph_warmup = state.is_graph_warmup || meta.is_graph_warmup;
    state.dp_is_decode[dp_rank] = is_decode && meta.q_max_seq_len == 1;
    const auto& embedding = input.input_params.embedding;
    auto& identity = dp_batch_identities_[dp_rank];
    if (identity.embedding_ids != embedding.embedding_ids ||
        identity.request_ids != embedding.request_ids) {
      identity.embedding_ids = embedding.embedding_ids;
      identity.request_ids = embedding.request_ids;
      ++identity.generation;
    }
    state.dp_batch_generations[dp_rank] = identity.generation;
    state.dp_json_object_active[dp_rank] =
        (!input.json_object_states.empty() ||
         !input.json_object_state_snapshots.empty())
            ? 1
            : 0;
    state.dp_kv_block_headroom[dp_rank] = compute_kv_block_headroom(
        batches[dp_rank], input, options_.input_options.kv_split_size);
  }
}

void ForwardInputFactory::finalize_inputs(PreparationState& state) {
  // Graph decode requires empty ranks to participate using Worker fake inputs.
  if (options_.enable_graph && state.batch_forward_type.is_decode()) {
    for (uint32_t dp_rank = 0; dp_rank < options_.dp_size; ++dp_rank) {
      if (state.inputs[dp_rank]
              .input_params.meta.batch_forward_type.is_empty() &&
          state.dp_token_counts[dp_rank] == 0) {
        state.dp_is_decode[dp_rank] = 1;
      }
    }
  }

  annotate_eplb_inputs(state);

  const auto replay_counts =
      decoder_replay_dp_token_counts(state.inputs, state.dp_token_counts);
  for (auto& input : state.inputs) {
    input.input_params.meta.is_graph_warmup = state.is_graph_warmup;
    auto& parallel = input.input_params.parallel;
    parallel.dp_global_token_nums = state.dp_token_counts;
    parallel.decoder_replay_dp_token_counts = replay_counts;
    if (input.input_params.meta.batch_forward_type.is_empty()) {
      input.input_params.meta.batch_forward_type = state.batch_forward_type;
    }
  }

  // Every rank owns independent metadata. Once the preceding ranks have their
  // copies, the last rank can retain the temporary buffers without allocating
  // another set. Keep its mutable and raw token counts independent as well.
  for (size_t dp_rank = 0; dp_rank + 1 < state.inputs.size(); ++dp_rank) {
    auto& parallel = state.inputs[dp_rank].input_params.parallel;
    parallel.dp_global_sequence_nums = state.dp_sequence_counts;
    parallel.raw_dp_global_token_nums = state.dp_token_counts;
    parallel.dp_global_kv_max_seq_lens = state.dp_kv_max_seq_lens;
    parallel.dp_is_decode = state.dp_is_decode;
    parallel.dp_global_batch_generations = state.dp_batch_generations;
    parallel.dp_global_json_object_active = state.dp_json_object_active;
    parallel.dp_global_kv_block_headroom = state.dp_kv_block_headroom;
  }
  auto& last_parallel = state.inputs.back().input_params.parallel;
  last_parallel.dp_global_sequence_nums = std::move(state.dp_sequence_counts);
  last_parallel.raw_dp_global_token_nums = std::move(state.dp_token_counts);
  last_parallel.dp_global_kv_max_seq_lens = std::move(state.dp_kv_max_seq_lens);
  last_parallel.dp_is_decode = std::move(state.dp_is_decode);
  last_parallel.dp_global_batch_generations =
      std::move(state.dp_batch_generations);
  last_parallel.dp_global_json_object_active =
      std::move(state.dp_json_object_active);
  last_parallel.dp_global_kv_block_headroom =
      std::move(state.dp_kv_block_headroom);
}

void ForwardInputFactory::annotate_eplb_inputs(PreparationState& state) {
  if (eplb_controller_ != nullptr) {
    eplb_controller_->annotate_inputs(
        state.inputs,
        state.dp_token_counts,
        /*allow_eplb_command=*/!state.batch_forward_type.is_empty() &&
            state.all_non_empty_batches_are_decode && !state.is_graph_warmup);
  }
}

}  // namespace xllm

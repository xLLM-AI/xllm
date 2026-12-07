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

#include "core/framework/batch/forward_input_builder.h"

#include <c10/core/DeviceType.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/framework/batch/shared_kv_mapping_tracker.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_params_view.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/request/sequence.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/kv_cache/block/block_manager.h"
#include "core/kv_cache/block/static_kv_block_pool.h"
#include "core/kv_cache/transfer/pd_cache_transfer.h"
#if defined(USE_MUSA)
#include "layers/common/attention_metadata.h"
#endif
#include "core/common/types.h"
#include "core/framework/model/seq_lens.h"
#include "core/framework/multimodal/mposition.h"
#include "core/platform/platform.h"
#include "core/util/blocking_counter.h"
#include "core/util/tensor_helper.h"
#include "core/util/threadpool.h"
#include "core/util/utils.h"

namespace xllm {
namespace {

// Dispatch and serial merge costs outweigh threading gains for decode and
// small prefill batches.
constexpr size_t kMultithreadTokenThreshold = 65536;

}  // namespace

ForwardInputBuilder::ForwardInputBuilder(
    const BatchInputData& data,
    const ModelArgs* args,
    ForwardInputOptions options,
    ThreadPool* thread_pool,
    SharedKVMappingTracker* mapping_tracker)
    : sequences_(data.sequences),
      allowed_max_tokens_(data.allowed_max_tokens),
      input_embeddings_vec_(data.input_embeddings),
      mm_data_vec_(data.mm_data),
      args_(args),
      use_mrope_(args_ != nullptr &&
                 args_->rope_scaling_rope_type() == "mrope"),
      options_(options),
      thread_pool_(thread_pool),
      batch_id_(data.batch_id),
      shared_kv_mapping_tracker_(mapping_tracker) {
  build_swa_replay_ = options_.build_execution_batch && args_ != nullptr &&
                      !data.forward_type.is_decode() &&
                      KVCacheConfig::get_instance().uses_swa_bounded_replay(
                          args_->model_type());
  const size_t reserve_size = 1024;
  size_t token_reserve = 0;
  size_t block_reserve = 0;
  for (size_t sequence_idx = 0; sequence_idx < sequences_.size();
       ++sequence_idx) {
    Sequence* sequence = sequences_[sequence_idx];
    token_reserve +=
        std::min(sequence->num_need_compute_tokens(),
                 static_cast<size_t>(allowed_max_tokens_[sequence_idx]));
    block_reserve += sequence->kv_state().num_blocks(BlockType::KV);
  }
  use_multithread_ = thread_pool_ &&
                     sequences_.size() >= thread_pool_->size() &&
                     token_reserve >= kMultithreadTokenThreshold;
  token_reserve = std::max(token_reserve, reserve_size);
  state_.flatten_tokens_vec.reserve(token_reserve);
  if (use_mrope_) {
    state_.mrope_positions_vec.reserve(data.sequences.size());
  } else {
    state_.flatten_positions_vec.reserve(token_reserve);
  }
  state_.sampling.reserve(data.sequences.size());
  state_.block_tables_vec.reserve(data.sequences.size());
  state_.shared_full_block_tables.reserve(data.sequences.size());
  state_.shared_full_slot_mapping.reserve(token_reserve);
  state_.new_token_slot_ids.reserve(token_reserve);
  state_.kv_cache_tokens_nums.reserve(data.sequences.size());
  if (options_.build_execution_batch) {
    state_.num_scheduled_tokens.reserve(data.sequences.size());
    state_.num_computed_tokens.reserve(data.sequences.size());
    state_.is_prefilling.reserve(data.sequences.size());
  }
  state_.paged_kv_indices.reserve(block_reserve);
  state_.paged_kv_indptr.reserve(data.sequences.size() + 1);
  state_.paged_kv_last_page_len.reserve(data.sequences.size());
  if (options_.build_eplb_decode_token_mask) {
    state_.eplb_decode_token_mask.reserve(token_reserve);
  }
  state_.seq_lens.reserve(data.sequences.size());
  state_.q_seq_lens.reserve(data.sequences.size());
  state_.mtp_bootstrap_embeddings.reserve(data.sequences.size());
  state_.mtp_bootstrap_row_idxes.reserve(data.sequences.size());
  state_.batch_forward_type = data.forward_type;
}

void ForwardInputBuilder::process_sequences_multithreaded() {
  const size_t threads_num = thread_pool_->size();
  const size_t sequence_count = sequences_.size();
  const size_t sequences_per_thread =
      (sequence_count + threads_num - 1) / threads_num;

  BlockingCounter counter(threads_num);

  // safe state for each thread
  std::vector<BuilderState> thread_builder_states;
  thread_builder_states.resize(threads_num);

  for (size_t thread_idx = 0; thread_idx < threads_num; ++thread_idx) {
    BuilderState& thread_state = thread_builder_states[thread_idx];
    thread_state.batch_forward_type = state_.batch_forward_type;
    const size_t thread_start_idx =
        std::min(thread_idx * sequences_per_thread, sequence_count);
    const size_t thread_end_idx =
        std::min(thread_start_idx + sequences_per_thread, sequence_count);
    size_t thread_token_reserve = 0;
    size_t thread_block_reserve = 0;
    for (size_t sequence_idx = thread_start_idx; sequence_idx < thread_end_idx;
         ++sequence_idx) {
      const Sequence* sequence = sequences_[sequence_idx];
      thread_token_reserve +=
          std::min(sequence->num_need_compute_tokens(),
                   static_cast<size_t>(allowed_max_tokens_[sequence_idx]));
      thread_block_reserve +=
          sequence->kv_state().num_blocks(/*type=*/BlockType::KV);
    }
    thread_state.flatten_tokens_vec.reserve(thread_token_reserve);
    if (use_mrope_) {
      thread_state.mrope_positions_vec.reserve(thread_end_idx -
                                               thread_start_idx);
    } else {
      thread_state.flatten_positions_vec.reserve(thread_token_reserve);
    }
    // Reserve per-thread scratch so parallel processing does not repeatedly
    // reallocate (which serializes on the allocator and erodes the speedup).
    thread_state.sampling.reserve(sequences_per_thread);
    thread_state.block_tables_vec.reserve(sequences_per_thread);
    thread_state.shared_full_block_tables.reserve(sequences_per_thread);
    thread_state.shared_full_slot_mapping.reserve(thread_token_reserve);
    thread_state.new_token_slot_ids.reserve(thread_token_reserve);
    thread_state.kv_cache_tokens_nums.reserve(sequences_per_thread);
    if (options_.build_execution_batch) {
      thread_state.num_scheduled_tokens.reserve(sequences_per_thread);
      thread_state.num_computed_tokens.reserve(sequences_per_thread);
      thread_state.is_prefilling.reserve(sequences_per_thread);
    }
    thread_state.paged_kv_indices.reserve(thread_block_reserve);
    thread_state.paged_kv_indptr.reserve(sequences_per_thread + 1);
    thread_state.paged_kv_last_page_len.reserve(sequences_per_thread);
    thread_state.seq_lens.reserve(sequences_per_thread);
    thread_state.q_seq_lens.reserve(sequences_per_thread);
    thread_state.embedding_ids.reserve(sequences_per_thread);
    thread_state.linear_state_ids.reserve(sequences_per_thread);
    thread_state.request_ids.reserve(sequences_per_thread);
    thread_state.extra_token_ids.reserve(sequences_per_thread);
    thread_state.scheduled_mm_data_vec.reserve(sequences_per_thread);
    if (options_.build_eplb_decode_token_mask) {
      thread_state.eplb_decode_token_mask.reserve(thread_token_reserve);
    }
  }

  for (size_t thread_idx = 0; thread_idx < threads_num; ++thread_idx) {
    const size_t thread_start_idx =
        std::min(thread_idx * sequences_per_thread, sequence_count);
    const size_t thread_end_idx =
        std::min(thread_start_idx + sequences_per_thread, sequence_count);

    auto& state = thread_builder_states[thread_idx];
    thread_pool_->schedule(
        [this, thread_start_idx, thread_end_idx, &state, &counter] {
          for (size_t i = thread_start_idx; i < thread_end_idx; ++i) {
            process_single_sequence(i, state);
          }
          counter.decrement_count();
        });
  }

  counter.wait();

  size_t total_tokens = 0;
  size_t total_sampling_rows = 0;
  size_t total_slots = 0;
  size_t total_paged_indices = 0;
  for (const auto& state : thread_builder_states) {
    total_tokens += state.flatten_tokens_vec.size();
    total_sampling_rows += state.sampling.size();
    total_slots += state.new_token_slot_ids.size();
    total_paged_indices += state.paged_kv_indices.size();
  }
  state_.sampling.reserve(total_sampling_rows);
  state_.flatten_tokens_vec.reserve(total_tokens);
  if (!use_mrope_) {
    state_.flatten_positions_vec.reserve(total_tokens);
  }
  state_.shared_full_slot_mapping.reserve(total_slots);
  state_.new_token_slot_ids.reserve(total_slots);
  state_.embedding_ids.reserve(sequence_count);
  state_.linear_state_ids.reserve(sequence_count);
  state_.request_ids.reserve(sequence_count);
  state_.extra_token_ids.reserve(sequence_count);
  state_.paged_kv_indices.reserve(total_paged_indices);

  const auto append = [](auto& destination, auto& source) {
    destination.insert(destination.end(),
                       std::make_move_iterator(source.begin()),
                       std::make_move_iterator(source.end()));
  };
  for (auto& state : thread_builder_states) {
    const int32_t token_offset =
        static_cast<int32_t>(state_.flatten_tokens_vec.size());
    append(state_.flatten_tokens_vec, state.flatten_tokens_vec);
    if (!use_mrope_) {
      append(state_.flatten_positions_vec, state.flatten_positions_vec);
    } else {
      append(state_.mrope_positions_vec, state.mrope_positions_vec);
    }
    append(state_.block_tables_vec, state.block_tables_vec);
    state_.sampling.merge(std::move(state.sampling), token_offset);
    if (options_.enable_json_object_output) {
      append(state_.json_object_states, state.json_object_states);
    }
    append(state_.sample_sequence_ids, state.sample_sequence_ids);
    append(state_.sample_prior_output_rows, state.sample_prior_output_rows);
    state_.max_seq_len = std::max(state_.max_seq_len, state.max_seq_len);
    state_.q_max_seq_len = std::max(state_.q_max_seq_len, state.q_max_seq_len);
    append(state_.seq_lens, state.seq_lens);
    append(state_.q_seq_lens, state.q_seq_lens);

    append(state_.kv_cache_tokens_nums, state.kv_cache_tokens_nums);
    if (options_.build_execution_batch) {
      append(state_.num_scheduled_tokens, state.num_scheduled_tokens);
      append(state_.num_computed_tokens, state.num_computed_tokens);
      append(state_.is_prefilling, state.is_prefilling);
      auto& replay = state_.swa_replay;
      append(replay.encoder_starts, state.swa_replay.encoder_starts);
      append(replay.encoder_ends, state.swa_replay.encoder_ends);
      append(replay.engram_history, state.swa_replay.engram_history);
      append(replay.decoder_starts, state.swa_replay.decoder_starts);
    }
    append(state_.new_token_slot_ids, state.new_token_slot_ids);
    const int32_t row_offset =
        static_cast<int32_t>(state_.embedding_ids.size());
    append(state_.embedding_ids, state.embedding_ids);
    append(state_.linear_state_ids, state.linear_state_ids);
    append(state_.linear_state_read_ids, state.linear_state_read_ids);
    append(state_.linear_state_slot_rows, state.linear_state_slot_rows);
    if (state.shared_full_read_padding_page.has_value()) {
      state_.shared_full_read_padding_page =
          state.shared_full_read_padding_page;
      append(state_.shared_full_block_tables, state.shared_full_block_tables);
      append(state_.shared_full_slot_mapping, state.shared_full_slot_mapping);
    }
    append(state_.full_block_slot_rows, state.full_block_slot_rows);
    append(state_.full_block_lease_epochs, state.full_block_lease_epochs);
    append(state_.request_ids, state.request_ids);
    append(state_.extra_token_ids, state.extra_token_ids);
    append(state_.eplb_decode_token_mask, state.eplb_decode_token_mask);
    for (int32_t row_idx : state.mtp_bootstrap_row_idxes) {
      state_.mtp_bootstrap_row_idxes.emplace_back(row_offset + row_idx);
    }
    append(state_.mtp_bootstrap_embeddings, state.mtp_bootstrap_embeddings);
    append(state_.scheduled_mm_data_vec, state.scheduled_mm_data_vec);

    int32_t paged_kv_indptr_offset = state_.paged_kv_indptr.back();
    for (size_t i = 1; i < state.paged_kv_indptr.size(); ++i) {
      state_.paged_kv_indptr.emplace_back(state.paged_kv_indptr[i] +
                                          paged_kv_indptr_offset);
    }
    append(state_.paged_kv_indices, state.paged_kv_indices);
    append(state_.paged_kv_last_page_len, state.paged_kv_last_page_len);

    if (!state.multi_block_tables.empty()) {
      if (state_.multi_block_tables.empty()) {
        state_.multi_block_tables.resize(state.multi_block_tables.size());
      }
      CHECK_EQ(state_.multi_block_tables.size(),
               state.multi_block_tables.size())
          << "multi_block_tables manager count mismatch while merging thread "
             "states. dst_manager_num="
          << state_.multi_block_tables.size()
          << ", src_manager_num=" << state.multi_block_tables.size();
      for (size_t m = 0; m < state.multi_block_tables.size(); ++m) {
        auto& dst_mgr_tables = state_.multi_block_tables[m];
        append(dst_mgr_tables, state.multi_block_tables[m]);
      }
    }
  }
}

void ForwardInputBuilder::process_single_sequence(int32_t seq_index,
                                                  BuilderState& state) {
  auto* sequence = sequences_[seq_index];
  const size_t n_tokens = sequence->num_tokens();
  auto& kv_state = sequence->kv_state();
  const size_t n_kv_cache_tokens = kv_state.kv_cache_tokens_num();
  const uint32_t allowed_max_tokens = allowed_max_tokens_[seq_index];
  CHECK(n_kv_cache_tokens < n_tokens && allowed_max_tokens > 0)
      << "at least one token should be processed. n_tokens: " << n_tokens
      << ", n_kv_cache_tokens: " << n_kv_cache_tokens
      << ", allowed_max_tokens: " << allowed_max_tokens;
  const uint32_t q_seq_len =
      std::min<size_t>(n_tokens - n_kv_cache_tokens, allowed_max_tokens);
  CHECK_GE(kv_state.current_max_tokens_capacity(),
           n_kv_cache_tokens + q_seq_len);
  const uint32_t seq_len = n_kv_cache_tokens + q_seq_len;

  state.max_seq_len = std::max(state.max_seq_len, seq_len);
  state.q_max_seq_len = std::max(state.q_max_seq_len, q_seq_len);
  state.kv_cache_tokens_nums.emplace_back(n_kv_cache_tokens);
  if (options_.build_execution_batch) {
    state.num_scheduled_tokens.emplace_back(static_cast<int32_t>(q_seq_len));
    state.num_computed_tokens.emplace_back(
        static_cast<int32_t>(n_kv_cache_tokens));
    state.is_prefilling.emplace_back(
        static_cast<uint8_t>(sequence->is_prefill_stage()));
  }
  state.seq_lens.emplace_back(seq_len);
  state.q_seq_lens.emplace_back(q_seq_len);
  if (build_swa_replay_) {
    const auto start = kv_state.swa_replay_start();
    const bool replay =
        start.has_value() && n_kv_cache_tokens < kv_state.shared_tokens_num();
    auto& input = state.swa_replay;
    const uint32_t window = static_cast<uint32_t>(args_->sliding_window());
    input.decoder_starts.push_back(
        sequence->is_prefill_stage()
            ? static_cast<int32_t>(n_tokens - std::min(n_tokens, window))
            : -1);
    input.encoder_starts.push_back(replay ? static_cast<int32_t>(*start) : -1);
    input.encoder_ends.push_back(
        replay ? static_cast<int32_t>(kv_state.shared_tokens_num()) : 0);
    if (!args_->engram_layer_ids().empty()) {
      const auto token_ids = sequence->tokens();
      const int32_t width = args_->engram_max_ngram_size() - 1;
      for (int32_t shift = width; shift > 0; --shift) {
        const int64_t pos = static_cast<int64_t>(n_kv_cache_tokens) - shift;
        input.engram_history.push_back(replay && pos >= 0 ? token_ids[pos]
                                                          : -1);
      }
    }
  }
  MMData& mm_data = sequence->mutable_mm_data();
  if (sequence->stage() != SequenceStage::DECODE && mm_data.valid()) {
    UpdateMMItemScheduleStateVisitor visitor(
        n_kv_cache_tokens, q_seq_len, seq_index);
    mm_data.foreach (visitor);
    if (!visitor.mm_data_items_.empty()) {
      state.scheduled_mm_data_vec.emplace_back(
          visitor.scheduled_type_, std::move(visitor.mm_data_items_));
    }
  }
  extract_tokens_and_positions(sequence, seq_len, state);
  if (options_.build_eplb_decode_token_mask) {
    state.eplb_decode_token_mask.insert(
        state.eplb_decode_token_mask.end(),
        static_cast<size_t>(q_seq_len),
        sequence->stage() == SequenceStage::DECODE);
  }

  setup_kv_cache_info(sequence, q_seq_len, state);
}

void ForwardInputBuilder::extract_tokens_and_positions(Sequence* sequence,
                                                       uint32_t seq_len,
                                                       BuilderState& state) {
  const uint32_t n_kv_cache_tokens = sequence->kv_state().kv_cache_tokens_num();
  const auto& token_ids = sequence->tokens();
  const uint32_t n_tokens = token_ids.size();
  const auto& sample_slots = sequence->sample_slots();

  if (use_mrope_) {
    if (sequence->stage() == SequenceStage::DECODE) {
      if (sequence->mrope_positions().defined()) {
        sequence->set_mrope_positions(torch::Tensor());
      }
      const size_t end =
          sequence->get_mrope_position_delta() + token_ids.size();
      state.mrope_positions_vec.emplace_back(
          torch::arange(static_cast<int32_t>(end - 1),
                        static_cast<int32_t>(end),
                        /*options=*/torch::kInt32)
              .expand(/*size=*/{3, -1}));
    } else if (sequence->mm_data().spans_only()) {
      // Cache recovery may replay generated text after the restored prompt.
      CHECK_GE(n_kv_cache_tokens, sequence->num_prompt_tokens());
      const int64_t delta = sequence->get_mrope_position_delta();
      state.mrope_positions_vec.emplace_back(
          torch::arange(n_kv_cache_tokens + delta,
                        seq_len + delta,
                        /*options=*/torch::kInt32)
              .expand(/*size=*/{3, -1}));
    } else {
      if (!sequence->has_mrope_positions()) {
        auto generator = MPositionGeneratorFactory::get_instance()
                             .create_mposition_generator(args_->model_type());
        auto [positions, delta] =
            generator->generate(token_ids, sequence->mm_data(), *args_);
        sequence->set_mrope_position_delta(delta);
        sequence->set_mrope_positions(positions);
      }
      state.mrope_positions_vec.emplace_back(sequence->mrope_positions().slice(
          /*dim=*/1, n_kv_cache_tokens, seq_len));
    }
  }

  if (sample_slots.empty()) {
    state.flatten_tokens_vec.insert(state.flatten_tokens_vec.end(),
                                    token_ids.begin() + n_kv_cache_tokens,
                                    token_ids.begin() + seq_len);
    if (!use_mrope_) {
      const size_t position_begin = state.flatten_positions_vec.size();
      state.flatten_positions_vec.resize(position_begin +
                                         (seq_len - n_kv_cache_tokens));
      std::iota(state.flatten_positions_vec.begin() + position_begin,
                state.flatten_positions_vec.end(),
                n_kv_cache_tokens);
    }
    if (seq_len == n_tokens) {
      handle_sampling_parameters(sequence, state);
    }
  } else {
    size_t sample_slot_idx = 0;
    for (uint32_t j = n_kv_cache_tokens; j < seq_len; ++j) {
      state.flatten_tokens_vec.emplace_back(token_ids[j]);
      if (!use_mrope_) {
        state.flatten_positions_vec.push_back(static_cast<int32_t>(j));
      }

      // Sample requests need one sampling entry per selector hit. The logits
      // for selector start position come from the preceding token's hidden
      // state.
      while (sample_slot_idx < sample_slots.size()) {
        const uint32_t sample_source_position =
            sample_slots[sample_slot_idx].source_position();
        if (sample_source_position < j) {
          ++sample_slot_idx;
          continue;
        }
        if (sample_source_position > j) {
          break;
        }
        handle_sampling_parameters(sequence, state);
        ++sample_slot_idx;
      }
    }
  }

  append_linear_state_row(sequence, state);

  if (n_tokens == seq_len) {
    state.extra_token_ids.emplace_back(-1);
    state.embedding_ids.emplace_back(sequence->get_embedding_block_id());
    state.request_ids.emplace_back(sequence->request_id());
    torch::Tensor mtp_bootstrap = sequence->get_mtp_bootstrap_embedding();
    if (state.batch_forward_type.is_decode() && mtp_bootstrap.defined()) {
      const int32_t token_id = token_ids[n_kv_cache_tokens];
      const bool is_fake_token = token_id < 0;
      if (is_fake_token) {
        CHECK(sequence->enable_schedule_overlap())
            << "MTP bootstrap fake token is only allowed with schedule "
            << "overlap";
      } else {
        if (mtp_bootstrap.dim() == 1) {
          mtp_bootstrap = mtp_bootstrap.unsqueeze(/*dim=*/0);
        } else {
          CHECK(mtp_bootstrap.dim() == 2 && mtp_bootstrap.size(0) == 1)
              << "MTP bootstrap embedding should be [hidden] or [1, hidden]";
        }
        state.mtp_bootstrap_row_idxes.emplace_back(state.embedding_ids.size() -
                                                   1);
        state.mtp_bootstrap_embeddings.emplace_back(std::move(mtp_bootstrap));
      }
    }
  } else {
    state.extra_token_ids.emplace_back(token_ids[seq_len]);
  }
}

void ForwardInputBuilder::append_linear_state_row(Sequence* sequence,
                                                  BuilderState& state) {
  // linear_state_ids must stay aligned with logical batch rows even when the
  // model has no linear-attention layers, because downstream consumers index by
  // batch row. GDN models always hold a dedicated LINEAR slot, so read it
  // directly; non-linear models emit -1 and return early below.
  const int32_t linear_state_id = sequence->get_linear_state_slot_id();
  state.linear_state_ids.emplace_back(linear_state_id);
  if (args_ == nullptr ||
      (linear_state_id < 0 && !has_linear_attention_layers(*args_))) {
    state.linear_state_read_ids.emplace_back(linear_state_id);
    return;
  }

  CHECK_GE(linear_state_id, 0);
  const Slice<Block> linear_blocks =
      sequence->kv_state().blocks(BlockType::LINEAR);
  const size_t read_index =
      linear_blocks.size() > 1 ? linear_blocks.size() - 2 : 0;
  CHECK(linear_blocks[read_index].is_valid());
  const int32_t read_id = linear_blocks[read_index].id();
  state.linear_state_read_ids.emplace_back(read_id);

  const std::shared_ptr<StaticKVBlockPool>& shared_pool =
      linear_blocks.back().manager()->options().shared_block_pool();
  if (shared_pool == nullptr) {
    return;
  }
  if (shared_kv_mapping_tracker_ != nullptr && shared_pool->uses_slabs()) {
    shared_kv_mapping_tracker_->append_rows(
        shared_pool,
        BlockType::LINEAR,
        Slice<Block>(linear_blocks.data() + read_index,
                     linear_blocks.size() - read_index),
        &state.linear_state_slot_rows);
    return;
  }
  for (const int32_t state_id : {linear_state_id, read_id}) {
    state.linear_state_slot_rows.emplace_back(state_id);
    shared_pool->append_linear_state_slots(state_id,
                                           state.linear_state_slot_rows);
    if (read_id == linear_state_id) {
      break;
    }
  }
}

void ForwardInputBuilder::handle_sampling_parameters(Sequence* sequence,
                                                     BuilderState& state) {
  state.sampling.append(
      *sequence, static_cast<int32_t>(state.flatten_tokens_vec.size() - 1));
  state.sample_sequence_ids.emplace_back(sequence->sample_sequence_id());
  const int32_t sampled_input_token = state.flatten_tokens_vec.back();
  state.sample_prior_output_rows.emplace_back(
      sampled_input_token < 0 ? -sampled_input_token - 1 : -1);
  if (options_.enable_json_object_output) {
    const JsonObjectGrammarState* json_state = sequence->json_object_state();
    state.json_object_states.push_back(
        json_state == nullptr ? JsonObjectGrammarState() : *json_state);
  }
}

void ForwardInputBuilder::setup_kv_cache_info(Sequence* sequence,
                                              uint32_t q_seq_len,
                                              BuilderState& state) {
  auto& kv_state = sequence->kv_state();
  const size_t n_kv_cache_tokens = kv_state.kv_cache_tokens_num();
  const size_t seq_len = n_kv_cache_tokens + q_seq_len;
  kv_state.set_kv_cache_tokens_num(seq_len);

  const auto blocks = kv_state.blocks(/*type=*/BlockType::KV);
  const auto shared_block =
      std::find_if(blocks.begin(), blocks.end(), [](const Block& block) {
        return block.is_valid() && block.manager() != nullptr;
      });
  std::shared_ptr<StaticKVBlockPool> shared_pool;
  if (shared_block != blocks.end()) {
    shared_pool = shared_block->manager()->options().shared_block_pool();
  }
  const bool uses_shared_slabs =
      shared_pool != nullptr && shared_pool->uses_slabs();
  if (uses_shared_slabs) {
    if (shared_kv_mapping_tracker_ != nullptr) {
      shared_kv_mapping_tracker_->append_rows(shared_pool,
                                              BlockType::KV,
                                              blocks,
                                              &state.full_block_slot_rows,
                                              &state.full_block_lease_epochs);
    } else {
      for (const auto& block : blocks) {
        if (!block.is_valid()) {
          continue;
        }
        state.full_block_slot_rows.emplace_back(block.id());
        shared_pool->append_full_block_rows(block.id(),
                                            &state.full_block_slot_rows,
                                            &state.full_block_lease_epochs);
      }
    }
  }
  std::array<Slice<Block>, kMultiBlockExportOrder.size() + 1> grouped_blocks;
  size_t group_count = 0;
  for (const BlockType type : kMultiBlockExportOrder) {
    const auto group = kv_state.blocks(type);
    if (!group.empty()) {
      grouped_blocks[group_count++] = group;
    }
  }
  if (const auto window = kv_state.request_local_window_blocks();
      !window.empty()) {
    grouped_blocks[group_count++] = window;
  }
  if (group_count != 0) {
    if (state.multi_block_tables.empty()) {
      state.multi_block_tables.resize(group_count);
    }
    CHECK_EQ(state.multi_block_tables.size(), group_count);
    for (size_t m = 0; m < group_count; ++m) {
      auto& block_ids = state.multi_block_tables[m].emplace_back();
      block_ids.reserve(grouped_blocks[m].size());
      for (const Block& block : grouped_blocks[m]) {
        block_ids.push_back(block.id());
      }
    }
    return;
  }

  // Keep [manager][batch][block_ids] row-aligned even if a sequence has no
  // composite blocks.
  if (!state.multi_block_tables.empty()) {
    for (auto& mgr_tables : state.multi_block_tables) {
      mgr_tables.emplace_back();
    }
  }

  const size_t first_slot = state.new_token_slot_ids.size();
  kv_state.append_flat_kv_slots(n_kv_cache_tokens, state.new_token_slot_ids);

  std::vector<int32_t> block_ids;
  block_ids.reserve(blocks.size());
  int32_t block_size = 0;
  for (const auto& block : blocks) {
    block_size = static_cast<int32_t>(block.size());
    block_ids.push_back(block.id());
  }
  if (uses_shared_slabs) {
    state.shared_full_read_padding_page = shared_pool->full_read_padding_page();
    std::vector<int32_t> final_pages;
    final_pages.reserve(block_ids.size());
    shared_pool->append_final_full_pages(blocks, &final_pages);
    size_t token_position = n_kv_cache_tokens;
    for (const int32_t slot :
         std::span(state.new_token_slot_ids).subspan(first_slot)) {
      if (slot < 0) {
        state.shared_full_slot_mapping.emplace_back(slot);
        ++token_position;
        continue;
      }
      state.shared_full_slot_mapping.emplace_back(
          final_pages[token_position / block_size] * block_size +
          token_position % block_size);
      ++token_position;
    }
    state.shared_full_block_tables.emplace_back(std::move(final_pages));
  }
  util::append_paged_kv_entry(block_ids,
                              static_cast<int32_t>(seq_len),
                              block_size,
                              state.paged_kv_indptr,
                              state.paged_kv_indices,
                              state.paged_kv_last_page_len);

  state.block_tables_vec.emplace_back(std::move(block_ids));
}

template <typename Input>
Input ForwardInputBuilder::build_forward_input() {
  const auto sequence_count = static_cast<int32_t>(sequences_.size());
  if (use_multithread_) {
    process_sequences_multithreaded();
  } else {
    for (int32_t i = 0; i < sequence_count; ++i) {
      process_single_sequence(i, state_);
    }
  }
  if (state_.flatten_tokens_vec.empty()) {
    return {};
  }

  if (state_.shared_full_read_padding_page) {
    CHECK_EQ(state_.shared_full_block_tables.size(),
             state_.block_tables_vec.size());
    CHECK_EQ(state_.shared_full_slot_mapping.size(),
             state_.new_token_slot_ids.size());
  }
  if (options_.build_eplb_decode_token_mask) {
    CHECK_EQ(state_.eplb_decode_token_mask.size(),
             state_.flatten_tokens_vec.size())
        << "EPLB decode mask must align with flattened tokens.";
  }

  Input forward_input;

  forward_input.token_ids = make_cpu_tensor(state_.flatten_tokens_vec);
  forward_input.token_ids_host = forward_input.token_ids;

  if (!use_mrope_) {
    forward_input.positions = make_cpu_tensor(state_.flatten_positions_vec);
  } else {
    forward_input.positions = torch::cat(state_.mrope_positions_vec, 1);
  }
  forward_input.positions_host = forward_input.positions;

  auto& input_params = forward_input.input_params;
  input_params.meta.batch_forward_type = state_.batch_forward_type;
  input_params.meta.num_sequences = sequence_count;
  input_params.meta.kv_max_seq_len = state_.max_seq_len;
  input_params.meta.q_max_seq_len = state_.q_max_seq_len;
  input_params.meta.is_graph_warmup = std::all_of(
      sequences_.begin(), sequences_.end(), [](const Sequence* sequence) {
        return sequence->is_graph_warmup();
      });
  if (options_.build_execution_batch) {
    auto& execution_batch = input_params.meta.execution_batch;
    execution_batch.num_reqs = input_params.meta.num_sequences;
    execution_batch.num_scheduled_tokens =
        std::move(state_.num_scheduled_tokens);
    fill_request_layout(execution_batch);
    execution_batch.num_tokens =
        static_cast<int64_t>(state_.flatten_tokens_vec.size());
    execution_batch.num_computed_tokens = std::move(state_.num_computed_tokens);
    execution_batch.is_prefilling = std::move(state_.is_prefilling);
    auto& replay = state_.swa_replay;
    if (std::none_of(replay.encoder_starts.begin(),
                     replay.encoder_starts.end(),
                     [](int32_t start) { return start >= 0; })) {
      replay.encoder_starts.clear();
      replay.encoder_ends.clear();
      replay.engram_history.clear();
    }
    execution_batch.swa_replay = std::move(replay);
  }
  input_params.attention.device.kv_seq_lens = make_cpu_tensor(state_.seq_lens);
  input_params.attention.device.kv_cache_tokens_nums =
      make_cpu_tensor(state_.kv_cache_tokens_nums);
  input_params.attention.device.q_seq_lens = make_cpu_tensor(state_.q_seq_lens);
  std::vector<int32_t> q_cu_seq_lens = util::cu_num_tokens(state_.q_seq_lens);
  input_params.attention.device.q_cu_seq_lens = make_cpu_tensor(q_cu_seq_lens);
  input_params.attention.host.kv_cache_tokens_nums =
      std::move(state_.kv_cache_tokens_nums);
  input_params.attention.host.kv_seq_lens = std::move(state_.seq_lens);
  input_params.attention.host.q_cu_seq_lens = std::move(q_cu_seq_lens);
  input_params.attention.host.q_seq_lens = std::move(state_.q_seq_lens);
  input_params.attention.device.new_cache_slots =
      make_cpu_tensor(state_.new_token_slot_ids);

#if defined(USE_MUSA)
  auto paged_kv_indptr_cpu = make_cpu_tensor(state_.paged_kv_indptr);
  auto paged_kv_indices_cpu = make_cpu_tensor(state_.paged_kv_indices);
  auto paged_kv_last_page_len_cpu =
      make_cpu_tensor(state_.paged_kv_last_page_len);
  input_params.attention.device.paged_kv_indptr = paged_kv_indptr_cpu;
  input_params.attention.device.paged_kv_indices = paged_kv_indices_cpu;
  input_params.attention.device.paged_kv_last_page_len =
      paged_kv_last_page_len_cpu;
  // Seed common AttentionMetadata FA3 host mirrors for graph/plan updates.
  auto attn_metadata = std::make_shared<layer::AttentionMetadata>();
  attn_metadata->fa3_metadata.paged_kv_indptr_host = paged_kv_indptr_cpu;
  attn_metadata->fa3_metadata.paged_kv_indices_host = paged_kv_indices_cpu;
  attn_metadata->fa3_metadata.paged_kv_last_page_len_host =
      paged_kv_last_page_len_cpu;
  input_params.attn_metadata = std::move(attn_metadata);
#else
  // for flashinfer
  input_params.attention.device.paged_kv_indptr =
      make_cpu_tensor(state_.paged_kv_indptr);
  input_params.attention.device.paged_kv_indices =
      make_cpu_tensor(state_.paged_kv_indices);
  input_params.attention.device.paged_kv_last_page_len =
      make_cpu_tensor(state_.paged_kv_last_page_len);
#endif

  if constexpr (std::is_same_v<Input, VlmForwardInput>) {
    std::vector<MMData> batch_mm_data_vec = mm_data_vec_;
    batch_mm_data_vec.insert(batch_mm_data_vec.end(),
                             state_.scheduled_mm_data_vec.begin(),
                             state_.scheduled_mm_data_vec.end());
    input_params.multimodal.mm_data.batch(batch_mm_data_vec);
  }

  util::pad_2d_vector(state_.block_tables_vec, /*pad_value=*/0);
  input_params.attention.device.block_tables =
      create_2d_tensor(state_.block_tables_vec);
  input_params.attention.host.block_tables =
      input_params.attention.device.block_tables;

  if (state_.shared_full_read_padding_page.has_value()) {
    const int32_t padding_page = *state_.shared_full_read_padding_page;
    util::pad_2d_vector(state_.shared_full_block_tables, padding_page);
    input_params.attention.host.shared_full_block_table =
        create_2d_tensor(state_.shared_full_block_tables);
    input_params.attention.host.shared_full_slot_mapping =
        make_cpu_tensor(state_.shared_full_slot_mapping);
    input_params.attention.host.shared_full_read_padding_page = padding_page;
    input_params.attention.device.shared_full_block_table =
        input_params.attention.host.shared_full_block_table;
    input_params.attention.device.shared_full_slot_mapping =
        input_params.attention.host.shared_full_slot_mapping;
  }

  input_params.multi_block_tables =
      util::gather_block_tables(state_.multi_block_tables);

  if (!input_embeddings_vec_.empty()) {
    input_params.embedding.input_embedding = torch::cat(input_embeddings_vec_);
  }

  input_params.embedding.embedding_ids = std::move(state_.embedding_ids);
  input_params.embedding.linear_state_ids = std::move(state_.linear_state_ids);
  input_params.embedding.linear_state_read_ids =
      std::move(state_.linear_state_read_ids);
  if (!input_params.embedding.linear_state_ids.empty()) {
    input_params.embedding.linear_state_indices =
        make_cpu_tensor(input_params.embedding.linear_state_ids);
  }
  input_params.embedding.request_ids = std::move(state_.request_ids);
  input_params.embedding.linear_state_slot_rows =
      std::move(state_.linear_state_slot_rows);
  input_params.embedding.full_block_slot_rows =
      std::move(state_.full_block_slot_rows);
  input_params.embedding.full_block_lease_epochs =
      std::move(state_.full_block_lease_epochs);
  input_params.embedding.extra_token_ids = std::move(state_.extra_token_ids);
  if (!state_.mtp_bootstrap_embeddings.empty()) {
    input_params.embedding.mtp_bootstrap_row_idxes =
        std::move(state_.mtp_bootstrap_row_idxes);
    input_params.embedding.mtp_bootstrap_embeddings =
        torch::cat(state_.mtp_bootstrap_embeddings, /*dim=*/0);
    for (Sequence* sequence : sequences_) {
      sequence->clear_mtp_bootstrap_embedding();
    }
  }
  input_params.meta.batch_id = batch_id_;
  if (options_.build_eplb_decode_token_mask) {
    input_params.expert.eplb_decode_token_mask =
        torch::tensor(state_.eplb_decode_token_mask, torch::kBool);
  }

  if (!state_.sampling.empty()) {
    forward_input.sampling_params = std::move(state_.sampling).build();
    forward_input.sample_sequence_ids = std::move(state_.sample_sequence_ids);
    forward_input.sample_prior_output_rows =
        std::move(state_.sample_prior_output_rows);
    if (!options_.enable_json_object_output) {
      return forward_input;
    }
    forward_input.json_object_states = std::move(state_.json_object_states);
    const bool has_json_object_state =
        std::any_of(forward_input.json_object_states.begin(),
                    forward_input.json_object_states.end(),
                    [](const JsonObjectGrammarState& state) {
                      return state.initialized();
                    });
    if (has_json_object_state) {
      CHECK_EQ(forward_input.sample_sequence_ids.size(),
               forward_input.json_object_states.size());
      CHECK_EQ(forward_input.sample_prior_output_rows.size(),
               forward_input.json_object_states.size());
      forward_input.sampling_params.filter_bitmask() =
          build_json_object_filter_bitmask(forward_input.json_object_states);
      forward_input.json_object_state_snapshots.reserve(
          forward_input.json_object_states.size());
      for (const auto& json_state : forward_input.json_object_states) {
        forward_input.json_object_state_snapshots.push_back(
            json_state.snapshot());
      }
    } else {
      forward_input.json_object_states.clear();
    }
  }

  return forward_input;
}

template LlmForwardInput
ForwardInputBuilder::build_forward_input<LlmForwardInput>();
template VlmForwardInput
ForwardInputBuilder::build_forward_input<VlmForwardInput>();

}  // namespace xllm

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

#include "runtime/dflash_worker_impl.h"

#include <glog/logging.h>

#include <algorithm>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/rejection_sampler.h"
#if defined(USE_NPU) || defined(USE_MLU)
#include "core/kv_cache/transfer/mooncake_kv_transfer.h"
#endif
#if defined(USE_NPU)
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#endif
#include "core/common/constants.h"
#include "core/common/types.h"
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/aux_hidden_capture.h"
#include "core/framework/model/seq_lens.h"
#include "core/util/tensor_helper.h"
#include "runtime/forward_params.h"
#include "runtime/llm_worker_impl.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

torch::Tensor DFlashWorkerImpl::draft_positions_host(
    const ForwardInput& input) const {
  if (!input.uses_mrope()) {
    return input.host_positions();
  } else {
    // Draft RoPE follows logical token positions, independently of target
    // mRoPE.
    const auto& attention = input.input_params.attention.host;
    std::vector<int32_t> positions;
    positions.reserve(input.host_token_ids().numel());
    const auto q_seq_lens = util::q_seq_lens_view(attention.q_cu_seq_lens);
    for (size_t sequence = 0; sequence < q_seq_lens.size(); ++sequence) {
      const int32_t query_length = q_seq_lens[sequence];
      const int32_t start = attention.kv_seq_lens[sequence] - query_length;
      for (int32_t offset = 0; offset < query_length; ++offset) {
        positions.emplace_back(start + offset);
      }
    }
    return make_pinned_cpu_tensor(positions);
  }
}

ForwardInput DFlashWorkerImpl::make_draft_query_input(
    const ForwardInput& input) const {
  ForwardInput query_input = make_llm_draft_input(input);
  if (input.uses_mrope()) {
    query_input.positions_host = draft_positions_host(input);
    query_input.positions = query_input.positions_host;
    query_input.runtime.device_tensors_ready = false;
  }
  return query_input;
}

bool DFlashWorkerImpl::prepare_draft_metadata(ForwardInput& query_input) {
  auto& params = query_input.input_params;
  auto& meta = params.meta;
  params.attn_metadata.reset();
  params.clear_linear_attention_state();
  params.attention.host.is_causal =
      draft_impl_->context_.get_model_args().attention_args().causal();
  const int32_t num_decode_tokens_per_req =
      draft_impl_->context_.num_decode_tokens_per_req();
  scale_decode_parallel_token_counts(params, num_decode_tokens_per_req);
  const bool grouped_kv =
      !params.multi_block_tables.empty() ||
      (meta.num_sequences == 0 && !draft_impl_->kv_caches().empty() &&
       draft_impl_->kv_caches().front().get_swa_cache().defined());
  // V4.1 shares the committed SWA pages across all queries in one request.
  if (grouped_kv && !is_v41_dspark_) {
    meta.q_max_seq_len = 1;
    meta.actual_num_sequences *= num_decode_tokens_per_req;
    return false;
  }
  meta.q_max_seq_len = num_decode_tokens_per_req;
  if (!ModelConfig::is_python_model_impl(options_.model_impl())) {
    return false;
  }
  std::replace(params.parallel.dp_global_token_nums.begin(),
               params.parallel.dp_global_token_nums.end(),
               /*old_value=*/0,
               num_decode_tokens_per_req);
  if (meta.num_sequences != 0) {
    return false;
  }

  DecodeBuildBuffers buf;
  buf.out_block_table_stride = 1;
  buf.build_execution_batch = true;
  buf.out_token_ids.assign(num_decode_tokens_per_req,
                           context_.get_model_args()
                               .speculative_args()
                               .block_diffusion_mask_token_id());
  buf.out_positions.resize(num_decode_tokens_per_req);
  std::iota(buf.out_positions.begin(), buf.out_positions.end(), /*value=*/0);
  buf.out_new_cache_slots.assign(num_decode_tokens_per_req, kPadSlotId);
  buf.out_block_tables = {kPaddingBlockId};
  buf.out_kv_seq_lens = {1};
  buf.out_q_cu_seq_lens_ = {0, num_decode_tokens_per_req};
  buf.out_paged_kv_indptr = {0, 1};
  buf.out_paged_kv_indices = {kPaddingBlockId};
  buf.out_paged_kv_last_page_len = {1};
  query_input.token_ids = query_input.token_ids_host =
      make_cpu_tensor(buf.out_token_ids);
  query_input.positions = query_input.positions_host =
      make_cpu_tensor(buf.out_positions);
  build_decode_metadata(params, buf);
  meta.actual_num_sequences = 0;
  query_input.runtime.input_host_buffer_has_layout = false;
  query_input.runtime.device_tensors_ready = false;
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  params.attention.rebuild_device_buffer(device_.unwrap());
  return true;
}

DFlashWorkerImpl::DFlashWorkerImpl(const ParallelArgs& parallel_args,
                                   const torch::Device& device,
                                   const runtime::Options& options,
                                   WorkerType worker_type)
    : DraftModelSpecWorkerImpl(
          parallel_args,
          device,
          options,
          worker_type,
          configure_draft_parallel_args(parallel_args),
          [&options] {
            runtime::Options draft_opts = options;
            draft_opts.backend("llm")
                .enable_schedule_overlap(/*enable_schedule_overlap=*/false)
                .enable_torch_compile(/*value=*/false)
                .is_draft_engine(/*is_draft_engine=*/true)
                .enable_graph_aux_hidden_states(
                    /*enable_graph_aux_hidden_states=*/false);
            return draft_opts;
          }()) {}

DFlashWorkerImpl::~DFlashWorkerImpl() {
  // Keep launch-thread-owned context alive until queued execution completes.
  drain_pending_execution();
}

bool DFlashWorkerImpl::init_model(const std::string& model_weights_path,
                                  int32_t random_seed,
                                  MasterStatus master_status) {
  const bool result = DraftModelSpecWorkerImpl::init_model(
      model_weights_path, random_seed, master_status);
  if (draft_impl_->get_status() == WorkerImpl::Status::LOADED) {
    const auto& target_args = impl_->context_.get_model_args();
    target_is_hybrid_recurrent_ = has_linear_attention_layers(target_args);
    is_v41_dspark_ = draft_impl_->context_.get_model_args().model_type() ==
                     kDeepseekV41DSparkModelType;
    expected_context_hidden_size_ =
        AuxHiddenCapture::aux_hidden_dim(target_args);
  }
  return result;
}

std::optional<ForwardOutput> DFlashWorkerImpl::step_empty(
    const ForwardInput& input) {
  if (!input.input_params.meta.batch_forward_type.is_decode()) {
    ForwardInput target_forward_input;
    std::optional<ForwardOutput> output = step_no_sync(
        *impl_, input, target_forward_input, prepare_stream_.get());
    // Active prefill ranks write the draft context KV without a draft forward.
    // Keep idle ranks symmetric: a draft MoE forward here would enter EP
    // collectives that active ranks never join and deadlock the whole group.
    // Sync the target forward before its staged input can be reused.
    compute_stream_->synchronize();
    if (output.has_value()) {
      output->sample_output.clear_embeddings();
    }
    return output;
  }

  ForwardInput query_input = make_draft_query_input(input);
  prepare_draft_metadata(query_input);
  ForwardInput draft_forward_input;
  run_draft_forward(query_input, draft_forward_input, prepare_stream_.get());

  ForwardInput validate_input = input.clone();
  scale_decode_parallel_token_counts(validate_input.input_params,
                                     options_.num_speculative_tokens() + 1);
  ForwardInput target_forward_input;
  auto output =
      step_no_sync(
          *impl_, validate_input, target_forward_input, prepare_stream_.get())
          .value();
  compute_stream_->synchronize();
  output.sample_output.clear_embeddings();
  return output;
}

std::optional<ForwardOutput> DFlashWorkerImpl::step_prefill(
    const ForwardInput& input) {
  ForwardInput target_forward_input;
  ForwardOutput output;
  {
    AUTO_COUNTER(speculative_execution_latency_seconds_target);
    output = step_no_sync(
                 *impl_,
                 input,
                 target_forward_input,
                 prepare_stream_.get(),
                 /*completion=*/WorkerImpl::ForwardCompletion::CALLER_MANAGED)
                 .value();
  }

  const torch::Tensor& embeddings = output.sample_output.embeddings;
  if (embeddings.defined()) {
    const torch::Tensor positions_host =
        draft_positions_host(target_forward_input);
    const Slice<int32_t> positions = tensor_slice(positions_host);
    CHECK_EQ(positions.size(), static_cast<size_t>(embeddings.size(0)))
        << "DFlash prefill hidden/position count mismatch.";
    const auto& params = target_forward_input.input_params;
    torch::Tensor context_cache_slots = params.attention.device.new_cache_slots;
    std::vector<int64_t> tail_indices;
    const auto& replay_starts = params.meta.swa_replay.decoder_starts;
    const bool write_tail = is_v41_dspark_ && !replay_starts.empty();
    if (!params.multi_block_tables.empty()) {
      const auto& lengths = params.attention.host;
      const auto& swa_blocks = params.multi_block_tables.front();
      const int32_t num_reqs = params.meta.num_sequences;
      CHECK_EQ(swa_blocks.dim(), 2);
      CHECK_LE(num_reqs, swa_blocks.size(/*dim=*/0));
      const auto query_lengths = util::q_seq_lens_view(lengths.q_cu_seq_lens);
      CHECK_GE(query_lengths.size(), static_cast<size_t>(num_reqs));
      CHECK_GE(lengths.kv_seq_lens.size(), static_cast<size_t>(num_reqs));
      const torch::Tensor host_blocks = to_cpu_contiguous(swa_blocks);
      const int32_t* block_ids = host_blocks.data_ptr<int32_t>();
      const int64_t table_stride = host_blocks.size(/*dim=*/1);
      const int32_t block_size = options_.block_size();
      std::vector<int32_t> grouped_swa_slots;
      grouped_swa_slots.reserve(positions.size());
      int64_t offset = 0;
      if (write_tail) {
        CHECK_EQ(replay_starts.size(), static_cast<size_t>(num_reqs));
      }
      for (int32_t req_id = 0; req_id < num_reqs; ++req_id) {
        const int32_t q_len = query_lengths[req_id];
        const int32_t kv_len = lengths.kv_seq_lens[req_id];
        CHECK_GE(kv_len, q_len)
            << "grouped prefill kv length must cover the query";
        const Slice<int32_t> block_table(block_ids + req_id * table_stride,
                                         table_stride);
        // Only the replay suffix has decoder states to project into draft KV.
        const int32_t start = kv_len - q_len;
        const int32_t first =
            write_tail ? std::max(start, replay_starts[req_id]) : start;
        for (int32_t pos = first; pos < kv_len; ++pos) {
          if (write_tail) {
            tail_indices.emplace_back(offset + pos - start);
          }
          grouped_swa_slots.emplace_back(
              util::compute_slot_mapping</*Ring=*/true>(
                  block_table, pos, block_size));
        }
        offset += q_len;
      }
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      context_cache_slots =
          async_h2d_tensor(grouped_swa_slots, device_.unwrap());
    }
    CHECK(context_cache_slots.defined())
        << "DFlash prefill requires context cache slots.";
    CHECK_EQ(static_cast<size_t>(context_cache_slots.numel()),
             write_tail ? tail_indices.size() : positions.size())
        << "DFlash prefill hidden/cache slot count mismatch.";

    AUTO_COUNTER(speculative_execution_latency_seconds_draft);
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    torch::Tensor positions_device = target_forward_input.positions;
    if (target_forward_input.uses_mrope()) {
      positions_device =
          positions_host.to(target_forward_input.positions.options(),
                            /*non_blocking=*/true);
    }
    if (!write_tail || tail_indices.size() == positions.size()) {
      write_context_kv(target_forward_input,
                       embeddings,
                       positions_device,
                       context_cache_slots);
    } else if (!tail_indices.empty()) {
      const auto indices = async_h2d_tensor(tail_indices, device_.unwrap());
      write_context_kv(target_forward_input,
                       embeddings.index_select(0, indices),
                       positions_device.index_select(0, indices),
                       context_cache_slots);
    }
  }

  if (input.sampling_params.num_sample_seqs() > 0) {
    this->write_target_prefill_context(input, output);
  } else {
    output.sample_output.clear_embeddings();
  }

  return finalize_step_output(std::move(output));
}

std::optional<ForwardOutput> DFlashWorkerImpl::step_decode(
    const ForwardInput& raw_input) {
  CHECK(embedding_cache_ != nullptr)
      << "DFlash embedding cache is not allocated";
  const auto& params = raw_input.input_params;
  CHECK_EQ(params.embedding.embedding_ids.size(),
           static_cast<size_t>(params.meta.num_sequences))
      << "DFlash decode embedding ids must match sequence count";
  const auto last_states = embedding_cache_->read_decode_states(
      params.embedding.embedding_ids, params.embedding.request_ids);
  ForwardInput input = raw_input.clone();
  update_decode_step_input(input, last_states);
  if (!params.embedding.linear_state_ids.empty() ||
      impl_->get_causal_lm()->is_hybrid_linear_attention()) {
    correct_target_decode_positions(input);
  }
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  if (input.sampling_params.min_token_positions().defined()) {
    const torch::Tensor logical_positions = draft_positions_host(input).to(
        input.sampling_params.min_token_positions().options(),
        /*non_blocking=*/true);
    input.sampling_params.min_tokens_remaining() =
        input.sampling_params.min_token_positions() - logical_positions;
  }
  return run_draft_and_verify(input);
}

std::optional<ForwardOutput> DFlashWorkerImpl::run_draft_and_verify(
    const ForwardInput& input) {
  ForwardInput validate_input;
  ForwardInput draft_forward_input;
  const auto [draft_token_ids, draft_logits] =
      run_decode_draft(input, validate_input, draft_forward_input);
  ForwardInput target_forward_input;
  const auto& params = input.sampling_params;
  if (is_v41_dspark_ && options_.cp_size() == 1 &&
      ModelConfig::is_python_model_impl(impl_->options().model_impl()) &&
      params.is_all_greedy() && !params.is_embeddings() &&
      !params.logits_bias().defined() &&
      !params.frequency_penalties().defined() &&
      !params.presence_penalties().defined() &&
      !params.repetition_penalties().defined() &&
      !params.filter_bitmask().defined() && !params.bad_words().defined() &&
      input.json_object_states.empty() &&
      input.json_object_state_snapshots.empty()) {
    validate_input.runtime.fixed_greedy_verify_width =
        draft_token_ids.size(1) + 1;
    validate_input.sampling_params.min_token_ids() = params.min_token_ids();
    validate_input.sampling_params.min_tokens_remaining() =
        params.min_tokens_remaining();
  }
  auto target =
      run_target_forward(draft_token_ids, validate_input, target_forward_input);
  Timer validation_timer;
  SampleOutput sample;
  if (validate_input.runtime.fixed_greedy_verify_width != 0 &&
      target.sample_output.next_tokens.defined()) {
    sample.next_tokens = greedy_rejection_sample(
        draft_token_ids,
        target.sample_output.next_tokens.view(
            {draft_token_ids.size(0),
             validate_input.runtime.fixed_greedy_verify_width}));
  } else {
    sample =
        rejection_sample(params, draft_token_ids, draft_logits, target.logits);
  }
  COUNTER_ADD(speculative_execution_latency_seconds_validation,
              validation_timer.elapsed_seconds());
  return finalize_verify(
      input, std::move(target), std::move(sample), &validate_input);
}

std::pair<torch::Tensor, torch::Tensor> DFlashWorkerImpl::run_decode_draft(
    const ForwardInput& input,
    ForwardInput& validate_input,
    ForwardInput& draft_forward_input) {
  Timer draft_timer;

  auto query_input = make_draft_query_input(input);
  prepare_query_inputs(query_input);

  ForwardOutput draft_output =
      run_draft_forward(query_input, draft_forward_input, prepare_stream_.get())
          .value();
  prepare_validate_inputs(input, validate_input);
  maybe_broadcast_spec_tokens(draft_output.sample_output.next_tokens,
                              input.sampling_params.sampling_mode());
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());

  return {draft_output.sample_output.next_tokens.view(
              {-1, options_.num_speculative_tokens()}),
          {}};
}

ForwardOutput DFlashWorkerImpl::run_target_forward(
    const torch::Tensor& draft_token_ids,
    ForwardInput& validate_input,
    ForwardInput& target_forward_input) {
  Timer target_timer;
  CHECK(
      compute_stream_->wait_event(validate_input.runtime.metadata_ready_event))
      << "failed to wait DFlash metadata ready event";
  prepare_verify_token_ids(validate_input, draft_token_ids);
  // V4.1's verification inputs are already resident and its Python executor
  // refreshes graph tensors on the caller's stream.
  Stream* target_prepare_stream = prepare_stream_.get();
  if (is_v41_dspark_ &&
      ModelConfig::is_python_model_impl(impl_->options().model_impl())) {
    validate_input.runtime.metadata_ready_event.reset();
    target_prepare_stream = nullptr;
  } else {
    validate_input.runtime.metadata_ready_event =
        compute_stream_->record_event_or_sync();
  }

  auto target_output = DraftModelSpecWorkerImpl::run_target_forward(
      validate_input, target_forward_input, target_prepare_stream);
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              target_timer.elapsed_seconds());

  return target_output;
}

std::optional<ForwardOutput> DFlashWorkerImpl::finalize_verify(
    const ForwardInput& input,
    ForwardOutput target_output,
    SampleOutput val_output,
    const ForwardInput* verify_input) {
  maybe_broadcast_spec_tokens(val_output.next_tokens,
                              input.sampling_params.sampling_mode());
  const auto& embeddings = target_output.sample_output.embeddings;
  const auto& embedding = input.input_params.embedding;
  torch::Tensor host_accepted_tokens;
  torch::Tensor device_accepted_tokens;
  StreamEventPtr host_tokens_ready;
  if (verify_input != nullptr && is_v41_dspark_ &&
      draft_impl_->options().enable_graph() &&
      !input.input_params.parallel.layer_synchronizer &&
      !input.input_params.parallel.layer_wise_load_synchronizer &&
      input.transfer_kv_infos.empty()) {
    const auto& slots =
        verify_input->input_params.attention.device.new_cache_slots;
    const auto& positions = verify_input->positions;
    if (slots.defined() && slots.numel() == val_output.next_tokens.numel() &&
        positions.numel() == slots.numel() &&
        !val_output.next_tokens.device().is_cpu()) {
      // Validation built these rows with the same logical positions and SWA
      // ring slots as the host append path. Mask rejected rows in place on
      // the device so the context graph can run at a fixed verification
      // width.
      auto committed_slots =
          slots.masked_fill(val_output.next_tokens.flatten().lt(0), -1);
      device_accepted_tokens = val_output.next_tokens.to(torch::kInt64);
      const auto accepted_ready = compute_stream_->record_event_or_sync();
      {
        c10::StreamGuard guard = prepare_stream_->set_stream_guard();
        CHECK(prepare_stream_->wait_event(accepted_ready));
        host_accepted_tokens = torch::empty(device_accepted_tokens.sizes(),
                                            torch::TensorOptions()
                                                .dtype(torch::kInt64)
                                                .device(torch::kCPU)
                                                .pinned_memory(true));
        host_accepted_tokens.copy_(device_accepted_tokens,
                                   /*non_blocking=*/true);
        host_tokens_ready = prepare_stream_->record_event_or_sync();
      }
#if defined(USE_NPU)
      // Positions originate on the prepare stream. The queued write may outlive
      // the verification input.
      positions.record_stream(compute_stream_->get_stream()->unwrap());
#endif
      write_context_kv(input,
                       embeddings.flatten(0, 1),
                       positions,
                       committed_slots,
                       /*wait_for_write=*/false);
    }
  }
  if (host_accepted_tokens.defined()) {
    CHECK(host_tokens_ready == nullptr || host_tokens_ready->synchronize());
    if (this->enable_schedule_overlap() && !options_.enable_disagg_pd() &&
        options_.host_blocks_factor() <= 1.0) {
      // The scheduler can consume accepted tokens while the draft cache write
      // finishes. The next draft reads those slots on the same compute stream.
      target_output.ready_event = std::move(host_tokens_ready);
    } else {
      target_output.ready_event = compute_stream_->record_event_or_sync();
    }
    val_output.next_tokens = std::move(host_accepted_tokens);
  } else {
    val_output.next_tokens =
        to_cpu_contiguous(val_output.next_tokens, /*dtype=*/torch::kInt64);
    const auto& accepted_tokens = val_output.next_tokens;
    const DecodeBatchContext batch_ctx = make_decode_batch_context(input);
    const int32_t block_size = options_.block_size();
    const int32_t token_width = accepted_tokens.size(/*dim=*/1);
    const size_t capacity = accepted_tokens.numel();
    DecodeBuildBuffers buf;
    prepare_decode_buffers(buf,
                           batch_ctx,
                           capacity,
                           /*emit_block_tables=*/false,
                           /*emit_token=*/false);
    std::vector<int64_t> accepted_idxes;
    accepted_idxes.reserve(capacity);
    const bool use_cache_positions = input.uses_mrope();
    std::vector<int32_t> cache_positions;
    if (use_cache_positions) {
      cache_positions.reserve(capacity);
    }
    const int64_t* tokens = accepted_tokens.const_data_ptr<int64_t>();
    for (int32_t seq_id = 0; seq_id < batch_ctx.num_requests; ++seq_id) {
      const int64_t row_offset = static_cast<int64_t>(seq_id) * token_width;
      for (int32_t token_idx = 0; token_idx < token_width; ++token_idx) {
        if (tokens[row_offset + token_idx] < 0) {
          break;
        }
        DecodeTokenInput token_input;
        token_input.req_id = seq_id;
        token_input.position_offset = token_idx;
        const int32_t cache_position =
            append_decode_token(batch_ctx, token_input, block_size, buf);
        if (use_cache_positions) {
          cache_positions.emplace_back(cache_position);
        }
        accepted_idxes.emplace_back(row_offset + token_idx);
      }
    }
    {
      c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
      torch::Tensor accepted_index =
          async_h2d_tensor(accepted_idxes, embeddings.device());
      torch::Tensor context_hidden =
          embeddings.flatten(/*start_dim=*/0, /*end_dim=*/1)
              .index_select(/*dim=*/0, accepted_index);
      torch::Tensor positions_device;
      if (use_cache_positions) {
        positions_device = async_h2d_tensor(cache_positions, device_.unwrap());
      } else {
        positions_device =
            async_h2d_tensor(buf.out_positions, device_.unwrap());
      }
      torch::Tensor new_cache_slots_device =
          async_h2d_tensor(buf.out_new_cache_slots, device_.unwrap());
      const auto context_hidden_ready_event =
          prepare_stream_->record_event_or_sync();
      CHECK(compute_stream_->wait_event(context_hidden_ready_event))
          << "failed to wait DFlash context hidden ready event";
      write_context_kv(
          input, context_hidden, positions_device, new_cache_slots_device);
    }
  }
  embedding_cache_->write_target_context(embedding.embedding_ids,
                                         embedding.request_ids,
                                         val_output.next_tokens,
                                         embeddings);

  return finalize_step_output(std::move(target_output),
                              std::move(val_output),
                              input.json_object_states);
}

torch::Tensor DFlashWorkerImpl::anchor_token_ids(
    const ForwardInput& input) const {
  const int32_t batch_size = input.input_params.meta.num_sequences;
  CHECK(input.token_ids_host.defined())
      << "block drafts require host token ids for the anchor.";
  CHECK_GE(input.token_ids_host.numel(), batch_size)
      << "anchor token count must cover the decode batch.";
  return input.token_ids_host.slice(/*dim=*/0, /*start=*/0, /*end=*/batch_size)
      .to(draft_impl_->device(), torch::kLong);
}

void DFlashWorkerImpl::prepare_validate_inputs(const ForwardInput& input,
                                               ForwardInput& validate_input) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  SpeculativeWorkerImpl::prepare_validate_inputs(input, validate_input);
  validate_input.input_params.embedding.input_embedding = torch::Tensor();
  if (target_is_hybrid_recurrent_) {
    auto& input_params = validate_input.input_params;
    const auto accepted_prefix_lengths =
        read_accepted_prefix_lengths(input.input_params);
    input_params.num_accepted_tokens_host.assign(
        accepted_prefix_lengths.begin(), accepted_prefix_lengths.end());
    input_params.num_accepted_tokens =
        torch::tensor(accepted_prefix_lengths,
                      validate_input.token_ids.options().dtype(torch::kInt32));
  }
  validate_input.runtime.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
}

torch::Tensor DFlashWorkerImpl::build_draft_logits_indices(
    int32_t num_reqs) const {
  const int32_t query_width = draft_impl_->context_.num_decode_tokens_per_req();
  const int32_t num_candidates = options_.num_speculative_tokens();
  return arange_indices(static_cast<int64_t>(num_reqs) * query_width, device_)
      .view({num_reqs, query_width})
      .narrow(/*dim=*/1, query_width - num_candidates, num_candidates)
      .reshape(/*shape=*/{-1});
}

void DFlashWorkerImpl::prepare_query_inputs(ForwardInput& query_input) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  auto& sampling = query_input.sampling_params;
  query_input.runtime.device_tensors_ready = false;
  auto& input_params = query_input.input_params;
  input_params.embedding.input_embedding = torch::Tensor();

  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  if (prepare_draft_metadata(query_input)) {
    sampling.logits_indices() = torch::Tensor();
  } else {
    const int32_t num_requests = input_params.meta.num_sequences;
    const int32_t num_decode_tokens_per_req =
        draft_impl_->context_.num_decode_tokens_per_req();
    DecodeBuildBuffers buf =
        expand_decode_inputs(query_input,
                             num_decode_tokens_per_req,
                             draft_impl_->options().block_size(),
                             context_.get_model_args()
                                 .speculative_args()
                                 .block_diffusion_mask_token_id());
    const int32_t num_logits = num_requests * num_speculative_tokens;
    const auto& draft_query_indices = draft_logits_indices_.get(
        num_logits, [&]() { return build_draft_logits_indices(num_requests); });
    build_decode_input(query_input, buf);
    sampling.logits_indices() = draft_query_indices;
  }
  if (query_input.skip_sampling_for_logits_only) {
    SamplingParameters logits_only;
    logits_only.logits_indices() = std::move(sampling.logits_indices());
    logits_only.is_embeddings() = sampling.is_embeddings();
    sampling = std::move(logits_only);
  } else {
    prepare_draft_sampling(/*probabilistic=*/false, sampling);
    for (auto* field : {&sampling.frequency_penalties(),
                        &sampling.presence_penalties(),
                        &sampling.repetition_penalties(),
                        &sampling.logits_bias(),
                        &sampling.unique_token_ids(),
                        &sampling.unique_token_counts(),
                        &sampling.unique_token_ids_lens()}) {
      if (field->defined() &&
          (num_speculative_tokens != 1 || !field->is_contiguous())) {
        *field = field->repeat_interleave(num_speculative_tokens, /*dim=*/0);
      }
    }
  }
  query_input.runtime.device_tensors_ready = true;
}

void DFlashWorkerImpl::write_context_kv(
    const ForwardInput& input,
    const torch::Tensor& context_hidden,
    const torch::Tensor& positions_device,
    const torch::Tensor& new_cache_slots_device,
    bool wait_for_write) {
  CHECK_EQ(context_hidden.dim(), 2) << "DFlash context hidden must be 2D.";
  CHECK_EQ(context_hidden.size(1), expected_context_hidden_size_)
      << "DFlash context hidden size must be hidden_size * "
      << "target_layer_ids.size().";

  CHECK(context_hidden.device() == device_.unwrap())
      << "DFlash context hidden must already be on the compute device.";

  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  if (auto& load_synchronizer =
          input.input_params.parallel.layer_wise_load_synchronizer) {
    draft_impl_->set_hierarchy_layer_synchronizer(input.input_params);
    CHECK(!load_synchronizer || load_synchronizer->wait_all_on_current_stream())
        << "Failed to wait for Host KV load completion before cache writes.";
  }

#if defined(USE_NPU)
  // PD PUSH: the draft context-KV scattered below is not covered by the target
  // push, so wire the draft push here. Overwrite layer_synchronizer with a
  // draft-sized one (one event per draft layer); the target's was already
  // waited on before this runs, so the overwrite is safe. No-op when
  // transfer_kv_infos is empty. NPU-only: the scatter's record_event loop is
  // NPU-gated, so a non-NPU push would stall on events that never record.
  KVTransferCompletion kv_transfers = [&]() {
    if (options_.kv_push_enabled() && !input.transfer_kv_infos.empty()) {
      std::shared_ptr<NPULayerSynchronizerImpl> layer_synchronizer =
          std::make_shared<NPULayerSynchronizerImpl>(
              draft_impl_->context_.get_model_args().n_layers());
      input.input_params.parallel.layer_synchronizer = layer_synchronizer;
      return KVTransferCompletion(kv_transfer_->push_kv_blocks_async(
          input.transfer_kv_infos,
          draft_impl_->context_.get_parallel_args(),
          layer_synchronizer,
          /*cache_namespace=*/CacheNamespace::SPEC_DRAFT));
    }
    return KVTransferCompletion{};
  }();
#endif

  CHECK(draft_impl_->write_context_kv(context_hidden,
                                      positions_device,
                                      new_cache_slots_device,
                                      input.input_params))
      << "DFlash context-KV scatter failed (layer_synchronizer record_event "
         "returned false); PD-PUSH transfer would deadlock.";

  // The context-KV scatter is the last device op of the step and is launched
  // no-sync. Under schedule-overlap the scheduler dispatches the next step's
  // host prep as soon as this step's host call returns, while this scatter may
  // still be in flight. Sync so the next step's draft query reads a fully
  // written context-KV cache instead of a partially scattered one.
  if (wait_for_write) {
    compute_stream_->synchronize();
  }

#if defined(USE_NPU)
  // Wait for the draft KV push (if any) so the source draft cache is not
  // overwritten by the next step while the transfer is still reading it
  // (mirrors step_internal's wait_kv_push()). No-op when no push was issued.
  kv_transfers.wait(
      draft_impl_->context_.get_parallel_args().kv_transfer_groups(), device_);
#endif
}

}  // namespace xllm

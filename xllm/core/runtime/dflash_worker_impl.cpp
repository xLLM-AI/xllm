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
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/rejection_sampler.h"
#if defined(USE_NPU) || defined(USE_MLU)
#include "core/kv_cache/transfer/mooncake_kv_transfer.h"
#endif
#if defined(USE_NPU)
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#include "core/layers/common/expanded_decode_metadata_builder.h"
#endif
#include "core/common/types.h"
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/model/aux_hidden_capture.h"
#include "core/framework/model/model_type.h"
#include "core/framework/model_loader/hf_model_config.h"
#include "core/framework/speculative/draft_config.h"
#include "core/framework/speculative/draft_extend_input.h"
#include "core/platform/platform.h"
#include "core/util/tensor_helper.h"
#include "runtime/llm_worker_impl.h"
#include "util/json_reader.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

bool DFlashWorkerImpl::prepare_draft_metadata(LlmForwardInput& query_input) {
  auto& params = query_input.input_params;
  // DeepSeek-V4 caches model-specific DSA layout in the attention metadata.
  params.attn_metadata.reset();
  params.clear_linear_attention_state();
  scale_decode_parallel_token_counts(params, decode_options_.query_width);
  if (!draft_needs_dummy_tokens_) {
    return false;
  }
  std::replace(params.parallel.dp_global_token_nums.begin(),
               params.parallel.dp_global_token_nums.end(),
               0,
               decode_options_.query_width);
  if (params.meta.num_sequences != 0) {
    return false;
  }

  build_idle_decode_input(query_input, decode_options_);
  params.meta.actual_num_sequences = 0;
  query_input.runtime.input_host_buffer_has_layout = false;
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  query_input.input_params.attention.rebuild_device_buffer(device_.unwrap());
  return true;
}

DFlashWorkerImpl::DFlashWorkerImpl(const ParallelArgs& parallel_args,
                                   const torch::Device& device,
                                   const runtime::Options& options)
    : DraftModelSpecWorkerImpl<LlmForwardInput>(
          parallel_args,
          device,
          options,
          WorkerType::LLM,
          configure_draft_parallel_args(parallel_args),
          [&options] {
            runtime::Options draft_opts = options;
            draft_opts
                .enable_schedule_overlap(/*enable_schedule_overlap=*/false)
                .is_draft_engine(/*is_draft_engine=*/true)
                .enable_graph_aux_hidden_states(
                    /*enable_graph_aux_hidden_states=*/false);
            return draft_opts;
          }()) {
  // The draft consumes the target's aux hidden states, which the
  // worker does not expose under CP; reject cp_size > 1 except
  // DeepSeek-V4 on NPU.
  if (parallel_args.cp_size() > 1) {
    CHECK(Platform::is_npu() && is_deepseek_v4_family(get_model_type(
                                    options.model_path(), options.backend())))
        << "Block-diffusion speculative decoding does not support "
           "context parallelism (cp_size > 1).";
  }
}

void DFlashWorkerImpl::apply_target_model_overrides(ModelArgs& args) const {
  args.layers_to_capture(
      read_capture_layer_ids(options_.draft_model_path().value()));
}

DFlashWorkerImpl::~DFlashWorkerImpl() {
  // Keep launch-thread-owned context alive until queued execution completes.
  drain_pending_execution();
}

bool DFlashWorkerImpl::init_model(const std::string& model_weights_path,
                                  int32_t random_seed,
                                  MasterStatus master_status) {
#if !defined(USE_NPU)
  LOG(FATAL) << options_.speculative_algorithm()
             << " block-diffusion draft is not supported on "
             << Platform::type_str() << ".";
#endif
  // DFlash draft attends each block non-causally, which the shared QWen3 model
  // only wires up on the chunked-prefill mask path. Without it the draft falls
  // back to a causal mask and proposal quality silently degrades, so require
  // the flag rather than accept a misconfigured run.
  CHECK(options_.enable_chunked_prefill())
      << "Block-diffusion speculative decoding requires "
         "--enable_chunked_prefill=true.";
  // Draft config's use_sliding_window / sliding_window is intentionally
  // ignored: xLLM NPU FIA hard-codes pre_tokens=INT_MAX, next_tokens=0
  // and never plumbs sliding_window into the aclnn call. Attended kv_len
  // on the draft path is bounded by the target sequence length, not by
  // block_size, so enforcing a block_size-vs-window relationship here
  // would compare the wrong quantities.
  const bool result = DraftModelSpecWorkerImpl<LlmForwardInput>::init_model(
      model_weights_path, random_seed, master_status);

  if (impl_->get_status() == WorkerImpl::Status::LOADED) {
    const ModelArgs& target_args = impl_->context_.get_model_args();
    target_is_hybrid_recurrent_ = has_linear_attention_layers(target_args);
  }

  if (draft_impl_->get_status() == WorkerImpl::Status::LOADED) {
    JsonReader reader;
    const std::string config_path = model_weights_path + "/config.json";
    CHECK(reader.parse(config_path))
        << "Failed to parse block-diffusion draft config: " << config_path;
    const int32_t mask_token_id =
        reader.value_or<int32_t>({"dflash_config.mask_token_id",
                                  "mask_token_id",
                                  "dspark_noise_token_id"},
                                 /*default=*/-1);
    CHECK_GE(mask_token_id, 0)
        << "Block-diffusion draft config requires mask_token_id, "
           "dflash_config.mask_token_id, or dspark_noise_token_id.";

    const ModelArgs& target_args = impl_->context_.get_model_args();
    CHECK_LT(mask_token_id, target_args.vocab_size())
        << "Block-diffusion mask_token_id (" << mask_token_id
        << ") must be < target vocab_size (" << target_args.vocab_size()
        << ").";
    const auto& draft_options = draft_impl_->options();
    const auto& algorithm = draft_options.speculative_algorithm();
    const auto& draft_context = draft_impl_->context_;
    const auto& draft_args = draft_context.get_model_args();
    decode_options_ = {
        {.query_width = draft_context.num_decode_tokens_per_req(),
         .per_request = SpeculativeConfig::chunked_block_diffusion(
                            algorithm, draft_args.model_type())
                            .value(),
         .causal = false},
        draft_options.block_size(),
        mask_token_id};
    draft_needs_dummy_tokens_ =
        SpeculativeConfig::is_dspark_algorithm(algorithm) &&
        decode_options_.per_request &&
        ModelConfig::is_python_model_impl(context_.get_model_impl());
    expected_context_hidden_size_ =
        AuxHiddenCapture::aux_hidden_dim(target_args);
  }
  return result;
}

std::optional<ForwardOutput> DFlashWorkerImpl::step_empty(
    const LlmForwardInput& input) {
  if (!input.input_params.meta.batch_forward_type.is_decode()) {
    LlmForwardInput target_forward_input;
    std::optional<ForwardOutput> output = step_no_sync(
        *impl_, input, target_forward_input, prepare_stream_.get());
    // Active prefill ranks write the draft context KV without a draft forward.
    // Keep idle ranks symmetric: a draft MoE forward here would enter EP
    // collectives that active ranks never join and deadlock the whole group.
    // Sync the target forward before its staged input can be reused.
    compute_stream_->synchronize();
    if (output.has_value()) {
      clear_all_output_embeddings(output.value());
    }
    return output;
  }

  LlmForwardInput query_input = input.clone();
  const int32_t num_sequences = query_input.input_params.meta.num_sequences;
  if (!prepare_draft_metadata(query_input)) {
    const int32_t rows_per_sequence =
        decode_options_.per_request ? 1 : decode_options_.query_width;
    update_decode_batch_metadata(query_input.input_params,
                                 decode_options_,
                                 num_sequences * rows_per_sequence);
  }
  LlmForwardInput draft_forward_input;
  run_draft_forward(query_input, draft_forward_input, prepare_stream_.get());

  LlmForwardInput validate_input = input.clone();
  scale_decode_parallel_token_counts(validate_input.input_params,
                                     options_.num_speculative_tokens() + 1);
  LlmForwardInput target_forward_input;
  auto output =
      step_no_sync(
          *impl_, validate_input, target_forward_input, prepare_stream_.get())
          .value();
  compute_stream_->synchronize();
  clear_all_output_embeddings(output);
  return output;
}

std::optional<ForwardOutput> DFlashWorkerImpl::step_prefill(
    const LlmForwardInput& input) {
  LlmForwardInput target_forward_input;
  ForwardOutput output;
  {
    AUTO_COUNTER(speculative_execution_latency_seconds_target);
    output = step_no_sync(*impl_,
                          input,
                          target_forward_input,
                          prepare_stream_.get(),
                          /*completion=*/ForwardCompletion::CALLER_MANAGED)
                 .value();
  }

  const torch::Tensor& embeddings = output.sample_output.embeddings;
  if (embeddings.defined()) {
    const Slice<int32_t> positions =
        tensor_slice(target_forward_input.positions_host);
    CHECK_EQ(positions.size(), static_cast<size_t>(embeddings.size(0)))
        << "DFlash prefill hidden/position count mismatch.";
    torch::Tensor context_cache_slots =
        target_forward_input.input_params.attention.device.new_cache_slots;
    if (!target_forward_input.input_params.multi_block_tables.empty()) {
      const DecodeBatchContext ctx =
          make_decode_batch_context(target_forward_input);
      std::vector<int32_t> grouped_swa_slots =
          build_grouped_prefill_swa_slots(ctx, options_.block_size());
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      context_cache_slots =
          async_h2d_tensor(grouped_swa_slots, device_.unwrap());
    }
    CHECK(context_cache_slots.defined())
        << "DFlash prefill requires context cache slots.";
    CHECK_EQ(static_cast<size_t>(context_cache_slots.numel()), positions.size())
        << "DFlash prefill hidden/cache slot count mismatch.";

    AUTO_COUNTER(speculative_execution_latency_seconds_draft);
    append_failed_request_ids(output,
                              write_context_kv(target_forward_input,
                                               embeddings,
                                               target_forward_input.positions,
                                               context_cache_slots));
  }

  if (input.sampling_params.num_sample_seqs() > 0) {
    prepare_first_draft_inputs(*embedding_cache_, input, output);
  } else {
    clear_all_output_embeddings(output);
  }

  return finalize_step_output(std::move(output));
}

std::optional<ForwardOutput> DFlashWorkerImpl::step_decode(
    const LlmForwardInput& raw_input) {
  LlmForwardInput input = raw_input.clone();

  CHECK(embedding_cache_ != nullptr)
      << "DFlash embedding cache is not allocated";

  std::vector<EmbeddingCache::DecodeState> last_states =
      embedding_cache_->read_decode_states(
          input.input_params.embedding.embedding_ids,
          input.input_params.embedding.request_ids);
  update_decode_step_input(input, last_states);
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  return run_draft_and_verify(input);
}

std::optional<ForwardOutput> DFlashWorkerImpl::run_draft_and_verify(
    const LlmForwardInput& input) {
  LlmForwardInput validate_input;
  LlmForwardInput draft_forward_input;
  const auto [draft_token_ids, draft_logits] =
      run_decode_draft(input, validate_input, draft_forward_input);
  LlmForwardInput target_forward_input;
  auto target =
      run_target_forward(draft_token_ids, validate_input, target_forward_input);
  Timer validation_timer;
  auto sample = xllm::rejection_sample(
      input.sampling_params, draft_token_ids, draft_logits, target.logits);
  COUNTER_ADD(speculative_execution_latency_seconds_validation,
              validation_timer.elapsed_seconds());
  return finalize_verify(input, std::move(target), std::move(sample));
}

std::pair<torch::Tensor, torch::Tensor> DFlashWorkerImpl::run_decode_draft(
    const LlmForwardInput& input,
    LlmForwardInput& validate_input,
    LlmForwardInput& draft_forward_input) {
  Timer draft_timer;

  auto query_input = input.clone();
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
    LlmForwardInput& validate_input,
    LlmForwardInput& target_forward_input) {
  Timer target_timer;
  CHECK(
      compute_stream_->wait_event(validate_input.runtime.metadata_ready_event))
      << "failed to wait DFlash metadata ready event";
  prepare_verify_token_ids(validate_input, draft_token_ids);
  validate_input.runtime.metadata_ready_event =
      compute_stream_->record_event_or_sync();

  auto target_output =
      DraftModelSpecWorkerImpl<LlmForwardInput>::run_target_forward(
          validate_input, target_forward_input, prepare_stream_.get());
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              target_timer.elapsed_seconds());

  return target_output;
}

std::optional<ForwardOutput> DFlashWorkerImpl::finalize_verify(
    const LlmForwardInput& input,
    ForwardOutput target_output,
    SampleOutput val_output) {
  maybe_broadcast_spec_tokens(val_output.next_tokens,
                              input.sampling_params.sampling_mode());
  val_output.next_tokens =
      to_cpu_contiguous(val_output.next_tokens, /*dtype=*/torch::kInt64);
  const auto& accepted_tokens = val_output.next_tokens;
  const auto& embeddings = target_output.sample_output.embeddings;
  const auto& embedding = input.input_params.embedding;

  const DecodeBatchContext batch_ctx = make_decode_batch_context(input);
  const int32_t block_size = options_.block_size();
  const int32_t token_width = accepted_tokens.size(/*dim=*/1);
  const size_t capacity = accepted_tokens.numel();
  DecodeBuildBuffers buf;
  prepare_decode_buffers(buf,
                         batch_ctx,
                         capacity,
                         /*emit_kv_len=*/false,
                         /*emit_block_tables=*/false,
                         /*emit_token=*/false);
  std::vector<int64_t> accepted_idxes;
  accepted_idxes.reserve(capacity);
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
      token_input.append_token = false;
      append_decode_token(batch_ctx, token_input, block_size, buf);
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
    torch::Tensor positions_device =
        async_h2d_tensor(buf.out_positions, device_.unwrap());
    torch::Tensor new_cache_slots_device =
        async_h2d_tensor(buf.out_new_cache_slots, device_.unwrap());
    const auto context_hidden_ready_event =
        prepare_stream_->record_event_or_sync();
    CHECK(compute_stream_->wait_event(context_hidden_ready_event))
        << "failed to wait DFlash context hidden ready event";
    append_failed_request_ids(
        target_output,
        write_context_kv(
            input, context_hidden, positions_device, new_cache_slots_device));
  }
  embedding_cache_->write_target_context(embedding.embedding_ids,
                                         embedding.request_ids,
                                         accepted_tokens,
                                         embeddings);

  return finalize_step_output(std::move(target_output),
                              std::move(val_output),
                              input.json_object_states);
}

torch::Tensor DFlashWorkerImpl::anchor_token_ids(
    const LlmForwardInput& input) const {
  const int32_t batch_size = input.input_params.meta.num_sequences;
  CHECK(input.token_ids_host.defined())
      << "block drafts require host token ids for the anchor.";
  CHECK_GE(input.token_ids_host.numel(), batch_size)
      << "anchor token count must cover the decode batch.";
  return input.token_ids_host.slice(/*dim=*/0, /*start=*/0, /*end=*/batch_size)
      .to(draft_impl_->device(), torch::kLong);
}

void DFlashWorkerImpl::prepare_validate_inputs(
    const LlmForwardInput& input,
    LlmForwardInput& validate_input) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  SpeculativeWorkerImpl<LlmForwardInput>::prepare_validate_inputs(
      input, validate_input, !target_is_hybrid_recurrent_);
  validate_input.input_params.embedding.input_embedding = torch::Tensor();
  if (target_is_hybrid_recurrent_) {
    LlmModelParams& input_params = validate_input.input_params;
    const auto accepted_prefix_lengths =
        read_accepted_prefix_lengths(input.input_params);
    input_params.num_accepted_tokens_host.assign(
        accepted_prefix_lengths.begin(), accepted_prefix_lengths.end());
    input_params.num_accepted_tokens =
        torch::tensor(accepted_prefix_lengths,
                      validate_input.token_ids.options().dtype(torch::kInt32));
#if defined(USE_NPU)
    if (impl_->options().enable_graph()) {
      layer::ExpandedDecodeMetadataBuilder::update_expanded_decode_metadata(
          ModelParamsView(input_params),
          device_.unwrap(),
          options_.block_size());
    }
#endif
  }
  validate_input.runtime.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
}

void DFlashWorkerImpl::prepare_query_inputs(LlmForwardInput& query_input) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  auto& sampling = query_input.sampling_params;
  query_input.runtime.device_tensors_ready = false;
  LlmModelParams& input_params = query_input.input_params;
  input_params.embedding.input_embedding = torch::Tensor();

  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  const bool idle_rank = prepare_draft_metadata(query_input);
  if (idle_rank) {
    sampling.logits_indices() = torch::Tensor();
  } else {
    DecodeBatchContext batch_ctx = make_decode_batch_context(query_input);
    DecodeBuildBuffers buf = expand_decode_inputs(batch_ctx, decode_options_);
    const int32_t query_width = decode_options_.query_width;
    const int32_t num_logits = batch_ctx.num_requests * num_speculative_tokens;
    const torch::Tensor& draft_query_indices =
        draft_logits_indices_.get(num_logits, [&]() {
          if (query_width == num_speculative_tokens) {
            return arange_indices(num_logits, device_);
          }
          return arange_indices(
                     static_cast<int64_t>(batch_ctx.num_requests) * query_width,
                     device_)
              .view({batch_ctx.num_requests, query_width})
              .narrow(/*dim=*/1,
                      query_width - num_speculative_tokens,
                      num_speculative_tokens)
              .reshape({-1});
        });
    build_decode_input(query_input, buf, decode_options_, device_);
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

std::vector<std::string> DFlashWorkerImpl::write_context_kv(
    const LlmForwardInput& input,
    const torch::Tensor& context_hidden,
    const torch::Tensor& positions_device,
    const torch::Tensor& new_cache_slots_device) {
  CHECK_EQ(context_hidden.dim(), 2) << "DFlash context hidden must be 2D.";
  CHECK_EQ(context_hidden.size(1), expected_context_hidden_size_)
      << "DFlash context hidden size must be hidden_size * "
      << "target_layer_ids.size().";

  CHECK(context_hidden.device() == device_.unwrap())
      << "DFlash context hidden must already be on the compute device.";

  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  CHECK(input.input_params.synchronize_draft_layer())
      << "Failed to wait for Draft Host KV load completion.";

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
      auto request_ids =
          KVTransfer::unique_request_ids(input.transfer_kv_infos);
      return KVTransferCompletion(kv_transfer_->push_kv_blocks_async(
                                      input.transfer_kv_infos,
                                      draft_impl_->context_.get_parallel_args(),
                                      layer_synchronizer,
                                      /*is_spec_draft=*/true),
                                  std::move(request_ids));
    }
    return KVTransferCompletion{};
  }();
#endif

  CHECK(draft_impl_->write_context_kv(context_hidden,
                                      positions_device,
                                      new_cache_slots_device,
                                      ModelParamsView(input.input_params)))
      << "DFlash context-KV scatter failed (layer_synchronizer record_event "
         "returned false); PD-PUSH transfer would deadlock.";

  // The context-KV scatter is the last device op of the step and is launched
  // no-sync. Under schedule-overlap the scheduler dispatches the next step's
  // host prep as soon as this step's host call returns, while this scatter may
  // still be in flight. Sync so the next step's draft query reads a fully
  // written context-KV cache instead of a partially scattered one.
  compute_stream_->synchronize();

#if defined(USE_NPU)
  // Wait for the draft KV push (if any) so the source draft cache is not
  // overwritten by the next step while the transfer is still reading it
  // (mirrors step_internal's wait_kv_push()). No-op when no push was issued.
  return kv_transfers.wait(
      draft_impl_->context_.get_parallel_args().kv_transfer_groups(), device_);
#else
  return {};
#endif
}

}  // namespace xllm

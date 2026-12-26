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
#include <exception>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/framework/model/model_args.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/runtime/py_executor_impl.h"
#if defined(USE_NPU) || defined(USE_MLU)
#include "core/kv_cache/transfer/mooncake_kv_transfer.h"
#endif
#if defined(USE_NPU)
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#endif
#include "core/common/constants.h"
#include "core/common/types.h"
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/model/seq_lens.h"
#include "core/util/tensor_helper.h"
#include "runtime/forward_params.h"
#include "runtime/llm_worker_impl.h"
#include "util/utils.h"

namespace xllm {

DFlashWorkerImpl::DFlashWorkerImpl(const ParallelArgs& parallel_args,
                                   const torch::Device& device,
                                   const runtime::Options& options,
                                   WorkerType worker_type)
    : DraftModelSpecWorkerImpl(
          parallel_args,
          device,
          options,
          worker_type,
          parallel_args,
          [&options] {
            runtime::Options draft_opts = options;
            draft_opts.backend(/*backend=*/"llm")
                .enable_schedule_overlap(/*enable_schedule_overlap=*/false)
                .enable_torch_compile(/*value=*/false)
                .is_draft_engine(/*is_draft_engine=*/true);
            return draft_opts;
          }()) {}

DFlashWorkerImpl::~DFlashWorkerImpl() { drain_pending_execution(); }

bool DFlashWorkerImpl::init_model(const std::string& model_weights_path,
                                  int32_t random_seed,
                                  MasterStatus master_status) {
  const bool result = DraftModelSpecWorkerImpl::init_model(
      model_weights_path, random_seed, master_status);
  if (result && draft_impl_->get_status() == WorkerImpl::Status::LOADED) {
    const auto& target_args = impl_->context_.get_model_args();
    target_is_hybrid_recurrent_ = has_linear_attention_layers(target_args);
    executor_ = &impl_->model_executor().python();
    executor_->set_draft(draft_impl_->model_executor().python());
  }
  return result;
}

void DFlashWorkerImpl::finish_kv_cache_allocation(int64_t blocks) {
  DraftModelSpecWorkerImpl::finish_kv_cache_allocation(blocks);
  if (executor_) {
    const auto& caches = draft_impl_->kv_caches();
    const auto& ratios =
        draft_impl_->context_.get_model_args().compress_ratios();
    window_only_ = !caches.empty() &&
                   caches.front().get_swa_cache().defined() &&
                   !ratios.empty() &&
                   std::all_of(ratios.begin(), ratios.end(), [](int32_t ratio) {
                     return ratio == 0;
                   });
    executor_->bind_draft_cache(caches);
  }
}

namespace {

torch::Tensor logical_positions(const ForwardInput& input) {
  const auto& attention = input.input_params.attention.host;
  const auto& offsets = attention.q_cu_seq_lens;
  auto positions = torch::empty({offsets.back()},
                                torch::TensorOptions()
                                    .dtype(/*dtype=*/torch::kInt32)
                                    .pinned_memory(/*pinned_memory=*/true));
  auto* data = positions.data_ptr<int32_t>();
  const size_t num_requests = offsets.size() - 1;
  for (size_t i = 0; i < num_requests; ++i) {
    const int32_t start =
        attention.kv_seq_lens[i] - (offsets[i + 1] - offsets[i]);
    std::iota(data + offsets[i], data + offsets[i + 1], start);
  }
  return positions;
}

}  // namespace

void DFlashWorkerImpl::prepare_draft_metadata(ForwardInput& query_input) {
  auto& params = query_input.input_params;
  auto& meta = params.meta;
  params.attn_metadata.reset();
  const auto& draft_args = draft_impl_->context_.get_model_args();
  params.attention.host.is_causal = draft_args.attention_args().causal();
  const int32_t num_decode_tokens_per_req =
      draft_impl_->context_.num_decode_tokens_per_req();
  scale_decode_parallel_token_counts(params, num_decode_tokens_per_req);
  const bool grouped_kv =
      !params.multi_block_tables.empty() ||
      (meta.num_sequences == 0 && !draft_impl_->kv_caches().empty() &&
       draft_impl_->kv_caches().front().get_swa_cache().defined());
  if (grouped_kv && !window_only_) {
    meta.actual_num_sequences *= num_decode_tokens_per_req;
    return;
  }
  std::replace(params.parallel.dp_global_token_nums.begin(),
               params.parallel.dp_global_token_nums.end(),
               /*old_value=*/0,
               num_decode_tokens_per_req);
  if (meta.num_sequences != 0) {
    return;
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
}

std::optional<ForwardOutput> DFlashWorkerImpl::step_empty(
    const ForwardInput& input) {
  ForwardInput draft;
  ForwardInput target;
  std::optional<ForwardInput> target_input;
  if (input.input_params.meta.batch_forward_type.is_decode()) {
    auto query = make_llm_draft_input(input);
    prepare_draft_metadata(query);
    run_draft_forward(query, draft, prepare_stream_.get());
    target_input = input.clone();
    scale_decode_parallel_token_counts(target_input->input_params,
                                       options_.num_speculative_tokens() + 1);
  }
  auto output = step_target_async(
      target_input ? *target_input : input, target, prepare_stream_.get());
  compute_stream_->synchronize();
  if (output) {
    output->sample_output.clear_embeddings();
  }
  return output;
}

bool DFlashWorkerImpl::can_execute_batch(const ForwardInput& input) const {
  const auto& params = input.input_params;
  return !options_.enable_disagg_pd() &&
         !options_.eplb_worker_config().enabled && !input.uses_mrope() &&
         input.transfer_kv_infos.empty() &&
         !params.parallel.layer_synchronizer &&
         !params.parallel.layer_wise_load_synchronizer &&
         !params.meta.requires_host_restore &&
         params.meta.host_writeback.empty();
}

std::optional<ForwardOutput> DFlashWorkerImpl::step_prefill(
    const ForwardInput& input) {
  ForwardInput target_forward_input;
  ForwardOutput output;
  c10::StreamGuard guard = compute_stream_->set_stream_guard();
  impl_->prepare_work_before_execute(
      input, target_forward_input, prepare_stream_.get());
  auto& sampling = target_forward_input.sampling_params;
  if (can_execute_batch(input) &&
      input.input_params.multi_block_tables.empty() &&
      !input.input_params.has_multimodal_input() &&
      !input.input_params.embedding.input_embedding.defined() &&
      !input.input_params.meta.batch_forward_type.is_mixed()) {
    CHECK(compute_stream_->wait_event(
        target_forward_input.runtime.metadata_ready_event));
    output.sample_output = impl_->model_executor().forward(target_forward_input,
                                                           impl_->kv_caches());
    if (!output.sample_output.next_tokens.defined()) {
      compute_stream_->synchronize();
    }
  } else {
    AUTO_COUNTER(speculative_execution_latency_seconds_target);
    target_forward_input.lm_head_output = LmHeadOutput::HIDDEN_ONLY;
    output = impl_
                 ->execute_no_sync_on_stream(
                     target_forward_input,
                     *compute_stream_,
                     /*completion=*/ForwardCompletion::CALLER_MANAGED)
                 .value();
  }
  output.logprobs = sampling.logprobs();
  output.max_top_logprobs = sampling.max_top_logprobs();

  const bool has_samples = sampling.num_sample_seqs() > 0;
  if (output.sample_output.embeddings.defined()) {
    auto positions = target_forward_input.uses_mrope()
                         ? logical_positions(target_forward_input)
                               .to(device_.unwrap(), /*non_blocking=*/true)
                         : target_forward_input.positions;
    if (has_samples) {
      if (sampling.min_token_positions().defined()) {
        sampling.min_tokens_remaining() =
            sampling.min_token_positions() -
            positions.index_select(/*dim=*/0, sampling.logits_indices());
      }
      AUTO_COUNTER(speculative_execution_latency_seconds_target);
      auto sample = executor_->target_forward(
          output.selected_hidden.unsqueeze(/*dim=*/1), sampling);
      sample.embeddings = std::move(output.sample_output.embeddings);
      sample.selected_embeddings =
          std::move(output.sample_output.selected_embeddings);
      output.sample_output = std::move(sample);
      output.selected_hidden = torch::Tensor();
    }
    AUTO_COUNTER(speculative_execution_latency_seconds_draft);
    extend_draft(
        target_forward_input, output.sample_output.embeddings, positions);
  }

  if (has_samples) {
    const auto next_tokens = prepare_target_prefill_output(output);
    const auto& embedding = input.input_params.embedding;
    embedding_cache_->write_prefill_target_context(
        embedding.embedding_ids, embedding.request_ids, next_tokens);
  } else {
    output.sample_output.clear_embeddings();
  }

  return finalize_step_output(std::move(output));
}

torch::Tensor DFlashWorkerImpl::prepare_decode_input(
    ForwardInput& input) const {
  const bool mrope = input.uses_mrope();
  const auto& embedding = input.input_params.embedding;
  const auto last_states = embedding_cache_->read_decode_states(
      embedding.embedding_ids, embedding.request_ids);
  update_decode_step_input(input, last_states);
  if (!embedding.linear_state_ids.empty() ||
      impl_->get_causal_lm()->is_hybrid_linear_attention()) {
    correct_target_decode_positions(input);
  }
  auto positions = mrope ? logical_positions(input) : torch::Tensor();
  auto& sampling = input.sampling_params;
  if (const auto& minimum = sampling.min_token_positions(); minimum.defined()) {
    const auto& logical = mrope ? positions : input.host_positions();
    sampling.min_tokens_remaining() =
        minimum - logical.to(minimum.options(), /*non_blocking=*/true);
  }
  return positions;
}

namespace {
bool can_use_device_anchors(const ForwardInput& input) {
  const auto& params = input.input_params;
  if (params.meta.is_graph_warmup || params.multi_block_tables.empty() ||
      !input.transfer_kv_infos.empty() || params.parallel.layer_synchronizer ||
      params.parallel.layer_wise_load_synchronizer ||
      !input.json_object_states.empty() ||
      !input.json_object_state_snapshots.empty()) {
    return false;
  }
  // Only negative anchors refer to a pending result. A prompt boundary or a
  // scheduler-supplied anchor must use the normal per-request state.
  const auto tokens = tensor_slice<int32_t>(input.token_ids_host);
  return std::all_of(
      tokens.begin(), tokens.end(), [](int32_t token) { return token < 0; });
}

}  // namespace

std::optional<ForwardOutput> DFlashWorkerImpl::step_decode(
    const ForwardInput& raw_input) {
  validate_decode_input(raw_input);
  c10::StreamGuard guard = compute_stream_->set_stream_guard();
  const bool direct = !window_only_ && can_execute_batch(raw_input);
  auto input = raw_input.clone();
  const auto& embedding = input.input_params.embedding;
  const auto& params = input.sampling_params;
  auto pending = window_only_ && can_use_device_anchors(input)
                     ? embedding_cache_->pending_tokens(embedding.embedding_ids,
                                                        embedding.request_ids)
                     : torch::Tensor();
  const bool mrope = raw_input.uses_mrope();
  torch::Tensor draft_positions;
  if (!pending.defined()) {
    draft_positions = prepare_decode_input(input);
  } else if (mrope) {
    draft_positions = logical_positions(input);
  }
  auto query = make_llm_draft_input(input);
  if (mrope) {
    query.positions_host = std::move(draft_positions);
  }
  prepare_query_inputs(query, direct);
  ForwardInput target_input;
  ForwardInput draft;
  ForwardInput target;
  ForwardOutput output;
  SampleOutput sample;
  if (direct) {
    prepare_target_inputs(input, target_input, direct);
    impl_->prepare_work_before_execute(target_input,
                                       target,
                                       compute_stream_.get(),
                                       /*record_ready_event=*/false);
    draft_impl_->prepare_work_before_execute(
        query, draft, compute_stream_.get(), /*record_ready_event=*/false);
    target.sampling_params = params;
    sample =
        impl_->model_executor().forward(target, impl_->kv_caches(), &draft);
  } else {
    std::vector<torch::Tensor> proposal;
    {
      AUTO_COUNTER(speculative_execution_latency_seconds_draft);
      if (pending.defined()) {
        c10::StreamGuard prepare_guard = prepare_stream_->set_stream_guard();
        const auto offsets =
            pending.ge(/*other=*/0).sum(/*dim=*/1, /*keepdim=*/true) - 1;
        const int64_t batch = pending.size(/*dim=*/0);
        query.token_ids.view({batch, -1})
            .select(/*dim=*/1, /*index=*/0)
            .copy_(pending.gather(/*dim=*/1, offsets).flatten());
        const auto delta = offsets.to(/*dtype=*/torch::kInt32);
        query.positions.view({batch, -1}).add_(delta);
        auto& attention = query.input_params.attention;
        attention.device.kv_seq_lens.add_(delta.flatten());
        for (int32_t& length : attention.host.kv_seq_lens) {
          length += options_.num_speculative_tokens();
        }
      }
      auto result =
          run_draft_forward(query, draft, prepare_stream_.get()).value();
      if (pending.defined()) {
        prepare_decode_input(input);
      }
      prepare_target_inputs(input, target_input, direct);
      proposal = executor_->draft_forward(
          draft.token_ids,
          result.selected_hidden.unflatten(
              /*dim=*/0, {-1, options_.num_speculative_tokens()}),
          params);
    }
    {
      AUTO_COUNTER(speculative_execution_latency_seconds_target);
      CHECK(compute_stream_->wait_event(
          target_input.runtime.metadata_ready_event));
      set_target_tokens(target_input, proposal.front());
      Stream* stream = window_only_ ? nullptr : prepare_stream_.get();
      target_input.runtime.metadata_ready_event =
          stream ? compute_stream_->record_event_or_sync() : nullptr;
      output = step_target_async(target_input, target, stream).value();
    }
    AUTO_COUNTER(speculative_execution_latency_seconds_validation);
    sample = executor_->target_forward(
        output.selected_hidden.unflatten(
            /*dim=*/0, {proposal.front().size(/*dim=*/0), -1}),
        params,
        proposal);
    output.selected_hidden = torch::Tensor();
  }
  output.logprobs = params.logprobs();
  output.max_top_logprobs = params.max_top_logprobs();
  auto& tokens = sample.next_tokens;
  const auto& parallel = input.input_params.parallel;
  const bool concurrent =
      window_only_ && draft_impl_->options().enable_graph() &&
      !parallel.layer_synchronizer && !parallel.layer_wise_load_synchronizer &&
      input.transfer_kv_infos.empty() && !mrope;
  const bool defer = enable_schedule_overlap() &&
                     (direct || (concurrent && !options_.enable_disagg_pd() &&
                                 options_.host_blocks_factor() <= 1.0 &&
                                 input.json_object_states.empty() &&
                                 input.json_object_state_snapshots.empty() &&
                                 !input.input_params.meta.is_graph_warmup));
  if (defer || concurrent) {
    auto& stream = concurrent ? *prepare_stream_ : *compute_stream_;
    if (concurrent) {
      CHECK(stream.wait_event(compute_stream_->record_event_or_sync()));
    }
    c10::StreamGuard copy_guard = stream.set_stream_guard();
    output.next_tokens_host =
        torch::empty(tokens.sizes(),
                     tokens.options()
                         .device(/*device=*/torch::kCPU)
                         .pinned_memory(/*pinned_memory=*/true));
    output.next_tokens_host.copy_(tokens, /*non_blocking=*/true);
    output.ready_event = stream.record_event_or_sync();
  }
  if (!direct) {
    const auto& attention = target_input.input_params.attention.device;
    auto positions = target_input.positions;
    if (mrope) {
      const int64_t query_width = tokens.size(/*dim=*/1);
      const auto starts = attention.kv_seq_lens - query_width;
      positions = (starts.unsqueeze(/*dim=*/1) +
                   torch::arange(query_width, starts.options()))
                      .flatten();
    }
#if defined(USE_NPU)
    if (concurrent) {
      const auto stream = compute_stream_->get_stream()->unwrap();
      positions.record_stream(stream);
      attention.new_cache_slots.record_stream(stream);
    }
#endif
    extend_draft(target_input,
                 output.sample_output.embeddings,
                 positions,
                 tokens,
                 concurrent);
  }
  if (defer) {
    output.retained_inputs.emplace_back(
        std::make_shared<ForwardInput>(std::move(draft)));
    output.retained_inputs.emplace_back(
        std::make_shared<ForwardInput>(std::move(target)));
    embedding_cache_->defer_target_context(embedding.embedding_ids,
                                           embedding.request_ids,
                                           tokens,
                                           output.next_tokens_host,
                                           output.ready_event);
  } else {
    if (concurrent) {
      CHECK(!output.ready_event || output.ready_event->synchronize());
      output.ready_event = compute_stream_->record_event_or_sync();
      tokens = std::move(output.next_tokens_host);
    } else {
      tokens = to_cpu_contiguous(tokens, /*dtype=*/torch::kInt64);
    }
    embedding_cache_->write_target_context(
        embedding.embedding_ids, embedding.request_ids, tokens);
  }
  return finalize_step_output(
      std::move(output), std::move(sample), input.json_object_states);
}

void DFlashWorkerImpl::prepare_target_inputs(const ForwardInput& input,
                                             ForwardInput& target_input,
                                             bool direct) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  SpeculativeWorkerImpl::prepare_validate_inputs(input, target_input);
  if (!direct) {
    target_input.lm_head_output = LmHeadOutput::HIDDEN_ONLY;
    const int64_t count = target_input.token_ids.numel();
    target_input.sampling_params.logits_indices() = target_logits_indices_.get(
        count, [&] { return arange_indices(count, device_); });
  }
  target_input.input_params.embedding.input_embedding = torch::Tensor();
  if (target_is_hybrid_recurrent_) {
    auto& input_params = target_input.input_params;
    const auto& embedding = input.input_params.embedding;
    const auto accepted_prefix_lengths =
        embedding_cache_->read_accepted_prefix_lengths(embedding.embedding_ids,
                                                       embedding.request_ids);
    input_params.num_accepted_tokens_host.assign(
        accepted_prefix_lengths.begin(), accepted_prefix_lengths.end());
    input_params.num_accepted_tokens = torch::tensor(
        accepted_prefix_lengths,
        target_input.token_ids.options().dtype(/*dtype=*/torch::kInt32));
  }
  target_input.runtime.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
}

void DFlashWorkerImpl::prepare_query_inputs(ForwardInput& query_input,
                                            bool direct) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  query_input.sampling_params = {};
  query_input.runtime.device_tensors_ready = false;
  auto& input_params = query_input.input_params;
  input_params.embedding.input_embedding = torch::Tensor();

  prepare_draft_metadata(query_input);
  const int32_t query_width = draft_impl_->context_.num_decode_tokens_per_req();
  auto buf = expand_decode_inputs(query_input,
                                  query_width,
                                  draft_impl_->options().block_size(),
                                  context_.get_model_args()
                                      .speculative_args()
                                      .block_diffusion_mask_token_id());
  if (!direct) {
    const int64_t num_requests = input_params.meta.num_sequences;
    const int32_t num_speculative_tokens = options_.num_speculative_tokens();
    const int64_t num_logits = num_requests * num_speculative_tokens;
    query_input.sampling_params.logits_indices() =
        draft_logits_indices_.get(num_logits, [&] {
          auto indices = arange_indices(buf.out_token_ids.size(), device_);
          if (indices.numel() == num_logits) {
            return indices;
          }
          return indices.view({num_requests, query_width})
              .slice(/*dim=*/1, -num_speculative_tokens)
              .flatten();
        });
  }
  build_decode_input(query_input, buf);
  query_input.lm_head_output = LmHeadOutput::HIDDEN_ONLY;
  query_input.runtime.device_tensors_ready = true;
}

void DFlashWorkerImpl::extend_draft(const ForwardInput& input,
                                    const torch::Tensor& hidden,
                                    const torch::Tensor& positions,
                                    const torch::Tensor& accepted,
                                    bool concurrent) {
  if (auto& load_synchronizer =
          input.input_params.parallel.layer_wise_load_synchronizer) {
    draft_impl_->set_hierarchy_layer_synchronizer(input.input_params);
    CHECK(!load_synchronizer || load_synchronizer->wait_all_on_current_stream())
        << "Failed to wait for Host KV load completion before cache writes.";
  }

  auto write = [&] {
    executor_->draft_extend(input, hidden, positions, accepted);
    if (!concurrent) {
      compute_stream_->synchronize();
    }
  };

#if defined(USE_NPU)
  if (options_.kv_push_enabled() && !input.transfer_kv_infos.empty()) {
    const auto& context = draft_impl_->context_;
    const auto& parallel = context.get_parallel_args();
    auto synchronizer = std::make_shared<NPULayerSynchronizerImpl>(
        context.get_model_args().n_layers());
    input.input_params.parallel.layer_synchronizer = synchronizer;
    KVTransferCompletion push(kv_transfer_->push_kv_blocks_async(
        input.transfer_kv_infos,
        parallel,
        synchronizer,
        draft_impl_->options().cache_namespace()));
    try {
      write();
    } catch (const std::exception& error) {
      synchronizer->abort();
      LOG(FATAL) << "Draft context KV write failed during P/D PUSH: "
                 << error.what();
    }
    return push.wait(parallel.kv_transfer_groups(), device_);
  }
#endif
  write();
}

}  // namespace xllm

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

#include "core/runtime/decoder_worker_impl.h"

#include <c10/core/StreamGuard.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <memory>
#include <optional>
#include <utility>

#include "core/common/macros.h"
#include "core/common/metrics.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/sampling/sampler.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#include "core/runtime/executor.h"
#include "core/util/timer.h"
#include "models/llm/py_causal_lm.h"

namespace xllm {
namespace {

void wait_input_ready_events(const ForwardInput& input, const Stream& stream) {
  CHECK(stream.wait_event(input.runtime.metadata_ready_event))
      << "failed to wait ForwardInput metadata ready event";
}

torch::Tensor selected_token_positions(const ForwardInput& input) {
  const auto indices = input.sampling_params.logits_indices().to(torch::kInt64);
  if (!input.uses_mrope()) {
    return input.positions.index_select(/*dim=*/0, indices);
  }

  // Rotary coordinates can compress visual tokens. Map each selected token
  // to its sequence, including batches where only some chunks are sampled.
  const auto& attention = input.input_params.attention.device;
  const auto query_ends = attention.q_cu_seq_lens.slice(/*dim=*/0, /*start=*/1);
  const auto sequences = torch::searchsorted(
      query_ends, indices, /*out_int32=*/false, /*right=*/true);
  const auto offsets = attention.kv_seq_lens - query_ends;
  return indices + offsets.index_select(/*dim=*/0, sequences);
}

}  // namespace

bool DecoderWorkerImpl::init_decoder(
    ModelContext& context,
    std::unique_ptr<CausalLM> (*create_model)(const ModelContext&)) {
  CHECK(model_ == nullptr) << "Model is already initialized.";
  model_ = create_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  // Only the Python target migrates experts. Keep the existing VLM check
  // for other implementations without changing legacy LLM initialization.
  const bool check_migration =
      ModelConfig::is_python_model_impl(context.get_model_impl())
          ? !options_.is_draft_engine()
          : options_.backend() == "vlm";
  if (options_.eplb_worker_config().enabled && check_migration) {
    CHECK(model_->supports_eplb())
        << "Model does not support EPLB expert weight migration: "
        << context.get_model_args().model_type();
  }
  model_executor_ = std::make_unique<Executor>(model_.get(), context, options_);
  model_executor_->set_dp_process_group(
      context.get_parallel_args().dp_local_process_group_);
  initialize_eplb(context);
  return true;
}

std::optional<ForwardOutput> DecoderWorkerImpl::step(
    const ForwardInput& input) {
  std::unique_ptr<Stream> stream = device_.current_stream();
  wait_input_ready_events(input, *stream);
  return step_internal(input, std::nullopt, /*prepare_sampling=*/{});
}

std::optional<ForwardOutput> DecoderWorkerImpl::step_for_schedule_overlap(
    const ForwardInput& input,
    const std::function<void()>& prepare_sampling) {
  prepare_schedule_overlap(input);
  return execute_no_sync_on_stream(input,
                                   *compute_stream_,
                                   ForwardCompletion::RECORD_EVENT,
                                   prepare_sampling);
}

std::optional<ForwardOutput> DecoderWorkerImpl::execute_no_sync_on_stream(
    const ForwardInput& input,
    Stream& compute_stream,
    ForwardCompletion completion,
    const std::function<void()>& prepare_sampling) {
  c10::StreamGuard stream_guard = compute_stream.set_stream_guard();
  wait_input_ready_events(input, compute_stream);
  return step_internal(input, completion, prepare_sampling);
}

std::optional<ForwardOutput> DecoderWorkerImpl::step_internal(
    const ForwardInput& input,
    std::optional<ForwardCompletion> completion,
    const std::function<void()>& prepare_sampling) {
  MULTI_MODEL_STEP_LOCK(LoadConfig::get_instance().enable_vmm_weights());

  Timer timer;
  const bool empty_shard =
      input.input_params.meta.num_sequences == 0 &&
      (!input.token_ids.defined() || input.token_ids.numel() == 0);
  if (empty_shard) {
    ForwardOutput output;
    if (eplb_executor_ != nullptr) {
      eplb_executor_->eplb_execute(input.input_params.expert.eplb_info);
      expert_load_data_.zero_();
      output.expert_load_data = expert_load_data_;
      output.prepared_token = eplb_executor_->consume_ready_prepare_token();
    }
    if (completion.has_value()) {
      finalize_no_sync_output(output, input, *completion);
    } else if (eplb_executor_ != nullptr) {
      const int32_t ret = device_.synchronize_default_stream();
      CHECK_EQ(ret, 0) << "synchronize_default_stream failed";
    }
    return output;
  }

  KVTransferCompletion kv_transfers = [&]() {
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
    if (options_.kv_push_enabled() && !input.transfer_kv_infos.empty()) {
      auto layer_synchronizer = std::make_shared<KVPushSynchronizerImpl>(
          context_.get_model_args().n_layers());
      input.input_params.parallel.layer_synchronizer = layer_synchronizer;
      return KVTransferCompletion(
          kv_transfer_->push_kv_blocks_async(input.transfer_kv_infos,
                                             context_.get_parallel_args(),
                                             std::move(layer_synchronizer),
                                             options_.cache_namespace()));
    }
#endif
    return KVTransferCompletion{};
  }();
  auto wait_kv_push = [&]() {
    return kv_transfers.wait(parallel_args_.kv_transfer_groups(), device_);
  };

  const auto& sampling_params = input.sampling_params;
  if (eplb_executor_ != nullptr) {
    eplb_executor_->start_eplb_step(input.input_params.expert.eplb_info);
  }

  auto model_output =
      forward_model(input.token_ids, input.positions, input.input_params);
  if (eplb_executor_ != nullptr) {
    eplb_executor_->finish_eplb_step();
  }
  if (!model_output.hidden_states.defined()) {
    wait_kv_push();
    return std::nullopt;
  }

  const bool overlap = enable_schedule_overlap();
  const bool speculative = options_.num_speculative_tokens() > 0;
  auto* python = dynamic_cast<PyCausalLM*>(model_.get());
  // Sharded argmax requires every TP rank to enter sampling.
  const bool sample_shards =
      python && overlap && !speculative && options_.cp_size() == 1 &&
      input.lm_head_output == LmHeadOutput::LOGITS &&
      !input.skip_sampling_for_logits_only &&
      input.json_object_states.empty() && python->supports_sharded_sampling() &&
      PyCausalLM::can_sample_greedy(sampling_params);
  torch::Tensor lm_head_input_indices;
  torch::Tensor selected_hidden;
  torch::Tensor logits = compute_logits(
      model_output,
      sampling_params,
      input.input_params.parallel,
      sample_shards ? LmHeadOutput::HIDDEN_ONLY : input.lm_head_output,
      lm_head_input_indices,
      selected_hidden);
  ForwardOutput output;
  output.mtp_topk_state = std::move(model_output.mtp_topk_state);
  if (eplb_executor_ != nullptr) {
    output.expert_load_data = expert_load_data_;
    output.prepared_token = eplb_executor_->consume_ready_prepare_token();
  }

  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());

  const bool return_model_output = overlap || is_driver() || speculative;
  if (return_model_output) {
    if (sampling_params.num_sample_seqs() > 0 &&
        input.lm_head_output != LmHeadOutput::HIDDEN_ONLY) {
      output.logprobs = sampling_params.logprobs();
      output.max_top_logprobs = sampling_params.max_top_logprobs();
      if (!input.skip_sampling_for_logits_only) {
        if (prepare_sampling) {
          prepare_sampling();
        }
        AUTO_COUNTER(execution_latency_seconds_sampling);
        const auto draw = [&](const SamplingParameters& params) {
          if (sample_shards) {
            output.sample_output.next_tokens =
                python->greedy_sample(selected_hidden, params);
          } else {
            output.sample_output = python ? python->sample(logits, params)
                                          : sample(logits, params);
          }
        };
        if (sampling_params.min_token_positions().defined()) {
          // Overlap can leave the scheduler's generated count one step behind.
          SamplingParameters current = sampling_params;
          current.min_tokens_remaining() =
              sampling_params.min_token_positions() -
              selected_token_positions(input);
          draw(current);
        } else {
          draw(sampling_params);
        }
      }
      output.logits = std::move(logits);
    }

    if (speculative) {
      set_hidden_states_for_drafter(output.sample_output,
                                    model_output,
                                    lm_head_input_indices,
                                    selected_hidden,
                                    input.input_params.meta);
    }
    if (input.lm_head_output != LmHeadOutput::LOGITS) {
      output.selected_hidden = std::move(selected_hidden);
    }
  }

  MULTI_MODEL_STEP_UNLOCK();
  if (!completion.has_value() &&
      (!return_model_output ||
       !can_skip_npu_graph_decode_sync(input.input_params.meta))) {
    const int32_t ret = device_.synchronize_default_stream();
    CHECK_EQ(ret, 0) << "synchronize_default_stream failed";
  }
  wait_kv_push();
  if (!return_model_output && eplb_executor_ == nullptr) {
    return std::nullopt;
  }
  if (completion.has_value()) {
    finalize_no_sync_output(output, input, *completion);
  }
  return output;
}

}  // namespace xllm

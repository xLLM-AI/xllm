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
#if defined(USE_CUDA) || defined(USE_MUSA)
#include "core/layers/cuda/flashinfer_workspace.h"
#endif
#include "core/runtime/executor.h"
#include "core/util/env_var.h"
#include "core/util/timer.h"

namespace xllm {
namespace {

#if defined(USE_CUDA) || defined(USE_MUSA)
void initialize_flashinfer_workspace(const torch::Device& device) {
  auto& workspace = layer::flashinfer::FlashinferWorkspace::get_instance();
  const auto buffer = workspace.get_int_workspace_buffer();
  if (!buffer.defined() || buffer.device() != device) {
    workspace.initialize(device);
  }
}
#endif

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

SampleOutput sample_decoder_tokens(torch::Tensor& logits,
                                   const ForwardInput& input) {
  const auto& params = input.sampling_params;
  if (!params.min_token_positions().defined()) {
    return sample(logits, params);
  }
  // Overlap can leave the scheduler's generated count one step behind.
  SamplingParameters current = params;
  current.min_tokens_remaining() =
      params.min_token_positions() - selected_token_positions(input);
  return sample(logits, current);
}

}  // namespace

DecoderWorkerImpl::DecoderWorkerImpl(const ParallelArgs& parallel_args,
                                     const torch::Device& device,
                                     const runtime::Options& options,
                                     bool is_input_release_deferred)
    : WorkerImpl(parallel_args, device, options, is_input_release_deferred) {
#if defined(USE_CUDA) || defined(USE_MUSA)
  // Python owns its workspace and TVM-FFI registration.
  if (!ModelConfig::is_python_model_impl(options_.model_impl())) {
    threadpool_.schedule(
        [device]() { initialize_flashinfer_workspace(device); });
  }
#endif
}

bool DecoderWorkerImpl::init_decoder(
    ModelContext& context,
    std::unique_ptr<CausalLM> (*create_model)(const ModelContext&)) {
  CHECK(model_ == nullptr) << "Model is already initialized.";
#if defined(USE_MUSA)
  static const bool use_pool_compute_stream = util::get_bool_env(
      "XLLM_MUSA_POOL_COMPUTE_STREAM", /*default_value=*/true);
  const bool is_qwen3 = context.get_model_args().model_type() == "qwen3";
  if (use_pool_compute_stream && !is_qwen3) {
    compute_stream_ = device_.get_stream_from_pool();
  } else if (use_pool_compute_stream) {
    LOG(WARNING) << "MUSA pool compute streams are not validated for Qwen3 "
                    "attention; using the default compute stream.";
  }
#endif

#if defined(USE_CUDA) || defined(USE_MUSA)
  // FlashInfer is thread-local. A speculative worker constructs target and
  // draft layers on its own thread, outside the leaf worker's pool.
  if (!ModelConfig::is_python_model_impl(context.get_model_impl())) {
    initialize_flashinfer_workspace(device_);
  }
#endif

  model_ = create_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  if (options_.eplb_worker_config().enabled && !options_.is_draft_engine()) {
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

  torch::Tensor lm_head_input_indices;
  torch::Tensor selected_hidden;
  torch::Tensor logits = compute_logits(model_output,
                                        sampling_params,
                                        input.input_params.parallel,
                                        input.return_selected_hidden,
                                        lm_head_input_indices,
                                        selected_hidden);
  ForwardOutput output;
  output.mtp_topk_state = std::move(model_output.mtp_topk_state);
  if (eplb_executor_ != nullptr) {
    output.expert_load_data = expert_load_data_;
    output.prepared_token = eplb_executor_->consume_ready_prepare_token();
  }

  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());

  const bool return_model_output = enable_schedule_overlap() || is_driver() ||
                                   options_.num_speculative_tokens() > 0;
  if (return_model_output) {
    if (sampling_params.num_sample_seqs() > 0) {
      output.logprobs = sampling_params.logprobs();
      output.max_top_logprobs = sampling_params.max_top_logprobs();
      if (!input.skip_sampling_for_logits_only) {
        if (prepare_sampling) {
          prepare_sampling();
        }
        AUTO_COUNTER(execution_latency_seconds_sampling);
        output.sample_output = sample_decoder_tokens(logits, input);
      }
      output.logits = logits;
    }

    if (options_.num_speculative_tokens() > 0) {
      set_hidden_states_for_drafter(output.sample_output,
                                    model_output,
                                    lm_head_input_indices,
                                    selected_hidden,
                                    input.input_params.meta);
    }
    if (input.return_selected_hidden) {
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

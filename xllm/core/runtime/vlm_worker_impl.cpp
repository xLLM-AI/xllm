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

#include "core/runtime/vlm_worker_impl.h"

#include <c10/core/StreamGuard.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "common/macros.h"
#include "common/metrics.h"
#include "core/framework/model/model_params_view.h"
#include "core/framework/sampling/sampler.h"
#include "core/framework/speculative/draft_extend_input.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "core/kv_cache/transfer/kv_transfer.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#include "models/model_registry.h"
#include "util/timer.h"

namespace xllm {

namespace {

void wait_input_ready_events(const VlmForwardInput& input,
                             const Stream& stream) {
  CHECK(stream.wait_event(input.runtime.metadata_ready_event))
      << "failed to wait VlmForwardInput metadata ready event";
}

}  // namespace

VLMWorkerImpl::VLMWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options,
                             bool is_input_release_deferred)
    : WorkerImpl(parallel_args, device, options, is_input_release_deferred) {
  device_.set_device();
}

bool VLMWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";

  // initialize model
  context.set_encoder_embedding_mode(false);
  const std::string& model_type = context.get_model_args().model_type();
  const std::string& implementation = context.get_extension_impl().empty()
                                          ? context.get_model_impl()
                                          : context.get_extension_impl();
  // A model type may register both a text decoder and a vision wrapper.
  const bool text_model = ModelRegistry::get_causalvlm_factory(
                              canonical_model_registration_name(model_type),
                              implementation) == nullptr &&
                          ModelRegistry::get_model_backend(model_type) == "llm";
  if (text_model) {
    auto model = create_llm_model(context);
    CHECK(model != nullptr) << "Failed to create model.";
    language_model_ = model.get();
    model_executor_ =
        std::make_unique<Executor>(model.get(), context, options_);
    model_ = std::move(model);
  } else {
    auto model = create_vlm_model(context);
    CHECK(model != nullptr) << "Failed to create model.";
    language_model_ = &model->language_model();
    model_executor_ =
        std::make_unique<Executor>(model.get(), context, options_);
    model_ = std::move(model);
  }
  if (options_.eplb_worker_config().enabled) {
    CHECK(language_model_->supports_eplb())
        << "Model does not support EPLB expert weight migration: "
        << model_type;
  }
  model_executor_->set_dp_process_group(
      context.get_parallel_args().dp_local_process_group_);
  initialize_eplb(context);
  return true;
}

bool VLMWorkerImpl::virtual_memory_sleep(MasterStatus master_status) {
  model_executor_->clear_multimodal_cache();
  return WorkerImpl::virtual_memory_sleep(master_status);
}

std::optional<ForwardOutput> VLMWorkerImpl::step(const VlmForwardInput& input) {
  std::unique_ptr<Stream> stream = device_.current_stream();
  wait_input_ready_events(input, *stream);
  return step_internal(input, ForwardSyncPolicy::LEGACY);
}

std::optional<ForwardOutput> VLMWorkerImpl::step_for_schedule_overlap(
    const VlmForwardInput& input,
    const std::function<void()>& prepare_sampling) {
  prepare_schedule_overlap(input);
  return execute_no_sync_on_stream(input,
                                   *compute_stream_,
                                   ForwardCompletion::RECORD_EVENT,
                                   prepare_sampling);
}

std::optional<ForwardOutput> VLMWorkerImpl::execute_no_sync_on_stream(
    const VlmForwardInput& input,
    Stream& compute_stream,
    ForwardCompletion completion,
    const std::function<void()>& prepare_sampling) {
  const ForwardSyncPolicy sync_policy = ForwardSyncPolicy::NO_SYNC;
  c10::StreamGuard stream_guard = compute_stream.set_stream_guard();
  wait_input_ready_events(input, compute_stream);
  return step_internal(input, sync_policy, completion, prepare_sampling);
}

std::optional<ForwardOutput> VLMWorkerImpl::step_internal(
    const VlmForwardInput& input,
    ForwardSyncPolicy sync_policy,
    ForwardCompletion completion,
    const std::function<void()>& prepare_sampling) {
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
    if (sync_policy == ForwardSyncPolicy::NO_SYNC) {
      finalize_no_sync_output(output, input, completion);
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
      auto request_ids =
          KVTransfer::unique_request_ids(input.transfer_kv_infos);
      return KVTransferCompletion(
          kv_transfer_->push_kv_blocks_async(input.transfer_kv_infos,
                                             context_.get_parallel_args(),
                                             std::move(layer_synchronizer),
                                             options_.is_draft_engine()),
          std::move(request_ids));
    }
#endif
    return KVTransferCompletion{};
  }();
  auto wait_kv_push = [&]() {
    return kv_transfers.wait(parallel_args_.kv_transfer_groups(), device_);
  };

  const auto& sampling_params = input.sampling_params;
  const bool enable_speculative_decode = options_.enable_speculative_decode();
  const bool has_logits_indices = sampling_params.num_sample_seqs() > 0;
  if (eplb_executor_ != nullptr) {
    eplb_executor_->start_eplb_step(input.input_params.expert.eplb_info);
  }
  ModelParamsView params(input.input_params);
  auto model_output = model_executor_->forward(
      input.token_ids, input.positions, kv_caches_, params);
  if (eplb_executor_ != nullptr) {
    eplb_executor_->finish_eplb_step();
  }
  torch::Tensor logits;
  torch::Tensor lm_head_input_indices;
  torch::Tensor sample_hidden_states;
  if (has_logits_indices) {
    lm_head_input_indices =
        remap_logits_indices(sampling_params.logits_indices(),
                             params.parallel,
                             model_output.hidden_states);
    if (lm_head_input_indices.device() != model_output.hidden_states.device()) {
      lm_head_input_indices =
          lm_head_input_indices.to(model_output.hidden_states.device());
    }
    auto logits_input = model_output.hidden_states.index_select(
        /*dim=*/0, lm_head_input_indices);
    logits = language_model_->logits_processor(logits_input);
    if (enable_speculative_decode &&
        !model_output.aux_hidden_states.defined()) {
      sample_hidden_states = std::move(logits_input);
    }
  }

  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());

  const bool return_model_output = enable_schedule_overlap() || is_driver() ||
                                   options_.enable_speculative_decode();
  if (!return_model_output && eplb_executor_ == nullptr) {
    if (sync_policy == ForwardSyncPolicy::LEGACY) {
      const int32_t ret = device_.synchronize_default_stream();
      CHECK_EQ(ret, 0) << "synchronize_default_stream failed";
    }
    return make_transfer_failure_output(wait_kv_push());
  }

  ForwardOutput output;
  if (eplb_executor_ != nullptr) {
    output.expert_load_data = expert_load_data_;
    output.prepared_token = eplb_executor_->consume_ready_prepare_token();
  }
  if (has_logits_indices && return_model_output) {
    output.logprobs = sampling_params.logprobs();
    output.max_top_logprobs = sampling_params.max_top_logprobs();
    if (!input.skip_sampling_for_logits_only) {
      if (prepare_sampling) {
        prepare_sampling();
      }
      auto sample_output = sample(logits, sampling_params);
      COUNTER_ADD(execution_latency_seconds_sampling, timer.elapsed_seconds());

      output.sample_output = sample_output;
    }
    output.logits = logits;
  }

  if (enable_speculative_decode) {
    output_spec_hidden_states(output.sample_output,
                              model_output,
                              lm_head_input_indices,
                              std::move(sample_hidden_states),
                              input.input_params.meta,
                              options_.is_draft_engine());
  }

  output.failed_request_ids = wait_kv_push();
  if (sync_policy == ForwardSyncPolicy::NO_SYNC) {
    finalize_no_sync_output(output, input, completion);
    return output;
  }

  if (!return_model_output ||
      !can_skip_npu_graph_decode_sync(input.input_params.meta)) {
    const int32_t ret = device_.synchronize_default_stream();
    CHECK_EQ(ret, 0) << "synchronize_default_stream failed";
  }
  return output;
}

}  // namespace xllm

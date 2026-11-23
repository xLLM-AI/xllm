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

#include "core/runtime/embed_vlm_worker_impl.h"

#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <memory>
#include <optional>

#include "common/metrics.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "models/model_registry.h"
#include "options.h"
#include "util/timer.h"

namespace xllm {

EmbedVLMWorkerImpl::EmbedVLMWorkerImpl(const ParallelArgs& parallel_args,
                                       const torch::Device& device,
                                       const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {}

bool EmbedVLMWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";

  context.set_encoder_embedding_mode(false);
  model_ = ModelConfig::is_python_model_impl(context.get_model_impl())
               ? create_decoder_model(context)
               : create_vlm_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  model_executor_ = std::make_unique<Executor>(model_.get(), context, options_);

  return true;
}

std::optional<ForwardOutput> EmbedVLMWorkerImpl::step(
    const ForwardInput& input) {
  MULTI_MODEL_STEP_LOCK(LoadConfig::get_instance().enable_vmm_weights());

  torch::DeviceGuard device_guard(device_);
  const auto stream = device_.current_stream();
  CHECK(stream->wait_event(input.runtime.metadata_ready_event))
      << "failed to wait embedding input metadata ready event";

  Timer timer;
  const auto model_output = forward_model(input);
  CHECK_EQ(stream->synchronize(), 0) << "embedding forward failed";
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());

  if (!driver_) {
    return std::nullopt;
  }

  ForwardOutput output;
  const auto& sampling_params = input.sampling_params;
  if (!sampling_params.is_embeddings() ||
      sampling_params.num_sample_seqs() <= 0) {
    return output;
  }

  const auto hidden_states = select_hidden_states_for_embedding(model_output);
  if (::xllm::ModelConfig::get_instance().enable_return_mm_full_embeddings()) {
    const auto& q_cu_seq_lens = input.input_params.attention.host.q_cu_seq_lens;
    auto& mm_embeddings = output.sample_output.mm_embeddings;
    mm_embeddings.reserve(q_cu_seq_lens.size() - 1);
    for (size_t i = 1; i < q_cu_seq_lens.size(); ++i) {
      mm_embeddings.push_back({hidden_states.slice(
          /*dim=*/0, q_cu_seq_lens[i - 1], q_cu_seq_lens[i])});
    }
  } else {
    output.sample_output.embeddings =
        model_->pooler(hidden_states, sampling_params.logits_indices());
    CHECK_EQ(stream->synchronize(), 0) << "embedding pooling failed";
  }
  return output;
}

}  // namespace xllm

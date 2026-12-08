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
#include "core/kv_cache/storage/kv_cache.h"
#include "framework/model/model_params.h"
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
  std::unique_ptr<Stream> stream = device_.current_stream();
  CHECK(stream->wait_event(input.runtime.metadata_ready_event))
      << "failed to wait embedding input metadata ready event";
  auto ret = device_.synchronize_default_stream();

  Timer timer;

  // TODO to adapt multi stream parallel later, just use [0] temporarily
  // all tensors should be on the same device as model
  auto flatten_tokens = input.token_ids.to(device_);
  auto flatten_positions = input.positions.to(device_);
  auto params = input.input_params.to(device_);
  auto sampling_params = input.sampling_params.to(device_, dtype_);

  auto model_output = model_executor_->forward(
      flatten_tokens, flatten_positions, kv_caches_, params);
  ret = device_.synchronize_default_stream();
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());

  if (!driver_) {
    return std::nullopt;
  }

  torch::Tensor hidden_states =
      select_hidden_states_for_embedding(model_output);
  // driver prepare model output
  ForwardOutput output;
  SampleOutput sample_output;
  if (sampling_params.num_sample_seqs() > 0 &&
      input.sampling_params.is_embeddings()) {
    // split full embeddings and add them to mm_embeddings
    // so that the user could receive embeddings of images and texts
    if (::xllm::ModelConfig::get_instance()
            .enable_return_mm_full_embeddings()) {
      const auto& q_seq_len_vec = input.input_params.attention.host.q_seq_lens;
      torch::Tensor embeddings = hidden_states;
      sample_output.mm_embeddings.reserve(q_seq_len_vec.size());
      int32_t token_start_idx = 0;
      for (int32_t seq_len : q_seq_len_vec) {
        auto seq_embed =
            embeddings.slice(0, token_start_idx, token_start_idx + seq_len);
        sample_output.mm_embeddings.emplace_back(
            std::vector<torch::Tensor>{seq_embed});
        token_start_idx += seq_len;
      }
    } else {
      sample_output.embeddings =
          model_->pooler(hidden_states, sampling_params.logits_indices());
    }
    output.sample_output = sample_output;
  }
  ret = device_.synchronize_default_stream();
  return output;
}

}  // namespace xllm

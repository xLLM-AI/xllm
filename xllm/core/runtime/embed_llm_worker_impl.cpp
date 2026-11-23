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

#include "core/runtime/embed_llm_worker_impl.h"

#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "core/common/macros.h"
#include "core/common/metrics.h"
#include "core/framework/config/load_config.h"
#include "core/framework/model/causal_lm.h"
#include "core/framework/model/model_output.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/multimodal/mm_type.h"
#include "core/runtime/executor.h"
#include "core/util/timer.h"
#include "models/model_registry.h"

namespace xllm {
namespace {

// The encoder flattens images across sequences. Restore request boundaries
// using the original per-sequence image counts.
ForwardOutput group_image_embeddings(const MMBatchData& batch,
                                     std::vector<torch::Tensor> embeddings) {
  ForwardOutput output;
  auto& groups = output.sample_output.mm_embeddings;
  groups.reserve(batch.mm_data_vec().size());
  size_t index = 0;
  for (const auto& sequence : batch.mm_data_vec()) {
    const size_t count = sequence.size();
    CHECK_LE(count, embeddings.size() - index)
        << "Missing image embeddings for sequence";
    auto& images = groups.emplace_back();
    images.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      images.emplace_back(std::move(embeddings[index++]));
    }
  }
  CHECK_EQ(index, embeddings.size()) << "Unexpected extra image embeddings";
  return output;
}

}  // namespace

EmbedLLMWorkerImpl::EmbedLLMWorkerImpl(const ParallelArgs& parallel_args,
                                       const torch::Device& device,
                                       const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {}

bool EmbedLLMWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";

  context.set_encoder_embedding_mode(options_.task_type() == "mm_embed");
  model_ = create_llm_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  model_executor_ = std::make_unique<Executor>(model_.get(), context, options_);

  return true;
}

std::optional<ForwardOutput> EmbedLLMWorkerImpl::step(
    const ForwardInput& input) {
  MULTI_MODEL_STEP_LOCK(LoadConfig::get_instance().enable_vmm_weights());

  torch::DeviceGuard device_guard(device_);
  const auto stream = device_.current_stream();
  CHECK(stream->wait_event(input.runtime.metadata_ready_event))
      << "failed to wait embedding input metadata ready event";
  CHECK_EQ(device_.synchronize_default_stream(), 0)
      << "Failed to synchronize embedding inputs";

  Timer timer;
  auto& params = input.input_params;
  const auto& sampling_params = input.sampling_params;
  const bool encoder_only = context_.get_model_args().encoder_embedding_mode();
  ModelOutput model_output;
  std::vector<torch::Tensor> image_embeddings;
  if (encoder_only) {
    CHECK(sampling_params.is_embeddings())
        << "mm_embed requires an embedding request.";
    CHECK(input.mm_data_.has_value());
    auto encoded = model_->encode(*input.mm_data_);
    const auto it = encoded.find(get_embedding_key(MMType::IMAGE));
    if (it == encoded.end()) {
      LOG(ERROR) << "Missing image embeddings";
      return std::nullopt;
    }
    if (auto* images = std::get_if<std::vector<torch::Tensor>>(&it->second)) {
      image_embeddings = std::move(*images);
    } else if (const auto* packed = std::get_if<torch::Tensor>(&it->second)) {
      const auto grid = input.mm_data_->get(/*key=*/"image_grid_thw");
      const int64_t merge = context_.get_model_args().mm_image_merge_size();
      if (!grid || !grid->defined() || !packed->defined() || merge <= 0) {
        LOG(ERROR) << "Invalid packed image embeddings or grid";
        return std::nullopt;
      }
      const auto sizes = grid->prod(/*dim=*/-1)
                             .floor_divide(merge * merge)
                             .to(/*device=*/torch::kCPU, /*dtype=*/torch::kLong)
                             .contiguous();
      image_embeddings = packed->split_with_sizes(
          at::IntArrayRef(sizes.data_ptr<int64_t>(), sizes.numel()), /*dim=*/0);
    } else {
      LOG(ERROR) << "Invalid 'image|embedding' in encode output.";
      return std::nullopt;
    }
  } else {
    model_output = forward_model(input);
  }
  CHECK_EQ(device_.synchronize_default_stream(), 0)
      << "Failed to synchronize embedding forward";
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());

  if (!driver_) {
    return std::nullopt;
  }
  if (encoder_only) {
    return group_image_embeddings(*input.mm_data_, std::move(image_embeddings));
  }

  torch::Tensor hidden_states =
      select_hidden_states_for_embedding(model_output);
  ForwardOutput output;
  if (sampling_params.num_sample_seqs() > 0 &&
      sampling_params.is_embeddings()) {
    auto& sample_output = output.sample_output;
    if (options_.multimodal() && options_.enable_return_mm_full_embeddings()) {
      const auto& q_cu_seq_lens = params.attention.host.q_cu_seq_lens;
      sample_output.mm_embeddings.reserve(params.meta.num_sequences);
      for (size_t i = 1; i < q_cu_seq_lens.size(); ++i) {
        sample_output.mm_embeddings.emplace_back(
            /*count=*/1,
            hidden_states.slice(
                /*dim=*/0, q_cu_seq_lens[i - 1], q_cu_seq_lens[i]));
      }
    } else {
      sample_output.embeddings =
          model_->pooler(hidden_states, sampling_params.logits_indices());
    }
    output.logprobs = sampling_params.logprobs();
    output.max_top_logprobs = sampling_params.max_top_logprobs();
  }
  CHECK_EQ(device_.synchronize_default_stream(), 0)
      << "Failed to synchronize embedding output";
  return output;
}

}  // namespace xllm

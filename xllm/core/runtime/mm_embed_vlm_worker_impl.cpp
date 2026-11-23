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

#include "core/runtime/mm_embed_vlm_worker_impl.h"

#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <iterator>
#include <memory>
#include <numeric>
#include <optional>

#include "common/metrics.h"
#include "framework/model/causal_vlm.h"
#include "models/model_registry.h"
#include "options.h"
#include "util/timer.h"

namespace xllm {

MMEmbedVLMWorkerImpl::MMEmbedVLMWorkerImpl(const ParallelArgs& parallel_args,
                                           const torch::Device& device,
                                           const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {}

bool MMEmbedVLMWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";

  context.set_encoder_embedding_mode(true);
  model_ = create_vlm_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  model_executor_ = std::make_unique<Executor>(model_.get(), context, options_);

  return true;
}

std::optional<ForwardOutput> MMEmbedVLMWorkerImpl::step(
    const ForwardInput& input) {
  CHECK(input.sampling_params.is_embeddings())
      << "Only mm embedding is supported.";
  const auto& mm_data = input.mm_data_.value();

  torch::DeviceGuard device_guard(device_);
  const auto stream = device_.current_stream();
  CHECK(stream->wait_event(input.runtime.metadata_ready_event))
      << "failed to wait ForwardInput metadata ready event";

  Timer timer;
  auto* vlm_model = static_cast<CausalVLM*>(model_.get());
  const auto encode_output = vlm_model->encode(mm_data);
  CHECK_EQ(stream->synchronize(), 0) << "multimodal embedding forward failed";
  const auto it = encode_output.find(get_embedding_key(/*type=*/MMType::IMAGE));
  const auto* packed = it == encode_output.end()
                           ? nullptr
                           : std::get_if<torch::Tensor>(&it->second);
  if (packed == nullptr) {
    LOG(ERROR) << "Invalid 'image|embedding' in encode output.";
    return std::nullopt;
  }
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());

  if (!driver_) {
    return std::nullopt;
  }

  const auto& mm_data_vec = mm_data.mm_data_vec();
  std::vector<int64_t> item_token_counts;
  item_token_counts.reserve(std::accumulate(
      mm_data_vec.begin(),
      mm_data_vec.end(),
      size_t{0},
      [](size_t count, const MMData& seq) { return count + seq.size(); }));
  for (const auto& seq : mm_data_vec) {
    for (const auto& item : seq.items<MMItemVec>()) {
      item_token_counts.push_back(item.state().mm_token_num());
    }
  }
  auto embeddings = packed->split_with_sizes(item_token_counts, /*dim=*/0);

  ForwardOutput output;
  auto& mm_embeddings = output.sample_output.mm_embeddings;
  mm_embeddings.reserve(mm_data_vec.size());
  auto next = std::make_move_iterator(embeddings.begin());
  for (const auto& seq : mm_data_vec) {
    const auto end = next + seq.size();
    mm_embeddings.emplace_back(next, end);
    next = end;
  }

  return output;
}

}  // namespace xllm

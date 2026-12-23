/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "core/distributed_runtime/vlm_engine.h"

#include <algorithm>

#include "core/common/metrics.h"
#include "core/distributed_runtime/worker_step_dispatch.h"
#include "core/util/timer.h"

namespace xllm {

void VLMEngine::attach_embedding_output_metadata(
    const Batch& batch,
    RawForwardOutput& output) const {
  if (!options_.enable_return_embedding_modality_tags() ||
      !options_.enable_return_mm_full_embeddings() ||
      output.outputs.size() != batch.size()) {
    return;
  }

  for (size_t output_index = 0; output_index < output.outputs.size();
       ++output_index) {
    auto& sample_output = output.outputs[output_index];
    const auto& embeddings = sample_output.mm_embeddings;
    const auto& sequence = *batch[output_index];
    if (sequence.embedding_output_layout() == EmbeddingOutputLayout::PER_ITEM ||
        embeddings.empty() ||
        !std::all_of(embeddings.begin(),
                     embeddings.end(),
                     [&sequence](const torch::Tensor& embedding) {
                       return embedding.defined() && embedding.dim() > 0 &&
                              embedding.size(0) ==
                                  static_cast<int64_t>(
                                      sequence.num_prompt_tokens());
                     })) {
      continue;
    }

    std::vector<int64_t> modality_tags;
    modality_tags.reserve(sequence.num_prompt_tokens());
    const auto tokens = sequence.tokens();
    for (size_t index = 0; index < sequence.num_prompt_tokens(); ++index) {
      const int32_t token_id = tokens[index];
      const bool is_vision_token = token_id == args_.vision_start_token_id() ||
                                   token_id == args_.vision_end_token_id() ||
                                   token_id == args_.image_token_id() ||
                                   token_id == args_.video_token_id();
      modality_tags.emplace_back(is_vision_token ? 0 : 1);
    }
    sample_output.mm_embeddings_metadata["token_tags"] =
        torch::tensor(modality_tags, torch::kInt64);
  }
}

ForwardOutput VLMEngine::step(BatchGroup& batch) {
  if (distributed_worker_manager_->get_worker_clients().empty()) {
    return {};
  }
  Timer timer;
  auto outputs = execute_step(batch);
  for (size_t dp_rank = 0; dp_rank < outputs.size(); ++dp_rank) {
    attach_embedding_output_metadata(batch[dp_rank], outputs[dp_rank]);
  }
  batch.apply_outputs(outputs,
                      options_.enable_schedule_overlap()
                          ? BatchOutputAction::RESERVE_PENDING
                          : BatchOutputAction::IMMEDIATE);

  COUNTER_ADD(engine_latency_seconds, timer.elapsed_seconds());
  return {};
}

std::vector<RawForwardOutput> VLMEngine::collect_step_outputs(
    const BatchGroup& batch) {
  CHECK_EQ(batch.size(), options_.dp_size());
  auto outputs = collect_worker_step_outputs(
      distributed_worker_manager_->get_worker_clients(),
      batch,
      eplb_controller_.get(),
      &WorkerClient::get_last_vlm_step_result_async);
  for (size_t dp_rank = 0; dp_rank < outputs.size(); ++dp_rank) {
    attach_embedding_output_metadata(batch[dp_rank], outputs[dp_rank]);
  }
  return outputs;
}

}  // namespace xllm

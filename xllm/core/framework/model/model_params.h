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

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "core/framework/model/domain_attention_input.h"
#include "core/util/tensor_helper.h"

namespace xllm {

class ModelParams final {
 public:
  ModelParams() = default;
  explicit ModelParams(bool is_multimodal) {
    if (is_multimodal) {
      multimodal.emplace();
    }
  }
  ModelParams& operator=(const ModelParams&) = delete;
  ModelParams(ModelParams&&) = default;
  ModelParams& operator=(ModelParams&&) = default;

  ModelParams clone() const { return *this; }

  ModelParams to(const torch::Device& device) const {
    ModelParams params;
    params.meta = meta;
    params.attention = attention.to(device);
    params.embedding = embedding.to(device);
    params.parallel = parallel.to(device);
    if (multimodal.has_value()) {
      params.multimodal = multimodal->to(device);
    }
    params.expert = expert.to(device);
    params.graph = graph.to(device);
    params.linear_state_validity_mask = linear_state_validity_mask;
    params.prefill_without_cache = prefill_without_cache;
    params.num_accepted_tokens = safe_to(num_accepted_tokens, device, true);
    params.num_accepted_tokens_host = num_accepted_tokens_host;
    params.mtp_topk_state =
        mtp_topk_state == nullptr ? nullptr : mtp_topk_state->to(device);
    params.multi_block_tables.reserve(multi_block_tables.size());
    for (const auto& table : multi_block_tables) {
      params.multi_block_tables.emplace_back(
          safe_to(table, table.options().device(torch::kCPU), true));
    }
    materialize_linear_state_indices(params.embedding, device);
#if defined(USE_MUSA)
    params.attn_metadata = attn_metadata;
#endif
    return params;
  }

  bool has_multimodal_input() const {
    return multimodal.has_value() && multimodal->mm_data.valid();
  }

  bool record_layer(uint32_t layer_idx, const torch::Device& device) const {
#if defined(USE_NPU)
    if (parallel.layer_synchronizer) {
      return parallel.layer_synchronizer->record_event(layer_idx,
                                                       device.index());
    }
#elif defined(USE_MLU) || defined(USE_DCU)
    if (parallel.layer_synchronizer != nullptr) {
      return parallel.layer_synchronizer->record_current(layer_idx,
                                                         device.index());
    }
#else
    (void)layer_idx;
    (void)device;
#endif
    return true;
  }

  void clear_linear_attention_state() {
    embedding.linear_state_ids.clear();
    embedding.linear_state_indices = torch::Tensor();
    embedding.linear_state_read_ids.clear();
    embedding.linear_state_read_indices = torch::Tensor();
    linear_state_validity_mask.clear();
  }

  BatchInputMeta meta;
  AttentionInput attention;
  EmbeddingInput embedding;
  ParallelInput parallel;
  // The VLM wire format includes this slot even on steps without media.
  std::optional<VlmVisionInput> multimodal;
  ExpertInput expert;
  GraphInput graph;
  std::vector<torch::Tensor> multi_block_tables;
  std::vector<int64_t> linear_state_validity_mask;
  bool prefill_without_cache = false;
  torch::Tensor num_accepted_tokens;
  MtpTopkStatePtr mtp_topk_state;
  std::vector<int64_t> num_accepted_tokens_host;
  std::shared_ptr<layer::AttentionMetadata> attn_metadata;
  bool enable_graph = false;

 private:
  ModelParams(const ModelParams&) = default;
};

}  // namespace xllm

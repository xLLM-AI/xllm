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

#include <absl/container/flat_hash_map.h>
#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "core/framework/model/model_args.h"
#include "core/framework/model/model_params.h"
#include "core/layers/common/attention_metadata.h"

namespace xllm {

class KVCache;

inline constexpr auto kGraphAttentionCacheDtype = torch::kBFloat16;

class GraphExecutionInput final {
 public:
  explicit GraphExecutionInput(const ModelParams& source);
  GraphExecutionInput(ModelParams&&) = delete;
  GraphExecutionInput(const GraphExecutionInput&) = delete;

  const ModelParams& params() const;
  ModelParams& mutable_params();
  void pad_dp_token_counts(int32_t token_count);

 private:
  const ModelParams& source_;
  std::optional<ModelParams> owned_params_;
};

void stage_graph_tokens(const torch::Tensor& tokens,
                        const torch::Tensor& positions,
                        int64_t padded_num_tokens,
                        torch::Tensor& dst_tokens,
                        torch::Tensor& dst_positions);

torch::Tensor graph_decode_query_offsets(
    const torch::Tensor& unit_width_offsets,
    absl::flat_hash_map<int32_t, torch::Tensor>& offsets_by_width,
    int64_t num_tokens,
    int64_t num_requests);

void fill_persistent_graph_cu_seq_lens(const ModelParams& params,
                                       int64_t actual_batch_size,
                                       int64_t padded_batch_size,
                                       torch::Tensor& q_cu_seq_lens,
                                       torch::Tensor& kv_cu_seq_lens);

void validate_graph_attention_cache(const std::vector<KVCache>& kv_caches);

std::shared_ptr<layer::AttentionMetadata> build_graph_attention_metadata(
    const ModelParams& params,
    const ModelArgs& args);

}  // namespace xllm

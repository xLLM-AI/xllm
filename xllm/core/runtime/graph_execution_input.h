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

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/framework/model/model_args.h"
#include "core/framework/model/model_params_view.h"
#include "core/layers/common/attention_metadata.h"

namespace xllm {

class KVCache;

class GraphExecutionInput final {
 public:
  explicit GraphExecutionInput(const ModelParamsView& source);
  GraphExecutionInput(ModelParamsView&&) = delete;
  GraphExecutionInput(const GraphExecutionInput&) = delete;
  GraphExecutionInput(GraphExecutionInput&&) = default;

  const ModelParamsView& params() const;
  ModelParamsView& mutable_params();
  void pad_dp_token_counts(int32_t token_count);

 private:
  const ModelParamsView& source_;
  std::optional<ModelParamsView> owned_params_;
};

void fill_persistent_graph_cu_seq_lens(const ModelParamsView& params,
                                       int64_t actual_batch_size,
                                       int64_t actual_num_tokens,
                                       int64_t padded_num_tokens,
                                       torch::Tensor& q_cu_seq_lens,
                                       torch::Tensor& kv_cu_seq_lens);

std::pair<torch::Tensor, torch::Tensor> get_first_full_attention_cache(
    const std::vector<KVCache>& kv_caches);

std::shared_ptr<layer::AttentionMetadata> build_graph_attention_metadata(
    const ModelParamsView& params,
    const ModelArgs& args);

}  // namespace xllm

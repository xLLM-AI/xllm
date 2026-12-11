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

#pragma once

#include <torch/torch.h>

#include "core/kv_cache/storage/kv_cache.h"
#include "core/layers/common/attention_metadata.h"
#include "framework/model/model_params.h"

namespace xllm {

class ProcessGroup;

namespace layer {

class AttentionImpl : public torch::nn::Module {
 public:
  AttentionImpl() = default;

  AttentionImpl(int64_t num_heads,
                int64_t num_kv_heads,
                bool enable_fia_decode = false,
                ProcessGroup* dcp_group = nullptr);

  torch::Tensor forward(const AttentionMetadata& attn_metadata,
                        torch::Tensor& query,
                        torch::Tensor& key,
                        torch::Tensor& value,
                        KVCache& kv_cache);

 private:
  torch::Tensor prefill_forward(const torch::Tensor& query,
                                const torch::Tensor& key,
                                const torch::Tensor& value,
                                const torch::Tensor& k_cache,
                                const torch::Tensor& v_cache,
                                const AttentionMetadata& attn_metadata,
                                const torch::Tensor* paged_block_table);

  torch::Tensor decoder_forward(const torch::Tensor& query,
                                const torch::Tensor& k_cache,
                                const torch::Tensor& v_cache,
                                const AttentionMetadata& attn_metadata,
                                const torch::Tensor* physical_block_table);

  int64_t num_heads_;
  int64_t num_kv_heads_;
  bool enable_fia_decode_;
  ProcessGroup* dcp_group_;
};
TORCH_MODULE(Attention);

}  // namespace layer
}  // namespace xllm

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

#include <torch/types.h>

#include <optional>
#include <tuple>

#include "core/kv_cache/storage/kv_cache.h"
#include "layers/common/attention_metadata.h"
#include "layers/dcu/base_attention_impl.h"

namespace xllm {
namespace layer {

// FlashAttentionImpl uses the mha_fwd_kvcache_bshd HIP kernel from
// libflash_attention to compute paged attention directly from KV cache,
// with zero intermediate tensor copies.
class FlashAttentionImpl final : public BaseAttentionImpl {
 public:
  FlashAttentionImpl(int64_t num_heads,
                     int64_t head_size,
                     float scale,
                     int64_t num_kv_heads,
                     int64_t sliding_window);

  std::tuple<torch::Tensor, std::optional<torch::Tensor>> forward(
      const AttentionMetadata& attn_metadata,
      torch::Tensor& query,
      torch::Tensor& key,
      torch::Tensor& value,
      torch::Tensor& output,
      KVCache& kv_cache) override;

 private:
  void paged_forward(const AttentionMetadata& attn_metadata,
                     torch::Tensor& query,
                     torch::Tensor& output,
                     const torch::Tensor& k_cache,
                     const torch::Tensor& v_cache);
};

}  // namespace layer
}  // namespace xllm

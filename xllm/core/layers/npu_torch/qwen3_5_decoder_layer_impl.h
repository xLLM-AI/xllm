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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "core/framework/model/model_params.h"
#include "core/framework/model_context/model_context.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "core/layers/common/dense_mlp.h"
#include "core/layers/common/qwen3_next_rms_norm.h"
#include "core/layers/npu_torch/fused_moe.h"
#include "core/layers/npu_torch/qwen3_5_attention.h"
#include "core/layers/npu_torch/qwen3_5_gated_delta_net.h"

namespace xllm {
namespace layer {

class Qwen3_5DecoderLayerImpl final : public torch::nn::Module {
 public:
  explicit Qwen3_5DecoderLayerImpl(const ModelContext& context,
                                   int32_t layer_id);

  void load_state_dict(const StateDict& state_dict);

  void verify_loaded_weights(const std::string& prefix) const;

  torch::Tensor forward(torch::Tensor& x,
                        std::optional<torch::Tensor>& residual,
                        torch::Tensor& positions,
                        const AttentionMetadata& attn_metadata,
                        KVCache& kv_cache,
                        const ModelParams& input_params,
                        const torch::Tensor& mrope_cos_sin = {});

  torch::Tensor build_mrope_cos_sin(const torch::Tensor& positions) const;

 private:
  Qwen3_5Attention attention_{nullptr};
  Qwen3_5GatedDeltaNet linear_attention_{nullptr};

  DenseMLP mlp_{nullptr};
  FusedMoE moe_mlp_{nullptr};

  Qwen3NextRMSNorm input_norm_{nullptr};
  Qwen3NextRMSNorm post_norm_{nullptr};
};
TORCH_MODULE(Qwen3_5DecoderLayer);

using Qwen3HybridDecoderLayerModulePtr =
    std::shared_ptr<Qwen3_5DecoderLayerImpl>;

}  // namespace layer
}  // namespace xllm

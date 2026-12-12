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
#include <string>
#include <tuple>

#include "core/framework/state_dict/utils.h"
#include "core/layers/common/attention_metadata.h"

namespace xllm {
namespace layer {

class CompressorImpl : public torch::nn::Module {
 public:
  CompressorImpl(int64_t compress_ratio,
                 int64_t head_dim,
                 int64_t rope_head_dim,
                 double norm_eps,
                 const torch::TensorOptions& options);

  torch::Tensor forward(const DSAMetadata& attn_metadata,
                        torch::Tensor hidden_states,
                        std::tuple<torch::Tensor, torch::Tensor>& kv_states,
                        std::tuple<torch::Tensor, torch::Tensor>& block_tables,
                        const torch::Tensor& compressed_sin,
                        const torch::Tensor& compressed_cos,
                        torch::Tensor actual_seq_lengths_query);

  void load_state_dict(const StateDict& state_dict);
  void verify_loaded_weights() const;

 private:
  torch::Tensor cmp_wkv_;
  torch::Tensor cmp_wgate_;
  torch::Tensor cmp_norm_;
  torch::Tensor cmp_ape_;
  std::string last_load_prefix_;
  int64_t rope_head_dim_;
  int64_t head_dim_;
  int64_t compress_ratio_;
  double eps_;
  torch::TensorOptions options_;
};
TORCH_MODULE(Compressor);

}  // namespace layer
}  // namespace xllm

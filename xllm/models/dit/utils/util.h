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
#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace xllm::dit {

// Same as the seed-based overload, but draws from a caller-owned generator so
// consecutive calls stay deterministic as a sequence rather than per call.
inline torch::Tensor randn_tensor(
    const std::vector<int64_t>& shape,
    torch::Generator& generator,
    const torch::TensorOptions& options,
    torch::ScalarType target_type = torch::kFloat32) {
  if (shape.empty()) {
    LOG(FATAL) << "Shape must not be empty.";
  }
  return torch::randn(
             shape, generator, options.device(torch::kCPU).dtype(target_type))
      .to(options.device());
}

inline torch::Tensor randn_tensor(
    const std::vector<int64_t>& shape,
    int64_t seed,
    torch::TensorOptions& options,
    torch::ScalarType target_type = torch::kBFloat16) {
  torch::Generator generator =
      torch::make_generator<torch::CPUGeneratorImpl>().clone();
  generator.set_current_seed(seed);
  return randn_tensor(shape, generator, options, target_type);
}

// Product of a VAE downsample-factor list (e.g. temporal_downsample_factors).
inline int64_t product_checked(const std::vector<int64_t>& factors) {
  int64_t product = 1;
  for (int64_t factor : factors) {
    CHECK_GT(factor, 0);
    CHECK_LE(product, std::numeric_limits<int64_t>::max() / factor)
        << "factor product overflows int64_t";
    product *= factor;
  }
  return product;
}

// Slices the TP rank-local shard out of a fused SwiGLU projection weight.
//
// Checkpoints store the fused gate/up projection as two stacked halves, so a
// naive chunk(tp_size) over the fused rows hands each rank a slice that mixes
// rows from the two halves. Instead, split the halves first, take the rank-th
// chunk of each half, and stack them back in the original order so each rank
// keeps matching gate/up pairs.
inline torch::Tensor shard_swiglu_weight(const torch::Tensor& weight,
                                         int64_t tp_size,
                                         int64_t tp_rank) {
  CHECK_EQ(weight.size(0) % (2 * tp_size), 0)
      << "SwiGLU dimension must be divisible by TP size";
  const int64_t ffn_dim = weight.size(0) / 2;
  const torch::Tensor& first = weight.slice(0, 0, ffn_dim);
  const torch::Tensor& second = weight.slice(0, ffn_dim);
  return torch::cat(
      {first.chunk(tp_size, 0)[tp_rank], second.chunk(tp_size, 0)[tp_rank]}, 0);
}

}  // namespace xllm::dit

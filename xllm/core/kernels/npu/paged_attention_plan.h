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

#include <acl/acl.h>
#include <torch/types.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/kernels/npu/paged_attention_tiling_layout.h"

namespace atb {
class Context;
class Operation;
}  // namespace atb

namespace xllm::kernel::npu {

class PagedAttentionPlanDescriptor {
 public:
  uint64_t workspace_size_ = 0;
  std::vector<uint32_t> normalized_tiling_;

  bool operator==(const PagedAttentionPlanDescriptor&) const = default;
};

class PagedAttentionTiling {
 public:
  explicit PagedAttentionTiling(torch::Tensor data) : data_(std::move(data)) {}
  void update(const torch::Tensor& kv_seq_lens, int32_t max_kv_seq_len);

 private:
  friend class PagedAttentionPlan;

  torch::Tensor data_;
  std::optional<PagedAttentionTilingLayout> layout_;
};

class PagedAttentionPlan {
 public:
  PagedAttentionPlan(int32_t num_heads,
                     aclDataType query_dtype,
                     const torch::Device& device);
  ~PagedAttentionPlan();

  PagedAttentionPlan(const PagedAttentionPlan&) = delete;
  PagedAttentionPlan& operator=(const PagedAttentionPlan&) = delete;

  std::optional<PagedAttentionPlanDescriptor> setup(
      const torch::Tensor& key_cache,
      const torch::Tensor& value_cache,
      const torch::Tensor& block_table,
      const torch::Tensor& kv_seq_lens,
      const std::vector<int32_t>& host_kv_seq_lens,
      int64_t num_tokens,
      bool copy_to_device);

  const std::shared_ptr<PagedAttentionTiling>& tiling() const {
    return tiling_;
  }
  std::shared_ptr<PagedAttentionTiling> clone_replay_tiling() const;

  static torch::Tensor forward(const torch::Tensor& query,
                               const torch::Tensor& key_cache,
                               const torch::Tensor& value_cache,
                               const torch::Tensor& logical_block_table,
                               const torch::Tensor* physical_block_table,
                               const torch::Tensor& context_lens,
                               const PagedAttentionTiling* tiling);

 private:
  int32_t num_heads_;
  aclDataType query_dtype_;
  std::shared_ptr<PagedAttentionTiling> tiling_;
  atb::Context* context_ = nullptr;
  atb::Operation* single_ = nullptr;
  atb::Operation* grouped_ = nullptr;
  aclrtStream stream_ = nullptr;
};

}  // namespace xllm::kernel::npu

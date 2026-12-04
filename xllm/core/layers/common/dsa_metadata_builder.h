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

#include <vector>

namespace xllm {
class ModelParamsView;
struct DSACacheInfo;
struct DSAGroupInfo;

namespace layer {

struct AttentionMetadata;
struct DSAMetadata;

class DSAMetadataBuilder {
 public:
  static AttentionMetadata build(
      const ModelParamsView& params,
      const torch::Tensor& positions,
      const std::vector<std::vector<DSACacheInfo>>& caches_info,
      const std::vector<DSAGroupInfo>& group_infos);

 private:
  static void build_dsa_fields(
      const ModelParamsView& params,
      const torch::Tensor& positions,
      const std::vector<std::vector<DSACacheInfo>>& caches_info,
      const std::vector<DSAGroupInfo>& group_infos,
      DSAMetadata& dsa_metadata);

  static void process_token_group(const torch::Tensor& raw_bt,
                                  int32_t ratio,
                                  int32_t block_size,
                                  const std::vector<int32_t>& ctx_lens,
                                  const std::vector<int32_t>& q_lens,
                                  int64_t graph_slot_capacity,
                                  int32_t block_table_capacity_cols,
                                  torch::Tensor& out_bt,
                                  torch::Tensor& out_slots);

  static void process_swa_group(const torch::Tensor& raw_bt,
                                int32_t block_size,
                                const std::vector<int32_t>& ctx_lens,
                                const std::vector<int32_t>& q_lens,
                                const std::vector<int32_t>& new_cache_slots,
                                int64_t graph_slot_capacity,
                                int32_t block_table_capacity_cols,
                                torch::Tensor& out_bt,
                                torch::Tensor& out_slots);
};

}  // namespace layer
}  // namespace xllm

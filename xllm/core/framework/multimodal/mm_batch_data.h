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

#include <absl/functional/function_ref.h>
#include <torch/types.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "core/framework/multimodal/mm_data.h"
#include "core/framework/multimodal/mm_type.h"

namespace xllm {

using MultimodalEmbeddings =
    std::pair<torch::Tensor, std::vector<torch::Tensor>>;

class MMBatchData {
 public:
  using TensorGroups = std::unordered_map<MMKey, std::vector<torch::Tensor>>;

  MMBatchData() = default;
  MMBatchData(std::vector<MMData> data);

  bool valid() const { return type_ != MMType::NONE; }

  uint32_t type() const { return type_; }
  const MMDict& data() const;
  using VisualEncoder = absl::FunctionRef<
      torch::Tensor(MMType::Value, const torch::Tensor&, const torch::Tensor&)>;
  MMDict encode_visual_inputs(VisualEncoder encode,
                              bool include_video = true,
                              bool include_image = true) const;

  MultimodalEmbeddings merge_visual_embeddings(
      torch::Tensor inputs_embeds,
      size_t num_deep_stacks = 0) const;

  void to(const torch::Device& device);
  MMBatchData copy_to(const torch::Device& device) const;

  void batch(std::vector<MMData> mm_datas);

  std::optional<torch::Tensor> get(const MMKey& key) const;

  void replace(MMDict data);
  void replace_tensors(TensorGroups tensors);
  const std::vector<MMData>& mm_data_vec() const { return mm_datas_; }

  bool foreach (MMDataItem::IVisitor& v) {
    for (auto& data : mm_datas_) {
      if (!data.foreach (v)) return false;
    }
    return true;
  }

 private:
  class TensorAggregation;

  uint32_t type_ = MMType::NONE;
  MMDict data_;
  std::shared_ptr<TensorAggregation> aggregation_;
  std::vector<MMData> mm_datas_;
};

}  // namespace xllm

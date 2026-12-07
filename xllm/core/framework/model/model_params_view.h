/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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
#include <memory>
#include <type_traits>
#include <utility>
#include <variant>

#include "core/framework/model/llm_model_params.h"
#include "core/framework/model/vlm_model_params.h"
namespace xllm {
class ModelParamsView final {
 private:
  std::shared_ptr<void> snapshot_owner_;
  std::variant<LlmModelParams*, VlmModelParams*> native_owner_;

 public:
  template <typename Owner>
    requires(std::is_same_v<Owner, LlmModelParams> ||
             std::is_same_v<Owner, VlmModelParams>)
  explicit ModelParamsView(Owner& owner)
      : native_owner_(&owner),
        meta(owner.meta),
        attention(owner.attention),
        embedding(owner.embedding),
        parallel(owner.parallel),
        expert(owner.expert),
        graph(owner.graph),
        linear_state_validity_mask(owner.linear_state_validity_mask),
        multi_block_tables(owner.multi_block_tables),
        prefill_without_cache(owner.prefill_without_cache),
        num_accepted_tokens(owner.num_accepted_tokens),
        mtp_topk_state(owner.mtp_topk_state),
        num_accepted_tokens_host(owner.num_accepted_tokens_host),
        attn_metadata(owner.attn_metadata),
        enable_graph(owner.enable_graph) {}
  ModelParamsView(const ModelParamsView&) = default;
  ModelParamsView(ModelParamsView&&) = default;
  ModelParamsView& operator=(const ModelParamsView&) = delete;
  ModelParamsView& operator=(ModelParamsView&&) = delete;
  ModelParamsView clone() const;
  ModelParamsView to(const torch::Device& device) const;
  bool has_multimodal() const {
    return std::holds_alternative<VlmModelParams*>(native_owner_);
  }
  VlmVisionInput& multimodal() const {
    const auto* owner = std::get_if<VlmModelParams*>(&native_owner_);
    CHECK(owner != nullptr) << "vision input requires VLM parameters";
    return (*owner)->multimodal;
  }
  bool record_layer(uint32_t layer_idx, const torch::Device& device) const {
#if defined(USE_NPU)
    if (parallel.layer_synchronizer) {
      return parallel.layer_synchronizer->record_event(layer_idx,
                                                       device.index());
    }
#elif defined(USE_MLU) || defined(USE_DCU)
    if (parallel.layer_synchronizer != nullptr) {
      return parallel.layer_synchronizer->record_current(layer_idx,
                                                         device.index());
    }
#else
    (void)layer_idx;
    (void)device;
#endif
    return true;
  }

  BatchInputMeta& meta;
  AttentionInputView attention;
  EmbeddingInput& embedding;
  ParallelInput& parallel;
  ExpertInput& expert;
  GraphInput& graph;
  std::vector<int64_t>& linear_state_validity_mask;
  std::vector<torch::Tensor>& multi_block_tables;
  bool& prefill_without_cache;
  torch::Tensor& num_accepted_tokens;
  MtpTopkStatePtr& mtp_topk_state;
  std::vector<int64_t>& num_accepted_tokens_host;
  std::shared_ptr<layer::AttentionMetadata>& attn_metadata;
  bool& enable_graph;

 private:
  template <typename Owner>
  static ModelParamsView own(Owner params) {
    auto owner = std::make_shared<Owner>(std::move(params));
    ModelParamsView view(*owner);
    view.snapshot_owner_ = std::move(owner);
    return view;
  }
};

inline ModelParamsView ModelParamsView::to(const torch::Device& device) const {
  return std::visit(
      [&device](const auto* owner) { return own(owner->to(device)); },
      native_owner_);
}

inline ModelParamsView ModelParamsView::clone() const {
  return std::visit([](const auto* owner) { return own(owner->clone()); },
                    native_owner_);
}
}  // namespace xllm

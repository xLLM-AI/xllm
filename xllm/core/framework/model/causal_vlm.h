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

#include <type_traits>
#include <utility>

#include "core/framework/model/causal_lm.h"
#include "core/framework/multimodal/mm_data_item.h"

namespace xllm {

class CausalVLM : public torch::nn::Module, public Model {
 public:
  ~CausalVLM() override = default;

  virtual CausalLM& language_model() = 0;

  torch::Tensor pooler(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes) override {
    return language_model().pooler(hidden_states, seleted_idxes);
  }

  virtual MMDict encode(const ModelParams& parameters) = 0;

  virtual torch::Tensor get_input_embeddings(const torch::Tensor& input_ids,
                                             ModelParams& input_params) = 0;
};

template <typename ModelType>
class CausalVLMImpl : public ModelImpl<ModelType, CausalVLM> {
  using Base = ModelImpl<ModelType, CausalVLM>;
  using LanguageModel =
      std::decay_t<decltype(std::declval<ModelType>()->language_model())>;

 public:
  CausalVLMImpl(ModelType model, const torch::TensorOptions& options)
      : Base(std::move(model), options),
        language_model_(this->model_->language_model(), options) {}

  CausalLM& language_model() override { return language_model_; }

  MMDict encode(const ModelParams& parameters) override {
    return this->model_->get_multimodal_embeddings(parameters);
  }

  torch::Tensor get_input_embeddings(const torch::Tensor& input_ids,
                                     ModelParams& input_params) override {
    return this->model_->get_input_embeddings(input_ids, input_params);
  }

 private:
  CausalLMImpl<LanguageModel> language_model_;
};

}  // namespace xllm

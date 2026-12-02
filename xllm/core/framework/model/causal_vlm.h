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

#include <c10/core/Device.h>
#include <torch/types.h>

#include <vector>

#include "causal_lm.h"
#include "core/framework/quantization/quant_args.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "model_args.h"
#include "model_params_view.h"

namespace xllm {

class CausalVLM : public CausalLM {
 public:
  ~CausalVLM() override = default;
  virtual MMDict encode(const ModelParamsView& parameters) = 0;
  virtual torch::Tensor get_input_embeddings(
      const torch::Tensor& input_ids,
      const ModelParamsView& input_params) = 0;
};

template <typename ModelType>
class CausalVLMImpl : public CausalVLM {
 public:
  CausalVLMImpl(ModelType model, const torch::TensorOptions& options)
      : model_(std::move(model)), options_(options) {}

  MMDict encode(const ModelParamsView& parameters) override {
    return model_->get_multimodal_embeddings(parameters);
  }

  torch::Tensor get_input_embeddings(
      const torch::Tensor& input_ids,
      const ModelParamsView& input_params) override {
    return model_->get_input_embeddings(input_ids, input_params);
  }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelParamsView& parameters) override {
    return model_->forward(tokens, positions, kv_caches, parameters);
  }

  bool is_hybrid_linear_attention() override {
    if constexpr (detail::has_is_hybrid_linear_attention<ModelType>::value) {
      return model_->is_hybrid_linear_attention();
    } else {
      return CausalLM::is_hybrid_linear_attention();
    }
  }

  bool supports_mla_graph_kv_bucketing() const override {
    if constexpr (detail::has_supports_mla_graph_kv_bucketing<
                      ModelType>::value) {
      return model_->supports_mla_graph_kv_bucketing();
    }
    return CausalLM::supports_mla_graph_kv_bucketing();
  }

  torch::Tensor pooler(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes) override {
    if constexpr (detail::has_pooler<ModelType>::value) {
      return model_->pooler(hidden_states, seleted_idxes);
    } else {
      return CausalLM::pooler(hidden_states, seleted_idxes);
    }
  }

  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes) override {
    return model_->logits(hidden_states, seleted_idxes);
  }

  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes,
                       torch::Tensor& out_hidden) override {
    if constexpr (detail::has_logits_with_hidden<ModelType>::value) {
      return model_->logits(hidden_states, seleted_idxes, out_hidden);
    } else {
      return CausalLM::logits(hidden_states, seleted_idxes, out_hidden);
    }
  }

  void load_model(std::unique_ptr<ModelLoader> loader) override {
    model_->load_model(std::move(loader));
  }

  bool supports_eplb() const override {
    if constexpr (requires { model_->supports_eplb(); }) {
      return model_->supports_eplb();
    }
    return false;
  }

  void prepare_expert_weight(int32_t layer_id,
                             const std::vector<int32_t>& expert_ids) override {
    if constexpr (requires {
                    model_->prepare_expert_weight(layer_id, expert_ids);
                  }) {
      model_->prepare_expert_weight(layer_id, expert_ids);
    } else {
      LOG(FATAL) << "Model does not support EPLB expert weight preparation.";
    }
  }

  void start_expert_weight_transfer(int32_t layer_id) override {
    if constexpr (detail::has_start_expert_weight_transfer<ModelType>::value) {
      model_->start_expert_weight_transfer(layer_id);
    }
  }

  void update_expert_weight(int32_t layer_id) override {
    if constexpr (requires { model_->update_expert_weight(layer_id); }) {
      model_->update_expert_weight(layer_id);
    } else {
      LOG(FATAL) << "Model does not support EPLB expert weight activation.";
    }
  }

  bool last_prepare_expert_weight_ok(int32_t layer_id) const override {
    if constexpr (detail::has_last_prepare_expert_weight_ok<ModelType>::value) {
      return model_->last_prepare_expert_weight_ok(layer_id);
    }
    return CausalLM::last_prepare_expert_weight_ok(layer_id);
  }

  layer::LmHead get_lm_head() override {
    if constexpr (detail::has_get_lm_head<ModelType>::value) {
      return model_->get_lm_head();
    } else {
      return CausalLM::get_lm_head();
    }
  }

  layer::WordEmbedding get_word_embedding() override {
    if constexpr (detail::has_get_word_embedding<ModelType>::value) {
      return model_->get_word_embedding();
    } else {
      return CausalLM::get_word_embedding();
    }
  }

  torch::Device device() const override { return options_.device(); }

  const torch::TensorOptions& options() const override { return options_; }

 private:
  ModelType model_;
  torch::TensorOptions options_;
};

}  // namespace xllm

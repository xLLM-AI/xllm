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
// clang-format off
#if defined(USE_NPU)
#include "graph/types.h"
#endif
#include "core/framework/model/model.h"
// clang-format on
#include <c10/core/Device.h>
#include <torch/torch.h>

#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/macros.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_output.h"
#include "core/framework/model/model_params.h"
#include "core/framework/model/model_weight_loader.h"
#include "core/framework/model_loader/model_loader.h"
#include "core/framework/multimodal/mm_data_item.h"
#include "core/framework/quantization/quant_args.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "core/layers/common/lm_head.h"
#include "core/layers/common/word_embedding.h"

namespace xllm {

namespace layer {
class AttentionMetadata;
}

struct ModelGraphMetadataState {
  virtual ~ModelGraphMetadataState() = default;
};

class CausalLM : public torch::nn::Module, public Model {
 public:
  ~CausalLM() override = default;

  // An empty key keeps the runtime's default executor selection.
  virtual CausalLM& language_model() { return *this; }

  virtual std::string executor_type() const { return {}; }

  // Native multimodal execution prepares embeddings before decoder forward.
  virtual MMDict encode(const ModelParams& /*parameters*/) {
    NOT_IMPLEMENTED();
    return {};
  }

  virtual torch::Tensor get_input_embeddings(const torch::Tensor& /*input_ids*/,
                                             ModelParams& /*parameters*/) {
    NOT_IMPLEMENTED();
    return {};
  }

  // tokens: [num_tokens]
  // positions: [num_tokens]
  // returns: [num_tokens, hidden_size]
  virtual ModelOutput forward(const torch::Tensor& tokens,
                              const torch::Tensor& positions,
                              std::vector<KVCache>& kv_caches,
                              const ModelParams& parameters) = 0;

  virtual bool requires_graph_forward_metadata() { return false; }

  virtual bool is_hybrid_linear_attention() { return false; }

  virtual bool supports_mla_graph_kv_bucketing() const { return false; }

  virtual std::unique_ptr<ModelGraphMetadataState>
  create_graph_forward_metadata_state() {
    return nullptr;
  }

  virtual void prepare_graph_forward_metadata(ModelGraphMetadataState*,
                                              const torch::Tensor&,
                                              ModelParams&) {}

  // hidden_states: [num_tokens, hidden_size]
  // seleted_idxes: [num_tokens]
  // returns: [num_seqs, hidden_size]
  virtual torch::Tensor pooler(const torch::Tensor& hidden_states,
                               const torch::Tensor& seleted_idxes) {
    if (seleted_idxes.defined()) {
      return hidden_states.index_select(/*dim=*/0, seleted_idxes);
    }
    return hidden_states;
  }

  virtual torch::Tensor logits_processor(const torch::Tensor& hidden_states) {
    return lm_head_(hidden_states);
  }

  virtual torch::nn::Module& model();

  virtual torch::Tensor get_token_embeddings(const torch::Tensor&) {
    return {};
  }

  layer::LmHead get_lm_head() const { return lm_head_; }

  const torch::Tensor& d2t() const { return d2t_; }

  virtual bool has_own_lm_head() const { return false; }

  virtual void rotate_context_projection(CausalLM&) {}
  virtual void share_lm_head(CausalLM&) {}
  virtual layer::WordEmbedding word_embedding() { return nullptr; }
  virtual void share_embed_tokens(CausalLM&) {}

  void share_target_embed_and_head(CausalLM& target) {
    share_lm_head(target.language_model());
    share_embed_tokens(target.language_model());
  }

  virtual bool supports_eplb() const { return false; }

  virtual void prepare_expert_weight(
      int32_t layer_id,
      const std::vector<int32_t>& expert_ids) = 0;

  virtual void start_expert_weight_transfer(int32_t /*layer_id*/) {}

  virtual void update_expert_weight(int32_t layer_id) = 0;

  // Returns whether the last prepare_expert_weight() call for the given layer
  // succeeded. Default is true so models that do not fail-report keep the old
  // behavior; DSV4 (npu_torch) overrides this to expose real prepare status
  // so EplbExecutor does not report a failed preparation as complete.
  virtual bool last_prepare_expert_weight_ok(int32_t /*layer_id*/) const {
    return true;
  }

 protected:
  layer::LmHead lm_head_{nullptr};
  torch::Tensor d2t_;
};

template <typename ModelType>
class CausalLMImpl final : public CausalLM {
 public:
  static constexpr bool kIsMultimodal = false;

  explicit CausalLMImpl(const ModelContext& context, bool defer_lm_head = false)
      : CausalLMImpl(ModelType(context), context, defer_lm_head) {
    model_->eval();
  }

  CausalLMImpl(ModelType model,
               const ModelContext& context,
               bool defer_lm_head = false)
      : model_(std::move(model)), options_(context.get_tensor_options()) {
    const auto& args = context.get_model_args();
    if (!args.embedding_mode() && !args.encoder_embedding_mode()) {
      if (defer_lm_head) {
        lm_head_context_ = std::make_unique<ModelContext>(context);
      } else {
        lm_head_ = layer::LmHead(context);
        lm_head_->eval();
      }
    }
  }

  torch::nn::Module& model() override { return model_->model(); }

  torch::Tensor get_token_embeddings(const torch::Tensor& tokens) override {
    return model_->get_input_embeddings(tokens);
  }

  bool supports_tensor_weight_storage() const override {
    return !requires(std::unique_ptr<ModelLoader> loader) {
      model_->lazy_load_model(std::move(loader));
    } && requires { model_->parameters(); };
  }

  std::vector<torch::Tensor> weight_parameters() override {
    if constexpr (requires { model_->parameters(); }) {
      auto weights = model_->parameters();
      if (!lm_head_.is_empty()) {
        auto head_weights = lm_head_->parameters();
        weights.insert(weights.end(), head_weights.begin(), head_weights.end());
      }
      return weights;
    }
    return {};
  }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelParams& parameters) override {
    return model_->forward(tokens, positions, kv_caches, parameters);
  }

  bool requires_graph_forward_metadata() override {
    if constexpr (requires { model_->requires_graph_forward_metadata(); }) {
      return model_->requires_graph_forward_metadata();
    }
    return CausalLM::requires_graph_forward_metadata();
  }

  bool is_hybrid_linear_attention() override {
    if constexpr (requires { model_->is_hybrid_linear_attention(); }) {
      return model_->is_hybrid_linear_attention();
    }
    return CausalLM::is_hybrid_linear_attention();
  }

  bool supports_mla_graph_kv_bucketing() const override {
    if constexpr (requires { model_->supports_mla_graph_kv_bucketing(); }) {
      return model_->supports_mla_graph_kv_bucketing();
    }
    return CausalLM::supports_mla_graph_kv_bucketing();
  }

  std::unique_ptr<ModelGraphMetadataState> create_graph_forward_metadata_state()
      override {
    if constexpr (requires { model_->create_graph_forward_metadata_state(); }) {
      return model_->create_graph_forward_metadata_state();
    }
    return CausalLM::create_graph_forward_metadata_state();
  }

  void prepare_graph_forward_metadata(ModelGraphMetadataState* state,
                                      const torch::Tensor& positions,
                                      ModelParams& parameters) override {
    if constexpr (requires {
                    model_->prepare_graph_forward_metadata(
                        state, positions, parameters);
                  }) {
      model_->prepare_graph_forward_metadata(state, positions, parameters);
    }
  }

  torch::Tensor pooler(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes) override {
    return model_->pooler(hidden_states, seleted_idxes);
  }

  void load_model(std::unique_ptr<ModelLoader> loader) override {
    d2t_ =
        load_model_weights(*model_, *loader, lm_head_, lm_head_context_.get());
    lm_head_context_.reset();
    if (model_->tie_word_embeddings() && !lm_head_.is_empty()) {
      auto embedding = model_->model().get_word_embedding();
      if (embedding.is_empty() || !embedding->is_weight_loaded()) {
        return;
      }
      auto head_weight = lm_head_->weight();
      auto embedding_weight = embedding->weight();
      // Tensor-parallel head and embedding weights can use different shard
      // axes.
      if (head_weight.defined() && embedding_weight.defined() &&
          head_weight.sizes() == embedding_weight.sizes() &&
          head_weight.scalar_type() == embedding_weight.scalar_type()) {
        lm_head_->tie_weights(embedding_weight);
      }
    }
  }

  void lazy_load_model(std::unique_ptr<ModelLoader> loader) override {
    if constexpr (requires { model_->lazy_load_model(std::move(loader)); }) {
      model_->lazy_load_model(std::move(loader));
    } else {
      CausalLM::lazy_load_model(std::move(loader));
    }
  }

  void free_model_weights() override {
    if constexpr (requires { model_->free_model_weights(); }) {
      model_->free_model_weights();
    } else {
      CausalLM::free_model_weights();
    }
  }

  void reload_model_weights() override {
    if constexpr (requires { model_->reload_model_weights(); }) {
      model_->reload_model_weights();
    } else {
      CausalLM::reload_model_weights();
    }
  }

  void reload_model_weights_from_device() override {
    if constexpr (requires { model_->reload_model_weights_from_device(); }) {
      model_->reload_model_weights_from_device();
    } else {
      CausalLM::reload_model_weights_from_device();
    }
  }

  bool supports_eplb() const override {
    if constexpr (requires { model_->supports_eplb(); }) {
      return model_->supports_eplb();
    }
    return false;
  }

  void prepare_expert_weight(int32_t layer_id,
                             const std::vector<int32_t>& expert_ids) override {
    return model_->prepare_expert_weight(layer_id, expert_ids);
  }

  void start_expert_weight_transfer(int32_t layer_id) override {
    if constexpr (requires {
                    model_->start_expert_weight_transfer(layer_id);
                  }) {
      model_->start_expert_weight_transfer(layer_id);
    }
  }

  void update_expert_weight(int32_t layer_id) override {
    return model_->update_expert_weight(layer_id);
  }

  bool last_prepare_expert_weight_ok(int32_t layer_id) const override {
    if constexpr (requires {
                    model_->last_prepare_expert_weight_ok(layer_id);
                  }) {
      return model_->last_prepare_expert_weight_ok(layer_id);
    }
    return CausalLM::last_prepare_expert_weight_ok(layer_id);
  }

  bool has_own_lm_head() const override {
    return !lm_head_.is_empty() && lm_head_->is_weight_loaded();
  }

  void share_lm_head(CausalLM& target_model) override {
    if (lm_head_.is_empty() || !lm_head_->is_weight_loaded()) {
      auto head = target_model.get_lm_head();
      CHECK(!head.is_empty() && head->is_weight_loaded())
          << "Target model has no loaded native LM head";
      lm_head_ = std::move(head);
    }
  }

  layer::WordEmbedding word_embedding() override {
    return model_->model().get_word_embedding();
  }

  void share_embed_tokens(CausalLM& target_model) override {
    auto& decoder = model_->model();
    auto own = decoder.get_word_embedding();
    if (own.is_empty() || !own->is_weight_loaded()) {
      auto embedding = target_model.word_embedding();
      CHECK(!embedding.is_empty() && embedding->is_weight_loaded())
          << "Target model has no loaded native word embedding";
      decoder.set_word_embedding(embedding);
    }
  }

  torch::Device device() const override { return options_.device(); }

  const torch::TensorOptions& options() const override { return options_; }

 private:
  ModelType model_;
  torch::TensorOptions options_;
  std::unique_ptr<ModelContext> lm_head_context_;
};

template <typename ModelType>
  requires requires(ModelType& model, const ModelParams& params) {
    model->get_multimodal_embeddings(params);
  }
class CausalLMImpl<ModelType> final : public CausalLM {
  using LanguageModel = std::remove_reference_t<
      decltype(std::declval<ModelType>()->language_model())>;

 public:
  static constexpr bool kIsMultimodal = true;

  explicit CausalLMImpl(const ModelContext& context)
      : model_(context), language_model_(model_->language_model(), context) {
    model_->eval();
  }

  CausalLM& language_model() override { return language_model_; }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelParams& params) override {
    return language_model().forward(tokens, positions, kv_caches, params);
  }
  void prepare_expert_weight(int32_t layer,
                             const std::vector<int32_t>& ids) override {
    language_model().prepare_expert_weight(layer, ids);
  }
  void update_expert_weight(int32_t layer) override {
    language_model().update_expert_weight(layer);
  }
  bool is_hybrid_linear_attention() override {
    return language_model().is_hybrid_linear_attention();
  }

  MMDict encode(const ModelParams& parameters) override {
    return model_->get_multimodal_embeddings(parameters);
  }

  torch::Tensor get_input_embeddings(const torch::Tensor& input_ids,
                                     ModelParams& input_params) override {
    return model_->get_input_embeddings(input_ids, input_params);
  }

  torch::Tensor pooler(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes) override {
    if constexpr (requires { model_->pooler(hidden_states, seleted_idxes); }) {
      return model_->pooler(hidden_states, seleted_idxes);
    }
    return language_model_.pooler(hidden_states, seleted_idxes);
  }

  void load_model(std::unique_ptr<ModelLoader> loader) override {
    auto lm_head = language_model_.get_lm_head();
    load_model_weights(*model_, *loader, lm_head);
  }

  torch::Device device() const override { return language_model_.device(); }

  const torch::TensorOptions& options() const override {
    return language_model_.options();
  }

 private:
  ModelType model_;
  CausalLMImpl<LanguageModel> language_model_;
};

}  // namespace xllm

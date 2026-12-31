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

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/model/model_output.h"
#include "core/framework/model/model_params.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/layers/common/lm_head.h"
#include "models/qwen2.h"

namespace xllm {

template <typename VisionTransformer>
class Qwen2VLForConditionalGenerationBase : public torch::nn::Module {
 public:
  explicit Qwen2VLForConditionalGenerationBase(const ModelContext& context)
      : merge_size_(context.get_model_args().mm_image_merge_size()),
        encoder_only_(context.get_model_args().encoder_embedding_mode()),
        options_(context.get_tensor_options()) {
    visual_ = register_module("visual", VisionTransformer(context));
    language_model_ =
        register_module("language_model", QWen2ForCausalLM(context));
  }

  MMDict get_multimodal_embeddings(const ModelParams& input_params) {
    const auto& data = input_params.multimodal->mm_data;
    MMDict embeddings;
    encode(
        data, "pixel_values", "image_grid_thw", "image|embedding", embeddings);
    return embeddings;
  }

  torch::Tensor get_input_embeddings(const torch::Tensor& input_ids,
                                     const ModelParams& input_params) {
    const auto& data = input_params.multimodal->mm_data;
    auto inputs = language_model_->get_input_embeddings(input_ids);
    auto merge = [&](const MMKey& embed_key, const MMKey& mask_key) {
      const auto embedding = data.get<torch::Tensor>(embed_key);
      const auto mask = data.get<torch::Tensor>(mask_key);
      if (embedding && mask) {
        inputs.index_put_({*mask}, *embedding);
      }
    };
    merge("image|embedding", "image|mask");
    merge("video|embedding", "video|mask");
    return inputs;
  }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelParams& input_params) {
    return language_model_->forward(tokens, positions, kv_caches, input_params);
  }

  torch::Tensor pooler(const torch::Tensor& hidden_states,
                       const torch::Tensor& selected_idxes) {
    auto h = hidden_states;
    if (selected_idxes.defined()) {
      h = h.index_select(/*dim=*/0, selected_idxes);
    }
    namespace F = torch::nn::functional;
    return F::normalize(h, F::NormalizeFuncOptions().p(2).dim(1));
  }

  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& selected_idxes) {
    return language_model_->logits(hidden_states, selected_idxes);
  }

  layer::LmHead get_lm_head() { return language_model_->get_lm_head(); }

  layer::WordEmbedding get_word_embedding() {
    return language_model_->get_word_embedding();
  }

 protected:
  void encode(const MMBatchData& data,
              const MMKey& pixels_key,
              const MMKey& grid_key,
              const MMKey& output_key,
              MMDict& embeddings) {
    const auto pixels = data.get<torch::Tensor>(pixels_key);
    const auto grid = data.get<torch::Tensor>(grid_key);
    if (!pixels || !pixels->defined() || !grid || !grid->defined()) {
      return;
    }

    auto features = visual_(pixels->to(options_), *grid);
    auto sizes = (grid->prod(/*dim=*/-1) / merge_size_ / merge_size_)
                     .cpu()
                     .contiguous()
                     .to(torch::kLong);
    const torch::IntArrayRef token_counts(sizes.const_data_ptr<int64_t>(),
                                          sizes.numel());
    embeddings[output_key] = features.split(token_counts, /*dim=*/0);
  }

  void load_weights(std::unique_ptr<ModelLoader> loader,
                    const std::vector<std::string>& visual_prefixes) {
    for (const auto& state_dict : loader->get_state_dicts()) {
      visual_->load_state_dict(
          state_dict->get_dict_with_prefix(visual_prefixes));
    }
    if (!encoder_only_) {
      language_model_->load_model(std::move(loader));
    }
  }

 private:
  int32_t merge_size_;
  bool encoder_only_;
  torch::TensorOptions options_;
  VisionTransformer visual_{nullptr};
  QWen2ForCausalLM language_model_{nullptr};
};

}  // namespace xllm

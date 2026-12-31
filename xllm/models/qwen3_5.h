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

#include "models/model_registry.h"
#include "models/qwen3_5_args.h"

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
#include "core/framework/multimodal/mposition.h"
#include "processors/multimodal_processor_pipeline.h"
#include "processors/qwen2_vl_image_processor.h"
#include "processors/qwen3_vl_prompt_processor.h"
#include "processors/qwen3_vl_video_processor.h"
#endif

#if defined(USE_MLU) || defined(USE_DCU)
#if defined(USE_MLU)
#include "core/kernels/mlu/mlu_ops_api.h"
#endif
#include "core/framework/model/model_output.h"
#include "core/framework/model/model_params.h"
#include "core/layers/common/attention_metadata_builder.h"
#include "core/layers/common/qwen3_next_rms_norm.h"
#include "core/layers/common/rotary_embedding_util.h"
#include "core/layers/qwen3_5_decoder_layer.h"
#include "models/llm_model_base.h"
#include "models/qwen3_vl_base.h"
#elif defined(USE_MUSA)
#include "core/layers/qwen3_5_decoder_layer.h"
#include "models/qwen3_hybrid_base.h"
#endif

namespace xllm {

#if defined(USE_MLU) || defined(USE_DCU)
class Qwen3_5ModelImpl final
    : public LlmModelImplBase<layer::Qwen3_5DecoderLayer> {
 public:
  Qwen3_5ModelImpl(const ModelContext& context)
      : LlmModelImplBase<layer::Qwen3_5DecoderLayer>(context.get_model_args()) {
    const auto& model_args = context.get_model_args();
    auto options = context.get_tensor_options();
    auto parallel_args = context.get_parallel_args();
    dp_size_ = parallel_args.dp_size();

    if (!mrope_section_.empty()) {
      int64_t rotary_dim = static_cast<int64_t>(
          model_args.head_dim() * model_args.partial_rotary_factor());
      cos_sin_ = layer::rotary::get_concat_rotary_embedding(
          rotary_dim,
          model_args.max_position_embeddings(),
          model_args.rope_theta(),
          options);
    }

    layers_.reserve(model_args.n_layers());
    rms_norm_ = register_module(
        "norm",
        layer::Qwen3NextRMSNorm(
            model_args.hidden_size(), model_args.rms_norm_eps(), options));
    embed_tokens_ =
        register_module("embed_tokens", layer::WordEmbedding(context));

    for (int32_t i = 0; i < model_args.n_layers(); i++) {
      auto layer = layer::Qwen3_5DecoderLayer(context, i);
      layers_.push_back(layer);
    }
  }

  void load_state_dict(const StateDict& state_dict) override {
    embed_tokens_->load_state_dict(
        state_dict.get_dict_with_prefix("embed_tokens."));

    // call each layer's load_state_dict function
    for (size_t i = 0; i < layers_.size(); i++) {
      layers_[i]->load_state_dict(
          state_dict.get_dict_with_prefix("layers." + std::to_string(i) + "."));
    }
    rms_norm_->load_state_dict(state_dict.get_dict_with_prefix("norm."));
  }

  std::pair<torch::Tensor, torch::Tensor> apply_mrope(
      const torch::Tensor positions) override {
    return layer::rotary::apply_mrope(cos_sin_, positions, mrope_section_);
  }

  ModelOutput forward(torch::Tensor tokens,
                      torch::Tensor positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelParams& input_params) override {
    std::optional<ModelParams> dp_input_params;
    if (dp_size_ > 1) {
      constexpr auto kIndexType = torch::kInt32;
      constexpr int32_t kEmpty = 0;
      constexpr int32_t kPadding = 1;
      if (tokens.numel() == kEmpty) {
        tokens = torch::ones({kPadding}, tokens.options().dtype(kIndexType));
        positions =
            torch::ones({kPadding}, positions.options().dtype(kIndexType));
      }
      const auto& counts = input_params.parallel.dp_global_token_nums;
      if (std::find(counts.begin(), counts.end(), kEmpty) != counts.end()) {
        dp_input_params.emplace(input_params.clone());
        auto& padded = dp_input_params->parallel.dp_global_token_nums;
        std::replace(padded.begin(), padded.end(), kEmpty, kPadding);
      }
    }
    const auto& params = dp_input_params ? *dp_input_params : input_params;

    torch::Tensor h = params.embedding.input_embedding.defined()
                          ? params.embedding.input_embedding
                          : embed_tokens_(tokens);

    // Prepared graph metadata preserves the captured bucket's history bounds.
    std::optional<layer::AttentionMetadata> derived_attn_metadata;
    if (!params.attn_metadata) {
      derived_attn_metadata.emplace(get_attention_metadata(params, h));
    }
    auto& attn_metadata =
        params.attn_metadata ? *params.attn_metadata : *derived_attn_metadata;
    std::tie(attn_metadata.mrope_cos, attn_metadata.mrope_sin) =
        apply_mrope(positions);

    std::optional<torch::Tensor> residual;
    for (size_t i = 0; i < layers_.size(); i++) {
      auto& layer = layers_[i];
      h = layer(h, residual, positions, attn_metadata, kv_caches[i], params);
    }
    if (residual.has_value()) {
      h = h + residual.value();
    }
    auto hidden_states = std::get<0>(rms_norm_(h));
    return ModelOutput(hidden_states);
  }

 private:
  int32_t dp_size_ = 1;
  layer::Qwen3NextRMSNorm rms_norm_{nullptr};
  layer::AttentionMetadata get_attention_metadata(const ModelParams& params,
                                                  const torch::Tensor& h) {
#if defined(USE_MLU)
    constexpr int64_t prefill_block_size =
        kernel::mlu::kCausalConv1dPrefillBlockSize;
#else
    constexpr int64_t prefill_block_size = 64;
#endif
    auto attn_metadata =
        layer::AttentionMetadataBuilder::build(params,
                                               /*enable_mla=*/false,
                                               /*attn_mask=*/{},
                                               h.device());
    if (attn_metadata.is_prefill() || attn_metadata.is_chunked_prefill()) {
      layer::AttentionMetadataBuilder::build_linear_prefill(attn_metadata,
                                                            prefill_block_size);
    }
    return attn_metadata;
  }
};
TORCH_MODULE(Qwen3_5Model);

class Qwen3_5ForCausalLMImpl : public LlmForCausalLMImplBase<Qwen3_5Model> {
 public:
  Qwen3_5ForCausalLMImpl(const ModelContext& context)
      : LlmForCausalLMImplBase<Qwen3_5Model>(context) {}

  torch::Tensor pooler(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes) {
    auto h = hidden_states;
    if (seleted_idxes.defined()) {
      h = h.index_select(/*dim=*/0, seleted_idxes);
    }
    namespace F = torch::nn::functional;
    return F::normalize(h, F::NormalizeFuncOptions().p(2).dim(1));
  }
};
TORCH_MODULE(Qwen3_5ForCausalLM);

using Qwen3_5ForConditionalGenerationImpl =
    Qwen3VLForConditionalGenerationBase<Qwen3_5ForCausalLM>;
TORCH_MODULE(Qwen3_5ForConditionalGeneration);

REGISTER_CAUSAL_MODEL(qwen3_5, Qwen3_5ForConditionalGeneration);
REGISTER_CAUSAL_MODEL(qwen3_5, Qwen3_5ForCausalLM);
REGISTER_CAUSAL_MODEL(qwen3_5_moe, Qwen3_5ForConditionalGeneration);
REGISTER_CAUSAL_MODEL(qwen3_5_moe, Qwen3_5ForCausalLM);
#elif defined(USE_MUSA)
class Qwen3_5ModelImpl final : public Qwen3HybridModelImplBase {
 public:
  explicit Qwen3_5ModelImpl(const ModelContext& context)
      : Qwen3HybridModelImplBase(context) {
    const int32_t n_layers = context.get_model_args().n_layers();
    for (int32_t layer_id = 0; layer_id < n_layers; ++layer_id) {
      add_decoder_layer(
          std::make_shared<layer::Qwen3_5DecoderLayerImpl>(context, layer_id));
    }
  }
};
TORCH_MODULE(Qwen3_5Model);

class Qwen3_5ForCausalLMImpl final : public Qwen3HybridForCausalLMImplBase {
 public:
  explicit Qwen3_5ForCausalLMImpl(const ModelContext& context)
      : Qwen3HybridForCausalLMImplBase(
            context,
            std::make_shared<Qwen3_5ModelImpl>(context)) {}

  void load_model(std::unique_ptr<ModelLoader> loader) {
    Qwen3HybridForCausalLMImplBase::load_model(
        std::move(loader), "model.language_model.", "lm_head.");
  }

  void load_model(std::unique_ptr<ModelLoader> loader,
                  std::string model_prefix) override {
    Qwen3HybridForCausalLMImplBase::load_model(
        std::move(loader), model_prefix, "lm_head.");
  }
};
TORCH_MODULE(Qwen3_5ForCausalLM);
#endif

#if defined(USE_MLU) || defined(USE_DCU) || defined(USE_MUSA)
REGISTER_CAUSAL_MODEL(qwen3_5_text, Qwen3_5ForCausalLM);
REGISTER_CAUSAL_MODEL(qwen3_5_moe_text, Qwen3_5ForCausalLM);
#endif

REGISTER_MODEL_ARGS(qwen3_5_text, [&] {
  qwen3_5_args::load_text(json, args, /*moe=*/false);
});
REGISTER_MODEL_ARGS(qwen3_5_moe_text,
                    [&] { qwen3_5_args::load_text(json, args, /*moe=*/true); });

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
using Qwen35MultimodalProcessor = MultimodalProcessor<Qwen3VLPromptProcessor,
                                                      Qwen2VLImageProcessor,
                                                      Qwen3VLVideoProcessor>;
REGISTER_MPOSITION_GENERATOR(qwen3_5, Qwen3VLMPositionGenerator);
REGISTER_MULTIMODAL_PROCESSOR(qwen3_5, Qwen35MultimodalProcessor);
REGISTER_MODEL_ARGS(qwen3_5, [&] {
  qwen3_5_args::load_decoder(json, args, /*moe=*/false);
  qwen3_5_args::load_vision(json, args);
});

REGISTER_MPOSITION_GENERATOR(qwen3_5_moe, Qwen3VLMPositionGenerator);
REGISTER_MULTIMODAL_PROCESSOR(qwen3_5_moe, Qwen35MultimodalProcessor);
REGISTER_MODEL_ARGS(qwen3_5_moe, [&] {
  qwen3_5_args::load_decoder(json, args, /*moe=*/true);
  qwen3_5_args::load_vision(json, args);
});
#endif

}  // namespace xllm

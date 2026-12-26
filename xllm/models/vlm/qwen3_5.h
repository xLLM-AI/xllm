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

#include <algorithm>
#include <optional>
#include <unordered_set>

#include "core/framework/model/model_output.h"
#include "core/framework/model/model_params.h"
#include "core/framework/multimodal/mposition.h"
#include "core/layers/common/attention_metadata_builder.h"
#include "core/layers/common/lm_head.h"
#include "core/layers/common/rotary_embedding_util.h"
#include "models/model_registry.h"
#include "models/vlm/qwen3_vl.h"
#include "models/vlm/qwen3_vl_base.h"
#include "processors/multimodal_processor_pipeline.h"
#include "processors/qwen2_vl_image_processor.h"
#include "processors/qwen3_vl_prompt_processor.h"
#include "processors/qwen3_vl_video_processor.h"

#if defined(USE_NPU)
#include "models/llm/qwen3_5.h"
#elif defined(USE_MLU) || defined(USE_DCU)
#if defined(USE_MLU)
#include "core/kernels/mlu/mlu_ops_api.h"
#endif
#include "core/layers/common/qwen3_next_rms_norm.h"
#include "core/layers/common/rms_norm.h"
#include "core/layers/qwen3_5_decoder_layer.h"
#include "models/llm/llm_model_base.h"
#endif

namespace xllm {
#if !defined(USE_NPU)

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

#endif  // !defined(USE_NPU)

using Qwen3_5_VisionTransformer = Qwen3_VisionTransformer;

using Qwen3_5ForConditionalGenerationImpl =
    Qwen3VLForConditionalGenerationBase<Qwen3_5_VisionTransformer,
                                        Qwen3_5ForCausalLM>;
TORCH_MODULE(Qwen3_5ForConditionalGeneration);

#define LOAD_QWEN3_5_COMMON_ARGS()                                             \
  LOAD_ARG_OR(model_type, "model_type", "qwen3_5");                            \
  LOAD_ARG_OR(dtype, "text_config.dtype", "bfloat16");                         \
  LOAD_ARG_OR(vocab_size, "text_config.vocab_size", 248320);                   \
  LOAD_ARG_OR(hidden_size, "text_config.hidden_size", 5120);                   \
  LOAD_ARG_OR(hidden_act, "text_config.hidden_act", "silu");                   \
  LOAD_ARG_OR(intermediate_size, "text_config.intermediate_size", 17408);      \
  LOAD_ARG_OR(n_layers, "text_config.num_hidden_layers", 64);                  \
  LOAD_ARG_OR(n_heads, "text_config.num_attention_heads", 24);                 \
  LOAD_ARG(n_kv_heads, "text_config.num_key_value_heads");                     \
  LOAD_ARG_OR(                                                                 \
      max_position_embeddings, "text_config.max_position_embeddings", 262144); \
  LOAD_ARG_OR(rms_norm_eps, "text_config.rms_norm_eps", 1e-6);                 \
  LOAD_ARG_OR(bos_token_id, "text_config.bos_token_id", 151643);               \
  LOAD_ARG_OR(eos_token_id, "text_config.eos_token_id", 248044);               \
  LOAD_ARG_OR(                                                                 \
      rope_theta, "text_config.rope_parameters.rope_theta", 10000000.0f);      \
  LOAD_ARG_OR(head_dim, "text_config.head_dim", 256);                          \
  LOAD_ARG_OR(tie_word_embeddings, "tie_word_embeddings", false);              \
  LOAD_ARG(layer_types, "text_config.layer_types");                            \
  LOAD_ARG_OR(                                                                 \
      linear_conv_kernel_dim, "text_config.linear_conv_kernel_dim", 4);        \
  LOAD_ARG_OR(linear_key_head_dim, "text_config.linear_key_head_dim", 128);    \
  LOAD_ARG_OR(                                                                 \
      linear_value_head_dim, "text_config.linear_value_head_dim", 128);        \
  LOAD_ARG_OR(linear_num_key_heads, "text_config.linear_num_key_heads", 16);   \
  LOAD_ARG_OR(linear_num_value_heads,                                          \
              "text_config.linear_num_value_heads",                            \
              static_cast<int32_t>(args->n_heads() * 2));                      \
  LOAD_ARG_OR(                                                                 \
      full_attention_interval, "text_config.full_attention_interval", 4);      \
  LOAD_ARG_OR(attn_output_gate, "text_config.attn_output_gate", true);         \
  LOAD_ARG_OR(                                                                 \
      num_nextn_predict_layers, "text_config.mtp_num_hidden_layers", 0);       \
  LOAD_ARG_OR(num_nextn_predict_layers,                                        \
              "text_config.num_nextn_predict_layers",                          \
              args->num_nextn_predict_layers());                               \
  LOAD_ARG_OR(attention_bias, "text_config.attention_bias", false);            \
  LOAD_ARG_OR(attention_dropout, "text_config.attention_dropout", 0.0f);       \
  LOAD_ARG_OR(initializer_range, "text_config.initializer_range", 0.02f);      \
  LOAD_ARG_OR(                                                                 \
      mlp_only_layers, "text_config.mlp_only_layers", std::vector<int32_t>()); \
  LOAD_ARG_OR(rope_scaling_mrope_section,                                      \
              "text_config.rope_parameters.mrope_section",                     \
              std::vector<int64_t>({11, 11, 10}));                             \
  LOAD_ARG_OR(rope_scaling_mrope_interleaved,                                  \
              "text_config.rope_parameters.mrope_interleaved",                 \
              true);                                                           \
  LOAD_ARG_OR(rope_scaling_rope_type,                                          \
              "text_config.rope_parameters.rope_type",                         \
              "default");                                                      \
  if (args->rope_scaling_rope_type() == "default") {                           \
    args->rope_scaling_rope_type() = "mrope";                                  \
  }                                                                            \
  LOAD_ARG_OR(partial_rotary_factor,                                           \
              "text_config.rope_parameters.partial_rotary_factor",             \
              0.25f);                                                          \
  LOAD_ARG_OR(mamba_ssm_dtype, "text_config.mamba_ssm_dtype", "float32")

#define LOAD_QWEN3_5_VISION_ARGS()                                             \
  LOAD_ARG_OR(image_token_id, "image_token_id", 248056);                       \
  LOAD_ARG_OR(video_token_id, "video_token_id", 248057);                       \
  LOAD_ARG_OR(vision_start_token_id, "vision_start_token_id", 248053);         \
  LOAD_ARG_OR(vision_end_token_id, "vision_end_token_id", 248054);             \
  LOAD_ARG_OR(mm_deepstack_visual_indexes,                                     \
              "vision_config.deepstack_visual_indexes",                        \
              std::vector<int64_t>());                                         \
  if (!args->mm_deepstack_visual_indexes().empty()) {                          \
    LOG(FATAL) << "qwen3_5 VLM does not support DeepStack visual indexes";     \
  }                                                                            \
  LOAD_ARG_OR(mm_num_hidden_layers, "vision_config.depth", 27);                \
  LOAD_ARG_OR(mm_hidden_act, "vision_config.hidden_act", "gelu_pytorch_tanh"); \
  LOAD_ARG_OR(mm_hidden_size, "vision_config.hidden_size", 1152);              \
  LOAD_ARG_OR(mm_num_channels, "vision_config.in_channels", 3);                \
  LOAD_ARG_OR(mm_initializer_range, "vision_config.initializer_range", 0.02f); \
  LOAD_ARG_OR(mm_intermediate_size, "vision_config.intermediate_size", 4304);  \
  LOAD_ARG_OR(mm_num_attention_heads, "vision_config.num_heads", 16);          \
  LOAD_ARG_OR(mm_num_position_embeddings,                                      \
              "vision_config.num_position_embeddings",                         \
              2304);                                                           \
  LOAD_ARG_OR(mm_projection_dim,                                               \
              "vision_config.out_hidden_size",                                 \
              args->hidden_size());                                            \
  LOAD_ARG_OR(mm_patch_size, "vision_config.patch_size", 16);                  \
  LOAD_ARG_OR(mm_spatial_merge_size, "vision_config.spatial_merge_size", 2);   \
  LOAD_ARG_OR(mm_temporal_patch_size, "vision_config.temporal_patch_size", 2); \
  LOAD_ARG_OR_FUNC(mm_head_dim, "head_dim", [&] {                              \
    return args->mm_hidden_size() / args->mm_num_attention_heads();            \
  })

// Multimodal entry points reuse the Qwen3.5 text decoder and retain its
// DCP attention contract.
#if defined(USE_NPU)
const bool kQwen35VlmDcpRegistered = []() {
  ModelRegistry::register_dcp_capability("qwen3_5");
  ModelRegistry::register_dcp_capability("qwen3_5_moe");
  return true;
}();
#endif

#define LOAD_QWEN3_5_MOE_ARGS()                                               \
  LOAD_ARG_OR(decoder_sparse_step, "text_config.decoder_sparse_step", 1);     \
  LOAD_ARG_OR(                                                                \
      moe_intermediate_size, "text_config.moe_intermediate_size", 512);       \
  LOAD_ARG_OR(num_experts, "text_config.num_experts", 512);                   \
  LOAD_ARG_OR(num_experts_per_tok, "text_config.num_experts_per_tok", 10);    \
  LOAD_ARG_OR(shared_expert_intermediate_size,                                \
              "text_config.shared_expert_intermediate_size",                  \
              512);                                                           \
  LOAD_ARG_OR(norm_topk_prob, "text_config.norm_topk_prob", true);            \
  LOAD_ARG_OR(                                                                \
      n_routed_experts, "text_config.n_routed_experts", args->num_experts()); \
  SET_ARG(n_shared_experts,                                                   \
          args->shared_expert_intermediate_size() > 0 ? 1 : 0);               \
  SET_ARG(scoring_func, "softmax");                                           \
  SET_ARG(topk_method, "");                                                   \
  SET_ARG(n_group, -1);                                                       \
  SET_ARG(topk_group, 0);                                                     \
  SET_ARG(routed_scaling_factor, 1.0f);

REGISTER_CAUSAL_VLM_MODEL(qwen3_5, Qwen3_5ForConditionalGeneration);
REGISTER_MPOSITION_GENERATOR(qwen3_5, Qwen3VLMPositionGenerator);
using Qwen35MultimodalProcessor = MultimodalProcessor<Qwen3VLPromptProcessor,
                                                      Qwen2VLImageProcessor,
                                                      Qwen3VLVideoProcessor>;
REGISTER_MULTIMODAL_PROCESSOR(qwen3_5, Qwen35MultimodalProcessor);
REGISTER_MODEL_ARGS(qwen3_5, [&] {
  LOAD_QWEN3_5_COMMON_ARGS();
  LOAD_QWEN3_5_VISION_ARGS();

  SET_ARG(num_experts, 0);
  SET_ARG(n_routed_experts, 0);
  SET_ARG(n_shared_experts, 0);

  SET_ARG(stop_token_ids,
          std::unordered_set<int32_t>({args->eos_token_id(), 248046}));
});

REGISTER_CAUSAL_VLM_MODEL(qwen3_5_moe, Qwen3_5ForConditionalGeneration);
REGISTER_MPOSITION_GENERATOR(qwen3_5_moe, Qwen3VLMPositionGenerator);
REGISTER_MULTIMODAL_PROCESSOR(qwen3_5_moe, Qwen35MultimodalProcessor);
REGISTER_MODEL_ARGS(qwen3_5_moe, [&] {
  LOAD_QWEN3_5_COMMON_ARGS();
  LOAD_QWEN3_5_VISION_ARGS();
  LOAD_QWEN3_5_MOE_ARGS();

  SET_ARG(stop_token_ids,
          std::unordered_set<int32_t>({args->eos_token_id(), 248046}));
});

// Text-only model registrations. On NPU these are handled by llm/qwen3_5.h.
#if !defined(USE_NPU)
// qwen3_5 without vision config (text-only serving).
// Model args are already registered by the VLM registration above.
REGISTER_CAUSAL_MODEL_WITH_VARNAME(qwen3_5_lm, qwen3_5, Qwen3_5ForCausalLM);
REGISTER_CAUSAL_MODEL_WITH_VARNAME(qwen3_5_moe_lm,
                                   qwen3_5_moe,
                                   Qwen3_5ForCausalLM);

REGISTER_CAUSAL_MODEL(qwen3_5_text, Qwen3_5ForCausalLM);
REGISTER_MODEL_ARGS(qwen3_5_text, [&] {
  LOAD_QWEN3_5_COMMON_ARGS();
  args->model_type(/*value=*/"qwen3_5_text");
  SET_ARG(num_experts, 0);
  SET_ARG(n_routed_experts, 0);
  SET_ARG(n_shared_experts, 0);
  SET_ARG(decoder_sparse_step, 1);
  SET_ARG(stop_token_ids,
          std::unordered_set<int32_t>({args->eos_token_id(), 248046}));
});

REGISTER_CAUSAL_MODEL(qwen3_5_moe_text, Qwen3_5ForCausalLM);
REGISTER_MODEL_ARGS(qwen3_5_moe_text, [&] {
  LOAD_QWEN3_5_COMMON_ARGS();
  args->model_type(/*value=*/"qwen3_5_moe_text");
  LOAD_QWEN3_5_MOE_ARGS();
  SET_ARG(stop_token_ids,
          std::unordered_set<int32_t>({args->eos_token_id(), 248046}));
});
#endif  // !defined(USE_NPU)

#if defined(USE_NPU)
REGISTER_MODEL_BACKEND(qwen4_moe, /*Backend=*/"vlm");
REGISTER_MPOSITION_GENERATOR(qwen4_moe, Qwen3VLMPositionGenerator);
REGISTER_MULTIMODAL_PROCESSOR(qwen4_moe, Qwen35MultimodalProcessor);
REGISTER_MODEL_ARGS(qwen4_moe, [&] {
  args->rope_scaling_mrope_section() =
      std::vector<int64_t>(/*init=*/{11, 11, 10});
  args->rope_scaling_mrope_interleaved() = true;
  load_qwen4_args(json, args, /*model_type=*/"qwen4_moe");
  LOAD_ARG_OR(
      rope_scaling_rope_type, "text_config.rope_parameters.rope_type", "mrope");
  if (args->rope_scaling_rope_type() == "default") {
    args->rope_scaling_rope_type() = "mrope";
  }
  LOAD_QWEN3_5_VISION_ARGS();
});
#endif

#undef LOAD_QWEN3_5_MOE_ARGS
#undef LOAD_QWEN3_5_VISION_ARGS
#undef LOAD_QWEN3_5_COMMON_ARGS

}  // namespace xllm

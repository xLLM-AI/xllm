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

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "models/model_registry.h"

namespace xllm::qwen3_5_args {

inline void set_expert_routing(ModelArgs* args) {
  SET_ARG(n_shared_experts,
          args->shared_expert_intermediate_size() > 0 ? 1 : 0);
  SET_ARG(scoring_func, "softmax");
  SET_ARG(topk_method, "");
  SET_ARG(n_group, -1);
  SET_ARG(topk_group, 0);
  SET_ARG(routed_scaling_factor, 1.0f);
}

// Full checkpoints keep decoder parameters under text_config.
inline void load_decoder(const JsonReader& json, ModelArgs* args, bool moe) {
  LOAD_ARG_OR(model_type, "model_type", "qwen3_5");
  LOAD_ARG_OR(dtype, "text_config.dtype", "bfloat16");
  LOAD_ARG_OR(vocab_size, "text_config.vocab_size", 248320);
  LOAD_ARG_OR(hidden_size, "text_config.hidden_size", 5120);
  LOAD_ARG_OR(hidden_act, "text_config.hidden_act", "silu");
  LOAD_ARG_OR(intermediate_size, "text_config.intermediate_size", 17408);
  LOAD_ARG_OR(n_layers, "text_config.num_hidden_layers", 64);
  LOAD_ARG_OR(n_heads, "text_config.num_attention_heads", 24);
  LOAD_ARG(n_kv_heads, "text_config.num_key_value_heads");
  LOAD_ARG_OR(
      max_position_embeddings, "text_config.max_position_embeddings", 262144);
  LOAD_ARG_OR(rms_norm_eps, "text_config.rms_norm_eps", 1e-6);
  LOAD_ARG_OR(bos_token_id, "text_config.bos_token_id", 151643);
  LOAD_ARG_OR(eos_token_id, "text_config.eos_token_id", 248044);
  LOAD_ARG_OR(
      rope_theta, "text_config.rope_parameters.rope_theta", 10000000.0f);
  LOAD_ARG_OR(head_dim, "text_config.head_dim", 256);
  LOAD_ARG_OR(tie_word_embeddings, "tie_word_embeddings", false);
  LOAD_ARG(layer_types, "text_config.layer_types");
  LOAD_ARG_OR(linear_conv_kernel_dim, "text_config.linear_conv_kernel_dim", 4);
  LOAD_ARG_OR(linear_key_head_dim, "text_config.linear_key_head_dim", 128);
  LOAD_ARG_OR(linear_value_head_dim, "text_config.linear_value_head_dim", 128);
  LOAD_ARG_OR(linear_num_key_heads, "text_config.linear_num_key_heads", 16);
  LOAD_ARG_OR(linear_num_value_heads,
              "text_config.linear_num_value_heads",
              static_cast<int32_t>(args->n_heads() * 2));
  LOAD_ARG_OR(
      full_attention_interval, "text_config.full_attention_interval", 4);
  LOAD_ARG_OR(attn_output_gate, "text_config.attn_output_gate", true);
  LOAD_ARG_OR(num_nextn_predict_layers, "text_config.mtp_num_hidden_layers", 0);
  LOAD_ARG_OR(num_nextn_predict_layers,
              "text_config.num_nextn_predict_layers",
              args->num_nextn_predict_layers());
  LOAD_ARG_OR(attention_bias, "text_config.attention_bias", false);
  LOAD_ARG_OR(attention_dropout, "text_config.attention_dropout", 0.0f);
  LOAD_ARG_OR(initializer_range, "text_config.initializer_range", 0.02f);
  LOAD_ARG_OR(
      mlp_only_layers, "text_config.mlp_only_layers", std::vector<int32_t>());
  LOAD_ARG_OR(rope_scaling_mrope_section,
              "text_config.rope_parameters.mrope_section",
              std::vector<int64_t>({11, 11, 10}));
  LOAD_ARG_OR(rope_scaling_mrope_interleaved,
              "text_config.rope_parameters.mrope_interleaved",
              true);
  LOAD_ARG_OR(rope_scaling_rope_type,
              "text_config.rope_parameters.rope_type",
              "default");
  if (args->rope_scaling_rope_type() == "default") {
    args->rope_scaling_rope_type() = "mrope";
  }
  LOAD_ARG_OR(partial_rotary_factor,
              "text_config.rope_parameters.partial_rotary_factor",
              0.25f);
  LOAD_ARG_OR(mamba_ssm_dtype, "text_config.mamba_ssm_dtype", "float32");
  SET_ARG(stop_token_ids,
          std::unordered_set<int32_t>({args->eos_token_id(), 248046}));
  if (!moe) {
    SET_ARG(num_experts, 0);
    SET_ARG(n_routed_experts, 0);
    SET_ARG(n_shared_experts, 0);
    return;
  }
  LOAD_ARG_OR(decoder_sparse_step, "text_config.decoder_sparse_step", 1);
  LOAD_ARG_OR(moe_intermediate_size, "text_config.moe_intermediate_size", 512);
  LOAD_ARG_OR(num_experts, "text_config.num_experts", 512);
  LOAD_ARG_OR(num_experts_per_tok, "text_config.num_experts_per_tok", 10);
  LOAD_ARG_OR(shared_expert_intermediate_size,
              "text_config.shared_expert_intermediate_size",
              512);
  LOAD_ARG_OR(norm_topk_prob, "text_config.norm_topk_prob", true);
  LOAD_ARG_OR(
      n_routed_experts, "text_config.n_routed_experts", args->num_experts());
  set_expert_routing(args);
}

inline void load_vision(const JsonReader& json, ModelArgs* args) {
  LOAD_ARG_OR(image_token_id, "image_token_id", 248056);
  LOAD_ARG_OR(video_token_id, "video_token_id", 248057);
  LOAD_ARG_OR(vision_start_token_id, "vision_start_token_id", 248053);
  LOAD_ARG_OR(vision_end_token_id, "vision_end_token_id", 248054);
  LOAD_ARG_OR(mm_deepstack_visual_indexes,
              "vision_config.deepstack_visual_indexes",
              std::vector<int64_t>());
  if (!args->mm_deepstack_visual_indexes().empty()) {
    LOG(FATAL) << "qwen3_5 VLM does not support DeepStack visual indexes";
  }
  LOAD_ARG_OR(mm_num_hidden_layers, "vision_config.depth", 27);
  LOAD_ARG_OR(mm_hidden_act, "vision_config.hidden_act", "gelu_pytorch_tanh");
  LOAD_ARG_OR(mm_hidden_size, "vision_config.hidden_size", 1152);
  LOAD_ARG_OR(mm_num_channels, "vision_config.in_channels", 3);
  LOAD_ARG_OR(mm_initializer_range, "vision_config.initializer_range", 0.02f);
  LOAD_ARG_OR(mm_intermediate_size, "vision_config.intermediate_size", 4304);
  LOAD_ARG_OR(mm_num_attention_heads, "vision_config.num_heads", 16);
  LOAD_ARG_OR(mm_num_position_embeddings,
              "vision_config.num_position_embeddings",
              2304);
  LOAD_ARG_OR(
      mm_projection_dim, "vision_config.out_hidden_size", args->hidden_size());
  LOAD_ARG_OR(mm_patch_size, "vision_config.patch_size", 16);
  LOAD_ARG_OR(mm_spatial_merge_size, "vision_config.spatial_merge_size", 2);
  LOAD_ARG_OR(mm_temporal_patch_size, "vision_config.temporal_patch_size", 2);
  LOAD_ARG_OR_FUNC(mm_head_dim, "head_dim", [&] {
    return args->mm_hidden_size() / args->mm_num_attention_heads();
  });
}

#if defined(USE_MLU) || defined(USE_DCU)
// These backends use the full checkpoint's decoder defaults in both modes.
inline void load_text(const JsonReader& json, ModelArgs* args, bool moe) {
  load_decoder(json, args, moe);
  SET_ARG(model_type, moe ? "qwen3_5_moe_text" : "qwen3_5_text");
  if (!moe) {
    SET_ARG(decoder_sparse_step, 1);
  }
}
#else
// Standalone text and MTP checkpoints also accept flat keys. Root values
// override nested values and rope_parameters takes priority over rope_scaling.
#define LOAD_ARG_TEXT_OR_ROOT(arg_name, json_key, default_value) \
  LOAD_ARG_OR(arg_name, "text_config." json_key, default_value); \
  LOAD_ARG(arg_name, json_key)

#define LOAD_QWEN3_5_ROPE_ARG(arg_name, default_value)          \
  LOAD_ARG_TEXT_OR_ROOT(arg_name, #arg_name, default_value);    \
  LOAD_ARG(arg_name, "text_config.rope_scaling." #arg_name);    \
  LOAD_ARG(arg_name, "rope_scaling." #arg_name);                \
  LOAD_ARG(arg_name, "text_config.rope_parameters." #arg_name); \
  LOAD_ARG(arg_name, "rope_parameters." #arg_name)

inline void load_text(const JsonReader& json, ModelArgs* args, bool moe) {
  SET_ARG(model_type, moe ? "qwen3_5_moe_text" : "qwen3_5_text");
  LOAD_ARG_TEXT_OR_ROOT(dtype, "dtype", "bfloat16");
  LOAD_ARG(dtype, "text_config.torch_dtype");
  LOAD_ARG(dtype, "torch_dtype");
  LOAD_ARG_TEXT_OR_ROOT(attention_bias, "attention_bias", false);
  LOAD_ARG_TEXT_OR_ROOT(attention_dropout, "attention_dropout", 0.0f);
  LOAD_ARG_TEXT_OR_ROOT(bos_token_id, "bos_token_id", 151643);
  LOAD_ARG_TEXT_OR_ROOT(decoder_sparse_step, "decoder_sparse_step", 1);
  LOAD_ARG_TEXT_OR_ROOT(eos_token_id, "eos_token_id", 151645);
  LOAD_ARG_TEXT_OR_ROOT(head_dim, "head_dim", 256);
  LOAD_ARG_TEXT_OR_ROOT(hidden_act, "hidden_act", "silu");
  LOAD_ARG_TEXT_OR_ROOT(hidden_size, "hidden_size", 2048);
  LOAD_ARG_TEXT_OR_ROOT(initializer_range, "initializer_range", 0.02f);
  LOAD_ARG_TEXT_OR_ROOT(intermediate_size, "intermediate_size", 5120);
  LOAD_ARG_TEXT_OR_ROOT(
      max_position_embeddings, "max_position_embeddings", 262144);
  LOAD_ARG_TEXT_OR_ROOT(max_window_layers, "max_window_layers", 28);
  LOAD_ARG_TEXT_OR_ROOT(
      moe_intermediate_size, "moe_intermediate_size", moe ? 512 : 0);
  LOAD_ARG_TEXT_OR_ROOT(norm_topk_prob, "norm_topk_prob", true);
  LOAD_ARG_TEXT_OR_ROOT(n_heads, "num_attention_heads", 16);
  LOAD_ARG_TEXT_OR_ROOT(num_experts, "num_experts", moe ? 512 : 0);
  LOAD_ARG_TEXT_OR_ROOT(
      num_experts_per_tok, "num_experts_per_tok", moe ? 10 : 0);
  LOAD_ARG_TEXT_OR_ROOT(n_layers, "num_hidden_layers", 48);
  LOAD_ARG_OR(n_kv_heads, "text_config.num_key_value_heads", 2);
  LOAD_ARG(n_kv_heads, "num_key_value_heads");
  LOAD_ARG_TEXT_OR_ROOT(output_router_logits, "output_router_logits", false);
  LOAD_ARG_TEXT_OR_ROOT(rms_norm_eps, "rms_norm_eps", 1e-6);
  LOAD_QWEN3_5_ROPE_ARG(rope_theta, 10000000.0f);
  LOAD_ARG_TEXT_OR_ROOT(router_aux_loss_coef, "router_aux_loss_coef", 0.001f);
  LOAD_SLIDING_WINDOW(/*enabled_default_window=*/4096);
  LOAD_ARG_TEXT_OR_ROOT(tie_word_embeddings, "tie_word_embeddings", false);
  LOAD_ARG_TEXT_OR_ROOT(vocab_size, "vocab_size", 151936);
  LOAD_ARG_TEXT_OR_ROOT(
      mlp_only_layers, "mlp_only_layers", std::vector<int32_t>());
  LOAD_ARG_TEXT_OR_ROOT(attn_output_gate, "attn_output_gate", true);
  LOAD_ARG_TEXT_OR_ROOT(full_attention_interval, "full_attention_interval", 4);
  LOAD_ARG_TEXT_OR_ROOT(linear_conv_kernel_dim, "linear_conv_kernel_dim", 4);
  LOAD_ARG_TEXT_OR_ROOT(linear_key_head_dim, "linear_key_head_dim", 128);
  LOAD_ARG_TEXT_OR_ROOT(linear_num_key_heads, "linear_num_key_heads", 16);
  LOAD_ARG_TEXT_OR_ROOT(linear_num_value_heads, "linear_num_value_heads", 32);
  LOAD_ARG_TEXT_OR_ROOT(linear_value_head_dim, "linear_value_head_dim", 128);
  LOAD_QWEN3_5_ROPE_ARG(partial_rotary_factor, 0.25f);
  LOAD_ARG_OR(rope_scaling_mrope_section,
              "text_config.rope_scaling.mrope_section",
              std::vector<int64_t>());
  LOAD_ARG(rope_scaling_mrope_section,
           "text_config.rope_parameters.mrope_section");
  LOAD_ARG(rope_scaling_mrope_section, "rope_parameters.mrope_section");
  LOAD_ARG_OR(rope_scaling_mrope_interleaved,
              "text_config.rope_scaling.mrope_interleaved",
              false);
  LOAD_ARG(rope_scaling_mrope_interleaved,
           "text_config.rope_parameters.mrope_interleaved");
  LOAD_ARG(rope_scaling_mrope_interleaved, "rope_parameters.mrope_interleaved");
  LOAD_ARG_TEXT_OR_ROOT(shared_expert_intermediate_size,
                        "shared_expert_intermediate_size",
                        moe ? 512 : 0);
  LOAD_ARG_OR(num_nextn_predict_layers, "text_config.mtp_num_hidden_layers", 0);
  LOAD_ARG(num_nextn_predict_layers, "mtp_num_hidden_layers");
  LOAD_ARG(num_nextn_predict_layers, "text_config.num_nextn_predict_layers");
  LOAD_ARG(num_nextn_predict_layers, "num_nextn_predict_layers");
  LOAD_ARG_OR(
      layer_types, "text_config.layer_types", std::vector<std::string>());
  LOAD_ARG(layer_types, "layer_types");
  LOAD_ARG(layer_types, "text_config.layers_block_type");
  LOAD_ARG(layer_types, "layers_block_type");
  LOAD_ARG_OR(n_routed_experts, "n_routed_experts", args->num_experts());
  LOAD_ARG_TEXT_OR_ROOT(mamba_ssm_dtype, "mamba_ssm_dtype", "float32");
  set_expert_routing(args);
  SET_ARG(stop_token_ids,
          std::unordered_set<int32_t>({args->eos_token_id(), 248046}));
}

#undef LOAD_QWEN3_5_ROPE_ARG
#undef LOAD_ARG_TEXT_OR_ROOT
#endif

}  // namespace xllm::qwen3_5_args

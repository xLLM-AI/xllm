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

#include <glog/logging.h>

#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/model/model_args.h"
#include "core/util/json_reader.h"
#include "models/model_registry.h"

namespace xllm {
namespace kimi_k3_args {

inline bool load_attention_layers(const JsonReader& json, ModelArgs* args) {
  const auto* count = json.resolve("text_config.num_hidden_layers");
  const auto* full =
      json.resolve("text_config.linear_attn_config.full_attn_layers");
  const auto* kda = json.resolve("text_config.linear_attn_config.kda_layers");
  if (!count || !count->is_number_integer() || *count <= 0 || !full ||
      !full->is_array() || !kda || !kda->is_array() ||
      full->size() + kda->size() != *count) {
    LOG(ERROR) << "Kimi K3 full_attn_layers and kda_layers must cover "
                  "num_hidden_layers exactly";
    return false;
  }

  // Kimi numbers layers from one. The final two Full layers are consecutive,
  // so an attention interval cannot represent this schedule.
  std::vector<std::string> layer_types(count->get<size_t>());
  const auto assign_layers = [&](const nlohmann::json& layers,
                                 const char* type) {
    for (const auto& layer : layers) {
      if (!layer.is_number_integer() || layer < 1 ||
          layer > layer_types.size()) {
        LOG(ERROR) << "Invalid Kimi K3 " << type << " layer " << layer;
        return false;
      }
      auto& slot = layer_types[layer.get<size_t>() - 1];
      if (!slot.empty()) {
        LOG(ERROR) << "Duplicate Kimi K3 attention layer " << layer;
        return false;
      }
      slot = type;
    }
    return true;
  };
  if (!assign_layers(*full, /*type=*/"full_attention") ||
      !assign_layers(*kda, /*type=*/"linear_attention")) {
    return false;
  }

  args->n_layers(layer_types.size());
  args->layer_types(std::move(layer_types));
  return true;
}

inline bool load_model_args(const JsonReader& json, ModelArgs* args) {
  if (!load_attention_layers(json, args)) {
    return false;
  }

  SET_ARG(model_type, "kimi_k3");
  args->dtype(json.value_or<std::string>(
      std::vector<std::string>{"text_config.dtype",
                               "text_config.torch_dtype",
                               "dtype",
                               "torch_dtype"},
      args->dtype()));
  LOAD_ARG(vocab_size, "text_config.vocab_size");
  LOAD_ARG(hidden_size, "text_config.hidden_size");
  LOAD_ARG(n_heads, "text_config.num_attention_heads");
  LOAD_ARG(n_kv_heads, "text_config.num_key_value_heads");
  LOAD_ARG(intermediate_size, "text_config.intermediate_size");
  LOAD_ARG(max_position_embeddings, "text_config.max_position_embeddings");
  LOAD_ARG(rms_norm_eps, "text_config.rms_norm_eps");

  LOAD_ARG(q_lora_rank, "text_config.q_lora_rank");
  LOAD_ARG(kv_lora_rank, "text_config.kv_lora_rank");
  LOAD_ARG(qk_nope_head_dim, "text_config.qk_nope_head_dim");
  LOAD_ARG(qk_rope_head_dim, "text_config.qk_rope_head_dim");
  LOAD_ARG(v_head_dim, "text_config.v_head_dim");
  LOAD_ARG(mla_use_nope, "text_config.mla_use_nope");
  LOAD_ARG(attn_output_gate, "text_config.mla_use_output_gate");
  // NoPE skips rotation but retains both parts of the query projection.
  SET_ARG(head_dim,
          static_cast<int64_t>(args->qk_nope_head_dim()) +
              args->qk_rope_head_dim());

  LOAD_ARG(linear_num_value_heads, "text_config.linear_attn_config.num_heads");
  SET_ARG(linear_num_key_heads, args->linear_num_value_heads());
  LOAD_ARG(linear_key_head_dim, "text_config.linear_attn_config.head_dim");
  SET_ARG(linear_value_head_dim, args->linear_key_head_dim());
  LOAD_ARG(linear_conv_kernel_dim,
           "text_config.linear_attn_config.short_conv_kernel_size");
  LOAD_ARG(linear_lower_bound,
           "text_config.linear_attn_config.gate_lower_bound");
  LOAD_ARG(linear_use_full_rank_gate,
           "text_config.linear_attn_config.use_full_rank_gate");
  LOAD_ARG(mamba_ssm_dtype, "text_config.mamba_ssm_dtype");
  return true;
}

}  // namespace kimi_k3_args

REGISTER_MODEL_ARGS_LOADER(kimi_k3, &kimi_k3_args::load_model_args);

}  // namespace xllm

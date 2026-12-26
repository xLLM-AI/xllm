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

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "models/model_registry.h"
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_MUSA) || \
    defined(USE_DCU)
#include "core/layers/qwen3_5_decoder_layer.h"
#include "qwen3_next.h"
#endif

namespace xllm {

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_MUSA) || \
    defined(USE_DCU)
class Qwen3_5ModelImpl : public Qwen3NextModelImpl {
 public:
  explicit Qwen3_5ModelImpl(const ModelContext& context)
      : Qwen3NextModelImpl(context, /*init_decoder_layers=*/false) {
    const int32_t n_layers = context.get_model_args().n_layers();
    for (int32_t layer_id = 0; layer_id < n_layers; ++layer_id) {
      add_decoder_layer(
          std::make_shared<layer::Qwen3_5DecoderLayerImpl>(context, layer_id));
    }
  }
};
TORCH_MODULE(Qwen3_5Model);

class Qwen3_5ForCausalLMImpl : public Qwen3NextForCausalLMImpl {
 public:
  explicit Qwen3_5ForCausalLMImpl(const ModelContext& context)
      : Qwen3NextForCausalLMImpl(context,
                                 std::make_shared<Qwen3_5ModelImpl>(context)) {}

  void load_model(std::unique_ptr<ModelLoader> loader) {
    Qwen3NextForCausalLMImpl::load_model(
        std::move(loader), "model.language_model.", "lm_head.");
  }

  void load_model(std::unique_ptr<ModelLoader> loader,
                  std::string model_prefix) override {
    Qwen3NextForCausalLMImpl::load_model(
        std::move(loader), model_prefix, "lm_head.");
  }
};
TORCH_MODULE(Qwen3_5ForCausalLM);
#endif

#define LOAD_ARG_TEXT_OR_ROOT(arg_name, json_key, default_value) \
  LOAD_ARG_OR(arg_name, "text_config." json_key, default_value); \
  LOAD_ARG_OR(arg_name, json_key, args->arg_name())

#define LOAD_QWEN3_5_ARG(name, default_value) \
  LOAD_ARG_TEXT_OR_ROOT(name, #name, default_value)

#define LOAD_QWEN3_5_ROPE_ARG(field, name)                            \
  LOAD_ARG_TEXT_OR_ROOT(field, "rope_scaling." #name, args->field()); \
  LOAD_ARG_TEXT_OR_ROOT(field, "rope_parameters." #name, args->field())

#define LOAD_QWEN3_5_NEXT_COMPAT_ARGS(default_moe_intermediate_size,           \
                                      default_num_experts,                     \
                                      default_num_experts_per_tok,             \
                                      default_shared_expert_intermediate_size) \
  LOAD_QWEN3_5_ARG(attention_bias, false);                                     \
  LOAD_QWEN3_5_ARG(attention_dropout, 0.0f);                                   \
  LOAD_QWEN3_5_ARG(bos_token_id, 151643);                                      \
  LOAD_QWEN3_5_ARG(decoder_sparse_step, 1);                                    \
  LOAD_QWEN3_5_ARG(eos_token_id, 151645);                                      \
  LOAD_QWEN3_5_ARG(head_dim, 256);                                             \
  LOAD_QWEN3_5_ARG(hidden_act, "silu");                                        \
  LOAD_QWEN3_5_ARG(hidden_size, 2048);                                         \
  LOAD_QWEN3_5_ARG(initializer_range, 0.02f);                                  \
  LOAD_QWEN3_5_ARG(intermediate_size, 5120);                                   \
  LOAD_QWEN3_5_ARG(max_position_embeddings, 262144);                           \
  LOAD_QWEN3_5_ARG(max_window_layers, 28);                                     \
  LOAD_QWEN3_5_ARG(moe_intermediate_size, default_moe_intermediate_size);      \
  LOAD_QWEN3_5_ARG(norm_topk_prob, true);                                      \
  LOAD_ARG_TEXT_OR_ROOT(n_heads, "num_attention_heads", 16);                   \
  LOAD_QWEN3_5_ARG(num_experts, default_num_experts);                          \
  LOAD_QWEN3_5_ARG(num_experts_per_tok, default_num_experts_per_tok);          \
  LOAD_ARG_TEXT_OR_ROOT(n_layers, "num_hidden_layers", 48);                    \
  LOAD_ARG_OR(n_kv_heads, "text_config.num_key_value_heads", 2);               \
  LOAD_ARG_OR(                                                                 \
      n_kv_heads, "num_key_value_heads", args->n_kv_heads().value_or(2));      \
  LOAD_QWEN3_5_ARG(output_router_logits, false);                               \
  LOAD_QWEN3_5_ARG(rms_norm_eps, 1e-6);                                        \
  LOAD_QWEN3_5_ARG(rope_theta, 10000000.0f);                                   \
  LOAD_QWEN3_5_ROPE_ARG(rope_theta, rope_theta);                               \
  LOAD_QWEN3_5_ARG(router_aux_loss_coef, 0.001f);                              \
  LOAD_SLIDING_WINDOW(/*enabled_default_window=*/4096);                        \
  LOAD_QWEN3_5_ARG(tie_word_embeddings, false);                                \
  LOAD_QWEN3_5_ARG(vocab_size, 151936);                                        \
  LOAD_QWEN3_5_ARG(mlp_only_layers, std::vector<int32_t>());                   \
  LOAD_QWEN3_5_ARG(attn_output_gate, true);                                    \
  LOAD_QWEN3_5_ARG(full_attention_interval, 4);                                \
  LOAD_QWEN3_5_ARG(linear_conv_kernel_dim, 4);                                 \
  LOAD_QWEN3_5_ARG(linear_key_head_dim, 128);                                  \
  LOAD_QWEN3_5_ARG(linear_num_key_heads, 16);                                  \
  LOAD_QWEN3_5_ARG(linear_num_value_heads, 32);                                \
  LOAD_QWEN3_5_ARG(linear_value_head_dim, 128);                                \
  LOAD_QWEN3_5_ARG(partial_rotary_factor, 0.25f);                              \
  LOAD_QWEN3_5_ROPE_ARG(partial_rotary_factor, partial_rotary_factor);         \
  LOAD_QWEN3_5_ROPE_ARG(rope_scaling_mrope_section, mrope_section);            \
  LOAD_QWEN3_5_ROPE_ARG(rope_scaling_mrope_interleaved, mrope_interleaved);    \
  LOAD_QWEN3_5_ARG(shared_expert_intermediate_size,                            \
                   default_shared_expert_intermediate_size);                   \
  LOAD_ARG_TEXT_OR_ROOT(num_nextn_predict_layers, "mtp_num_hidden_layers", 0); \
  LOAD_QWEN3_5_ARG(num_nextn_predict_layers,                                   \
                   args->num_nextn_predict_layers());                          \
  LOAD_QWEN3_5_ARG(layer_types, std::vector<std::string>());                   \
  LOAD_ARG_TEXT_OR_ROOT(                                                       \
      layer_types, "layers_block_type", args->layer_types());                  \
  LOAD_QWEN3_5_ARG(n_routed_experts, args->num_experts());                     \
  SET_ARG(n_shared_experts,                                                    \
          args->shared_expert_intermediate_size() > 0 ? 1 : 0);                \
  SET_ARG(scoring_func, "softmax");                                            \
  SET_ARG(topk_method, "");                                                    \
  SET_ARG(n_group, -1);                                                        \
  SET_ARG(topk_group, 0);                                                      \
  SET_ARG(routed_scaling_factor, 1.0f);                                        \
  SET_ARG(stop_token_ids,                                                      \
          std::unordered_set<int32_t>({args->eos_token_id(), 248046}));        \
  LOAD_QWEN3_5_ARG(mamba_ssm_dtype, "float32")

#define LOAD_QWEN3_5_TEXT_TYPE_AND_DTYPE(default_model_type) \
  SET_ARG(model_type, default_model_type);                   \
  LOAD_QWEN3_5_ARG(dtype, "bfloat16");                       \
  LOAD_ARG_TEXT_OR_ROOT(dtype, "torch_dtype", args->dtype())

REGISTER_MODEL_BACKEND(qwen3_5_text, "llm");
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_MUSA) || \
    defined(USE_DCU)
REGISTER_CAUSAL_MODEL(qwen3_5_text, Qwen3_5ForCausalLM);
#endif
REGISTER_MODEL_ARGS(qwen3_5_text, [&] {
  LOAD_QWEN3_5_TEXT_TYPE_AND_DTYPE("qwen3_5_text");
  LOAD_QWEN3_5_NEXT_COMPAT_ARGS(/*moe_intermediate_size=*/0,
                                /*num_experts=*/0,
                                /*num_experts_per_tok=*/0,
                                /*shared_expert_intermediate_size=*/0);
});

REGISTER_MODEL_BACKEND(qwen3_5_moe_text, "llm");
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_MUSA) || \
    defined(USE_DCU)
REGISTER_CAUSAL_MODEL(qwen3_5_moe_text, Qwen3_5ForCausalLM);
#endif
REGISTER_MODEL_ARGS(qwen3_5_moe_text, [&] {
  LOAD_QWEN3_5_TEXT_TYPE_AND_DTYPE("qwen3_5_moe_text");
  LOAD_QWEN3_5_NEXT_COMPAT_ARGS(/*moe_intermediate_size=*/512,
                                /*num_experts=*/512,
                                /*num_experts_per_tok=*/10,
                                /*shared_expert_intermediate_size=*/512);
});

#if defined(USE_NPU)
const bool qwen3_5_dcp_registered = []() {
  ModelRegistry::register_dcp_capability("qwen3_5_text");
  ModelRegistry::register_dcp_capability("qwen3_5_moe_text");
  return true;
}();

inline void load_qwen4_args(const JsonReader& json,
                            ModelArgs* args,
                            const char* model_type) {
  LOAD_QWEN3_5_TEXT_TYPE_AND_DTYPE(model_type);
  LOAD_QWEN3_5_NEXT_COMPAT_ARGS(/*moe_intermediate_size=*/512,
                                /*num_experts=*/256,
                                /*num_experts_per_tok=*/8,
                                /*shared_expert_intermediate_size=*/512);
#define LOAD_QWEN4_CACHE_ARG(name) \
  LOAD_ARG_TEXT_OR_ROOT(           \
      kv_cache_args().name, #name, args->kv_cache_args().name())
  LOAD_QWEN4_CACHE_ARG(indexer_head_dim);
  LOAD_QWEN4_CACHE_ARG(indexer_compress_ratio);
  LOAD_QWEN4_CACHE_ARG(hc_count);
  LOAD_QWEN4_CACHE_ARG(ngram_size);
  LOAD_QWEN4_CACHE_ARG(ple_conv_kernel_size);
  LOAD_QWEN4_CACHE_ARG(ple_layer_ids);
#undef LOAD_QWEN4_CACHE_ARG
}

REGISTER_MODEL_BACKEND(qwen4_moe_text, /*Backend=*/"llm");
REGISTER_MODEL_ARGS(qwen4_moe_text, [&] {
  load_qwen4_args(json, args, /*model_type=*/"qwen4_moe_text");
});
#endif

#undef LOAD_QWEN3_5_TEXT_TYPE_AND_DTYPE
#undef LOAD_QWEN3_5_NEXT_COMPAT_ARGS
#undef LOAD_QWEN3_5_ARG
#undef LOAD_QWEN3_5_ROPE_ARG
#undef LOAD_ARG_TEXT_OR_ROOT

}  // namespace xllm

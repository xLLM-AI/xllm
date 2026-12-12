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

#include "core/layers/common/qwen2_attention.h"

#include <glog/logging.h>

namespace xllm {
namespace layer {

Qwen2AttentionImpl::Qwen2AttentionImpl(const ModelContext& context) {
  const auto& args = context.get_model_args();
  const auto& quant_args = context.get_quant_args();
  const auto& parallel_args = context.get_parallel_args();
  const auto& options = context.get_tensor_options();
  const int64_t tp_size = parallel_args.tp_group_->world_size();
  const int64_t total_num_heads = args.n_heads();
  const int64_t total_num_kv_heads = args.n_kv_heads().value_or(args.n_heads());

  CHECK(total_num_heads % tp_size == 0);
  num_heads_ = total_num_heads / tp_size;

  int64_t num_kv_head_replicas = 1;
  if (total_num_kv_heads >= tp_size) {
    CHECK(total_num_kv_heads % tp_size == 0);
    num_kv_heads_ = total_num_kv_heads / tp_size;
  } else {
    CHECK(tp_size % total_num_kv_heads == 0);
    num_kv_heads_ = 1;
    num_kv_head_replicas = tp_size / total_num_kv_heads;
  }

  const int64_t head_dim = args.head_dim() != 0
                               ? args.head_dim()
                               : args.hidden_size() / total_num_heads;
  q_size_ = num_heads_ * head_dim;
  kv_size_ = num_kv_heads_ * head_dim;

  qkv_proj_ = register_module("qkv_proj",
                              QKVParallelLinear(args.hidden_size(),
                                                num_heads_,
                                                num_kv_heads_,
                                                head_dim,
                                                num_kv_head_replicas,
                                                args.attention_bias(),
                                                /*gather_output=*/false,
                                                parallel_args,
                                                options,
                                                quant_args));

  o_proj_ = register_module("o_proj",
                            RowParallelLinear(total_num_heads * head_dim,
                                              args.hidden_size(),
                                              /*bias=*/false,
                                              /*input_is_parallelized=*/true,
                                              /*enable_result_reduction=*/true,
                                              quant_args,
                                              parallel_args.tp_group_,
                                              options));

  rotary_emb_ =
      register_module("rope",
                      MRotaryEmbedding(/*rotary_dim=*/head_dim,
                                       args.max_position_embeddings(),
                                       args.rope_theta(),
                                       /*interleaved=*/false,
                                       args.rope_scaling_mrope_section(),
                                       options));

#if defined(USE_NPU)
  attn_ = register_module(
      /*name=*/"attn", Attention(num_heads_, num_kv_heads_));
#else
  attn_ = register_module("attn",
                          Attention(num_heads_,
                                    head_dim,
                                    std::sqrt(1.0f / head_dim),
                                    num_kv_heads_,
                                    args.sliding_window()));
#endif
}

torch::Tensor Qwen2AttentionImpl::forward(
    const torch::Tensor& positions,
    const torch::Tensor& hidden_states,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache) {
  const auto qkv = qkv_proj_->forward(hidden_states);
  auto [q, k, v] = split_qkv(qkv);
  rotary_emb_->forward(q, k, positions, attn_metadata);
  return forward_attention(attn_metadata, q, k, v, kv_cache);
}

void Qwen2AttentionImpl::load_state_dict(const StateDict& state_dict) {
  qkv_proj_->load_state_dict(state_dict, {"q_proj.", "k_proj.", "v_proj."});
  o_proj_->load_state_dict(state_dict.get_dict_with_prefix("o_proj."));
}

void Qwen2AttentionImpl::verify_loaded_weights(
    const std::string& prefix) const {
  CHECK(qkv_proj_->is_weight_loaded())
      << "QKV weights are not loaded for " << prefix;
  CHECK(o_proj_->is_weight_loaded())
      << "weight is not loaded for " << prefix + "o_proj.weight";
}

std::optional<torch::Tensor> Qwen2AttentionImpl::get_fp8_input_scale() const {
  return qkv_proj_->get_input_scale();
}

}  // namespace layer
}  // namespace xllm

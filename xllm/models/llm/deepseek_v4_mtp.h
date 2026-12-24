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

#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/framework/state_dict/utils.h"
#include "core/layers/common/dsa_metadata.h"
#include "core/layers/common/rms_norm.h"
#include "core/layers/common/word_embedding.h"
#include "core/layers/deepseek_v4_decoder_layer.h"
#include "core/layers/npu_torch/deepseek_sparse_attention.h"
#include "layers/npu_torch/deepseek_v4_cp_context.h"
#include "models/llm/deepseek_v4.h"
#include "models/llm/llm_model_base.h"
#include "models/llm/mtp_model_base.h"

namespace xllm {

class DeepseekV4MtpModelImpl final : public torch::nn::Module {
  using MtpLayer = MtpDecoderLayerImplBase<layer::DeepseekV4DecoderLayer>;

 public:
  explicit DeepseekV4MtpModelImpl(const ModelContext& context)
      : metadata_(context), model_args_(context.get_model_args()) {
    const auto mtp_n_layers = model_args_.n_layers();
    mtp_layers_.reserve(mtp_n_layers);
    for (int32_t i = 0; i < mtp_n_layers; ++i) {
      mtp_layers_.push_back(
          register_module("layer_" + std::to_string(i),
                          std::make_shared<MtpLayer>(context, i)));
    }

    final_norm_ = register_module("final_norm", layer::RMSNorm(context));
    embed_tokens_ =
        register_module("embed_tokens", layer::WordEmbedding(context));
  }

  void load_state_dict(const StateDict& state_dict) {
    for (size_t i = 0; i < mtp_layers_.size(); ++i) {
      mtp_layers_[i]->load_state_dict(
          state_dict.get_dict_with_prefix("layers." + std::to_string(i) + "."));
    }

    final_norm_->load_state_dict(
        state_dict.get_dict_with_prefix("layers.0.norm."));
    embed_tokens_->load_state_dict(
        state_dict.get_dict_with_prefix("layers.0.emb.tok_emb."));
  }

  void verify_loaded_weights() const {
    for (const auto& layer : mtp_layers_) {
      layer->verify_loaded_weights();
    }
  }

  layer::WordEmbedding get_word_embedding() { return embed_tokens_; }

  void set_word_embedding(layer::WordEmbedding& word_embedding) {
    embed_tokens_ = replace_module("embed_tokens", word_embedding);
  }

  ModelOutput forward(torch::Tensor tokens,
                      torch::Tensor positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelParams& input_params) {
    torch::NoGradGuard no_grad;

    auto modified_input_params = input_params.clone();
    const auto [acl_graph_forward, is_empty_dp_rank] = metadata_.prepare_inputs(
        tokens, positions, kv_caches, modified_input_params);
    auto& previous_hidden_states =
        modified_input_params.embedding.input_embedding;
    CHECK(previous_hidden_states.defined() || is_empty_dp_rank)
        << "input_params.embedding.input_embedding must be defined for MTP "
           "model";
    torch::Tensor hidden_states = embed_tokens_(tokens);
    if (!previous_hidden_states.defined()) {
      previous_hidden_states = hidden_states;
    }

    const torch::Device runtime_device = hidden_states.device();

    hidden_states.masked_fill_((positions == 0).unsqueeze(/*dim=*/-1),
                               /*value=*/0);

    if (!modified_input_params.attn_metadata) {
      modified_input_params.attn_metadata =
          metadata_.build(modified_input_params, positions);
      auto& dsa = *modified_input_params.attn_metadata->dsa_metadata;
      metadata_.pack(dsa);
      prepare_for_forward(dsa);
    }

    auto& attn_metadata = *modified_input_params.attn_metadata;
    auto& dsa = *attn_metadata.dsa_metadata;
    if (acl_graph_forward && dsa.packed_metadata_buffer.defined() &&
        dsa.start_pos.defined()) {
      prepare_for_forward(dsa);
    }

    if (!modified_input_params.parallel.synchronize_layer(/*layer_idx=*/0)) {
      return ModelOutput();
    }

    layer::v4_cp::DeepseekV4CpContext cp_ctx(
        is_empty_dp_rank ? nullptr : metadata_.cp_group_,
        modified_input_params);
    if (dsa.v4_cp_context) {
      // Pair local query RoPE with global KV positions for each ratio.
      cp_ctx.global_rope_by_ratio_[1] = {dsa.cos, dsa.sin};
      if (dsa.c4_cos.defined()) {
        cp_ctx.global_rope_by_ratio_[4] = {dsa.c4_cos, dsa.c4_sin};
      }
      if (dsa.c128_cos.defined()) {
        cp_ctx.global_rope_by_ratio_[128] = {dsa.c128_cos, dsa.c128_sin};
      }
      prepare_for_forward(dsa);
      hidden_states = cp_ctx.shard_rows(hidden_states);
      previous_hidden_states = cp_ctx.shard_rows(previous_hidden_states);
      positions = dsa.input_positions;
    }

    torch::Tensor aux_hidden_states;
    for (size_t i = 0; i < mtp_layers_.size(); ++i) {
      dsa.layer_id = static_cast<int32_t>(i);
      const int32_t ratio = model_args_.compress_ratios()[i];
      if (ratio == 4 && dsa.c4_cos.defined()) {
        dsa.cos = dsa.c4_cos;
        dsa.sin = dsa.c4_sin;
      } else if (ratio == 128 && dsa.c128_cos.defined()) {
        dsa.cos = dsa.c128_cos;
        dsa.sin = dsa.c128_sin;
      }
      if (dsa.v4_cp_context) {
        auto [kv_cos, kv_sin] = cp_ctx.global_rope(ratio);
        dsa.kv_cos = kv_cos;
        dsa.kv_sin = kv_sin;
      }
      std::optional<torch::Tensor> residual;
      hidden_states = mtp_layers_[i]->forward(hidden_states,
                                              residual,
                                              positions,
                                              attn_metadata,
                                              kv_caches[i],
                                              modified_input_params,
                                              tokens,
                                              &aux_hidden_states);
#if defined(USE_NPU)
      if (modified_input_params.parallel.layer_synchronizer != nullptr &&
          !modified_input_params.parallel.layer_synchronizer->record_event(
              static_cast<int64_t>(i), runtime_device.index())) {
        return ModelOutput();
      }
#endif
    }

    if (dsa.v4_cp_context) {
      // Restore global order before final_norm / lm_head, which are not
      // CP-aware. aux_hidden_states feeds the next draft step, so it has to be
      // restored as well or its row count would not match the batch.
      auto [gathered_hidden_states, gathered_aux_hidden_states] =
          cp_ctx.gather_restore(hidden_states, aux_hidden_states);
      hidden_states = gathered_hidden_states;
      aux_hidden_states =
          gathered_aux_hidden_states.value_or(aux_hidden_states);
    }

    auto [output, _] = final_norm_(hidden_states, std::nullopt);
    return ModelOutput(output, torch::Tensor(), aux_hidden_states.flatten(1));
  }

  void prepare_graph_forward_metadata(ModelGraphMetadataState* state,
                                      const torch::Tensor& positions,
                                      ModelParams& input_params) {
    input_params.attn_metadata =
        metadata_.build_graph(state, positions, input_params);
    auto& dsa = *input_params.attn_metadata->dsa_metadata;
    layer::build_deepseek_v4_sparse_metadata(
        dsa, model_args_, metadata_.local_heads_, dsa.max_query_len > 1);
  }

 private:
  void prepare_for_forward(layer::DSAMetadata& dsa) const {
    if (metadata_.rotary_) {
      build_dsa_rope_metadata(*metadata_.rotary_, dsa);
    }
    layer::build_deepseek_v4_sparse_metadata(
        dsa, model_args_, metadata_.local_heads_, dsa.max_query_len > 1);
  }

  DeepseekV4MetadataBuilder metadata_;
  ModelArgs model_args_;

  layer::RMSNorm final_norm_{nullptr};
  layer::WordEmbedding embed_tokens_{nullptr};
  std::vector<std::shared_ptr<MtpLayer>> mtp_layers_;
};
TORCH_MODULE(DeepseekV4MtpModel);

class DeepseekV4MtpForCausalLMImpl final
    : public LlmForCausalLMImplBase<DeepseekV4MtpModel> {
 public:
  explicit DeepseekV4MtpForCausalLMImpl(const ModelContext& context)
      : LlmForCausalLMImplBase<DeepseekV4MtpModel>(context) {}

  void load_model(std::unique_ptr<ModelLoader> loader,
                  std::string prefix = "model.") override {
    LlmForCausalLMImplBase<DeepseekV4MtpModel>::load_lm_head(loader, prefix);
    for (const auto& state_dict : loader->get_state_dicts()) {
      model_->load_state_dict(state_dict->get_dict_with_prefix(prefix));
    }
    model_->verify_loaded_weights();
  }

  void load_lm_head(const StateDict& state_dict,
                    const std::string& prefix) override {
    lm_head_->load_state_dict(
        state_dict.get_dict_with_prefix(prefix + "layers.0.head."));
  }

  bool requires_graph_forward_metadata() { return true; }

  std::unique_ptr<ModelGraphMetadataState>
  create_graph_forward_metadata_state() {
    return std::make_unique<DeepseekV4GraphMetadataState>();
  }

  void prepare_graph_forward_metadata(ModelGraphMetadataState* state,
                                      const torch::Tensor& positions,
                                      ModelParams& input_params) {
    this->model_->prepare_graph_forward_metadata(
        state, positions, input_params);
  }
};
TORCH_MODULE(DeepseekV4MtpForCausalLM);

REGISTER_CAUSAL_MODEL(deepseek_v4_mtp, DeepseekV4MtpForCausalLM);

REGISTER_MODEL_ARGS(deepseek_v4_mtp, [&] {
  LOAD_ARG_OR(model_type, "model_type", "deepseek_v4_mtp");
  LOAD_ARG_OR(num_nextn_predict_layers, "num_nextn_predict_layers", 1);
  CHECK_GE(args->num_nextn_predict_layers(), 0)
      << "deepseek_v4_mtp requires num_nextn_predict_layers >= 0";
  SET_ARG(n_hash_layers, /*value=*/0);
  load_deepseek_v4_model_args(json, args);
});

}  // namespace xllm

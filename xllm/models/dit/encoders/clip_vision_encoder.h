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
#include <torch/torch.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/model_context/model_context.h"
#include "core/framework/model_loader/dit_model_loader.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/framework/state_dict/utils.h"
#include "core/layers/common/add_matmul.h"
#include "models/model_registry.h"

namespace xllm {

class CLIPMLPImpl final : public torch::nn::Module {
 public:
  explicit CLIPMLPImpl(const ModelContext& context) {
    const auto& model_args = context.get_model_args();
    const auto& options = context.get_tensor_options();
    const bool use_gelu = model_args.mm_hidden_act() == "gelu";
    act_ = register_module(
        "act", torch::nn::Functional([use_gelu](const torch::Tensor& input) {
          return use_gelu ? torch::gelu(input)
                          : input * torch::sigmoid(1.702 * input);
        }));

    fc1_ = register_module("fc1",
                           layer::AddMatmul(model_args.mm_hidden_size(),
                                            model_args.mm_intermediate_size(),
                                            /*with_bias=*/true,
                                            options));
    fc2_ = register_module("fc2",
                           layer::AddMatmul(model_args.mm_intermediate_size(),
                                            model_args.mm_hidden_size(),
                                            /*with_bias=*/true,
                                            options));
  }

  torch::Tensor forward(const torch::Tensor& hidden_states) {
    return fc2_(act_(fc1_(hidden_states)));
  }

  void load_state_dict(const StateDict& state_dict) {
    fc1_->load_state_dict(state_dict.get_dict_with_prefix("fc1."));
    fc2_->load_state_dict(state_dict.get_dict_with_prefix("fc2."));
  }

  void verify_loaded_weights(const std::string& prefix) const {
    fc1_->verify_loaded_weights(prefix + "fc1.");
    fc2_->verify_loaded_weights(prefix + "fc2.");
  }

 private:
  torch::nn::Functional act_ = nullptr;
  layer::AddMatmul fc1_ = nullptr;
  layer::AddMatmul fc2_ = nullptr;
};
TORCH_MODULE(CLIPMLP);

class CLIPAttentionImpl final : public torch::nn::Module {
 public:
  explicit CLIPAttentionImpl(const ModelContext& context) {
    const auto& model_args = context.get_model_args();
    const auto& options = context.get_tensor_options();
    CHECK(model_args.mm_hidden_size() % model_args.mm_num_attention_heads() ==
          0);
    head_dim_ = model_args.mm_head_dim();
    embed_dim_ = model_args.mm_hidden_size();
    num_heads_ = model_args.mm_num_attention_heads();
    scale_ = 1.0f / std::sqrt(static_cast<float>(model_args.mm_head_dim()));
    q_proj_ = register_module("q_proj",
                              layer::AddMatmul(model_args.mm_hidden_size(),
                                               num_heads_ * head_dim_,
                                               /*with_bias=*/true,
                                               options));
    k_proj_ = register_module("k_proj",
                              layer::AddMatmul(model_args.mm_hidden_size(),
                                               num_heads_ * head_dim_,
                                               /*with_bias=*/true,
                                               options));
    v_proj_ = register_module("v_proj",
                              layer::AddMatmul(model_args.mm_hidden_size(),
                                               num_heads_ * head_dim_,
                                               /*with_bias=*/true,
                                               options));
    o_proj_ = register_module("o_proj",
                              layer::AddMatmul(model_args.mm_hidden_size(),
                                               model_args.mm_hidden_size(),
                                               /*with_bias=*/true,
                                               options));
  }

  torch::Tensor forward(const torch::Tensor& hidden_states) {
    const int64_t bsz = hidden_states.size(0);
    const int64_t tgt_len = hidden_states.size(1);

    auto query_states = q_proj_(hidden_states);
    auto key_states = k_proj_(hidden_states);
    auto value_states = v_proj_(hidden_states);

    // [batch_size, num_heads, seq_len, head_dim]
    query_states = shape(query_states, tgt_len, bsz);
    key_states = shape(key_states, tgt_len, bsz);
    value_states = shape(value_states, tgt_len, bsz);

    auto attn_weights =
        torch::matmul(query_states, key_states.transpose(-1, -2)) * scale_;

    attn_weights = torch::softmax(attn_weights, -1);
    auto attn_output = torch::matmul(attn_weights, value_states);

    attn_output = attn_output.transpose(1, 2).contiguous().view(
        {bsz, tgt_len, embed_dim_});

    return o_proj_(attn_output);
  }

  void load_state_dict(const StateDict& state_dict) {
    q_proj_->load_state_dict(state_dict.get_dict_with_prefix("q_proj."));
    k_proj_->load_state_dict(state_dict.get_dict_with_prefix("k_proj."));
    v_proj_->load_state_dict(state_dict.get_dict_with_prefix("v_proj."));
    o_proj_->load_state_dict(state_dict.get_dict_with_prefix("out_proj."));
  }

  void verify_loaded_weights(const std::string& prefix) const {
    q_proj_->verify_loaded_weights(prefix + "q_proj.");
    k_proj_->verify_loaded_weights(prefix + "k_proj.");
    v_proj_->verify_loaded_weights(prefix + "v_proj.");
    o_proj_->verify_loaded_weights(prefix + "out_proj.");
  }

 private:
  torch::Tensor shape(const torch::Tensor& tensor,
                      int64_t seq_len,
                      int64_t bsz) const {
    return tensor.view({bsz, seq_len, num_heads_, head_dim_})
        .transpose(1, 2)
        .contiguous();
  }

  int64_t embed_dim_;
  int64_t num_heads_;
  int64_t head_dim_;
  float scale_;

  layer::AddMatmul o_proj_ = nullptr;
  layer::AddMatmul q_proj_ = nullptr;
  layer::AddMatmul k_proj_ = nullptr;
  layer::AddMatmul v_proj_ = nullptr;
};
TORCH_MODULE(CLIPAttention);

class CLIPEncoderLayerImpl final : public torch::nn::Module {
 public:
  explicit CLIPEncoderLayerImpl(const ModelContext& context) {
    const auto& model_args = context.get_model_args();
    const auto& options = context.get_tensor_options();
    self_attn_ = register_module("self_attn", CLIPAttention(context));
    layer_norm1_ = register_module(
        "layer_norm1",
        torch::nn::LayerNorm(
            torch::nn::LayerNormOptions({model_args.mm_hidden_size()})
                .elementwise_affine(true)
                .eps(model_args.mm_layer_norm_eps())));
    layer_norm2_ = register_module(
        "layer_norm2",
        torch::nn::LayerNorm(
            torch::nn::LayerNormOptions({model_args.mm_hidden_size()})
                .elementwise_affine(true)
                .eps(model_args.mm_layer_norm_eps())));
    layer_norm1_->weight.set_data(layer_norm1_->weight.to(options));
    layer_norm1_->bias.set_data(layer_norm1_->bias.to(options));
    layer_norm2_->weight.set_data(layer_norm2_->weight.to(options));
    layer_norm2_->bias.set_data(layer_norm2_->bias.to(options));
    mlp_ = register_module("mlp", CLIPMLP(context));
  }

  torch::Tensor forward(const torch::Tensor& hidden_states) {
    auto residual = hidden_states;
    const auto& layer_norm1 = layer_norm1_(hidden_states);
    auto h = self_attn_(layer_norm1) + residual;
    residual = h;
    h = layer_norm2_(h);
    h = mlp_(h);
    h += residual;
    return h;
  }

  void load_state_dict(const StateDict& state_dict) {
    self_attn_->load_state_dict(state_dict.get_dict_with_prefix("self_attn."));
    weight::load_weight(state_dict,
                        "layer_norm1.weight",
                        layer_norm1_->weight,
                        layer_norm1_weight_loaded_);
    weight::load_weight(state_dict,
                        "layer_norm1.bias",
                        layer_norm1_->bias,
                        layer_norm1_bias_loaded_);
    weight::load_weight(state_dict,
                        "layer_norm2.weight",
                        layer_norm2_->weight,
                        layer_norm2_weight_loaded_);
    weight::load_weight(state_dict,
                        "layer_norm2.bias",
                        layer_norm2_->bias,
                        layer_norm2_bias_loaded_);
    mlp_->load_state_dict(state_dict.get_dict_with_prefix("mlp."));
  }

  void verify_loaded_weights(const std::string& prefix) const {
    self_attn_->verify_loaded_weights(prefix + "self_attn.");
    mlp_->verify_loaded_weights(prefix + "mlp.");
    CHECK(layer_norm1_weight_loaded_)
        << "weight is not loaded for " << prefix + "layer_norm1.weight";
    CHECK(layer_norm1_bias_loaded_)
        << "weight is not loaded for " << prefix + "layer_norm1.bias";
    CHECK(layer_norm2_weight_loaded_)
        << "weight is not loaded for " << prefix + "layer_norm2.weight";
    CHECK(layer_norm2_bias_loaded_)
        << "weight is not loaded for " << prefix + "layer_norm2.bias";
  }

 private:
  bool layer_norm1_weight_loaded_ = false;
  bool layer_norm1_bias_loaded_ = false;
  bool layer_norm2_weight_loaded_ = false;
  bool layer_norm2_bias_loaded_ = false;

  torch::nn::LayerNorm layer_norm1_ = nullptr;
  torch::nn::LayerNorm layer_norm2_ = nullptr;
  CLIPAttention self_attn_ = nullptr;
  CLIPMLP mlp_ = nullptr;
};
TORCH_MODULE(CLIPEncoderLayer);

// Wan consumes the penultimate CLIP hidden states, before pooling/projection.
class CLIPVisionEncoderImpl final : public torch::nn::Module {
 public:
  explicit CLIPVisionEncoderImpl(const ModelContext& context) {
    const auto& args = context.get_model_args();
    const auto& options = context.get_tensor_options();
    const int64_t hidden_size = args.mm_hidden_size();
    const int64_t patch_size = args.mm_image_patch_size();
    const int64_t grid_size = args.mm_image_size() / patch_size;
    patch_embedding_ = register_module(
        "patch_embedding",
        torch::nn::Conv2d(
            torch::nn::Conv2dOptions(/*in_channels=*/3, hidden_size, patch_size)
                .stride(patch_size)
                .bias(false)));
    patch_embedding_->to(options.device(), options.dtype().toScalarType());
    class_embedding_ = register_parameter("class_embedding",
                                          torch::empty({hidden_size}, options),
                                          /*requires_grad=*/false);
    position_embedding_ = register_parameter(
        "position_embedding",
        torch::empty({grid_size * grid_size + 1, hidden_size}, options),
        /*requires_grad=*/false);
    pre_layernorm_ = register_module(
        "pre_layernorm",
        torch::nn::LayerNorm(torch::nn::LayerNormOptions({hidden_size})
                                 .eps(args.mm_layer_norm_eps())));
    pre_layernorm_->to(options.device(), options.dtype().toScalarType());
    blocks_ = register_module("layers", torch::nn::ModuleList());
    // hidden_states[-2] is the output of layer N-2 (N-1 layers executed).
    const int64_t layer_count = args.mm_num_hidden_layers() - 1;
    layers_.reserve(layer_count);
    for (int64_t index = 0; index < layer_count; ++index) {
      auto layer = CLIPEncoderLayer(context);
      blocks_->push_back(layer);
      layers_.emplace_back(std::move(layer));
    }
  }

  torch::Tensor forward(const torch::Tensor& pixels) {
    torch::Tensor hidden =
        patch_embedding_->forward(pixels).flatten(2).transpose(1, 2);
    torch::Tensor class_token =
        class_embedding_.view({1, 1, -1}).expand({pixels.size(0), 1, -1});
    hidden = pre_layernorm_->forward(torch::cat({class_token, hidden}, 1) +
                                     position_embedding_);
    for (auto& layer : layers_) {
      hidden = layer->forward(hidden);
    }
    return hidden;
  }

  void load_model(std::unique_ptr<DiTFolderLoader> loader) {
    for (const auto& shard : loader->get_state_dicts()) {
      auto state = shard->get_dict_with_prefix("vision_model.");
      weight::load_weight(state,
                          "embeddings.patch_embedding.weight",
                          patch_embedding_->weight,
                          loaded_[0]);
      weight::load_weight(
          state, "embeddings.class_embedding", class_embedding_, loaded_[1]);
      weight::load_weight(state,
                          "embeddings.position_embedding.weight",
                          position_embedding_,
                          loaded_[2]);
      weight::load_weight(
          state, "pre_layrnorm.weight", pre_layernorm_->weight, loaded_[3]);
      weight::load_weight(
          state, "pre_layrnorm.bias", pre_layernorm_->bias, loaded_[4]);
      for (size_t index = 0; index < layers_.size(); ++index) {
        layers_[index]->load_state_dict(state.get_dict_with_prefix(
            "encoder.layers." + std::to_string(index) + "."));
      }
    }
    for (bool loaded : loaded_) {
      CHECK(loaded) << "Missing CLIP vision embedding or normalization weight";
    }
    for (size_t index = 0; index < layers_.size(); ++index) {
      layers_[index]->verify_loaded_weights("vision_model.encoder.layers." +
                                            std::to_string(index) + ".");
    }
    eval();
  }

 private:
  torch::nn::Conv2d patch_embedding_{nullptr};
  torch::Tensor class_embedding_;
  torch::Tensor position_embedding_;
  torch::nn::LayerNorm pre_layernorm_{nullptr};
  torch::nn::ModuleList blocks_{nullptr};
  std::vector<CLIPEncoderLayer> layers_;
  std::array<bool, 5> loaded_{};
};
TORCH_MODULE(CLIPVisionEncoder);

REGISTER_MODEL_ARGS(CLIPVisionModelWithProjection, [&] {
  LOAD_ARG_OR(dtype, "torch_dtype", "float32");
  LOAD_ARG_OR(mm_hidden_size, "hidden_size", 1280);
  LOAD_ARG_OR(mm_intermediate_size, "intermediate_size", 5120);
  LOAD_ARG_OR(mm_num_hidden_layers, "num_hidden_layers", 32);
  LOAD_ARG_OR(mm_num_attention_heads, "num_attention_heads", 16);
  LOAD_ARG_OR(mm_hidden_act, "hidden_act", "gelu");
  LOAD_ARG_OR(mm_layer_norm_eps, "layer_norm_eps", 1e-5f);
  LOAD_ARG_OR(mm_image_size, "image_size", 224);
  LOAD_ARG_OR(mm_image_patch_size, "patch_size", 14);
  args->mm_head_dim() = args->mm_hidden_size() / args->mm_num_attention_heads();
});

REGISTER_MODEL_ARGS(CLIPImageProcessor, [&] {
  LOAD_ARG_OR(mm_image_do_resize, "do_resize", true);
  LOAD_ARG_OR(mm_image_do_center_crop, "do_center_crop", true);
  LOAD_ARG_OR(mm_image_do_rescale, "do_rescale", true);
  LOAD_ARG_OR(mm_image_do_normalize, "do_normalize", true);
  LOAD_ARG_OR(mm_image_resize_shortest_edge, "size.shortest_edge", 224);
  LOAD_ARG_OR(mm_image_crop_height_size, "crop_size.height", 224);
  LOAD_ARG_OR(mm_image_crop_width_size, "crop_size.width", 224);
  LOAD_ARG_OR(mm_image_resample, "resample", 3);
  LOAD_ARG_OR(mm_image_rescale_factor, "rescale_factor", 1.0 / 255.0);
  LOAD_ARG(mm_image_normalize_mean, "image_mean");
  LOAD_ARG(mm_image_normalize_std, "image_std");
});

}  // namespace xllm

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
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "core/framework/model_context/model_context.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/framework/state_dict/utils.h"
#include "core/layers/common/add_matmul.h"

namespace xllm {

class T5LayerNormImpl final : public torch::nn::Module {
 public:
  explicit T5LayerNormImpl(const ModelContext& context)
      : device_(context.get_tensor_options().device()) {
    const auto& model_args = context.get_model_args();
    int64_t hidden_size = model_args.d_model();
    variance_epsilon_ = model_args.layer_norm_eps();
    auto dtype = context.get_tensor_options().dtype().toScalarType();
    weight_ = register_parameter(
        "weight", torch::ones({hidden_size}).to(device_).to(dtype));
  }

  torch::Tensor forward(torch::Tensor hidden_states) {
    auto variance = hidden_states.to(torch::kFloat32).pow(2).mean(-1, true);
    hidden_states = hidden_states * torch::rsqrt(variance + variance_epsilon_);
    if (weight_.dtype() == torch::kFloat16 ||
        weight_.dtype() == torch::kBFloat16) {
      hidden_states = hidden_states.to(weight_.dtype());
    }
    return weight_ * hidden_states;
  }

  void load_state_dict(const StateDict& state_dict) { LOAD_WEIGHT(weight); }

  void verify_loaded_weights(const std::string& prefix) const {
    CHECK(weight_is_loaded_)
        << "weight is not loaded for " << prefix + "weight";
  }

 private:
  torch::Tensor weight_;
  bool weight_is_loaded_ = false;
  double variance_epsilon_;
  torch::Device device_;
};
TORCH_MODULE(T5LayerNorm);

inline torch::Tensor gelu_new(const torch::Tensor& x) {
  // 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
  const double sqrt_2_over_pi = std::sqrt(2.0 / M_PI);
  return 0.5 * x *
         (1.0 +
          torch::tanh(sqrt_2_over_pi * (x + 0.044715 * torch::pow(x, 3))));
}

class T5DenseInterface : public torch::nn::Module {
 public:
  virtual torch::Tensor forward(const torch::Tensor& hidden_states) = 0;
  virtual void load_state_dict(const StateDict& state_dict) = 0;
  virtual void verify_loaded_weights(const std::string& prefix) const = 0;
};

class T5DenseActDenseImpl final : public T5DenseInterface {
 public:
  explicit T5DenseActDenseImpl(const ModelContext& context) {
    const auto& model_args = context.get_model_args();
    const auto& options = context.get_tensor_options();
    wi_ = register_module("wi",
                          layer::AddMatmul(model_args.d_model(),
                                           model_args.d_ff(),
                                           /*with_bias=*/false,
                                           options));
    wo_ = register_module("wo",
                          layer::AddMatmul(model_args.d_ff(),
                                           model_args.d_model(),
                                           /*with_bias=*/false,
                                           options));

    if (model_args.act_fn() == "relu") {
      act_ = register_module("act", torch::nn::Functional(torch::relu));
    } else if (model_args.act_fn() == "gelu_new") {
      act_ = register_module("act", torch::nn::Functional(gelu_new));
    } else {
      LOG(FATAL) << "Unsupported activation function: " << model_args.act_fn();
    }
  }

  torch::Tensor forward(const torch::Tensor& hidden_states) override {
    torch::Tensor hidden = wi_->forward(hidden_states);
    hidden = act_(hidden);
    hidden = wo_->forward(hidden);
    return hidden;
  }

  void load_state_dict(const StateDict& state_dict) override {
    // wi
    wi_->load_state_dict(state_dict.get_dict_with_prefix("wi."));
    // wo
    wo_->load_state_dict(state_dict.get_dict_with_prefix("wo."));
  }

  void verify_loaded_weights(const std::string& prefix) const override {
    wi_->verify_loaded_weights(prefix + "wi.");
    wo_->verify_loaded_weights(prefix + "wo.");
  }

 private:
  layer::AddMatmul wi_ = nullptr;
  layer::AddMatmul wo_ = nullptr;
  torch::nn::Functional act_ = nullptr;
};

class T5DenseGatedActDenseImpl final : public T5DenseInterface {
 public:
  explicit T5DenseGatedActDenseImpl(const ModelContext& context) {
    const auto& model_args = context.get_model_args();
    const auto& options = context.get_tensor_options();
    wi_0_ = register_module("wi_0",
                            layer::AddMatmul(model_args.d_model(),
                                             model_args.d_ff(),
                                             /*with_bias=*/false,
                                             options));
    wi_1_ = register_module("wi_1",
                            layer::AddMatmul(model_args.d_model(),
                                             model_args.d_ff(),
                                             /*with_bias=*/false,
                                             options));
    wo_ = register_module("wo",
                          layer::AddMatmul(model_args.d_ff(),
                                           model_args.d_model(),
                                           /*with_bias=*/false,
                                           options));

    if (model_args.act_fn() == "relu") {
      act_ = register_module("act", torch::nn::Functional(torch::relu));
    } else if (model_args.act_fn() == "gelu_new") {
      act_ = register_module("act", torch::nn::Functional(gelu_new));
    } else {
      LOG(FATAL) << "Unsupported activation function: " << model_args.act_fn();
    }
  }

  torch::Tensor forward(const torch::Tensor& hidden_states) override {
    torch::Tensor hidden_gelu = act_(wi_0_->forward(hidden_states));
    torch::Tensor hidden_linear = wi_1_->forward(hidden_states);
    torch::Tensor new_hidden_states = hidden_gelu * hidden_linear;
    new_hidden_states = wo_->forward(new_hidden_states);
    return new_hidden_states;
  }

  void load_state_dict(const StateDict& state_dict) override {
    // wi_0
    wi_0_->load_state_dict(state_dict.get_dict_with_prefix("wi_0."));
    // wi_1
    wi_1_->load_state_dict(state_dict.get_dict_with_prefix("wi_1."));
    // wo
    wo_->load_state_dict(state_dict.get_dict_with_prefix("wo."));
  }

  void verify_loaded_weights(const std::string& prefix) const override {
    wi_0_->verify_loaded_weights(prefix + "wi_0.");
    wi_1_->verify_loaded_weights(prefix + "wi_1.");
    wo_->verify_loaded_weights(prefix + "wo.");
  }

 private:
  layer::AddMatmul wi_0_ = nullptr;
  layer::AddMatmul wi_1_ = nullptr;
  layer::AddMatmul wo_ = nullptr;
  torch::nn::Functional act_ = nullptr;
};

class T5LayerFFNImpl final : public torch::nn::Module {
 public:
  explicit T5LayerFFNImpl(const ModelContext& context) {
    const auto& model_args = context.get_model_args();
    layer_norm_ = register_module("layer_norm", T5LayerNorm(context));
    if (model_args.is_gated_act()) {
      dense_relu_dense_ =
          register_module("DenseReluDense",
                          std::make_shared<T5DenseGatedActDenseImpl>(context));
    } else {
      dense_relu_dense_ = register_module(
          "DenseReluDense", std::make_shared<T5DenseActDenseImpl>(context));
    }
  }

  torch::Tensor forward(const torch::Tensor& hidden_states) {
    torch::Tensor forwarded_states = layer_norm_->forward(hidden_states);
    forwarded_states = dense_relu_dense_->forward(forwarded_states);
    torch::Tensor output = hidden_states + forwarded_states;
    return output;
  }

  void load_state_dict(const StateDict& state_dict) {
    dense_relu_dense_->load_state_dict(
        state_dict.get_dict_with_prefix("DenseReluDense."));
    layer_norm_->load_state_dict(
        state_dict.get_dict_with_prefix("layer_norm."));
  }

  void verify_loaded_weights(const std::string& prefix) const {
    dense_relu_dense_->verify_loaded_weights(prefix + "DenseReluDense.");
    layer_norm_->verify_loaded_weights(prefix + "layer_norm.");
  }

 private:
  std::shared_ptr<T5DenseInterface> dense_relu_dense_ = nullptr;
  T5LayerNorm layer_norm_ = nullptr;
};
TORCH_MODULE(T5LayerFFN);

class T5AttentionImpl final : public torch::nn::Module {
 public:
  explicit T5AttentionImpl(const ModelContext& context) {
    const auto& model_args = context.get_model_args();
    const auto& options = context.get_tensor_options();

    n_heads_ = model_args.n_heads();
    key_value_proj_dim_ = model_args.d_kv();
    const int64_t d_model = model_args.d_model();
    relative_attention_num_buckets_ =
        model_args.relative_attention_num_buckets();
    relative_attention_max_distance_ =
        model_args.relative_attention_max_distance();

    inner_dim_ = n_heads_ * key_value_proj_dim_;
    q_ = register_module(
        "q",
        layer::AddMatmul(d_model, inner_dim_, /*with_bias=*/false, options));
    k_ = register_module(
        "k",
        layer::AddMatmul(d_model, inner_dim_, /*with_bias=*/false, options));
    v_ = register_module(
        "v",
        layer::AddMatmul(d_model, inner_dim_, /*with_bias=*/false, options));
    o_ = register_module(
        "o",
        layer::AddMatmul(inner_dim_, d_model, /*with_bias=*/false, options));

    relative_attention_bias_ = register_module(
        "relative_attention_bias",
        torch::nn::Embedding(relative_attention_num_buckets_, n_heads_));
  }

  torch::Tensor forward(
      const torch::Tensor& hidden_states,
      const std::optional<torch::Tensor>& mask = std::nullopt) {
    const int64_t batch_size = hidden_states.size(0);
    const int64_t seq_length = hidden_states.size(1);
    const auto project = [this, &hidden_states, batch_size, seq_length](
                             layer::AddMatmul& projection) {
      return projection->forward(hidden_states)
          .view({batch_size, seq_length, n_heads_, key_value_proj_dim_})
          .transpose(1, 2);
    };
    torch::Tensor query_states = project(q_);
    torch::Tensor key_states = project(k_);
    torch::Tensor value_states = project(v_);
    torch::Tensor scores =
        torch::matmul(query_states, key_states.transpose(3, 2));
    // UMT5 learns a separate relative position bias in every block.
    torch::Tensor position_bias = compute_bias(seq_length, scores.device());
    if (mask.has_value() && mask->numel() > 0) {
      position_bias = position_bias + mask->slice(-1, 0, seq_length);
    }
    scores += position_bias;
    torch::Tensor attn_weights =
        torch::softmax(scores.to(torch::kFloat), -1).to(scores.dtype());
    torch::Tensor attn_output = torch::matmul(attn_weights, value_states);
    return o_->forward(attn_output.transpose(1, 2).contiguous().view(
        {batch_size, seq_length, inner_dim_}));
  }

  void load_state_dict(const StateDict& state_dict) {
    q_->load_state_dict(state_dict.get_dict_with_prefix("q."));
    k_->load_state_dict(state_dict.get_dict_with_prefix("k."));
    v_->load_state_dict(state_dict.get_dict_with_prefix("v."));
    o_->load_state_dict(state_dict.get_dict_with_prefix("o."));
    weight::load_weight(state_dict,
                        "relative_attention_bias.weight",
                        relative_attention_bias_->weight,
                        is_relative_attention_bias_loaded_);
  }

  void verify_loaded_weights(const std::string& prefix) const {
    q_->verify_loaded_weights(prefix + "q.");
    k_->verify_loaded_weights(prefix + "k.");
    v_->verify_loaded_weights(prefix + "v.");
    o_->verify_loaded_weights(prefix + "o.");
    CHECK(is_relative_attention_bias_loaded_)
        << "weight is not loaded for "
        << prefix + "relative_attention_bias.weight";
  }

 private:
  torch::Tensor relative_position_bucket(
      const torch::Tensor& relative_position) const {
    const int64_t num_buckets = relative_attention_num_buckets_ / 2;
    const int64_t max_distance = relative_attention_max_distance_;
    torch::Tensor relative_buckets =
        (relative_position > 0).to(torch::kLong) * num_buckets;
    torch::Tensor distance = torch::abs(relative_position);
    const int64_t max_exact = num_buckets / 2;
    torch::Tensor is_small = distance < max_exact;
    auto relative_position_float = distance.to(torch::kFloat);
    const float max_exact_float = static_cast<float>(max_exact);
    const float max_distance_float = static_cast<float>(max_distance);
    torch::Tensor relative_position_if_large =
        max_exact + (torch::log(relative_position_float / max_exact_float) /
                     std::log(max_distance_float / max_exact_float) *
                     (num_buckets - max_exact))
                        .to(torch::kLong);
    relative_position_if_large = torch::min(
        relative_position_if_large,
        torch::full_like(
            relative_position_if_large, num_buckets - 1, torch::kLong));
    relative_buckets +=
        torch::where(is_small, distance, relative_position_if_large);
    return relative_buckets;
  }

  torch::Tensor compute_bias(int64_t seq_length, torch::Device device) {
    torch::Tensor positions =
        torch::arange(seq_length, torch::dtype(torch::kLong).device(device));
    torch::Tensor buckets = relative_position_bucket(positions.unsqueeze(0) -
                                                     positions.unsqueeze(1));
    return relative_attention_bias_->forward(buckets)
        .permute({2, 0, 1})
        .unsqueeze(0);
  }

  int64_t relative_attention_num_buckets_;
  int64_t relative_attention_max_distance_;
  int64_t key_value_proj_dim_;
  int64_t n_heads_;
  int64_t inner_dim_;
  layer::AddMatmul q_ = nullptr;
  layer::AddMatmul k_ = nullptr;
  layer::AddMatmul v_ = nullptr;
  layer::AddMatmul o_ = nullptr;
  torch::nn::Embedding relative_attention_bias_ = nullptr;
  bool is_relative_attention_bias_loaded_ = false;
};
TORCH_MODULE(T5Attention);

}  // namespace xllm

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

#include "compressor.h"

#include <glog/logging.h>

#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "kernels/ops_api.h"

namespace xllm {
namespace layer {

namespace {

torch::Tensor get_first_defined_tensor(const StateDict& state_dict,
                                       const std::vector<std::string>& names) {
  for (const auto& name : names) {
    auto tensor = state_dict.get_tensor(name);
    if (tensor.defined()) {
      return tensor;
    }
  }
  return torch::Tensor();
}

}  // namespace

CompressorImpl::CompressorImpl(int64_t compress_ratio,
                               int64_t head_dim,
                               int64_t rope_head_dim,
                               double norm_eps,
                               const torch::TensorOptions& options)
    : compress_ratio_(compress_ratio),
      head_dim_(head_dim),
      rope_head_dim_(rope_head_dim),
      eps_(norm_eps),
      options_(options) {}

torch::Tensor CompressorImpl::forward(
    const DSAMetadata& attn_metadata,
    torch::Tensor hidden_states,
    std::tuple<torch::Tensor, torch::Tensor>& kv_states,
    std::tuple<torch::Tensor, torch::Tensor>& block_tables,
    const torch::Tensor& compressed_sin,
    const torch::Tensor& compressed_cos,
    torch::Tensor actual_seq_lengths_query) {
  auto [kv_state, score_state] = kv_states;
  auto [kv_block_table, score_block_table] = block_tables;

  const int64_t sin_last_dim = compressed_sin.size(compressed_sin.dim() - 1);
  const int64_t cos_last_dim = compressed_cos.size(compressed_cos.dim() - 1);

  // DSA metadata stores half-width rotary tables for the compressor rope head
  // dim. The Python adapter expands [T, rope_dim / 2] to [T, rope_dim] before
  // invoking the compressor kernel; perform the same expansion here so native
  // and Python pass identical kernel inputs.
  torch::Tensor rope_sin = compressed_sin.view({-1, sin_last_dim});
  torch::Tensor rope_cos = compressed_cos.view({-1, cos_last_dim});
  if (rope_head_dim_ > 0 && sin_last_dim * 2 == rope_head_dim_) {
    rope_sin = rope_sin.repeat_interleave(2, /*dim=*/-1);
    rope_cos = rope_cos.repeat_interleave(2, /*dim=*/-1);
  }
  // Python converts only the kernel-visible RoPE tensors to the same device,
  // BF16 dtype and contiguous layout as the hidden-state input. Keep the native
  // adapter identical before invoking the ACLNN compressor.
  rope_sin = rope_sin.to(hidden_states.options()).contiguous();
  rope_cos = rope_cos.to(hidden_states.options()).contiguous();

  xllm::kernel::CompressorParams params;
  params.x = std::move(hidden_states);
  params.wkv = cmp_wkv_;
  params.wgate = cmp_wgate_;
  params.kv_state = kv_state;
  params.score_state = score_state;
  params.ape = cmp_ape_;
  params.norm_weight = cmp_norm_;
  params.rope_sin = rope_sin;
  params.rope_cos = rope_cos;
  params.kv_block_table = c10::optional<torch::Tensor>(kv_block_table);
  params.score_block_table = c10::optional<torch::Tensor>(score_block_table);
  params.cu_seqlens = c10::optional<torch::Tensor>(actual_seq_lengths_query);
  params.start_pos = c10::optional<torch::Tensor>(attn_metadata.start_pos);
  params.rope_head_dim = rope_head_dim_;
  params.cmp_ratio = compress_ratio_;
  params.coff = compress_ratio_ == 4 ? 2 : 1;
  params.norm_eps = eps_;
  params.rotary_mode = 2;

  return std::get<0>(xllm::kernel::compressor(params));
}

void CompressorImpl::load_state_dict(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }
  last_load_prefix_ = std::string(state_dict.prefix());

  auto wkv = get_first_defined_tensor(state_dict,
                                      {"wkv.weight",
                                       "wkv",
                                       "wkv.linear.weight",
                                       "wkv_proj.weight",
                                       "kv_proj.weight"});
  if (!wkv.defined()) {
    // Compatibility fallback: some checkpoints split compressor projection
    // into wk / wv and can be merged along output dim.
    const auto wk = get_first_defined_tensor(
        state_dict, {"wk.weight", "wk", "k_proj.weight"});
    const auto wv = get_first_defined_tensor(
        state_dict, {"wv.weight", "wv", "v_proj.weight"});
    if (wk.defined() && wv.defined()) {
      wkv = torch::cat({wk, wv}, /*dim=*/0);
    }
  }

  const auto wgate = get_first_defined_tensor(state_dict,
                                              {"wgate.weight",
                                               "wgate",
                                               "wgate.linear.weight",
                                               "gate.weight",
                                               "score_proj.weight"});
  const auto norm = get_first_defined_tensor(
      state_dict,
      {"norm.weight", "norm", "layer_norm.weight", "rms_norm.weight"});
  auto ape = get_first_defined_tensor(
      state_dict, {"ape", "ape.weight", "position_bias", "rope_bias"});

  if (!wkv.defined() && !wgate.defined() && !norm.defined() && !ape.defined()) {
    // In multi-file checkpoints each call may contain only part of weights.
    return;
  }

  auto coff = compress_ratio_ == 4 ? 2 : 1;

  if (wkv.defined()) {
    cmp_wkv_ = wkv.to(options_);
  }
  if (wgate.defined()) {
    cmp_wgate_ = wgate.to(options_);
  }
  if (norm.defined()) {
    cmp_norm_ = norm.to(options_);
  }
  if (ape.defined()) {
    CHECK_EQ(ape.dim(), 2) << "ape weight dim should be 2, but got "
                           << ape.dim();
    CHECK_EQ(ape.size(0), compress_ratio_)
        << "ape weight size mismatch on dim0, expected " << compress_ratio_
        << " but got " << ape.size(0);
    CHECK_EQ(ape.size(1), coff * head_dim_)
        << "ape weight size mismatch on dim1, expected " << (coff * head_dim_)
        << " but got " << ape.size(1);
    cmp_ape_ = ape.to(options_.dtype(torch::kFloat32));
  }
}

void CompressorImpl::verify_loaded_weights() const {
  CHECK(cmp_wkv_.defined() && cmp_wgate_.defined() && cmp_norm_.defined() &&
        cmp_ape_.defined())
      << "Compressor weights are incomplete, prefix="
      << (last_load_prefix_.empty() ? "<unknown>" : last_load_prefix_)
      << ", loaded={wkv:" << cmp_wkv_.defined()
      << ", wgate:" << cmp_wgate_.defined() << ", norm:" << cmp_norm_.defined()
      << ", ape:" << cmp_ape_.defined() << "}";
}

}  // namespace layer
}  // namespace xllm

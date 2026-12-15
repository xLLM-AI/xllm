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

#include "layers/npu_torch/deepseek_v4_indexer.h"

#include <glog/logging.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>

#include "core/layers/npu_torch/deepseek_v4_cp_context.h"
#include "core/util/linalg.h"
#include "kernels/ops_api.h"
#include "xllm/core/kernels/npu/xllm_ops/xllm_ops_api.h"

namespace xllm {
namespace layer {
namespace {

torch::Tensor rotate_activation_with_hadamard(const torch::Tensor& x,
                                              const torch::Tensor& hadamard,
                                              double scale) {
  auto out = util::hadamard_transform(x, hadamard);
  if (scale != 1.0) {
    out = out * scale;
  }
  return out;
}

void write_index_cache(torch::Tensor& index_cache,
                       torch::Tensor& scale_cache,
                       const torch::Tensor& slot_mapping,
                       const torch::Tensor& quantized,
                       const torch::Tensor& scale) {
  if (!slot_mapping.defined() || slot_mapping.numel() == 0) {
    return;
  }

  const int64_t head_dim = quantized.size(/*dim=*/-1);
  const int64_t num_updates = std::min(slot_mapping.numel(), scale.numel());
  auto slots = slot_mapping.reshape(/*shape=*/{-1})
                   .slice(/*dim=*/0, /*start=*/0, /*end=*/num_updates)
                   .to(/*dtype=*/torch::kLong)
                   .to(index_cache.device());
  auto quantized_updates =
      quantized.reshape({-1, head_dim})
          .slice(/*dim=*/0, /*start=*/0, /*end=*/num_updates);
  auto scale_updates = scale.reshape(/*shape=*/{-1, 1})
                           .slice(/*dim=*/0, /*start=*/0, /*end=*/num_updates);
  auto flat_index_cache = index_cache.view({-1, head_dim});
  auto flat_scale_cache = scale_cache.view(/*size=*/{-1, 1});

  // Same fail-safe routing as scatter_by_slot in
  // deepseek_sparse_attention.cpp: invalid slots (negative padding or
  // >= cache_rows) go to the reserved padding row 0 instead of being clamped
  // onto a real row. ScatterNdUpdateV2 dedups duplicate indices, so clamping
  // to cache_rows - 1 could let an invalid write replace a legal one. Row 0
  // belongs to BlockManager's reserved padding block and no legal slot targets
  // it.
  const int64_t cache_rows = flat_index_cache.size(0);
  CHECK_GT(cache_rows, 0) << "write_index_cache requires cache rows > 0, cache "
                          << index_cache.sizes();
  auto valid_slots = slots.ge(0).logical_and(slots.lt(cache_rows));
  auto safe_slots = torch::where(valid_slots, slots, torch::zeros_like(slots));
  auto safe_indices = safe_slots.reshape(/*shape=*/{-1, 1});
  auto old_index_values = flat_index_cache.index_select(/*dim=*/0, safe_slots);
  auto safe_index_values = torch::where(
      valid_slots.unsqueeze(1), quantized_updates, old_index_values);
  auto old_scale_values = flat_scale_cache.index_select(/*dim=*/0, safe_slots);
  auto safe_scale_values =
      torch::where(valid_slots.unsqueeze(1), scale_updates, old_scale_values);
  xllm::kernel::npu::scatter_nd_update(
      flat_index_cache, safe_indices, safe_index_values);
  xllm::kernel::npu::scatter_nd_update(
      flat_scale_cache, safe_indices, safe_scale_values);
}

std::tuple<torch::Tensor, torch::Tensor> dynamic_quant_int8(
    const torch::Tensor& input) {
  xllm::kernel::NpuQuantizeParams params{.input = input};
  auto [quantized, scale] = xllm::kernel::dynamic_quant(params);
  return {std::move(quantized), scale.value().to(/*dtype=*/torch::kFloat16)};
}

}  // namespace

DeepseekV4IndexerImpl::DeepseekV4IndexerImpl(
    int64_t dim,
    int64_t index_n_heads,
    int64_t index_head_dim,
    int64_t rope_head_dim,
    int64_t index_topk,
    int64_t q_lora_rank,
    double norm_eps,
    const QuantArgs& quant_args,
    const torch::TensorOptions& options)
    : n_heads_(index_n_heads),
      head_dim_(index_head_dim),
      rope_head_dim_(rope_head_dim),
      index_topk_(index_topk) {
  CHECK(dim > 0) << "DeepseekV4Indexer: dim must be > 0";
  CHECK(q_lora_rank > 0) << "DeepseekV4Indexer: q_lora_rank must be > 0";
  CHECK_LE(rope_head_dim_, head_dim_)
      << "DeepSeek-V4 indexer RoPE dimension exceeds its head dimension";

  wq_b_ = register_module("wq_b",
                          ReplicatedLinear(q_lora_rank,
                                           n_heads_ * head_dim_,
                                           /*bias=*/false,
                                           quant_args,
                                           options));

  weights_proj_ = register_module("weights_proj",
                                  ReplicatedLinear(dim,
                                                   n_heads_,
                                                   /*bias=*/false,
                                                   quant_args,
                                                   options));

  compressor_ = register_module(
      /*name=*/"compressor",
      Compressor(
          /*compress_ratio=*/4, head_dim_, rope_head_dim_, norm_eps, options));

  hadamard_scale_ = std::pow(static_cast<double>(head_dim_), -0.5);
  indexer_softmax_mul_head_dim_sqrt_ =
      hadamard_scale_ *
      std::pow(static_cast<double>(n_heads_), /*exponent=*/-0.5);

  const auto padded_head_dim =
      static_cast<int64_t>(std::bit_ceil(static_cast<uint64_t>(head_dim_)));
  hadamard_matrix_ =
      util::create_hadamard_matrix(padded_head_dim,
                                   options.dtype().toScalarType(),
                                   options.device(),
                                   /*normalize=*/false);
}

torch::Tensor DeepseekV4IndexerImpl::select_qli(
    const torch::Tensor& x,
    const torch::Tensor& qr,
    std::optional<torch::Tensor> qr_pertoken_scale,
    torch::Tensor& index_cache,
    torch::Tensor& quant_index_cache,
    const DSAMetadata& attn_metadata,
    const torch::Tensor& block_table,
    const torch::Tensor& slot_mapping,
    std::tuple<torch::Tensor, torch::Tensor>& compressor_states,
    std::tuple<torch::Tensor, torch::Tensor>& compressor_block_tables,
    const torch::Tensor& x_kv) {
  CHECK(qr.defined()) << "DeepseekV4Indexer::select_qli: qr is undefined";
  torch::Tensor q;
  if (wq_b_->uses_w8a8_dynamic_quant() && qr_pertoken_scale &&
      qr_pertoken_scale->defined()) {
    xllm::kernel::QuantMatmulParams params;
    params.x1 = qr;
    params.x2 = wq_b_->weight();
    params.transpose2 = true;
    params.scale = wq_b_->w8a8_dynamic_weight_scale();
    params.pertoken_scale = std::move(qr_pertoken_scale);
    params.bias = wq_b_->bias();
    params.output_dtype = wq_b_->output_dtype();
    q = xllm::kernel::quant_matmul(params);
  } else {
    q = wq_b_->forward(qr);
  }
  q = q.view({q.size(/*dim=*/0), n_heads_, head_dim_});
  const auto& cos = attn_metadata.cos;
  const auto& sin = attn_metadata.sin;
  if (rope_head_dim_ > 0 && cos.defined() && sin.defined()) {
    CHECK(cos.dim() == 2 && sin.dim() == 2);
    const int64_t num_tokens = q.size(/*dim=*/0);
    CHECK(cos.size(/*dim=*/0) == num_tokens &&
          sin.size(/*dim=*/0) == num_tokens);
    CHECK(cos.size(/*dim=*/1) == rope_head_dim_ &&
          sin.size(/*dim=*/1) == rope_head_dim_);
    xllm::kernel::NpuInplacePartialRotaryMulParams rope_params;
    rope_params.x = q.unsqueeze(/*dim=*/1);
    rope_params.r1 = cos.view({num_tokens, 1, 1, rope_head_dim_});
    rope_params.r2 = sin.view({num_tokens, 1, 1, rope_head_dim_});
    rope_params.rotary_mode = "interleave";
    rope_params.partial_slice = {head_dim_ - rope_head_dim_, head_dim_};
    xllm::kernel::npu_inplace_partial_rotary_mul(rope_params);
  }
  const auto& hadamard = attn_metadata.hadamard.defined()
                             ? attn_metadata.hadamard
                             : hadamard_matrix_;
  q = rotate_activation_with_hadamard(q, hadamard, hadamard_scale_);

  const bool cp_enabled = x_kv.defined();
  auto kv_source = cp_enabled ? x_kv : x;
  const auto& query_cu_seq_lens = attn_metadata.actual_seq_lengths_query;
  const auto& compress_cu_seq_lens =
      cp_enabled ? attn_metadata.v4_cp_context->global_q_cu_seq_lens
                 : query_cu_seq_lens;
  auto compressed_sin = attn_metadata.c4_sin;
  auto compressed_cos = attn_metadata.c4_cos;
  auto kv = compressor_->forward(attn_metadata,
                                 kv_source,
                                 compressor_states,
                                 compressor_block_tables,
                                 compressed_sin,
                                 compressed_cos,
                                 compress_cu_seq_lens);
  const bool has_kv = kv.numel() > 0;
  if (has_kv) {
    kv = rotate_activation_with_hadamard(kv, hadamard, hadamard_scale_);
  }

  auto weights = weights_proj_->forward(x) * indexer_softmax_mul_head_dim_sqrt_;
  auto [q_quant, q_scale] = dynamic_quant_int8(q);
  if (has_kv) {
    auto [kv_quant, kv_scale] = dynamic_quant_int8(kv);
    write_index_cache(
        index_cache, quant_index_cache, slot_mapping, kv_quant, kv_scale);
  }

  const auto query_seq_lens =
      query_cu_seq_lens.size(/*dim=*/0) > 1
          ? query_cu_seq_lens.slice(/*dim=*/0, /*start=*/1)
          : query_cu_seq_lens;
  xllm::kernel::QuantLightningIndexerParams qli_params{
      .query = q_quant,
      .key = index_cache,
      .weights = weights.to(/*dtype=*/torch::kFloat16),
      .query_dequant_scale = q_scale,
      .key_dequant_scale = quant_index_cache,
      .actual_seq_lengths_query = query_seq_lens,
      .actual_seq_lengths_key = attn_metadata.actual_seq_lengths_kv,
      .block_table = block_table,
      .metadata = attn_metadata.qli_metadata,
      .sparse_count = index_topk_,
      .cmp_ratio = 4,
  };
  return xllm::kernel::quant_lightning_indexer(qli_params);
}

void DeepseekV4IndexerImpl::load_state_dict(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }

  wq_b_->load_state_dict(state_dict.get_dict_with_prefix("wq_b."));
  weights_proj_->load_state_dict(
      state_dict.get_dict_with_prefix("weights_proj."));
  compressor_->load_state_dict(state_dict.get_dict_with_prefix("compressor."));
}

void DeepseekV4IndexerImpl::verify_loaded_weights() const {
  compressor_->verify_loaded_weights();
}

}  // namespace layer
}  // namespace xllm

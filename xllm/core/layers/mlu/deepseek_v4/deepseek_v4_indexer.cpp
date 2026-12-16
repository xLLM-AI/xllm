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

#include "layers/mlu/deepseek_v4/deepseek_v4_indexer.h"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

#include "common/global_flags.h"
#include "core/util/linalg.h"
#include "kernels/ops_api.h"

namespace {

constexpr int64_t kCompressRatio = 4;

void apply_last_dim_rope(torch::Tensor& tensor,
                         const torch::Tensor& sin_table,
                         const torch::Tensor& cos_table,
                         const torch::Tensor& input_positions,
                         int64_t rope_dim) {
  if (rope_dim == 0 || tensor.numel() == 0) {
    return;
  }
  torch::Tensor rope_part =
      tensor.slice(/*dim=*/-1, /*start=*/tensor.size(-1) - rope_dim);
  xllm::kernel::RotaryParams params;
  params.q = rope_part;
  params.k = torch::Tensor();
  params.sin = sin_table;
  params.cos = cos_table;
  params.position_ids = input_positions;
  params.cu_query_lens = std::nullopt;
  params.interleaved = true;
  params.discrete = true;
  params.dynamic_ntk = false;
  params.max_query_len = tensor.size(0);
  xllm::kernel::apply_rotary(params);
}

torch::Tensor gather_c4_cache(torch::Tensor& index_cache,
                              const torch::Tensor& block_table,
                              const torch::Tensor& c4_seq_lens,
                              int64_t total_c4_len,
                              int64_t max_c4_len) {
  torch::Tensor dense =
      torch::empty({total_c4_len, index_cache.size(-1)},
                   index_cache.options().dtype(index_cache.scalar_type()));
  if (total_c4_len == 0) {
    return dense;
  }

  xllm::kernel::ReshapeFromCacheParams params;
  params.key = dense.unsqueeze(1);
  params.value = std::nullopt;
  params.key_cache = index_cache;
  params.value_cache = std::nullopt;
  params.context_lengths = c4_seq_lens;
  params.max_context_len = max_c4_len;
  params.block_tables = block_table;
  params.context_seq_offset = std::nullopt;
  params.cache_seq_offset = std::nullopt;
  xllm::kernel::reshape_from_cache(params);
  return dense;
}

}  // namespace

namespace xllm {
namespace layer {

DeepseekV4IndexerImpl::DeepseekV4IndexerImpl(
    int64_t dim,
    int64_t index_n_heads,
    int64_t index_head_dim,
    int64_t rope_head_dim,
    int64_t index_topk,
    int64_t q_lora_rank,
    double norm_eps,
    const torch::TensorOptions& options,
    const ModelArgs& args,
    const QuantArgs& quant_args)
    : dim_(dim),
      n_heads_(index_n_heads),
      head_dim_(index_head_dim),
      rope_head_dim_(rope_head_dim),
      index_topk_(index_topk),
      q_lora_rank_(q_lora_rank),
      softmax_scale_(static_cast<float>(
          std::pow(static_cast<double>(index_head_dim), -0.5) *
          std::pow(static_cast<double>(index_n_heads), -0.5))) {
  wq_b_ = register_module("wq_b",
                          ReplicatedLinear(q_lora_rank_,
                                           n_heads_ * head_dim_,
                                           /*bias=*/false,
                                           quant_args,
                                           options));
  weights_proj_ = register_module("weights_proj",
                                  ReplicatedLinear(dim_,
                                                   n_heads_,
                                                   /*bias=*/false,
                                                   quant_args,
                                                   options));
  compressor_ = register_module("compressor",
                                Compressor(kCompressRatio,
                                           dim_,
                                           head_dim_,
                                           rope_head_dim_,
                                           /*rotate=*/true,
                                           norm_eps,
                                           options,
                                           args,
                                           quant_args));

  const double log_dim = std::ceil(std::log2(static_cast<double>(head_dim_)));
  const int64_t padded_dim =
      static_cast<int64_t>(1ull << static_cast<uint64_t>(log_dim));
  hadamard_matrix_ = util::create_hadamard_matrix(padded_dim,
                                                  torch::kFloat32,
                                                  torch::Device(torch::kCPU),
                                                  /*normalize=*/true);
  hadamard_matrix_ =
      hadamard_matrix_.to(options.device(), options.dtype().toScalarType());
}

torch::Tensor DeepseekV4IndexerImpl::preprocess_q(
    const torch::Tensor& qr,
    const AttentionMetadata& attn_metadata) {
  const DSAMetadata& dsa = *attn_metadata.dsa_metadata;
  if (!attn_metadata.is_prefill() && !attn_metadata.is_chunked_prefill()) {
    torch::Tensor output =
        torch::empty({qr.size(0), n_heads_, head_dim_}, qr.options());
    torch::Tensor weight =
        wq_b_->weight().view({n_heads_, head_dim_, q_lora_rank_});
    CHECK_EQ(weight.scalar_type(), qr.scalar_type())
        << "DeepSeek V4 indexer wq_b must remain unquantized";
    xllm::kernel::FusedIndexerQParams params;
    params.input_q = qr;
    params.output = output;
    params.output_scale = std::nullopt;
    params.w_q = weight;
    params.w_q_scale = std::nullopt;
    params.hadamard_matrix = hadamard_matrix_;
    params.sin = dsa.compressed_sin_table;
    params.cos = dsa.compressed_cos_table;
    params.position_id = dsa.input_positions;
    params.quant_mode = "none";
    params.interleaved = true;
    params.rope_at_front = false;
    xllm::kernel::fused_indexer_q(params);
    return output;
  }

  torch::Tensor q = wq_b_->forward(qr).view({qr.size(0), n_heads_, head_dim_});
  apply_last_dim_rope(q,
                      dsa.compressed_sin_table,
                      dsa.compressed_cos_table,
                      dsa.input_positions,
                      rope_head_dim_);
  q = util::rotate_activation(q, hadamard_matrix_);
  return q;
}

std::tuple<torch::Tensor, torch::Tensor> DeepseekV4IndexerImpl::select_topk(
    torch::Tensor q,
    torch::Tensor weights,
    const torch::Tensor& current_kv,
    torch::Tensor& index_cache,
    const AttentionMetadata& attn_metadata,
    const DeepseekV4IndexerCacheRefs& cache_refs) {
  const DSAMetadata& dsa = *attn_metadata.dsa_metadata;
  const auto options =
      cache_refs.index_block_table.options().dtype(/*dtype=*/torch::kInt32);
  const auto num_tokens = q.size(/*dim=*/0);
  auto new_block_tables =
      torch::full({num_tokens, index_topk_}, /*fill_value=*/-1, options);
  auto new_context_lens = torch::zeros({num_tokens}, options);
  if (dsa.index_total_c4_len == 0) {
    return {new_block_tables, new_context_lens};
  }

  kernel::MaskedIndexerSelectPagedKVParams params;
  if (attn_metadata.is_prefill() || attn_metadata.is_chunked_prefill()) {
    params.query = std::move(q);
    params.weights = std::move(weights);
    params.k_cache = attn_metadata.is_chunked_prefill()
                         ? gather_c4_cache(index_cache,
                                           cache_refs.index_block_table,
                                           dsa.index_c4_seq_lens,
                                           dsa.index_total_c4_len,
                                           dsa.index_max_c4_len)
                         : current_kv;
    params.cu_seq_q_lens = attn_metadata.q_cu_seq_lens.contiguous();
    params.cu_seq_k_lens = attn_metadata.kv_cu_seq_lens.contiguous();
    params.sparse_block_table = new_block_tables;
  } else {
    const auto batch_size = attn_metadata.kv_seq_lens.size(/*dim=*/0);
    const auto seq_len = num_tokens / batch_size;
    params.query = q.view({batch_size, seq_len, n_heads_, head_dim_});
    params.weights = weights.view({batch_size, seq_len, n_heads_});
    params.k_cache = index_cache;
    params.k_context_lens = attn_metadata.kv_seq_lens.contiguous();
    params.sparse_block_table =
        new_block_tables.view({batch_size, seq_len, index_topk_});
  }
  params.kv_cache_block_table = cache_refs.index_block_table;
  params.kv_cache_block_size = index_cache.size(2);
  params.softmax_scale = softmax_scale_;
  params.sparse_context_lens = new_context_lens;
  params.compress_ratio = kCompressRatio;
  xllm::kernel::masked_indexer_select_paged_kv(params);

  return {new_block_tables, new_context_lens};
}

std::tuple<torch::Tensor, torch::Tensor> DeepseekV4IndexerImpl::forward(
    const torch::Tensor& x,
    const torch::Tensor& qr,
    torch::Tensor& index_cache,
    torch::Tensor& compress_index_state,
    const AttentionMetadata& attn_metadata,
    const DeepseekV4IndexerCacheRefs& cache_refs,
    std::optional<torch::Tensor> projected_weights,
    std::optional<torch::Tensor> projected_kv,
    std::optional<torch::Tensor> projected_score) {
  torch::Tensor q = preprocess_q(qr, attn_metadata);
  torch::Tensor hidden_states = x;
  const auto& dsa = *attn_metadata.dsa_metadata;
  torch::Tensor current_kv =
      compressor_->forward(attn_metadata,
                           hidden_states,
                           index_cache,
                           cache_refs.index_slot_mapping,
                           compress_index_state,
                           cache_refs.index_state_block_table,
                           dsa.compressed_sin_table,
                           dsa.compressed_cos_table,
                           projected_kv,
                           projected_score);
  torch::Tensor weights =
      projected_weights ? *projected_weights : weights_proj_->forward(x);
  return select_topk(std::move(q),
                     std::move(weights),
                     current_kv,
                     index_cache,
                     attn_metadata,
                     cache_refs);
}

void DeepseekV4IndexerImpl::load_state_dict(const StateDict& state_dict,
                                            bool skip_proj_weights) {
  if (state_dict.size() == 0) {
    return;
  }
  // wq_b_ projects qr (not hidden), so it never participates in the attention
  // layer's fused GEMM and must always be loaded. Only weights_proj_ (hidden
  // -> n_heads) is skipped when its weights have been merged into the fused
  // projection.
  wq_b_->load_state_dict(state_dict.get_dict_with_prefix("wq_b."));
  if (!skip_proj_weights) {
    weights_proj_->load_state_dict(
        state_dict.get_dict_with_prefix("weights_proj."));
  }
  compressor_->load_state_dict(state_dict.get_dict_with_prefix("compressor."),
                               /*skip_proj_weights=*/skip_proj_weights);
}

}  // namespace layer
}  // namespace xllm

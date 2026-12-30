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

#include <torch/types.h>

#include <tuple>
#include <vector>

#include "core/kernels/npu/paged_attention_tiling_layout.h"

namespace xllm::kernel::npu::tilelang {

// Public TileLang kernel APIs exported to the xLLM NPU runtime.

// Verify greedy token IDs without changing input layouts. Each input is int32
// or int64 with values representable as int32. The device kernel converts int64
// IDs in UB; the output is int32. Inputs are on the same NPU:
// draft/target [batch, width], bonus [batch, 1].
// The first rejected position holds the target token as its replacement;
// every later position (including the bonus slot) is -1.
torch::Tensor greedy_prefix_verify(const torch::Tensor& draft,
                                   const torch::Tensor& target,
                                   const torch::Tensor& bonus);

// Take the first token from each row of an existing row-major int32 verify
// buffer and pack it with `spec_width - 1` proposer columns into graph-owned
// row-major int32 storage on the current NPU stream. `spec_width` equals
// draft_tokens.size() + 1; compiled variants currently cover widths 4, 5 and 6
// (MTP depths 3, 4 and 5). Each draft source is contiguous int64 [batch], and
// persistent_tokens is updated in place. The batch-1 variant performs an
// eight-int32 vector store and clears its unused tail, so the destination must
// provide at least eight elements.
void pack_uniform_decode_tokens(
    const torch::Tensor& base_tokens,
    const std::vector<torch::Tensor>& next_tokens_by_step,
    torch::Tensor& persistent_tokens);

bool has_uniform_decode_token_packing(int32_t q_len);

void decode_paged_attention_tiling_update(
    const torch::Tensor& src_kv_seq_lens,
    torch::Tensor& tiling_data,
    const PagedAttentionTilingLayout& layout,
    int32_t max_kv_seq_len);

bool can_apply_token_bitmask_inplace(const torch::Tensor& logits,
                                     const torch::Tensor& bitmask);

// Apply [rows, ceil(vocab / 32)] packed allowed-token words to logits in place.
// Invalid inputs trigger CHECK failures; callers should use the predicate when
// an ATen fallback is available.
void apply_token_bitmask_inplace(torch::Tensor& logits,
                                 const torch::Tensor& bitmask);

// Build merged mRoPE gather offsets for split_qkv_rmsnorm_mrope.
torch::Tensor build_split_qkv_rmsnorm_mrope_gather_pattern(
    int64_t rope_dim,
    const std::vector<int64_t>& mrope_section,
    bool is_interleaved,
    const torch::Device& device);

// Split fused [Q|K|V|G], apply q/k RMSNorm + mRoPE, and return
// (q, k, v, gate) on NPU.
//
// qkvg: [T, q_size + kv_size + kv_size + q_size] in Q | K | V | G layout.
// cos_sin: [T, 3 * rope_dim] with row layout
// [t_cos|t_sin|h_cos|h_sin|w_cos|w_sin].
// gather_pattern: merged gather offsets built by
// build_split_qkv_rmsnorm_mrope_gather_pattern(...).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
split_qkv_rmsnorm_mrope(const torch::Tensor& qkvg,
                        const torch::Tensor& q_weight,
                        const torch::Tensor& k_weight,
                        const torch::Tensor& cos_sin,
                        const torch::Tensor& gather_pattern,
                        float eps,
                        int64_t num_q_heads,
                        int64_t num_kv_heads,
                        int64_t head_size);

bool has_split_qkv_rmsnorm_mrope_specialization(int64_t num_q_heads,
                                                int64_t num_kv_heads,
                                                int64_t head_size);

}  // namespace xllm::kernel::npu::tilelang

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

#ifdef TORCH_HIGHER_THAN_PTA6
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#else
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#endif

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "csrc/npu/aclnn/aclnn_ops.h"
#include "csrc/npu/sampling.h"
#include "csrc/npu/sparse_flash_mla_swa.h"

namespace xllm::kernel::npu {
inline constexpr int64_t kDsaMetadataBufferElements = 1024;

namespace op_infer {
constexpr int32_t N = 32;
// npu tensor max size
constexpr int32_t SIZE = 8;
constexpr int32_t INT4_NUMS_IN_INT32_SPACE = 8;
constexpr int32_t NPU_NSA_COMPRESS_INPUT_DIM_SECOND = 1;
constexpr int32_t NPU_NSA_COMPRESS_INPUT_DIM_THIRD = 2;
constexpr int32_t DIM_0 = 0;
constexpr int32_t DIM_1 = 1;
constexpr int32_t DIM_2 = 2;
constexpr int32_t DIM_3 = 3;
}  // namespace op_infer

torch::Tensor grouped_matmul_out(const torch::Tensor& x,
                                 const torch::Tensor& weight,
                                 const torch::Tensor& scale,
                                 const torch::Tensor& per_token_scale,
                                 const torch::Tensor& group_list,
                                 int64_t split_item,
                                 int64_t group_type,
                                 int64_t group_list_type,
                                 torch::Tensor& output);

std::tuple<torch::Tensor, torch::Tensor> moe_grouped_matmul_swiglu_quant(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const torch::Tensor& x_scale,
    const torch::Tensor& group_list);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
moe_init_routing_v3(const torch::Tensor& x,
                    const torch::Tensor& expert_idx,
                    int64_t active_num,
                    int64_t expert_num,
                    torch::IntArrayRef active_expert_range,
                    int64_t quant_mode);

torch::Tensor quantize_per_tensor(const torch::Tensor& self,
                                  const torch::Tensor& scales,
                                  const torch::Tensor& zero_points,
                                  at::ScalarType dtype,
                                  int64_t axis);

std::tuple<torch::Tensor, torch::Tensor> dequant_swiglu_quant(
    const torch::Tensor& x,
    const std::optional<torch::Tensor>& weight_scale,
    const std::optional<torch::Tensor>& activation_scale,
    const std::optional<torch::Tensor>& bias,
    const std::optional<torch::Tensor>& quant_scale,
    const std::optional<torch::Tensor>& quant_offset,
    const std::optional<torch::Tensor>& group_index,
    bool activate_left,
    int64_t quant_mode,
    int64_t swiglu_mode,
    double clamp_limit,
    double glu_alpha,
    double glu_bias);

std::tuple<torch::Tensor, torch::Tensor> quant_lightning_indexer(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& weights,
    const torch::Tensor& query_dequant_scale,
    const torch::Tensor& key_dequant_scale,
    int64_t query_quant_mode,
    int64_t key_quant_mode,
    const std::optional<torch::Tensor>& actual_seq_lengths_query,
    const std::optional<torch::Tensor>& actual_seq_lengths_key,
    const std::optional<torch::Tensor>& block_table,
    const std::optional<torch::Tensor>& metadata,
    c10::string_view layout_query,
    c10::string_view layout_key,
    int64_t sparse_count,
    int64_t sparse_mode,
    int64_t pre_tokens,
    int64_t next_tokens,
    int64_t cmp_ratio,
    bool return_value);

torch::Tensor lightning_indexer(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& weights,
    const std::optional<torch::Tensor>& query_seq_lengths,
    const std::optional<torch::Tensor>& key_seq_lengths,
    const std::optional<torch::Tensor>& block_table,
    c10::string_view layout_query,
    c10::string_view layout_key,
    int64_t selected_count,
    int64_t sparse_mode,
    int64_t pre_tokens,
    int64_t next_tokens,
    bool return_value);

torch::Tensor lightning_indexer_out(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& weights,
    const std::optional<torch::Tensor>& query_seq_lengths,
    const std::optional<torch::Tensor>& key_seq_lengths,
    const std::optional<torch::Tensor>& block_table,
    c10::string_view layout_query,
    c10::string_view layout_key,
    int64_t selected_count,
    int64_t sparse_mode,
    int64_t pre_tokens,
    int64_t next_tokens,
    bool return_value,
    torch::Tensor& sparse_indices_out,
    torch::Tensor& sparse_values_out);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> gamma_add_rms_norm(
    const torch::Tensor& x1,
    const torch::Tensor& x2,
    const torch::Tensor& gamma,
    double epsilon,
    bool add_gamma_offset);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> moe_gating_top_k_hash(
    const torch::Tensor& x,
    int64_t k,
    const std::optional<torch::Tensor>& bias,
    const std::optional<torch::Tensor>& input_ids,
    const std::optional<torch::Tensor>& tid2eid,
    int64_t k_group,
    int64_t group_count,
    double routed_scaling_factor,
    double eps,
    int64_t group_select_mode,
    int64_t renorm,
    int64_t norm_type,
    bool out_flag);

std::tuple<torch::Tensor, torch::Tensor> sparse_attn_sharedkv(
    const torch::Tensor& q,
    const std::optional<torch::Tensor>& ori_kv,
    const std::optional<torch::Tensor>& cmp_kv,
    const std::optional<torch::Tensor>& ori_sparse_indices,
    const std::optional<torch::Tensor>& cmp_sparse_indices,
    const std::optional<torch::Tensor>& ori_block_table,
    const std::optional<torch::Tensor>& cmp_block_table,
    const std::optional<torch::Tensor>& cu_seqlens_q,
    const std::optional<torch::Tensor>& cu_seqlens_ori_kv,
    const std::optional<torch::Tensor>& cu_seqlens_cmp_kv,
    const std::optional<torch::Tensor>& seqused_q,
    const std::optional<torch::Tensor>& seqused_kv,
    const std::optional<torch::Tensor>& sinks,
    const std::optional<torch::Tensor>& metadata,
    double softmax_scale,
    int64_t cmp_ratio,
    int64_t ori_mask_mode,
    int64_t cmp_mask_mode,
    int64_t ori_win_left,
    int64_t ori_win_right,
    c10::string_view layout_q,
    c10::string_view layout_kv,
    bool return_softmax_lse);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sparse_flash_attention_lse(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& sparse_indices,
    const std::optional<torch::Tensor>& block_table,
    const std::optional<torch::Tensor>& actual_seq_lengths_query,
    const std::optional<torch::Tensor>& actual_seq_lengths_kv,
    const std::optional<torch::Tensor>& query_rope,
    const std::optional<torch::Tensor>& key_rope,
    double scale_value,
    int64_t sparse_block_size,
    std::string_view layout_query,
    std::string_view layout_kv,
    int64_t sparse_mode,
    int64_t pre_tokens,
    int64_t next_tokens,
    int64_t attention_mode,
    bool return_softmax_lse);

torch::Tensor sparse_flash_attention_lse_out(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& sparse_indices,
    const std::optional<torch::Tensor>& block_table,
    const std::optional<torch::Tensor>& actual_seq_lengths_query,
    const std::optional<torch::Tensor>& actual_seq_lengths_kv,
    const std::optional<torch::Tensor>& query_rope,
    const std::optional<torch::Tensor>& key_rope,
    double scale_value,
    int64_t sparse_block_size,
    std::string_view layout_query,
    std::string_view layout_kv,
    int64_t sparse_mode,
    int64_t pre_tokens,
    int64_t next_tokens,
    int64_t attention_mode,
    bool return_softmax_lse,
    torch::Tensor& attention_output);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
mla_preprocess(const torch::Tensor& input,
               const torch::Tensor& gamma0,
               const torch::Tensor& beta0,
               const torch::Tensor& quant_scale0,
               const torch::Tensor& quant_offset0,
               const torch::Tensor& wdqkv,
               const torch::Tensor& descale0,
               const torch::Tensor& bias0,
               const torch::Tensor& gamma1,
               const torch::Tensor& beta1,
               const torch::Tensor& quant_scale1,
               const torch::Tensor& quant_offset1,
               const torch::Tensor& wuq,
               const torch::Tensor& descale1,
               const torch::Tensor& bias1,
               const torch::Tensor& gamma2,
               const torch::Tensor& cos,
               const torch::Tensor& sin,
               const torch::Tensor& wuk,
               const torch::Tensor& kv_cache,
               const torch::Tensor& kv_cache_rope,
               const torch::Tensor& slot_mapping,
               const torch::Tensor& ctkv_scale,
               const torch::Tensor& q_nope_scale,
               int64_t wdq_dim,
               int64_t q_rope_dim,
               int64_t k_rope_dim,
               double epsilon,
               int64_t q_rotary_coeff,
               int64_t k_rotary_coeff,
               bool transepose_wdq,
               bool transepose_wuq,
               bool transepose_wuk,
               int64_t cache_mode,
               int64_t quant_mode,
               bool do_rms_norm,
               int64_t wdkv_split_count);

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
mla_preprocess_v2(const torch::Tensor& input,
                  const torch::Tensor& gamma0,
                  const torch::Tensor& beta0,
                  const torch::Tensor& quant_scale0,
                  const torch::Tensor& quant_offset0,
                  const torch::Tensor& wdqkv,
                  const torch::Tensor& descale0,
                  const torch::Tensor& bias0,
                  const torch::Tensor& gamma1,
                  const torch::Tensor& beta1,
                  const torch::Tensor& quant_scale1,
                  const torch::Tensor& quant_offset1,
                  const torch::Tensor& wuq,
                  const torch::Tensor& descale1,
                  const torch::Tensor& bias1,
                  const torch::Tensor& gamma2,
                  const torch::Tensor& cos,
                  const torch::Tensor& sin,
                  const torch::Tensor& wuk,
                  torch::Tensor& kv_cache,
                  torch::Tensor& kv_cache_rope,
                  const torch::Tensor& slot_mapping,
                  const torch::Tensor& ctkv_scale,
                  const torch::Tensor& q_nope_scale,
                  int64_t wdq_dim,
                  int64_t q_rope_dim,
                  int64_t k_rope_dim,
                  double epsilon,
                  int64_t q_rotary_coeff,
                  int64_t k_rotary_coeff,
                  bool transpose_wdq,
                  bool transpose_wuq,
                  bool transpose_wuk,
                  int64_t cache_mode,
                  int64_t quant_mode,
                  bool do_rms_norm,
                  int64_t wdkv_split_count,
                  bool q_down_out_flag);

bool has_mla_preprocess_v2();

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
compressor(const torch::Tensor& x,
           const torch::Tensor& wkv,
           const torch::Tensor& wgate,
           torch::Tensor& kv_state,
           torch::Tensor& score_state,
           const torch::Tensor& ape,
           const torch::Tensor& norm_weight,
           const torch::Tensor& rope_sin,
           const torch::Tensor& rope_cos,
           const std::optional<torch::Tensor>& kv_block_table,
           const std::optional<torch::Tensor>& score_block_table,
           const std::optional<torch::Tensor>& cu_seqlens,
           const std::optional<torch::Tensor>& seqused,
           const std::optional<torch::Tensor>& start_pos,
           int64_t rope_head_dim,
           int64_t cmp_ratio,
           int64_t coff,
           double norm_eps,
           int64_t rotary_mode,
           bool enable_grad);

torch::Tensor quant_lightning_indexer_metadata(
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t head_dim,
    int64_t query_quant_mode,
    int64_t key_quant_mode,
    const std::optional<torch::Tensor>& actual_seq_lengths_query,
    const std::optional<torch::Tensor>& actual_seq_lengths_key,
    int64_t batch_size,
    int64_t max_seqlen_q,
    int64_t max_seqlen_k,
    const c10::string_view layout_query,
    c10::string_view layout_key,
    int64_t sparse_count,
    int64_t sparse_mode,
    int64_t pre_tokens,
    int64_t next_tokens,
    int64_t cmp_ratio,
    const c10::string_view device);

torch::Tensor sparse_attn_sharedkv_metadata(
    int64_t num_heads_q,
    int64_t num_heads_kv,
    int64_t head_dim,
    const std::optional<torch::Tensor>& cu_seqlens_q,
    const std::optional<torch::Tensor>& cu_seqlens_ori_kv,
    const std::optional<torch::Tensor>& cu_seqlens_cmp_kv,
    const std::optional<torch::Tensor>& seqused_q,
    const std::optional<torch::Tensor>& seqused_kv,
    int64_t batch_size,
    int64_t max_seqlen_q,
    int64_t max_seqlen_kv,
    int64_t ori_topk,
    int64_t cmp_topk,
    int64_t cmp_ratio,
    int64_t ori_mask_mode,
    int64_t cmp_mask_mode,
    int64_t ori_win_left,
    int64_t ori_win_right,
    c10::string_view layout_q,
    c10::string_view layout_kv,
    bool has_ori_kv,
    bool has_cmp_kv);

void reshape_and_cache_a5(const torch::Tensor& key,
                          const torch::Tensor& value,
                          torch::Tensor& key_cache,
                          torch::Tensor& value_cache,
                          const torch::Tensor& slot_mapping);

std::pair<torch::Tensor, torch::Tensor> npu_mega_chunk_gdn(
    torch::Tensor& q,
    torch::Tensor& k,
    torch::Tensor& v,
    torch::Tensor& g,
    torch::Tensor& beta,
    const std::optional<float>& scale,
    const std::optional<torch::Tensor>& initial_state,
    bool output_final_state,
    const torch::Tensor& cu_seqlens,
    c10::ArrayRef<int64_t> q_cu_seq_lens_host,
    bool use_qk_l2norm_in_kernel);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> npu_mega_gdn_prefill(
    const torch::Tensor& mixed_qkv,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const torch::Tensor& z,
    const torch::Tensor& conv_weight,
    torch::Tensor& conv_state,
    const torch::Tensor& a_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& conv_state_read_indices,
    const torch::Tensor& conv_state_write_indices,
    const torch::Tensor& ssm_state_read_indices,
    const torch::Tensor& ssm_state_write_indices,
    torch::Tensor& ssm_cache,
    const torch::Tensor& cu_seqlens,
    const torch::Tensor& norm_weight,
    int64_t num_matrices);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
npu_mega_gdn_decode(const torch::Tensor& qkv,
                    const torch::Tensor& z,
                    const torch::Tensor& b,
                    const torch::Tensor& a,
                    const torch::Tensor& conv_weight,
                    torch::Tensor& conv_state,
                    const torch::Tensor& a_log,
                    const torch::Tensor& dt_bias,
                    torch::Tensor& ssm_state,
                    const torch::Tensor& read_state_indices,
                    const torch::Tensor& write_state_indices,
                    const torch::Tensor& norm_weight,
                    bool fla_ssm_state_layout);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
npu_mega_gdn_mtp_decode(const torch::Tensor& qkv,
                        const torch::Tensor& z,
                        const torch::Tensor& b,
                        const torch::Tensor& a,
                        const torch::Tensor& conv_weight,
                        torch::Tensor& conv_state,
                        const torch::Tensor& a_log,
                        const torch::Tensor& dt_bias,
                        torch::Tensor& ssm_state,
                        const torch::Tensor& read_state_indices,
                        const torch::Tensor& write_state_indices,
                        const torch::Tensor& num_accepted_tokens,
                        const torch::Tensor& norm_weight,
                        bool fla_ssm_state_layout);

void npu_mega_gdn_mtp_decode_varlen(const torch::Tensor& qkv,
                                    const torch::Tensor& z,
                                    const torch::Tensor& b,
                                    const torch::Tensor& a,
                                    const torch::Tensor& conv_weight,
                                    torch::Tensor& conv_state,
                                    const torch::Tensor& a_log,
                                    const torch::Tensor& dt_bias,
                                    torch::Tensor& ssm_state,
                                    const torch::Tensor& state_indices,
                                    const torch::Tensor& num_accepted_tokens,
                                    const torch::Tensor& norm_weight,
                                    const torch::Tensor& cu_seqlens,
                                    torch::Tensor& out,
                                    bool fla_ssm_state_layout);

torch::Tensor layer_norm_fwd_aclnn(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    double eps,
    const std::optional<torch::Tensor>& z = std::nullopt,
    int64_t group_size = -1,
    bool norm_before_gate = true,
    bool is_rms_norm = false);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
t5_split_qkv_append_cache(const torch::Tensor& qkv,
                          const torch::Tensor& past_key,
                          const torch::Tensor& past_value,
                          int64_t head_num,
                          int64_t head_dim);
}  // namespace xllm::kernel::npu

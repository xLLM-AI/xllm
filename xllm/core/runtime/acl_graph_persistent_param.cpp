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

#include "core/runtime/acl_graph_persistent_param.h"

#include <acl/acl.h>
#include <glog/logging.h>
#include <torch/torch.h>
#include <torch_npu/torch_npu.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/common/global_flags.h"
#include "core/common/types.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_type.h"
#include "core/kernels/npu/paged_attention_plan.h"
#include "core/runtime/decode_graph_bucket.h"
#include "core/util/tensor_options.h"
#include "core/util/utils.h"

namespace xllm::npu {

namespace {
constexpr int32_t kMlaGraphKvLenBucket = 2048;

float get_dp_ep_all2all_buffer_factor(int64_t length) {
  static constexpr std::pair<int64_t, float> length_thresholds[] = {
      {1048576, 1.32f},
      {524288, 1.4f},
      {262144, 1.53f},
      {131072, 1.8f},
      {32768, 3.0f},
      {8192, 5.2f}};

  for (const auto& threshold : length_thresholds) {
    if (length >= threshold.first) {
      return threshold.second;
    }
  }
  return 8.0f;
}

}  // namespace

int32_t get_mla_capture_kv_seq_len_bucket(const ModelParams& params,
                                          const runtime::Options& options) {
  const int32_t block_size = options.block_size();
  int32_t capture_kv_len =
      std::max<int32_t>(params.meta.kv_max_seq_len, block_size);
  if (!params.parallel.dp_global_kv_max_seq_lens.empty()) {
    capture_kv_len = std::max<int32_t>(
        capture_kv_len, util::max(params.parallel.dp_global_kv_max_seq_lens));
  } else {
    const auto& block_tables = params.attention.device.block_tables;
    if (block_tables.defined() && block_tables.dim() >= 2) {
      capture_kv_len = std::max<int32_t>(
          capture_kv_len,
          static_cast<int32_t>(block_tables.size(1)) * block_size);
    }
  }
  return static_cast<int32_t>(
      util::align_up(capture_kv_len, kMlaGraphKvLenBucket));
}

int64_t decode_block_table_capacity(int64_t max_position_embeddings,
                                    int64_t block_size) {
  CHECK_GT(max_position_embeddings, 0);
  return util::ceil_div(max_position_embeddings, block_size) +
         kernel::npu::kGraphBlockTableSpareColumns;
}

GraphPersistentParam::GraphPersistentParam(const ModelArgs& args,
                                           const torch::Device& device,
                                           const runtime::Options& options,
                                           bool is_hybrid_linear_attention,
                                           bool supports_mla_graph_kv_bucketing)
    : args_(args),
      device_(device),
      options_(options),
      num_decode_tokens_per_req_(SpeculativeConfig::num_decode_tokens_per_req(
          options.num_speculative_tokens(),
          options.speculative_algorithm(),
          options.is_draft_engine())),
      max_graph_tokens_(runtime::get_decode_graph_token_bucket(
          static_cast<int64_t>(options.max_seqs_per_batch()) *
              num_decode_tokens_per_req_,
          options.enable_graph_mode_decode_no_padding())),
      supports_fia_decode_(is_qwen3_5_target_model_type(args.model_type()) ||
                           is_qwen3_5_mtp_model_type(args.model_type())),
      supports_mla_graph_kv_bucketing_(supports_mla_graph_kv_bucketing) {
  const int64_t max_tokens_per_batch = options.max_tokens_per_batch();
  const int64_t metadata_capacity =
      is_hybrid_linear_attention
          ? util::ceil_div<int64_t>(max_graph_tokens_,
                                    num_decode_tokens_per_req_)
          : max_graph_tokens_;

  const int64_t max_seq_len = args_.max_position_embeddings();

  // Create persistent tensors with max_tokens_per_batch as first dimension
  persistent_tokens_ = torch::zeros({max_tokens_per_batch},
                                    torch::dtype(torch::kInt).device(device));
  if (::xllm::KernelConfig::get_instance().enable_mega_moe()) {
    persistent_mega_active_mask_ =
        torch::zeros({max_graph_tokens_},
                     torch::dtype(/*dtype=*/torch::kInt8).device(device));
  }
  persistent_positions_ = torch::zeros(
      {max_tokens_per_batch}, torch::dtype(torch::kInt).device(device));
  persistent_new_cache_slots_ = torch::zeros(
      {max_tokens_per_batch}, torch::dtype(torch::kInt).device(device));
  persistent_new_cache_slots_default_ = torch::zeros(
      {max_tokens_per_batch}, torch::dtype(torch::kInt).device(device));
  const int64_t eplb_decode_mask_capacity =
      max_tokens_per_batch * std::max<int32_t>(options.dp_size(), 1);
  persistent_eplb_decode_token_mask_ = torch::zeros(
      {eplb_decode_mask_capacity}, torch::dtype(torch::kBool).device(device));
  persistent_linear_state_indices_ = torch::zeros(
      {metadata_capacity}, torch::dtype(torch::kInt).device(device));
  persistent_linear_state_read_indices_ = torch::zeros(
      {metadata_capacity}, torch::dtype(torch::kInt).device(device));
  persistent_num_accepted_tokens_ = torch::ones(
      {metadata_capacity}, torch::dtype(torch::kInt).device(device));

  q_seq_lens_ = torch::zeros({metadata_capacity},
                             torch::dtype(torch::kInt).device(device));
  kv_seq_lens_ = torch::zeros({metadata_capacity},
                              torch::dtype(torch::kInt).device(device));
  seq_lens_default_ = torch::ones({metadata_capacity}, q_seq_lens_.options());
  if (supports_mla_graph_kv_bucketing_) {
    persistent_host_q_seq_lens_.assign(static_cast<size_t>(metadata_capacity),
                                       1);
    persistent_host_kv_seq_lens_.assign(static_cast<size_t>(metadata_capacity),
                                        1);
    capture_host_q_seq_lens_.assign(static_cast<size_t>(metadata_capacity), 1);
    capture_host_kv_seq_lens_.assign(static_cast<size_t>(metadata_capacity), 1);
  }

  // Block table tensors with maximum possible size
  const int64_t block_size = options.block_size();
  const int64_t max_block_table_len =
      decode_block_table_capacity(max_seq_len, block_size);
  persistent_block_tables_ =
      torch::zeros({metadata_capacity, max_block_table_len},
                   torch::dtype(torch::kInt).device(device));
  persistent_block_tables_default_ =
      torch::zeros({metadata_capacity, max_block_table_len},
                   torch::dtype(torch::kInt).device(device));

  torch::Dtype dtype = util::parse_dtype(args.dtype(), device);
  if (args.dtype() == "float" || args.dtype() == "float32") {
    LOG(WARNING)
        << "Acl graph executor init hidden_states compatible with float32 "
           "dtype: float32. This should not happen in production but for test.";
    dtype = torch::kFloat32;
  }
  hidden_states_ = torch::zeros({max_tokens_per_batch, args.hidden_size()},
                                torch::dtype(dtype).device(device));

  q_cu_seq_lens_ =
      torch::zeros(/*size=*/{metadata_capacity + 1},
                   torch::dtype(/*dtype=*/torch::kInt).device(device));

  const int64_t dp_size = std::max<int64_t>(options.dp_size(), /*b=*/1);
  const int64_t base_length =
      max_graph_tokens_ *
      std::max<int64_t>(args.num_experts_per_tok(), /*b=*/1);
  const float buffer_factor =
      get_dp_ep_all2all_buffer_factor(base_length * dp_size);
  const int64_t moe_capacity =
      static_cast<int64_t>(std::ceil(base_length * buffer_factor));
  const int64_t aligned_moe_capacity =
      util::ceil_div(moe_capacity, dp_size) * dp_size;
  const int64_t padding_buf_capacity =
      std::max(max_graph_tokens_ * dp_size, aligned_moe_capacity);
  torch::TensorOptions int_opts = torch::dtype(torch::kInt32).device(device);

  persistent_dp_ep_padding_
      .attn_padding_idx(torch::zeros({padding_buf_capacity}, int_opts))
      .attn_unpadding_idx(torch::zeros({padding_buf_capacity}, int_opts))
      .ffn_padding_idx(torch::zeros({padding_buf_capacity}, int_opts))
      .ffn_unpadding_idx(torch::zeros({padding_buf_capacity}, int_opts))
      .lm_head_skip_padding_token_indices(
          torch::zeros({padding_buf_capacity}, int_opts))
      .gather_prenorm_idx(torch::zeros({padding_buf_capacity}, int_opts))
      .padding_idx(torch::zeros({padding_buf_capacity}, int_opts))
      .un_padding_idx(torch::zeros({padding_buf_capacity}, int_opts))
      .dynamic_ep_idx(torch::zeros({padding_buf_capacity}, int_opts))
      .moe_idx(torch::zeros({padding_buf_capacity}, int_opts))
      .expert_array(torch::zeros({padding_buf_capacity, 1}, int_opts))
      .post_lmhead_gather_indices(
          torch::zeros({padding_buf_capacity}, int_opts));

  if (!supports_mla_graph_kv_bucketing_ &&
      !is_mla_model_type(args.model_type()) &&
      !is_deepseek_v4_family(args.model_type()) &&
      (args.head_dim() != 0 ||
       (args.n_heads() != 0 && args.hidden_size() >= args.n_heads()))) {
    const int32_t tp_size = options.world_size() / options.dp_size();
    paged_attention_plan_ = std::make_unique<kernel::npu::PagedAttentionPlan>(
        args.n_heads() / tp_size,
        args.dtype() == "bfloat16" ? ACL_BF16 : ACL_FLOAT16,
        device);
  }
}

namespace {
void copy_graph_prefix(const torch::Tensor& destination,
                       const torch::Tensor& source,
                       int64_t rows) {
  destination.narrow(/*dim=*/0, /*start=*/0, rows)
      .copy_(source.narrow(/*dim=*/0, /*start=*/0, rows),
             /*non_blocking=*/true);
}

// Copy src into a pre-allocated persistent buffer. The buffer must already be
// large enough (allocated in GraphPersistentParam constructor).
void copy_into_persistent(torch::Tensor& persistent, const torch::Tensor& src) {
  if (!src.defined() || src.numel() == 0) {
    return;
  }
  CHECK_LE(src.size(0), persistent.size(0))
      << "dp_ep_padding persistent buffer overflow: src size " << src.size(0)
      << " exceeds pre-allocated capacity " << persistent.size(0);
  persistent.slice(/*dim=*/0, /*start=*/0, /*end=*/src.size(0))
      .copy_(src, /*non_blocking=*/true);
}

torch::Tensor slice_like_source(const torch::Tensor& persistent,
                                const torch::Tensor& src) {
  if (!src.defined() || src.numel() == 0) {
    return persistent;
  }
  return persistent.slice(/*dim=*/0, /*start=*/0, /*end=*/src.size(0));
}

int64_t get_graph_lm_head_index_length(const torch::Tensor& src,
                                       uint32_t padded_tokens,
                                       int32_t dp_size,
                                       bool enable_no_padding) {
  if (dp_size > 1) {
    // DP padding lays out every shard at the graph width. Keep the lm-head
    // index view at that dense length even when the raw valid rows shrink.
    const int64_t graph_length = static_cast<int64_t>(dp_size) * padded_tokens;
    CHECK_GE(graph_length, src.size(0))
        << "lm-head graph layout is smaller than raw index tensor";
    return graph_length;
  }
  return runtime::get_decode_graph_token_bucket(src.size(0), enable_no_padding);
}
}  // namespace

void GraphPersistentParam::update_persistent_dp_ep_padding(
    const DpEpPaddingData& src,
    uint32_t padded_tokens,
    int32_t dp_layout_size) {
  // Skip when dp ep padding is not enabled. When enabled, build() always
  // populates attn_padding_idx first, so it is a reliable signal.
  if (!src.attn_padding_idx().defined() ||
      src.attn_padding_idx().numel() == 0) {
    return;
  }
  copy_into_persistent(persistent_dp_ep_padding_.attn_padding_idx(),
                       src.attn_padding_idx());
  copy_into_persistent(persistent_dp_ep_padding_.attn_unpadding_idx(),
                       src.attn_unpadding_idx());
  copy_into_persistent(persistent_dp_ep_padding_.ffn_padding_idx(),
                       src.ffn_padding_idx());
  copy_into_persistent(persistent_dp_ep_padding_.ffn_unpadding_idx(),
                       src.ffn_unpadding_idx());
  const torch::Tensor& src_lm_head_indices =
      src.lm_head_skip_padding_token_indices();
  if (src_lm_head_indices.defined() && src_lm_head_indices.numel() > 0) {
    torch::Tensor& persistent_lm_head_indices =
        persistent_dp_ep_padding_.lm_head_skip_padding_token_indices();
    const int64_t graph_length = get_graph_lm_head_index_length(
        src_lm_head_indices,
        padded_tokens,
        dp_layout_size,
        options_.enable_graph_mode_decode_no_padding());
    CHECK_LE(graph_length, persistent_lm_head_indices.size(0))
        << "lm-head index graph bucket exceeds persistent capacity";
    persistent_lm_head_indices
        .slice(/*dim=*/0,
               /*start=*/0,
               /*end=*/src_lm_head_indices.size(0))
        .copy_(src_lm_head_indices, /*non_blocking=*/true);
    if (graph_length > src_lm_head_indices.size(0)) {
      // The graph consumes the bucket-sized index tensor. Clear only the
      // newly exposed rows so a shorter request cannot reuse a prior index.
      persistent_lm_head_indices
          .slice(/*dim=*/0,
                 /*start=*/src_lm_head_indices.size(0),
                 /*end=*/graph_length)
          .zero_();
    }
  }
  copy_into_persistent(persistent_dp_ep_padding_.gather_prenorm_idx(),
                       src.gather_prenorm_idx());
  copy_into_persistent(persistent_dp_ep_padding_.padding_idx(),
                       src.padding_idx());
  copy_into_persistent(persistent_dp_ep_padding_.un_padding_idx(),
                       src.un_padding_idx());
  copy_into_persistent(persistent_dp_ep_padding_.dynamic_ep_idx(),
                       src.dynamic_ep_idx());
  copy_into_persistent(persistent_dp_ep_padding_.moe_idx(), src.moe_idx());
  copy_into_persistent(persistent_dp_ep_padding_.expert_array(),
                       src.expert_array());
  copy_into_persistent(persistent_dp_ep_padding_.post_lmhead_gather_indices(),
                       src.post_lmhead_gather_indices());
}

void GraphPersistentParam::replace_capture_dp_ep_padding(
    const DpEpPaddingData& src,
    uint32_t padded_tokens,
    int32_t dp_layout_size,
    DpEpPaddingData& dst) const {
  if (!src.attn_padding_idx().defined() ||
      src.attn_padding_idx().numel() == 0) {
    return;
  }
  dst.attn_padding_idx(slice_like_source(
      persistent_dp_ep_padding_.attn_padding_idx(), src.attn_padding_idx()));
  dst.attn_unpadding_idx(
      slice_like_source(persistent_dp_ep_padding_.attn_unpadding_idx(),
                        src.attn_unpadding_idx()));
  dst.ffn_padding_idx(slice_like_source(
      persistent_dp_ep_padding_.ffn_padding_idx(), src.ffn_padding_idx()));
  dst.ffn_unpadding_idx(slice_like_source(
      persistent_dp_ep_padding_.ffn_unpadding_idx(), src.ffn_unpadding_idx()));
  const torch::Tensor& src_lm_head_indices =
      src.lm_head_skip_padding_token_indices();
  if (src_lm_head_indices.defined() && src_lm_head_indices.numel() > 0) {
    dst.lm_head_skip_padding_token_indices(
        persistent_dp_ep_padding_.lm_head_skip_padding_token_indices().slice(
            /*dim=*/0,
            /*start=*/0,
            /*end=*/
            get_graph_lm_head_index_length(
                src_lm_head_indices,
                padded_tokens,
                dp_layout_size,
                options_.enable_graph_mode_decode_no_padding())));
  }
  dst.gather_prenorm_idx(
      slice_like_source(persistent_dp_ep_padding_.gather_prenorm_idx(),
                        src.gather_prenorm_idx()));
  dst.padding_idx(slice_like_source(persistent_dp_ep_padding_.padding_idx(),
                                    src.padding_idx()));
  dst.un_padding_idx(slice_like_source(
      persistent_dp_ep_padding_.un_padding_idx(), src.un_padding_idx()));
  dst.dynamic_ep_idx(slice_like_source(
      persistent_dp_ep_padding_.dynamic_ep_idx(), src.dynamic_ep_idx()));
  dst.moe_idx(
      slice_like_source(persistent_dp_ep_padding_.moe_idx(), src.moe_idx()));
  dst.expert_array(slice_like_source(persistent_dp_ep_padding_.expert_array(),
                                     src.expert_array()));
  dst.post_lmhead_gather_indices(
      slice_like_source(persistent_dp_ep_padding_.post_lmhead_gather_indices(),
                        src.post_lmhead_gather_indices()));
}

const runtime::Options& GraphPersistentParam::options() const {
  return options_;
}

GraphPersistentParam::~GraphPersistentParam() = default;

void GraphPersistentParam::set_aux_hidden_states(const torch::Tensor& value) {
  if (!value.defined()) {
    return;
  }
  const uint32_t result_tokens = value.size(0);
  if (aux_hidden_states_.numel() == 0) {
    auto shape = value.sizes().vec();
    shape[0] = max_graph_tokens_;
    torch::Dtype dtype = util::parse_dtype(args_.dtype(), device_);
    if (args_.dtype() == "float" || args_.dtype() == "float32") {
      dtype = torch::kFloat32;
    }
    aux_hidden_states_ =
        torch::zeros(shape, torch::dtype(dtype).device(device_));
  }
  CHECK_LE(result_tokens, aux_hidden_states_.size(0))
      << "aux hidden state output exceeds graph token capacity";
  auto slice =
      aux_hidden_states_.slice(/*dim=*/0, /*start=*/0, /*end=*/result_tokens);
  if (slice.sizes() == value.sizes()) {
    slice.copy_(value, /*non_blocking=*/true);
  }
}

int64_t GraphPersistentParam::update_eplb_decode_token_mask(
    const ModelParams& input_params,
    uint32_t padded_num_tokens) {
  persistent_eplb_decode_token_mask_.fill_(false);
  if (!input_params.expert.eplb_decode_token_mask.defined()) {
    return 0;
  }

  torch::Tensor source_mask =
      input_params.expert.eplb_decode_token_mask.reshape({-1});
  const std::vector<int32_t>& dp_token_counts =
      input_params.parallel.dp_global_token_nums;
  const int64_t dp_size =
      std::max<int64_t>(static_cast<int64_t>(dp_token_counts.size()), 1);
  const int64_t required_capacity =
      static_cast<int64_t>(padded_num_tokens) * dp_size;
  CHECK_LE(required_capacity, persistent_eplb_decode_token_mask_.numel())
      << "EPLB graph decode mask exceeds persistent capacity.";

  if (dp_token_counts.size() <= 1) {
    CHECK_LE(source_mask.numel(), static_cast<int64_t>(padded_num_tokens));
    persistent_eplb_decode_token_mask_
        .slice(/*dim=*/0, /*start=*/0, /*end=*/source_mask.numel())
        .copy_(source_mask, /*non_blocking=*/true);
    return required_capacity;
  }

  int64_t global_real_tokens = 0;
  for (int32_t rank_tokens : dp_token_counts) {
    CHECK_GE(rank_tokens, 0) << "EPLB DP token counts must be non-negative.";
    CHECK_LE(rank_tokens, static_cast<int64_t>(padded_num_tokens))
        << "EPLB DP rank token count exceeds graph padding capacity.";
    global_real_tokens += rank_tokens;
  }
  CHECK_EQ(source_mask.numel(), global_real_tokens)
      << "EPLB graph decode mask does not match DP token counts.";

  int64_t source_begin = 0;
  for (int32_t dp_rank = 0;
       dp_rank < static_cast<int32_t>(dp_token_counts.size());
       ++dp_rank) {
    const int64_t rank_tokens = dp_token_counts[static_cast<size_t>(dp_rank)];
    const int64_t destination_begin =
        static_cast<int64_t>(dp_rank) * padded_num_tokens;
    persistent_eplb_decode_token_mask_
        .slice(/*dim=*/0,
               /*start=*/destination_begin,
               /*end=*/destination_begin + rank_tokens)
        .copy_(source_mask.slice(/*dim=*/0,
                                 /*start=*/source_begin,
                                 /*end=*/source_begin + rank_tokens),
               /*non_blocking=*/true);
    source_begin += rank_tokens;
  }
  return required_capacity;
}

void GraphPersistentParam::update_tokens(const torch::Tensor& tokens,
                                         const ModelParams& params,
                                         uint32_t padded_num_tokens) {
  const uint32_t actual_num_tokens = tokens.size(/*dim=*/0);
  const bool has_token_override = params.graph.input_tokens_override.defined();
  const torch::Tensor& graph_tokens =
      has_token_override ? params.graph.input_tokens_override : tokens;
  if (has_token_override) {
    CHECK_GE(graph_tokens.size(/*dim=*/0), actual_num_tokens)
        << "graph token override is shorter than actual decode tokens";
  }
  if (actual_num_tokens > 0) {
    copy_graph_prefix(persistent_tokens_, graph_tokens, actual_num_tokens);
  }
  if (padded_num_tokens > actual_num_tokens) {
    persistent_tokens_
        .slice(
            /*dim=*/0, /*start=*/actual_num_tokens, /*end=*/padded_num_tokens)
        .zero_();
  }
}

void GraphPersistentParam::update_bound_decode_inputs(
    const torch::Tensor& positions,
    const ModelParams& params) {
  const int64_t total_tokens = params.graph.input_tokens_override.numel();
  CHECK_EQ(positions.numel(), total_tokens);
  const int64_t batch_size = params.meta.num_sequences;
  const auto& attention = params.attention.device;
  CHECK_GE(attention.q_seq_lens.numel(), batch_size);
  CHECK_GE(attention.kv_seq_lens.numel(), batch_size);
  CHECK_GE(attention.new_cache_slots.numel(), total_tokens);
  CHECK_GE(attention.block_tables.size(0), batch_size);
  CHECK_GE(attention.q_cu_seq_lens.numel(), batch_size + 1);
  CHECK_GE(params.embedding.linear_state_indices.numel(), batch_size);

  const int64_t block_table_len = attention.block_tables.size(1);
  CHECK_LE(block_table_len, persistent_block_tables_.size(1));

  copy_graph_prefix(persistent_positions_, positions, total_tokens);
  copy_graph_prefix(q_seq_lens_, attention.q_seq_lens, batch_size);
  copy_graph_prefix(kv_seq_lens_, attention.kv_seq_lens, batch_size);
  copy_graph_prefix(
      persistent_new_cache_slots_, attention.new_cache_slots, total_tokens);
  copy_graph_prefix(
      persistent_block_tables_.narrow(/*dim=*/1, /*start=*/0, block_table_len),
      attention.block_tables,
      batch_size);
  copy_graph_prefix(persistent_linear_state_indices_,
                    params.embedding.linear_state_indices,
                    batch_size);
  const torch::Tensor& read_indices =
      params.embedding.linear_state_read_indices.defined()
          ? params.embedding.linear_state_read_indices
          : params.embedding.linear_state_indices;
  copy_graph_prefix(
      persistent_linear_state_read_indices_, read_indices, batch_size);
  if (params.num_accepted_tokens.defined()) {
    copy_graph_prefix(persistent_num_accepted_tokens_,
                      params.num_accepted_tokens,
                      batch_size);
  } else {
    persistent_num_accepted_tokens_.narrow(/*dim=*/0, /*start=*/0, batch_size)
        .fill_(/*value=*/1);
  }
  copy_graph_prefix(q_cu_seq_lens_, attention.q_cu_seq_lens, batch_size + 1);
}

std::optional<ModelParams> GraphPersistentParam::update(
    const torch::Tensor& tokens,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& positions,
    const ModelParams& params,
    uint32_t padded_num_tokens,
    bool return_capture_params,
    bool skip_token_update,
    bool for_capture,
    bool update_paged_attention_plan) {
  CHECK_GT(padded_num_tokens, 0) << "padded_num_tokens must be > 0";
  const uint32_t actual_num_tokens = tokens.size(0);
  const int32_t q_max_seq_len = std::max(params.meta.q_max_seq_len, /*b=*/1);
  const bool use_fia_decode = uses_fia_decode(params);
  const int64_t actual_seq_len_rows =
      std::ssize(params.attention.host.q_seq_lens);
  const int64_t actual_batch_size = params.meta.num_sequences > 0
                                        ? params.meta.num_sequences
                                        : params.meta.actual_num_sequences;
  const int64_t padded_batch_size = padded_num_tokens / q_max_seq_len;
  const auto& q_cu_seq_lens = params.attention.device.q_cu_seq_lens;
  const bool has_accepted_tokens = params.num_accepted_tokens.defined();
  CHECK_EQ(std::ssize(params.attention.host.kv_seq_lens), actual_seq_len_rows);
  CHECK_LE(actual_seq_len_rows, padded_batch_size);
  if (supports_mla_graph_kv_bucketing_) {
    CHECK_LE(padded_batch_size, std::ssize(persistent_host_kv_seq_lens_));
  }

  // Copy data from input parameters to persistent graph tensors.
  // Schedule-overlap prepare can defer token copy until replay because tokens
  // are replaced asynchronously from the previous step output.
  if (!skip_token_update) {
    update_tokens(tokens, params, padded_num_tokens);
  }
  if (actual_num_tokens > 0) {
    persistent_positions_
        .slice(/*dim=*/0, /*start=*/0, /*end=*/actual_num_tokens)
        .copy_(positions, /*non_blocking=*/true);
  }
  if (padded_num_tokens > actual_num_tokens) {
    persistent_positions_
        .slice(
            /*dim=*/0, /*start=*/actual_num_tokens, /*end=*/padded_num_tokens)
        .zero_();
  }
  const int64_t decode_mask_tokens =
      update_eplb_decode_token_mask(params, padded_num_tokens);
  for (const auto [destination, source] :
       {std::pair{&q_seq_lens_, &params.attention.device.q_seq_lens},
        std::pair{&kv_seq_lens_, &params.attention.device.kv_seq_lens}}) {
    destination->copy_(seq_lens_default_, /*non_blocking=*/true);
    if (actual_seq_len_rows > 0 && source->defined() && source->dim() >= 1 &&
        source->numel() > 0) {
      const int64_t copy_len =
          std::min(actual_seq_len_rows, source->size(/*dim=*/0));
      copy_graph_prefix(*destination, *source, copy_len);
    }
  }
  if (q_max_seq_len > 1 && padded_batch_size > actual_seq_len_rows) {
    q_seq_lens_
        .slice(/*dim=*/0,
               /*start=*/actual_seq_len_rows,
               /*end=*/padded_batch_size)
        .fill_(q_max_seq_len);
    kv_seq_lens_.slice(/*dim=*/0, actual_seq_len_rows, padded_batch_size)
        .fill_(q_max_seq_len);
  }

  persistent_new_cache_slots_.copy_(persistent_new_cache_slots_default_,
                                    /*non_blocking=*/true);
  if (actual_num_tokens > 0 &&
      params.attention.device.new_cache_slots.defined() &&
      params.attention.device.new_cache_slots.dim() >= 1 &&
      params.attention.device.new_cache_slots.numel() > 0) {
    const int64_t slot_copy_len =
        std::min<int64_t>(static_cast<int64_t>(actual_num_tokens),
                          params.attention.device.new_cache_slots.size(0));
    if (slot_copy_len > 0) {
      copy_graph_prefix(persistent_new_cache_slots_,
                        params.attention.device.new_cache_slots,
                        slot_copy_len);
    }
  }
  if (!params.embedding.linear_state_ids.empty()) {
    const int64_t linear_copy_len = std::min<int64_t>(
        actual_batch_size,
        static_cast<int64_t>(params.embedding.linear_state_ids.size()));
    if (linear_copy_len > 0) {
      if (params.embedding.linear_state_indices.defined()) {
        copy_graph_prefix(persistent_linear_state_indices_,
                          params.embedding.linear_state_indices,
                          linear_copy_len);
      } else {
        persistent_linear_state_indices_
            .slice(/*dim=*/0, /*start=*/0, /*end=*/linear_copy_len)
            .copy_(torch::tensor(params.embedding.linear_state_ids, torch::kInt)
                       .to(device_)
                       .slice(/*dim=*/0, /*start=*/0, /*end=*/linear_copy_len),
                   /*non_blocking=*/true);
      }
    }
    if (padded_batch_size > actual_batch_size) {
      persistent_linear_state_indices_
          .slice(/*dim=*/0,
                 /*start=*/actual_batch_size,
                 /*end=*/padded_batch_size)
          .fill_(kPaddingLinearStateId);
    }
    if (linear_copy_len > 0) {
      const torch::Tensor read_indices =
          params.embedding.linear_state_read_indices.defined()
              ? params.embedding.linear_state_read_indices
              : persistent_linear_state_indices_;
      copy_graph_prefix(
          persistent_linear_state_read_indices_, read_indices, linear_copy_len);
    }
    if (padded_batch_size > actual_batch_size) {
      persistent_linear_state_read_indices_
          .slice(0, actual_batch_size, padded_batch_size)
          .fill_(kPaddingLinearStateId);
    }
  }
  if (has_accepted_tokens) {
    copy_graph_prefix(persistent_num_accepted_tokens_,
                      params.num_accepted_tokens,
                      actual_batch_size);
    persistent_num_accepted_tokens_
        .slice(/*dim=*/0, actual_batch_size, padded_batch_size)
        .fill_(/*value=*/1);
  }

  if (persistent_block_tables_default_.defined() &&
      persistent_block_tables_default_.sizes() ==
          persistent_block_tables_.sizes() &&
      padded_batch_size > 0) {
    CHECK_LE(padded_batch_size, persistent_block_tables_.size(0))
        << "padded graph metadata rows exceed persistent block table capacity";
    persistent_block_tables_
        .slice(/*dim=*/0, /*start=*/0, /*end=*/padded_batch_size)
        .copy_(persistent_block_tables_default_.slice(
                   /*dim=*/0, /*start=*/0, /*end=*/padded_batch_size),
               /*non_blocking=*/true);
  }
  if (actual_seq_len_rows > 0 &&
      params.attention.device.block_tables.defined() &&
      params.attention.device.block_tables.dim() >= 2 &&
      params.attention.device.block_tables.numel() > 0) {
    const int64_t block_rows_to_copy = std::min<int64_t>(
        actual_seq_len_rows, params.attention.device.block_tables.size(0));
    const int64_t actual_block_table_len =
        params.attention.device.block_tables.size(1);
    if (block_rows_to_copy > 0 && actual_block_table_len > 0) {
      auto slice_persistent_block_tables =
          persistent_block_tables_
              .slice(/*dim=*/0, /*start=*/0, /*end=*/block_rows_to_copy)
              .slice(/*dim=*/1, /*start=*/0, /*end=*/actual_block_table_len);
      slice_persistent_block_tables.copy_(
          params.attention.device.block_tables.slice(
              /*dim=*/0, /*start=*/0, /*end=*/block_rows_to_copy),
          /*non_blocking=*/true);
    }
  }
  if (actual_seq_len_rows < padded_batch_size) {
    persistent_block_tables_
        .slice(
            /*dim=*/0, /*start=*/actual_seq_len_rows, /*end=*/padded_batch_size)
        .zero_();
  }

  // Update persistent embedding from input_embedding if available
  const auto& embedding = params.embedding.input_embedding;
  if (embedding.defined()) {
    const int64_t embedding_tokens = embedding.size(0);

    // Initialize persistent_embedding_ if needed and not already initialized
    if (persistent_embedding_.numel() == 0) {
      const int64_t max_tokens_per_batch = options_.max_tokens_per_batch();
      const int64_t embedding_dim = embedding.size(1);
      torch::Dtype dtype = util::parse_dtype(args_.dtype(), device_);
      persistent_embedding_ =
          torch::zeros({max_tokens_per_batch, embedding_dim},
                       torch::dtype(dtype).device(device_));
    }

    // Copy embedding data to persistent buffer
    persistent_embedding_
        .slice(/*dim=*/0, /*start=*/0, /*end=*/embedding_tokens)
        .copy_(embedding, /*non_blocking=*/true);
  }
  if (q_cu_seq_lens.defined() && q_cu_seq_lens.numel() > 0) {
    copy_graph_prefix(q_cu_seq_lens_, q_cu_seq_lens, actual_seq_len_rows + 1);
    if (padded_batch_size > actual_seq_len_rows) {
      auto padded_offsets = q_cu_seq_lens_.narrow(
          /*dim=*/0,
          actual_seq_len_rows + 1,
          padded_batch_size - actual_seq_len_rows);
      torch::arange_out(padded_offsets,
                        (actual_seq_len_rows + 1) * q_max_seq_len,
                        (padded_batch_size + 1) * q_max_seq_len,
                        q_max_seq_len);
    }
  }

  const auto& host_lengths = params.attention.host;
  if (supports_mla_graph_kv_bucketing_) {
    const auto update_host_lengths = [&](const std::vector<int32_t>& source,
                                         std::vector<int32_t>& destination) {
      const auto end =
          std::copy(source.begin(), source.end(), destination.begin());
      std::fill(end, destination.begin() + padded_batch_size, q_max_seq_len);
    };
    update_host_lengths(host_lengths.kv_seq_lens, persistent_host_kv_seq_lens_);
    update_host_lengths(host_lengths.q_seq_lens, persistent_host_q_seq_lens_);
  }

  if (paged_attention_plan_ && update_paged_attention_plan && !use_fia_decode &&
      k_cache.defined() && v_cache.defined() && k_cache.numel() > 0 &&
      v_cache.numel() > 0) {
    std::vector<int32_t> padded_lengths(padded_batch_size, q_max_seq_len);
    std::copy(host_lengths.kv_seq_lens.begin(),
              host_lengths.kv_seq_lens.end(),
              padded_lengths.begin());
    std::lock_guard<std::mutex> lock(paged_attention_plan_mutex_);
    paged_attention_plan_->setup(
        k_cache,
        v_cache,
        persistent_block_tables_.narrow(
            /*dim=*/0, /*start=*/0, padded_batch_size),
        kv_seq_lens_.narrow(/*dim=*/0, /*start=*/0, padded_batch_size),
        padded_lengths,
        padded_num_tokens,
        /*copy_to_device=*/true);
  }

  // Update persistent dp/cp ep padding buffers. For capture this ensures
  // stable device addresses are recorded by the graph; for replay this
  // refreshes the data at those same addresses before graph_.replay().
  const int32_t dp_layout_size =
      q_max_seq_len == 1 && params.parallel.dp_global_token_nums.size() > 1
          ? std::max<int32_t>(options_.dp_size(), 1)
          : 1;
  update_persistent_dp_ep_padding(
      params.parallel.dp_ep_padding_data, padded_num_tokens, dp_layout_size);
  if (::xllm::KernelConfig::get_instance().enable_mega_moe()) {
    // Empty DP shards are padded with one fake token by the worker so graph
    // capture sees a non-empty batch; the mega mask must mark that row
    // inactive so the kernel excludes it from dispatch/combine.
    const uint32_t mega_real_tokens =
        params.meta.num_sequences == 0 ? 0 : actual_num_tokens;
    const int64_t capacity = persistent_mega_active_mask_.size(0);
    CHECK_LE(padded_num_tokens, capacity);
    const uint32_t active_tokens =
        std::min(mega_real_tokens, padded_num_tokens);
    auto mask = persistent_mega_active_mask_.slice(
        /*dim=*/0,
        /*start=*/0,
        /*end=*/static_cast<int64_t>(padded_num_tokens));
    mask.fill_(active_tokens == padded_num_tokens ? 1 : 0);
    if (active_tokens > 0 && active_tokens < padded_num_tokens) {
      mask.slice(
              /*dim=*/0,
              /*start=*/0,
              /*end=*/static_cast<int64_t>(active_tokens))
          .fill_(/*value=*/1);
    }
  }

  // Return ModelParams with persistent buffer references if requested.
  // Capture uses bucketed DeepSeekV2-family MLA host lengths to size ATB
  // tiling/workspace. Replay uses the same stable hostData addresses, but
  // refreshes them with the actual per-step lengths above before graph replay.
  if (return_capture_params) {
    std::optional<ModelParams> graph_params =
        std::make_optional<ModelParams>(params.clone());
    // Set persistent buffers in graph_params.
    graph_params->attention.device.kv_seq_lens =
        kv_seq_lens_.slice(/*dim=*/0, /*start=*/0, /*end=*/padded_batch_size);
    graph_params->attention.device.q_seq_lens =
        q_seq_lens_.slice(/*dim=*/0, /*start=*/0, /*end=*/padded_batch_size);
    graph_params->meta.actual_num_sequences =
        static_cast<int32_t>(actual_seq_len_rows);
    if (supports_mla_graph_kv_bucketing_) {
      std::vector<int32_t> capture_host_kv_seq_lens_vec =
          persistent_host_kv_seq_lens_;
      std::vector<int32_t> capture_host_q_seq_lens_vec =
          persistent_host_q_seq_lens_;
      const bool use_mla_capture_host_lens = for_capture && q_max_seq_len == 1;
      if (use_mla_capture_host_lens) {
        const int32_t capture_kv_seq_len =
            get_mla_capture_kv_seq_len_bucket(params, options_);
        std::fill(capture_host_kv_seq_lens_vec.begin(),
                  capture_host_kv_seq_lens_vec.begin() + padded_batch_size,
                  capture_kv_seq_len);
        std::fill(capture_host_q_seq_lens_vec.begin(),
                  capture_host_q_seq_lens_vec.begin() + padded_batch_size,
                  1);
      }
      CHECK_LE(static_cast<size_t>(padded_batch_size),
               capture_host_kv_seq_lens_.size())
          << "padded_batch_size exceeds capture host seq lens capacity";
      std::copy(capture_host_kv_seq_lens_vec.begin(),
                capture_host_kv_seq_lens_vec.begin() + padded_batch_size,
                capture_host_kv_seq_lens_.begin());
      std::copy(capture_host_q_seq_lens_vec.begin(),
                capture_host_q_seq_lens_vec.begin() + padded_batch_size,
                capture_host_q_seq_lens_.begin());
      const std::vector<int32_t>& graph_host_kv_seq_lens_vec =
          use_mla_capture_host_lens ? capture_host_kv_seq_lens_vec
                                    : persistent_host_kv_seq_lens_;
      const std::vector<int32_t>& graph_host_q_seq_lens_vec =
          use_mla_capture_host_lens ? capture_host_q_seq_lens_vec
                                    : persistent_host_q_seq_lens_;
      graph_params->attention.host.kv_seq_lens.assign(
          graph_host_kv_seq_lens_vec.begin(),
          graph_host_kv_seq_lens_vec.begin() + padded_batch_size);
      graph_params->attention.host.q_seq_lens.assign(
          graph_host_q_seq_lens_vec.begin(),
          graph_host_q_seq_lens_vec.begin() + padded_batch_size);
      graph_params->attention.host.graph_kv_seq_lens_data =
          (use_mla_capture_host_lens ? capture_host_kv_seq_lens_
                                     : persistent_host_kv_seq_lens_)
              .data();
      graph_params->attention.host.graph_q_seq_lens_data =
          (use_mla_capture_host_lens ? capture_host_q_seq_lens_
                                     : persistent_host_q_seq_lens_)
              .data();
    } else {
      graph_params->attention.host.kv_seq_lens.resize(padded_batch_size,
                                                      q_max_seq_len);
      graph_params->attention.host.q_seq_lens.resize(padded_batch_size,
                                                     q_max_seq_len);
    }
    graph_params->meta.num_sequences = static_cast<int32_t>(padded_batch_size);
    graph_params->enable_graph = true;
    if (graph_params->parallel.dp_global_token_nums.size() > 1) {
      graph_params->parallel.dp_global_token_nums = std::vector<int32_t>(
          graph_params->parallel.dp_global_token_nums.size(),
          static_cast<int32_t>(padded_num_tokens));
    }
    if (decode_mask_tokens > 0) {
      graph_params->expert.eplb_decode_token_mask =
          persistent_eplb_decode_token_mask_.slice(
              /*dim=*/0, /*start=*/0, /*end=*/decode_mask_tokens);
    }
    graph_params->attention.device.new_cache_slots =
        persistent_new_cache_slots_.slice(
            /*dim=*/0, /*start=*/0, /*end=*/padded_num_tokens);
    graph_params->attention.device.block_tables =
        persistent_block_tables_.slice(
            /*dim=*/0, /*start=*/0, /*end=*/padded_batch_size);
    if (!params.embedding.linear_state_ids.empty()) {
      graph_params->embedding.linear_state_ids =
          params.embedding.linear_state_ids;
      graph_params->embedding.linear_state_ids.resize(
          static_cast<size_t>(padded_batch_size), kPaddingLinearStateId);
      graph_params->embedding.linear_state_indices =
          persistent_linear_state_indices_.slice(
              /*dim=*/0, /*start=*/0, /*end=*/padded_batch_size);
      graph_params->embedding.linear_state_read_ids =
          params.embedding.linear_state_read_ids.empty()
              ? graph_params->embedding.linear_state_ids
              : params.embedding.linear_state_read_ids;
      graph_params->embedding.linear_state_read_ids.resize(
          static_cast<size_t>(padded_batch_size), kPaddingLinearStateId);
      graph_params->embedding.linear_state_read_indices =
          persistent_linear_state_read_indices_.narrow(0, 0, padded_batch_size);
      graph_params->linear_state_validity_mask =
          params.linear_state_validity_mask;
      graph_params->linear_state_validity_mask.resize(
          static_cast<size_t>(padded_batch_size), 0);
    }
    graph_params->graph.paged_attention_tiling =
        use_fia_decode || !paged_attention_plan_
            ? nullptr
            : paged_attention_plan_->tiling();
    // Set persistent embedding if available
    if (params.embedding.input_embedding.defined()) {
      graph_params->embedding.input_embedding = persistent_embedding_.slice(
          /*dim=*/0, /*start=*/0, /*end=*/padded_num_tokens);
    }
    if (has_accepted_tokens) {
      graph_params->num_accepted_tokens = persistent_num_accepted_tokens_.slice(
          /*dim=*/0, /*start=*/0, /*end=*/padded_batch_size);
    }
    if (q_cu_seq_lens.defined()) {
      graph_params->attention.device.q_cu_seq_lens = q_cu_seq_lens_.slice(
          /*dim=*/0,
          /*start=*/0,
          /*end=*/padded_batch_size + 1);
    }

    // Replace dp/cp ep padding with slices of persistent buffers so that
    // the graph records stable device addresses.  Each slice has the same
    // size as the original tensor but points into the persistent buffer.
    // dp ep and cp ep are mutually exclusive; when neither is enabled the
    // src fields are all undefined and we leave dst untouched so that the
    // captured graph behaves identically to eager mode.
    replace_capture_dp_ep_padding(params.parallel.dp_ep_padding_data,
                                  padded_num_tokens,
                                  dp_layout_size,
                                  graph_params->parallel.dp_ep_padding_data);
    if (::xllm::KernelConfig::get_instance().enable_mega_moe()) {
      // The mega active mask must come from the persistent buffer so captured
      // graphs read per-step mask content at a stable address on replay.
      graph_params->parallel.mega_active_mask =
          persistent_mega_active_mask_.slice(
              /*dim=*/0, /*start=*/0, /*end=*/padded_num_tokens);
    }

    auto& qsl = graph_params->parallel.query_start_loc;
    qsl.reserve(padded_batch_size + 1);
    util::fill_query_start_loc(qsl, Slice<int32_t>(host_lengths.q_seq_lens));
    for (int64_t i = actual_seq_len_rows; i < padded_batch_size; ++i) {
      qsl.emplace_back(qsl.back() + q_max_seq_len);
    }

    graph_params->attention.host.q_cu_seq_lens.assign(qsl.begin(), qsl.end());
    if (has_accepted_tokens) {
      if (!params.num_accepted_tokens_host.empty()) {
        const int64_t copy_size = std::min<int64_t>(
            actual_batch_size, params.num_accepted_tokens_host.size());
        graph_params->num_accepted_tokens_host.assign(
            params.num_accepted_tokens_host.begin(),
            params.num_accepted_tokens_host.begin() + copy_size);
      } else if (actual_batch_size > 0) {
        torch::Tensor nat_host = params.num_accepted_tokens.to(torch::kCPU)
                                     .to(torch::kLong)
                                     .contiguous();
        const int64_t copy_size =
            std::min<int64_t>(actual_batch_size, nat_host.numel());
        const int64_t* data = nat_host.template data_ptr<int64_t>();
        graph_params->num_accepted_tokens_host.assign(data, data + copy_size);
      }
      graph_params->num_accepted_tokens_host.resize(
          static_cast<size_t>(padded_batch_size), 1);
    }

    return graph_params;
  }
  return std::nullopt;
}

bool GraphPersistentParam::uses_fia_decode(const ModelParams& params) const {
  const int32_t query_width = params.meta.q_max_seq_len;
  constexpr int64_t kMaxAtbGroupedPageElements = 128 * 128;
  constexpr int64_t kMaxAtbGroupedHeadDim = 256;
  if (!supports_fia_decode_) {
    return false;
  }
  if (options_.enable_fia_decode() || query_width <= 1) {
    return options_.enable_fia_decode();
  }
  const int64_t head_dim = args_.head_dim() != 0
                               ? args_.head_dim()
                               : args_.hidden_size() / args_.n_heads();
  return head_dim > kMaxAtbGroupedHeadDim ||
         options_.block_size() * head_dim > kMaxAtbGroupedPageElements;
}

std::optional<kernel::npu::PagedAttentionPlanDescriptor>
GraphPersistentParam::classify_paged_decode_plan(const torch::Tensor& k_cache,
                                                 const torch::Tensor& v_cache,
                                                 const ModelParams& params) {
  if (!paged_attention_plan_ || !k_cache.defined() || !v_cache.defined() ||
      !kernel::npu::is_custom_paged_attention_block_size_aligned(
          options_.block_size())) {
    return std::nullopt;
  }
  const auto& host_lengths = params.attention.host.kv_seq_lens;
  const auto& device_lengths = params.attention.device.kv_seq_lens;
  const int64_t requests = std::ssize(host_lengths);
  if (requests == 0) {
    return std::nullopt;
  }

  std::lock_guard<std::mutex> lock(paged_attention_plan_mutex_);
  return paged_attention_plan_->setup(
      k_cache,
      v_cache,
      persistent_block_tables_.narrow(/*dim=*/0, /*start=*/0, requests),
      device_lengths,
      host_lengths,
      params.graph.input_tokens_override.numel(),
      /*copy_to_device=*/false);
}

std::shared_ptr<kernel::npu::PagedAttentionTiling>
GraphPersistentParam::clone_paged_attention_tiling() const {
  return paged_attention_plan_ ? paged_attention_plan_->clone_replay_tiling()
                               : nullptr;
}

}  // namespace xllm::npu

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

#include "core/runtime/graph_execution_input.h"

#include <glog/logging.h>

#include <algorithm>

#include "core/common/global_flags.h"
#include "core/framework/model/seq_lens.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "core/layers/common/attention_metadata_builder.h"

namespace xllm {

GraphExecutionInput::GraphExecutionInput(const ModelParams& source)
    : source_(source) {}

const ModelParams& GraphExecutionInput::params() const {
  return owned_params_ ? *owned_params_ : source_;
}

ModelParams& GraphExecutionInput::mutable_params() {
  if (!owned_params_) {
    owned_params_.emplace(source_.clone());
  }
  return *owned_params_;
}

void GraphExecutionInput::pad_dp_token_counts(int32_t token_count) {
  const auto& token_counts = params().parallel.dp_global_token_nums;
  if (token_counts.size() <= 1 || std::all_of(token_counts.begin(),
                                              token_counts.end(),
                                              [token_count](int32_t count) {
                                                return count == token_count;
                                              })) {
    return;
  }
  auto& padded_counts = mutable_params().parallel.dp_global_token_nums;
  std::fill(padded_counts.begin(), padded_counts.end(), token_count);
}

void stage_graph_tokens(const torch::Tensor& tokens,
                        const torch::Tensor& positions,
                        int64_t padded_num_tokens,
                        torch::Tensor& dst_tokens,
                        torch::Tensor& dst_positions) {
  const int64_t num_tokens = tokens.size(/*dim=*/0);
  dst_tokens.narrow(/*dim=*/0, /*start=*/0, num_tokens)
      .copy_(tokens, /*non_blocking=*/true);
  dst_positions.narrow(/*dim=*/0, /*start=*/0, num_tokens)
      .copy_(positions, /*non_blocking=*/true);
  if (padded_num_tokens > num_tokens) {
    dst_tokens.slice(/*dim=*/0, num_tokens, padded_num_tokens).zero_();
    dst_positions.slice(/*dim=*/0, num_tokens, padded_num_tokens).zero_();
  }
}

torch::Tensor graph_decode_query_offsets(
    const torch::Tensor& unit_width_offsets,
    absl::flat_hash_map<int32_t, torch::Tensor>& offsets_by_width,
    int64_t num_tokens,
    int64_t num_requests) {
  if (num_requests == 0) {
    return unit_width_offsets;
  }
  const int32_t query_width = num_tokens / num_requests;
  const torch::Tensor* offsets = &unit_width_offsets;
  if (query_width > 1) {
    auto it = offsets_by_width.find(query_width);
    if (it == offsets_by_width.end()) {
      it = offsets_by_width
               .emplace(query_width, unit_width_offsets * query_width)
               .first;
    }
    offsets = &it->second;
  }
  return offsets->narrow(/*dim=*/0, /*start=*/0, num_requests + 1);
}

void fill_persistent_graph_cu_seq_lens(const ModelParams& params,
                                       int64_t actual_batch_size,
                                       int64_t padded_batch_size,
                                       torch::Tensor& q_cu_seq_lens,
                                       torch::Tensor& kv_cu_seq_lens) {
  q_cu_seq_lens.narrow(/*dim=*/0, /*start=*/0, actual_batch_size + 1)
      .copy_(params.attention.device.q_cu_seq_lens.narrow(
                 /*dim=*/0, /*start=*/0, actual_batch_size + 1),
             /*non_blocking=*/true);
  util::fill_query_start_loc(
      params.attention.device.kv_seq_lens, actual_batch_size, kv_cu_seq_lens);
  util::pad_query_start_loc(
      kv_cu_seq_lens, actual_batch_size + 1, padded_batch_size + 1);
}

void validate_graph_attention_cache(const std::vector<KVCache>& kv_caches) {
  for (const auto& cache : kv_caches) {
    if (cache.empty()) {
      continue;
    }
    auto k_cache = cache.get_k_cache();
    auto v_cache = cache.get_v_cache();
    if (k_cache.defined() && v_cache.defined() && k_cache.numel() > 0 &&
        v_cache.numel() > 0) {
      CHECK_EQ(k_cache.scalar_type(), kGraphAttentionCacheDtype)
          << "Graph execution requires a BF16 KV cache";
      return;
    }
  }
  LOG(FATAL) << "Graph execution requires at least one full-attention KV cache";
}

std::shared_ptr<layer::AttentionMetadata> build_graph_attention_metadata(
    const ModelParams& params,
    const ModelArgs& args) {
  const layer::AttentionMetadataBuildOptions build_options{.skip_cu_seq_lens =
                                                               true};
  std::shared_ptr<layer::AttentionMetadata> attn_metadata =
      std::make_shared<layer::AttentionMetadata>(
          layer::AttentionMetadataBuilder::build(params,
                                                 args.enable_mla(),
                                                 /*attn_mask=*/{},
                                                 /*device=*/std::nullopt,
                                                 build_options));
  attn_metadata->enable_cuda_graph = true;
  return attn_metadata;
}

}  // namespace xllm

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

#include "core/layers/common/expanded_decode_metadata_builder.h"

#include <glog/logging.h>

#include <algorithm>
#include <vector>

#include "core/framework/model/llm_model_params.h"
#include "core/framework/model/model_params_view.h"
#include "core/framework/model/seq_lens.h"
#include "core/framework/model/vlm_model_params.h"
#include "core/util/tensor_helper.h"

namespace xllm::layer {

template <typename Source>
void ExpandedDecodeMetadataBuilder::populate(ModelParamsView target,
                                             const Source& source,
                                             int32_t block_size) {
  const torch::Tensor& source_block_tables =
      source.attention.device.block_tables;
  const std::vector<int32_t>& source_host_kv_seq_lens =
      source.attention.host.kv_seq_lens;
  CHECK_EQ(source_block_tables.dim(), 2);
  CHECK_EQ(source_block_tables.size(/*dim=*/0), source_host_kv_seq_lens.size());
  CHECK_GT(source_block_tables.size(/*dim=*/1), 0);
  auto& expanded_host_kv_seq_lens = target.graph.expanded_kv_seq_lens_vec;
  expanded_host_kv_seq_lens.clear();
  expanded_host_kv_seq_lens.reserve(source_host_kv_seq_lens.size() * 2);
  for (int32_t kv_seq_len : source_host_kv_seq_lens) {
    CHECK_GT(kv_seq_len, 0) << "KV sequence length must be positive";
    expanded_host_kv_seq_lens.emplace_back(kv_seq_len - 1);
    expanded_host_kv_seq_lens.emplace_back(kv_seq_len);
  }
  target.graph.expanded_block_tables =
      source_block_tables.repeat_interleave(/*repeats=*/2, /*dim=*/0);
  target.graph.expanded_kv_seq_lens = target.attention.device.kv_seq_lens;
  populate_expanded_layout(target, block_size);

  target.attention.device.block_tables =
      target.graph.expanded_block_tables.contiguous();
  target.attention.device.paged_kv_indptr =
      target.graph.expanded_paged_kv_indptr;
  target.attention.device.paged_kv_indices =
      target.graph.expanded_paged_kv_indices;
  target.attention.device.paged_kv_last_page_len =
      target.graph.expanded_paged_kv_last_page_len;
  if (source.attention.host.block_tables.defined() &&
      source.attention.host.block_tables.device().is_cpu()) {
    target.attention.host.block_tables =
        source.attention.host.block_tables.repeat_interleave(/*repeats=*/2,
                                                             /*dim=*/0);
  }
  if (source.attention.device.shared_full_block_table.defined()) {
    target.attention.device.shared_full_block_table =
        source.attention.device.shared_full_block_table.repeat_interleave(
            /*repeats=*/2, /*dim=*/0);
    if (source.attention.host.shared_full_block_table.defined()) {
      target.attention.host.shared_full_block_table =
          source.attention.host.shared_full_block_table.repeat_interleave(
              /*repeats=*/2, /*dim=*/0);
    }
  }
}

void ExpandedDecodeMetadataBuilder::populate_expanded_layout(
    ModelParamsView target,
    int32_t block_size) {
  const auto& expanded_kv_seq_lens = target.graph.expanded_kv_seq_lens;
  const auto& expanded_block_tables = target.graph.expanded_block_tables;
  const auto& host_lengths = target.graph.expanded_kv_seq_lens_vec;
  CHECK_GT(block_size, 0);
  CHECK(expanded_kv_seq_lens.defined());
  CHECK(expanded_block_tables.defined());
  CHECK_EQ(expanded_kv_seq_lens.dim(), 1);
  CHECK_EQ(expanded_block_tables.dim(), 2);
  const int64_t num_tokens = expanded_kv_seq_lens.numel();
  CHECK_GT(num_tokens, 0);
  CHECK_EQ(expanded_block_tables.size(/*dim=*/0), num_tokens);
  CHECK_EQ(host_lengths.size(), static_cast<size_t>(num_tokens));

  std::vector<int32_t> page_counts;
  std::vector<int32_t> last_page_lens;
  std::vector<int32_t> indptr = {0};
  page_counts.reserve(host_lengths.size());
  last_page_lens.reserve(host_lengths.size());
  indptr.reserve(host_lengths.size() + 1);
  const int64_t block_table_width = expanded_block_tables.size(/*dim=*/1);
  for (const int32_t kv_seq_len : host_lengths) {
    page_counts.emplace_back(util::append_paged_kv_indptr(
        kv_seq_len, block_table_width, block_size, indptr, last_page_lens));
  }

  const torch::Tensor page_counts_tensor = torch::tensor(
      page_counts,
      expanded_block_tables.options().dtype(/*dtype=*/torch::kInt32));
  const torch::Tensor page_offsets =
      torch::arange(block_table_width, expanded_block_tables.options());
  const torch::Tensor valid_pages = page_offsets.unsqueeze(/*dim=*/0) <
                                    page_counts_tensor.unsqueeze(/*dim=*/1);
  target.graph.expanded_paged_kv_indices =
      expanded_block_tables.masked_select(valid_pages).contiguous();

  target.graph.expanded_paged_kv_indptr = torch::tensor(
      indptr, expanded_block_tables.options().dtype(/*dtype=*/torch::kInt32));
  target.graph.expanded_paged_kv_last_page_len = torch::tensor(
      last_page_lens,
      expanded_block_tables.options().dtype(/*dtype=*/torch::kInt32));

  target.graph.expanded_tiling_data = torch::Tensor();
}

ExpandedDecodeMetadata ExpandedDecodeMetadataBuilder::build(
    const ModelParamsView& params) {
  ExpandedDecodeMetadata metadata;
  const auto& host_lengths = params.graph.expanded_kv_seq_lens_vec;
  if (host_lengths.empty()) {
    return metadata;
  }

  metadata.kv_seq_lens = params.graph.expanded_kv_seq_lens;
  metadata.block_table = params.graph.expanded_block_tables;
  metadata.paged_kv_indptr = params.graph.expanded_paged_kv_indptr;
  metadata.paged_kv_indices = params.graph.expanded_paged_kv_indices;
  metadata.paged_kv_last_page_len =
      params.graph.expanded_paged_kv_last_page_len;
  metadata.paged_attention_tiling_data = params.graph.expanded_tiling_data;
  metadata.kv_seq_lens_host = torch::tensor(host_lengths, torch::kInt32);
#if defined(USE_NPU)
  metadata.kv_seq_lens_host_vec.assign(host_lengths.begin(),
                                       host_lengths.end());
#endif
  return metadata;
}

template void ExpandedDecodeMetadataBuilder::populate(ModelParamsView,
                                                      const LlmModelParams&,
                                                      int32_t);
template void ExpandedDecodeMetadataBuilder::populate(ModelParamsView,
                                                      const VlmModelParams&,
                                                      int32_t);

void ExpandedDecodeMetadataBuilder::reset_expanded_decode_metadata(
    ModelParamsView target) {
  target.graph.expanded_kv_seq_lens = torch::Tensor();
  target.graph.expanded_block_tables = torch::Tensor();
  target.graph.expanded_paged_kv_indptr = torch::Tensor();
  target.graph.expanded_paged_kv_indices = torch::Tensor();
  target.graph.expanded_paged_kv_last_page_len = torch::Tensor();
  target.graph.expanded_tiling_data = torch::Tensor();
  target.graph.expanded_kv_seq_lens_vec.clear();
}

bool ExpandedDecodeMetadataBuilder::update_expanded_decode_host_metadata(
    ModelParamsView target) {
  reset_expanded_decode_metadata(target);
  if (target.attention.host.q_seq_lens.empty() ||
      target.attention.host.kv_seq_lens.empty()) {
    return false;
  }
  const auto& q_seq_lens = target.attention.host.q_seq_lens;
  const auto& kv_seq_lens = target.attention.host.kv_seq_lens;
  CHECK_EQ(q_seq_lens.size(), kv_seq_lens.size());
  auto& expanded = target.graph.expanded_kv_seq_lens_vec;
  for (size_t seq_idx = 0; seq_idx < q_seq_lens.size(); ++seq_idx) {
    const int32_t q_len = q_seq_lens[seq_idx];
    const int32_t kv_len = kv_seq_lens[seq_idx];
    CHECK_GE(q_len, 1);
    CHECK_GE(kv_len, q_len);
    for (int32_t token_idx = 0; token_idx < q_len; ++token_idx) {
      expanded.emplace_back(kv_len - q_len + token_idx + 1);
    }
  }
  return true;
}

void ExpandedDecodeMetadataBuilder::update_expanded_decode_metadata(
    ModelParamsView target,
    int32_t block_size) {
  if (!update_expanded_decode_host_metadata(target)) {
    return;
  }
  const auto& block_tables = target.attention.device.block_tables;
  const auto& q_seq_lens = target.attention.host.q_seq_lens;
  CHECK_EQ(block_tables.dim(), 2);
  CHECK_EQ(block_tables.size(/*dim=*/0), q_seq_lens.size())
      << "block table rows must match the request count";
  const auto& host_lengths = target.graph.expanded_kv_seq_lens_vec;
  const auto device = block_tables.device();
  target.graph.expanded_kv_seq_lens = async_h2d_tensor(host_lengths, device);
  const int32_t query_length = q_seq_lens.front();
  const bool uniform = std::ranges::all_of(
      q_seq_lens, [query_length](int32_t len) { return len == query_length; });
  target.graph.expanded_block_tables =
      uniform ? block_tables.repeat_interleave(query_length, /*dim=*/0)
              : block_tables.repeat_interleave(
                    async_h2d_tensor(q_seq_lens, device),
                    /*dim=*/0,
                    /*output_size=*/static_cast<int64_t>(host_lengths.size()));
  populate_expanded_layout(target, block_size);
}

}  // namespace xllm::layer

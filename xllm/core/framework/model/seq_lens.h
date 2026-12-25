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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <ranges>
#include <vector>

#if defined(USE_MUSA)
#include <boost/range/adaptor/transformed.hpp>
#include <boost/range/irange.hpp>
#endif

#include "core/common/constants.h"
#include "core/util/slice.h"
#include "core/util/tensor_helper.h"
#include "core/util/utils.h"

namespace xllm::util {

inline int32_t max_len(const Slice<int32_t>& lens) {
  return lens.empty() ? 0 : *std::max_element(lens.begin(), lens.end());
}

inline int32_t graph_query_width(const std::vector<int32_t>& offsets) {
  return offsets.size() > 1 ? std::max(offsets[1] - offsets[0], /*b=*/1) : 1;
}

template <typename T>
auto q_seq_lens_view(const std::vector<T>& offsets) {
#if defined(USE_MUSA)
  return boost::irange(size_t{1}, std::max(size_t{1}, offsets.size())) |
         boost::adaptors::transformed(
             [&offsets](size_t i) { return offsets[i] - offsets[i - 1]; });
#else
  return std::views::iota(size_t{1}, std::max(size_t{1}, offsets.size())) |
         std::views::transform(
             [&offsets](size_t i) { return offsets[i] - offsets[i - 1]; });
#endif
}

template <typename T>
T max_query_len(const std::vector<T>& q_cu_seq_lens) {
  const auto lengths = q_seq_lens_view(q_cu_seq_lens);
  return lengths.empty() ? 0 : std::ranges::max(lengths);
}

template <typename T>
bool has_multi_token_query(const std::vector<T>& offsets) {
  return std::ranges::any_of(q_seq_lens_view(offsets),
                             [](T length) { return length > 1; });
}

template <typename T>
std::optional<T> uniform_q_len(const std::vector<T>& offsets) {
  const auto lengths = q_seq_lens_view(offsets);
  const T length = lengths.empty() ? 0 : lengths.front();
  if (length <= 0 ||
      !std::ranges::all_of(lengths, [length](T n) { return n == length; })) {
    return std::nullopt;
  }
  return length;
}

template <typename T>
std::vector<T> make_q_seq_lens(const std::vector<T>& offsets) {
  std::vector<T> result(offsets.size() - 1);
  std::adjacent_difference(offsets.begin() + 1, offsets.end(), result.begin());
  return result;
}

template <typename T = int32_t>
void fill_query_start_loc(std::vector<T>& dst, const Slice<int32_t>& lens) {
  dst.assign(lens.size() + 1, /*value=*/T{0});
  std::partial_sum(lens.begin(), lens.end(), dst.begin() + 1, std::plus<T>());
}

template <typename T = int32_t>
std::vector<T> query_start_loc(const Slice<int32_t>& lens) {
  std::vector<T> cumulative_lens;
  fill_query_start_loc(cumulative_lens, lens);
  return cumulative_lens;
}

inline void append_indptr(std::vector<int32_t>& cumulative_lens,
                          int32_t length,
                          int64_t count = 1) {
  if (count > 1) {
    cumulative_lens.reserve(std::max(cumulative_lens.size(), size_t{1}) +
                            count);
  }
  if (cumulative_lens.empty()) {
    cumulative_lens.emplace_back(/*value=*/0);
  }
  int32_t offset = cumulative_lens.back();
  for (; count > 0; --count) {
    offset += length;
    cumulative_lens.emplace_back(offset);
  }
}

inline void fill_query_start_loc(const torch::Tensor& seq_lens,
                                 int64_t num_requests,
                                 torch::Tensor& dst) {
  torch::Tensor cumsum_dst =
      dst.slice(/*dim=*/0, /*start=*/1, /*end=*/num_requests + 1);
  torch::cumsum_out(
      cumsum_dst,
      seq_lens.slice(/*dim=*/0, /*start=*/0, /*end=*/num_requests),
      /*dim=*/0,
      /*dtype=*/torch::kInt32);
}

inline torch::Tensor make_query_start_loc(const torch::Tensor& seq_lens,
                                          int64_t num_requests = -1) {
  if (!seq_lens.defined()) {
    return {};
  }
  num_requests = num_requests < 0 ? seq_lens.numel() : num_requests;
  torch::Tensor cumulative =
      torch::empty({num_requests + 1}, seq_lens.options().dtype(torch::kInt32));
  cumulative[0].fill_(/*value=*/0);
  fill_query_start_loc(seq_lens, num_requests, cumulative);
  return cumulative;
}

inline void pad_query_start_loc(torch::Tensor& cumulative,
                                int64_t filled_size,
                                int64_t total_size) {
  if (total_size <= filled_size) {
    return;
  }
  cumulative.slice(/*dim=*/0, /*start=*/filled_size, /*end=*/total_size)
      .copy_(cumulative
                 .slice(/*dim=*/0,
                        /*start=*/filled_size - 1,
                        /*end=*/filled_size)
                 .expand({total_size - filled_size}),
             /*non_blocking=*/true);
}

inline int32_t kv_page_count(int32_t kv_seq_len, int32_t block_size) {
  return ceil_div(std::max(kv_seq_len, /*b=*/1), block_size);
}

inline int32_t append_paged_kv_indptr(int32_t kv_seq_len,
                                      int64_t max_blocks_per_seq,
                                      int32_t block_size,
                                      std::vector<int32_t>& paged_kv_indptr,
                                      std::vector<int32_t>& last_page_len_out) {
  const int32_t page_count = kv_page_count(kv_seq_len, block_size);
  CHECK_LE(page_count, max_blocks_per_seq)
      << "KV length exceeds block-table capacity, kv_seq_len=" << kv_seq_len
      << ", page_count=" << page_count
      << ", max_blocks_per_seq=" << max_blocks_per_seq;
  append_indptr(paged_kv_indptr, page_count);
  last_page_len_out.emplace_back(
      (std::max(kv_seq_len, /*b=*/1) - 1) % block_size + 1);
  return page_count;
}

template <typename BlockIds>
inline void append_paged_kv_entry(const BlockIds& block_ids,
                                  int32_t kv_seq_len,
                                  int32_t block_size,
                                  std::vector<int32_t>& paged_kv_indptr,
                                  std::vector<int32_t>& paged_kv_indices,
                                  std::vector<int32_t>& last_page_len_out) {
  const int32_t page_count =
      append_paged_kv_indptr(kv_seq_len,
                             static_cast<int64_t>(block_ids.size()),
                             block_size,
                             paged_kv_indptr,
                             last_page_len_out);
  paged_kv_indices.insert(paged_kv_indices.end(),
                          block_ids.begin(),
                          block_ids.begin() + page_count);
}

template <bool Ring, typename BlockIds>
inline int32_t slot_for_position(const BlockIds& block_ids,
                                 int64_t pos,
                                 int64_t block_size,
                                 int64_t block_table_width) {
  if (block_table_width <= 0) {
    return kPadSlotId;
  }
  int64_t block_idx = pos / block_size;
  if (Ring) {
    block_idx %= block_table_width;
  } else if (block_idx >= block_table_width) {
    return kPadSlotId;
  }
  const int32_t block_id = block_ids[block_idx];
  if (block_id < 0) {
    return kPadSlotId;
  }
  return static_cast<int32_t>(static_cast<int64_t>(block_id) * block_size +
                              pos % block_size);
}

template <bool Ring>
inline int32_t compute_slot_mapping(const Slice<int32_t>& block_table,
                                    int64_t pos,
                                    int64_t block_size) {
  const int32_t slot = slot_for_position<Ring>(
      block_table, pos, block_size, static_cast<int64_t>(block_table.size()));
  CHECK_NE(slot, kPadSlotId)
      << "block table index out of range or invalid block id,"
      << " position=" << pos << ", block_size=" << block_size
      << ", block_table_size=" << block_table.size();
  return slot;
}

}  // namespace xllm::util

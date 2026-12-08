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

#include <ATen/Dispatch.h>
#include <glog/logging.h>
#include <musa_runtime.h>

#include <algorithm>

#include "core/kernels/musa/musa_ops_api.h"
#include "torch_musa/csrc/core/MUSAGuard.h"
#include "torch_musa/csrc/core/MUSAStream.h"

namespace xllm::kernel::musa {
namespace {

constexpr int kWarpSize = 32;
constexpr int kHeadsPerBlock = 4;
constexpr int kQueriesPerTile = 4;

struct PagedAttentionShape {
  int64_t query_heads;
  int64_t kv_heads;
  int64_t head_dim;
  int64_t page_size;
  int64_t page_table_stride;
  int64_t query_width;
  int64_t split_count;
};

template <typename T, int kValuesPerLane>
__global__ void paged_attention_partial(const T* query,
                                        const T* keys,
                                        const T* values,
                                        const int32_t* page_table,
                                        const int32_t* kv_lens,
                                        PagedAttentionShape shape,
                                        bool causal,
                                        int64_t sliding_window,
                                        float scale,
                                        float* partial) {
  const auto query_tiles =
      (shape.query_width + kQueriesPerTile - 1) / kQueriesPerTile;
  const int64_t request = blockIdx.x / query_tiles;
  const int64_t head = blockIdx.y * kHeadsPerBlock + threadIdx.y;
  if (head >= shape.query_heads) {
    return;
  }
  const int64_t lane = threadIdx.x;
  const int64_t kv_head = head / (shape.query_heads / shape.kv_heads);
  const int64_t kv_len = kv_lens[request];
  const int64_t split_span =
      (kv_len + shape.split_count - 1) / shape.split_count;
  const int64_t split_start = static_cast<int64_t>(blockIdx.z) * split_span;
  const int64_t split_end = min(split_start + split_span, kv_len);
  const int64_t first_query = (blockIdx.x % query_tiles) * kQueriesPerTile;
  const int64_t query_count = min(shape.query_width - first_query,
                                  static_cast<int64_t>(kQueriesPerTile));

  float query_values[kQueriesPerTile][kValuesPerLane]{};
  float accumulators[kQueriesPerTile][kValuesPerLane]{};
  float maximum[kQueriesPerTile];
  float denominator[kQueriesPerTile]{};
  int64_t kv_start[kQueriesPerTile];
  int64_t kv_end[kQueriesPerTile];
  for (int i = 0; i < query_count; ++i) {
    const int64_t query_idx = first_query + i;
    const int64_t query_pos = kv_len - shape.query_width + query_idx;
    const int64_t offset =
        ((request * shape.query_width + query_idx) * shape.query_heads + head) *
        shape.head_dim;
    maximum[i] = -INFINITY;
    kv_start[i] = sliding_window > 0
                      ? max(query_pos + 1 - sliding_window, int64_t{0})
                      : 0;
    kv_end[i] = causal ? query_pos + 1 : kv_len;
    for (int v = 0; v < kValuesPerLane; ++v) {
      const int64_t dim = lane + v * kWarpSize;
      if (dim < shape.head_dim) {
        query_values[i][v] = static_cast<float>(query[offset + dim]) * scale;
      }
    }
  }
  const int64_t token_start = max(split_start, kv_start[0]);
  const int64_t token_end = min(split_end, kv_end[query_count - 1]);
  for (int64_t token = token_start; token < token_end; ++token) {
    const int64_t page =
        page_table[request * shape.page_table_stride + token / shape.page_size];
    if (page < 0) {
      continue;
    }
    const int64_t cache_offset =
        ((page * shape.page_size + token % shape.page_size) * shape.kv_heads +
         kv_head) *
        shape.head_dim;
    float key_values[kValuesPerLane]{};
    float value_values[kValuesPerLane]{};
    for (int v = 0; v < kValuesPerLane; ++v) {
      const int64_t dim = lane + v * kWarpSize;
      if (dim < shape.head_dim) {
        key_values[v] = static_cast<float>(keys[cache_offset + dim]);
        value_values[v] = static_cast<float>(values[cache_offset + dim]);
      }
    }
    for (int i = 0; i < query_count; ++i) {
      if (token < kv_start[i] || token >= kv_end[i]) {
        continue;
      }
      float score = 0.f;
      for (int v = 0; v < kValuesPerLane; ++v) {
        score += query_values[i][v] * key_values[v];
      }
      for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        score += __shfl_down_sync(0xffffffffu, score, offset, kWarpSize);
      }
      score = __shfl_sync(0xffffffffu, score, 0, kWarpSize);
      const float next_maximum = fmaxf(maximum[i], score);
      const float carry = expf(maximum[i] - next_maximum);
      const float weight = expf(score - next_maximum);
      denominator[i] = denominator[i] * carry + weight;
      maximum[i] = next_maximum;
      for (int v = 0; v < kValuesPerLane; ++v) {
        accumulators[i][v] =
            accumulators[i][v] * carry + value_values[v] * weight;
      }
    }
  }
  for (int i = 0; i < query_count; ++i) {
    const int64_t token_idx = request * shape.query_width + first_query + i;
    const int64_t row =
        ((token_idx * shape.query_heads + head) * shape.split_count +
         blockIdx.z) *
        (shape.head_dim + 2);
    if (lane == 0) {
      partial[row] = maximum[i];
      partial[row + 1] = denominator[i];
    }
    for (int v = 0; v < kValuesPerLane; ++v) {
      const int64_t dim = lane + v * kWarpSize;
      if (dim < shape.head_dim) {
        partial[row + 2 + dim] = accumulators[i][v];
      }
    }
  }
}

template <typename T>
__global__ void merge_attention_splits(const float* partial,
                                       int64_t num_rows,
                                       int64_t head_dim,
                                       int64_t split_count,
                                       T* output) {
  const int64_t row = blockIdx.x * kHeadsPerBlock + threadIdx.y;
  if (row >= num_rows) {
    return;
  }
  const int64_t stride = head_dim + 2;
  const float* splits = partial + row * split_count * stride;
  float maximum = -INFINITY;
  for (int64_t part = 0; part < split_count; ++part) {
    maximum = fmaxf(maximum, splits[part * stride]);
  }
  for (int64_t dim = threadIdx.x; dim < head_dim; dim += kWarpSize) {
    float acc = 0.f;
    float denom = 0.f;
    for (int64_t part = 0; part < split_count; ++part) {
      const float* stats = splits + part * stride;
      if (stats[1] > 0.f) {
        const float scale = expf(stats[0] - maximum);
        denom += stats[1] * scale;
        acc += stats[2 + dim] * scale;
      }
    }
    output[row * head_dim + dim] =
        static_cast<T>(denom > 0.f ? acc / denom : 0.f);
  }
}

}  // namespace

void uniform_paged_attention(const torch::Tensor& query,
                             const torch::Tensor& key_cache,
                             const torch::Tensor& value_cache,
                             const torch::Tensor& page_table,
                             const torch::Tensor& kv_lens,
                             bool causal,
                             int64_t sliding_window,
                             double scale,
                             torch::Tensor& output) {
  const int64_t num_requests = page_table.size(/*dim=*/0);
  CHECK_EQ(kv_lens.numel(), num_requests);
  CHECK(query.is_contiguous() && key_cache.is_contiguous() &&
        value_cache.is_contiguous() && kv_lens.is_contiguous() &&
        output.is_contiguous() && page_table.stride(/*dim=*/1) == 1)
      << "MUSA paged attention requires contiguous query and cache rows";
  const int64_t query_width = query.size(/*dim=*/0) / num_requests;
  const int64_t query_heads = query.size(/*dim=*/1);
  const int64_t head_dim = query.size(/*dim=*/2);
  const int64_t splits =
      std::clamp(page_table.size(/*dim=*/1) / 4, int64_t{1}, int64_t{16});
  const PagedAttentionShape shape{query_heads,
                                  key_cache.size(/*dim=*/2),
                                  head_dim,
                                  key_cache.size(/*dim=*/1),
                                  page_table.stride(/*dim=*/0),
                                  query_width,
                                  splits};
  CHECK_LE(head_dim, 16 * kWarpSize);
  const auto* pages = page_table.const_data_ptr<int32_t>();
  const auto* lengths = kv_lens.const_data_ptr<int32_t>();
  const int64_t num_rows = query.size(/*dim=*/0) * query_heads;
  auto partial = torch::empty({num_rows, splits, head_dim + 2},
                              query.options().dtype(torch::kFloat32));
  const c10::musa::MUSAGuard device_guard(query.device().index());
  const auto stream = c10::musa::getCurrentMUSAStream(query.device().index());
  const int64_t query_tiles =
      (query_width + kQueriesPerTile - 1) / kQueriesPerTile;
  const dim3 grid(num_requests * query_tiles,
                  (query_heads + kHeadsPerBlock - 1) / kHeadsPerBlock,
                  splits);
  const dim3 block(kWarpSize, kHeadsPerBlock);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      query.scalar_type(),
      "uniform_paged_attention",
      [&] {
        const auto launch_partial = [&]<int kValuesPerLane>() {
          paged_attention_partial<scalar_t, kValuesPerLane>
              <<<grid, block, 0, stream.stream()>>>(
                  query.data_ptr<scalar_t>(),
                  key_cache.data_ptr<scalar_t>(),
                  value_cache.data_ptr<scalar_t>(),
                  pages,
                  lengths,
                  shape,
                  causal,
                  sliding_window,
                  static_cast<float>(scale),
                  partial.data_ptr<float>());
        };
        if (head_dim <= 4 * kWarpSize) {
          launch_partial.template operator()<4>();
        } else if (head_dim <= 8 * kWarpSize) {
          launch_partial.template operator()<8>();
        } else {
          launch_partial.template operator()<16>();
        }
        merge_attention_splits<scalar_t>
            <<<(num_rows + kHeadsPerBlock - 1) / kHeadsPerBlock,
               block,
               0,
               stream.stream()>>>(partial.data_ptr<float>(),
                                  num_rows,
                                  head_dim,
                                  splits,
                                  output.data_ptr<scalar_t>());
      });
  const auto error = musaGetLastError();
  CHECK_EQ(error, musaSuccess) << musaGetErrorString(error);
}

}  // namespace xllm::kernel::musa

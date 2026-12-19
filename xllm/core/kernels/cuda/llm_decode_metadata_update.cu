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

#include <cuda_runtime.h>
#include <glog/logging.h>

#include <algorithm>

#include "core/kernels/cuda/llm_decode_metadata_update.h"

namespace xllm::kernel::cuda {
namespace {

constexpr int32_t kThreadsPerBlock = 256;
constexpr int64_t kMaxBlocksPerLaunch = 4096;

template <bool CopyLengths>
__global__ void llm_decode_metadata_update_kernel(
    LlmDecodeMetadataUpdateParams params,
    int64_t max_work_size) {
  const int64_t thread_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx = thread_idx; idx < max_work_size; idx += step) {
    if (idx < params.actual_num_tokens) {
      params.dst_tokens[idx] = params.src_tokens[idx];
      params.dst_positions[idx] = params.src_positions[idx];
      params.dst_new_cache_slots[idx] = params.src_new_cache_slots[idx];
    }
    if (idx >= params.actual_num_tokens && idx < params.padded_num_tokens) {
      params.dst_tokens[idx] = 0;
      params.dst_positions[idx] = 0;
      params.dst_new_cache_slots[idx] = -1;
    }
    if (idx < params.actual_batch_size + 1) {
      if constexpr (CopyLengths) {
        params.dst_kv_seq_lens[idx] = params.src_kv_seq_lens[idx];
      }
      params.dst_paged_kv_indptr[idx] = params.src_paged_kv_indptr[idx];
    }
    if (idx >= params.actual_batch_size + 1 &&
        idx < params.padded_num_requests_ + 1) {
      if constexpr (CopyLengths) {
        params.dst_kv_seq_lens[idx] =
            params.src_kv_seq_lens[params.actual_batch_size];
      }
      params.dst_paged_kv_indptr[idx] =
          params.src_paged_kv_indptr[params.actual_batch_size];
    }
    if (idx < params.actual_batch_size) {
      if constexpr (CopyLengths) {
        params.dst_kv_seq_lens_delta[idx] =
            params.src_kv_seq_lens[idx + 1] - params.src_kv_seq_lens[idx];
      }
      params.dst_paged_kv_last_page_len[idx] =
          params.src_paged_kv_last_page_len[idx];
    }
    if (idx >= params.actual_batch_size && idx < params.padded_num_requests_) {
      if constexpr (CopyLengths) {
        params.dst_kv_seq_lens_delta[idx] = 0;
      }
      params.dst_paged_kv_last_page_len[idx] = 1;
    }
    if (idx < params.actual_indices_size) {
      params.dst_paged_kv_indices[idx] = params.src_paged_kv_indices[idx];
    }
  }
}

}  // namespace

void update_llm_decode_metadata(const LlmDecodeMetadataUpdateParams& params,
                                LlmDecodeMetadataUpdateStream stream) {
  int64_t max_work_size = params.actual_num_tokens;
  if (params.padded_num_tokens + 1 > max_work_size) {
    max_work_size = params.padded_num_tokens + 1;
  }
  if (params.actual_batch_size + 1 > max_work_size) {
    max_work_size = params.actual_batch_size + 1;
  }
  if (params.actual_indices_size > max_work_size) {
    max_work_size = params.actual_indices_size;
  }
  if (max_work_size <= 0) {
    return;
  }
  // Cap the grid size because the kernel already uses a strided loop.
  // This keeps launch overhead bounded for large inputs without reducing
  // coverage.
  const int64_t num_blocks = std::min<int64_t>(
      (max_work_size + kThreadsPerBlock - 1) / kThreadsPerBlock,
      kMaxBlocksPerLaunch);
  if (params.src_kv_seq_lens) {
    llm_decode_metadata_update_kernel<true>
        <<<num_blocks, kThreadsPerBlock, 0, stream>>>(params, max_work_size);
  } else {
    llm_decode_metadata_update_kernel<false>
        <<<num_blocks, kThreadsPerBlock, 0, stream>>>(params, max_work_size);
  }
  const cudaError_t error = cudaGetLastError();
  CHECK_EQ(error, cudaSuccess)
      << "llm_decode_metadata_update kernel launch failed: "
      << cudaGetErrorString(error);
}

}  // namespace xllm::kernel::cuda

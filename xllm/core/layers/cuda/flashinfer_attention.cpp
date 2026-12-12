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

#include "flashinfer_attention.h"

#include "core/kernels/cuda/utils.h"
#include "core/kernels/flashinfer_attention_metadata.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "flashinfer_planinfo.h"
#include "flashinfer_workspace.h"
#include "kernels/cuda/cuda_ops_api.h"
#include "kernels/ops_api.h"
#include "layers/common/attention_metadata.h"

namespace xllm {
namespace layer {

FlashInferAttentionImpl::FlashInferAttentionImpl(int64_t num_heads,
                                                 int64_t head_size,
                                                 float scale,
                                                 int64_t num_kv_heads,
                                                 int64_t sliding_window)
    : BaseAttentionImpl(num_heads,
                        head_size,
                        scale,
                        num_kv_heads,
                        sliding_window),
      decode_use_tensor_core_(kernel::cuda::should_use_tensor_core(
          /*kv_cache_dtype=*/torch::ScalarType::BFloat16,
          num_heads,
          num_kv_heads)) {
  float_workspace_buffer_ = flashinfer::FlashinferWorkspace::get_instance()
                                .get_float_workspace_buffer();
  int_workspace_buffer_ = flashinfer::FlashinferWorkspace::get_instance()
                              .get_int_workspace_buffer();
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
FlashInferAttentionImpl::forward(const AttentionMetadata& attn_metadata,
                                 torch::Tensor& query,
                                 torch::Tensor& key,
                                 torch::Tensor& value,
                                 torch::Tensor& output,
                                 KVCache& kv_cache) {
  if (attn_metadata.max_seq_len() == 0) {
    output = output.view({-1, num_heads_ * head_size_});
    return {output, std::nullopt};
  }
  if (attn_metadata.enable_cuda_graph) {
    CHECK(attn_metadata.plan_info->plan_info.defined())
        << "plan_info plan_info should not be null when enable_cuda_graph is "
           "true";
  }

  query = query.view({-1, num_heads_, head_size_});
  key = key.view({-1, num_kv_heads_, head_size_});
  value = value.view({-1, num_kv_heads_, head_size_});
  output = output.view({-1, num_heads_, head_size_});

  torch::Tensor k_cache = kv_cache.get_k_cache();
  torch::Tensor v_cache = kv_cache.get_v_cache();

  // Only reshape and store to cache if k_cache is properly initialized
  // For prefill without KV cache (e.g., LongCat text encoding), skip this step
  if (k_cache.defined() && k_cache.dim() >= 2) {
    xllm::kernel::ReshapePagedCacheParams reshape_paged_cache_params;
    reshape_paged_cache_params.key = key;
    reshape_paged_cache_params.value = value;
    reshape_paged_cache_params.k_cache = k_cache;
    reshape_paged_cache_params.v_cache = v_cache;
    reshape_paged_cache_params.slot_mapping = attn_metadata.slot_mapping;
    xllm::kernel::reshape_paged_cache(reshape_paged_cache_params);
  }

  if (attn_metadata.is_prefill()) {
    prefill_forward(attn_metadata, query, key, value, output);
  } else if (attn_metadata.is_chunked_prefill()) {
    chunked_prefill_forward(
        attn_metadata, query, key, output, k_cache, v_cache);
  } else {
    decoder_forward(attn_metadata, query, key, output, k_cache, v_cache);
  }

  output = output.view({-1, num_heads_ * head_size_});
  return {output, std::nullopt};
}

void FlashInferAttentionImpl::prefill_forward(
    const AttentionMetadata& attn_metadata,
    torch::Tensor& query,
    torch::Tensor& key,
    torch::Tensor& value,
    torch::Tensor& output) {
  if (attn_metadata.prefill_without_cache) {
    output = kernel::padded_prefill_attention(query, key, value, attn_metadata);
    return;
  }

  std::string backend = xllm::kernel::cuda::determine_attention_backend(
      /*pos_encoding_mode=*/0,
      /*use_fp16_qk_reduction=*/false,
      /*use_custom_mask=*/false);

  if (attn_metadata.enable_cuda_graph) {
    VLOG(kGraphExecutorLogVerboseLevel)
        << "no need to update plan_info for CUDA graph";
  } else {
    flashinfer::update_prefill_plan_info(attn_metadata,
                                         backend,
                                         query.scalar_type(),
                                         key.scalar_type(),
                                         output.scalar_type(),
                                         head_size_,
                                         num_heads_,
                                         num_kv_heads_);
  }

  xllm::kernel::cuda::batch_prefill_with_optional_piecewise_capture(
      attn_metadata.plan_info->uri,
      attn_metadata.plan_info->plan_info,
      float_workspace_buffer_,
      int_workspace_buffer_,
      query,
      key,
      value,
      attn_metadata.q_cu_seq_lens,
      attn_metadata.kv_cu_seq_lens,
      sliding_window_,
      scale_,
      output);
}

void FlashInferAttentionImpl::chunked_prefill_forward(
    const AttentionMetadata& attn_metadata,
    torch::Tensor& query,
    const torch::Tensor& key,
    torch::Tensor& output,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache) {
  // Get block_size from k_cache if defined and has proper dimensions,
  // otherwise use a default value (for prefill without KV cache, e.g., LongCat)
  int64_t block_size = 1;
  if (k_cache.defined() && k_cache.dim() >= 2) {
    block_size = k_cache.size(1);
  }

  if (attn_metadata.enable_cuda_graph) {
    VLOG(kGraphExecutorLogVerboseLevel)
        << "no need to update plan_info for CUDA graph";
  } else {
    flashinfer::update_chunked_prefill_plan_info(attn_metadata,
                                                 query.scalar_type(),
                                                 key.scalar_type(),
                                                 output.scalar_type(),
                                                 head_size_,
                                                 num_heads_,
                                                 num_kv_heads_,
                                                 block_size,
                                                 sliding_window_);
  }

  xllm::kernel::cuda::batch_chunked_prefill(
      attn_metadata.plan_info->uri,
      attn_metadata.plan_info->plan_info,
      float_workspace_buffer_,
      int_workspace_buffer_,
      query,
      k_cache,
      v_cache,
      attn_metadata.paged_kv_indptr,
      attn_metadata.paged_kv_indices,
      attn_metadata.paged_kv_last_page_len,
      sliding_window_,
      scale_,
      output,
      kernel::flashinfer_query_offsets(attn_metadata));
}

void FlashInferAttentionImpl::decoder_forward(
    const AttentionMetadata& attn_metadata,
    torch::Tensor& query,
    const torch::Tensor& key,
    torch::Tensor& output,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache) {
  // Get block_size from k_cache if defined and has proper dimensions,
  // otherwise use a default value (for prefill without KV cache, e.g., LongCat)
  int64_t block_size = 1;
  if (k_cache.defined() && k_cache.dim() >= 2) {
    block_size = k_cache.size(1);
  }

  if (attn_metadata.enable_cuda_graph) {
    VLOG(kGraphExecutorLogVerboseLevel)
        << "no need to update plan_info for CUDA graph";
  } else {
    flashinfer::update_decode_plan_info(attn_metadata,
                                        query.scalar_type(),
                                        key.scalar_type(),
                                        output.scalar_type(),
                                        head_size_,
                                        num_heads_,
                                        num_kv_heads_,
                                        block_size,
                                        sliding_window_,
                                        decode_use_tensor_core_);
  }

  xllm::kernel::cuda::batch_decode(
      attn_metadata.plan_info->uri,
      attn_metadata.plan_info->plan_info,
      float_workspace_buffer_,
      int_workspace_buffer_,
      query,
      k_cache,
      v_cache,
      attn_metadata.paged_kv_indptr,
      attn_metadata.paged_kv_indices,
      attn_metadata.paged_kv_last_page_len,
      sliding_window_,
      scale_,
      output,
      decode_use_tensor_core_,
      kernel::flashinfer_query_offsets(attn_metadata),
      attn_metadata.is_causal);
}

}  // namespace layer
}  // namespace xllm

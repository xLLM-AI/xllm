// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
#pragma once

#include <torch/library.h>
#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace xllm::kernel::npu {

bool supports_sparse_flash_mla_swa();

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sparse_flash_mla_swa_metadata(const torch::Tensor& cu_seqlens_q,
                              const torch::Tensor& kv_seq_lens,
                              const torch::Tensor& ori_block_table,
                              int64_t max_kv_len,
                              int64_t num_heads,
                              int64_t page_size,
                              int64_t max_swa_kv_len);

torch::Tensor sparse_flash_mla_swa(const torch::Tensor& q,
                                   const torch::Tensor& ori_kv,
                                   const torch::Tensor& ori_block_table,
                                   const torch::Tensor& cu_seqlens_q,
                                   const torch::Tensor& kv_seq_lens,
                                   const torch::Tensor& ori_sparse_indices,
                                   const torch::Tensor& ori_topk_length,
                                   const std::optional<torch::Tensor>& sinks,
                                   const torch::Tensor& metadata);

void register_sparse_flash_mla_swa(torch::Library& library);

}  // namespace xllm::kernel::npu

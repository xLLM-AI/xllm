// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include <c10/util/Logging.h>
#include <torch/library.h>
#include <torch/types.h>

#include <array>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>

#include "csrc/ascendc/quant_lightning_indexer_v2_va/op_kernel/quant_lightning_indexer_v2_metadata_va.h"
#include "csrc/npu/ascendc_api.h"
#include "op_plugin/utils/op_api_common_base.h"

namespace xllm_kernel {
namespace {

const auto& indexer_apis() {
  static const std::array apis = {
      std::pair{
          "aclnnXllmKernelQuantLightningIndexerV2Va",
          load_ascendc_api(
              "aclnnXllmKernelQuantLightningIndexerV2Va",
              "aclnnXllmKernelQuantLightningIndexerV2VaGetWorkspaceSize")},
      std::pair{
          "aclnnXllmKernelQuantLightningIndexerV2MetadataVa",
          load_ascendc_api("aclnnXllmKernelQuantLightningIndexerV2MetadataVa",
                           "aclnnXllmKernelQuantLightningIndexerV2MetadataVa"
                           "GetWorkspaceSize")},
      std::pair{
          "aclnnXllmKernelQuantLightningIndexerV3Va",
          load_ascendc_api(
              "aclnnXllmKernelQuantLightningIndexerV3Va",
              "aclnnXllmKernelQuantLightningIndexerV3VaGetWorkspaceSize")},
      std::pair{"aclnnXllmKernelQuantSparseLightningIndexerMetadataVa",
                load_ascendc_api(
                    "aclnnXllmKernelQuantSparseLightningIndexerMetadataVa",
                    "aclnnXllmKernelQuantSparseLightningIndexerMetadataVa"
                    "GetWorkspaceSize")},
  };
  return apis;
}

void GetApiFunc(const char* name,
                const char* /*workspace_name*/,
                void*& launch,
                void*& workspace) {
  for (const auto& [entry, api] : indexer_apis()) {
    if (std::string_view(name) == entry) {
      launch = api.launch;
      workspace = api.workspace;
      return;
    }
  }
  LOG(FATAL) << "Unknown QLI entry point: " << name;
}

void prepare_ascendc_v41_indexer() { indexer_apis(); }

constexpr int64_t kInt8QuantMode = 2;
constexpr int64_t kKeyHeads = 1;
constexpr int64_t kNoReturnValue = 0;
constexpr int64_t kRightDownCausal = 3;
constexpr int64_t kCandidateSource = 1;

torch::Tensor quant_lightning_indexer_v2_metadata_va(
    const torch::Tensor& query_offsets,
    const torch::Tensor& committed_lengths,
    const std::optional<torch::Tensor>& residual_lengths,
    int64_t query_heads,
    int64_t head_dim,
    int64_t topk,
    int64_t max_query_len,
    int64_t max_committed_len,
    int64_t compression_ratio) {
  const torch::DeviceGuard guard(query_offsets.device());
  auto metadata =
      query_offsets.new_empty({optiling::QLI_V2_METADATA_TOTAL_SIZE});
  auto empty = query_offsets.new_empty({0});
  const auto& residual =
      residual_lengths.has_value() ? *residual_lengths : empty;
  const int64_t batch_size = committed_lengths.numel();
  char query_layout[] = "TND";
  char key_layout[] = "PA_BBND";
  char* layout_query = query_layout;
  char* layout_key = key_layout;
  EXEC_NPU_CMD_EXT(aclnnXllmKernelQuantLightningIndexerV2MetadataVa,
                   query_offsets,
                   /*cu_seqlens_k=*/empty,
                   /*seqused_q=*/empty,
                   committed_lengths,
                   residual,
                   query_heads,
                   kKeyHeads,
                   head_dim,
                   topk,
                   kInt8QuantMode,
                   batch_size,
                   max_query_len,
                   max_committed_len,
                   layout_query,
                   layout_key,
                   kRightDownCausal,
                   compression_ratio,
                   metadata);
  return metadata;
}

torch::Tensor quant_sparse_lightning_indexer_metadata(
    const torch::Tensor& query_offsets,
    const torch::Tensor& committed_lengths,
    const std::optional<torch::Tensor>& residual_lengths,
    const torch::Tensor& candidate_lengths,
    int64_t query_heads,
    int64_t head_dim,
    int64_t topk,
    int64_t max_query_len,
    int64_t max_committed_len,
    int64_t compression_ratio) {
  const torch::DeviceGuard guard(query_offsets.device());
  auto metadata =
      query_offsets.new_empty({optiling::QLI_V2_METADATA_TOTAL_SIZE});
  auto empty = query_offsets.new_empty({0});
  const auto& residual =
      residual_lengths.has_value() ? *residual_lengths : empty;
  const int64_t batch_size = committed_lengths.numel();
  char query_layout[] = "TND";
  char key_layout[] = "PA_BBND";
  char* layout_query = query_layout;
  char* layout_key = key_layout;
  EXEC_NPU_CMD_EXT(aclnnXllmKernelQuantSparseLightningIndexerMetadataVa,
                   query_offsets,
                   /*cu_seqlens_k=*/empty,
                   /*seqused_q=*/empty,
                   committed_lengths,
                   residual,
                   candidate_lengths,
                   query_heads,
                   kKeyHeads,
                   head_dim,
                   topk,
                   kInt8QuantMode,
                   batch_size,
                   max_query_len,
                   max_committed_len,
                   layout_query,
                   layout_key,
                   kRightDownCausal,
                   compression_ratio,
                   metadata);
  return metadata;
}

std::tuple<torch::Tensor, torch::Tensor> quant_lightning_indexer_v2_va(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& weights,
    const torch::Tensor& query_scale,
    const torch::Tensor& key_scale,
    const torch::Tensor& query_offsets,
    const torch::Tensor& committed_lengths,
    const std::optional<torch::Tensor>& residual_lengths,
    const torch::Tensor& block_table,
    const torch::Tensor& metadata,
    const std::optional<torch::Tensor>& candidate_blocks,
    int64_t topk,
    int64_t max_query_len,
    int64_t compression_ratio,
    int64_t candidate_mode,
    int64_t candidate_count,
    int64_t candidate_block_size) {
  const torch::DeviceGuard guard(query.device());
  const int64_t rows = query.size(0);
  const int64_t key_heads = key.size(2);
  auto output_options = query.options().dtype(torch::kInt32);
  auto indices = torch::empty({rows, key_heads, topk}, output_options);
  auto values = torch::empty({0}, query.options().dtype(torch::kBFloat16));
  auto candidates =
      candidate_mode == kCandidateSource
          ? torch::empty({rows, key_heads, candidate_count}, output_options)
          : torch::empty({0}, output_options);
  const std::optional<torch::Tensor> absent;
  const int64_t key_page_stride = key.stride(0);
  const int64_t scale_page_stride = key_scale.stride(0);
  char query_layout[] = "TND";
  char key_layout[] = "PA_BBND";
  char* layout_query = query_layout;
  char* layout_key = key_layout;
  EXEC_NPU_CMD_EXT(aclnnXllmKernelQuantLightningIndexerV2Va,
                   query,
                   key,
                   weights,
                   query_scale,
                   key_scale,
                   query_offsets,
                   /*cu_seqlens_k=*/absent,
                   /*seqused_q=*/absent,
                   committed_lengths,
                   residual_lengths,
                   block_table,
                   /*output_idx_offset=*/absent,
                   metadata,
                   candidate_blocks,
                   topk,
                   kInt8QuantMode,
                   max_query_len,
                   layout_query,
                   layout_key,
                   kRightDownCausal,
                   compression_ratio,
                   kNoReturnValue,
                   candidate_mode,
                   candidate_count,
                   candidate_block_size,
                   key_page_stride,
                   scale_page_stride,
                   indices,
                   values,
                   candidates);
  return {indices, candidates};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
quant_lightning_indexer_v3(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& weights,
    const torch::Tensor& query_scale,
    const torch::Tensor& key_scale,
    const torch::Tensor& query_offsets,
    const torch::Tensor& committed_lengths,
    const std::optional<torch::Tensor>& residual_lengths,
    const torch::Tensor& block_table,
    const torch::Tensor& metadata,
    const std::optional<torch::Tensor>& candidate_blocks,
    const std::optional<torch::Tensor>& candidate_lengths,
    int64_t topk,
    int64_t max_query_len,
    int64_t compression_ratio,
    int64_t candidate_mode,
    int64_t candidate_count,
    int64_t candidate_block_size) {
  const torch::DeviceGuard guard(query.device());
  const int64_t rows = query.size(0);
  const int64_t key_heads = key.size(2);
  auto output_options = query.options().dtype(torch::kInt32);
  auto indices = torch::empty({rows, key_heads, topk}, output_options);
  auto values = torch::empty({0}, query.options().dtype(torch::kBFloat16));
  auto candidates =
      candidate_mode == kCandidateSource
          ? torch::empty({rows, key_heads, candidate_count}, output_options)
          : torch::empty({0}, output_options);
  // All-padding rows can be skipped by the source kernel.
  auto lengths = candidate_mode == kCandidateSource
                     ? torch::zeros({rows, key_heads}, output_options)
                     : torch::empty({0}, output_options);
  const std::optional<torch::Tensor> absent;
  const int64_t key_page_stride = key.stride(0);
  const int64_t scale_page_stride = key_scale.stride(0);
  char query_layout[] = "TND";
  char key_layout[] = "PA_BBND";
  char* layout_query = query_layout;
  char* layout_key = key_layout;
  const bool enable_dcp = false;
  const int64_t cp_world = 1;
  const int64_t cp_rank = 0;
  const int64_t cp_kv_cache_interleave_size = 1;
  EXEC_NPU_CMD_EXT(aclnnXllmKernelQuantLightningIndexerV3Va,
                   query,
                   key,
                   weights,
                   query_scale,
                   key_scale,
                   query_offsets,
                   /*cu_seqlens_k=*/absent,
                   /*seqused_q=*/absent,
                   committed_lengths,
                   residual_lengths,
                   block_table,
                   /*output_idx_offset=*/absent,
                   metadata,
                   candidate_blocks,
                   candidate_lengths,
                   /*causal_seqlens_kv_global=*/absent,
                   topk,
                   kInt8QuantMode,
                   max_query_len,
                   layout_query,
                   layout_key,
                   kRightDownCausal,
                   compression_ratio,
                   kNoReturnValue,
                   candidate_mode,
                   candidate_count,
                   candidate_block_size,
                   key_page_stride,
                   scale_page_stride,
                   enable_dcp,
                   cp_world,
                   cp_rank,
                   cp_kv_cache_interleave_size,
                   indices,
                   values,
                   candidates,
                   lengths);
  return {indices, candidates, lengths};
}

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.def("prepare_ascendc_v41_indexer() -> ()", &prepare_ascendc_v41_indexer);
  m.def(
      "quant_lightning_indexer_v2_metadata_va(Tensor query_offsets, Tensor "
      "committed_lengths, "
      "Tensor? residual_lengths, int query_heads, int head_dim, int topk, "
      "int max_query_len, int max_committed_len, int compression_ratio) -> "
      "Tensor");
  m.def(
      "quant_lightning_indexer_v2_va(Tensor query, Tensor key, Tensor weights, "
      "Tensor query_scale, Tensor key_scale, Tensor query_offsets, "
      "Tensor committed_lengths, Tensor? residual_lengths, Tensor block_table, "
      "Tensor metadata, Tensor? candidate_blocks, int topk, int max_query_len, "
      "int compression_ratio, int candidate_mode, int candidate_count, "
      "int candidate_block_size) -> (Tensor, Tensor)");
  m.def(
      "quant_sparse_lightning_indexer_metadata(Tensor query_offsets, Tensor "
      "committed_lengths, Tensor? residual_lengths, Tensor candidate_lengths, "
      "int query_heads, int head_dim, int topk, int max_query_len, int "
      "max_committed_len, int compression_ratio) -> Tensor");
  m.def(
      "quant_lightning_indexer_v3(Tensor query, Tensor key, Tensor weights, "
      "Tensor query_scale, Tensor key_scale, Tensor query_offsets, Tensor "
      "committed_lengths, Tensor? residual_lengths, Tensor block_table, Tensor "
      "metadata, Tensor? candidate_blocks, Tensor? candidate_lengths, int "
      "topk, int max_query_len, int compression_ratio, int candidate_mode, int "
      "candidate_count, int candidate_block_size) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(xllm_kernel, PrivateUse1, m) {
  m.impl("quant_sparse_lightning_indexer_metadata",
         TORCH_FN(quant_sparse_lightning_indexer_metadata));
  m.impl("quant_lightning_indexer_v3", TORCH_FN(quant_lightning_indexer_v3));
  m.impl("quant_lightning_indexer_v2_metadata_va",
         TORCH_FN(quant_lightning_indexer_v2_metadata_va));
  m.impl("quant_lightning_indexer_v2_va",
         TORCH_FN(quant_lightning_indexer_v2_va));
}
}  // namespace
}  // namespace xllm_kernel

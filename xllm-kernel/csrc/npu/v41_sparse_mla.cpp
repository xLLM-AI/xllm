// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include <torch/library.h>
#include <torch/types.h>

#include <limits>
#include <optional>
#include <string_view>

#include "csrc/ascendc/sparse_flash_mla/op_kernel/sparse_flash_mla_kernel_metadata.h"
#include "csrc/npu/ascendc_api.h"
#include "op_plugin/utils/op_api_common_base.h"

namespace xllm_kernel {
namespace {

const AscendcApi& mla_api() {
  static const auto api =
      load_ascendc_api("aclnnXllmKernelSparseFlashMla",
                       "aclnnXllmKernelSparseFlashMlaGetWorkspaceSize");
  return api;
}

const AscendcApi& metadata_api() {
  static const auto api =
      load_ascendc_api("aclnnXllmKernelSparseFlashMlaMetadata",
                       "aclnnXllmKernelSparseFlashMlaMetadataGetWorkspaceSize");
  return api;
}

void GetApiFunc(const char* name,
                const char* /*workspace_name*/,
                void*& launch,
                void*& workspace) {
  const auto& api = std::string_view(name) == "aclnnXllmKernelSparseFlashMla"
                        ? mla_api()
                        : metadata_api();
  launch = api.launch;
  workspace = api.workspace;
}

constexpr int64_t kSwaMaskMode = 4;
constexpr int64_t kNonCausalMaskMode = 0;
constexpr int64_t kNumKvHeads = 1;
constexpr int64_t kCmpCausalMaskMode = 3;
constexpr int64_t kWinRight = 0;
constexpr int64_t kTopkValueMode = 1;
constexpr bool kHasOriKv = true;
constexpr bool kReturnSoftmaxLse = false;

torch::Tensor sparse_flash_mla_metadata(
    const torch::Tensor& cu_seqlens_q,
    const torch::Tensor& seqused_kv,
    const std::optional<torch::Tensor>& seqused_cmp_kv,
    const std::optional<torch::Tensor>& cmp_residual_kv,
    int64_t num_heads_q,
    int64_t head_dim,
    int64_t max_seqlen_q,
    int64_t max_seqlen_kv,
    int64_t max_seqlen_cmp_kv,
    int64_t cmp_topk,
    int64_t cmp_ratio,
    int64_t window_size,
    const std::optional<torch::Tensor>& ori_topk_length,
    int64_t ori_topk) {
  auto output = cu_seqlens_q.new_empty({optiling::SMLA_METADATA_TOTAL_SIZE});
  auto empty = cu_seqlens_q.new_empty({0});
  const int64_t batch_size = seqused_kv.numel();
  const int64_t win_left = window_size - 1;
  const bool has_cmp_kv = cmp_ratio > 0;
  const int64_t cmp_mask_mode = has_cmp_kv ? kCmpCausalMaskMode : 0;
  char layout_q[] = "TND";
  char layout_kv[] = "PA_BBND";
  const auto cmp_lengths = seqused_cmp_kv.value_or(empty);
  const auto residual = cmp_residual_kv.value_or(empty);
  const auto ori_lengths = ori_topk_length.value_or(empty);
  const int64_t ori_mask_mode =
      ori_topk > 0 ? kNonCausalMaskMode : kSwaMaskMode;
  EXEC_NPU_CMD_EXT(aclnnXllmKernelSparseFlashMlaMetadata,
                   cu_seqlens_q,
                   /*cu_seqlens_ori_kv=*/empty,
                   /*cu_seqlens_cmp_kv=*/empty,
                   /*seqused_q=*/empty,
                   seqused_kv,
                   cmp_lengths,
                   residual,
                   ori_lengths,
                   /*cmp_topk_length=*/empty,
                   num_heads_q,
                   kNumKvHeads,
                   head_dim,
                   batch_size,
                   max_seqlen_q,
                   max_seqlen_kv,
                   max_seqlen_cmp_kv,
                   ori_topk,
                   cmp_topk,
                   cmp_ratio,
                   ori_mask_mode,
                   cmp_mask_mode,
                   win_left,
                   kWinRight,
                   layout_q,
                   layout_kv,
                   kHasOriKv,
                   has_cmp_kv,
                   output);
  return output;
}

torch::Tensor sparse_flash_mla(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& block_table,
    const torch::Tensor& cu_seqlens_q,
    const torch::Tensor& seqused_kv,
    const std::optional<torch::Tensor>& cmp_kv,
    const std::optional<torch::Tensor>& cmp_block_table,
    const std::optional<torch::Tensor>& cmp_indices,
    const std::optional<torch::Tensor>& seqused_cmp_kv,
    const std::optional<torch::Tensor>& cmp_residual_kv,
    const std::optional<torch::Tensor>& sinks,
    const torch::Tensor& metadata,
    double softmax_scale,
    int64_t cmp_ratio,
    int64_t window_size,
    const std::optional<torch::Tensor>& ori_sparse_indices,
    const std::optional<torch::Tensor>& ori_topk_length) {
  auto output = torch::empty_like(q);
  auto softmax_lse = torch::empty({0}, q.options().dtype(torch::kFloat32));
  const int64_t win_left = window_size - 1;
  const bool has_cmp_kv = cmp_ratio > 0;
  const int64_t cmp_mask_mode = has_cmp_kv ? kCmpCausalMaskMode : 0;
  const std::optional<torch::Tensor> absent;
  const int64_t ori_mask_mode =
      ori_sparse_indices.has_value() ? kNonCausalMaskMode : kSwaMaskMode;
  char layout_q[] = "TND";
  char layout_kv[] = "PA_BBND";
  // A3 requires a per-head sink. A logit of -inf adds zero softmax mass.
  auto sink_logits = sinks
                         ? *sinks
                         : torch::full({q.size(1)},
                                       -std::numeric_limits<float>::infinity(),
                                       q.options().dtype(torch::kFloat32));
  EXEC_NPU_CMD_EXT(aclnnXllmKernelSparseFlashMla,
                   q,
                   kv,
                   cmp_kv,
                   ori_sparse_indices,
                   cmp_indices,
                   block_table,
                   cmp_block_table,
                   cu_seqlens_q,
                   /*cu_seqlens_ori_kv=*/absent,
                   /*cu_seqlens_cmp_kv=*/absent,
                   /*seqused_q=*/absent,
                   seqused_kv,
                   seqused_cmp_kv,
                   cmp_residual_kv,
                   ori_topk_length,
                   /*cmp_topk_length=*/absent,
                   sink_logits,
                   metadata,
                   softmax_scale,
                   cmp_ratio,
                   ori_mask_mode,
                   cmp_mask_mode,
                   win_left,
                   kWinRight,
                   layout_q,
                   layout_kv,
                   kTopkValueMode,
                   kReturnSoftmaxLse,
                   output,
                   softmax_lse);
  return output;
}

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.def("prepare_ascendc_v41_mla() -> ()", []() {
    mla_api();
    metadata_api();
  });
  m.def(
      "sparse_flash_mla_metadata(Tensor cu_seqlens_q, Tensor seqused_kv, "
      "Tensor? seqused_cmp_kv, Tensor? cmp_residual_kv, int num_heads_q, "
      "int head_dim, int max_seqlen_q, int max_seqlen_kv, "
      "int max_seqlen_cmp_kv, int cmp_topk, int cmp_ratio, int window_size, "
      "Tensor? ori_topk_length=None, int ori_topk=0) -> Tensor");
  m.def(
      "sparse_flash_mla(Tensor q, Tensor kv, Tensor block_table, "
      "Tensor cu_seqlens_q, Tensor seqused_kv, Tensor? cmp_kv, "
      "Tensor? cmp_block_table, Tensor? cmp_indices, Tensor? seqused_cmp_kv, "
      "Tensor? cmp_residual_kv, Tensor? sinks, Tensor metadata, "
      "float softmax_scale, int cmp_ratio, int window_size, "
      "Tensor? ori_sparse_indices=None, Tensor? ori_topk_length=None) -> "
      "Tensor");
}

TORCH_LIBRARY_IMPL(xllm_kernel, PrivateUse1, m) {
  m.impl("sparse_flash_mla_metadata", TORCH_FN(sparse_flash_mla_metadata));
  m.impl("sparse_flash_mla", TORCH_FN(sparse_flash_mla));
}

}  // namespace
}  // namespace xllm_kernel

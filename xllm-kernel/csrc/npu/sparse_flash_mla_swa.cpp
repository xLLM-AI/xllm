// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include "csrc/npu/sparse_flash_mla_swa.h"

#include <acl/acl.h>
#include <dlfcn.h>

#include <cmath>
#include <string_view>

#include "csrc/npu/aclnn/pytorch_npu_helper.hpp"

namespace xllm::kernel::npu {
namespace {

constexpr int64_t kHeadDim = 512;
constexpr int64_t kSparseMaskMode = 0;
constexpr int64_t kNoCompression = 1;
constexpr int64_t kWindowOffset = 0;

}  // namespace

bool supports_sparse_flash_mla_swa() {
  const char* soc = aclrtGetSocName();
  if (soc == nullptr || std::string_view(soc).find("Ascend910_93") != 0) {
    return false;
  }
  static const bool supported = [] {
    char package[] = "ops_transformer";
    char version[128] = {};
    using GetVersionString = aclError (*)(char*, char*);
    const auto get_version_string = reinterpret_cast<GetVersionString>(
        dlsym(RTLD_DEFAULT, /*symbol=*/"aclsysGetVersionStr"));
    if (get_version_string == nullptr ||
        get_version_string(package, version) != ACL_SUCCESS) {
      return false;
    }
    // Early 9.2 builds export the same symbols but reject explicit SWA top-k.
    const std::string_view package_version(version);
    if (package_version != "9.2.0" && package_version != "9.2.1") {
      return false;
    }
    using aclnn::detail::get_op_api_func_addr;
    return get_op_api_func_addr("aclnnSparseFlashMla") &&
           get_op_api_func_addr("aclnnSparseFlashMlaGetWorkspaceSize") &&
           get_op_api_func_addr("aclnnSparseFlashMlaMetadata") &&
           get_op_api_func_addr("aclnnSparseFlashMlaMetadataGetWorkspaceSize");
  }();
  return supported;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sparse_flash_mla_swa_metadata(const torch::Tensor& cu_seqlens_q,
                              const torch::Tensor& kv_seq_lens,
                              const torch::Tensor& ori_block_table,
                              int64_t max_kv_len,
                              int64_t num_heads,
                              int64_t page_size,
                              int64_t max_swa_kv_len) {
  const torch::DeviceGuard guard(kv_seq_lens.device());
  constexpr int64_t kIndexAlignment = 128;
  const int64_t ori_topk =
      ((max_swa_kv_len + kIndexAlignment - 1) / kIndexAlignment) *
      kIndexAlignment;
  auto kv_ends = kv_seq_lens.unsqueeze(/*dim=*/1);
  const auto no_query =
      cu_seqlens_q.slice(/*dim=*/0, /*start=*/1) <=
      cu_seqlens_q.narrow(/*dim=*/0, /*start=*/0, kv_seq_lens.size(/*dim=*/0));
  // SWA tables right-align the live pages after any evicted prefix.
  const auto live_pages =
      ori_block_table.ge(/*other=*/0)
          .sum(
              /*dim=*/1, /*keepdim=*/true, /*dtype=*/torch::kInt32);
  const auto first_live =
      (torch::floor_divide(kv_ends + page_size - 1, page_size) - live_pages)
          .clamp_min(/*min=*/0) *
      page_size;
  auto ori_topk_length =
      (kv_ends - first_live)
          .clamp(/*min=*/0, max_swa_kv_len)
          .masked_fill(no_query.unsqueeze(/*dim=*/1), /*value=*/0);
  auto offsets = torch::arange(ori_topk, kv_seq_lens.options());
  auto ori_sparse_indices = (kv_ends - ori_topk_length + offsets)
                                .masked_fill(offsets >= ori_topk_length,
                                             /*value=*/-1)
                                .unsqueeze(/*dim=*/1);

  constexpr int64_t kMetadataElements = 1024;
  auto metadata = torch::zeros({kMetadataElements}, kv_seq_lens.options());
  const std::optional<torch::Tensor> absent;
  const char* query_layout = "TND";
  const char* paged_layout = "PA_BBND";
  constexpr int64_t kNumKvHeads = 1;
  constexpr int64_t kMaxQueryLen = 1;
  constexpr int64_t kMaxCompressedKvLen = 0;
  constexpr int64_t kCompressedTopk = 0;
  constexpr bool kHasOriKv = true;
  constexpr bool kHasCmpKv = false;
  const int64_t batch_size = kv_seq_lens.numel();
  EXEC_NPU_CMD(aclnnSparseFlashMlaMetadata,
               cu_seqlens_q,
               /*cuSeqlensOriKvOptional=*/absent,
               /*cuSeqlensCmpKvOptional=*/absent,
               /*sequsedQOptional=*/absent,
               kv_seq_lens,
               /*sequsedCmpKvOptional=*/absent,
               /*cmpResidualKvOptional=*/absent,
               ori_topk_length,
               /*cmpTopkLengthOptional=*/absent,
               num_heads,
               kNumKvHeads,
               kHeadDim,
               batch_size,
               kMaxQueryLen,
               max_kv_len,
               kMaxCompressedKvLen,
               ori_topk,
               kCompressedTopk,
               kNoCompression,
               kSparseMaskMode,
               kSparseMaskMode,
               kWindowOffset,
               kWindowOffset,
               query_layout,
               paged_layout,
               kHasOriKv,
               kHasCmpKv,
               metadata);
  return {ori_sparse_indices, ori_topk_length, metadata};
}

torch::Tensor sparse_flash_mla_swa(const torch::Tensor& q,
                                   const torch::Tensor& ori_kv,
                                   const torch::Tensor& ori_block_table,
                                   const torch::Tensor& cu_seqlens_q,
                                   const torch::Tensor& kv_seq_lens,
                                   const torch::Tensor& ori_sparse_indices,
                                   const torch::Tensor& ori_topk_length,
                                   const std::optional<torch::Tensor>& sinks,
                                   const torch::Tensor& metadata) {
  const torch::DeviceGuard guard(q.device());
  const double softmax_scale = 1.0 / std::sqrt(q.size(/*dim=*/-1));
  const std::optional<torch::Tensor> absent;
  auto output = torch::empty_like(q);
  auto lse =
      torch::empty(/*size=*/{0}, q.options().dtype(/*dtype=*/torch::kFloat32));
  char query_layout[] = "TND";
  char paged_layout[] = "PA_BBND";
  constexpr int64_t kLogicalIndices = 1;
  constexpr bool kReturnSoftmaxLse = false;
  EXEC_NPU_CMD(aclnnSparseFlashMla,
               q,
               ori_kv,
               /*cmpKvOptional=*/absent,
               ori_sparse_indices,
               /*cmpSparseIndicesOptional=*/absent,
               ori_block_table,
               /*cmpBlockTableOptional=*/absent,
               cu_seqlens_q,
               /*cuSeqlensOriKvOptional=*/absent,
               /*cuSeqlensCmpKvOptional=*/absent,
               /*sequsedQOptional=*/absent,
               kv_seq_lens,
               /*sequsedCmpKvOptional=*/absent,
               /*cmpResidualKvOptional=*/absent,
               ori_topk_length,
               /*cmpTopkLengthOptional=*/absent,
               sinks,
               metadata,
               softmax_scale,
               kNoCompression,
               kSparseMaskMode,
               kSparseMaskMode,
               kWindowOffset,
               kWindowOffset,
               query_layout,
               paged_layout,
               kLogicalIndices,
               kReturnSoftmaxLse,
               output,
               lse);
  return output;
}

// The worker and the standalone extension use separate Torch namespaces.
void register_sparse_flash_mla_swa(torch::Library& library) {
  library.def("supports_sparse_flash_mla_swa() -> bool",
              torch::dispatch(c10::DispatchKey::CompositeExplicitAutograd,
                              TORCH_FN(supports_sparse_flash_mla_swa)));
  library.def(
      "sparse_flash_mla_swa_metadata(Tensor cu_seqlens_q, Tensor "
      "kv_seq_lens, Tensor ori_block_table, int max_kv_len, int num_heads, "
      "int page_size, int max_swa_kv_len) -> "
      "(Tensor, Tensor, Tensor)",
      torch::dispatch(c10::DispatchKey::PrivateUse1,
                      TORCH_FN(sparse_flash_mla_swa_metadata)));
  library.def(
      "sparse_flash_mla_swa(Tensor q, Tensor ori_kv, Tensor ori_block_table, "
      "Tensor cu_seqlens_q, Tensor kv_seq_lens, Tensor ori_sparse_indices, "
      "Tensor ori_topk_length, Tensor? sinks, Tensor metadata) -> Tensor",
      torch::dispatch(c10::DispatchKey::PrivateUse1,
                      TORCH_FN(sparse_flash_mla_swa)));
}

}  // namespace xllm::kernel::npu

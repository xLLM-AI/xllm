// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include <torch/library.h>
#include <torch/types.h>

#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include "csrc/ascendc/sparse_attn_sharedkv/op_kernel/sparse_attn_sharedkv_metadata.h"
#include "csrc/npu/ascendc_api.h"
#include "op_plugin/utils/op_api_common_base.h"

namespace xllm_kernel {
namespace {

const auto& sparse_attention_apis() {
  static const std::array apis{
      std::pair{"aclnnXllmKernelCompressor",
                load_ascendc_api("aclnnXllmKernelCompressor",
                                 "aclnnXllmKernelCompressorGetWorkspaceSize")},
      std::pair{"aclnnXllmKernelSparseAttnSharedkv",
                load_ascendc_api(
                    "aclnnXllmKernelSparseAttnSharedkv",
                    "aclnnXllmKernelSparseAttnSharedkvGetWorkspaceSize")},
      std::pair{
          "aclnnXllmKernelSparseAttnSharedkvMetadata",
          load_ascendc_api(
              "aclnnXllmKernelSparseAttnSharedkvMetadata",
              "aclnnXllmKernelSparseAttnSharedkvMetadataGetWorkspaceSize")},
      std::pair{"aclnnXllmKernelSparseFlashAttentionLse",
                load_ascendc_api(
                    "aclnnXllmKernelSparseFlashAttentionLse",
                    "aclnnXllmKernelSparseFlashAttentionLseGetWorkspaceSize")},
  };
  return apis;
}

void GetApiFunc(const char* name,
                const char* /*workspace_name*/,
                void*& launch,
                void*& workspace) {
  for (const auto& [api_name, api] : sparse_attention_apis()) {
    if (std::string_view(name) == api_name) {
      launch = api.launch;
      workspace = api.workspace;
      return;
    }
  }
  LOG(FATAL) << "Unknown sparse attention ACLNN entry point: " << name;
}

void prepare_ascendc_sparse_attention() { sparse_attention_apis(); }

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
construct_compressor_output_tensor(const torch::Tensor& x,
                                   const torch::Tensor& norm_weight,
                                   const torch::Tensor& rope_sin,
                                   int64_t cmp_ratio,
                                   int64_t coff,
                                   bool enable_grad) {
  constexpr int64_t kBatchedRank = 3;
  torch::SmallVector<int64_t, 8> cmp_kv_size;
  torch::SmallVector<int64_t, 8> wkv_proj_size;
  torch::SmallVector<int64_t, 8> softmax_res_size;
  torch::SmallVector<int64_t, 8> norm_x_size;
  torch::SmallVector<int64_t, 8> norm_rstd_size;
  torch::Tensor cmp_kv;
  torch::Tensor wkv_proj;
  torch::Tensor softmax_res;
  torch::Tensor norm_x;
  torch::Tensor norm_rstd;
  int64_t cmp_s = 0;
  if (x.dim() == kBatchedRank) {
    cmp_s = (x.size(1) + cmp_ratio - 1) / cmp_ratio;
    cmp_kv_size = {x.size(0), cmp_s, norm_weight.size(0)};
    if (enable_grad) {
      wkv_proj_size = {x.size(0), x.size(1), coff * norm_weight.size(0)};
      softmax_res_size = {
          x.size(0), cmp_s, coff * cmp_ratio, norm_weight.size(0)};
      norm_x_size = {x.size(0), cmp_s, norm_weight.size(0)};
      norm_rstd_size = {x.size(0), cmp_s};
    }
  } else {
    cmp_s = rope_sin.size(0);
    cmp_kv_size = {cmp_s, norm_weight.size(0)};
    if (enable_grad) {
      wkv_proj_size = {x.size(0), coff * norm_weight.size(0)};
      softmax_res_size = {cmp_s, coff * cmp_ratio, norm_weight.size(0)};
      norm_x_size = {cmp_s, norm_weight.size(0)};
      norm_rstd_size = {cmp_s};
    }
  }

  cmp_kv = torch::zeros(cmp_kv_size, x.options().dtype(x.dtype()));
  if (enable_grad) {
    wkv_proj = torch::zeros(wkv_proj_size, x.options().dtype(x.dtype()));
    softmax_res = torch::zeros(softmax_res_size, x.options().dtype(x.dtype()));
    norm_x = torch::zeros(norm_x_size, x.options().dtype(x.dtype()));
    norm_rstd = torch::zeros(norm_rstd_size, x.options().dtype(x.dtype()));
  } else {
    wkv_proj = torch::empty({0}, x.options().dtype(x.dtype()));
    softmax_res = torch::empty({0}, x.options().dtype(x.dtype()));
    norm_x = torch::empty({0}, x.options().dtype(x.dtype()));
    norm_rstd = torch::empty({0}, x.options().dtype(x.dtype()));
  }

  return std::tuple<torch::Tensor,
                    torch::Tensor,
                    torch::Tensor,
                    torch::Tensor,
                    torch::Tensor>(
      cmp_kv, wkv_proj, softmax_res, norm_x, norm_rstd);
}

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
compressor(const torch::Tensor& x,
           const torch::Tensor& wkv,
           const torch::Tensor& wgate,
           torch::Tensor& kv_state,
           torch::Tensor& score_state,
           const torch::Tensor& ape,
           const torch::Tensor& norm_weight,
           const torch::Tensor& rope_sin,
           const torch::Tensor& rope_cos,
           const std::optional<torch::Tensor>& kv_block_table,
           const std::optional<torch::Tensor>& score_block_table,
           const std::optional<torch::Tensor>& cu_seqlens,
           const std::optional<torch::Tensor>& seqused,
           const std::optional<torch::Tensor>& start_pos,
           int64_t rope_head_dim,
           int64_t cmp_ratio,
           int64_t coff,
           double norm_eps,
           int64_t rotary_mode,
           bool enable_grad) {
  constexpr int32_t DIM_1 = 1;
  constexpr int32_t DIM_2 = 2;
  constexpr int32_t DIM_3 = 3;
  constexpr int32_t VALUE_0 = 0;
  const torch::DeviceGuard guard(x.device());
  int64_t x_dim = x.dim();
  CHECK(x_dim == DIM_2 || x_dim == DIM_3)
      << "x dim num[" << x_dim << "] should be 2 or 3";

  int64_t norm_weight_dim = norm_weight.dim();
  CHECK(norm_weight_dim == DIM_1)
      << "norm_weight dim num[" << norm_weight_dim << "] should be 1";

  int64_t rope_sin_dim = rope_sin.dim();
  CHECK(rope_sin_dim == x_dim)
      << "rope_sin dim num[" << rope_sin_dim
      << "] should be equal to x dim num[" << x_dim << "]";

  CHECK(cmp_ratio != VALUE_0) << "cmp_ratio should not be 0";

  std::tuple<torch::Tensor,
             torch::Tensor,
             torch::Tensor,
             torch::Tensor,
             torch::Tensor>
      output = construct_compressor_output_tensor(
          x, norm_weight, rope_sin, cmp_ratio, coff, enable_grad);
  torch::Tensor cmp_kv = std::get<0>(output);
  torch::Tensor wkv_proj = std::get<1>(output);
  torch::Tensor softmax_res = std::get<2>(output);
  torch::Tensor norm_x = std::get<3>(output);
  torch::Tensor norm_rstd = std::get<4>(output);

  EXEC_NPU_CMD_EXT(aclnnXllmKernelCompressor,
                   x,
                   wkv,
                   wgate,
                   kv_state,
                   score_state,
                   ape,
                   norm_weight,
                   rope_sin,
                   rope_cos,
                   kv_block_table,
                   score_block_table,
                   cu_seqlens,
                   seqused,
                   start_pos,
                   rope_head_dim,
                   cmp_ratio,
                   coff,
                   norm_eps,
                   rotary_mode,
                   enable_grad,
                   cmp_kv,
                   wkv_proj,
                   softmax_res,
                   norm_x,
                   norm_rstd);

  return std::tuple<torch::Tensor,
                    torch::Tensor,
                    torch::Tensor,
                    torch::Tensor,
                    torch::Tensor>(
      cmp_kv, wkv_proj, softmax_res, norm_x, norm_rstd);
}

int64_t get_sparse_attn_sharedkv_kv_stride(
    const std::optional<torch::Tensor>& kv) {
  if (!kv.has_value() || !kv.value().defined() || kv.value().dim() == 0) {
    return 0;
  }
  return kv.value().stride(0);
}

torch::Tensor sparse_attn_sharedkv(
    const torch::Tensor& q,
    const std::optional<torch::Tensor>& ori_kv,
    const std::optional<torch::Tensor>& cmp_kv,
    const std::optional<torch::Tensor>& cmp_sparse_indices,
    const std::optional<torch::Tensor>& ori_block_table,
    const std::optional<torch::Tensor>& cmp_block_table,
    const std::optional<torch::Tensor>& cu_seqlens_q,
    const std::optional<torch::Tensor>& cu_seqlens_ori_kv,
    const std::optional<torch::Tensor>& seqused_kv,
    const std::optional<torch::Tensor>& sinks,
    const std::optional<torch::Tensor>& metadata,
    int64_t cmp_ratio,
    int64_t sliding_window) {
  const torch::DeviceGuard guard(q.device());
  auto attn_out = torch::empty(q.sizes(), q.options());
  auto softmax_lse =
      torch::empty(/*size=*/{0}, q.options().dtype(/*dtype=*/torch::kFloat));
  const std::optional<torch::Tensor> none;

  char tnd[] = "TND";
  char bsnd[] = "BSND";
  char pa_nd[] = "PA_ND";
  const bool return_softmax_lse = false;
  const int64_t ori_kv_stride = get_sparse_attn_sharedkv_kv_stride(ori_kv);
  const int64_t cmp_kv_stride = get_sparse_attn_sharedkv_kv_stride(cmp_kv);

  const double softmax_scale = std::pow(q.size(/*dim=*/-1), /*exponent=*/-0.5);
  const int64_t ori_mask_mode = 4;
  const int64_t cmp_mask_mode = 3;
  const int64_t window_left = sliding_window - 1;
  const int64_t window_right = 0;
  char* layout_q = q.dim() == 3 ? tnd : bsnd;
  char* layout_kv = pa_nd;
  EXEC_NPU_CMD_EXT(aclnnXllmKernelSparseAttnSharedkv,
                   q,
                   ori_kv,
                   cmp_kv,
                   /*ori_sparse_indices=*/none,
                   cmp_sparse_indices,
                   ori_block_table,
                   cmp_block_table,
                   cu_seqlens_q,
                   cu_seqlens_ori_kv,
                   /*cu_seqlens_cmp_kv=*/none,
                   /*seqused_q=*/none,
                   seqused_kv,
                   sinks,
                   metadata,
                   softmax_scale,
                   cmp_ratio,
                   ori_mask_mode,
                   cmp_mask_mode,
                   ori_kv_stride,
                   cmp_kv_stride,
                   window_left,
                   window_right,
                   layout_q,
                   layout_kv,
                   return_softmax_lse,
                   attn_out,
                   softmax_lse);
  return attn_out;
}

torch::Tensor sparse_attn_sharedkv_metadata(
    int64_t num_heads_q,
    const torch::Tensor& cu_seqlens_q,
    const std::optional<torch::Tensor>& cu_seqlens_ori_kv,
    const torch::Tensor& seqused_kv,
    int64_t sliding_window,
    int64_t cmp_ratio,
    int64_t cmp_topk) {
  const auto output_device = seqused_kv.device();
  const torch::DeviceGuard guard(output_device);
  const auto options =
      torch::dtype(/*dtype=*/torch::kInt32).device(output_device);
  const auto empty = torch::empty(/*size=*/{0}, options);
  auto output = torch::zeros({optiling::SAS_META_SIZE}, options);
  const auto& cu_seqlens_ori_kv_val =
      cu_seqlens_ori_kv ? *cu_seqlens_ori_kv : empty;

  char tnd[] = "TND";
  char pa_nd[] = "PA_ND";

  const int64_t num_heads_kv = 1;
  const int64_t head_dim = 512;
  const int64_t batch_size = std::max<int64_t>(seqused_kv.numel(), /*b=*/1);
  const int64_t max_seqlen_q = 0;
  const int64_t max_seqlen_kv = 0;
  const int64_t ori_topk = 0;
  const int64_t ori_mask_mode = 4;
  const int64_t cmp_mask_mode = 3;
  const int64_t window_left = sliding_window - 1;
  const int64_t window_right = 0;
  const bool has_ori_kv = true;
  const bool has_cmp_kv = cmp_ratio > 1;
  EXEC_NPU_CMD_EXT(aclnnXllmKernelSparseAttnSharedkvMetadata,
                   cu_seqlens_q,
                   cu_seqlens_ori_kv_val,
                   /*cu_seqlens_cmp_kv=*/empty,
                   /*seqused_q=*/empty,
                   seqused_kv,
                   num_heads_q,
                   num_heads_kv,
                   head_dim,
                   batch_size,
                   max_seqlen_q,
                   max_seqlen_kv,
                   ori_topk,
                   cmp_topk,
                   cmp_ratio,
                   ori_mask_mode,
                   cmp_mask_mode,
                   window_left,
                   window_right,
                   tnd,
                   pa_nd,
                   has_ori_kv,
                   has_cmp_kv,
                   output);

  return output;
}

constexpr int64_t kDim0 = 0;
constexpr int64_t kDim1 = 1;
constexpr int64_t kDim2 = 2;
constexpr int64_t kDim3 = 3;

void check_sparse_flash_attention_lse_inputs(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& sparse_indices,
    int64_t sparse_block_size,
    const std::string& layout_query,
    const std::string& layout_kv) {
  TORCH_CHECK(query.numel() > 0, "Tensor query is empty.");
  TORCH_CHECK(key.numel() > 0, "Tensor key is empty.");
  TORCH_CHECK(value.numel() > 0, "Tensor value is empty.");
  TORCH_CHECK(sparse_indices.numel() > 0, "Tensor sparse_indices is empty.");
  TORCH_CHECK(
      query.dtype() == torch::kFloat16 || query.dtype() == torch::kBFloat16,
      "query should be FLOAT16 or BFLOAT16.");
  TORCH_CHECK(key.dtype() == query.dtype(),
              "key's dtype should be equal to query's dtype.");
  TORCH_CHECK(value.dtype() == query.dtype(),
              "value's dtype should be equal to query's dtype.");
  TORCH_CHECK(sparse_indices.dtype() == torch::kInt32,
              "sparse_indices should be INT32.");
  TORCH_CHECK(sparse_block_size > 0,
              "sparse_block_size should be greater than 0, actual ",
              sparse_block_size,
              ".");
  TORCH_CHECK(layout_query == "BSND" || layout_query == "TND",
              "The layout of query only support BSND and TND, but got ",
              layout_query);
  TORCH_CHECK(!layout_kv.empty(), "layout_kv should not be empty.");
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
construct_sparse_flash_attention_lse_outputs(const torch::Tensor& query,
                                             const torch::Tensor& key,
                                             const std::string& layout_query,
                                             const std::string& layout_kv,
                                             bool return_softmax_lse) {
  torch::SmallVector<int64_t, 8> output_size;
  if (layout_query == "TND") {
    TORCH_CHECK(query.dim() == 3,
                "When the layout of query is TND, the query dimension must be "
                "3, but got ",
                query.dim());
    output_size = {query.size(kDim0), query.size(kDim1), query.size(kDim2)};
  } else {
    TORCH_CHECK(query.dim() == 4,
                "When the layout of query is BSND, the query dimension must "
                "be 4, but got ",
                query.dim());
    output_size = {query.size(kDim0),
                   query.size(kDim1),
                   query.size(kDim2),
                   query.size(kDim3)};
  }

  torch::Tensor attention_output =
      torch::empty(output_size, query.options().dtype(query.dtype()));
  torch::SmallVector<int64_t, 8> softmax_size;
  if (return_softmax_lse) {
    if (query.dim() == 3) {
      const int64_t kv_head_num =
          layout_kv == "PA_BSND" ? key.size(kDim2) : key.size(kDim1);
      softmax_size = {
          kv_head_num,
          query.size(kDim0),
          query.size(kDim1) / kv_head_num,
      };
    } else {
      softmax_size = {
          query.size(kDim0),
          key.size(kDim2),
          query.size(kDim1),
          query.size(kDim2) / key.size(kDim2),
      };
    }
  } else {
    softmax_size = {0};
  }

  torch::Tensor softmax_max =
      torch::empty(softmax_size, query.options().dtype(torch::kFloat32));
  torch::Tensor softmax_sum =
      torch::empty(softmax_size, query.options().dtype(torch::kFloat32));
  return {attention_output, softmax_max, softmax_sum};
}

void run_sparse_flash_attention_lse(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& sparse_indices,
    const std::optional<torch::Tensor>& block_table,
    const std::optional<torch::Tensor>& actual_seq_lengths_query,
    const std::optional<torch::Tensor>& actual_seq_lengths_kv,
    const std::optional<torch::Tensor>& query_rope,
    const std::optional<torch::Tensor>& key_rope,
    double scale_value,
    int64_t sparse_block_size,
    const std::string& layout_query,
    const std::string& layout_kv,
    int64_t sparse_mode,
    int64_t pre_tokens,
    int64_t next_tokens,
    int64_t attention_mode,
    bool return_softmax_lse,
    const torch::Tensor& attention_output,
    const torch::Tensor& softmax_max,
    const torch::Tensor& softmax_sum) {
  const torch::DeviceGuard guard(query.device());
  char* query_layout_ptr = const_cast<char*>(layout_query.c_str());
  char* kv_layout_ptr = const_cast<char*>(layout_kv.c_str());
  EXEC_NPU_CMD_EXT(aclnnXllmKernelSparseFlashAttentionLse,
                   query,
                   key,
                   value,
                   sparse_indices,
                   block_table,
                   actual_seq_lengths_query,
                   actual_seq_lengths_kv,
                   query_rope,
                   key_rope,
                   scale_value,
                   sparse_block_size,
                   query_layout_ptr,
                   kv_layout_ptr,
                   sparse_mode,
                   pre_tokens,
                   next_tokens,
                   attention_mode,
                   return_softmax_lse,
                   attention_output,
                   softmax_max,
                   softmax_sum);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sparse_flash_attention_lse(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& sparse_indices,
    const std::optional<torch::Tensor>& block_table,
    const std::optional<torch::Tensor>& actual_seq_lengths_query,
    const std::optional<torch::Tensor>& actual_seq_lengths_kv,
    const std::optional<torch::Tensor>& query_rope,
    const std::optional<torch::Tensor>& key_rope,
    double scale_value,
    int64_t sparse_block_size,
    std::string_view layout_query,
    std::string_view layout_kv,
    int64_t sparse_mode,
    int64_t pre_tokens,
    int64_t next_tokens,
    int64_t attention_mode,
    bool return_softmax_lse) {
  std::string layout_query_str = std::string(layout_query);
  std::string layout_kv_str = std::string(layout_kv);
  check_sparse_flash_attention_lse_inputs(query,
                                          key,
                                          value,
                                          sparse_indices,
                                          sparse_block_size,
                                          layout_query_str,
                                          layout_kv_str);
  auto outputs = construct_sparse_flash_attention_lse_outputs(
      query, key, layout_query_str, layout_kv_str, return_softmax_lse);
  torch::Tensor attention_output = std::get<0>(outputs);
  torch::Tensor softmax_max = std::get<1>(outputs);
  torch::Tensor softmax_sum = std::get<2>(outputs);
  run_sparse_flash_attention_lse(query,
                                 key,
                                 value,
                                 sparse_indices,
                                 block_table,
                                 actual_seq_lengths_query,
                                 actual_seq_lengths_kv,
                                 query_rope,
                                 key_rope,
                                 scale_value,
                                 sparse_block_size,
                                 layout_query_str,
                                 layout_kv_str,
                                 sparse_mode,
                                 pre_tokens,
                                 next_tokens,
                                 attention_mode,
                                 return_softmax_lse,
                                 attention_output,
                                 softmax_max,
                                 softmax_sum);
  return {attention_output, softmax_max, softmax_sum};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.def("prepare_ascendc_sparse_attention() -> ()",
        &prepare_ascendc_sparse_attention);
  m.def(
      "compressor(Tensor x, Tensor wkv, Tensor wgate, Tensor(a!) kv_state, "
      "Tensor(b!) score_state, Tensor ape, Tensor norm_weight, Tensor "
      "rope_sin, Tensor rope_cos, Tensor? kv_block_table, Tensor? "
      "score_block_table, Tensor? cu_seqlens, Tensor? seqused, Tensor? "
      "start_pos, int rope_head_dim, int cmp_ratio, int coff, float "
      "norm_eps, int rotary_mode, bool enable_grad) -> (Tensor, Tensor, "
      "Tensor, Tensor, Tensor)");
  m.def(
      /*schema=*/
      "sparse_attn_sharedkv(Tensor q, Tensor? ori_kv, Tensor? cmp_kv, "
      "Tensor? cmp_sparse_indices, Tensor? ori_block_table, Tensor? "
      "cmp_block_table, Tensor? cu_seqlens_q, Tensor? cu_seqlens_ori_kv, "
      "Tensor? seqused_kv, Tensor? sinks, Tensor? metadata, "
      "int cmp_ratio, int sliding_window) -> Tensor");
  m.def(
      /*schema=*/
      "sparse_attn_sharedkv_metadata(int num_heads_q, Tensor cu_seqlens_q, "
      "Tensor? cu_seqlens_ori_kv, Tensor seqused_kv, int sliding_window, "
      "int cmp_ratio, int cmp_topk) -> Tensor",
      &sparse_attn_sharedkv_metadata);
  m.def(
      "sparse_flash_attention_lse(Tensor query, Tensor key, Tensor value, "
      "Tensor sparse_indices, Tensor? block_table, Tensor? "
      "actual_seq_lengths_query, Tensor? actual_seq_lengths_kv, Tensor? "
      "query_rope, Tensor? key_rope, float scale_value, int sparse_block_size, "
      "str layout_query, str layout_kv, int sparse_mode, int "
      "pre_tokens=9223372036854775807, int next_tokens=9223372036854775807, "
      "int attention_mode=2, bool return_softmax_lse=False) -> (Tensor, "
      "Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(xllm_kernel, PrivateUse1, m) {
  m.impl("compressor", TORCH_FN(compressor));
  m.impl("sparse_attn_sharedkv", TORCH_FN(sparse_attn_sharedkv));
  m.impl("sparse_flash_attention_lse", TORCH_FN(sparse_flash_attention_lse));
}

}  // namespace xllm_kernel

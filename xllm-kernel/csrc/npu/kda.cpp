// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include <glog/logging.h>
#include <torch/library.h>
#include <torch/types.h>

#include <array>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "csrc/npu/ascendc_api.h"
#include "op_plugin/utils/op_api_common_base.h"

namespace xllm_kernel {
namespace {

using Tensor = torch::Tensor;
using OptionalTensor = std::optional<Tensor>;
constexpr int64_t kChunkSize = 64;

const AscendcApi& recurrent_kda_api() {
  static const AscendcApi api =
      load_ascendc_api("aclnnXllmKernelRecurrentKda",
                       "aclnnXllmKernelRecurrentKdaGetWorkspaceSize");
  return api;
}

const auto& kda_apis() {
  static const std::array apis = {
      std::pair{"aclnnXllmKernelChunkKdaFwd",
                load_ascendc_api("aclnnXllmKernelChunkKdaFwd",
                                 "aclnnXllmKernelChunkKdaFwdGetWorkspaceSize")},
      std::pair{
          "aclnnXllmKernelChunkKdaFwdV2",
          load_ascendc_api("aclnnXllmKernelChunkKdaFwdV2",
                           "aclnnXllmKernelChunkKdaFwdV2GetWorkspaceSize")},
      std::pair{"aclnnXllmKernelRecurrentKda", recurrent_kda_api()},
  };
  return apis;
}

void GetApiFunc(const char* name,
                const char* /*workspace_name*/,
                void*& launch,
                void*& workspace) {
  for (const auto& [api_name, api] : kda_apis()) {
    if (std::string_view(name) == api_name) {
      launch = api.launch;
      workspace = api.workspace;
      return;
    }
  }
  LOG(FATAL) << "Unknown KDA ACLNN entry point: " << name;
}

void prepare_ascendc_kda() { kda_apis(); }

std::tuple<Tensor, Tensor> chunk_kda_fwd(const Tensor& q,
                                         const Tensor& k,
                                         const Tensor& v,
                                         const Tensor& g,
                                         const Tensor& beta,
                                         double scale,
                                         const Tensor& initial_state,
                                         torch::IntArrayRef cu_seqlens,
                                         const OptionalTensor& a_log,
                                         const OptionalTensor& dt_bias,
                                         bool use_gate_in_kernel,
                                         bool safe_gate,
                                         double lower_bound,
                                         bool state_v_first) {
  CHECK_EQ(q.dim(), 4);
  CHECK_EQ(v.dim(), 4);
  CHECK_EQ(cu_seqlens.size(), initial_state.size(0) + 1);
  CHECK_EQ(cu_seqlens.front(), 0);
  CHECK_EQ(cu_seqlens.back(), q.size(0) * q.size(1));
  const torch::DeviceGuard guard(q.device());
  const int64_t batch = q.size(0);
  const int64_t tokens = q.size(1);
  const int64_t heads = v.size(2);
  const int64_t key_dim = q.size(3);
  const int64_t value_dim = v.size(3);
  std::vector<int64_t> chunk_indices;
  chunk_indices.reserve(
      2 * ((batch * tokens + kChunkSize - 1) / kChunkSize + cu_seqlens.size()));
  for (size_t seq = 0; seq + 1 < cu_seqlens.size(); ++seq) {
    CHECK_GT(cu_seqlens[seq + 1], cu_seqlens[seq]);
    const int64_t chunks =
        (cu_seqlens[seq + 1] - cu_seqlens[seq] + kChunkSize - 1) / kChunkSize;
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
      chunk_indices.emplace_back(static_cast<int64_t>(seq));
      chunk_indices.emplace_back(chunk);
    }
  }
  auto output = torch::empty({batch, tokens, heads, value_dim}, q.options());
  auto final_state = torch::empty_like(initial_state);
  const OptionalTensor no_tensor;
  OptionalTensor gk;
  if (!use_gate_in_kernel) {
    gk = torch::empty({batch, heads, tokens, key_dim}, g.options());
  }
  auto aqk = torch::empty({batch, heads, tokens, kChunkSize}, q.options());
  auto akk = torch::empty_like(aqk);
  // Keep the upstream A2 workload threshold for the three-stage prefill.
  const bool use_v2 =
      q.scalar_type() == torch::kBFloat16 && key_dim == 128 &&
      value_dim == 128 &&
      heads * static_cast<int64_t>(chunk_indices.size() / 2) >= 4096;
  const torch::IntArrayRef indices(chunk_indices);
  const char* layout = "BSND";
  const bool disabled = false;
  const bool enabled = true;
  const double epsilon = 1e-6;
  if (use_v2) {
    EXEC_NPU_CMD_EXT(aclnnXllmKernelChunkKdaFwdV2,
                     q,
                     k,
                     v,
                     g,
                     beta,
                     a_log,
                     dt_bias,
                     initial_state,
                     cu_seqlens,
                     indices,
                     layout,
                     scale,
                     kChunkSize,
                     safe_gate,
                     lower_bound,
                     use_gate_in_kernel,
                     state_v_first,
                     /*epsilon=*/epsilon,
                     /*use_qk_l2norm_in_kernel=*/disabled,
                     /*use_beta_sigmoid_in_kernel=*/disabled,
                     /*allow_neg_eigval=*/disabled,
                     /*use_exp2=*/enabled,
                     output,
                     final_state,
                     gk,
                     aqk,
                     akk,
                     no_tensor,
                     no_tensor,
                     no_tensor,
                     no_tensor,
                     no_tensor,
                     no_tensor,
                     no_tensor,
                     no_tensor,
                     no_tensor,
                     no_tensor,
                     no_tensor);
  } else {
    EXEC_NPU_CMD_EXT(aclnnXllmKernelChunkKdaFwd,
                     q,
                     k,
                     v,
                     g,
                     beta,
                     a_log,
                     dt_bias,
                     initial_state,
                     cu_seqlens,
                     indices,
                     layout,
                     scale,
                     kChunkSize,
                     safe_gate,
                     lower_bound,
                     use_gate_in_kernel,
                     state_v_first,
                     output,
                     final_state,
                     gk,
                     aqk,
                     akk,
                     no_tensor,
                     no_tensor,
                     no_tensor,
                     no_tensor,
                     no_tensor,
                     no_tensor);
  }
  return {output, final_state};
}

std::tuple<Tensor, Tensor> recurrent_kda(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& g,
    const Tensor& beta,
    const Tensor& initial_state,
    const Tensor& cu_seqlens,
    const OptionalTensor& ssm_state_indices,
    const OptionalTensor& num_accepted_tokens,
    const OptionalTensor& a_log,
    const OptionalTensor& dt_bias,
    double scale,
    bool inplace_final_state,
    bool use_qk_l2norm_in_kernel,
    bool use_beta_sigmoid_in_kernel,
    bool use_gate_in_kernel,
    bool safe_gate,
    double lower_bound,
    bool state_v_first) {
  const torch::DeviceGuard guard(q.device());
  auto output = torch::empty(v.sizes(), v.options());
  auto final_state =
      inplace_final_state ? initial_state : torch::empty_like(initial_state);
  const char* layout = "TND";
  const bool output_final_state = true;
  const bool allow_neg_eigval = false;
  // The CANN node lists initial_state as both input and output. The generic
  // executor cache corrupts the separate final_state address on reuse.
  auto parameters = CopyTypesV2(q,
                                k,
                                v,
                                g,
                                beta,
                                initial_state,
                                cu_seqlens,
                                ssm_state_indices,
                                a_log,
                                dt_bias,
                                num_accepted_tokens,
                                layout,
                                scale,
                                output_final_state,
                                inplace_final_state,
                                use_qk_l2norm_in_kernel,
                                use_gate_in_kernel,
                                use_beta_sigmoid_in_kernel,
                                allow_neg_eigval,
                                safe_gate,
                                lower_bound,
                                state_v_first,
                                output,
                                final_state);
  const aclrtStream stream = GetAclStream();
  const uint32_t deterministic_level = c10_npu::GetDeterministicLevel();
  const AscendcApi api = recurrent_kda_api();
  RunAclCall("aclnnXllmKernelRecurrentKda",
             [parameters, stream, deterministic_level, api]() {
               InitExecSubTheadCtx(stream);
               at_npu::native::ApplyDeterministicLevel(
                   static_cast<int64_t>(deterministic_level),
                   torch::globalContext().deterministicAlgorithms(),
                   /*isOpapi=*/true);
               InitExecCommonCtx();
               uint64_t workspace_size = 0;
               uint64_t* workspace_size_address = &workspace_size;
               aclOpExecutor* executor = nullptr;
               aclOpExecutor** executor_address = &executor;
               auto converted = ConvertTypesV2(
                   parameters, workspace_size_address, executor_address);
               const int32_t workspace_status = call(
                   ConvertToOpApiFunc(converted, api.workspace), converted);
               CHECK_EQ(workspace_status, ACL_SUCCESS)
                   << "KDA workspace query failed: " << aclGetRecentErrMsg();
               const int32_t result = ExecuteApiFuncV2(
                   api.launch, stream, workspace_size, executor);
               ReleaseConvertTypes(converted);
               ReleaseExecCommonCtx();
               UnInitExecCommonCtx();
               return result;
             });
  return {output, final_state};
}

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.def("prepare_ascendc_kda() -> ()", &prepare_ascendc_kda);
  m.def(
      "chunk_kda_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "float scale, "
      "Tensor initial_state, int[] cu_seqlens, Tensor? a_log, Tensor? dt_bias, "
      "bool use_gate_in_kernel, bool safe_gate, float lower_bound, bool "
      "state_v_first) "
      "-> (Tensor, Tensor)");
  m.def(
      "recurrent_kda(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor(a!) initial_state, "
      "Tensor cu_seqlens, Tensor? ssm_state_indices, Tensor? "
      "num_accepted_tokens, Tensor? a_log, Tensor? dt_bias, "
      "float scale, bool inplace_final_state, bool use_qk_l2norm_in_kernel, "
      "bool use_beta_sigmoid_in_kernel, "
      "bool use_gate_in_kernel, bool safe_gate, float lower_bound, bool "
      "state_v_first) -> (Tensor, Tensor(a!))");
}

TORCH_LIBRARY_IMPL(xllm_kernel, PrivateUse1, m) {
  m.impl("chunk_kda_fwd", &chunk_kda_fwd);
  m.impl("recurrent_kda", &recurrent_kda);
}

}  // namespace
}  // namespace xllm_kernel

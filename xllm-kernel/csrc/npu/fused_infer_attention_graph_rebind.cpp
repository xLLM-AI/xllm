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

// Refreshing the captured decode attention tasks runs the operator's host-side
// preparation once per layer, and on CANN 9.3 that costs 336 us a layer. Every
// layer of one step passes the same shapes, sequence lengths, workspace and
// block table, so the preparation is identical and only the query, key, value,
// output and softmax-lse addresses differ. These two entries prepare one
// repeatable executor for the step and then rebind addresses per layer, which
// gives each layer the parameters it would have computed for itself. A runtime
// that refuses a reusable executor keeps the per-layer preparation.

#include <aclnn/acl_meta.h>
#include <c10/util/Logging.h>
#include <dlfcn.h>
#include <torch/library.h>
#include <torch/types.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "op_plugin/utils/op_api_common_base.h"

namespace xllm_kernel {
namespace {

struct FiaApi {
  void* launch;
  void* workspace;
};

const FiaApi& fia_api() {
  static const FiaApi api = [] {
    void* library = dlopen("libopapi.so", RTLD_LAZY | RTLD_LOCAL);
    if (library == nullptr) {
      return FiaApi{};
    }
    return FiaApi{
        dlsym(library, "aclnnFusedInferAttentionScoreV4"),
        dlsym(library, "aclnnFusedInferAttentionScoreV4GetWorkspaceSize")};
  }();
  return api;
}

// GET_OP_API_FUNC resolves a symbol through a typedef of this name.
using _aclSetAclOpExecutorRepeatable = aclnnStatus (*)(aclOpExecutor*);
using _aclSetInputTensorAddr = aclnnStatus (*)(aclOpExecutor*,
                                               size_t,
                                               aclTensor*,
                                               void*);
using _aclSetOutputTensorAddr = aclnnStatus (*)(aclOpExecutor*,
                                                size_t,
                                                aclTensor*,
                                                void*);
using _aclSetDynamicInputTensorAddr =
    aclnnStatus (*)(aclOpExecutor*, size_t, size_t, aclTensorList*, void*);
using _aclDestroyAclOpExecutor = aclnnStatus (*)(aclOpExecutor*);

// The IR input and output positions the rebinding addresses, taken from
// aclnn_fused_infer_attention_score_v4.h.
constexpr size_t kQueryInput = 0;
constexpr size_t kKeyInput = 1;
constexpr size_t kValueInput = 2;
constexpr size_t kAttentionOutput = 0;
constexpr size_t kSoftmaxLseOutput = 1;

// One step's prepared executor. A prepare and the launches that follow it run
// on one thread, and the compute and prepare threads each keep their own, so
// at most two of these exist and neither needs a lock. The sequence lengths and
// the layout live here because the executor reads them until it is destroyed.
struct PreparedRebind {
  int64_t token = 0;
  aclOpExecutor* executor = nullptr;
  void* workspace_addr = nullptr;
  uint64_t workspace_size = 0;
  aclTensor* query = nullptr;
  aclTensorList* key = nullptr;
  aclTensorList* value = nullptr;
  aclTensor* attention_out = nullptr;
  aclTensor* softmax_lse = nullptr;
  std::vector<int64_t> lengths;
  std::vector<int64_t> lengths_kv;
  std::string layout;
  std::vector<int64_t> query_sizes;
  torch::ScalarType query_dtype = torch::ScalarType::Undefined;
  bool rebinds_softmax_lse = false;
  // Frees the converted tensors, which the executor reads until it is gone.
  std::function<void()> release;
};

thread_local PreparedRebind prepared;
// CANN refuses a reusable executor for some inputs; the caller then prepares
// every layer, and asking again every step would waste a preparation.
thread_local bool reuse_refused = false;
std::atomic<int64_t> next_token{0};

aclTensorList* create_single_tensor_list(aclTensor* tensor) {
  static const auto create_list = GET_OP_API_FUNC(aclCreateTensorList);
  CHECK(create_list != nullptr)
      << "aclCreateTensorList is not available in libopapi.";
  aclTensorList* list = create_list(&tensor, /*size=*/1);
  CHECK(list != nullptr) << "aclCreateTensorList returned nullptr.";
  return list;
}

void release_prepared() {
  if (prepared.executor == nullptr && !prepared.release) {
    return;
  }
  // The launches this executor served may still sit in the task queue, so the
  // release is queued behind them instead of running on this thread.
  static const auto destroy = GET_OP_API_FUNC(aclDestroyAclOpExecutor);
  InitExecCommonCtx();
  const auto stream = GetAclStream();
  aclOpExecutor* executor = prepared.executor;
  std::function<void()> release = std::move(prepared.release);
  RunAclCall("aclDestroyAclOpExecutor", [=]() mutable {
    InitExecSubTheadCtx(stream);
    if (executor != nullptr && destroy != nullptr) {
      destroy(executor);
    }
    if (release) {
      release();
    }
    ReleaseExecCommonCtx();
    return ACL_SUCCESS;
  });
  UnInitExecCommonCtx();
  prepared = PreparedRebind{};
}

int64_t fused_infer_attention_decode_rebind_prepare(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& block_table,
    torch::IntArrayRef q_cu_seq_lens,
    torch::IntArrayRef kv_seq_lens,
    double scale,
    const torch::Tensor& workspace,
    const torch::Tensor& attention_out,
    const torch::Tensor& softmax_lse) {
  if (reuse_refused) {
    return 0;
  }
  const auto head_dim = query.size(/*dim=*/-1);
  const auto kv_width = key.size(/*dim=*/-1);
  CHECK(head_dim > 0 && kv_width % head_dim == 0)
      << "FIA rebind requires whole KV heads";
  CHECK(!q_cu_seq_lens.empty() && q_cu_seq_lens.front() == 0)
      << "FIA query offsets must start at zero";
  const FiaApi& api = fia_api();
  CHECK(api.launch != nullptr && api.workspace != nullptr)
      << "aclnnFusedInferAttentionScoreV4 is not available in libopapi.";
  static const auto set_repeatable =
      GET_OP_API_FUNC(aclSetAclOpExecutorRepeatable);
  CHECK(set_repeatable != nullptr)
      << "aclSetAclOpExecutorRepeatable is not available in libopapi.";
  release_prepared();
  prepared.lengths.assign(q_cu_seq_lens.begin() + 1, q_cu_seq_lens.end());
  prepared.lengths_kv.assign(kv_seq_lens.begin(), kv_seq_lens.end());
  prepared.layout = "TND";
  prepared.query_sizes.assign(query.sizes().begin(), query.sizes().end());
  prepared.query_dtype = query.scalar_type();
  prepared.rebinds_softmax_lse = softmax_lse.numel() > 0;

  InitExecCommonCtx();
  aclTensor* acl_query = ConvertType(query);
  aclTensorList* acl_key = create_single_tensor_list(ConvertType(key));
  aclTensorList* acl_value = create_single_tensor_list(ConvertType(value));
  aclTensor* acl_out = ConvertType(attention_out);
  aclTensor* acl_lse = ConvertType(softmax_lse);
  aclTensor* const no_tensor = nullptr;
  aclIntArray* const no_int_array = nullptr;

  torch::IntArrayRef lengths(prepared.lengths);
  torch::IntArrayRef lengths_kv(prepared.lengths_kv);
  auto* workspace_size_ptr = &prepared.workspace_size;
  auto** executor_ptr = &prepared.executor;
  char* input_layout = prepared.layout.data();
  int64_t num_heads = query.size(/*dim=*/1);
  int64_t num_key_value_heads = kv_width / head_dim;
  int64_t block_size = key.size(1);
  int64_t pre_tokens = INT32_MAX;
  int64_t next_tokens = INT32_MAX;
  int64_t sparse_mode = 0;
  int64_t inner_precise = 0;
  int64_t antiquant_mode = 0;
  int64_t key_antiquant_mode = 0;
  int64_t value_antiquant_mode = 0;
  int64_t query_quant_mode = 0;
  bool softmax_lse_flag = false;

  auto args = ConvertTypes(acl_query,
                           acl_key,
                           acl_value,
                           /*pse_shift=*/no_tensor,
                           /*atten_mask=*/no_tensor,
                           lengths,
                           lengths_kv,
                           /*deq_scale1=*/no_tensor,
                           /*quant_scale1=*/no_tensor,
                           /*deq_scale2=*/no_tensor,
                           /*quant_scale2=*/no_tensor,
                           /*quant_offset2=*/no_tensor,
                           /*antiquant_scale=*/no_tensor,
                           /*antiquant_offset=*/no_tensor,
                           block_table,
                           /*query_padding_size=*/no_tensor,
                           /*kv_padding_size=*/no_tensor,
                           /*key_antiquant_scale=*/no_tensor,
                           /*key_antiquant_offset=*/no_tensor,
                           /*value_antiquant_scale=*/no_tensor,
                           /*value_antiquant_offset=*/no_tensor,
                           /*key_shared_prefix=*/no_tensor,
                           /*value_shared_prefix=*/no_tensor,
                           /*actual_shared_prefix_len=*/no_int_array,
                           /*query_rope=*/no_tensor,
                           /*key_rope=*/no_tensor,
                           /*key_rope_antiquant_scale=*/no_tensor,
                           /*dequant_scale_query=*/no_tensor,
                           /*learnable_sink=*/no_tensor,
                           num_heads,
                           scale,
                           pre_tokens,
                           next_tokens,
                           input_layout,
                           num_key_value_heads,
                           sparse_mode,
                           inner_precise,
                           block_size,
                           antiquant_mode,
                           softmax_lse_flag,
                           key_antiquant_mode,
                           value_antiquant_mode,
                           query_quant_mode,
                           acl_out,
                           acl_lse,
                           workspace_size_ptr,
                           executor_ptr);
  const int32_t status = call(ConvertToOpApiFunc(args, api.workspace), args);
  CHECK(status == ACL_SUCCESS)
      << "aclnnFusedInferAttentionScoreV4 workspace query failed: "
      << aclGetRecentErrMsg();
  CHECK(prepared.executor != nullptr)
      << "FIA workspace query returned no executor.";
  CHECK(prepared.workspace_size <= static_cast<uint64_t>(workspace.nbytes()))
      << "the prepared FIA workspace is smaller than this step needs";
  const aclnnStatus reusable = set_repeatable(prepared.executor);
  if (reusable != ACL_SUCCESS) {
    LOG(WARNING) << "aclSetAclOpExecutorRepeatable returned " << reusable
                 << ", preparing every layer instead: " << aclGetRecentErrMsg();
    reuse_refused = true;
    static const auto destroy = GET_OP_API_FUNC(aclDestroyAclOpExecutor);
    if (destroy != nullptr) {
      destroy(prepared.executor);
    }
    ReleaseConvertTypes(args);
    prepared = PreparedRebind{};
    UnInitExecCommonCtx();
    return 0;
  }
  UnInitExecCommonCtx();

  prepared.token = ++next_token;
  prepared.workspace_addr = workspace.data_ptr();
  prepared.query = acl_query;
  prepared.key = acl_key;
  prepared.value = acl_value;
  prepared.attention_out = acl_out;
  prepared.softmax_lse = acl_lse;
  prepared.release = [args]() mutable { ReleaseConvertTypes(args); };
  return prepared.token;
}

void fused_infer_attention_decode_rebind_launch(
    int64_t token,
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& attention_out,
    const torch::Tensor& softmax_lse) {
  CHECK(token == prepared.token)
      << "this layer's launch does not belong to the prepared step";
  // A layer that does not match the prepared descriptors would read the wrong
  // extent from its own address.
  CHECK(query.sizes() == torch::IntArrayRef(prepared.query_sizes) &&
        query.scalar_type() == prepared.query_dtype)
      << "this layer's query does not match the prepared one";
  static const auto set_input = GET_OP_API_FUNC(aclSetInputTensorAddr);
  static const auto set_output = GET_OP_API_FUNC(aclSetOutputTensorAddr);
  static const auto set_dynamic_input =
      GET_OP_API_FUNC(aclSetDynamicInputTensorAddr);

  CHECK(set_input(
            prepared.executor, kQueryInput, prepared.query, query.data_ptr()) ==
        ACL_SUCCESS)
      << "rebinding the query address failed: " << aclGetRecentErrMsg();
  CHECK(set_dynamic_input(prepared.executor,
                          kKeyInput,
                          /*relative_index=*/0,
                          prepared.key,
                          key.data_ptr()) == ACL_SUCCESS)
      << "rebinding the key address failed: " << aclGetRecentErrMsg();
  CHECK(set_dynamic_input(prepared.executor,
                          kValueInput,
                          /*relative_index=*/0,
                          prepared.value,
                          value.data_ptr()) == ACL_SUCCESS)
      << "rebinding the value address failed: " << aclGetRecentErrMsg();
  CHECK(set_output(prepared.executor,
                   kAttentionOutput,
                   prepared.attention_out,
                   attention_out.data_ptr()) == ACL_SUCCESS)
      << "rebinding the output address failed: " << aclGetRecentErrMsg();
  // The decode graph asks for no softmax lse, so that output is empty and has
  // no address to rebind.
  if (prepared.rebinds_softmax_lse) {
    CHECK(set_output(prepared.executor,
                     kSoftmaxLseOutput,
                     prepared.softmax_lse,
                     softmax_lse.data_ptr()) == ACL_SUCCESS)
        << "rebinding the softmax lse address failed: " << aclGetRecentErrMsg();
  }

  // The launch goes through the same path a torch_npu operator takes, so it
  // lands in the task queue the graph task update window opened on.
  const FiaApi& api = fia_api();
  InitExecCommonCtx();
  const auto stream = GetAclStream();
  void* workspace_addr = prepared.workspace_addr;
  const uint64_t workspace_size = prepared.workspace_size;
  aclOpExecutor* executor = prepared.executor;
  void* launch = api.launch;
  RunAclCall("aclnnFusedInferAttentionScoreV4", [=]() mutable {
    InitExecSubTheadCtx(stream);
    const int32_t result = ExecuteApiFunc(
        launch, stream, workspace_addr, workspace_size, executor);
    ReleaseExecCommonCtx();
    return result;
  });
  UnInitExecCommonCtx();
}

bool fused_infer_attention_decode_rebind_available() {
  const FiaApi& api = fia_api();
  return api.launch != nullptr && api.workspace != nullptr &&
         GET_OP_API_FUNC(aclSetAclOpExecutorRepeatable) != nullptr &&
         GET_OP_API_FUNC(aclSetInputTensorAddr) != nullptr &&
         GET_OP_API_FUNC(aclSetDynamicInputTensorAddr) != nullptr &&
         GET_OP_API_FUNC(aclSetOutputTensorAddr) != nullptr;
}

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.def("fused_infer_attention_decode_rebind_available() -> bool",
        TORCH_FN(fused_infer_attention_decode_rebind_available));
  m.def(
      /*schema=*/
      "fused_infer_attention_decode_rebind_prepare(Tensor query, Tensor key, "
      "Tensor value, Tensor block_table, int[] q_cu_seq_lens, "
      "int[] kv_seq_lens, float scale, Tensor workspace, "
      "Tensor attention_out, Tensor softmax_lse) -> int");
  m.def(
      "fused_infer_attention_decode_rebind_launch(int token, Tensor query, "
      "Tensor key, Tensor value, Tensor attention_out, Tensor softmax_lse) "
      "-> ()");
}

TORCH_LIBRARY_IMPL(xllm_kernel, PrivateUse1, m) {
  m.impl("fused_infer_attention_decode_rebind_prepare",
         TORCH_FN(fused_infer_attention_decode_rebind_prepare));
  m.impl("fused_infer_attention_decode_rebind_launch",
         TORCH_FN(fused_infer_attention_decode_rebind_launch));
}

}  // namespace
}  // namespace xllm_kernel

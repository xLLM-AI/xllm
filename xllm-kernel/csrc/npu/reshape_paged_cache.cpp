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

#include <c10/core/DeviceGuard.h>
#include <c10/util/Exception.h>
#include <c10/util/Logging.h>
#include <torch/library.h>
#include <torch/types.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include <cstdint>

#include "csrc/npu/ascendc_api.h"
#include "csrc/npu/base_format.h"
#include "op_plugin/utils/op_api_common_base.h"

namespace xllm_kernel {
namespace {

namespace a5 {

const AscendcApi& reshape_and_cache_a5_api() {
  static const auto api =
      load_ascendc_api("aclnnXllmKernelReshapeAndCacheA5",
                       "aclnnXllmKernelReshapeAndCacheA5GetWorkspaceSize");
  return api;
}

void GetApiFunc(const char* /*api_name*/,
                const char* /*workspace_name*/,
                void*& launch,
                void*& workspace) {
  const auto& api = reshape_and_cache_a5_api();
  launch = api.launch;
  workspace = api.workspace;
}

void prepare_ascendc_reshape_paged_cache_a5() { reshape_and_cache_a5_api(); }

torch::Tensor reshape_paged_cache_a5(const torch::Tensor& slot_mapping,
                                     const torch::Tensor& key,
                                     const torch::Tensor& value,
                                     torch::Tensor& key_cache,
                                     torch::Tensor& value_cache) {
  CHECK(key.dim() == 3) << "key must be [num_tokens, num_heads, head_dim].";
  CHECK(value.sizes() == key.sizes()) << "value shape must match key.";
  CHECK(key_cache.dim() == 4)
      << "key_cache must be [num_blocks, block_size, num_heads, head_dim].";
  CHECK(value_cache.sizes() == key_cache.sizes())
      << "value_cache shape must match key_cache.";
  CHECK(key.size(1) == key_cache.size(2)) << "KV head count mismatch.";
  CHECK(key.size(2) == key_cache.size(3)) << "KV head dimension mismatch.";
  CHECK(slot_mapping.dim() == 1) << "slot_mapping must be one-dimensional.";
  CHECK(slot_mapping.numel() == key.size(0))
      << "slot_mapping length must match num_tokens.";
  CHECK(slot_mapping.scalar_type() == torch::kInt32)
      << "slot_mapping must use int32.";
  CHECK(key.is_contiguous()) << "key must be contiguous.";
  CHECK(value.is_contiguous()) << "value must be contiguous.";
  CHECK(key_cache.is_contiguous()) << "key_cache must be contiguous.";
  CHECK(value_cache.is_contiguous()) << "value_cache must be contiguous.";
  CHECK(slot_mapping.is_contiguous()) << "slot_mapping must be contiguous.";
  CHECK(key.scalar_type() == torch::kFloat16 ||
        key.scalar_type() == torch::kBFloat16)
      << "A5 reshape_and_cache supports FP16 and BF16.";
  CHECK(key.scalar_type() == value.scalar_type());
  CHECK(key.scalar_type() == key_cache.scalar_type());
  CHECK(key.scalar_type() == value_cache.scalar_type());
  CHECK(key.device() == value.device());
  CHECK(key.device() == key_cache.device());
  CHECK(key.device() == value_cache.device());
  CHECK(key.device() == slot_mapping.device());
  CHECK(key.device().is_privateuseone())
      << "A5 reshape_and_cache inputs must be NPU tensors.";

  if (key.numel() != 0) {
    const torch::DeviceGuard guard(key.device());
    EXEC_NPU_CMD_EXT(aclnnXllmKernelReshapeAndCacheA5,
                     key,
                     value,
                     key_cache,
                     value_cache,
                     slot_mapping,
                     key_cache,
                     value_cache);
  }
  return key_cache;
}

}  // namespace a5

const AscendcApi& reshape_paged_cache_api() {
  static const auto api =
      load_ascendc_api("aclnnXllmKernelReshapePagedCache",
                       "aclnnXllmKernelReshapePagedCacheGetWorkspaceSize");
  return api;
}

void GetApiFunc(const char* /*api_name*/,
                const char* /*workspace_name*/,
                void*& launch,
                void*& workspace) {
  const auto& api = reshape_paged_cache_api();
  launch = api.launch;
  workspace = api.workspace;
}

void prepare_reshape_paged_cache() { reshape_paged_cache_api(); }

void check_cache(const torch::Tensor& input,
                 const torch::Tensor& cache,
                 bool nz) {
  TORCH_CHECK(input.scalar_type() == cache.scalar_type(),
              "Cache must match the input dtype");
  TORCH_CHECK(is_base_format(at_npu::native::get_npu_format(input)),
              "KV inputs must use a base format");
  TORCH_CHECK(cache.dim() == 4 && cache.is_contiguous() && cache.numel() > 0,
              "Expected a contiguous 4D paged cache");
  if (!input.is_contiguous()) {
    const int64_t width = input.size(2);
    TORCH_CHECK(
        input.stride(2) == 1 &&
            (input.size(1) == 1 || input.stride(1) == width) &&
            input.stride(0) >= input.size(1) * width,
        "Expected packed heads and features with nonoverlapping tokens");
  }
  if (nz) {
    const int64_t pack = 32 / input.element_size();
    TORCH_CHECK(input.size(2) % pack == 0 &&
                    cache.size(1) == input.size(1) * (input.size(2) / pack) &&
                    cache.size(3) == pack,
                "FRACTAL_NZ requires 32-byte aligned heads "
                "and matching packed cache dimensions");
  } else {
    TORCH_CHECK(
        cache.size(2) == input.size(1) && cache.size(3) == input.size(2),
        "Expected cache [blocks, page_size, heads, head_dim]");
  }
}

torch::Tensor reshape_paged_cache(const torch::Tensor& slots,
                                  const torch::Tensor& key,
                                  const torch::Tensor& value,
                                  torch::Tensor& key_cache,
                                  torch::Tensor& value_cache) {
  TORCH_CHECK(key.dim() == 3 && value.dim() == 3 &&
                  key.size(0) == value.size(0) && key.size(1) == value.size(1),
              "Expected keys and values with matching token and head counts");
  if (key.size(0) == 0) {
    return key_cache;
  }
  TORCH_CHECK(key.device().is_privateuseone() &&
                  key.device() == value.device() &&
                  key.device() == slots.device() &&
                  key.device() == key_cache.device() &&
                  key.device() == value_cache.device(),
              "KV, caches and slots must be on the same NPU");
  TORCH_CHECK(slots.dim() == 1 && slots.numel() == key.size(0) &&
                  slots.scalar_type() == torch::kInt32 &&
                  slots.is_contiguous() &&
                  is_base_format(at_npu::native::get_npu_format(slots)),
              "Expected one contiguous int32 slot per token");
  TORCH_CHECK(key.scalar_type() == value.scalar_type() &&
                  (key.scalar_type() == torch::kFloat16 ||
                   key.scalar_type() == torch::kBFloat16 ||
                   key.scalar_type() == torch::kInt8),
              "Expected matching FP16, BF16 or INT8 keys and values");

  const int64_t key_format = at_npu::native::get_npu_format(key_cache);
  const int64_t value_format = at_npu::native::get_npu_format(value_cache);
  const bool nz = key_format == ACL_FORMAT_FRACTAL_NZ;
  TORCH_CHECK(nz ? value_format == ACL_FORMAT_FRACTAL_NZ
                 : is_base_format(key_format) && is_base_format(value_format),
              "Both caches must use base format or both use FRACTAL_NZ");
  check_cache(key, key_cache, nz);
  check_cache(value, value_cache, nz);
  const int64_t page_axis = nz ? 2 : 1;
  TORCH_CHECK(key_cache.size(0) == value_cache.size(0) &&
                  key_cache.size(page_axis) == value_cache.size(page_axis),
              "K and V must use the same block count and page size");
  // NoPE binds the same cache twice. Other views can share an arena at
  // different offsets, so comparing the storage alone is too restrictive.
  if (key_cache.data_ptr() == value_cache.data_ptr()) {
    TORCH_CHECK(key.data_ptr() == value.data_ptr() &&
                    key.sizes() == value.sizes() &&
                    (key.size(0) == 1 || key.stride(0) == value.stride(0)),
                "A shared cache requires identical key and value views");
  }

  const torch::DeviceGuard guard(key.device());
  EXEC_NPU_CMD_EXT(aclnnXllmKernelReshapePagedCache,
                   key,
                   value,
                   slots,
                   key_cache,
                   value_cache,
                   key_cache,
                   value_cache);
  return key_cache;
}

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.def("prepare_reshape_paged_cache() -> ()", &prepare_reshape_paged_cache);
  m.def(
      "reshape_paged_cache(Tensor slot_mapping, Tensor keys, Tensor values, "
      "Tensor(a!) key_cache, Tensor(b!) value_cache) -> Tensor(a!)");
  m.def("prepare_ascendc_reshape_paged_cache_a5() -> ()",
        &a5::prepare_ascendc_reshape_paged_cache_a5);
  m.def(
      "reshape_paged_cache_a5(Tensor slot_mapping, Tensor keys, Tensor values, "
      "Tensor(a!) key_cache, Tensor(b!) value_cache) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(xllm_kernel, PrivateUse1, m) {
  m.impl("reshape_paged_cache", TORCH_FN(reshape_paged_cache));
  m.impl("reshape_paged_cache_a5", TORCH_FN(a5::reshape_paged_cache_a5));
}

}  // namespace
}  // namespace xllm_kernel

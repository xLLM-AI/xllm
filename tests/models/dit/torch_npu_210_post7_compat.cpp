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

// Compatibility shims for environments shipping torch_npu 2.10.0.post7, where
// several C++ entry points declared in headers are no longer exported from
// libtorch_npu.so. Enabled only for minimax_h3_vbench50_eval when
// XLLM_ENABLE_TORCH_NPU_210_POST7_COMPAT=ON; unused on upstream torch_npu
// 2.10.0.

#if defined(USE_NPU)

#include <Python.h>
#include <c10/util/ScopeExit.h>
#include <glog/logging.h>
#include <pybind11/embed.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUMacros.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#include <torch_npu/csrc/libs/init_npu.h>

#include <cstdint>

namespace torch_npu {

TORCH_NPU_API void init_npu(const c10::DeviceIndex device_index) {
  CHECK_GE(static_cast<int32_t>(device_index), 0);
  CHECK(Py_IsInitialized())
      << "Initialize the process Python runtime before initializing an NPU";
  const PyGILState_STATE gil_state = PyGILState_Ensure();
  auto gil_guard =
      c10::make_scope_exit([gil_state]() { PyGILState_Release(gil_state); });
  c10_npu::set_device(device_index);
  pybind11::module_::import("torch_npu.npu").attr("init")();
  c10_npu::set_device(device_index);
}

}  // namespace torch_npu

namespace torch::npu {

TORCH_NPU_API void synchronize(int64_t device_index) {
  if (device_index >= 0) {
    const c10_npu::NPUGuard guard(static_cast<c10::DeviceIndex>(device_index));
    c10_npu::device_synchronize();
  } else {
    c10_npu::device_synchronize();
  }
}

}  // namespace torch::npu

namespace at_npu::native {

at::Tensor OpPreparation::apply_tensor_with_format(
    c10::IntArrayRef sizes,
    const c10::TensorOptions& options,
    int64_t format,
    bool keep_format) {
  return at_npu::native::empty_with_format(sizes, options, format, keep_format);
}

}  // namespace at_npu::native

#endif  // defined(USE_NPU)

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

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace xllm {
std::vector<int32_t> default_npu_cpu_affinity(int32_t node_rank,
                                              int32_t nnodes);
// Register the native host and xllm_kernel vendors before the first aclInit.
bool configure_bundled_npu_ops();
bool initialize_npu_startup(std::optional<int32_t> device_index = std::nullopt);
}  // namespace xllm

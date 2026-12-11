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

#include "csrc/npu/atb_adapter/atb_common.h"

using namespace std;

namespace atb {

void npu_reshape_and_cache(const at::Tensor& key,
                           const at::Tensor& value,
                           at::Tensor& key_cache,
                           at::Tensor& value_cache,
                           const at::Tensor& slot_indices);

void npu_rotary_embedding(const at::Tensor& positions,
                          at::Tensor& query,
                          at::Tensor& key,
                          int64_t head_size,
                          const at::Tensor& cos_sin_cache,
                          bool is_neox_style);

}  // namespace atb

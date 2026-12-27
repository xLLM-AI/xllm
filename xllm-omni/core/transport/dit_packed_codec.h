/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.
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
#include <cstddef>
#include <cstdint>

#include "xllm-omni/core/runtime/dit_forward_params.h"

namespace xllm_omni {
class DiTPackedForwardCodec final {
 public:
  DiTPackedForwardCodec(void* data, int64_t capacity)
      : data_(data), capacity_(capacity < 0 ? 0 : capacity) {}
  static bool can_write_input(const DiTForwardInput& input, size_t capacity);
  bool input_write(const DiTForwardInput& input);
  bool input_read(DiTForwardInput& input);
  bool dit_output_write(const DiTForwardOutput& output);
  void write_output_error();
  bool dit_output_read(DiTForwardOutput& output);

 private:
  void* base_address() const { return data_; }
  int64_t size() const { return capacity_; }
  void* data_;
  int64_t capacity_;
};
}  // namespace xllm_omni

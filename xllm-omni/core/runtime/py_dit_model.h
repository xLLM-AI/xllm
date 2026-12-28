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

#include <pybind11/pybind11.h>

#include "xllm-omni/core/framework/model/dit_model_output.h"
#include "xllm-omni/core/framework/model/dit_model_params.h"

namespace xllm_omni {

struct DiTModelContext;
class DiTModelLoader;

class __attribute__((visibility("hidden"))) PyDiTModel final {
 public:
  explicit PyDiTModel(const DiTModelContext& context);
  ~PyDiTModel();

  torch::Device device() const { return device_; }

  void load_model(DiTModelLoader& loader);
  DiTForwardOutput forward(const DiTModelParams& params);

 private:
  torch::Device device_;
  pybind11::object pipeline_;
};

}  // namespace xllm_omni

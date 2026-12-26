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

#include <torch/types.h>

#include <string>

#include "xllm-omni/core/framework/model_loader/dit_model_loader.h"
#include "xllm-omni/core/framework/parallel_state/dit_parallel_args.h"

namespace xllm_omni {

// A construction-time view. Python consumes component metadata before the
// loader releases its weight shards. Process groups live with the worker.
struct DiTModelContext {
  const DiTParallelArgs& parallel;
  const DiTModelLoader& loader;
  torch::TensorOptions tensor_options;
  std::string model_type;
  const std::string& model_impl;
};

}  // namespace xllm_omni

/* Copyright 2025-2026 The xLLM Authors.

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

#include "xllm-diffusion/model_context/dit_model_context.h"

#include <torch/torch.h>
namespace xllm {
DiTModelContext::DiTModelContext(
    const ParallelArgs& input_parallel_args,
    std::unordered_map<std::string, DiTModelArgs> model_args,
    std::unordered_map<std::string, QuantArgs> quant_args,
    const torch::TensorOptions& tensor_options,
    const std::string& model_type)
    : model_args_(std::move(model_args)),
      quant_args_(std::move(quant_args)),
      parallel_args_(input_parallel_args),
      tensor_options_(tensor_options),
      model_type_(model_type) {}

const DiTModelArgs& DiTModelContext::get_model_args(
    const std::string& component) const {
  const auto& itor = model_args_.find(component);
  if (itor != model_args_.end()) {
    return itor->second;
  } else {
    LOG(FATAL) << "model args not found, component:" << component;
    static DiTModelArgs args;
    return args;
  }
}

const QuantArgs& DiTModelContext::get_quant_args(
    const std::string& component) const {
  const auto& itor = quant_args_.find(component);
  if (itor != quant_args_.end()) {
    return itor->second;
  } else {
    LOG(FATAL) << "qunat args not found, component:" << component;
    static QuantArgs args;
    return args;
  }
}

#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MLU) || \
    defined(USE_DCU)
DiTComponentContext DiTModelContext::get_component_context(
    const std::string& component) const {
  return DiTComponentContext(parallel_args_,
                             get_model_args(component),
                             get_quant_args(component),
                             tensor_options_);
}
#endif

}  // namespace xllm

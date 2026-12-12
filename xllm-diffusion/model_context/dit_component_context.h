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

#include <utility>

#include "core/framework/model_context/model_context.h"
#include "xllm-diffusion/model/dit_model_args.h"

namespace xllm {

// Diffusion components retain their own configuration; the layer view is the
// explicit boundary for reusable device layers.
class DiTComponentContext final {
 public:
  DiTComponentContext(const ParallelArgs& parallel_args,
                      DiTModelArgs model_args,
                      const QuantArgs& quant_args,
                      const torch::TensorOptions& tensor_options)
      : model_args_(std::move(model_args)),
        layer_context_(parallel_args,
                       model_args_.layer_args(),
                       quant_args,
                       tensor_options) {}

  const DiTModelArgs& get_model_args() const { return model_args_; }
  const ModelContext& layer_context() const { return layer_context_; }
  const ParallelArgs& get_parallel_args() const {
    return layer_context_.get_parallel_args();
  }
  const QuantArgs& get_quant_args() const {
    return layer_context_.get_quant_args();
  }
  const torch::TensorOptions& get_tensor_options() const {
    return layer_context_.get_tensor_options();
  }

 private:
  DiTModelArgs model_args_;
  ModelContext layer_context_;
};

}  // namespace xllm

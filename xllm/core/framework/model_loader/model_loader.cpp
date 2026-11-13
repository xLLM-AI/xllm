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

#include "core/framework/model_loader/model_loader.h"

#include <memory>
#include <utility>

#include "core/framework/model/model_weight_loader.h"
#include "core/framework/model_loader/hf_model_loader.h"

namespace xllm {

std::unique_ptr<ModelLoader> ModelLoader::create(
    std::string model_weights_path,
    const std::string& backend,
    const ModelArgsAdapter& transform_model_args) {
  return std::make_unique<HFModelLoader>(
      std::move(model_weights_path), backend, transform_model_args);
}

void load_draft_token_offsets(const StateDict& state_dict,
                              torch::Tensor& offsets) {
  if (!offsets.defined()) {
    const torch::Tensor d2t = state_dict.get_tensor(/*tensor_name=*/"d2t");
    if (d2t.defined()) {
      offsets = d2t.clone();
    }
  }
}

}  // namespace xllm

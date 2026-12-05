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

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/framework/model_loader/hf_model_args.h"

namespace xllm {

ModelArgsAdapter build_draft_model_args_adapter(std::string_view algorithm,
                                                std::string_view model_impl);

void apply_block_diffusion_target_config(ModelArgs& args,
                                         const std::string& draft_model_path);

// Returns zero-based post-layer capture indices from a draft checkpoint.
std::vector<int32_t> read_capture_layer_ids(
    const std::string& model_weights_path);

void configure_target_capture_layers(ModelArgs& args,
                                     const std::string& draft_model_path,
                                     std::string_view algorithm);

}  // namespace xllm

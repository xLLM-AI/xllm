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

#include <optional>
#include <string>
#include <string_view>

#include "core/framework/model_loader/hf_model_args.h"

namespace xllm {

ModelArgsAdapter build_draft_model_args_adapter(
    std::string_view algorithm,
    std::string_view model_impl,
    const ModelArgs* target_args = nullptr);

void apply_block_diffusion_target_config(ModelArgs& args,
                                         const std::string& draft_model_path);

ModelArgsAdapter build_target_model_args_adapter(
    std::string_view algorithm,
    const std::optional<std::string>& draft_model_path);

}  // namespace xllm

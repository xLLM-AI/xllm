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

#include <string>
#include <unordered_map>

namespace xllm_omni {
class DiTModelPolicy;

namespace policies {

// The registered policies have static lifetime and carry no service state.
using Registry = std::unordered_map<std::string, const DiTModelPolicy*>;

void register_flux(Registry& registry);
void register_flux2(Registry& registry);
void register_minimax_h3(Registry& registry);
void register_minimax_h3_image(Registry& registry);
void register_qwen_image_edit(Registry& registry);
void register_wan_i2v(Registry& registry);

}  // namespace policies
}  // namespace xllm_omni

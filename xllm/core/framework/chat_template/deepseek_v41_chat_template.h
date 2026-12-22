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

#include <string_view>

#include "core/framework/chat_template/deepseek_v4_chat_template.h"

namespace xllm {

inline constexpr std::string_view kDeepseekImagePlaceholder =
    "<｜deepseek_image｜>";

class DeepseekV41ChatTemplate final : public DeepseekV4ChatTemplate {
 public:
  explicit DeepseekV41ChatTemplate(std::string bos_token = {});

 private:
  std::optional<MediaContent> project_media(const Message& message,
                                            size_t first_image) const override;
};

}  // namespace xllm

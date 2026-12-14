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

#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "core/common/message.h"
#include "core/common/types.h"

namespace xllm {

struct MessageFeatures {
  bool has_tool_calls = false;
  bool has_tool_responses = false;
  bool has_string_content = false;
};

struct TemplateInputs {
  nlohmann::ordered_json messages;
  nlohmann::ordered_json tools;
  MessageFeatures features;
};

std::string_view template_modality(const std::string& type);

template <typename Write>
void project_media_part(const std::string& type,
                        bool use_modality_as_content_type,
                        Write write) {
  const std::string_view modality = template_modality(type);
  if (use_modality_as_content_type && !modality.empty()) {
    write("type", modality);
    write(modality, "mm place holder");
    return;
  }
  write("type", type);
  if (!modality.empty()) {
    write(modality, "mm place holder");
  }
  write(type, "mm place holder");
}

TemplateInputs make_template_inputs(const ChatMessages& messages,
                                    const std::vector<JsonTool>& json_tools,
                                    bool use_modality_as_content_type = false);

}  // namespace xllm

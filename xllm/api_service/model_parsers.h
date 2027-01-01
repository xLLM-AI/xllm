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
#include <utility>

#include "core/common/options.h"
#include "core/framework/config/model_config.h"
#include "function_call/function_call_parser.h"
#include "parser/reasoning_parser.h"

namespace xllm {

inline bool resolve_model_parsers(const std::string& model_type,
                                  Options& options) {
  const auto& config = ModelConfig::get_instance();
  const auto& tool_parser = config.tool_call_parser();
  auto tool = function_call::FunctionCallParser::get_parser_auto(tool_parser,
                                                                 model_type);
  if (tool.empty() && !tool_parser.empty()) {
    return false;
  }
  const auto& reasoning_parser = config.reasoning_parser();
  auto reasoning =
      ReasoningParser::get_parser_auto(reasoning_parser, model_type);
  if (reasoning.empty() && !reasoning_parser.empty()) {
    return false;
  }
  options.tool_call_parser(std::move(tool))
      .reasoning_parser(std::move(reasoning));
  return true;
}

}  // namespace xllm

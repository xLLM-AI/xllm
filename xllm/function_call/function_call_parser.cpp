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

#include "function_call_parser.h"

#include <ranges>
#include <unordered_map>
#include <utility>

#include "absl/strings/str_join.h"
#include "core/framework/model/model_type.h"
#include "core/util/uuid.h"
#include "deepseekv32_detector.h"
#include "deepseekv3_detector.h"
#include "function_call/kimik3_detector.h"
#include "glm45_detector.h"
#include "glm47_detector.h"
#include "kimik2_detector.h"
#include "qwen25_detector.h"
#include "qwen3_coder_detector.h"

namespace xllm {
namespace function_call {

namespace {

const std::unordered_map<std::string, std::string> model_parsers = {
    {"qwen2", "qwen25"},
    {"qwen3", "qwen25"},
    {"qwen3_coder", "qwen3_coder"},
    {"qwen35", "qwen3_coder"},
    {"kimi_k2", "kimi_k2"},
    {"kimi_k25", "kimi_k2"},
    {"kimi_k3", "kimi_k3"},
    {"kimi_k31", "kimi_k3"},
    {"deepseek_v3", "deepseekv3"},
    {"deepseek_v32", "deepseekv32"},
    {"deepseek_v4", "deepseekv4"},
    {"deepseek_v4_mtp", "deepseekv4"},
    {"deepseek_v41", "deepseekv41"},
    {"glm_moe_dsa", "glm5"},
    {"glm_moe_dsa_mtp", "glm5"},
};

struct DetectorFactory {
  std::unique_ptr<BaseFormatDetector> (*create_)();
  bool parses_response_envelope_ = false;
};

template <typename Detector>
std::unique_ptr<BaseFormatDetector> create_detector() {
  return std::make_unique<Detector>();
}

const std::unordered_map<std::string, DetectorFactory> detector_factories = {
    {"qwen25", {create_detector<Qwen25Detector>}},
    {"qwen3_coder", {create_detector<Qwen3CoderDetector>}},
    {"kimi_k2", {create_detector<KimiK2Detector>}},
    {"kimi_k3", {create_detector<KimiK3Detector>, true}},
    {"deepseekv3", {create_detector<DeepSeekV3Detector>}},
    {"deepseekv32", {create_detector<DeepSeekV32Detector>}},
    {"deepseekv4", {create_detector<DeepSeekV4Detector>}},
    {"deepseekv41", {create_detector<DeepSeekV4Detector>}},
    {"glm45", {create_detector<Glm45Detector>}},
    {"glm47", {create_detector<Glm47Detector>}},
    {"glm5", {create_detector<Glm47Detector>}},
};

}  // namespace

std::string FunctionCallParser::get_parser_auto(const std::string& parser,
                                                const std::string& model_type) {
  if (parser.empty() && is_kimi_k3_family(model_type)) {
    return "kimi_k3";
  }
  if (parser == "auto") {
    const auto it = model_parsers.find(model_type);
    CHECK(it != model_parsers.end())
        << "Unsupported model type for auto tool call parser: " << model_type
        << ". Supported model types are: "
        << absl::StrJoin(std::views::keys(model_parsers), /*separator=*/", ");
    LOG(INFO) << "Using tool call parser: " << it->second
              << " for model type: " << model_type;
    return it->second;
  }
  if (parser == "qwen2" || parser == "qwen3" || parser == "qwen35") {
    return model_parsers.at(parser);
  }
  CHECK(parser.empty() || detector_factories.contains(parser))
      << "Unsupported tool call parser: " << parser
      << ". Supported parsers are: "
      << absl::StrJoin(std::views::keys(detector_factories),
                       /*separator=*/", ");
  return parser;
}

bool parses_response_envelope(const std::string& format) {
  const auto it = detector_factories.find(format);
  return it != detector_factories.end() && it->second.parses_response_envelope_;
}

FunctionCallParser::FunctionCallParser(const std::vector<JsonTool>& tools,
                                       const std::string& tool_call_parser)
    : tools_(tools) {
  const auto it = detector_factories.find(tool_call_parser);
  CHECK(it != detector_factories.end())
      << "Unsupported tool_call_parser: " << tool_call_parser;
  detector_ = it->second.create_();
  parses_response_envelope_ = it->second.parses_response_envelope_;
}

bool FunctionCallParser::should_parse(const std::string& text) const {
  return parses_response_envelope_ || detector_->has_tool_call(text);
}

std::tuple<std::string, std::vector<ToolCallItem>>
FunctionCallParser::parse_non_stream(const std::string& full_text) {
  auto [text, calls] = detector_->detect_and_parse(full_text, tools_);
  if (calls.empty() && !parses_response_envelope_) {
    return {full_text, std::move(calls)};
  }
  return {std::move(text), std::move(calls)};
}

StreamingParseResult FunctionCallParser::parse_streaming_increment(
    const std::string& new_text) {
  return detector_->parse_streaming_increment(new_text, tools_);
}

namespace utils {

thread_local ShortUUID short_uuid;

std::string generate_tool_call_id() { return "call_" + short_uuid.random(); }

}  // namespace utils

}  // namespace function_call
}  // namespace xllm

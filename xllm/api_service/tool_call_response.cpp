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

#include "api_service/tool_call_response.h"

#include <glog/logging.h>

#include <exception>
#include <utility>

#include "api_service/stream_output_parser.h"
#include "function_call/function_call_parser.h"

namespace xllm::api_service {

bool check_for_unstreamed_tool_args(
    const std::shared_ptr<StreamOutputParser>& stream_parser,
    size_t index,
    const SendFunc& send_func) {
  if (auto* parser = stream_parser->get_tool_call_parser(index)) {
    const auto tail = parser->detector().unstreamed_arguments();
    return tail.parameters.empty() ||
           send_func(tail.parameters, tail.tool_index);
  }
  return true;
}

bool should_run_tool_call_parser(const std::vector<JsonTool>& tools,
                                 const std::string& parser_format) {
  return !parser_format.empty() &&
         (!tools.empty() ||
          function_call::parses_response_envelope(parser_format));
}

void process_tool_calls(proto::ChatChoice& choice,
                        const std::vector<JsonTool>& tools,
                        const std::string& parser_format) {
  auto* message = choice.mutable_message();
  function_call::FunctionCallParser parser(tools, parser_format);
  if (!parser.should_parse(message->content())) {
    return;
  }

  try {
    auto [text, calls] = parser.parse_non_stream(message->content());
    for (auto& call : calls) {
      auto* tool_call = message->add_tool_calls();
      tool_call->set_id(function_call::utils::generate_tool_call_id());
      tool_call->set_type("function");
      auto* function = tool_call->mutable_function();
      if (call.name) {
        function->set_name(std::move(*call.name));
      }
      function->set_arguments(std::move(call.parameters));
    }
    message->set_content(std::move(text));
    if (!calls.empty() && choice.finish_reason() == "stop") {
      choice.set_finish_reason(/*value=*/"tool_calls");
    }
  } catch (const std::exception& e) {
    message->clear_tool_calls();
    LOG(ERROR) << "Tool call parsing error: " << e.what();
  }
}

}  // namespace xllm::api_service

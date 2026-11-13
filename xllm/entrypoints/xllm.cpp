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

#include <glog/logging.h>

#include <cstdint>
#include <filesystem>
#include <string>

#include "core/distributed_runtime/llm_master.h"
#include "core/framework/config/config_utils.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model_loader/hf_model_config.h"
#include "function_call/function_call_parser.h"
#include "parser/reasoning_parser.h"
#include "server/server_startup.h"
#include "server/xllm_server.h"

namespace xllm {
namespace {
int32_t serve_language_model() {
  ModelConfig& model_config = ModelConfig::get_instance();
  const auto model_path =
      std::filesystem::path(model_config.model()).lexically_normal();
  const ResolvedModel model =
      resolve_checkpoint_model(model_path,
                               model_config.language_model_only(),
                               ExecutionConfig::get_instance().extension_impl(),
                               model_config.model_impl());
  CHECK(!model.model_type.empty())
      << "Missing config.json or model_type in " << model_path;
  model_config.tool_call_parser(
      function_call::FunctionCallParser::get_parser_auto(
          model_config.tool_call_parser(), model.model_type));
  model_config.reasoning_parser(ReasoningParser::get_parser_auto(
      model_config.reasoning_parser(), model.model_type));

  auto options = prepare_server_options(model);
  if (!options) {
    return 1;
  }
  if (options->node_rank() == 0) {
    config::dump_startup_config();
  }
  LLMMaster master(*options);
  master.run();
  if (options->node_rank() != 0 &&
      !LoadConfig::get_instance().enable_vmm_weights()) {
    master.wait();
    return 0;
  }

  XllmServer server;
  return server.start(master) ? 0 : 1;
}

}  // namespace
}  // namespace xllm

int main(int argc, char** argv) {
  return xllm::server_main(argc, argv, xllm::serve_language_model);
}

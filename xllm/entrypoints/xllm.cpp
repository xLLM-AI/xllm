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

#include "core/distributed_runtime/master.h"
#include "core/distributed_runtime/master_factory.h"
#include "core/framework/config/config_utils.h"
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
  if (model_config.backend().empty()) {
    model_config.backend(get_model_backend(model_path));
    if (model_config.backend().empty()) {
      LOG(FATAL) << "Model is not supported currently, model type: "
                 << get_model_type(model_path);
    }
  }
  const std::string model_type =
      get_model_type(model_path, model_config.backend());
  model_config.tool_call_parser(
      function_call::FunctionCallParser::get_parser_auto(
          model_config.tool_call_parser(), model_type));
  model_config.reasoning_parser(ReasoningParser::get_parser_auto(
      model_config.reasoning_parser(), model_type));

  auto options = prepare_server_options(model_type);
  if (!options) {
    return 1;
  }
  if (options->node_rank() == 0) {
    config::dump_startup_config();
  }
  auto master = create_master(model_config.backend(), *options);
  master->run();
  if (options->node_rank() != 0 &&
      !LoadConfig::get_instance().enable_vmm_weights()) {
    master->wait();
    return 0;
  }

  XllmServer server;
  return server.start(*master) ? 0 : 1;
}

}  // namespace
}  // namespace xllm

int main(int argc, char** argv) {
  return xllm::server_main(argc, argv, xllm::serve_language_model);
}

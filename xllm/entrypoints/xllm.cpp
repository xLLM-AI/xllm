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

#include "core/framework/config/model_config.h"
#include "server/server_application.h"

namespace {

void initialize_application_config() {
  CHECK(xllm::ModelConfig::get_instance().backend() != "dit")
      << "Use the xllm_diffusion executable for --backend=dit";
}

}  // namespace

int main(int argc, char* argv[]) {
  const xllm::ServerApplication application{.initialize_config =
                                                initialize_application_config};
  return xllm::run_server(argc, argv, application);
}

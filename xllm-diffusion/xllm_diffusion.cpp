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

#include <glog/logging.h>

#include "core/common/options.h"
#include "core/framework/config/model_config.h"
#include "server/server_application.h"
#include "xllm-diffusion/api_service/dit_api_service.h"
#include "xllm-diffusion/config/dit_config.h"
#include "xllm-diffusion/distributed_runtime/dit_master.h"
#include "xllm-diffusion/runtime/dit_application.h"

namespace {

void initialize_application_config() {
  auto& model_config = xllm::ModelConfig::get_instance();
  CHECK(model_config.backend().empty() || model_config.backend() == "dit")
      << "xllm_diffusion requires --backend=dit";
  model_config.backend("dit");
  xllm::DiTConfig::get_instance().initialize();
  xllm::register_diffusion_backend();
}

void configure_options(xllm::Options& options) {
  options.max_requests_per_batch(
      xllm::DiTConfig::get_instance().max_requests_per_batch());
}

void append_config_json(nlohmann::ordered_json& config) {
  xllm::DiTConfig::get_instance().append_config_json(config);
}

}  // namespace

int main(int argc, char* argv[]) {
  const xllm::ServerApplication application{
      .initialize_config = initialize_application_config,
      .configure_options = configure_options,
      .append_config_json = append_config_json,
      .option_categories = {xllm::DiTConfig::option_category()},
      .create_master =
          [](const xllm::Options& options) -> std::unique_ptr<xllm::Master> {
        return std::make_unique<xllm::DiTMaster>(options);
      },
      .create_api_service = [](xllm::Master* master,
                               const std::vector<std::string>& names,
                               const std::vector<std::string>& repositories,
                               const std::vector<std::string>& versions)
          -> std::unique_ptr<xllm::APIService> {
        return std::make_unique<xllm::DiTAPIService>(
            static_cast<xllm::DiTMaster*>(master),
            names,
            repositories,
            versions);
      }};
  return xllm::run_server(argc, argv, application);
}

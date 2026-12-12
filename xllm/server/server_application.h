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

#pragma once

#include <cstdint>
#include <memory>
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <vector>

#include "core/framework/config/option_category.h"

namespace xllm {
class Options;
class Master;
class APIService;

struct ServerApplication {
  void (&initialize_config)();
  void (*configure_options)(Options&) = nullptr;
  void (*append_config_json)(nlohmann::ordered_json&) = nullptr;
  std::vector<OptionCategory> option_categories;
  std::unique_ptr<Master> (*create_master)(const Options&) = nullptr;
  std::unique_ptr<APIService> (*create_api_service)(
      Master*,
      const std::vector<std::string>&,
      const std::vector<std::string>&,
      const std::vector<std::string>&) = nullptr;
};

int32_t run_server(int argc,
                   char* argv[],
                   const ServerApplication& application);
}  // namespace xllm

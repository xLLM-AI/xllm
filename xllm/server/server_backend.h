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

#include <filesystem>
#include <memory>
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <vector>

namespace brpc {
class Server;
}

namespace xllm {

class Master;
class Options;
class Status;
struct OptionCategory;

// The backend registers its own protobuf service and routes on the host port.
// The host keeps it alive until brpc has drained its in-flight calls.
class BackendService {
 public:
  virtual ~BackendService() = default;
  virtual bool register_service(brpc::Server& server) = 0;
  virtual void prepare_for_shutdown() = 0;
};

// A native backend owns its configuration, model discovery and serving stack.
// The host retains the interpreter, distributed server and shutdown lifecycle.
struct ServerBackend {
  const OptionCategory& options;
  // Only NOT_FOUND delegates detection to the built-in registry.
  Status (*detect)(const std::filesystem::path&, const std::string& model_id);
  void (*initialize_config)();
  void (*append_config)(nlohmann::ordered_json&);
  bool (*startup)(bool selected);
  std::unique_ptr<Master> (*create_master)(const Options&);
  std::unique_ptr<BackendService> (
      *create_service)(Master*, const std::vector<std::string>&);
};

using ServerBackendGetter = const ServerBackend* (*)();

}  // namespace xllm

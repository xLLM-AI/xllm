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

#include "core/runtime/backend_registry.h"

#include <glog/logging.h>

#include <unordered_map>
#include <utility>

namespace xllm {
namespace {
auto& backends() {
  static std::unordered_map<std::string, ApplicationBackend> entries;
  return entries;
}
}  // namespace

void register_application_backend(std::string name,
                                  ApplicationBackend backend) {
  CHECK(backend.create_worker);
  CHECK(backend.create_worker_service);
  CHECK(backend.create_communicator);
  CHECK(backends().emplace(std::move(name), std::move(backend)).second)
      << "Application backend is already registered";
}
const ApplicationBackend* find_application_backend(const std::string& name) {
  const auto& entries = backends();
  const auto it = entries.find(name);
  return it == entries.end() ? nullptr : &it->second;
}
const ApplicationBackend* find_application_backend(WorkerType worker_type) {
  for (const auto& [name, backend] : backends()) {
    if (backend.worker_type == worker_type) {
      return &backend;
    }
  }
  return nullptr;
}
}  // namespace xllm

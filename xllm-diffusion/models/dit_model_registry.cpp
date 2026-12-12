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

#include "xllm-diffusion/models/dit_model_registry.h"

#include <unordered_map>
#include <utility>

namespace xllm {
namespace {
struct DiTModelRegistration {
  DiTModelFactory factory;
  DiTModelArgsLoader args_loader;
};

// Pipeline headers can register the same component in several translation
// units.
auto& registrations() {
  static std::unordered_map<std::string, DiTModelRegistration> entries;
  return entries;
}

const DiTModelRegistration& lookup(const std::string& name) {
  static const DiTModelRegistration empty;
  const auto& entries = registrations();
  const auto it = entries.find(name);
  return it == entries.end() ? empty : it->second;
}
}  // namespace

void DiTModelRegistry::register_model_factory(const std::string& name,
                                              DiTModelFactory value) {
  auto& entry = registrations()[name].factory;
  if (!entry) {
    entry = std::move(value);
  }
}

DiTModelFactory DiTModelRegistry::get_model_factory(const std::string& name) {
  return lookup(name).factory;
}

void DiTModelRegistry::register_model_args_loader(const std::string& name,
                                                  DiTModelArgsLoader value) {
  auto& entry = registrations()[name].args_loader;
  if (!entry) {
    entry = std::move(value);
  }
}

DiTModelArgsLoader DiTModelRegistry::get_model_args_loader(
    const std::string& name) {
  return lookup(name).args_loader;
}

bool DiTModelRegistry::has_model_factory(const std::string& name) {
  return lookup(name).factory != nullptr;
}

}  // namespace xllm

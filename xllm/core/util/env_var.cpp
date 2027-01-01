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

#include "env_var.h"

#include <glog/logging.h>

#include <cstdlib>

namespace xllm {
namespace util {

bool get_bool_env(const std::string& key, bool defaultValue) {
  const char* val = std::getenv(key.c_str());
  if (val == nullptr) {
    return defaultValue;
  }
  std::string strVal(val);
  return (strVal == "1" || strVal == "true" || strVal == "TRUE" ||
          strVal == "True");
}

int64_t get_int_env(const std::string& key, int64_t defaultValue) {
  const char* val = std::getenv(key.c_str());
  if (val == nullptr) {
    return defaultValue;
  }
  char* end = nullptr;
  const auto result = std::strtol(val, &end, /*base=*/10);
  return end == val || *end != '\0' ? defaultValue : result;
}

std::string get_string_env(const std::string& name) {
  const char* val = std::getenv(name.c_str());
  if (val == nullptr) {
    LOG(FATAL) << "Environment variable " << name.c_str() << " is not set";
  }
  return std::string(val);
}

std::optional<std::string> get_optional_string_env(const std::string& name) {
  const char* val = std::getenv(name.c_str());
  if (val == nullptr) {
    return std::nullopt;
  }
  return std::string(val);
}

}  // namespace util
}  // namespace xllm

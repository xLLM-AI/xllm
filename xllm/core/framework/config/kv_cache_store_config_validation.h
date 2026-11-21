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

#include <charconv>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace xllm {

class ModelConfig;
class KVCacheConfig;
class KVCacheStoreConfig;
struct ModelArgs;
struct ParallelArgs;
namespace runtime {
struct Options;
}

struct YuanRongServerAddress {
  std::string host;
  uint16_t port;
};

inline std::optional<YuanRongServerAddress> parse_yuanrong_server_address(
    std::string_view address) {
  const size_t separator = address.rfind(':');
  if (separator == std::string_view::npos) {
    return std::nullopt;
  }
  std::string_view host = address.substr(0, separator);
  if (host.starts_with('[') && host.ends_with(']')) {
    host.remove_prefix(1);
    host.remove_suffix(1);
  } else if (host.find(':') != std::string_view::npos) {
    return std::nullopt;
  }
  if (host.empty() ||
      host.find_first_of("[]/ \t\r\n") != std::string_view::npos) {
    return std::nullopt;
  }
  const char* end = address.data() + address.size();
  uint16_t port = 0;
  const auto [ptr, ec] =
      std::from_chars(address.data() + separator + 1, end, port);
  if (ec != std::errc{} || ptr != end || port == 0) {
    return std::nullopt;
  }
  return YuanRongServerAddress{std::string(host), port};
}

inline const char* kv_cache_store_backend_error(
    std::string_view backend,
    const std::optional<YuanRongServerAddress>& address) {
  if (backend == "mooncake") {
    return nullptr;
  }
  if (backend != "yuanrong") {
    return "Unknown --store_backend (expected mooncake or yuanrong)";
  }
  if (!address) {
    return "YuanRong requires --store_yuanrong_server_address=HOST:PORT (port "
           "1..65535)";
  }
  return nullptr;
}

void validate_kv_cache_store_config(const std::string& model_type,
                                    const ModelConfig& model_config,
                                    const KVCacheConfig& kv_cache_config,
                                    const KVCacheStoreConfig& store_config);

void validate_shared_kv_cache_config(const ModelArgs& args,
                                     const runtime::Options& options,
                                     const ParallelArgs& parallel_args);

}  // namespace xllm

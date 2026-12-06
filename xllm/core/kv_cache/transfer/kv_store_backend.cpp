/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "core/kv_cache/transfer/kv_store_backend.h"

#include <glog/logging.h>

#include <algorithm>
#include <utility>

#include "core/framework/model/model_input_types.h"
#include "core/kv_cache/transfer/mooncake_store_backend.h"

namespace xllm {

std::unique_ptr<KVStoreBackend> KVStoreBackend::create(
    const KVStoreConnectionConfig& config,
    const std::vector<StoreBufferRange>& ranges) {
  if (config.backend != "mooncake") {
    LOG(ERROR) << "Unsupported Global KV store backend: " << config.backend;
    return nullptr;
  }
  auto backend = std::make_unique<MooncakeStoreBackend>();
  if (!backend->init(config, ranges)) {
    return nullptr;
  }
  return backend;
}

std::unique_ptr<KVStoreMetadata> KVStoreBackend::create_metadata(
    const KVStoreConnectionConfig& config,
    std::vector<StoreKeyPrefixes> layouts) {
  auto backend = create(config, {});
  if (backend) {
    backend->set_prefix_layouts(std::move(layouts));
  }
  return backend;
}

void ObjectStoreMetadata::set_prefix_layouts(
    std::vector<StoreKeyPrefixes> layouts) {
  layouts_ = std::move(layouts);
}

StorePrefixMatch ObjectStoreMetadata::lookup_prefix(
    uint32_t dp_rank,
    const StoragePrefetchRequest& candidates,
    size_t required_tail_units) {
  const auto& blocks = candidates.transfer_infos;
  const auto& prefixes = layouts_.at(dp_rank);
  std::vector<std::string> keys;
  std::vector<size_t> offsets{0};
  offsets.reserve(blocks.size() + 1);
  for (const auto& block : blocks) {
    const auto entries = prefixes.find(block.block_type);
    if (entries != prefixes.end()) {
      for (const auto& prefix : entries->second) {
        keys.emplace_back(make_store_object_key(prefix, block));
      }
    }
    offsets.push_back(keys.size());
  }
  std::vector<uint8_t> present(blocks.size(), 0);
  if (keys.empty()) {
    return StoragePrefetchRequest{};
  }
  auto hits = exists(keys);
  if (!hits.hasValue()) {
    return folly::makeUnexpected(std::move(hits).error());
  }
  for (size_t i = 0; i < blocks.size(); ++i) {
    const auto first = hits->begin() + offsets[i];
    const auto last = hits->begin() + offsets[i + 1];
    present[i] = first != last && std::all_of(first, last, [](uint8_t status) {
                   return status == 1;
                 });
  }
  return candidates.select_present_prefix(present, required_tail_units);
}

std::string make_store_object_key(std::string prefix,
                                  const BlockTransferInfo& block) {
  prefix.append(reinterpret_cast<const char*>(block.hash_key),
                sizeof(block.hash_key));
  return prefix;
}

std::string make_store_local_hostname(const std::string& configured,
                                      uint32_t worker_id) {
  constexpr uint32_t kDefaultPort = 12345;
  if (configured.empty()) {
    return "127.0.0.1:" + std::to_string(kDefaultPort + worker_id);
  }

  std::string host = configured;
  uint32_t port = kDefaultPort;
  size_t host_end = std::string::npos;
  size_t port_begin = std::string::npos;
  const size_t bracket_end = configured.find("]:");
  if (!configured.empty() && configured.front() == '[' &&
      bracket_end != std::string::npos) {
    host_end = bracket_end + 1;
    port_begin = bracket_end + 2;
  } else {
    const size_t last_colon = configured.rfind(':');
    const bool has_single_colon = last_colon != std::string::npos &&
                                  configured.find(':') == last_colon &&
                                  last_colon + 1 < configured.size();
    if (has_single_colon) {
      host_end = last_colon;
      port_begin = last_colon + 1;
    }
  }
  if (port_begin != std::string::npos) {
    const std::string port_text = configured.substr(port_begin);
    const bool numeric =
        std::all_of(port_text.begin(), port_text.end(), [](char character) {
          return character >= '0' && character <= '9';
        });
    if (numeric) {
      port = static_cast<uint32_t>(std::stoul(port_text));
      host = configured.substr(0, host_end);
    }
  }
  CHECK_LE(worker_id, 65535U);
  CHECK_LE(port, 65535U - worker_id)
      << "Mooncake local endpoint port exceeds 65535.";
  return host + ":" + std::to_string(port + worker_id);
}

}  // namespace xllm

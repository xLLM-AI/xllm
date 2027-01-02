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
#include <limits>
#include <utility>

#include "core/framework/model/model_input_types.h"
#include "core/kv_cache/transfer/cache_layout.h"
#include "core/kv_cache/transfer/kv_cache_store.h"
#include "core/kv_cache/transfer/lmcache/lmcache_store_backend.h"
#include "core/kv_cache/transfer/mooncake_store_backend.h"
#include "kv_cache.pb.h"

namespace xllm {

namespace {
std::unique_ptr<MooncakeStoreBackend> make_mooncake_backend(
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
}  // namespace

std::unique_ptr<KVStoreBackend> KVStoreBackend::create(
    const KVCacheStoreInitConfig& config,
    const StoreLayout& layout,
    StoreKeyPrefixes& prefixes) {
  if (config.backend == "lmcache") {
    return make_lmcache_store_backend(config, layout, prefixes);
  }
  return make_mooncake_backend(config, layout.memory);
}

std::unique_ptr<KVStoreMetadata> KVStoreBackend::create_metadata(
    const KVStoreConnectionConfig& config,
    std::vector<StoreKeyPrefixes> layouts) {
  if (config.backend == "lmcache") {
    return make_lmcache_store_metadata(config, std::move(layouts));
  }
  auto backend = make_mooncake_backend(config, {});
  if (backend) {
    backend->set_prefix_layouts(std::move(layouts));
  }
  return backend;
}

std::optional<std::vector<StoreBufferRange>> unique_host_ranges(
    const std::vector<StoreBufferRange>& ranges) {
  std::vector<StoreBufferRange> unique;
  unique.reserve(ranges.size());
  for (const StoreBufferRange& range : ranges) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(range.address);
    if (range.address == nullptr || range.bytes == 0 ||
        range.bytes > std::numeric_limits<uintptr_t>::max() - address) {
      return std::nullopt;
    }
    const auto same_address = std::find_if(
        unique.begin(), unique.end(), [address](const StoreBufferRange& item) {
          return reinterpret_cast<uintptr_t>(item.address) == address;
        });
    if (same_address == unique.end()) {
      unique.emplace_back(range);
    } else if (same_address->bytes != range.bytes) {
      return std::nullopt;
    }
  }

  std::vector<StoreBufferRange> ordered = unique;
  std::sort(ordered.begin(),
            ordered.end(),
            [](const StoreBufferRange& lhs, const StoreBufferRange& rhs) {
              return reinterpret_cast<uintptr_t>(lhs.address) <
                     reinterpret_cast<uintptr_t>(rhs.address);
            });
  for (size_t range_index = 1; range_index < ordered.size(); ++range_index) {
    const StoreBufferRange& previous = ordered[range_index - 1];
    const uintptr_t previous_end =
        reinterpret_cast<uintptr_t>(previous.address) + previous.bytes;
    if (reinterpret_cast<uintptr_t>(ordered[range_index].address) <
        previous_end) {
      return std::nullopt;
    }
  }
  return unique;
}

bool StoreKeyRegistry::register_worker(uint32_t dp_rank,
                                       const proto::StoreKeyLayout& layout) {
  const auto& id = layout.snapshot_id();
  const bool legacy = layout.schema_version() == 0;
  if ((legacy ? !id.empty()
              : layout.schema_version() != kCacheLayoutSchemaVersion ||
                    id.size() != XXH3_128BITS_HASH_VALUE_LEN) ||
      (snapshot_id_ && id != *snapshot_id_)) {
    return false;
  }
  for (const auto& entry : layout.entries()) {
    if (!proto::BlockType_IsValid(entry.block_type()) ||
        entry.key_prefix().empty() ||
        (legacy && (entry.block_type() == proto::C1 ||
                    entry.block_type() == proto::C2))) {
      return false;
    }
  }
  snapshot_id_ = id;
  auto& prefixes = layouts_.at(dp_rank);
  for (const auto& entry : layout.entries()) {
    prefixes[static_cast<BlockType>(entry.block_type())].insert(
        entry.key_prefix());
  }
  return true;
}

void ObjectStoreMetadata::set_prefix_layouts(
    std::vector<StoreKeyPrefixes> layouts) {
  layouts_ = std::move(layouts);
}

KVStoreMetadata::LookupFuture ObjectStoreMetadata::lookup_prefix(
    uint32_t dp_rank,
    const StoragePrefetchRequest& candidates,
    size_t required_tail_units,
    StoreLookupContext context) {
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
  if (keys.empty() || context.stopped()) {
    return folly::makeSemiFuture(StorePrefixMatch(StoreLookup{}));
  }
  auto hits = exists(keys);
  if (!hits.hasValue()) {
    return folly::makeSemiFuture(
        StorePrefixMatch(folly::makeUnexpected(std::move(hits).error())));
  }
  if (context.stopped()) {
    return folly::makeSemiFuture(StorePrefixMatch(StoreLookup{}));
  }
  for (size_t i = 0; i < blocks.size(); ++i) {
    const auto first = hits->begin() + offsets[i];
    const auto last = hits->begin() + offsets[i + 1];
    present[i] = first != last && std::all_of(first, last, [](uint8_t status) {
                   return status == 1;
                 });
  }
  return folly::makeSemiFuture(StorePrefixMatch(StoreLookup{
      candidates.select_present_prefix(present, required_tail_units),
      nullptr}));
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

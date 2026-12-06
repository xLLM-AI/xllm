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

#include <gtest/gtest.h>

#include "core/common/scheduler_task_queue.h"
#include "core/kv_cache/connector/global_kv_connector.h"
#include "core/kv_cache/manager/kv_cache_manager.h"

namespace xllm {

class GlobalKVConnectorTestPeer final {
 public:
  static void drain_lookup(KVCacheManager& manager) {
    manager.global_connector().lookups_.wait();
    manager.scheduler_tasks()->run_ready();
  }
};

namespace test {
class StoreMetadata final : public KVStoreMetadata {
 public:
  static StoreMetadata& attach(KVCacheManager& manager,
                               size_t dp_size = 1,
                               size_t shards = 1) {
    auto metadata = std::make_unique<StoreMetadata>();
    auto& result = *metadata;
    GlobalKVConnector::KeyPrefixes layout;
    for (const auto type : {BlockType::KV,
                            BlockType::LINEAR,
                            BlockType::C4,
                            BlockType::C128,
                            BlockType::SWA}) {
      for (size_t shard = 0; shard < shards; ++shard) {
        layout[type].insert(std::to_string(static_cast<int32_t>(type)) + "/" +
                            std::to_string(shard));
      }
    }
    manager.global_connector().initialize_store_lookup(
        std::move(metadata), std::vector(dp_size, layout), /*timeout_ms=*/0);
    return result;
  }
  StoreKeyHits exists(const std::vector<std::string>& keys) override {
    if (error) {
      return folly::makeUnexpected(std::string("Store lookup unavailable"));
    }
    if (hits.empty()) {
      return std::vector<uint8_t>(keys.size(), 1);
    }
    CHECK_EQ(hits.size(), keys.size());
    return hits;
  }
  bool error = false;
  std::vector<uint8_t> hits;
};
}  // namespace test
}  // namespace xllm

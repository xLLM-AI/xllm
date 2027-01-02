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

#pragma once

#include <folly/Expected.h>
#include <folly/futures/Future.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/kv_cache/transfer/prefetch_result.h"

namespace xllm {

namespace proto {
class StoreKeyLayout;
}

struct KVCacheStoreInitConfig;

std::string make_store_object_key(std::string prefix,
                                  const BlockTransferInfo& block);

std::string make_store_local_hostname(const std::string& configured,
                                      uint32_t client_index);

struct KVStoreConnectionConfig {
  std::string backend = "mooncake";
  std::string localhost_name = "127.0.0.1";
  std::string protocol = "tcp";
  std::string rdma_devices;
  std::string metadata_server;
  std::string master_server_address;
  int32_t replica_num = 1;
  uint32_t timeout_ms = 120000;
  uint32_t max_inflight_lookups = kDefaultMaxInflightLookups;
};

struct StoreBufferRange {
  void* address = nullptr;
  size_t bytes = 0;
};

struct StoreBuffer {
  std::vector<void*> addresses;
  std::vector<size_t> sizes;
};

std::optional<std::vector<StoreBufferRange>> unique_host_ranges(
    const std::vector<StoreBufferRange>& ranges);

// Components with identical shard ownership can share a page and a lock.
using StorePlaneId = std::pair<BlockType, uint32_t>;
struct StoreGroup {
  std::string rank_independent_prefix;
  size_t bytes;
};

struct StorePlane {
  uint32_t rank = 0;
  std::vector<StoreGroup> groups;
};

struct StoreLayout {
  std::map<StorePlaneId, StorePlane> planes;
  std::vector<StoreBufferRange> memory;
};

struct StoreTransfer {
  const BlockTransferInfo& block;
  const std::string& key;
  StoreBuffer buffer;
  uint32_t shard_count;
  std::span<const size_t> local_read_indices;
};

// A successful batch has one hit or miss per key. An execution error
// invalidates the whole batch, even if some objects have already reached their
// buffers.
using StoreKeyHits = folly::Expected<std::vector<uint8_t>, std::string>;

using StoreKeyPrefixes = std::map<BlockType, std::set<std::string>>;
// All workers must agree on the source-layer layout before any lookup.
class StoreKeyRegistry final {
 public:
  explicit StoreKeyRegistry(size_t dp_size) : layouts_(dp_size) {}
  bool register_worker(uint32_t dp_rank, const proto::StoreKeyLayout& layout);
  std::vector<StoreKeyPrefixes> take_layouts() && {
    return std::move(layouts_);
  }

 private:
  std::optional<std::string> snapshot_id_;
  std::vector<StoreKeyPrefixes> layouts_;
};

class StoreReadLease {
 public:
  virtual ~StoreReadLease() = default;
  virtual folly::SemiFuture<bool> finish() = 0;
};

struct StoreLookup {
  StoragePrefetchRequest selected;
  std::unique_ptr<StoreReadLease> lease;
};
using StorePrefixMatch = folly::Expected<StoreLookup, std::string>;

// Admission and every range of one prefix share a deadline. Releasing an
// acquired lease remains mandatory after the request stops.
class StoreLookupContext final {
 public:
  using Clock = std::chrono::steady_clock;
  Clock::time_point deadline = Clock::time_point::max();
  PrefetchResult::StopPredicate stop_requested;

  bool stopped() const {
    return Clock::now() >= deadline || (stop_requested && stop_requested());
  }
};

class KVStoreMetadata {
 public:
  using LookupFuture = folly::SemiFuture<StorePrefixMatch>;
  virtual ~KVStoreMetadata() = default;
  virtual bool needs_token_prefix() const { return false; }
  // The caller owns the candidates through asynchronous completion.
  virtual LookupFuture lookup_prefix(uint32_t dp_rank,
                                     const StoragePrefetchRequest& candidates,
                                     size_t required_tail_units,
                                     StoreLookupContext context = {}) = 0;
};

struct KVStoreLookupConfig {
  std::unique_ptr<KVStoreMetadata> metadata;
  uint32_t timeout_ms = 0;
};

class ObjectStoreMetadata : public KVStoreMetadata {
 public:
  void set_prefix_layouts(std::vector<StoreKeyPrefixes> layouts);
  LookupFuture lookup_prefix(uint32_t dp_rank,
                             const StoragePrefetchRequest& candidates,
                             size_t required_tail_units,
                             StoreLookupContext context) final;

 protected:
  virtual StoreKeyHits exists(const std::vector<std::string>& keys) = 0;

 private:
  std::vector<StoreKeyPrefixes> layouts_;
};

class KVStoreBackend {
 public:
  virtual ~KVStoreBackend() = default;
  virtual std::vector<uint8_t> batch_put(std::span<StoreTransfer> writes) = 0;
  virtual StoreKeyHits batch_get(std::span<StoreTransfer> reads) = 0;

  static std::unique_ptr<KVStoreBackend> create(
      const KVCacheStoreInitConfig& config,
      const StoreLayout& layout,
      StoreKeyPrefixes& prefixes);
  static std::unique_ptr<KVStoreMetadata> create_metadata(
      const KVStoreConnectionConfig& config,
      std::vector<StoreKeyPrefixes> layouts);
};

}  // namespace xllm

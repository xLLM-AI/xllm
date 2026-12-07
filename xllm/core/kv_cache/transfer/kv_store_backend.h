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

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "core/kv_cache/transfer/prefetch_result.h"

namespace xllm {

class BlockTransferInfo;

std::string make_store_object_key(std::string prefix,
                                  const BlockTransferInfo& block);

std::string make_store_local_hostname(const std::string& configured,
                                      uint32_t client_index);

struct KVStoreConnectionConfig {
  std::string backend = "mooncake";
  std::string localhost_name;
  std::string protocol;
  std::string rdma_devices;
  std::string metadata_server;
  std::string master_server_address;
  int32_t replica_num = 1;
};

struct StoreBufferRange {
  void* address = nullptr;
  size_t bytes = 0;
};

struct StoreBuffer {
  std::vector<void*> addresses;
  std::vector<size_t> sizes;
};

// A successful batch has one hit or miss per key. An execution error
// invalidates the whole batch, even if some objects have already reached their
// buffers.
using StoreKeyHits = folly::Expected<std::vector<uint8_t>, std::string>;

using StoreKeyPrefixes = std::map<BlockType, std::set<std::string>>;
using StorePrefixMatch = folly::Expected<StoragePrefetchRequest, std::string>;

class KVStoreMetadata {
 public:
  virtual ~KVStoreMetadata() = default;
  virtual StorePrefixMatch lookup_prefix(
      uint32_t dp_rank,
      const StoragePrefetchRequest& candidates,
      size_t required_tail_units) = 0;
};

struct KVStoreLookupConfig {
  std::unique_ptr<KVStoreMetadata> metadata;
  uint32_t timeout_ms = 0;
};

class ObjectStoreMetadata : public KVStoreMetadata {
 public:
  void set_prefix_layouts(std::vector<StoreKeyPrefixes> layouts);
  StorePrefixMatch lookup_prefix(uint32_t dp_rank,
                                 const StoragePrefetchRequest& candidates,
                                 size_t required_tail_units) final;

 protected:
  virtual StoreKeyHits exists(const std::vector<std::string>& keys) = 0;

 private:
  std::vector<StoreKeyPrefixes> layouts_;
};

class KVStoreIO {
 public:
  virtual ~KVStoreIO() = default;
  virtual std::vector<uint8_t> batch_put(
      const std::vector<std::string>& keys,
      const std::vector<StoreBuffer>& buffers) = 0;
  virtual StoreKeyHits batch_get(const std::vector<std::string>& keys,
                                 std::vector<StoreBuffer> buffers) = 0;
  virtual folly::Expected<bool, std::string> get_components(
      const std::string& key,
      const StoreBuffer& buffer,
      const std::vector<size_t>& indices) = 0;
};

class KVStoreBackend : public ObjectStoreMetadata, public KVStoreIO {
 public:
  static std::unique_ptr<KVStoreBackend> create(
      const KVStoreConnectionConfig& config,
      const std::vector<StoreBufferRange>& ranges);
  static std::unique_ptr<KVStoreMetadata> create_metadata(
      const KVStoreConnectionConfig& config,
      std::vector<StoreKeyPrefixes> layouts);
};

}  // namespace xllm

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
#include <memory>
#include <string>
#include <vector>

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

class KVStoreMetadata {
 public:
  virtual ~KVStoreMetadata() = default;
  virtual StoreKeyHits exists(const std::vector<std::string>& keys) = 0;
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

class KVStoreBackend : public KVStoreMetadata, public KVStoreIO {
 public:
  static std::unique_ptr<KVStoreBackend> create(
      const KVStoreConnectionConfig& config,
      const std::vector<StoreBufferRange>& ranges);
};

}  // namespace xllm

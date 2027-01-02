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

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "core/kv_cache/storage/kv_cache.h"
#include "core/kv_cache/transfer/kv_store_backend.h"
#include "framework/model/model_params.h"
#include "util/slice.h"

namespace xllm {
namespace proto {
class StoreKeyLayout;
}

struct HostCacheStoreEntry {
  uint32_t cache_handle = 0;
  std::string key_component;
  KVCache* cache = nullptr;
  bool enable_mla = false;
  bool is_target = true;
  // Other Workers in this DP populate these shared Fabric tensor rows.
  std::set<KVCacheTensorRole::Value> peer_restored_roles{};
};

using HostCacheStoreIndex =
    std::map<BlockType, std::vector<HostCacheStoreEntry>>;

struct KVCacheStoreInitConfig : KVStoreConnectionConfig {
  std::string model_id;
  // Only source-layer checkpoints require the versioned Store namespace.
  std::string snapshot_id;
  uint32_t block_size = 128;
  uint32_t linear_stride = 0;
  bool kv_split_within_tp = true;
  uint32_t tp_rank = 0;
  uint32_t tp_size = 1;
  uint32_t dp_local_rank = 0;
  uint32_t kv_replica_rank = 0;
  int32_t kv_split_size = 1;
  int32_t kv_split_rank = 0;
};

class KVCacheStore final {
 public:
  static std::string snapshot_id(const ModelCacheLayout& layout,
                                 std::string checkpoint_id);

  KVCacheStore() = default;
  ~KVCacheStore();
  void get_store_key_layout(proto::StoreKeyLayout* layout) const;

  bool init(const KVCacheStoreInitConfig& config,
            HostCacheStoreIndex store_index);

  uint32_t batch_put(
      const std::vector<BlockTransferInfo>& block_transfer_info) {
    Slice<BlockTransferInfo> slice(block_transfer_info);
    return batch_put(slice);
  }

  uint32_t batch_get(
      const std::vector<BlockTransferInfo>& block_transfer_info) {
    Slice<BlockTransferInfo> slice(block_transfer_info);
    return batch_get(slice);
  }

  uint32_t batch_put(Slice<BlockTransferInfo>& block_transfer_info);
  uint32_t batch_get(Slice<BlockTransferInfo>& block_transfer_info);
  StoreKeyHits batch_get_with_status(
      Slice<BlockTransferInfo>& block_transfer_info);

 private:
  friend class KVCacheStoreTestPeer;

  struct StoreEntry {
    KVCache* cache = nullptr;
    BlockType block_type = BlockType::KV;
    std::string key_prefix;
    std::vector<torch::Tensor> block_tensors;
    bool is_put_owner = false;
    std::vector<size_t> local_read_indices;
    uint32_t shard_count = 1;
  };

  struct PhysicalRequest {
    size_t logical_index = 0;
    const StoreEntry* entry = nullptr;
    std::string key;
  };

  struct RequestGroup {
    std::string key;
    std::vector<size_t> request_indices;
  };

  struct GroupedRequests {
    std::vector<PhysicalRequest> requests;
    std::vector<RequestGroup> groups;
  };

  KVCacheStore(const KVCacheStore&) = delete;
  KVCacheStore& operator=(const KVCacheStore&) = delete;

  StoreLayout initialize_store_index(HostCacheStoreIndex store_index);
  std::string build_schema_hash(BlockType block_type,
                                const KVCache& cache,
                                bool is_tp_replicated) const;
  std::string build_key_prefix(const std::string& key_component,
                               BlockType block_type,
                               const std::string& schema_hash,
                               bool is_tp_replicated,
                               bool is_kv_split_cache,
                               bool include_rank = true) const;
  std::vector<PhysicalRequest> build_requests(
      Slice<BlockTransferInfo>& block_transfer_info) const;
  static std::vector<RequestGroup> group_requests(
      const std::vector<PhysicalRequest>& requests);
  GroupedRequests build_grouped_requests(
      Slice<BlockTransferInfo>& block_transfer_info) const;
  static std::vector<uint8_t> aggregate_results(
      size_t logical_count,
      const std::vector<PhysicalRequest>& requests,
      const std::vector<uint8_t>& physical_results);
  static std::optional<std::string> get_store_device_names(
      const KVCacheStoreInitConfig& config);
  std::optional<StoreBuffer> build_multi_buffer(const StoreEntry& entry,
                                                int32_t block_id) const;
  std::optional<std::vector<StoreBufferRange>> collect_ranges() const;

 private:
  bool is_initialized_ = false;
  KVCacheStoreInitConfig config_;
  std::map<BlockType, std::vector<StoreEntry>> store_index_;
  size_t max_entries_per_type_ = 0;
  bool is_storage_writer_ = false;
  StoreKeyPrefixes prefixes_;
  std::unique_ptr<KVStoreBackend> backend_;
};

}  // namespace xllm

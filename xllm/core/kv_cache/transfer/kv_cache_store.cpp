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

#include "core/kv_cache/transfer/kv_cache_store.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "core/framework/multimodal/content_hash.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/transfer/cache_layout.h"
#include "kv_cache.pb.h"
#include "util/hash_util.h"

namespace xllm {
namespace {

void append_key_field(std::string& key, const std::string& value) {
  key.append(std::to_string(value.size()));
  key.push_back(':');
  key.append(value);
  key.push_back(':');
}

}  // namespace

std::string KVCacheStore::snapshot_id(const ModelCacheLayout& layout,
                                      std::string checkpoint_id) {
  // Every object, including SWA, must belong to the same source schedule
  // and physical format. Exclude pool capacities and local page addresses.
  const auto partition = layout.partition_manifest(std::move(checkpoint_id));
  proto::CachePartitionManifest wire;
  cache_partition_to_proto(partition, CacheNamespace::MAIN, &wire);
  std::string schema;
  append_key_field(schema, layout.fingerprint());
  append_key_field(schema, wire.SerializeAsString());
  const auto append = [&schema](int64_t value) {
    schema.append(std::to_string(value)).push_back(':');
  };
  append(layout.block_size());
  append(layout.kv_split_size());
  append(layout.use_npu_nz_layout());
  append(layout.cache_tables().decoder_swa_start_layer().value_or(-1));
  for (const auto& row : layout.allocation_rows()) {
    append(static_cast<int32_t>(row.pool()));
    append_key_field(schema, row.role().to_string());
    append_key_field(schema, torch::toString(row.dtype()));
    append(static_cast<int32_t>(row.packing()));
    append(row.rows_per_unit());
    append(row.shape().size());
    for (const int64_t dim : row.shape()) {
      append(dim);
    }
  }
  const XXH3Key digest = hash_string(schema);
  return std::string(reinterpret_cast<const char*>(digest.data),
                     sizeof(digest.data));
}

bool KVCacheStore::init(const KVCacheStoreInitConfig& config,
                        HostCacheStoreIndex store_index) {
  CHECK(!is_initialized_) << "KVCacheStore is already initialized.";
  CHECK(!config.model_id.empty())
      << "KVCacheStore requires a target model identity.";
  CHECK_GT(config.tp_size, 0U);
  CHECK_LT(config.tp_rank, config.tp_size);
  CHECK_GE(config.kv_split_size, 1);
  CHECK_GE(config.kv_split_rank, 0);
  CHECK_LT(config.kv_split_rank, config.kv_split_size);
  config_ = config;
  auto layout = initialize_store_index(std::move(store_index));

  const std::optional<std::string> device_names =
      get_store_device_names(config_);
  if (config_.protocol == "rdma") {
    LOG(INFO) << "Store RDMA device_names: "
              << device_names.value_or("auto-discover");
  } else if (!config_.rdma_devices.empty()) {
    LOG(WARNING) << "Ignoring store_rdma_devices for Store protocol "
                 << config_.protocol << ".";
  }

  auto ranges = collect_ranges();
  if (!ranges.has_value()) {
    LOG(ERROR) << "Failed to collect Store Host tensor ranges.";
    return false;
  }
  layout.memory = std::move(*ranges);
  config_.rdma_devices = device_names.value_or("");
  backend_ = KVStoreBackend::create(config_, layout, prefixes_);
  if (!backend_) {
    return false;
  }

  is_initialized_ = true;
  return true;
}

std::optional<std::string> KVCacheStore::get_store_device_names(
    const KVCacheStoreInitConfig& config) {
  if (config.protocol != "rdma" || config.rdma_devices.empty()) {
    return std::nullopt;
  }
  return config.rdma_devices;
}

KVCacheStore::~KVCacheStore() { backend_.reset(); }

void KVCacheStore::get_store_key_layout(proto::StoreKeyLayout* layout) const {
  CHECK(is_initialized_);
  layout->Clear();
  if (!config_.snapshot_id.empty()) {
    layout->set_schema_version(kCacheLayoutSchemaVersion);
    layout->set_snapshot_id(config_.snapshot_id);
  }
  for (const auto& [type, prefixes] : prefixes_) {
    for (const auto& prefix : prefixes) {
      auto* out = layout->add_entries();
      out->set_block_type(static_cast<proto::BlockType>(type));
      out->set_key_prefix(prefix);
    }
  }
}

StoreLayout KVCacheStore::initialize_store_index(
    HostCacheStoreIndex store_index) {
  StoreLayout layout;
  CHECK(store_index_.empty()) << "KVCacheStore index is already initialized.";
  CHECK(!store_index.empty()) << "KVCacheStore requires Host caches.";
  for (auto& [block_type, entries] : store_index) {
    CHECK(!entries.empty()) << "KVCacheStore block type has no entries.";
    std::unordered_set<uint32_t> cache_handles;
    std::unordered_set<std::string> key_components;
    std::vector<StoreEntry>& store_entries = store_index_[block_type];
    store_entries.reserve(entries.size());
    max_entries_per_type_ = std::max(max_entries_per_type_, entries.size());
    for (HostCacheStoreEntry& entry : entries) {
      CHECK(entry.cache != nullptr) << "KVCacheStore cache must not be null.";
      CHECK(!entry.key_component.empty())
          << "KVCacheStore key component must not be empty.";
      CHECK(cache_handles.emplace(entry.cache_handle).second)
          << "Duplicate KVCacheStore cache handle for BlockType "
          << static_cast<int32_t>(block_type) << ".";
      CHECK(key_components.emplace(entry.key_component).second)
          << "Duplicate KVCacheStore key component for BlockType "
          << static_cast<int32_t>(block_type) << ": " << entry.key_component;
      const bool is_tp_replicated =
          entry.enable_mla && block_type == BlockType::KV;
      const bool is_kv_split_cache =
          entry.is_target && is_kv_split_cache_block_type(block_type);
      const uint32_t owner_rank =
          is_kv_split_cache ? config_.kv_replica_rank : config_.dp_local_rank;
      const bool put_owner =
          owner_rank < (is_tp_replicated ? 1U : config_.tp_size);
      is_storage_writer_ = is_storage_writer_ || put_owner;
      const std::string schema_hash =
          build_schema_hash(block_type, *entry.cache, is_tp_replicated);
      std::string key_prefix = build_key_prefix(entry.key_component,
                                                block_type,
                                                schema_hash,
                                                is_tp_replicated,
                                                is_kv_split_cache);
      const BlockTypeTensorMap tensors =
          entry.cache->get_block_type_tensors(block_type);
      std::vector<torch::Tensor> block_tensors;
      block_tensors.reserve(tensors.size());
      size_t page_bytes = 0;
      std::vector<size_t> local_read_indices;
      for (const auto& [role, tensor] : tensors) {
        if (!entry.peer_restored_roles.count(role)) {
          local_read_indices.push_back(block_tensors.size());
        }
        page_bytes += tensor.nbytes() / tensor.size(0);
        block_tensors.emplace_back(tensor);
      }
      uint32_t shards = is_tp_replicated ? 1 : config_.tp_size;
      uint32_t rank = is_tp_replicated ? 0 : config_.tp_rank;
      if (is_kv_split_cache &&
          (is_tp_replicated || !config_.kv_split_within_tp)) {
        rank += config_.kv_split_rank * shards;
        shards *= config_.kv_split_size;
      }
      auto& plane = layout.planes[{block_type, shards}];
      plane.rank = rank;
      plane.groups.push_back({build_key_prefix(entry.key_component,
                                               block_type,
                                               schema_hash,
                                               is_tp_replicated,
                                               is_kv_split_cache,
                                               /*include_rank=*/false),
                              page_bytes});
      // Object stores look up local components by key. A prefix backend
      // replaces these keys with its registration descriptors during init.
      if (!local_read_indices.empty()) {
        prefixes_[block_type].insert(key_prefix);
      }
      store_entries.emplace_back(StoreEntry{entry.cache,
                                            block_type,
                                            std::move(key_prefix),
                                            std::move(block_tensors),
                                            put_owner,
                                            std::move(local_read_indices),
                                            shards});
    }
  }
  return layout;
}

std::string KVCacheStore::build_schema_hash(BlockType block_type,
                                            const KVCache& cache,
                                            bool is_tp_replicated) const {
  const BlockTypeTensorMap tensors = cache.get_block_type_tensors(block_type);
  CHECK(!tensors.empty()) << "Host cache has no tensors for BlockType "
                          << static_cast<int32_t>(block_type);

  std::string cache_schema = is_tp_replicated
                                 ? "parallel=mla"
                                 : "tp=" + std::to_string(config_.tp_size);
  cache_schema.append("|type=");
  cache_schema.append(std::to_string(static_cast<int32_t>(block_type)));
  int64_t host_blocks = -1;
  for (const auto& [role, tensor] : tensors) {
    CHECK(tensor.defined() && tensor.dim() > 0 && tensor.is_contiguous());
    if (host_blocks < 0) {
      host_blocks = tensor.size(0);
      CHECK_GT(host_blocks, 0) << "Store requires at least one Host page.";
    } else {
      CHECK_EQ(host_blocks, tensor.size(0));
    }
    cache_schema.append(",role=");
    cache_schema.append(std::to_string(static_cast<int32_t>(role)));
    cache_schema.append(",dtype=");
    cache_schema.append(
        std::to_string(static_cast<int32_t>(tensor.scalar_type())));
    cache_schema.append(",shape=");
    for (int64_t dim = 1; dim < tensor.dim(); ++dim) {
      cache_schema.append(std::to_string(tensor.size(dim)));
      cache_schema.push_back('x');
    }
  }
  const XXH3Key schema_hash = hash_string(cache_schema);
  return std::string(reinterpret_cast<const char*>(schema_hash.data),
                     sizeof(schema_hash.data));
}

std::string KVCacheStore::build_key_prefix(const std::string& key_component,
                                           BlockType block_type,
                                           const std::string& schema_hash,
                                           bool is_tp_replicated,
                                           bool is_kv_split_cache,
                                           bool include_rank) const {
  std::string prefix;
  if (config_.snapshot_id.empty()) {
    prefix = "xllm-kv-v3:";
  } else {
    prefix = "xllm-kv-v4:" + std::to_string(kCacheLayoutSchemaVersion) + ":";
    append_key_field(prefix, config_.snapshot_id);
  }
  append_key_field(prefix, config_.model_id);
  append_key_field(prefix, key_component);
  if (is_tp_replicated) {
    prefix.append("mla:");
  } else {
    prefix.append(std::to_string(config_.tp_size));
    prefix.push_back(':');
  }
  prefix.append(std::to_string(static_cast<int32_t>(block_type)));
  prefix.push_back(':');
  if (!is_tp_replicated && include_rank) {
    prefix.append(std::to_string(config_.tp_rank));
    prefix.push_back(':');
  }
  if (is_kv_split_cache && config_.kv_split_size > 1) {
    prefix.append("kv:");
    prefix.append(std::to_string(config_.kv_split_size));
    prefix.push_back(':');
    if (include_rank) {
      prefix.append(std::to_string(config_.kv_split_rank));
      prefix.push_back(':');
    }
  }
  prefix.append(schema_hash);
  return prefix;
}

std::vector<KVCacheStore::PhysicalRequest> KVCacheStore::build_requests(
    Slice<BlockTransferInfo>& block_transfer_info) const {
  std::vector<PhysicalRequest> requests;
  requests.reserve(block_transfer_info.size() * max_entries_per_type_);
  for (size_t logical_index = 0; logical_index < block_transfer_info.size();
       ++logical_index) {
    const BlockTransferInfo& block_info = block_transfer_info[logical_index];
    const auto entries_it = store_index_.find(block_info.block_type);
    if (entries_it == store_index_.end()) {
      LOG(ERROR) << "KVCacheStore has no entry for BlockType "
                 << static_cast<int32_t>(block_info.block_type) << ".";
      continue;
    }
    for (const StoreEntry& entry : entries_it->second) {
      requests.emplace_back(
          PhysicalRequest{logical_index,
                          &entry,
                          make_store_object_key(entry.key_prefix, block_info)});
    }
  }
  return requests;
}

std::vector<KVCacheStore::RequestGroup> KVCacheStore::group_requests(
    const std::vector<PhysicalRequest>& requests) {
  std::vector<RequestGroup> groups;
  groups.reserve(requests.size());
  std::unordered_map<std::string, size_t> group_indices;
  group_indices.reserve(requests.size());
  for (size_t request_index = 0; request_index < requests.size();
       ++request_index) {
    const PhysicalRequest& request = requests[request_index];
    const auto [group_it, inserted] =
        group_indices.emplace(request.key, groups.size());
    if (inserted) {
      groups.emplace_back(RequestGroup{request.key, {}});
    }
    groups[group_it->second].request_indices.emplace_back(request_index);
  }
  return groups;
}

KVCacheStore::GroupedRequests KVCacheStore::build_grouped_requests(
    Slice<BlockTransferInfo>& block_transfer_info) const {
  GroupedRequests grouped;
  grouped.requests = build_requests(block_transfer_info);
  grouped.groups = group_requests(grouped.requests);
  return grouped;
}

std::vector<uint8_t> KVCacheStore::aggregate_results(
    size_t logical_count,
    const std::vector<PhysicalRequest>& requests,
    const std::vector<uint8_t>& physical_results) {
  std::vector<uint32_t> required_counts(logical_count, 0);
  std::vector<uint32_t> success_counts(logical_count, 0);
  for (size_t request_index = 0; request_index < requests.size();
       ++request_index) {
    const size_t logical_index = requests[request_index].logical_index;
    CHECK_LT(logical_index, logical_count);
    ++required_counts[logical_index];
    if (request_index < physical_results.size() &&
        physical_results[request_index] != 0) {
      ++success_counts[logical_index];
    }
  }

  std::vector<uint8_t> logical_results(logical_count, /*value=*/0);
  for (size_t logical_index = 0; logical_index < logical_count;
       ++logical_index) {
    if (required_counts[logical_index] > 0 &&
        required_counts[logical_index] == success_counts[logical_index]) {
      logical_results[logical_index] = 1;
    }
  }
  return logical_results;
}

uint32_t KVCacheStore::batch_put(
    Slice<BlockTransferInfo>& block_transfer_info) {
  if (!is_initialized_ || block_transfer_info.empty()) {
    return 0;
  }
  if (!is_storage_writer_) {
    VLOG(1) << "KVCacheStore skips remote put on a non-writer: dp_local_rank="
            << config_.dp_local_rank
            << ", kv_replica_rank=" << config_.kv_replica_rank;
    return static_cast<uint32_t>(block_transfer_info.size());
  }

  const GroupedRequests grouped = build_grouped_requests(block_transfer_info);
  const std::vector<PhysicalRequest>& requests = grouped.requests;
  const std::vector<RequestGroup>& groups = grouped.groups;
  if (groups.empty()) {
    return 0;
  }

  std::vector<uint8_t> physical_results(requests.size(), /*value=*/0);
  std::vector<StoreTransfer> writes;
  std::vector<size_t> put_group_indices;
  writes.reserve(groups.size());
  put_group_indices.reserve(groups.size());
  for (size_t group_index = 0; group_index < groups.size(); ++group_index) {
    const RequestGroup& group = groups[group_index];
    const PhysicalRequest& request = requests[group.request_indices.front()];
    if (!request.entry->is_put_owner) {
      for (size_t request_index : group.request_indices) {
        physical_results[request_index] = 1;
      }
      continue;
    }
    auto buffer = build_multi_buffer(
        *request.entry,
        block_transfer_info[request.logical_index].src_block_id);
    if (!buffer.has_value()) {
      continue;
    }
    writes.push_back({block_transfer_info[request.logical_index],
                      group.key,
                      std::move(*buffer),
                      request.entry->shard_count,
                      {}});
    put_group_indices.emplace_back(group_index);
  }

  if (!writes.empty() && backend_ != nullptr) {
    const std::vector<uint8_t> results = backend_->batch_put(writes);
    for (size_t result_index = 0; result_index < put_group_indices.size() &&
                                  result_index < results.size();
         ++result_index) {
      if (results[result_index] == 0) {
        continue;
      }
      for (size_t request_index :
           groups[put_group_indices[result_index]].request_indices) {
        physical_results[request_index] = 1;
      }
    }
  }

  const std::vector<uint8_t> logical_results =
      aggregate_results(block_transfer_info.size(), requests, physical_results);
  return static_cast<uint32_t>(std::count(
      logical_results.begin(), logical_results.end(), static_cast<uint8_t>(1)));
}

uint32_t KVCacheStore::batch_get(
    Slice<BlockTransferInfo>& block_transfer_info) {
  const auto statuses = batch_get_with_status(block_transfer_info);
  if (!statuses.hasValue()) {
    LOG(ERROR) << statuses.error();
    return 0;
  }
  return static_cast<uint32_t>(
      std::count(statuses->begin(), statuses->end(), static_cast<uint8_t>(1)));
}

StoreKeyHits KVCacheStore::batch_get_with_status(
    Slice<BlockTransferInfo>& block_transfer_info) {
  if (!is_initialized_) {
    return folly::makeUnexpected(std::string("KV Store is not initialized"));
  }

  const std::vector<PhysicalRequest> requests =
      build_requests(block_transfer_info);
  for (const auto& block : block_transfer_info) {
    if (!store_index_.contains(block.block_type)) {
      return folly::makeUnexpected(
          std::string("Unregistered block type for Store Get"));
    }
  }

  std::unordered_set<std::string> unique_keys;
  unique_keys.reserve(requests.size());
  for (const PhysicalRequest& request : requests) {
    if (!unique_keys.emplace(request.key).second) {
      return folly::makeUnexpected(
          std::string("Duplicate KVCacheStore BatchGet key in one request"));
    }
  }

  // Fully shared rows are restored by the owning peer. A mixed page still
  // carries all component sizes so a packed backend can advance its offsets.
  if (std::ranges::all_of(requests, [](const auto& request) {
        return request.entry->local_read_indices.empty();
      })) {
    return std::vector<uint8_t>(block_transfer_info.size(), 1);
  }
  if (!backend_) {
    return folly::makeUnexpected(std::string("Missing Store Get backend"));
  }
  std::vector<StoreTransfer> reads;
  reads.reserve(requests.size());
  for (const auto& request : requests) {
    const auto& block = block_transfer_info[request.logical_index];
    auto buffer = build_multi_buffer(*request.entry, block.dst_block_id);
    if (!buffer) {
      return folly::makeUnexpected(std::string("Missing Store Get buffer"));
    }
    reads.push_back({block,
                     request.key,
                     std::move(*buffer),
                     request.entry->shard_count,
                     request.entry->local_read_indices});
  }
  auto hits = backend_->batch_get(reads);
  if (!hits.hasValue()) {
    return hits;
  }
  return aggregate_results(block_transfer_info.size(), requests, *hits);
}

std::optional<StoreBuffer> KVCacheStore::build_multi_buffer(
    const StoreEntry& entry,
    int32_t block_id) const {
  if (entry.block_tensors.empty()) {
    LOG(ERROR) << "Missing Host cache for BlockType "
               << static_cast<int32_t>(entry.block_type);
    return std::nullopt;
  }

  StoreBuffer buffer;
  buffer.addresses.reserve(entry.block_tensors.size());
  buffer.sizes.reserve(entry.block_tensors.size());
  for (const torch::Tensor& tensor : entry.block_tensors) {
    if (block_id < 0 || block_id >= tensor.size(0)) {
      LOG(ERROR) << "Invalid Host cache block id=" << block_id;
      return std::nullopt;
    }
    torch::Tensor block = tensor[block_id];
    if (!block.is_contiguous() || block.numel() <= 0 ||
        static_cast<uint64_t>(block.numel()) >
            std::numeric_limits<size_t>::max() /
                static_cast<size_t>(block.element_size())) {
      LOG(ERROR) << "Invalid Host cache tensor for BlockType "
                 << static_cast<int32_t>(entry.block_type);
      return std::nullopt;
    }
    buffer.addresses.emplace_back(block.data_ptr());
    buffer.sizes.emplace_back(static_cast<size_t>(block.numel()) *
                              static_cast<size_t>(block.element_size()));
  }
  return buffer;
}

std::optional<std::vector<StoreBufferRange>> KVCacheStore::collect_ranges()
    const {
  std::vector<StoreBufferRange> ranges;
  for (const auto& [block_type, entries] : store_index_) {
    for (const StoreEntry& entry : entries) {
      const BlockTypeTensorMap tensors =
          entry.cache->get_block_type_tensors(block_type);
      for (const auto& tensor_entry : tensors) {
        const torch::Tensor& tensor = tensor_entry.second;
        if (!tensor.defined() || tensor.numel() <= 0 ||
            static_cast<uint64_t>(tensor.numel()) >
                std::numeric_limits<size_t>::max() /
                    static_cast<size_t>(tensor.element_size())) {
          LOG(ERROR) << "Invalid Host tensor registration range.";
          return std::nullopt;
        }
        ranges.emplace_back(
            StoreBufferRange{tensor.data_ptr(),
                             static_cast<size_t>(tensor.numel()) *
                                 static_cast<size_t>(tensor.element_size())});
      }
    }
  }
  return ranges;
}

}  // namespace xllm

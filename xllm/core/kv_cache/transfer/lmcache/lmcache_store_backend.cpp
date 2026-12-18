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

#include "core/kv_cache/transfer/lmcache/lmcache_store_backend.h"

#include <absl/random/distributions.h>
#include <absl/random/random.h>
#include <absl/strings/escaping.h>
#include <blake3.h>
#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

#include "core/framework/multimodal/content_hash.h"
#include "core/kv_cache/transfer/kv_cache_store.h"
#include "core/kv_cache/transfer/lmcache/lmcache_client.h"
#include "core/kv_cache/transfer/lmcache/lmcache_transfer.h"
#include "core/util/timer.h"
#include "core/util/utils.h"

namespace xllm {
namespace lmcache_client {
namespace {

struct Registration {
  proto::StorePrefixLayout layout;
  int64_t instance_id;
  uint32_t rank;
  size_t components;
  mp::MemoryLayoutDesc plane;
};

uint32_t chunk_size(const KVCacheStoreInitConfig& config, BlockType type) {
  // Each worker holds a physical page, but the prefix identifies the
  // whole logical page across the sequence shards.
  const uint32_t page = config.block_size * config.kv_split_size;
  switch (type) {
    case BlockType::LINEAR:
      return config.linear_stride;
    case BlockType::C2:
      return 2 * page;
    case BlockType::C4:
      return 4 * page;
    case BlockType::C128:
      return 128 * page;
    case BlockType::SWA:
    case BlockType::C1:
    case BlockType::KV:
      return page;
    default:
      return 0;
  }
}

// Host publishes all components of a page together. Give them one LMCache
// lock and address, keeping a separate xLLM key digest before each component.
std::optional<Registration> register_groups(
    Client& client,
    const KVCacheStoreInitConfig& config,
    StorePlaneId id,
    const StorePlane& page) {
  const auto [type, shards] = id;
  const auto& groups = page.groups;
  const uint32_t chunk = chunk_size(config, type);
  const uint32_t stride = client.service().chunk_size;
  if (!stride || !chunk || chunk % stride || groups.empty()) {
    LOG(ERROR) << "Unsupported LMCache layout for type "
               << static_cast<int32_t>(type);
    return std::nullopt;
  }
  Registration reg{};
  reg.layout.set_world_size(shards);
  reg.rank = page.rank;
  reg.layout.set_chunk_size(chunk);
  if (reg.layout.world_size() > UINT8_MAX) {
    LOG(ERROR) << "LMCache KV rank fields must fit in one byte";
    return std::nullopt;
  }
  absl::BitGen gen;
  reg.instance_id =
      absl::Uniform<int64_t>(gen, 1, std::numeric_limits<int64_t>::max());
  mp::RegisterKvCacheEngineDrivenContextRequest request;
  request.set_instance_id(reg.instance_id);
  request.set_world_size(reg.layout.world_size());
  request.set_block_size(stride);
  request.set_chunk_size(stride);
  request.set_dtype_str("uint8");
  // The engine-driven wire represents a single packed plane with use_mla.
  // Shard ownership comes from the registered Host cache components.
  request.set_use_mla(true);
  request.set_num_layers(1);
  request.set_num_physical_slots(1);
  // The coordinator requires one native chunk size. Longer xLLM pages
  // occupy the chunk at their true token endpoint.
  std::string schema = "xllm-host-v3:" + std::to_string(chunk) + ":" +
                       std::to_string(stride) + ":";
  reg.components = groups.size();
  int64_t bytes = 0;
  for (const auto& group : groups) {
    schema += std::to_string(group.rank_independent_prefix.size()) + ":" +
              group.rank_independent_prefix;
    bytes += group.bytes + XXH3_128BITS_HASH_VALUE_LEN;
  }
  reg.layout.set_l1_bytes_per_page(
      util::align_up(bytes, client.service().l1_alignment) *
      reg.layout.world_size());
  auto* plane = request.add_group_layouts();
  plane->set_num_layers(1);
  plane->set_num_physical_slots(1);
  plane->set_dtype_str("uint8");
  plane->set_hidden_dim_size(bytes);
  plane->set_tokens_per_block(stride);
  plane->set_window_tokens(stride);
  plane->set_kv_size(1);
  if (type == BlockType::LINEAR) {
    plane->set_recurrent(true);
    plane->set_window_chunks(1);
  }
  auto* shape = reg.plane.add_shapes();
  shape->add_dims(1);
  shape->add_dims(1);
  shape->add_dims(bytes);
  reg.plane.add_dtypes("uint8");
  request.set_hidden_dim_size(bytes);
  const XXH3Key digest = hash_string(schema);
  reg.layout.set_model_name(
      "xllm-" +
      absl::BytesToHexString(absl::string_view(
          reinterpret_cast<const char*>(digest.data), sizeof(digest.data))));
  request.set_model_name(reg.layout.model_name());
  if (!client.register_layout(request)) {
    return std::nullopt;
  }
  return reg;
}

class Page final {
 public:
  std::span<const StoreTransfer> entries;
  std::span<uint8_t> committed;
  const BlockTransferInfo& block() const { return entries.front().block; }
};

// The server computes the same chain from token_bytes during Lookup.
// P2P requests identify individual objects by the hash at the page end.
std::vector<mp::ObjectKey> object_keys(const Registration& reg,
                                       const mp::IpcCacheServerKey& range,
                                       uint32_t stride,
                                       const std::vector<Page>& pages) {
  std::array<uint8_t, BLAKE3_OUT_LEN> hash{};
  const std::array<uint8_t, 12> seed{};  // int64(0), uint32(0)
  blake3_hasher state;
  blake3_hasher_init(&state);
  blake3_hasher_update(&state, seed.data(), seed.size());
  blake3_hasher_finalize(&state, hash.data(), hash.size());
  const int64_t world = reg.layout.world_size();
  const int64_t rank =
      (world << 24) | (reg.rank << 16) | (world << 8) | reg.rank;
  std::vector<mp::ObjectKey> keys;
  keys.reserve(pages.size());
  size_t pos = 0;
  const size_t step = stride * sizeof(uint32_t);
  for (const auto& page : pages) {
    const auto& block = page.block();
    const size_t end = (block.store_page + 1ULL) * reg.layout.chunk_size();
    while (pos < end * sizeof(uint32_t)) {
      blake3_hasher_init(&state);
      blake3_hasher_update(&state, hash.data(), hash.size());
      blake3_hasher_update(&state, range.token_bytes().data() + pos, step);
      blake3_hasher_finalize(&state, hash.data(), hash.size());
      pos += step;
    }
    auto& key = keys.emplace_back();
    key.set_encoded_extra_attributes("\x80", 1);  // empty MessagePack map
    auto* identity = key.mutable_identity();
    identity->set_model_name(range.model_name());
    if (block.store_prefix->multimodal_salts().empty()) {
      identity->set_cache_salt(range.cache_salt());
    } else {
      identity->set_cache_salt(
          page_salt(*block.store_prefix, block.block_type, end));
    }
    identity->set_kv_rank(rank);
    identity->set_object_group_id(0);
    identity->set_chunk_hash(hash.data(), hash.size());
  }
  return keys;
}

class Backend final : public KVStoreBackend {
 public:
  explicit Backend(const KVStoreConnectionConfig& options)
      : client_(options), channel_(options) {}
  ~Backend() override {
    if (heartbeat_.joinable()) {
      heartbeat_.request_stop();
      heartbeat_.join();
    }
    for (const auto& [_, reg] : registrations_) {
      client_.unregister_layout(reg.instance_id);
    }
  }

  std::optional<StoreKeyPrefixes> init(const KVCacheStoreInitConfig& config,
                                       const StoreLayout& layout) {
    StoreKeyPrefixes descriptors;
    for (const auto& [id, plane] : layout.planes) {
      auto reg = register_groups(client_, config, id, plane);
      if (!reg) {
        return std::nullopt;
      }
      descriptors[id.first].insert(reg->layout.SerializeAsString());
      registrations_.emplace(id, std::move(*reg));
    }
    if (!channel_.connect(client_.service(), layout.memory)) {
      LOG(ERROR) << "Failed to initialize LMCache data channel";
      return std::nullopt;
    }
    LOG(INFO) << "[LMCache] transport=" << channel_.protocol()
              << ", chunk_size=" << client_.service().chunk_size;
    heartbeat_ = std::jthread([this](std::stop_token stop) {
      std::mutex mutex;
      std::unique_lock lock(mutex);
      std::condition_variable_any wakeup;
      while (!stop.stop_requested()) {
        wakeup.wait_for(
            lock, stop, std::chrono::seconds(10), [] { return false; });
        for (const auto& [_, reg] : registrations_) {
          if (stop.stop_requested()) {
            return;
          }
          if (!client_.ping(reg.instance_id)) {
            LOG(ERROR) << "LMCache Worker registration unavailable for "
                       << reg.layout.model_name();
          }
        }
      }
    });
    return descriptors;
  }

  StoreKeyHits batch_get(std::span<StoreTransfer> reads) override {
    std::vector<uint8_t> hits(reads.size(), 1);
    if (!transfer(reads, {})) {
      return folly::makeUnexpected(std::string("LMCache Retrieve failed"));
    }
    return hits;
  }

  std::vector<uint8_t> batch_put(std::span<StoreTransfer> writes) override {
    std::vector<uint8_t> committed(writes.size(), 0);
    transfer(writes, committed);
    return committed;
  }

 private:
  bool transfer(std::span<const StoreTransfer> transfers,
                std::span<uint8_t> committed) {
    std::map<StorePlaneId, std::vector<Page>> batches;
    for (size_t i = 0; i < transfers.size();) {
      const auto& block = transfers[i].block;
      const StorePlaneId id{block.block_type, transfers[i].shard_count};
      size_t end = i + 1;
      while (end < transfers.size() && &transfers[end].block == &block &&
             transfers[end].shard_count == id.second) {
        ++end;
      }
      if (end - i != registrations_.at(id).components) {
        LOG(ERROR) << "Incomplete Host page for LMCache";
        return false;
      }
      const auto entries = transfers.subspan(i, end - i);
      if (committed.empty() && std::ranges::all_of(entries, [](const auto& e) {
            return e.local_read_indices.empty();
          })) {
        i = end;
        continue;
      }
      auto& page = batches[id].emplace_back();
      page.entries = entries;
      if (!committed.empty()) {
        page.committed = committed.subspan(i, end - i);
      }
      i = end;
    }
    for (auto& [id, pages] : batches) {
      const auto type = id.first;
      const auto& reg = registrations_.at(id);
      std::ranges::sort(
          pages, {}, [](const Page& page) { return page.block().store_page; });
      const auto& first = pages.front().block();
      if (!first.store_prefix) {
        LOG(ERROR) << "LMCache requires a token prefix for each transfer";
        return false;
      }
      const auto range = make_key(reg.layout,
                                  *first.store_prefix,
                                  type,
                                  first.store_page,
                                  pages.back().block().store_page + 1ULL);
      if (!range) {
        return false;
      }
      auto keys = object_keys(reg, *range, client_.service().chunk_size, pages);
      if (!committed.empty()) {
        store(reg, pages, keys);
      } else if (!retrieve(reg, *range, pages, keys)) {
        return false;
      }
    }
    return true;
  }

  // A missing write address may mean that another writer already committed
  // the object. Check residence under a read lock before counting it.
  void check_resident(const mp::P2pLookupAndLockRequest& request,
                      const std::vector<std::span<uint8_t>>& results,
                      int64_t width) {
    mp::P2pQueryLookupResultsResponse result;
    if (!client_.lock(request, result)) {
      return;
    }
    const auto& addresses = result.addresses();
    mp::P2pUnlockObjectsRequest unlock;
    for (int32_t i = 0;
         i < std::min(request.keys_size(), addresses.addresses_size());
         ++i) {
      const auto& addr = addresses.addresses(i);
      if (addr.offset() < 0 || addr.size() <= 0) {
        continue;
      }
      *unlock.add_keys() = request.keys(i);
      if (addr.size() == width) {
        std::ranges::fill(results[i], 1);
      }
    }
    if (!client_.unlock(unlock) ||
        addresses.addresses_size() != request.keys_size()) {
      for (auto page : results) {
        std::ranges::fill(page, 0);
      }
    }
  }

  void store(const Registration& reg,
             const std::vector<Page>& pages,
             const std::vector<mp::ObjectKey>& keys) {
    mp::P2pReserveWriteRequest request;
    *request.mutable_layout_desc() = reg.plane;
    for (const auto& key : keys) {
      *request.add_keys() = key;
    }
    mp::P2pReserveWriteResponse result;
    if (!client_.reserve(request, result)) {
      return;
    }
    mp::P2pFinishWriteRequest finish;
    std::vector<Object> objects;
    std::vector<std::span<uint8_t>> reserved;
    mp::P2pLookupAndLockRequest existing;
    std::vector<std::span<uint8_t>> skipped;
    for (int32_t i = 0;
         i < std::min(request.keys_size(), result.addresses_size());
         ++i) {
      const auto& addr = result.addresses(i);
      if (addr.offset() < 0 || addr.size() <= 0) {
        *existing.add_keys() = request.keys(i);
        skipped.push_back(pages[i].committed);
        continue;
      }
      *finish.add_keys() = request.keys(i);
      objects.push_back({pages[i].entries, addr.offset(), addr.size()});
      reserved.push_back(pages[i].committed);
    }
    const bool complete = result.addresses_size() == request.keys_size();
    const bool copied = complete && channel_.transfer(objects, true);
    for (size_t i = 0; i < objects.size(); ++i) {
      finish.add_succeeded(copied);
    }
    mp::P2pFinishWriteResponse response;
    if (!client_.finish_write(finish, response) || !copied ||
        response.committed_size() != finish.keys_size()) {
      return;
    }
    for (int32_t i = 0; i < response.committed_size(); ++i) {
      std::ranges::fill(reserved[i], response.committed(i));
    }
    if (existing.keys_size()) {
      (*existing.mutable_group_layout_descs())[0] = reg.plane;
      check_resident(existing, skipped, reg.plane.shapes(0).dims(2));
    }
  }

  bool retrieve(const Registration& reg,
                const mp::IpcCacheServerKey& range,
                const std::vector<Page>& pages,
                const std::vector<mp::ObjectKey>& keys) {
    Timer timer;
    mp::P2pLookupAndLockRequest request;
    (*request.mutable_group_layout_descs())[0] = reg.plane;
    for (const auto& key : keys) {
      *request.add_keys() = key;
    }
    mp::P2pQueryLookupResultsResponse result;
    if (!client_.lock(request, result)) {
      return false;
    }
    const auto& addresses = result.addresses();
    std::vector<Object> objects;
    mp::P2pUnlockObjectsRequest unlock;
    size_t bytes = 0;
    for (int32_t i = 0;
         i < std::min(request.keys_size(), addresses.addresses_size());
         ++i) {
      const auto& addr = addresses.addresses(i);
      if (addr.offset() < 0 || addr.size() <= 0) {
        continue;
      }
      *unlock.add_keys() = request.keys(i);
      objects.push_back({pages[i].entries, addr.offset(), addr.size()});
      bytes += addr.size();
    }
    const auto lock_us = static_cast<int64_t>(timer.elapsed_microseconds());
    timer.reset();
    const bool complete = objects.size() == pages.size() &&
                          addresses.addresses_size() == request.keys_size();
    if (!complete) {
      LOG(ERROR) << "LMCache lost a prefetched object";
    }
    const bool copied = complete && channel_.transfer(objects, false);
    const auto transfer_us = static_cast<int64_t>(timer.elapsed_microseconds());
    timer.reset();
    const bool released = client_.unlock(unlock);
    const auto unlock_us = static_cast<int64_t>(timer.elapsed_microseconds());
    VLOG(1) << "[LMCache][Retrieve] worker_id=" << reg.rank
            << ", start=" << range.start() << ", end=" << range.end()
            << ", chunks=" << objects.size()
            << ", components=" << objects.size() * reg.components
            << ", bytes=" << bytes << ", rpc_us=" << lock_us + unlock_us
            << ", lock_us=" << lock_us << ", unlock_us=" << unlock_us
            << ", transfer_us=" << transfer_us
            << ", transport=" << channel_.protocol();
    return released && copied;
  }

  Client client_;
  TransferChannel channel_;
  std::map<StorePlaneId, Registration> registrations_;
  std::jthread heartbeat_;
};

}  // namespace
}  // namespace lmcache_client

std::unique_ptr<KVStoreBackend> make_lmcache_store_backend(
    const KVCacheStoreInitConfig& config,
    const StoreLayout& layout,
    StoreKeyPrefixes& prefixes) {
  auto backend = std::make_unique<lmcache_client::Backend>(config);
  auto descriptors = backend->init(config, layout);
  if (!descriptors) {
    return nullptr;
  }
  prefixes = std::move(*descriptors);
  return backend;
}

}  // namespace xllm

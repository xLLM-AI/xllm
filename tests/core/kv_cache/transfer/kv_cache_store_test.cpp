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

#include "core/kv_cache/transfer/kv_cache_store.h"

#include <Mooncake/mooncake-store/include/types.h>
#pragma push_macro("BLOCK_SIZE")
#include <Mooncake/mooncake-transfer-engine/include/transfer_engine.h>
#pragma pop_macro("BLOCK_SIZE")
#include <folly/executors/ManualExecutor.h>
#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/transfer/cache_layout.h"
#include "core/kv_cache/transfer/lmcache/lmcache_client.h"
#include "core/kv_cache/transfer/lmcache/lmcache_transfer.h"
#include "core/kv_cache/transfer/mooncake_store_backend.h"
#include "core/util/uuid.h"
#include "kv_cache.pb.h"

namespace xllm {

class KVCacheStoreTestPeer final {
 public:
  static void initialize_index(KVCacheStore* store,
                               const KVCacheStoreInitConfig& config,
                               HostCacheStoreIndex store_index) {
    store->config_ = config;
    store->initialize_store_index(std::move(store_index));
  }

  static std::vector<std::string> build_keys(
      const KVCacheStore& store,
      std::vector<BlockTransferInfo> block_transfer_info) {
    Slice<BlockTransferInfo> slice(block_transfer_info);
    const std::vector<KVCacheStore::PhysicalRequest> requests =
        store.build_requests(slice);
    std::vector<std::string> keys;
    keys.reserve(requests.size());
    for (const KVCacheStore::PhysicalRequest& request : requests) {
      keys.emplace_back(request.key);
    }
    return keys;
  }

  static std::vector<uint8_t> aggregate(
      const KVCacheStore& store,
      std::vector<BlockTransferInfo> block_transfer_info,
      const std::vector<uint8_t>& physical_results) {
    Slice<BlockTransferInfo> slice(block_transfer_info);
    const std::vector<KVCacheStore::PhysicalRequest> requests =
        store.build_requests(slice);
    return KVCacheStore::aggregate_results(
        block_transfer_info.size(), requests, physical_results);
  }

  static size_t physical_request_count(
      const KVCacheStore& store,
      std::vector<BlockTransferInfo> block_transfer_info) {
    Slice<BlockTransferInfo> slice(block_transfer_info);
    return store.build_requests(slice).size();
  }

  static size_t unique_key_count(
      const KVCacheStore& store,
      std::vector<BlockTransferInfo> block_transfer_info) {
    Slice<BlockTransferInfo> slice(block_transfer_info);
    const std::vector<KVCacheStore::PhysicalRequest> requests =
        store.build_requests(slice);
    return KVCacheStore::group_requests(requests).size();
  }

  static std::vector<uint8_t> put_owners(const KVCacheStore& store) {
    std::vector<uint8_t> owners;
    for (const auto& [block_type, entries] : store.store_index_) {
      for (const KVCacheStore::StoreEntry& entry : entries) {
        owners.emplace_back(entry.is_put_owner);
      }
    }
    return owners;
  }

  static void mark_initialized(KVCacheStore* store) {
    store->is_initialized_ = true;
  }

  static std::optional<std::string> store_device_names(
      const KVCacheStoreInitConfig& config) {
    return KVCacheStore::get_store_device_names(config);
  }

  static std::optional<StoreBuffer> multi_buffer(
      const KVCacheStore& store,
      std::vector<BlockTransferInfo> block_transfer_info) {
    Slice<BlockTransferInfo> slice(block_transfer_info);
    const std::vector<KVCacheStore::PhysicalRequest> requests =
        store.build_requests(slice);
    if (requests.empty()) {
      return std::nullopt;
    }
    const KVCacheStore::PhysicalRequest& request = requests.front();
    return store.build_multi_buffer(
        *request.entry,
        block_transfer_info[request.logical_index].dst_block_id);
  }
};

class MooncakeStoreBackendTestPeer final {
 public:
  static StoreKeyHits get_statuses(const std::vector<size_t>& expected,
                                   const std::vector<int>& results) {
    return MooncakeStoreBackend::get_statuses(expected, results);
  }

  static bool put_succeeded(int result) {
    return MooncakeStoreBackend::put_succeeded(result);
  }
};

namespace {

class ScopedEnvVar final {
 public:
  explicit ScopedEnvVar(const std::string& name) : name_(name) {
    const char* value = std::getenv(name_.c_str());
    if (value != nullptr) {
      old_value_ = value;
    }
  }

  ~ScopedEnvVar() {
    if (old_value_.has_value()) {
      setenv(name_.c_str(), old_value_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
  }

  bool set(const std::string& value) {
    return setenv(name_.c_str(), value.c_str(), /*overwrite=*/1) == 0;
  }

 private:
  std::string name_;
  std::optional<std::string> old_value_;
};

KVCache make_attention_cache(int64_t host_blocks, int64_t width) {
  const torch::TensorOptions options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  return KVCache(
      KVCacheTensors{torch::zeros({host_blocks, 2, width}, options),
                     torch::zeros({host_blocks, 2, width}, options)});
}

KVCache make_linear_cache(int64_t host_blocks, int64_t width) {
  const torch::TensorOptions options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  return KVCache(LinearAttentionKVCacheTensors{
      torch::zeros({host_blocks, width}, options),
      torch::zeros({host_blocks, width}, options)});
}

BlockTransferInfo make_block_info(uint8_t hash_value,
                                  BlockType block_type = BlockType::KV,
                                  int32_t destination_block_id = 0) {
  std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash_key;
  hash_key.fill(hash_value);
  return BlockTransferInfo(/*src_id=*/0,
                           destination_block_id,
                           hash_key.data(),
                           TransferType::G2H,
                           block_type);
}

KVCacheStoreInitConfig make_store_config(
    const std::string& model_id = "target-model",
    uint32_t tp_rank = 1,
    uint32_t tp_size = 2) {
  KVCacheStoreInitConfig config;
  config.model_id = model_id;
  config.tp_rank = tp_rank;
  config.tp_size = tp_size;
  config.dp_local_rank = tp_rank;
  config.kv_replica_rank = tp_rank;
  return config;
}

TEST(LMCacheStoreTest, UnconfirmedDmaStopsTheWorker) {
  using State = mooncake::TransferStatusEnum;
  using Clock = std::chrono::steady_clock;
  for (const auto state : {State::WAITING, State::PENDING, State::TIMEOUT}) {
    const auto deadline = state == State::TIMEOUT ? Clock::time_point::max()
                                                  : Clock::time_point::min();
    // A second poll would incorrectly accept a late success.
    bool first = true;
    const auto poll = [&] {
      return mooncake::TransferStatus{
          std::exchange(first, false) ? state : State::COMPLETED, 0};
    };
    EXPECT_DEATH(lmcache_client::detail::wait_for_segment(
                     /*index=*/1, deadline, poll),
                 "LMCache TE .*segment 1");
  }
}

TEST(LMCacheStoreTest, ConfirmedDmaFailureReturnsToTheCaller) {
  using State = mooncake::TransferStatusEnum;
  bool first = true;
  const auto status = lmcache_client::detail::wait_for_segment(
      /*index=*/0, std::chrono::steady_clock::time_point::max(), [&] {
        return mooncake::TransferStatus{
            std::exchange(first, false) ? State::WAITING : State::FAILED, 0};
      });
  EXPECT_EQ(status.s, State::FAILED);
}

TEST(LMCacheStoreTest, NativeKeySkipsHostPagesAndPreservesDraftDependency) {
  proto::StorePrefixLayout layout;
  layout.set_model_name("test");
  layout.set_world_size(4);
  layout.set_chunk_size(2);
  proto::StorePrefix prefix;
  prefix.set_lookahead(true);
  for (int32_t token : {10, 11, 12, 13, 14}) {
    prefix.add_token_ids(token);
  }
  const auto key_for = [&](BlockType type) {
    return lmcache_client::make_key(layout, prefix, type, 1, 2);
  };
  const auto kv = key_for(BlockType::KV);
  const auto state = key_for(BlockType::LINEAR);
  ASSERT_TRUE(kv && state);
  EXPECT_EQ(kv->start(), 2);
  EXPECT_EQ(kv->end(), 4);
  EXPECT_EQ(kv->token_bytes().size(), 4 * sizeof(uint32_t));
  EXPECT_FALSE(kv->has_worker_id());
  prefix.set_token_ids(4, 42);
  EXPECT_NE(key_for(BlockType::KV)->token_bytes(), kv->token_bytes());
  EXPECT_EQ(key_for(BlockType::LINEAR)->token_bytes(), state->token_bytes());
  // A placeholder in the draft's lookahead belongs to attention only.
  auto* image = prefix.add_multimodal_salts();
  image->set_offset(4);
  image->set_cache_salt("image");
  EXPECT_NE(key_for(BlockType::KV)->cache_salt(), kv->cache_salt());
  EXPECT_EQ(key_for(BlockType::LINEAR)->cache_salt(), state->cache_salt());
  image->set_offset(3);
  EXPECT_NE(key_for(BlockType::LINEAR)->cache_salt(), state->cache_salt());
  prefix.clear_multimodal_salts();
  prefix.set_token_ids(0, 21);
  EXPECT_NE(key_for(BlockType::KV)->cache_salt(), kv->cache_salt());
  prefix.mutable_token_ids()->RemoveLast();
  EXPECT_FALSE(key_for(BlockType::KV));
  EXPECT_TRUE(key_for(BlockType::LINEAR));
}

TEST(LMCacheStoreTest, RejectsShortOrOutOfPoolPeerDescriptors) {
  auto block = make_block_info(8);
  const std::string target = "target";
  const std::string draft = "draft";
  std::array<uint8_t, 3> k{1, 2, 3};
  std::array<uint8_t, 2> v{4, 5};
  std::array<uint8_t, 1> d{6};
  const StoreTransfer entries[] = {
      {block, target, {{k.data(), v.data()}, {k.size(), v.size()}}, 1, {}},
      {block, draft, {{d.data()}, {d.size()}}, 1, {}}};
  constexpr int64_t size = 2 * XXH3_128BITS_HASH_VALUE_LEN + 6;
  lmcache_client::Object object{entries, 7, size};
  EXPECT_TRUE(object.fits(size + 7));
  EXPECT_FALSE(object.fits(size + 6));
  object.size--;
  EXPECT_FALSE(object.fits(size + 7));
  object.size = size;
  object.offset = -1;
  EXPECT_FALSE(object.fits(UINT64_MAX));
}

KVCacheStoreInitConfig lmcache_config(const char* address,
                                      uint32_t rank,
                                      uint32_t size) {
  auto config = make_store_config("test", rank, size);
  config.backend = "lmcache";
  config.master_server_address = address;
  if (const char* protocol = std::getenv("XLLM_TEST_LMCACHE_PROTOCOL")) {
    config.protocol = protocol;
  }
  if (const char* devices = std::getenv("XLLM_TEST_LMCACHE_RDMA_DEVICES")) {
    config.rdma_devices = devices;
  }
  return config;
}

StoreKeyPrefixes store_prefixes(const KVCacheStore& store) {
  proto::StoreKeyLayout desc;
  store.get_store_key_layout(&desc);
  StoreKeyPrefixes layout;
  for (const auto& entry : desc.entries()) {
    layout[static_cast<BlockType>(entry.block_type())].insert(
        entry.key_prefix());
  }
  return layout;
}

TEST(LMCacheStoreTest, FreshReaderRequiresEveryShardOfTheTerminalCheckpoint) {
  const char* address = std::getenv("XLLM_TEST_LMCACHE_ADDRESS");
  if (!address) {
    GTEST_SKIP() << "Requires an independent LMCache server";
  }
  // The writer is a fresh process. Share a unique namespace across re-exec.
  constexpr char kNamespace[] = "XLLM_TEST_LMCACHE_NAMESPACE";
  ScopedEnvVar scope(kNamespace);
  if (!std::getenv(kNamespace)) {
    ASSERT_TRUE(scope.set(ShortUUID().random()));
  }
  constexpr size_t kStride = 2048;
  constexpr size_t kPages = kStride / 128;
  auto prefix = std::make_shared<proto::StorePrefix>();
  prefix->set_cache_salt(std::getenv(kNamespace));
  prefix->set_lookahead(true);
  for (int32_t i = 0; i <= 32768; ++i) {
    prefix->add_token_ids(i);
  }

  struct Shard {
    KVCache target = make_attention_cache(4, 19);
    KVCache draft = make_attention_cache(4, 11);
    KVCache state{
        LinearAttentionKVCacheTensors{torch::zeros({4, 17}, torch::kUInt8),
                                      torch::zeros({4, 53}, torch::kUInt8)}};
    KVCacheStore store;
  };
  const auto init = [&](Shard& shard, uint32_t rank) {
    auto config = lmcache_config(address, rank, 4);
    config.linear_stride = kStride;
    ASSERT_TRUE(shard.store.init(
        config,
        {{BlockType::KV,
          {{0, "target", &shard.target},
           {1, "draft", &shard.draft, false, false}}},
         {BlockType::LINEAR, {{0, "target", &shard.state, true}}}}));
    uint8_t base = 1 + 48 * rank;
    for (auto* cache : {&shard.target, &shard.draft, &shard.state}) {
      const auto type =
          cache == &shard.state ? BlockType::LINEAR : BlockType::KV;
      const auto tensors = cache->get_block_type_tensors(type);
      ASSERT_EQ(tensors.size(), 2u);
      for (const auto& [_, tensor] : tensors) {
        tensor[0].copy_(torch::arange(tensor[0].numel(), tensor.options())
                            .reshape_as(tensor[0]) +
                        base);
        tensor[1].copy_(tensor[0] + 5);
        base += 7;
      }
    }
  };
  // Host already holds the first 28,672 tokens. Only the two missing
  // intervals and their candidate checkpoints are present in this probe.
  StoragePrefetchRequest candidates;
  std::vector<BlockTransferInfo> writes;
  for (uint32_t i = 0; i < 2; ++i) {
    const auto add_page = [&](BlockType type, uint32_t index) {
      auto read = make_block_info(1 + writes.size(), type, 2 + i);
      read.src_block_id = -1;
      read.store_page = index;
      read.store_prefix = prefix;
      candidates.transfer_infos.push_back(read);
      auto& put = writes.emplace_back(read);
      put.src_block_id = i;
      put.dst_block_id = -1;
      put.transfer_type = TransferType::H2G;
    };
    for (size_t page = 0; page < kPages; ++page) {
      add_page(BlockType::KV, (14 + i) * kPages + page);
    }
    add_page(BlockType::LINEAR, 14 + i);
    candidates.units.push_back({writes.size() - 1, writes.size(), true});
  }
  auto writer = [&] {
    for (uint32_t rank = 0; rank < 4; ++rank) {
      Shard shard;
      init(shard, rank);
      const size_t count = writes.size() - (rank == 3);
      const std::vector<BlockTransferInfo> batch(writes.begin(),
                                                 writes.begin() + count);
      ASSERT_EQ(shard.store.batch_put(batch), count);
    }
  };
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  ASSERT_EXIT(
      {
        writer();
        std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0),
      "");

  std::array<Shard, 4> shards;
  for (uint32_t rank = 0; rank < 4; ++rank) {
    init(shards[rank], rank);
  }
  auto metadata = KVStoreBackend::create_metadata(
      lmcache_config(address, 0, 4), {store_prefixes(shards[0].store)});
  ASSERT_NE(metadata, nullptr);
  const auto lookup = [&] {
    prefix->set_lookup_id(ShortUUID().random());
    return metadata->lookup_prefix(0, candidates, 1).get();
  };
  const auto restore = [&](size_t expected_tokens) {
    auto match = lookup();
    ASSERT_TRUE(match.hasValue());
    ASSERT_NE(match->lease, nullptr);
    const size_t count = match->selected.unit_count();
    ASSERT_EQ((14 + count) * kStride, expected_tokens);
    auto& reads = match->selected.transfer_infos;
    ASSERT_EQ(reads.size(), count * kPages + 1);
    EXPECT_EQ(reads.back().block_type, BlockType::LINEAR);
    EXPECT_EQ(reads.back().store_page, 13 + count);
    for (uint32_t rank = 0; rank < 4; ++rank) {
      SCOPED_TRACE(rank);
      auto& shard = shards[rank];
      EXPECT_EQ(shard.store.batch_get(reads), reads.size());
      for (auto* cache : {&shard.target, &shard.draft, &shard.state}) {
        const bool linear = cache == &shard.state;
        const auto type = linear ? BlockType::LINEAR : BlockType::KV;
        for (const auto& [role, tensor] : cache->get_block_type_tensors(type)) {
          for (size_t i = linear ? count - 1 : 0; i < count; ++i) {
            EXPECT_TRUE(torch::equal(tensor[2 + i], tensor[i]))
                << static_cast<int32_t>(role);
            tensor[2 + i].zero_();
          }
        }
      }
    }
    // An explicit Get error invalidates the batch, unlike a normal miss.
    reads.front().hash_key[0] ^= 1;
    Slice<BlockTransferInfo> invalid(reads);
    EXPECT_FALSE(shards[0].store.batch_get_with_status(invalid).hasValue());
    EXPECT_TRUE(match->lease->finish().get());
  };
  restore(30720);
  ASSERT_EQ(shards[3].store.batch_put(std::vector{writes.back()}), 1u);
  restore(32768);
  prefix->set_token_ids(0, 1234);
  auto miss = lookup();
  ASSERT_TRUE(miss.hasValue());
  EXPECT_TRUE(miss->selected.units.empty());
  EXPECT_FALSE(miss->lease);
}

TEST(LMCacheStoreTest, ChangingAnImageKeepsOnlyTheUnaffectedPrefix) {
  const char* address = std::getenv("XLLM_TEST_LMCACHE_ADDRESS");
  if (!address) {
    GTEST_SKIP() << "Requires an independent LMCache server";
  }
  constexpr uint32_t kPages = 5;
  auto config = lmcache_config(address, /*rank=*/0, /*size=*/1);
  config.model_id = ShortUUID().random();
  KVCache cache = make_attention_cache(2 * kPages, /*width=*/8);
  KVCacheStore store;
  ASSERT_TRUE(store.init(config, {{BlockType::KV, {{0, "target", &cache}}}}));
  const auto tensors = cache.get_block_type_tensors(BlockType::KV);
  auto prefix = std::make_shared<proto::StorePrefix>();
  prefix->set_cache_salt("text");
  for (uint32_t i = 0; i < kPages * config.block_size; ++i) {
    prefix->add_token_ids(i);
  }
  auto* first = prefix->add_multimodal_salts();
  first->set_offset(2 * config.block_size);
  first->set_cache_salt("first");
  auto* second = prefix->add_multimodal_salts();
  second->set_offset(3 * config.block_size + 5);
  second->set_cache_salt("both");
  StoragePrefetchRequest candidate;
  std::vector<BlockTransferInfo> writes;
  candidate.transfer_infos.reserve(kPages);
  candidate.units.reserve(kPages);
  writes.reserve(kPages);
  for (uint32_t i = 0; i < kPages; ++i) {
    for (const auto& [_, tensor] : tensors) {
      tensor[i].fill_(i + 1);
    }
    auto read = make_block_info(static_cast<uint8_t>(i + 1),
                                BlockType::KV,
                                static_cast<int32_t>(i + kPages));
    read.store_prefix = prefix;
    read.store_page = i;
    candidate.transfer_infos.push_back(read);
    candidate.units.push_back({i + 1, i + 1, false});
    auto& put = writes.emplace_back(read);
    put.transfer_type = TransferType::H2G;
    put.src_block_id = i;
    put.dst_block_id = -1;
  }
  ASSERT_EQ(store.batch_put(writes), kPages);
  auto metadata =
      KVStoreBackend::create_metadata(config, {store_prefixes(store)});
  ASSERT_NE(metadata, nullptr);
  const auto restore = [&prefix, &metadata, &candidate, &store, &tensors](
                           size_t pages) {
    SCOPED_TRACE(pages);
    prefix->set_lookup_id(ShortUUID().random());
    auto match = metadata
                     ->lookup_prefix(
                         /*dp_rank=*/0, candidate, /*required_tail_units=*/0)
                     .get();
    ASSERT_TRUE(match.hasValue() && match->lease);
    EXPECT_EQ(match->selected.unit_count(), pages);
    EXPECT_EQ(store.batch_get(match->selected.transfer_infos), pages);
    EXPECT_TRUE(match->lease->finish().get());
    for (const auto& [_, tensor] : tensors) {
      for (size_t i = 0; i < kPages; ++i) {
        EXPECT_EQ(tensor[kPages + i].equal(tensor[i]), i < pages);
        tensor[kPages + i].zero_();
      }
    }
  };
  restore(kPages);
  second->set_cache_salt("changed-second");
  restore(/*pages=*/3);
  first->set_cache_salt("changed-first");
  restore(/*pages=*/2);
  prefix->clear_multimodal_salts();
  restore(/*pages=*/2);
}

TEST(LMCacheStoreTest, PendingLookupDoesNotBlockReleasingEarlierLocks) {
  const char* address = std::getenv("XLLM_TEST_LMCACHE_ADDRESS");
  if (!address) {
    GTEST_SKIP() << "Requires an independent LMCache server";
  }
  auto config = lmcache_config(address, 0, 1);
  config.model_id = ShortUUID().random();
  KVCache cache = make_attention_cache(2, 8);
  KVCacheStore store;
  ASSERT_TRUE(store.init(config, {{BlockType::KV, {{0, "target", &cache}}}}));
  auto prefix = std::make_shared<proto::StorePrefix>();
  for (uint32_t i = 0; i < config.block_size; ++i) {
    prefix->add_token_ids(i);
  }
  auto page = make_block_info(9, BlockType::KV, 1);
  page.store_prefix = prefix;
  page.transfer_type = TransferType::H2G;
  ASSERT_EQ(store.batch_put(std::vector{page}), 1u);
  page.transfer_type = TransferType::G2H;
  StoragePrefetchRequest candidate;
  candidate.transfer_infos.push_back(page);
  candidate.units.push_back({1, 1, false});

  for (const uint32_t slots : {1u, 128u}) {
    SCOPED_TRACE(slots);
    config.max_inflight_lookups = slots;
    auto layout = store_prefixes(store);
    auto large = layout;
    if (slots > 1) {
      // Charge the queued prefix the whole L1 budget without allocating it.
      auto& entries = large.at(BlockType::KV);
      proto::StorePrefixLayout desc;
      ASSERT_TRUE(desc.ParseFromString(*entries.begin()));
      desc.set_l1_bytes_per_page(
          lmcache_client::Client(config).service().prefetch_budget_bytes);
      entries = {desc.SerializeAsString()};
    }
    auto metadata = KVStoreBackend::create_metadata(config, {layout, large});
    ASSERT_NE(metadata, nullptr);
    prefix->set_lookup_id(ShortUUID().random());
    auto first = metadata->lookup_prefix(0, candidate, 0).get();
    ASSERT_TRUE(first.hasValue() && first->lease);
    folly::ManualExecutor io;
    auto next = std::make_shared<proto::StorePrefix>(*prefix);
    next->set_lookup_id(ShortUUID().random());
    auto queued = candidate;
    queued.transfer_infos[0].store_prefix = next;
    // Hold the first lease past the deadline. Neither the slot nor the
    // byte limit may require that lease to finish before timing out.
    StoreLookupContext context;
    context.deadline =
        StoreLookupContext::Clock::now() + std::chrono::milliseconds(20);
    auto expired = metadata->lookup_prefix(1, queued, 0, context)
                       .get(std::chrono::seconds(5));
    ASSERT_TRUE(expired.hasValue());
    EXPECT_TRUE(expired->selected.units.empty());
    EXPECT_FALSE(expired->lease);

    bool cancelled = false;
    StoreLookupContext pending;
    pending.stop_requested = [&cancelled] { return cancelled; };
    auto abandoned = metadata->lookup_prefix(1, queued, 0, pending).via(&io);
    io.drain();
    EXPECT_FALSE(abandoned.isReady());
    cancelled = true;
    auto waiting = metadata->lookup_prefix(1, queued, 0).via(&io);
    io.drain();
    EXPECT_FALSE(waiting.isReady());
    EXPECT_TRUE(first->lease->finish().via(&io).getVia(&io));
    auto skipped = std::move(abandoned).getVia(&io);
    ASSERT_TRUE(skipped.hasValue());
    EXPECT_TRUE(skipped->selected.units.empty());
    EXPECT_FALSE(skipped->lease);
    auto second = std::move(waiting).getVia(&io);
    ASSERT_TRUE(second.hasValue() && second->lease);
    EXPECT_TRUE(second->lease->finish().get());
  }
}

class SnapshotObjects final : public ObjectStoreMetadata {
 public:
  StoreKeyHits exists(const std::vector<std::string>& keys) override {
    std::vector<uint8_t> present;
    present.reserve(keys.size());
    for (const auto& key : keys) {
      present.emplace_back(objects.contains(key));
    }
    return present;
  }
  std::unordered_set<std::string> objects;
};

TEST(KVCacheStoreTest, SourceCheckpointsRequireOneLayoutAndEveryShard) {
  ModelArgs args;
  args.model_type("deepseek_v41")
      .n_layers(5)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios({0, 2, 2, 1, 1})
      .kv_source_layer_ids({1, 3})
      .index_source_layer_ids({1, 2, 3})
      .enable_swa_bounded_replay(true);
  CacheLayoutOptions options;
  options.block_size = 128;
  options.indexer_cache_dtype = "int8";
  const ModelCacheLayout layout(args, options);
  const std::string id = KVCacheStore::snapshot_id(layout, "checkpoint-a");
  EXPECT_NE(id, KVCacheStore::snapshot_id(layout, "checkpoint-b"));
  args.index_source_layer_ids({1, 3});
  // Same KV owners and shapes, but layer 2 now reuses top-k.
  EXPECT_NE(id,
            KVCacheStore::snapshot_id(ModelCacheLayout(args, options),
                                      "checkpoint-a"));
  args.index_source_layer_ids({1, 2, 3});
  args.enable_swa_bounded_replay(false);
  EXPECT_NE(id,
            KVCacheStore::snapshot_id(ModelCacheLayout(args, options),
                                      "checkpoint-a"));
  args.enable_swa_bounded_replay(true);
  options.indexer_cache_dtype = "auto";
  EXPECT_NE(id,
            KVCacheStore::snapshot_id(ModelCacheLayout(args, options),
                                      "checkpoint-a"));

  DeepSeekV4KVCacheTensors tensors;
  tensors.key_cache = torch::ones({2, 8});
  tensors.index_cache = torch::ones({2, 4});
  tensors.compressed_block_type = BlockType::C1;
  KVCache c1(tensors);
  tensors.compressed_block_type = BlockType::C2;
  tensors.swa_cache = torch::ones({2, 3, 8});
  tensors.compress_kv_state = torch::ones({2, 8});
  tensors.compress_score_state = torch::ones({2, 8});
  KVCache c2(tensors);
  StoragePrefetchRequest probe;
  probe.transfer_infos = {make_block_info(1, BlockType::C1),
                          make_block_info(2, BlockType::C1),
                          make_block_info(3, BlockType::C2),
                          make_block_info(4, BlockType::SWA)};
  probe.units.push_back({3, 4, true});
  StoreKeyRegistry registry(/*dp_size=*/1);
  SnapshotObjects metadata;
  std::vector<std::string> keys;
  for (uint32_t rank = 0; rank < 2; ++rank) {
    KVCacheStore store;
    auto config = make_store_config("model", rank, /*tp_size=*/2);
    config.snapshot_id = id;
    KVCacheStoreTestPeer::initialize_index(
        &store,
        config,
        {{BlockType::C1, {{0, "main", &c1}}},
         {BlockType::C2, {{0, "main", &c2}}},
         {BlockType::SWA, {{0, "main", &c2}}}});
    KVCacheStoreTestPeer::mark_initialized(&store);
    proto::StoreKeyLayout report;
    store.get_store_key_layout(&report);
    ASSERT_EQ(report.schema_version(), kCacheLayoutSchemaVersion);
    ASSERT_TRUE(registry.register_worker(/*dp_rank=*/0, report));
    report.set_schema_version(kLegacyCacheLayoutSchemaVersion);
    EXPECT_FALSE(registry.register_worker(/*dp_rank=*/0, report));
    report.set_schema_version(kCacheLayoutSchemaVersion);
    report.set_snapshot_id(KVCacheStore::snapshot_id(layout, "checkpoint-b"));
    EXPECT_FALSE(registry.register_worker(/*dp_rank=*/0, report));
    keys = KVCacheStoreTestPeer::build_keys(store, probe.transfer_infos);
    ASSERT_EQ(keys.size(), 4u);
    for (const auto& key : keys) {
      EXPECT_TRUE(key.starts_with("xllm-kv-v4:"));
      EXPECT_TRUE(metadata.objects.emplace(key).second);
    }
  }
  metadata.set_prefix_layouts(std::move(registry).take_layouts());
  const auto lookup = [&] {
    return metadata
        .lookup_prefix(/*dp_rank=*/0,
                       probe,
                       /*required_tail_units=*/1,
                       {})
        .get();
  };
  for (const auto& key : keys) {
    metadata.objects.erase(key);
    const auto missing = lookup();
    ASSERT_TRUE(missing.hasValue());
    EXPECT_TRUE(missing->selected.units.empty());
    metadata.objects.insert(key);
  }
  const auto complete = lookup();
  ASSERT_TRUE(complete.hasValue());
  EXPECT_EQ(complete->selected.transfer_infos.size(), 4u);
}

TEST(KVCacheStoreTest, LegacyWorkerReadsUnversionedKeysOnlyForExistingPools) {
  proto::StoreKeyLayout legacy;
  auto* entry = legacy.add_entries();
  entry->set_block_type(proto::C128);
  entry->set_key_prefix("xllm-kv-v3:existing");
  StoreKeyRegistry registry(/*dp_size=*/1);
  ASSERT_TRUE(registry.register_worker(/*dp_rank=*/0, legacy));
  entry->set_block_type(proto::C2);
  EXPECT_FALSE(registry.register_worker(/*dp_rank=*/0, legacy));
  SnapshotObjects metadata;
  metadata.set_prefix_layouts(std::move(registry).take_layouts());
  StoragePrefetchRequest probe;
  probe.transfer_infos.emplace_back(make_block_info(1, BlockType::C128));
  probe.units.push_back({1, 1});
  metadata.objects.insert("xllm-kv-v3:existing" +
                          std::string(XXH3_128BITS_HASH_VALUE_LEN, '\1'));
  const auto hit = metadata
                       .lookup_prefix(/*dp_rank=*/0,
                                      probe,
                                      /*required_tail_units=*/0,
                                      {})
                       .get();
  ASSERT_TRUE(hit.hasValue());
  EXPECT_EQ(hit->selected.units.size(), 1u);
}

TEST(KVCacheStoreTest, TargetKeyDoesNotDependOnDraftRegistration) {
  KVCache target_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCache draft_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/4);

  KVCacheStore target_only_store;
  HostCacheStoreIndex target_only_index;
  target_only_index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0, "main", &target_cache});
  KVCacheStoreTestPeer::initialize_index(
      &target_only_store, make_store_config(), std::move(target_only_index));

  KVCacheStore speculative_store;
  HostCacheStoreIndex speculative_index;
  speculative_index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0, "main", &target_cache});
  speculative_index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/1,
                          "spec_draft::mtp::draft-model",
                          &draft_cache,
                          /*enable_mla=*/false,
                          /*is_target=*/false});
  KVCacheStoreTestPeer::initialize_index(
      &speculative_store, make_store_config(), std::move(speculative_index));

  const std::vector<BlockTransferInfo> block_info = {make_block_info(3)};
  const auto target_only_keys =
      KVCacheStoreTestPeer::build_keys(target_only_store, block_info);
  const auto speculative_keys =
      KVCacheStoreTestPeer::build_keys(speculative_store, block_info);

  ASSERT_EQ(target_only_keys.size(), 1U);
  ASSERT_EQ(speculative_keys.size(), 2U);
  EXPECT_EQ(target_only_keys.front(), speculative_keys[0]);
  EXPECT_NE(speculative_keys[0], speculative_keys[1]);
  EXPECT_EQ(target_only_keys.front().find("xllm-kv-v3:"), 0U);
}

TEST(KVCacheStoreTest, DraftKeyDependsOnTargetDraftAndAlgorithm) {
  KVCache draft_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/4);
  const std::vector<BlockTransferInfo> block_info = {make_block_info(5)};

  const auto build_draft_key = [&draft_cache, &block_info](
                                   const std::string& target_model_id,
                                   const std::string& component) {
    KVCacheStore store;
    HostCacheStoreIndex index;
    index[BlockType::KV].emplace_back(HostCacheStoreEntry{/*cache_handle=*/1,
                                                          component,
                                                          &draft_cache,
                                                          /*enable_mla=*/false,
                                                          /*is_target=*/false});
    KVCacheStoreTestPeer::initialize_index(
        &store, make_store_config(target_model_id), std::move(index));
    return KVCacheStoreTestPeer::build_keys(store, block_info).front();
  };

  const std::string baseline =
      build_draft_key("target-a", "spec_draft::mtp::draft-a");
  EXPECT_NE(baseline, build_draft_key("target-b", "spec_draft::mtp::draft-a"));
  EXPECT_NE(baseline, build_draft_key("target-a", "spec_draft::mtp::draft-b"));
  EXPECT_NE(baseline,
            build_draft_key("target-a", "spec_draft::dspark::draft-a"));
  EXPECT_EQ(baseline, build_draft_key("target-a", "spec_draft::mtp::draft-a"));
}

TEST(KVCacheStoreTest, SchemaExcludesHostCapacity) {
  KVCache small_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCache large_cache = make_attention_cache(/*host_blocks=*/5, /*width=*/8);
  KVCache different_cache =
      make_attention_cache(/*host_blocks=*/2, /*width=*/16);
  const std::vector<BlockTransferInfo> block_info = {make_block_info(7)};

  const auto build_target_key = [&block_info](KVCache* cache) {
    KVCacheStore store;
    HostCacheStoreIndex index;
    index[BlockType::KV].emplace_back(
        HostCacheStoreEntry{/*cache_handle=*/0, "main", cache});
    KVCacheStoreTestPeer::initialize_index(
        &store, make_store_config(), std::move(index));
    return KVCacheStoreTestPeer::build_keys(store, block_info).front();
  };

  EXPECT_EQ(build_target_key(&small_cache), build_target_key(&large_cache));
  EXPECT_NE(build_target_key(&small_cache), build_target_key(&different_cache));
}

TEST(KVCacheStoreTest, MixedTargetMlaAndDraftKeyLayouts) {
  KVCache target_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCache draft_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/4);
  KVCache linear_cache = make_linear_cache(/*host_blocks=*/2, /*width=*/6);

  const auto build_keys = [&](uint32_t tp_rank,
                              uint32_t tp_size,
                              int32_t split_size,
                              int32_t split_rank) {
    KVCacheStore store;
    HostCacheStoreIndex index;
    index[BlockType::KV].emplace_back(HostCacheStoreEntry{
        /*cache_handle=*/0, "main", &target_cache, /*enable_mla=*/true});
    index[BlockType::KV].emplace_back(HostCacheStoreEntry{/*cache_handle=*/1,
                                                          "spec_draft::mtp::d",
                                                          &draft_cache,
                                                          /*enable_mla=*/false,
                                                          /*is_target=*/false});
    index[BlockType::LINEAR].emplace_back(HostCacheStoreEntry{
        /*cache_handle=*/0, "main", &linear_cache, /*enable_mla=*/true});
    KVCacheStoreInitConfig config =
        make_store_config("target-model", tp_rank, tp_size);
    config.kv_split_size = split_size;
    config.kv_split_rank = split_rank;
    KVCacheStoreTestPeer::initialize_index(&store, config, std::move(index));
    return KVCacheStoreTestPeer::build_keys(
        store,
        {make_block_info(8, BlockType::KV),
         make_block_info(8, BlockType::LINEAR)});
  };

  const auto keys = build_keys(/*tp_rank=*/3,
                               /*tp_size=*/8,
                               /*split_size=*/2,
                               /*split_rank=*/1);
  ASSERT_EQ(keys.size(), 3U);
  const std::string target_key = keys[0];
  const std::string draft_key = keys[1];
  const std::string linear_key = keys[2];
  EXPECT_NE(target_key.find(":main:mla:0:kv:2:1:"), std::string::npos)
      << target_key;
  EXPECT_NE(draft_key.find(":spec_draft::mtp::d:8:0:3:"), std::string::npos)
      << draft_key;
  EXPECT_EQ(draft_key.find(":kv:"), std::string::npos) << draft_key;
  EXPECT_NE(linear_key.find(":main:8:5:3:"), std::string::npos) << linear_key;
  EXPECT_EQ(linear_key.find(":kv:"), std::string::npos) << linear_key;

  const auto other_split = build_keys(/*tp_rank=*/3,
                                      /*tp_size=*/8,
                                      /*split_size=*/2,
                                      /*split_rank=*/0);
  EXPECT_NE(target_key, other_split[0]);
  const auto other_split_size = build_keys(/*tp_rank=*/3,
                                           /*tp_size=*/8,
                                           /*split_size=*/4,
                                           /*split_rank=*/1);
  EXPECT_NE(target_key, other_split_size[0]);
  EXPECT_EQ(draft_key, other_split[1]);
  EXPECT_EQ(draft_key, other_split_size[1]);
  EXPECT_EQ(linear_key, other_split[2]);
  EXPECT_EQ(linear_key, other_split_size[2]);

  const auto other_rank = build_keys(/*tp_rank=*/7,
                                     /*tp_size=*/8,
                                     /*split_size=*/2,
                                     /*split_rank=*/1);
  EXPECT_EQ(target_key, other_rank[0]);
  const auto single_tp = build_keys(/*tp_rank=*/0,
                                    /*tp_size=*/1,
                                    /*split_size=*/2,
                                    /*split_rank=*/1);
  EXPECT_EQ(target_key, single_tp[0]);
  EXPECT_NE(draft_key, other_rank[1]);
  EXPECT_NE(draft_key, single_tp[1]);
  EXPECT_NE(linear_key, other_rank[2]);
  EXPECT_NE(linear_key, single_tp[2]);
}

TEST(KVCacheStoreTest, WriterOwnershipFollowsTopology) {
  struct Topology {
    uint32_t tp_size;
    uint32_t cp_size;
    int32_t kv_split_size;
  };
  const Topology topologies[] = {{8, 1, 2}, {2, 4, 2}, {8, 4, 2}, {8, 1, 8}};
  struct CacheLayout {
    bool enable_mla;
    bool is_target;
    BlockType block_type;
  };
  const CacheLayout layouts[] = {{true, true, BlockType::KV},
                                 {false, true, BlockType::KV},
                                 {true, false, BlockType::KV},
                                 {false, false, BlockType::KV},
                                 {true, true, BlockType::LINEAR}};
  for (const auto& topology : topologies) {
    for (const auto& layout : layouts) {
      std::map<std::string, uint32_t> writers;
      for (uint32_t rank = 0; rank < 8; ++rank) {
        const uint32_t ranks_per_split = 8 / topology.kv_split_size;
        auto config = make_store_config(
            "target-model", rank % topology.tp_size, topology.tp_size);
        config.dp_local_rank = rank;
        config.kv_split_size = topology.kv_split_size;
        config.kv_split_rank = topology.cp_size == 1
                                   ? rank % topology.kv_split_size
                                   : rank / ranks_per_split;
        config.kv_replica_rank = topology.cp_size == 1
                                     ? rank / topology.kv_split_size
                                     : rank % ranks_per_split;
        KVCache cache =
            layout.block_type == BlockType::LINEAR
                ? make_linear_cache(/*host_blocks=*/2, /*width=*/6)
                : make_attention_cache(/*host_blocks=*/2, /*width=*/8);
        KVCacheStore store;
        HostCacheStoreIndex index;
        index[layout.block_type].emplace_back(HostCacheStoreEntry{
            0, "main", &cache, layout.enable_mla, layout.is_target});
        KVCacheStoreTestPeer::initialize_index(
            &store, config, std::move(index));
        const auto keys = KVCacheStoreTestPeer::build_keys(
            store, {make_block_info(21, layout.block_type)});
        writers[keys.front()] +=
            KVCacheStoreTestPeer::put_owners(store).front();
      }
      for (const auto& [key, count] : writers) {
        EXPECT_EQ(count, 1U) << key << ", cp_size=" << topology.cp_size
                             << ", is_target=" << layout.is_target;
      }
    }
  }
}

TEST(KVCacheStoreTest, WriterRoleControlsRemotePut) {
  const std::vector<BlockTransferInfo> block_info = {
      make_block_info(10, BlockType::KV, /*destination_block_id=*/0),
      make_block_info(11, BlockType::KV, /*destination_block_id=*/1)};
  for (const uint32_t rank : {0U, 5U}) {
    KVCache cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
    KVCacheStore store;
    HostCacheStoreIndex index;
    index[BlockType::KV].emplace_back(HostCacheStoreEntry{
        /*cache_handle=*/0, "main", &cache, /*enable_mla=*/true});
    auto config = make_store_config("target-model", rank, /*tp_size=*/8);
    config.kv_split_size = 2;
    config.kv_split_rank = rank % 2;
    config.kv_replica_rank = rank / 2;
    KVCacheStoreTestPeer::initialize_index(&store, config, std::move(index));
    KVCacheStoreTestPeer::mark_initialized(&store);
    EXPECT_EQ(store.batch_put(block_info), rank == 0 ? 0U : block_info.size());
  }
}

TEST(KVCacheStoreTest, MixedOwnershipCompletesBatchPut) {
  KVCache target_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCache linear_cache = make_linear_cache(/*host_blocks=*/2, /*width=*/6);
  KVCacheStore store;
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(HostCacheStoreEntry{/*cache_handle=*/0,
                                                        "main",
                                                        &target_cache,
                                                        /*enable_mla=*/true});
  index[BlockType::LINEAR].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0,
                          "main",
                          &linear_cache,
                          /*enable_mla=*/true});
  auto config = make_store_config("target-model", /*tp_rank=*/3, /*tp_size=*/8);
  config.kv_split_size = 2;
  config.kv_split_rank = 1;
  config.kv_replica_rank = 1;
  KVCacheStoreTestPeer::initialize_index(&store, config, std::move(index));
  KVCacheStoreTestPeer::mark_initialized(&store);
  EXPECT_EQ(KVCacheStoreTestPeer::put_owners(store),
            std::vector<uint8_t>({0, 1}));

  const std::vector<BlockTransferInfo> block_info = {
      make_block_info(10, BlockType::KV, /*destination_block_id=*/0),
      make_block_info(11, BlockType::KV, /*destination_block_id=*/1)};
  EXPECT_EQ(store.batch_put(block_info), block_info.size());
}

TEST(KVCacheStoreTest, SelectsOnlyExplicitRdmaDevices) {
  KVCacheStoreInitConfig config;
  config.protocol = "rdma";
  config.rdma_devices = "mlx5_0,mlx5_1";
  EXPECT_EQ(KVCacheStoreTestPeer::store_device_names(config),
            std::optional<std::string>("mlx5_0,mlx5_1"));

  config.rdma_devices.clear();
  ScopedEnvVar device_names("DEVICE_NAMES");
  ASSERT_TRUE(device_names.set("legacy_hca"));
  EXPECT_EQ(KVCacheStoreTestPeer::store_device_names(config), std::nullopt);
  EXPECT_EQ(config.protocol, "rdma");
}

TEST(KVCacheStoreTest, TcpIgnoresRdmaDevices) {
  KVCacheStoreInitConfig config;
  config.protocol = "tcp";
  config.rdma_devices = "mlx5_0";

  EXPECT_EQ(KVCacheStoreTestPeer::store_device_names(config), std::nullopt);
}

TEST(KVCacheStoreDeathTest, RejectsDuplicateKeyComponentsPerBlockType) {
  KVCache target_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCache draft_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/4);

  EXPECT_DEATH(
      {
        KVCacheStore store;
        HostCacheStoreIndex index;
        index[BlockType::KV].emplace_back(
            HostCacheStoreEntry{/*cache_handle=*/0, "main", &target_cache});
        index[BlockType::KV].emplace_back(
            HostCacheStoreEntry{/*cache_handle=*/1, "main", &draft_cache});
        KVCacheStoreTestPeer::initialize_index(
            &store, make_store_config(), std::move(index));
      },
      "Duplicate KVCacheStore key component");
}

TEST(KVCacheStoreTest, AggregatesPhysicalResultsPerLogicalBlock) {
  KVCache target_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCache draft_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/4);
  KVCacheStore store;
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0, "main", &target_cache});
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/1,
                          "spec_draft::mtp::draft-model",
                          &draft_cache,
                          /*enable_mla=*/false,
                          /*is_target=*/false});
  KVCacheStoreTestPeer::initialize_index(
      &store, make_store_config(), std::move(index));

  const std::vector<BlockTransferInfo> block_info = {
      make_block_info(9, BlockType::KV, /*destination_block_id=*/0),
      make_block_info(10, BlockType::KV, /*destination_block_id=*/1)};
  EXPECT_EQ(KVCacheStoreTestPeer::physical_request_count(store, block_info),
            4U);
  EXPECT_EQ(KVCacheStoreTestPeer::aggregate(
                store, block_info, std::vector<uint8_t>{1, 1, 1, 0}),
            std::vector<uint8_t>({1, 0}));
}

TEST(KVCacheStoreTest, DeduplicatesPhysicalKeysAndRespectsBlockTypeEntries) {
  KVCache target_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCache draft_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/4);
  KVCache linear_cache = make_linear_cache(/*host_blocks=*/2, /*width=*/6);
  KVCacheStore store;
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0, "main", &target_cache});
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/1,
                          "spec_draft::mtp::draft-model",
                          &draft_cache,
                          /*enable_mla=*/false,
                          /*is_target=*/false});
  index[BlockType::LINEAR].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0, "main", &linear_cache});
  KVCacheStoreTestPeer::initialize_index(
      &store, make_store_config(), std::move(index));

  const std::vector<BlockTransferInfo> duplicate_kv = {
      make_block_info(11, BlockType::KV, /*destination_block_id=*/0),
      make_block_info(11, BlockType::KV, /*destination_block_id=*/1)};
  EXPECT_EQ(KVCacheStoreTestPeer::physical_request_count(store, duplicate_kv),
            4U);
  EXPECT_EQ(KVCacheStoreTestPeer::unique_key_count(store, duplicate_kv), 2U);

  const std::vector<BlockTransferInfo> linear = {
      make_block_info(12, BlockType::LINEAR)};
  EXPECT_EQ(KVCacheStoreTestPeer::physical_request_count(store, linear), 1U);
}

TEST(KVCacheStoreTest, BuildsMultiBufferForRequestedHostBlock) {
  KVCache cache = make_attention_cache(/*host_blocks=*/2, /*width=*/3);
  KVCacheStore store;
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0, "main", &cache});
  KVCacheStoreTestPeer::initialize_index(
      &store, make_store_config(), std::move(index));

  const std::vector<BlockTransferInfo> block_info = {
      make_block_info(12, BlockType::KV, /*destination_block_id=*/1)};
  const std::optional<StoreBuffer> buffer =
      KVCacheStoreTestPeer::multi_buffer(store, block_info);
  ASSERT_TRUE(buffer.has_value());
  ASSERT_EQ(buffer->addresses.size(), 2U);
  ASSERT_EQ(buffer->sizes.size(), 2U);
  EXPECT_EQ(buffer->sizes[0], 6U * sizeof(float));
  EXPECT_EQ(buffer->sizes[1], 6U * sizeof(float));

  const BlockTypeTensorMap tensors =
      cache.get_block_type_tensors(BlockType::KV);
  auto tensor_it = tensors.begin();
  EXPECT_EQ(buffer->addresses[0], tensor_it->second[1].data_ptr());
  ++tensor_it;
  EXPECT_EQ(buffer->addresses[1], tensor_it->second[1].data_ptr());
}

TEST(KVCacheStoreTest, OnlySharedHostOwnerAdvertisesAndReadsReplicatedRows) {
  KVCache cache = make_attention_cache(2, 8);
  const std::vector<BlockTransferInfo> blocks{make_block_info(37)};
  for (const bool peer_fills_rows : {false, true}) {
    HostCacheStoreEntry entry{0, "main", &cache};
    if (peer_fills_rows) {
      entry.peer_restored_roles = {KVCacheTensorRole::KEY,
                                   KVCacheTensorRole::VALUE};
    }
    KVCacheStore store;
    HostCacheStoreIndex index;
    index[BlockType::KV].push_back(std::move(entry));
    KVCacheStoreTestPeer::initialize_index(
        &store, make_store_config(), std::move(index));
    KVCacheStoreTestPeer::mark_initialized(&store);
    proto::StoreKeyLayout layout;
    store.get_store_key_layout(&layout);
    EXPECT_EQ(layout.entries_size(), peer_fills_rows ? 0 : 1);
    // No backend is attached. Only the non-owner can acknowledge without a
    // read.
    EXPECT_EQ(store.batch_get(blocks), peer_fills_rows ? 1u : 0u);
  }
}

TEST(KVCacheStoreTest, FailsDuplicateGetKeysWithoutStoreAccess) {
  KVCache cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCacheStore store;
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0, "main", &cache});
  KVCacheStoreTestPeer::initialize_index(
      &store, make_store_config(), std::move(index));
  KVCacheStoreTestPeer::mark_initialized(&store);
  std::vector<BlockTransferInfo> block_info = {
      make_block_info(13, BlockType::KV, /*destination_block_id=*/0),
      make_block_info(13, BlockType::KV, /*destination_block_id=*/1)};
  Slice<BlockTransferInfo> slice(block_info);

  EXPECT_TRUE(store.batch_get_with_status(slice).hasError());
}

TEST(MooncakeStoreBackendTest, ReportsEachGetByItsOwnExpectedByteCount) {
  const int missing = static_cast<int>(mooncake::ErrorCode::OBJECT_NOT_FOUND);
  const auto partial =
      MooncakeStoreBackendTestPeer::get_statuses({32, 64}, {32, missing});
  ASSERT_TRUE(partial.hasValue());
  EXPECT_EQ(*partial, (std::vector<uint8_t>{1, 0}));
  EXPECT_TRUE(MooncakeStoreBackendTestPeer::get_statuses({32, 64}, {32, 63})
                  .hasError());
  EXPECT_TRUE(
      MooncakeStoreBackendTestPeer::get_statuses({32}, {-1}).hasError());
  EXPECT_TRUE(
      MooncakeStoreBackendTestPeer::get_statuses({32}, {32, 32}).hasError());
}

TEST(MooncakeStoreBackendTest, TreatsObjectAlreadyExistsAsPutSuccess) {
  EXPECT_TRUE(MooncakeStoreBackendTestPeer::put_succeeded(/*result=*/0));
  EXPECT_TRUE(MooncakeStoreBackendTestPeer::put_succeeded(
      static_cast<int>(mooncake::ErrorCode::OBJECT_ALREADY_EXISTS)));
  EXPECT_FALSE(MooncakeStoreBackendTestPeer::put_succeeded(/*result=*/-1));
}

TEST(MooncakeStoreBackendTest, ValidatesRegistrationRangesBeforeSetup) {
  const auto valid_ranges =
      unique_host_ranges({{reinterpret_cast<void*>(0x1000), 64},
                          {reinterpret_cast<void*>(0x1000), 64},
                          {reinterpret_cast<void*>(0x2000), 32}});
  ASSERT_TRUE(valid_ranges.has_value());
  ASSERT_EQ(valid_ranges->size(), 2U);
  EXPECT_EQ((*valid_ranges)[0].address, reinterpret_cast<void*>(0x1000));
  EXPECT_EQ((*valid_ranges)[1].address, reinterpret_cast<void*>(0x2000));

  EXPECT_FALSE(unique_host_ranges({{reinterpret_cast<void*>(0x1000), 64},
                                   {reinterpret_cast<void*>(0x1000), 32}})
                   .has_value());
  EXPECT_FALSE(unique_host_ranges({{reinterpret_cast<void*>(0x1000), 64},
                                   {reinterpret_cast<void*>(0x1020), 64}})
                   .has_value());
  EXPECT_FALSE(
      unique_host_ranges({{reinterpret_cast<void*>(UINTPTR_MAX - 7), 8}})
          .has_value());
}

}  // namespace
}  // namespace xllm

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

#include "core/kv_cache/transfer/pd_cache_transfer.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "core/common/types.h"
#include "core/framework/model/model_args.h"
#include "core/framework/request/sequence_kv_state.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/layout/cache_table_layout.h"

namespace xllm {
namespace {

void submit_completed_push(PDCacheTransfer& transfer,
                           const PDCacheTransfer::Chunk& chunk) {
  std::promise<void> done;
  transfer.submit_push(chunk, done.get_future().share());
  done.set_value();
}

TEST(PDCacheTransferTest,
     CancelledReceiveRetainsEveryTypedPartitionUntilLastUser) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  const size_t initial_free = manager.num_free_blocks();
  KVCacheState state;
  const CachePartitionId history{"model", 10};
  const CachePartitionId recurrent{"model", 20};
  state.bind_partition(history, CacheRetention::HISTORY, BlockType::KV);
  state.bind_partition(recurrent, CacheRetention::RECURRENT, BlockType::LINEAR);
  state.add_blocks(history, manager.allocate(/*num_blocks=*/1));
  std::vector<Block> sparse_state;
  sparse_state.reserve(2);
  sparse_state.emplace_back();
  auto live = manager.allocate(/*num_blocks=*/1);
  ASSERT_EQ(live.size(), 1u);
  sparse_state.emplace_back(std::move(live.front()));
  state.add_blocks(recurrent, sparse_state);
  sparse_state.clear();

  state.start_pd_receive(/*target_tokens=*/4);
  auto operation = state.pd_transfer();
  ASSERT_TRUE(operation->prepare_pull(
      {{.group_id = cache_group_id(BlockType::KV), .remote_ids = {11}},
       {.group_id = cache_group_id(BlockType::LINEAR), .remote_ids = {22}}}));
  auto physical_write = operation;
  ASSERT_TRUE(operation->retire());
  state.reset();
  EXPECT_FALSE(operation->retire());
  operation.reset();
  EXPECT_EQ(manager.num_free_blocks(), initial_free - 2);
  EXPECT_EQ(manager.allocate(initial_free).size(), 0u);

  physical_write.reset();
  EXPECT_EQ(manager.num_free_blocks(), initial_free);
}

TEST(PDCacheTransferTest, PullRejectsUnknownGroupsAndIncompleteDestinations) {
  PDCacheTransfer operation(
      /*target_tokens=*/4, Slice<PDCacheTransfer::Partition>(), nullptr);
  EXPECT_FALSE(operation.prepare_pull({{.group_id = -1}}));
  EXPECT_FALSE(operation.prepare_pull(
      {{.group_id = cache_group_id(BlockType::KV), .remote_ids = {7}}}));
  EXPECT_TRUE(operation.info().mappings.empty());
}

TEST(PDCacheTransferTest, PullUsesCapturedDestinationsAfterStateReset) {
  BlockManager::Options options;
  options.num_blocks(12).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  KVCacheState state;
  state.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/2));
  std::vector<Block> swa(2);
  auto live_swa = manager.allocate(/*num_blocks=*/2);
  swa.insert(swa.end(), live_swa.begin(), live_swa.end());
  state.add_blocks(BlockType::SWA, std::move(swa));
  state.add_blocks(BlockType::LINEAR, manager.allocate(/*num_blocks=*/1));
  state.add_blocks(BlockType::EMBEDDING, manager.allocate(/*num_blocks=*/1));
  const std::vector<PDCacheTransfer::Partition> groups = {
      {legacy_cache_partition_id(BlockType::KV),
       BlockType::KV,
       state.blocks(BlockType::KV)},
      {legacy_cache_partition_id(BlockType::SWA),
       BlockType::SWA,
       state.blocks(BlockType::SWA)},
      {legacy_cache_partition_id(BlockType::LINEAR),
       BlockType::LINEAR,
       state.blocks(BlockType::LINEAR)},
      {legacy_cache_partition_id(BlockType::EMBEDDING),
       BlockType::EMBEDDING,
       state.blocks(BlockType::EMBEDDING)}};
  const std::vector<uint64_t> kv_ids = {
      static_cast<uint64_t>(state.blocks(BlockType::KV)[0].id()),
      static_cast<uint64_t>(state.blocks(BlockType::KV)[1].id())};
  const std::vector<uint64_t> swa_ids = {
      static_cast<uint64_t>(live_swa[0].id()),
      static_cast<uint64_t>(live_swa[1].id())};
  const uint64_t linear_id = static_cast<uint64_t>(state.get_linear_block_id());
  const uint64_t embedding_id =
      static_cast<uint64_t>(state.get_embedding_block_id());
  PDCacheTransfer operation(
      /*target_tokens=*/8, groups, state.retain_blocks());
  state.reset();
  EXPECT_FALSE(operation.prepare_pull(
      {{.group_id = cache_group_id(BlockType::KV), .remote_ids = {100, 101}},
       {.group_id = -1}}));
  EXPECT_TRUE(operation.info().mappings.empty());
  ASSERT_TRUE(operation.prepare_pull(
      {{.group_id = cache_group_id(BlockType::KV), .remote_ids = {100, 101}},
       {.group_id = cache_group_id(BlockType::SWA), .remote_ids = {200, 201}},
       {.group_id = cache_group_id(BlockType::LINEAR), .remote_ids = {300}},
       {.group_id = cache_group_id(BlockType::EMBEDDING),
        .remote_ids = {400}}}));
  ASSERT_EQ(operation.info().mappings.size(), 4u);
  EXPECT_EQ(operation.info().mappings[0].local_ids, kv_ids);
  EXPECT_EQ(operation.info().mappings[1].local_ids, swa_ids);
  EXPECT_EQ(operation.info().mappings[2].local_ids,
            std::vector<uint64_t>{linear_id});
  EXPECT_EQ(operation.info().mappings[3].local_ids,
            std::vector<uint64_t>{embedding_id});
}

TEST(PDCacheTransferTest, RejectsIncompleteOrAmbiguousTablesBeforeAnyWrite) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  KVCacheState state;
  const CachePartitionId c4{"model", 31};
  const CachePartitionId c128{"model", 7};
  state.bind_partition(c4, CacheRetention::HISTORY, BlockType::C4);
  state.bind_partition(c128, CacheRetention::HISTORY, BlockType::C128);
  state.add_blocks(c4, manager.allocate(1));
  state.add_blocks(c128, manager.allocate(1));
  state.start_pd_receive(4);
  const KVTransferMapping first{.group_id = cache_group_id(BlockType::C4),
                                .remote_ids = {100}};
  const KVTransferMapping second{.group_id = cache_group_id(BlockType::C128),
                                 .remote_ids = {200}};
  const std::vector<std::vector<KVTransferMapping>> invalid = {
      {},
      {first},
      {first, first},
      {first, second, {.group_id = 31}},
      {first, {.group_id = cache_group_id(BlockType::C128)}}};
  for (const auto& mappings : invalid) {
    EXPECT_FALSE(state.pd_transfer()->prepare_pull(mappings));
    EXPECT_TRUE(state.pd_transfer()->info().mappings.empty());
    TransferKVInfo info;
    info.mappings = mappings;
    PDCacheTransfer send(std::move(info));
    const auto chunk =
        send.build_push(state.pd_partitions(), 4, 1, state.retain_blocks());
    EXPECT_TRUE(chunk.info.mappings.empty());
    EXPECT_TRUE(chunk.next_block_indices.empty());
    EXPECT_FALSE(chunk.lease);
    EXPECT_FALSE(send.wait_for_push());
  }
  ASSERT_TRUE(state.pd_transfer()->prepare_pull({second, first}));
  const auto& pull = state.pd_transfer()->info().mappings;
  EXPECT_EQ(pull[0].local_ids.front(), state.blocks(c128).front().id());
  EXPECT_EQ(pull[1].local_ids.front(), state.blocks(c4).front().id());
}

TEST(PDCacheTransferTest, FailedPushDrainsPriorReceiptsBeforeHandoff) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  KVCacheState state;
  state.add_blocks(BlockType::KV, manager.allocate(3));
  TransferKVInfo info;
  info.mappings = {
      {.group_id = cache_group_id(BlockType::KV), .remote_ids = {200, 201}}};
  state.start_pd_send(std::move(info));
  const auto operation = state.pd_transfer();
  std::promise<void> first;
  std::promise<void> last;
  operation->submit_push(state.prepare_pd_push(4, 1),
                         first.get_future().share());
  operation->submit_push(state.prepare_pd_push(8, 1),
                         last.get_future().share());
  EXPECT_TRUE(state.prepare_pd_push(12, 1).info.mappings.empty());
  auto result = std::async(std::launch::async,
                           [operation] { return operation->wait_for_push(); });
  first.set_value();
  EXPECT_EQ(result.wait_for(std::chrono::milliseconds(20)),
            std::future_status::timeout);
  last.set_value();
  EXPECT_FALSE(result.get());
}

TEST(PDCacheTransferTest, PushResendsPartialTailAndAdvancesOnlyStableBlocks) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  std::vector<Block> blocks = manager.allocate(/*num_blocks=*/3);
  const std::vector<PDCacheTransfer::Partition> groups = {
      {legacy_cache_partition_id(BlockType::KV), BlockType::KV, blocks}};
  TransferKVInfo info;
  info.request_id = "chunked-tail";
  info.mappings = {{.group_id = cache_group_id(BlockType::KV),
                    .remote_ids = {100, 101, 102}}};
  PDCacheTransfer operation(std::move(info));
  const auto prepare = [&](uint32_t seq_len) {
    return operation.build_push(groups,
                                seq_len,
                                /*kv_split_size=*/1,
                                std::make_shared<KVCacheBlockLease>(blocks));
  };
  auto first = prepare(6);
  ASSERT_EQ(first.info.mappings.size(), 1u);
  EXPECT_EQ(first.info.mappings.front().local_ids,
            (std::vector<uint64_t>{static_cast<uint64_t>(blocks[0].id()),
                                   static_cast<uint64_t>(blocks[1].id())}));
  EXPECT_EQ(first.info.mappings.front().remote_ids,
            (std::vector<uint64_t>{100, 101}));
  EXPECT_EQ(prepare(/*seq_len=*/4).info.mappings.front().remote_ids,
            std::vector<uint64_t>{100});
  submit_completed_push(operation, first);
  auto tail = prepare(7);
  ASSERT_EQ(tail.info.mappings.size(), 1u);
  EXPECT_EQ(tail.info.mappings.front().local_ids,
            std::vector<uint64_t>{static_cast<uint64_t>(blocks[1].id())});
  EXPECT_EQ(tail.info.mappings.front().remote_ids, std::vector<uint64_t>{101});
  auto last = prepare(12);
  ASSERT_EQ(last.info.mappings.size(), 1u);
  EXPECT_EQ(last.info.mappings.front().remote_ids,
            (std::vector<uint64_t>{101, 102}));
  submit_completed_push(operation, last);
  auto prior = prepare(8);
  ASSERT_EQ(prior.info.mappings.size(), 1u);
  EXPECT_TRUE(prior.info.mappings.front().local_ids.empty());
}

TEST(PDCacheTransferTest, PushStartsAfterRemotePrefixAcrossKvSplitRanks) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  const std::vector<Block> blocks = manager.allocate(/*num_blocks=*/4);
  const std::vector<PDCacheTransfer::Partition> groups = {
      {legacy_cache_partition_id(BlockType::KV), BlockType::KV, blocks}};
  for (const bool rank_local : {false, true}) {
    SCOPED_TRACE(rank_local);
    TransferKVInfo info;
    info.rank_local_mapping = rank_local;
    info.mappings = {
        {.group_id = cache_group_id(BlockType::KV),
         .remote_ids =
             rank_local ? std::vector<uint64_t>{100, 101, 102}
                        : std::vector<uint64_t>{100, 101, 102, 103, 104, 105},
         .remote_shared_num = 1}};
    PDCacheTransfer operation(std::move(info));
    auto chunk =
        operation.build_push(groups,
                             /*seq_len=*/12,
                             /*kv_split_size=*/2,
                             std::make_shared<KVCacheBlockLease>(blocks));
    ASSERT_EQ(chunk.info.mappings.size(), 1u);
    EXPECT_EQ(chunk.info.mappings.front().local_ids,
              (std::vector<uint64_t>{static_cast<uint64_t>(blocks[1].id()),
                                     static_cast<uint64_t>(blocks[2].id())}));
    EXPECT_EQ(chunk.info.mappings.front().remote_ids,
              rank_local ? std::vector<uint64_t>({100, 101})
                         : std::vector<uint64_t>({100, 101, 102, 103}));
  }
}

TEST(PDCacheTransferTest, PushPreservesGroupedTablesAndSequenceScopedSlots) {
  BlockManager::Options options;
  options.num_blocks(16).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  std::vector<Block> swa(1);
  auto live_swa = manager.allocate(/*num_blocks=*/2);
  swa.insert(swa.end(), live_swa.begin(), live_swa.end());
  const std::vector<Block> c4 = manager.allocate(/*num_blocks=*/3);
  const std::vector<Block> c128 = manager.allocate(/*num_blocks=*/3);
  std::vector<Block> linear(1);
  auto live_linear = manager.allocate(/*num_blocks=*/1);
  linear.emplace_back(std::move(live_linear.front()));
  const std::vector<Block> embedding = manager.allocate(/*num_blocks=*/1);
  const std::vector<PDCacheTransfer::Partition> groups = {
      {legacy_cache_partition_id(BlockType::SWA), BlockType::SWA, swa},
      {legacy_cache_partition_id(BlockType::C4), BlockType::C4, c4},
      {legacy_cache_partition_id(BlockType::C128), BlockType::C128, c128},
      {legacy_cache_partition_id(BlockType::LINEAR), BlockType::LINEAR, linear},
      {legacy_cache_partition_id(BlockType::EMBEDDING),
       BlockType::EMBEDDING,
       embedding}};
  TransferKVInfo info;
  info.mappings = {
      {.group_id = cache_group_id(BlockType::SWA),
       .remote_ids = {std::numeric_limits<uint64_t>::max(), 101, 102}},
      {.group_id = cache_group_id(BlockType::C4),
       .remote_ids = {200, 201, 202},
       .remote_shared_num = 1},
      {.group_id = cache_group_id(BlockType::C128),
       .remote_ids = {300, 301, 302}},
      {.group_id = cache_group_id(BlockType::LINEAR), .remote_ids = {400}},
      {.group_id = cache_group_id(BlockType::EMBEDDING), .remote_ids = {500}}};
  PDCacheTransfer operation(std::move(info));
  auto chunk = operation.build_push(
      groups, /*seq_len=*/12, /*kv_split_size=*/1, nullptr);
  ASSERT_EQ(chunk.info.mappings.size(), 5u);
  EXPECT_EQ(chunk.info.mappings[0].remote_ids,
            (std::vector<uint64_t>{101, 102}));
  EXPECT_EQ(chunk.info.mappings[1].remote_ids,
            (std::vector<uint64_t>{201, 202}));
  EXPECT_EQ(chunk.info.mappings[2].remote_ids,
            (std::vector<uint64_t>{300, 301, 302}));
  EXPECT_EQ(chunk.info.mappings[3].local_ids,
            std::vector<uint64_t>{static_cast<uint64_t>(linear.back().id())});
  EXPECT_EQ(chunk.info.mappings[4].local_ids,
            std::vector<uint64_t>{static_cast<uint64_t>(embedding[0].id())});
}

TEST(PDCacheTransferTest, SourceHistoriesAdvanceAtIndependentTokenStrides) {
  ModelArgs args;
  args.model_type("deepseek_v41")
      .n_layers(4)
      .compress_ratios({2, 2, 1, 1})
      .kv_source_layer_ids({0, 2});
  const auto tables = std::make_shared<CacheTableLayout>(args);
  ASSERT_EQ(tables->slots().size(), 3u);
  const auto& window = tables->slots().front().partition_id;
  const auto& c1 = tables->slots()[tables->history_slot(1)].partition_id;
  const auto& c2 = tables->slots()[tables->history_slot(2)].partition_id;
  BlockManager::Options options;
  options.num_blocks(12).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl uncompressed(options);
  options.block_size(8);
  BlockManagerImpl compressed(options);
  KVCacheState state;
  state.bind_cache_tables(tables);
  state.add_blocks(window, uncompressed.allocate(3));
  state.add_blocks(c1, uncompressed.allocate(3));
  TransferKVInfo info;
  info.mappings = {
      {.group_id = cache_group_id(BlockType::C2), .remote_ids = {300, 301}},
      {.group_id = cache_group_id(BlockType::SWA),
       .remote_ids = {std::numeric_limits<uint64_t>::max(), 101, 102}},
      {.group_id = cache_group_id(BlockType::C1),
       .remote_ids = {200, 201, 202}}};

  // Even if the peer omits the same required source, the layout still owns it.
  auto missing = info;
  missing.mappings.erase(missing.mappings.begin());
  PDCacheTransfer incomplete(std::move(missing));
  EXPECT_TRUE(incomplete.build_push(state.pd_partitions(), 6, 1, nullptr)
                  .info.mappings.empty());
  EXPECT_TRUE(incomplete.push_failed());

  state.add_blocks(c2, compressed.allocate(2));
  state.start_pd_send(std::move(info));
  const auto& send = state.pd_transfer();
  const auto first = state.prepare_pd_push(6, 1);
  ASSERT_EQ(first.info.mappings.size(), 3u);
  EXPECT_EQ(first.info.mappings[0].remote_ids, std::vector<uint64_t>{300});
  EXPECT_EQ(first.info.mappings[1].remote_ids, std::vector<uint64_t>{101});
  EXPECT_EQ(first.info.mappings[2].remote_ids,
            (std::vector<uint64_t>{200, 201}));
  EXPECT_FALSE(first.next_block_indices.contains(c2));
  EXPECT_EQ(first.next_block_indices.at(c1), 1u);
  submit_completed_push(*send, first);
  const auto last = state.prepare_pd_push(11, 1);
  ASSERT_EQ(last.info.mappings.size(), 3u);
  EXPECT_EQ(last.info.mappings[0].remote_ids,
            (std::vector<uint64_t>{300, 301}));
  EXPECT_EQ(last.info.mappings[1].remote_ids,
            (std::vector<uint64_t>{101, 102}));
  EXPECT_EQ(last.info.mappings[2].remote_ids,
            (std::vector<uint64_t>{201, 202}));
  EXPECT_EQ(last.next_block_indices.at(c2), 1u);
  EXPECT_EQ(last.next_block_indices.at(c1), 2u);
  EXPECT_FALSE(send->wait_for_push(/*prompt_tokens=*/11));
  submit_completed_push(*send, last);
  EXPECT_TRUE(send->wait_for_push(/*prompt_tokens=*/11));
}

TEST(PDCacheTransferTest, SourceRestoreRequiresCompleteHistoryAndWindowSuffix) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  options.block_size(8);
  BlockManagerImpl compressed(options);
  KVCacheState state;
  std::vector<Block> window(1);
  const auto live = manager.allocate(2);
  window.insert(window.end(), live.begin(), live.end());
  state.add_blocks(BlockType::SWA, window);
  state.add_blocks(BlockType::C2, compressed.allocate(2));
  state.start_pd_receive(/*target_tokens=*/11);
  const auto& receive = state.pd_transfer();
  const KVTransferMapping swa{.group_id = cache_group_id(BlockType::SWA),
                              .remote_ids = {100, 101, 102}};
  const KVTransferMapping c2{.group_id = cache_group_id(BlockType::C2),
                             .remote_ids = {200, 201}};
  auto truncated = swa;
  truncated.remote_ids = {102};
  EXPECT_FALSE(receive->prepare_pull({truncated, c2}));
  truncated = c2;
  truncated.remote_ids.pop_back();
  EXPECT_FALSE(receive->prepare_pull({swa, truncated}));
  EXPECT_TRUE(receive->info().mappings.empty());
  ASSERT_TRUE(receive->prepare_pull({c2, swa}));
  const auto& pull = receive->info().mappings;
  ASSERT_EQ(pull.size(), 2u);
  EXPECT_EQ(pull[0].remote_ids, c2.remote_ids);
  EXPECT_EQ(pull[1].remote_ids, (std::vector<uint64_t>{101, 102}));
  EXPECT_EQ(pull[1].local_ids,
            (std::vector<uint64_t>{static_cast<uint64_t>(live[0].id()),
                                   static_cast<uint64_t>(live[1].id())}));

  // P cannot fill a D window position that has already expired locally.
  TransferKVInfo destination;
  destination.mappings = {swa, c2};
  PDCacheTransfer send(std::move(destination));
  EXPECT_TRUE(send.build_push(state.pd_partitions(), 11, 1, nullptr)
                  .info.mappings.empty());
  EXPECT_TRUE(send.push_failed());
}

TEST(PDCacheTransferTest, PushSessionDoesNotRetainCompletedChunkResources) {
  BlockManager::Options options;
  options.num_blocks(4).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  const size_t initial_free = manager.num_free_blocks();
  std::vector<Block> blocks = manager.allocate(/*num_blocks=*/1);
  const std::vector<PDCacheTransfer::Partition> groups = {
      {legacy_cache_partition_id(BlockType::KV), BlockType::KV, blocks}};
  TransferKVInfo info;
  info.mappings = {
      {.group_id = cache_group_id(BlockType::KV), .remote_ids = {100}}};
  PDCacheTransfer operation(std::move(info));
  auto chunk =
      operation.build_push(groups,
                           /*seq_len=*/4,
                           /*kv_split_size=*/1,
                           std::make_shared<KVCacheBlockLease>(blocks));
  std::weak_ptr<KVCacheBlockLease> lease = chunk.lease;
  blocks.clear();
  EXPECT_EQ(manager.num_free_blocks(), initial_free - 1);
  EXPECT_FALSE(lease.expired());
  chunk = PDCacheTransfer::Chunk();
  EXPECT_TRUE(lease.expired());
  EXPECT_EQ(manager.num_free_blocks(), initial_free);
}

TEST(PDCacheTransferTest, RetiredPushDoesNotAdvanceOrProduceAnotherChunk) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  const std::vector<Block> blocks = manager.allocate(/*num_blocks=*/2);
  const std::vector<PDCacheTransfer::Partition> groups = {
      {legacy_cache_partition_id(BlockType::KV), BlockType::KV, blocks}};
  TransferKVInfo info;
  info.mappings = {{.group_id = cache_group_id(/*type=*/BlockType::KV),
                    .remote_ids = {100, 101}}};
  PDCacheTransfer operation(std::move(info));
  submit_completed_push(
      operation,
      operation.build_push(
          groups, /*seq_len=*/4, /*kv_split_size=*/1, /*lease=*/nullptr));

  ASSERT_TRUE(operation.retire());
  auto chunk = operation.build_push(
      groups, /*seq_len=*/8, /*kv_split_size=*/1, /*lease=*/nullptr);
  EXPECT_TRUE(chunk.info.mappings.empty());
  EXPECT_EQ(chunk.lease, nullptr);
}

}  // namespace
}  // namespace xllm

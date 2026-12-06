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

#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "core/common/types.h"
#include "core/framework/request/sequence_kv_state.h"
#include "core/kv_cache/block/block_manager_impl.h"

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
  state.bind_partition(history, CacheRetention::HISTORY);
  state.bind_partition(recurrent, CacheRetention::RECURRENT);
  state.add_blocks(history, manager.allocate(/*num_blocks=*/1));
  std::vector<Block> sparse_state;
  sparse_state.reserve(2);
  sparse_state.emplace_back();
  auto live = manager.allocate(/*num_blocks=*/1);
  ASSERT_EQ(live.size(), 1u);
  sparse_state.emplace_back(std::move(live.front()));
  state.add_blocks(recurrent, sparse_state);
  sparse_state.clear();

  auto operation = std::make_shared<PDCacheTransfer>(
      /*target_tokens=*/4,
      Slice<PDCacheTransfer::BlockGroup>(),
      state.retain_blocks());
  auto physical_write = operation;
  operation->cancel();
  state.reset();
  EXPECT_FALSE(operation->complete());
  operation.reset();
  EXPECT_EQ(manager.num_free_blocks(), initial_free - 2);
  EXPECT_EQ(manager.allocate(initial_free).size(), 0u);

  physical_write.reset();
  EXPECT_EQ(manager.num_free_blocks(), initial_free);
}

TEST(PDCacheTransferTest,
     CompletionRetainsDestinationUntilEveryTransferUserRetires) {
  BlockManager::Options options;
  options.num_blocks(4).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  const size_t initial_free = manager.num_free_blocks();
  KVCacheState state;
  state.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/1));
  auto operation = std::make_shared<PDCacheTransfer>(
      /*target_tokens=*/4,
      Slice<PDCacheTransfer::BlockGroup>(),
      state.retain_blocks());
  auto physical_write = operation;
  state.reset();
  EXPECT_TRUE(operation->complete());
  EXPECT_FALSE(operation->complete());
  operation.reset();
  EXPECT_EQ(manager.num_free_blocks(), initial_free - 1);
  physical_write.reset();
  EXPECT_EQ(manager.num_free_blocks(), initial_free);
}

TEST(PDCacheTransferTest, PullRejectsUnknownGroupsAndIncompleteDestinations) {
  PDCacheTransfer operation(
      /*target_tokens=*/4, Slice<PDCacheTransfer::BlockGroup>(), nullptr);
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
  const std::vector<PDCacheTransfer::BlockGroup> groups = {
      {BlockType::KV, state.blocks(BlockType::KV)},
      {BlockType::SWA, state.blocks(BlockType::SWA)},
      {BlockType::LINEAR, state.blocks(BlockType::LINEAR)},
      {BlockType::EMBEDDING, state.blocks(BlockType::EMBEDDING)}};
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

TEST(PDCacheTransferTest, PushResendsPartialTailAndAdvancesOnlyStableBlocks) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  std::vector<Block> blocks = manager.allocate(/*num_blocks=*/3);
  const std::vector<PDCacheTransfer::BlockGroup> groups = {
      {BlockType::KV, blocks}};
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
  EXPECT_EQ(operation.next_block_idx(BlockType::KV), 0u);
  submit_completed_push(operation, first);
  EXPECT_EQ(operation.next_block_idx(BlockType::KV), 1u);
  auto tail = prepare(7);
  ASSERT_EQ(tail.info.mappings.size(), 1u);
  EXPECT_EQ(tail.info.mappings.front().local_ids,
            std::vector<uint64_t>{static_cast<uint64_t>(blocks[1].id())});
  EXPECT_EQ(tail.info.mappings.front().remote_ids, std::vector<uint64_t>{101});
  EXPECT_EQ(operation.next_block_idx(BlockType::KV), 1u);
  auto last = prepare(12);
  ASSERT_EQ(last.info.mappings.size(), 1u);
  EXPECT_EQ(last.info.mappings.front().remote_ids,
            (std::vector<uint64_t>{101, 102}));
  EXPECT_EQ(operation.next_block_idx(BlockType::KV), 1u);
  submit_completed_push(operation, last);
  EXPECT_EQ(operation.next_block_idx(BlockType::KV), 3u);
  auto prior = prepare(8);
  ASSERT_EQ(prior.info.mappings.size(), 1u);
  EXPECT_TRUE(prior.info.mappings.front().local_ids.empty());
  EXPECT_EQ(operation.next_block_idx(BlockType::KV), 3u);
}

TEST(PDCacheTransferTest, PushStartsAfterRemotePrefixAcrossKvSplitRanks) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  const std::vector<Block> blocks = manager.allocate(/*num_blocks=*/4);
  const std::vector<PDCacheTransfer::BlockGroup> groups = {
      {BlockType::KV, blocks}};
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
    EXPECT_EQ(operation.next_block_idx(BlockType::KV), 1u);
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
    submit_completed_push(operation, chunk);
    EXPECT_EQ(operation.next_block_idx(BlockType::KV), 3u);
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
  const std::vector<PDCacheTransfer::BlockGroup> groups = {
      {BlockType::SWA, swa},
      {BlockType::C4, c4},
      {BlockType::C128, c128},
      {BlockType::LINEAR, linear},
      {BlockType::EMBEDDING, embedding}};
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
  submit_completed_push(operation, chunk);
  EXPECT_EQ(operation.next_block_idx(BlockType::SWA), 3u);
  EXPECT_EQ(operation.next_block_idx(BlockType::C4), 3u);
  EXPECT_EQ(operation.next_block_idx(BlockType::C128), 3u);
}

TEST(PDCacheTransferTest, PushSessionDoesNotRetainCompletedChunkResources) {
  BlockManager::Options options;
  options.num_blocks(4).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  const size_t initial_free = manager.num_free_blocks();
  std::vector<Block> blocks = manager.allocate(/*num_blocks=*/1);
  const std::vector<PDCacheTransfer::BlockGroup> groups = {
      {BlockType::KV, blocks}};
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
  EXPECT_TRUE(operation.pending());
}

TEST(PDCacheTransferTest, RetiredPushDoesNotAdvanceOrProduceAnotherChunk) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  const std::vector<Block> blocks = manager.allocate(/*num_blocks=*/2);
  const std::vector<PDCacheTransfer::BlockGroup> groups = {
      {BlockType::KV, blocks}};
  for (const bool cancelled : {false, true}) {
    SCOPED_TRACE(cancelled);
    TransferKVInfo info;
    info.mappings = {
        {.group_id = cache_group_id(BlockType::KV), .remote_ids = {100, 101}}};
    PDCacheTransfer operation(std::move(info));
    submit_completed_push(
        operation,
        operation.build_push(
            groups, /*seq_len=*/4, /*kv_split_size=*/1, nullptr));
    ASSERT_EQ(operation.next_block_idx(BlockType::KV), 1u);
    if (cancelled) {
      operation.cancel();
    } else {
      EXPECT_TRUE(operation.complete());
    }
    EXPECT_FALSE(operation.complete());
    auto chunk = operation.build_push(
        groups, /*seq_len=*/8, /*kv_split_size=*/1, nullptr);
    EXPECT_TRUE(chunk.info.mappings.empty());
    EXPECT_EQ(chunk.lease, nullptr);
    EXPECT_EQ(operation.next_block_idx(BlockType::KV), 1u);
  }
}

}  // namespace
}  // namespace xllm

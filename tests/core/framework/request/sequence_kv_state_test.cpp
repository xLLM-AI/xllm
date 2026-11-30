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

#include "framework/request/sequence_kv_state.h"

#include <gtest/gtest.h>

namespace xllm {

TEST(KVCacheStateTest, KvProgressDoesNotChangeLinearBlocks) {
  KVCacheState state;
  state.add_blocks(BlockType::LINEAR, {Block(1, nullptr)});
  state.set_kv_cache_tokens_num(4);
  state.add_blocks(BlockType::LINEAR, {Block(2, nullptr)});
  state.set_kv_cache_tokens_num(8);
  ASSERT_EQ(state.num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(state.blocks(BlockType::LINEAR)[0].id(), 1);
  (*state.mutable_blocks(BlockType::LINEAR))[0] = Block();
  EXPECT_FALSE(state.blocks(BlockType::LINEAR)[0].is_valid());
  EXPECT_EQ(state.get_linear_block_id(), 2);
}

TEST(KVCacheStateTest, LinearBlocksPreserveUnallocatedLogicalIntervals) {
  KVCacheState state;
  state.add_blocks(BlockType::LINEAR,
                   {Block(1, nullptr), Block(), Block(), Block(2, nullptr)});
  const Slice<Block> blocks = state.blocks(BlockType::LINEAR);
  ASSERT_EQ(blocks.size(), 4u);
  EXPECT_EQ(blocks[0].id(), 1);
  EXPECT_FALSE(blocks[1].is_valid());
  EXPECT_FALSE(blocks[2].is_valid());
  EXPECT_EQ(state.get_linear_block_id(), 2);
}

TEST(KVCacheStateTest, TransferCursorTracksAndResets) {
  KVCacheState state;
  EXPECT_EQ(state.next_transfer_block_idx(), 0u);

  state.advance_transfer_block_idx(2);
  EXPECT_EQ(state.next_transfer_block_idx(), 2u);

  state.advance_transfer_block_idx(5);
  EXPECT_EQ(state.next_transfer_block_idx(), 5u);

  state.advance_transfer_block_idx(3);
  EXPECT_EQ(state.next_transfer_block_idx(), 5u);

  state.reset();
  EXPECT_EQ(state.next_transfer_block_idx(), 0u);
}

TEST(KVCacheStateTest, PrefixMatchStateIsIndependentAndMovable) {
  KVCacheState state;
  EXPECT_FALSE(state.prefix_cache_matched());
  state.set_prefix_cache_matched();
  EXPECT_TRUE(state.prefix_cache_matched());

  Block block(/*id=*/7, /*allocator=*/nullptr);
  state.add_blocks(BlockType::KV, {block});
  std::vector<Block> moved = state.take_blocks(BlockType::KV);
  ASSERT_EQ(moved.size(), 1u);
  EXPECT_FALSE(state.has_any_blocks());
  EXPECT_TRUE(state.prefix_cache_matched());

  state.reset();
  EXPECT_FALSE(state.prefix_cache_matched());
}

// Finding 2 regression: has_any_blocks() must report true for ANY
// cache-bearing type (KV / SWA / C4 / C128) and IGNORE EMBEDDING. The pool's
// "started_empty" rollback decision relies on this so that a DSV4 sequence
// (which holds SWA/C4/C128 but no KV) is not treated as fresh on a failed grow.
TEST(KVCacheStateTest, HasAnyBlocksIgnoresSingle) {
  auto make_block = [](int32_t id) {
    return std::vector<Block>{Block(id, /*manager=*/nullptr)};
  };

  // Empty state.
  {
    KVCacheState state;
    EXPECT_FALSE(state.has_any_blocks());
  }

  for (const BlockType type : {BlockType::EMBEDDING, BlockType::LINEAR}) {
    KVCacheState state;
    state.mutable_blocks(BlockType::C1);
    state.add_blocks(type, make_block(1));
    EXPECT_FALSE(state.has_any_blocks());
  }

  // Each cache-bearing type alone counts.
  for (const BlockType type : {BlockType::KV,
                               BlockType::SWA,
                               BlockType::C1,
                               BlockType::C2,
                               BlockType::C4,
                               BlockType::C128}) {
    KVCacheState state;
    state.add_blocks(type, make_block(2));
    EXPECT_TRUE(state.has_any_blocks()) << "type=" << static_cast<int>(type);
  }

  // DSV4-like: SWA/C4/C128 present, no KV -> still true.
  {
    KVCacheState state;
    state.add_blocks(BlockType::SWA, make_block(3));
    state.add_blocks(BlockType::C4, make_block(4));
    state.add_blocks(BlockType::C128, make_block(5));
    state.add_blocks(BlockType::EMBEDDING, make_block(6));
    EXPECT_TRUE(state.has_any_blocks());
  }
}

TEST(KVCacheStateTest, PartitionIdentitySeparatesModelsAndTransferCursors) {
  const CachePartitionId target{"target", 3};
  const CachePartitionId draft{"draft", 3};
  KVCacheState state;
  state.bind_partition(target, CacheRetention::HISTORY);
  state.bind_partition(draft, CacheRetention::HISTORY);
  state.add_blocks(target, {Block(1, nullptr)});
  state.add_blocks(draft, {Block(2, nullptr)});
  state.advance_group_transfer_block_idx(target, 4);
  state.advance_group_transfer_block_idx(draft, 2);
  EXPECT_EQ(state.blocks(target)[0].id(), 1);
  EXPECT_EQ(state.blocks(draft)[0].id(), 2);
  EXPECT_EQ(state.next_group_transfer_block_idx(target), 4u);
  EXPECT_EQ(state.next_group_transfer_block_idx(draft), 2u);
  KVCacheState fork = state;
  state.reset();
  EXPECT_EQ(state.next_group_transfer_block_idx(target), 0u);
  EXPECT_EQ(fork.blocks(target)[0].id(), 1);
  EXPECT_EQ(fork.next_group_transfer_block_idx(draft), 2u);
}

TEST(KVCacheStateTest, LegacyExportsKeepWorkerOrderAcrossPartitionIdentities) {
  KVCacheState state;
  const CachePartitionId swa{"model", 9};
  const CachePartitionId c4{"model", 8};
  const CachePartitionId c128{"model", 1};
  state.bind_partition(c128, CacheRetention::HISTORY, BlockType::C128);
  state.bind_partition(c4, CacheRetention::HISTORY, BlockType::C4);
  state.bind_partition(swa, CacheRetention::WINDOW, BlockType::SWA);
  state.add_blocks(c128, {Block(3, nullptr)});
  state.add_blocks(c4, {Block(2, nullptr)});
  state.add_blocks(swa, {Block(), Block(1, nullptr)});
  const auto exported = state.multi_block_export_view();
  ASSERT_EQ(exported.size(), 3u);
  EXPECT_EQ(exported[0].transfer_type, BlockType::SWA);
  EXPECT_EQ(exported[1].transfer_type, BlockType::C4);
  EXPECT_EQ(exported[2].transfer_type, BlockType::C128);
  EXPECT_FALSE(exported[0].blocks[0].is_valid());
  EXPECT_EQ(state.view(swa).logical_blocks, 2u);
  EXPECT_EQ(state.view(swa).resident_blocks, 1u);
  state.reset();
  EXPECT_TRUE(state.multi_block_export_view().empty());
}

TEST(KVCacheStateTest, LegacyIdentityBindingExportsPartitionPublicationCursor) {
  KVCacheState state;
  const CachePartitionId& id = legacy_cache_partition_id(BlockType::C4);
  state.bind_partition(id, CacheRetention::HISTORY, BlockType::C4);
  state.set_num_cached_blocks(id, 3);
  const auto cursors = state.num_cached_blocks();
  ASSERT_TRUE(cursors.contains(BlockType::C4));
  EXPECT_EQ(cursors.at(BlockType::C4), 3u);
  state.reset();
  state.set_num_cached_blocks(id, 2);
  EXPECT_EQ(state.num_cached_blocks().at(BlockType::C4), 2u);
}

}  // namespace xllm

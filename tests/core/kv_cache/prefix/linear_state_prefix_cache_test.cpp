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

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include "core/framework/block/block_manager_test_utils.h"
#include "core/kv_cache/block/linear_state_block_manager.h"
#include "util/hash_util.h"

namespace xllm {
namespace {

XXH3Key make_hash(uint8_t tag) {
  std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> bytes{};
  bytes.fill(tag);
  return XXH3Key(bytes.data());
}

Block insert_checkpoint(LinearStateBlockManager& cache, const XXH3Key& hash) {
  std::vector<Block> blocks = cache.allocate(/*num_blocks=*/1);
  if (blocks.empty()) {
    return {};
  }
  blocks.front().set_hash_value(hash.data);
  cache.cache(blocks);
  return std::move(blocks.front());
}

}  // namespace

// Padding slot 0 is never handed out, and a cache of N physical slots exposes
// N - 1 live slots before it runs dry.
TEST(LinearStatePrefixCacheTest, PaddingSlotReservedAndLiveSlotsExhaust) {
  LinearStateBlockManager cache({.num_blocks_ = 3, .block_size_ = 16});

  const std::vector<Block> blocks = cache.allocate(/*num_blocks=*/2);
  ASSERT_EQ(blocks.size(), 2u);
  EXPECT_EQ(blocks[0].id(), 1);
  EXPECT_EQ(blocks[1].id(), 2);
  EXPECT_TRUE(cache.allocate(/*num_blocks=*/1).empty());
}

// A live slot returns to the cache when its handle is dropped.
TEST(LinearStatePrefixCacheTest, DroppingLiveHandleReleasesSlot) {
  LinearStateBlockManager cache({.num_blocks_ = 2, .block_size_ = 16});
  int32_t reused_id = -1;
  {
    const std::vector<Block> live = cache.allocate(/*num_blocks=*/1);
    ASSERT_EQ(live.size(), 1u);
    reused_id = live.front().id();
    EXPECT_TRUE(cache.allocate(/*num_blocks=*/1).empty());
  }
  const std::vector<Block> live_again = cache.allocate(/*num_blocks=*/1);
  ASSERT_EQ(live_again.size(), 1u);
  EXPECT_EQ(live_again.front().id(), reused_id);
}

TEST(LinearStatePrefixCacheTest, ReleasedLiveSlotCanBeCached) {
  LinearStateBlockManager cache({.num_blocks_ = 2, .block_size_ = 16});
  const XXH3Key hash = make_hash(2);
  int32_t released_slot = -1;

  {
    const std::vector<Block> slots = cache.allocate(/*num_blocks=*/1);
    ASSERT_EQ(slots.size(), 1u);
    released_slot = slots.front().id();
    EXPECT_FALSE(insert_checkpoint(cache, hash).is_valid());
  }

  EXPECT_EQ(insert_checkpoint(cache, hash).id(), released_slot);
  EXPECT_TRUE(test::contains_checkpoint(&cache, hash));
}

// When all usable slots hold checkpoints, the next insert reclaims the
// least-recently-used one.
TEST(LinearStatePrefixCacheTest, InsertEvictsLeastRecentlyUsed) {
  // 3 physical slots -> 2 usable checkpoint slots.
  LinearStateBlockManager cache({.num_blocks_ = 3, .block_size_ = 16});
  const XXH3Key h1 = make_hash(1);
  const XXH3Key h2 = make_hash(2);
  const XXH3Key h3 = make_hash(3);

  insert_checkpoint(cache, h1);
  insert_checkpoint(cache, h2);
  ASSERT_TRUE(test::contains_checkpoint(&cache, h1));
  ASSERT_TRUE(test::contains_checkpoint(&cache, h2));

  // Cache full: a third checkpoint evicts the oldest (h1).
  insert_checkpoint(cache, h3);
  EXPECT_FALSE(test::contains_checkpoint(&cache, h1));
  EXPECT_TRUE(test::contains_checkpoint(&cache, h2));
  EXPECT_TRUE(test::contains_checkpoint(&cache, h3));
}

// match() refreshes LRU order so the touched checkpoint survives eviction.
TEST(LinearStatePrefixCacheTest, MatchRefreshesLruOrder) {
  LinearStateBlockManager cache({.num_blocks_ = 3, .block_size_ = 16});
  const XXH3Key h1 = make_hash(1);
  const XXH3Key h2 = make_hash(2);
  const XXH3Key h3 = make_hash(3);

  insert_checkpoint(cache, h1);
  insert_checkpoint(cache, h2);
  const std::vector<int32_t> tokens(cache.block_size() + 1, 1);
  const std::vector<XXH3Key> hashes{h1};
  {
    const auto matched = cache.allocate_shared(tokens, {}, MMData(), hashes);
    ASSERT_EQ(matched.size(), 1u);
    ASSERT_TRUE(matched.front().is_valid());
    cache.deallocate(matched);
  }

  insert_checkpoint(cache, h3);
  EXPECT_TRUE(test::contains_checkpoint(&cache, h1));
  EXPECT_FALSE(test::contains_checkpoint(&cache, h2));
  EXPECT_TRUE(test::contains_checkpoint(&cache, h3));
}

// allocate() reclaims a checkpoint slot when no slot is free.
TEST(LinearStatePrefixCacheTest, AcquireLiveSlotReclaimsCheckpoint) {
  // 2 physical slots -> 1 usable slot.
  LinearStateBlockManager cache({.num_blocks_ = 2, .block_size_ = 16});
  const XXH3Key h1 = make_hash(1);

  const int32_t checkpoint_slot = insert_checkpoint(cache, h1).id();
  ASSERT_GE(checkpoint_slot, 1);
  ASSERT_TRUE(test::contains_checkpoint(&cache, h1));

  // The only usable slot holds a checkpoint; acquiring a live slot must reclaim
  // it.
  const std::vector<Block> live = cache.allocate(/*num_blocks=*/1);
  ASSERT_EQ(live.size(), 1u);
  EXPECT_EQ(live.front().id(), checkpoint_slot);
  EXPECT_FALSE(test::contains_checkpoint(&cache, h1));
}

TEST(LinearStatePrefixCacheTest, AcquireLiveSlotSkipsPinnedCheckpoint) {
  LinearStateBlockManager cache({.num_blocks_ = 3, .block_size_ = 16});
  const XXH3Key h1 = make_hash(1);
  const XXH3Key h2 = make_hash(2);

  const Block restore_pin = insert_checkpoint(cache, h1);
  ASSERT_TRUE(restore_pin.is_valid());

  const int32_t reclaimable_slot = insert_checkpoint(cache, h2).id();
  ASSERT_GE(reclaimable_slot, 1);

  const std::vector<Block> live = cache.allocate(/*num_blocks=*/1);
  ASSERT_EQ(live.size(), 1u);
  EXPECT_EQ(live.front().id(), reclaimable_slot);
  EXPECT_TRUE(test::contains_checkpoint(&cache, h1));
  EXPECT_FALSE(test::contains_checkpoint(&cache, h2));
}

// Live slots are never reclaimed for checkpoints.
TEST(LinearStatePrefixCacheTest, InsertCannotReclaimLiveSlots) {
  LinearStateBlockManager cache({.num_blocks_ = 2, .block_size_ = 16});
  const std::vector<Block> live = cache.allocate(/*num_blocks=*/1);
  ASSERT_EQ(live.size(), 1u);

  // The only usable slot is live, so no checkpoint slot can be reserved.
  EXPECT_FALSE(insert_checkpoint(cache, make_hash(/*tag=*/1)).is_valid());
  EXPECT_FALSE(test::contains_checkpoint(&cache, make_hash(/*tag=*/1)));
}

TEST(LinearStatePrefixCacheTest, InsertSkipsPinnedCheckpointSlots) {
  LinearStateBlockManager cache({.num_blocks_ = 3, .block_size_ = 16});
  const XXH3Key h1 = make_hash(1);
  const XXH3Key h2 = make_hash(2);
  const XXH3Key h3 = make_hash(3);

  const Block restore_pin = insert_checkpoint(cache, h1);
  ASSERT_TRUE(restore_pin.is_valid());
  ASSERT_TRUE(insert_checkpoint(cache, h2).is_valid());

  EXPECT_TRUE(insert_checkpoint(cache, h3).is_valid());
  EXPECT_TRUE(test::contains_checkpoint(&cache, h1));
  EXPECT_FALSE(test::contains_checkpoint(&cache, h2));
  EXPECT_TRUE(test::contains_checkpoint(&cache, h3));
}

TEST(LinearStatePrefixCacheTest, InsertFailsWhenAllCheckpointsPinned) {
  LinearStateBlockManager cache({.num_blocks_ = 3, .block_size_ = 16});
  const XXH3Key h1 = make_hash(1);
  const XXH3Key h2 = make_hash(2);
  const XXH3Key h3 = make_hash(3);

  const Block restore_pin1 = insert_checkpoint(cache, h1);
  const Block restore_pin2 = insert_checkpoint(cache, h2);
  ASSERT_TRUE(restore_pin1.is_valid());
  ASSERT_TRUE(restore_pin2.is_valid());

  EXPECT_FALSE(insert_checkpoint(cache, h3).is_valid());
  EXPECT_TRUE(test::contains_checkpoint(&cache, h1));
  EXPECT_TRUE(test::contains_checkpoint(&cache, h2));
  EXPECT_FALSE(test::contains_checkpoint(&cache, h3));
}

TEST(LinearStatePrefixCacheTest, ReleasedPinAllowsCheckpointReclaim) {
  LinearStateBlockManager cache({.num_blocks_ = 2, .block_size_ = 16});
  const XXH3Key h1 = make_hash(1);
  const XXH3Key h2 = make_hash(2);

  int32_t slot = -1;
  {
    const Block restore_pin = insert_checkpoint(cache, h1);
    ASSERT_TRUE(restore_pin.is_valid());
    slot = restore_pin.id();
    EXPECT_FALSE(insert_checkpoint(cache, h2).is_valid());
  }

  EXPECT_EQ(insert_checkpoint(cache, h2).id(), slot);
  EXPECT_FALSE(test::contains_checkpoint(&cache, h1));
  EXPECT_TRUE(test::contains_checkpoint(&cache, h2));
}

}  // namespace xllm

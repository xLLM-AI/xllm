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

#include "core/kv_cache/block/shared_slab_allocator.h"

#include <gtest/gtest.h>

#include <vector>

#include "core/kv_cache/layout/static_kv_layout.h"

namespace xllm {
namespace {

StaticKVLayout make_layout(size_t num_slabs) {
  StaticKVLayoutSpec spec;
  spec.num_slots = 64;
  spec.num_slabs = num_slabs;
  spec.full_row_bytes = 16;
  spec.conv_row_bytes = 8;
  spec.ssm_row_bytes = 32;
  spec.checkpoint_stride = 2;
  spec.full_layer_ids = {0, 3};
  spec.linear_layer_ids = {1, 2};
  return StaticKVLayout(spec);
}

TEST(SharedSlabAllocatorTest,
     FailedLinearBatchLeavesAllSlabsAvailableForFullKV) {
  const StaticKVLayout layout = make_layout(/*num_slabs=*/3);
  SharedSlabAllocator allocator(layout);
  const int32_t request = 1;
  EXPECT_TRUE(allocator.allocate(/*num_blocks=*/1, BlockType::LINEAR, &request)
                  .empty());
  EXPECT_EQ(allocator.num_free_bytes(), allocator.num_total_bytes());
  ASSERT_EQ(allocator.num_free_blocks(BlockType::KV, /*limit=*/64), 2u);
  const auto objects =
      allocator.allocate(/*num_blocks=*/2, BlockType::KV, &request);
  ASSERT_EQ(objects.size(), 2u);
  EXPECT_EQ(allocator.num_free_bytes(), 0u);
  for (const int32_t object : objects) {
    std::vector<int32_t> rows(allocator.rows_per_block(BlockType::KV));
    allocator.write_block_rows(BlockType::KV, &object, rows.data());
    EXPECT_EQ(rows[0], rows[1]);
    allocator.release(BlockType::KV, rows.data(), &request);
  }
  EXPECT_EQ(allocator.num_free_bytes(), allocator.num_total_bytes());
  EXPECT_TRUE(allocator.allocate(/*num_blocks=*/1, BlockType::LINEAR, &request)
                  .empty());
  EXPECT_EQ(allocator.num_free_blocks(BlockType::KV, /*limit=*/64), 2u);
}

TEST(SharedSlabAllocatorTest, ReclaimabilityRequiresEveryObjectInTheSlab) {
  const StaticKVLayout layout = make_layout(/*num_slabs=*/4);
  SharedSlabAllocator allocator(layout);
  const auto objects = allocator.allocate(
      /*num_blocks=*/3, /*type=*/BlockType::KV, /*placement_hint=*/nullptr);
  ASSERT_EQ(objects.size(), 3u);
  std::vector<int32_t> first(allocator.rows_per_block(BlockType::KV));
  std::vector<int32_t> second(first.size());
  std::vector<int32_t> third(first.size());
  allocator.write_block_rows(BlockType::KV, objects.data(), first.data());
  allocator.write_block_rows(BlockType::KV, objects.data() + 1, second.data());
  allocator.write_block_rows(BlockType::KV, objects.data() + 2, third.data());
  EXPECT_EQ(allocator.reclaimable_slab_count(BlockType::KV, {first.data()}),
            0u);
  EXPECT_EQ(allocator.reclaimable_slab_count(BlockType::KV,
                                             {first.data(), second.data()}),
            1u);
  EXPECT_EQ(allocator.reclaimable_slab_count(BlockType::KV, {third.data()}),
            1u);
  EXPECT_EQ(allocator.num_free_bytes(),
            allocator.bytes_per_block(BlockType::KV));
  EXPECT_EQ(allocator.num_free_blocks(BlockType::LINEAR, /*limit=*/64), 0u);
  allocator.release(
      /*type=*/BlockType::KV, first.data(), /*placement_hint=*/nullptr);
  EXPECT_EQ(allocator.reclaimable_slab_count(BlockType::KV, {second.data()}),
            1u);
  allocator.release(
      /*type=*/BlockType::KV, second.data(), /*placement_hint=*/nullptr);
  allocator.release(
      /*type=*/BlockType::KV, third.data(), /*placement_hint=*/nullptr);
  EXPECT_EQ(allocator.num_free_bytes(), allocator.num_total_bytes());
  EXPECT_EQ(allocator.num_free_blocks(BlockType::LINEAR, /*limit=*/64), 1u);
}

}  // namespace
}  // namespace xllm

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

#include "core/kv_cache/layout/vmm_kv_page_layout.h"

#include <gtest/gtest.h>

#include "core/kv_cache/block/vmm_kv_page_state.h"

namespace xllm {
namespace {

constexpr size_t kPageSize = 2 * 1024 * 1024;

TEST(VmmKVPageLayoutTest, MlaPagesCoverIdenticalBlocksWithoutOverlap) {
  const size_t key_bytes = VmmKVPageLayout::tensor_block_bytes(
      {256, 128, 1, 512}, /*element_size=*/2);
  const size_t value_bytes = VmmKVPageLayout::tensor_block_bytes(
      {256, 128, 1, 64}, /*element_size=*/2);
  const VmmKVPageLayout layout({key_bytes, value_bytes}, {1, 1}, kPageSize);
  EXPECT_EQ(layout.block_bytes(), 16 * 1024);
  EXPECT_EQ(layout.blocks_per_page(), 128);
  EXPECT_EQ(layout.physical_pages(), 9);
  VmmKVPageState first(/*page_id=*/0, kPageSize);
  VmmKVPageState second(/*page_id=*/1, kPageSize);
  first.init(layout.block_bytes());
  second.init(layout.block_bytes());
  const auto first_blocks = first.alloc(128);
  const auto second_blocks = second.alloc(128);
  ASSERT_EQ(first_blocks.size(), 128);
  ASSERT_EQ(second_blocks.size(), 128);
  EXPECT_EQ(first_blocks.front(), 0);
  EXPECT_EQ(first_blocks.back(), 127);
  EXPECT_EQ(second_blocks.front(), 128);
  EXPECT_EQ(second_blocks.back(), 255);
  for (int64_t block : {0, 15, 16, 127, 128, 255}) {
    const size_t page = block * layout.block_bytes() / kPageSize;
    EXPECT_GE(block * key_bytes, page * 8 * kPageSize);
    EXPECT_LE((block + 1) * key_bytes, (page + 1) * 8 * kPageSize);
    EXPECT_GE(block * value_bytes, page * kPageSize);
    EXPECT_LE((block + 1) * value_bytes, (page + 1) * kPageSize);
  }
  first.free_batch(first_blocks);
  EXPECT_TRUE(first.empty());
  EXPECT_TRUE(second.full());
  EXPECT_EQ(first.alloc(128), first_blocks);
}

TEST(VmmKVPageLayoutTest, PhysicalPageBudgetRejectsOverflow) {
  EXPECT_DEATH((VmmKVPageLayout({128 * 1024, 16 * 1024},
                                {std::numeric_limits<size_t>::max(), 1},
                                kPageSize)),
               "Check failed");
}

TEST(VmmKVPageLayoutTest, NzAndNdLayoutsHaveIdenticalBlockBytes) {
  EXPECT_EQ(VmmKVPageLayout::tensor_block_bytes({129, 128, 1, 512},
                                                /*element_size=*/2),
            VmmKVPageLayout::tensor_block_bytes({129, 32, 128, 16},
                                                /*element_size=*/2));
}

}  // namespace
}  // namespace xllm

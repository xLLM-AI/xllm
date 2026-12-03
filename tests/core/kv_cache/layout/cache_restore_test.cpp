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

#include "core/kv_cache/layout/cache_restore.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

namespace xllm {
namespace {

TEST(DenseCacheRestoreTest, LeavesAForwardTokenAtExactPromptBoundary) {
  const DenseCacheRestore restore(/*token_stride=*/4);
  EXPECT_EQ(restore.prefix_tokens(/*matched_blocks=*/3, /*prompt_tokens=*/12),
            8u);
  EXPECT_EQ(restore.prefix_tokens(/*matched_blocks=*/3, /*prompt_tokens=*/13),
            12u);
  EXPECT_EQ(restore.prefix_tokens(/*matched_blocks=*/0, /*prompt_tokens=*/13),
            0u);
  EXPECT_EQ(restore.prefix_tokens(/*matched_blocks=*/3, /*prompt_tokens=*/0),
            0u);
  EXPECT_EQ(restore.prefix_tokens(/*matched_blocks=*/3, /*prompt_tokens=*/1),
            0u);
}

TEST(DenseCacheRestoreTest, StopsAtFirstMissingHistoryBlock) {
  const DenseCacheRestore restore(/*token_stride=*/4);
  const std::array<bool, 4> available = {true, true, false, true};
  EXPECT_EQ(
      restore.contiguous_tokens(available.size(),
                                [&](size_t index) { return available[index]; }),
      8u);
  EXPECT_EQ(restore.contiguous_tokens(/*logical_blocks=*/0,
                                      [](size_t) { return true; }),
            0u);
}

TEST(DenseCacheRestoreTest, BoundsRestoreToCompleteHistoryBlocks) {
  const DenseCacheRestore restore(/*token_stride=*/4);
  EXPECT_EQ(restore.bounded_tokens(/*available_tokens=*/20, /*token_limit=*/11),
            8u);
  EXPECT_EQ(restore.bounded_tokens(/*available_tokens=*/7, /*token_limit=*/20),
            4u);
}

TEST(DenseCacheRestoreTest, CopyBudgetStartsAfterResidentHistory) {
  const DenseCacheRestore restore(/*token_stride=*/4);
  EXPECT_EQ(restore.budgeted_tokens(/*matched_tokens=*/20,
                                    /*resident_blocks=*/2,
                                    /*max_copy_blocks=*/0),
            8u);
  EXPECT_EQ(restore.budgeted_tokens(/*matched_tokens=*/20,
                                    /*resident_blocks=*/2,
                                    /*max_copy_blocks=*/2),
            16u);
  EXPECT_EQ(restore.budgeted_tokens(/*matched_tokens=*/20,
                                    /*resident_blocks=*/2,
                                    std::numeric_limits<size_t>::max()),
            20u);
  EXPECT_EQ(restore.budgeted_tokens(/*matched_tokens=*/20,
                                    /*resident_blocks=*/8,
                                    /*max_copy_blocks=*/1),
            20u);
}

TEST(RecurrentCacheRestoreTest, SparseCheckpointDoesNotRequireEarlierSlots) {
  const RecurrentCacheRestore restore(/*checkpoint_stride=*/4);
  const std::array<bool, 3> available = {false, false, true};
  const auto has_checkpoint = [&](size_t index) { return available[index]; };
  EXPECT_EQ(restore.select_tokens(
                /*token_limit=*/12, available.size(), has_checkpoint),
            12u);
  EXPECT_EQ(restore.select_tokens(
                /*token_limit=*/11, available.size(), has_checkpoint),
            0u);
  EXPECT_EQ(restore.select_tokens(
                /*token_limit=*/100, available.size(), has_checkpoint),
            12u);
}

TEST(RecurrentCacheRestoreTest, FallsBackToAnExactAvailableCheckpoint) {
  const RecurrentCacheRestore restore(/*checkpoint_stride=*/4);
  const std::array<bool, 4> available = {true, false, true, false};
  EXPECT_EQ(
      restore.select_tokens(/*token_limit=*/16,
                            available.size(),
                            [&](size_t index) { return available[index]; }),
      12u);
  EXPECT_EQ(restore.select_tokens(/*token_limit=*/16,
                                  /*logical_checkpoints=*/0,
                                  [](size_t) { return true; }),
            0u);
}

TEST(RecurrentCacheRestoreTest, RequiresCommonDenseAndCheckpointBoundary) {
  const RecurrentCacheRestore restore(/*checkpoint_stride=*/6,
                                      /*history_stride=*/4);
  const auto available = [](size_t) { return true; };
  EXPECT_EQ(restore.select_tokens(/*token_limit=*/18,
                                  /*logical_checkpoints=*/3,
                                  available),
            12u);
  EXPECT_EQ(restore.select_tokens(/*token_limit=*/11,
                                  /*logical_checkpoints=*/3,
                                  available),
            0u);
}

TEST(RecurrentCacheRestoreTest,
     DensePromptAndBudgetLimitsApplyBeforeCheckpoint) {
  const DenseCacheRestore history(/*token_stride=*/4);
  const RecurrentCacheRestore recurrent(/*checkpoint_stride=*/8,
                                        /*history_stride=*/4);
  const auto available = [](size_t) { return true; };
  EXPECT_EQ(recurrent.select_tokens(history.prefix_tokens(/*matched_blocks=*/4,
                                                          /*prompt_tokens=*/16),
                                    /*logical_checkpoints=*/2,
                                    available),
            8u);
  EXPECT_EQ(
      recurrent.select_tokens(history.budgeted_tokens(/*matched_tokens=*/16,
                                                      /*resident_blocks=*/0,
                                                      /*max_copy_blocks=*/1),
                              /*logical_checkpoints=*/2,
                              available),
      0u);
  EXPECT_EQ(
      recurrent.select_tokens(history.budgeted_tokens(/*matched_tokens=*/16,
                                                      /*resident_blocks=*/0,
                                                      /*max_copy_blocks=*/2),
                              /*logical_checkpoints=*/2,
                              available),
      8u);
}

TEST(GroupedCacheRestoreTest, SparseWindowDoesNotRequireEarlierSlots) {
  const GroupedCacheRestore restore(/*token_stride=*/8,
                                    /*window_stride=*/2,
                                    /*blocks_per_window=*/2);
  const std::array<bool, 12> available = {false,
                                          false,
                                          true,
                                          true,
                                          false,
                                          false,
                                          true,
                                          false,
                                          false,
                                          false,
                                          true,
                                          true};
  const auto has_block = [&](size_t index) { return available[index]; };
  EXPECT_EQ(
      restore.select_tokens(/*token_limit=*/24, available.size(), has_block),
      24u);
  EXPECT_EQ(
      restore.select_tokens(/*token_limit=*/23, available.size(), has_block),
      8u);
}

TEST(GroupedCacheRestoreTest, RejectsAWindowWithAnInteriorHole) {
  const GroupedCacheRestore restore(/*token_stride=*/8,
                                    /*window_stride=*/2,
                                    /*blocks_per_window=*/3);
  const std::array<bool, 8> available = {
      false, true, true, true, false, true, false, true};
  EXPECT_EQ(
      restore.select_tokens(/*token_limit=*/16,
                            available.size(),
                            [&](size_t index) { return available[index]; }),
      8u);
}

TEST(GroupedCacheRestoreTest, RequiresAFullWindowEvenAtTheFirstRestoreUnit) {
  const GroupedCacheRestore restore(/*token_stride=*/4,
                                    /*window_stride=*/2,
                                    /*blocks_per_window=*/3);
  const std::array<bool, 4> available = {false, true, true, true};
  const auto has_block = [&](size_t index) { return available[index]; };
  EXPECT_EQ(
      restore.select_tokens(/*token_limit=*/4, available.size(), has_block),
      0u);
  EXPECT_EQ(
      restore.select_tokens(/*token_limit=*/8, available.size(), has_block),
      8u);
}

TEST(GroupedCacheRestoreTest, PromptLimitAppliesBeforeWindowSelection) {
  const GroupedCacheRestore restore(/*token_stride=*/8,
                                    /*window_stride=*/2,
                                    /*blocks_per_window=*/2);
  const std::array<bool, 8> available = {
      false, false, false, false, false, false, true, true};
  const auto has_block = [&](size_t index) { return available[index]; };
  EXPECT_EQ(restore.select_tokens(
                DenseCacheRestore::prefix_limit(/*prompt_tokens=*/16),
                available.size(),
                has_block),
            0u);
  EXPECT_EQ(restore.select_tokens(
                DenseCacheRestore::prefix_limit(/*prompt_tokens=*/17),
                available.size(),
                has_block),
            16u);
}

TEST(GroupedCacheRestoreTest, WindowExtentBoundsTheRestoreTarget) {
  const GroupedCacheRestore restore(/*token_stride=*/8,
                                    /*window_stride=*/2,
                                    /*blocks_per_window=*/2);
  EXPECT_EQ(restore.select_tokens(/*token_limit=*/64,
                                  /*logical_window_blocks=*/10,
                                  [](size_t) { return true; }),
            16u);
  EXPECT_EQ(restore.select_tokens(/*token_limit=*/64,
                                  /*logical_window_blocks=*/0,
                                  [](size_t) { return true; }),
            0u);
}

TEST(GroupedCacheRestoreTest, CopyBudgetPreservesTheResidentPrefix) {
  const DenseCacheRestore history(/*token_stride=*/8);
  const GroupedCacheRestore restore(/*token_stride=*/8,
                                    /*window_stride=*/2,
                                    /*blocks_per_window=*/2);
  const std::array<bool, 12> available = {false,
                                          false,
                                          false,
                                          false,
                                          false,
                                          false,
                                          false,
                                          false,
                                          false,
                                          false,
                                          true,
                                          true};
  const auto has_block = [&](size_t index) { return available[index]; };
  EXPECT_EQ(
      restore.select_tokens(history.budgeted_tokens(/*matched_tokens=*/24,
                                                    /*resident_blocks=*/1,
                                                    /*max_copy_blocks=*/1),
                            available.size(),
                            has_block,
                            /*resident_tokens=*/8),
      8u);
  EXPECT_EQ(restore.select_tokens(/*token_limit=*/8,
                                  available.size(),
                                  has_block,
                                  /*resident_tokens=*/8),
            8u);
  EXPECT_EQ(restore.select_tokens(/*token_limit=*/24,
                                  available.size(),
                                  has_block,
                                  /*resident_tokens=*/8),
            24u);
}

TEST(GroupedCacheRestoreTest, EveryDensePartitionBoundsTheCommonRestoreUnit) {
  const GroupedCacheRestore restore(/*token_stride=*/8,
                                    /*window_stride=*/2,
                                    /*blocks_per_window=*/2);
  const size_t fine_history_tokens = 20;
  const size_t coarse_history_tokens = 24;
  const size_t prompt_limit =
      DenseCacheRestore::prefix_limit(/*prompt_tokens=*/25);
  EXPECT_EQ(
      restore.select_tokens(
          std::min({fine_history_tokens, coarse_history_tokens, prompt_limit}),
          /*logical_window_blocks=*/12,
          [](size_t) { return true; }),
      16u);
}

}  // namespace
}  // namespace xllm

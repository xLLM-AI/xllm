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

#include "core/framework/allocator/virtual_memory/physical_page_pool.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "core/framework/allocator/vmm_arena_capacity.h"

namespace xllm {

namespace {

constexpr size_t kCapacity = 6;
constexpr size_t kPageSize = 4096;

// The page has identity and size, but acquires no device handle.
class TestablePhysicalPage final : public PhysicalPage {
 public:
  using PhysicalPage::create_unbacked;
};

class TestablePhysicalPagePool final : public PhysicalPagePool {
 public:
  using PhysicalPagePool::allocator_memory_query_;
  using PhysicalPagePool::free_memory_query_;
  using PhysicalPagePool::growth_clock_;
  using PhysicalPagePool::page_factory_;

  std::unique_ptr<PhysicalPage> make_page(page_id_t page_id) const {
    return TestablePhysicalPage::create_unbacked(
        device(), page_size(), page_id);
  }
};

class PhysicalPagePoolTest : public ::testing::Test {
 protected:
  void SetUp() override { init_pool(kCapacity, kCapacity); }

  void TearDown() override { EXPECT_TRUE(pool_.reset()); }

  void init_pool(size_t capacity, size_t initial_pages) {
    pool_.init(torch::Device(torch::kCPU),
               capacity,
               initial_pages,
               kPageSize,
               /*lazy=*/true);
    pool_.free_memory_query_ = [this] { return available_bytes(); };
    pool_.allocator_memory_query_ = [this] { return allocator_stats_; };
    pool_.growth_clock_ = [this] { return now_; };
    use_default_page_factory();
  }

  std::optional<int64_t> available_bytes() const {
    if (free_bytes_ < 0) {
      return std::nullopt;
    }
    return free_bytes_;
  }

  void use_default_page_factory() {
    pool_.page_factory_ = [this](page_id_t page_id) {
      ++allocation_attempts_;
      if (fail_on_attempt_ == allocation_attempts_) {
        return std::unique_ptr<PhysicalPage>{};
      }
      return pool_.make_page(page_id);
    };
  }

  void reset_with_active_pages(size_t initial_pages) {
    ASSERT_TRUE(pool_.reset());
    init_pool(kCapacity, initial_pages);
  }

  int64_t free_bytes_ = kCapacity * kPageSize;
  size_t allocation_attempts_ = 0;
  size_t fail_on_attempt_ = 0;
  std::chrono::steady_clock::time_point now_;
  std::optional<AllocatorMemoryStats> allocator_stats_;
  TestablePhysicalPagePool pool_;
};

TEST_F(PhysicalPagePoolTest, LazyInitializationSeparatesCapacityAndBacking) {
  EXPECT_EQ(pool_.num_total(), kCapacity);
  EXPECT_EQ(pool_.num_active(), kCapacity);
  EXPECT_EQ(pool_.num_available(), kCapacity);
  EXPECT_EQ(pool_.num_committed(), 0);
  EXPECT_EQ(pool_.num_allocatable(), kCapacity);
  EXPECT_EQ(allocation_attempts_, 0);
  for (const PhysicalPage* page : pool_.get_all_pages()) {
    EXPECT_EQ(page, nullptr);
  }
  EXPECT_TRUE(pool_.batch_get(/*count=*/0).empty());
  EXPECT_TRUE(pool_.batch_get(kCapacity + 1).empty());
  EXPECT_EQ(allocation_attempts_, 0);
}

TEST_F(PhysicalPagePoolTest, ReportsLogicalCapacityFailureReason) {
  const PhysicalPageBatchResult result =
      pool_.batch_get_with_reason(kCapacity + 1);

  EXPECT_TRUE(result.pages.empty());
  EXPECT_EQ(result.failure_reason,
            PhysicalPagePoolFailureReason::LOGICAL_CAPACITY);
  EXPECT_STREQ(physical_page_pool_failure_reason_name(result.failure_reason),
               "logical_capacity");
  EXPECT_EQ(allocation_attempts_, 0);
}

TEST_F(PhysicalPagePoolTest, ReportsInsufficientFreeMemoryFailureReason) {
  free_bytes_ = 0;

  const PhysicalPageBatchResult result = pool_.batch_get_with_reason(1);

  EXPECT_TRUE(result.pages.empty());
  EXPECT_EQ(result.failure_reason,
            PhysicalPagePoolFailureReason::INSUFFICIENT_FREE_MEMORY);
  EXPECT_EQ(pool_.num_committed(), 0);
  EXPECT_EQ(allocation_attempts_, 0);
}

TEST_F(PhysicalPagePoolTest, ReportsPhysicalPageCreationFailureReason) {
  fail_on_attempt_ = 1;

  const PhysicalPageBatchResult result = pool_.batch_get_with_reason(2);

  EXPECT_TRUE(result.pages.empty());
  EXPECT_EQ(result.failure_reason,
            PhysicalPagePoolFailureReason::PHYSICAL_PAGE_CREATION);
  EXPECT_EQ(pool_.num_available(), kCapacity);
  EXPECT_EQ(pool_.num_committed(), 0);
  EXPECT_EQ(allocation_attempts_, 1);
}

TEST_F(PhysicalPagePoolTest, ReportsPostAllocationMemoryQueryFailureReason) {
  reset_with_active_pages(/*initial_pages=*/1);
  pool_.page_factory_ = [this](page_id_t page_id) {
    ++allocation_attempts_;
    free_bytes_ = -1;
    return pool_.make_page(page_id);
  };

  const PhysicalPageBatchResult result = pool_.batch_get_with_reason(1);

  EXPECT_TRUE(result.pages.empty());
  EXPECT_EQ(result.failure_reason,
            PhysicalPagePoolFailureReason::POST_ALLOCATION_MEMORY_QUERY_FAILED);
  EXPECT_EQ(pool_.num_active(), 1);
  EXPECT_EQ(pool_.num_committed(), 0);
  EXPECT_EQ(allocation_attempts_, 1);
}

TEST_F(PhysicalPagePoolTest, ActivatesAdditionalSlotsWhenStartupArenaIsFull) {
  reset_with_active_pages(/*initial_pages=*/2);
  EXPECT_EQ(pool_.num_total(), kCapacity);
  EXPECT_EQ(pool_.num_active(), 2);
  EXPECT_EQ(pool_.num_available(), 2);
  EXPECT_EQ(pool_.num_allocatable(), kCapacity);
  EXPECT_EQ(pool_.get_all_pages().size(), kCapacity);

  auto startup_pages = pool_.batch_get(/*count=*/2);
  ASSERT_EQ(startup_pages.size(), 2);
  const PhysicalPage* first_page = startup_pages.front().get();
  EXPECT_EQ(pool_.num_available(), 0);
  auto growth_pages = pool_.batch_get(/*count=*/3);
  ASSERT_EQ(growth_pages.size(), 3);
  EXPECT_EQ(growth_pages.front()->page_id(), 2);
  EXPECT_EQ(growth_pages.back()->page_id(), 4);
  EXPECT_EQ(pool_.num_active(), 5);
  EXPECT_EQ(pool_.num_committed(), 5);
  EXPECT_EQ(startup_pages.front().get(), first_page);
  EXPECT_FALSE(pool_.reset());

  pool_.batch_put(startup_pages);
  pool_.batch_put(growth_pages);
  EXPECT_EQ(pool_.num_available(), 5);
  EXPECT_EQ(pool_.trim_idle(), 5);
  EXPECT_EQ(pool_.num_active(), 5);
  EXPECT_EQ(pool_.num_committed(), 0);
  EXPECT_EQ(pool_.num_allocatable(), kCapacity);
}

TEST_F(PhysicalPagePoolTest, CanGrowFromAnEmptyStartupArena) {
  reset_with_active_pages(/*initial_pages=*/0);
  EXPECT_EQ(pool_.num_available(), 0);
  EXPECT_EQ(pool_.num_active(), 0);
  auto page = pool_.get();
  ASSERT_NE(page, nullptr);
  EXPECT_EQ(page->page_id(), 0);
  EXPECT_EQ(pool_.num_active(), 1);
  pool_.put(std::move(page));
  EXPECT_EQ(pool_.num_available(), 1);
}

TEST_F(PhysicalPagePoolTest, ArenaGrowthPreservesLifetimeWorkspaceRecovery) {
  reset_with_active_pages(/*initial_pages=*/2);
  free_bytes_ = 4 * kPageSize;
  pool_.observe_execution_memory();
  // Recovered workspace remains reserved even when inactive slots exist.
  free_bytes_ = 6 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 4);
  EXPECT_TRUE(pool_.batch_get(/*count=*/5).empty());
  EXPECT_EQ(pool_.num_active(), 2);
  EXPECT_EQ(allocation_attempts_, 0);
  auto pages = pool_.batch_get(/*count=*/3);
  ASSERT_EQ(pages.size(), 3);
  EXPECT_EQ(pool_.num_active(), 3);
  free_bytes_ = 3 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 1);
  EXPECT_TRUE(pool_.batch_get(/*count=*/2).empty());
  EXPECT_EQ(pool_.num_active(), 3);
  pool_.batch_put(pages);
  // Further device-memory recovery must not weaken the lifetime watermark.
  free_bytes_ = 5 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 4);
  EXPECT_TRUE(pool_.batch_get(/*count=*/5).empty());
}

TEST_F(PhysicalPagePoolTest, LargerAllocatorPeakPreventsUnsafeSlotActivation) {
  reset_with_active_pages(/*initial_pages=*/1);
  allocator_stats_ = AllocatorMemoryStats{2 * kPageSize, 2 * kPageSize};
  free_bytes_ = 4 * kPageSize;
  pool_.observe_execution_memory();
  allocator_stats_ = AllocatorMemoryStats{0, 2 * kPageSize};
  free_bytes_ = 6 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 4);
  // Memory freed outside the allocator permits a larger execution workspace.
  allocator_stats_ = AllocatorMemoryStats{4 * kPageSize, 4 * kPageSize};
  free_bytes_ = 6 * kPageSize;
  pool_.observe_execution_memory();
  allocator_stats_ = AllocatorMemoryStats{0, 4 * kPageSize};
  EXPECT_EQ(pool_.num_allocatable(), 2);
  EXPECT_TRUE(pool_.batch_get(/*count=*/3).empty());
  EXPECT_EQ(pool_.num_active(), 1);
  EXPECT_EQ(pool_.num_committed(), 0);
  EXPECT_EQ(allocation_attempts_, 0);
  auto pages = pool_.batch_get(/*count=*/2);
  ASSERT_EQ(pages.size(), 2);
  EXPECT_EQ(pool_.num_active(), 2);
  pool_.batch_put(pages);
}

TEST_F(PhysicalPagePoolTest, OutsideMemoryReleaseAllowsAdditionalArenaGrowth) {
  reset_with_active_pages(/*initial_pages=*/2);
  allocator_stats_ = AllocatorMemoryStats{2 * kPageSize, 2 * kPageSize};
  free_bytes_ = 4 * kPageSize;
  pool_.observe_execution_memory();
  allocator_stats_ = AllocatorMemoryStats{0, 2 * kPageSize};
  free_bytes_ = 6 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 4);
  // Driver recovery outside the allocator must not reserve arbitrary bytes.
  free_bytes_ = 10 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), kCapacity);
  auto pages = pool_.batch_get(/*count=*/5);
  ASSERT_EQ(pages.size(), 5);
  EXPECT_EQ(pool_.num_active(), 5);
  EXPECT_EQ(pages.back()->page_id(), 4);
  pool_.batch_put(pages);
}

TEST_F(PhysicalPagePoolTest, AllocatorCacheAccumulationAvoidsDoubleCharging) {
  reset_with_active_pages(/*initial_pages=*/1);
  allocator_stats_ = AllocatorMemoryStats{2 * kPageSize, 2 * kPageSize};
  free_bytes_ = 4 * kPageSize;
  pool_.observe_execution_memory();
  allocator_stats_ = AllocatorMemoryStats{4 * kPageSize, 4 * kPageSize};
  free_bytes_ = 2 * kPageSize;
  pool_.observe_execution_memory();
  EXPECT_EQ(pool_.num_allocatable(), 2);
  auto pages = pool_.batch_get(/*count=*/2);
  ASSERT_EQ(pages.size(), 2);
  free_bytes_ = 0;
  pool_.batch_put(pages);
  EXPECT_EQ(pool_.num_allocatable(), 2);
  // Released cache adds free memory but requires the same recovery reserve.
  allocator_stats_ = AllocatorMemoryStats{0, 4 * kPageSize};
  free_bytes_ = 4 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 2);
}

TEST_F(PhysicalPagePoolTest,
       GrowthRechecksAllocatorPeakAfterAdmissionSnapshot) {
  reset_with_active_pages(/*initial_pages=*/1);
  allocator_stats_ = AllocatorMemoryStats{0, 2 * kPageSize};
  free_bytes_ = 6 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 4);
  allocator_stats_ = AllocatorMemoryStats{0, 4 * kPageSize};
  EXPECT_TRUE(pool_.batch_get(/*count=*/3).empty());
  EXPECT_EQ(pool_.num_active(), 1);
  EXPECT_EQ(allocation_attempts_, 0);
  // A backend reset between admission and growth cannot weaken the reserve.
  allocator_stats_ = AllocatorMemoryStats{0, 0};
  EXPECT_EQ(pool_.num_allocatable(), 2);
  EXPECT_TRUE(pool_.batch_get(/*count=*/3).empty());
  EXPECT_EQ(pool_.num_active(), 1);
}

TEST_F(PhysicalPagePoolTest, ObserveQueriesEachMemorySourceOnce) {
  reset_with_active_pages(/*initial_pages=*/1);
  size_t driver_queries = 0;
  size_t allocator_queries = 0;
  pool_.free_memory_query_ = [this, &driver_queries] {
    ++driver_queries;
    return available_bytes();
  };
  pool_.allocator_memory_query_ = [this, &allocator_queries] {
    ++allocator_queries;
    return allocator_stats_;
  };
  allocator_stats_ = AllocatorMemoryStats{4 * kPageSize, 4 * kPageSize};
  free_bytes_ = -1;
  pool_.observe_execution_memory();
  EXPECT_EQ(driver_queries, 1);
  EXPECT_EQ(allocator_queries, 1);
  // Allocator peaks remain useful even when the driver query fails.
  allocator_stats_ = AllocatorMemoryStats{0, 0};
  free_bytes_ = 6 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 2);
  EXPECT_EQ(driver_queries, 2);
  EXPECT_EQ(allocator_queries, 2);
}

TEST_F(PhysicalPagePoolTest, AdmissionRetainsPeakWithNoDriverMemoryAvailable) {
  reset_with_active_pages(/*initial_pages=*/1);
  allocator_stats_ = AllocatorMemoryStats{0, 4 * kPageSize};
  free_bytes_ = 0;
  EXPECT_EQ(pool_.num_allocatable(), 0);
  allocator_stats_ = AllocatorMemoryStats{0, 0};
  free_bytes_ = 6 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 2);
}

TEST_F(PhysicalPagePoolTest, FailedDriverGrowthQueryStillRetainsAllocatorPeak) {
  reset_with_active_pages(/*initial_pages=*/1);
  allocator_stats_ = AllocatorMemoryStats{0, 4 * kPageSize};
  free_bytes_ = -1;
  EXPECT_EQ(pool_.get(), nullptr);
  EXPECT_EQ(pool_.num_active(), 1);
  EXPECT_EQ(allocation_attempts_, 0);
  allocator_stats_ = AllocatorMemoryStats{0, 0};
  free_bytes_ = 6 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 2);
}

TEST_F(PhysicalPagePoolTest, FullArenaAdmissionRetainsPeakBeforeTrimming) {
  allocator_stats_ = AllocatorMemoryStats{0, 0};
  auto pages = pool_.batch_get(kCapacity);
  ASSERT_EQ(pages.size(), kCapacity);
  allocator_stats_ = AllocatorMemoryStats{0, 4 * kPageSize};
  EXPECT_EQ(pool_.num_allocatable(), 0);
  pool_.batch_put(pages);
  EXPECT_EQ(pool_.trim_idle(), kCapacity);
  allocator_stats_ = AllocatorMemoryStats{0, 0};
  free_bytes_ = 6 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 2);
}

TEST_F(PhysicalPagePoolTest, PostAllocationBudgetRejectsRacingAllocatorGrowth) {
  reset_with_active_pages(/*initial_pages=*/1);
  size_t driver_queries = 0;
  allocator_stats_ = AllocatorMemoryStats{2 * kPageSize, 4 * kPageSize};
  free_bytes_ = 6 * kPageSize;
  pool_.free_memory_query_ = [this, &driver_queries]() {
    const int64_t result = free_bytes_;
    if (++driver_queries == 1) {
      // Another allocator consumes memory between the two prechecks.
      allocator_stats_ = AllocatorMemoryStats{3 * kPageSize, 4 * kPageSize};
      free_bytes_ = 5 * kPageSize;
    }
    return result;
  };
  pool_.page_factory_ = [this](page_id_t page_id) {
    ++allocation_attempts_;
    free_bytes_ -= kPageSize;
    return pool_.make_page(page_id);
  };
  EXPECT_TRUE(pool_.batch_get(/*count=*/5).empty());
  EXPECT_EQ(allocation_attempts_, 5);
  EXPECT_EQ(driver_queries, 2);
  EXPECT_EQ(free_bytes_, 0);
  EXPECT_EQ(pool_.num_active(), 1);
  EXPECT_EQ(pool_.num_available(), 1);
  EXPECT_EQ(pool_.num_committed(), 0);
  for (const PhysicalPage* page : pool_.get_all_pages()) {
    EXPECT_EQ(page, nullptr);
  }
  // Stub handles do not return driver memory on destruction. The unpublished
  // ownership and activation checks above verify rollback independently.
}

TEST_F(PhysicalPagePoolTest, PostAllocationDriverFailurePublishesNoBacking) {
  reset_with_active_pages(/*initial_pages=*/1);
  pool_.page_factory_ = [this](page_id_t page_id) {
    ++allocation_attempts_;
    free_bytes_ = -1;
    return pool_.make_page(page_id);
  };
  EXPECT_TRUE(pool_.batch_get(/*count=*/2).empty());
  EXPECT_EQ(allocation_attempts_, 2);
  EXPECT_EQ(pool_.num_active(), 1);
  EXPECT_EQ(pool_.num_available(), 1);
  EXPECT_EQ(pool_.num_committed(), 0);
}

TEST_F(PhysicalPagePoolTest, PostAllocationUsesConservativeAllocatorSnapshots) {
  reset_with_active_pages(/*initial_pages=*/1);
  size_t driver_queries = 0;
  allocator_stats_ = AllocatorMemoryStats{0, 0};
  pool_.free_memory_query_ = [this, &driver_queries]() {
    const int64_t result = free_bytes_;
    if (++driver_queries == 2) {
      allocator_stats_ = AllocatorMemoryStats{4 * kPageSize, 4 * kPageSize};
    }
    return result;
  };
  pool_.page_factory_ = [this](page_id_t page_id) {
    ++allocation_attempts_;
    free_bytes_ = 3 * kPageSize;
    allocator_stats_ = AllocatorMemoryStats{0, 4 * kPageSize};
    return pool_.make_page(page_id);
  };
  EXPECT_EQ(pool_.get(), nullptr);
  EXPECT_EQ(allocation_attempts_, 1);
  EXPECT_EQ(pool_.num_active(), 1);
  EXPECT_EQ(pool_.num_committed(), 0);
}

TEST_F(PhysicalPagePoolTest, PostAllocationPreservesFallbackRecoveryBudget) {
  reset_with_active_pages(/*initial_pages=*/1);
  free_bytes_ = 4 * kPageSize;
  pool_.observe_execution_memory();
  free_bytes_ = 6 * kPageSize;
  pool_.page_factory_ = [this](page_id_t page_id) {
    ++allocation_attempts_;
    free_bytes_ -= kPageSize;
    return pool_.make_page(page_id);
  };
  auto pages = pool_.batch_get(/*count=*/4);
  ASSERT_EQ(pages.size(), 4);
  EXPECT_EQ(free_bytes_, 2 * kPageSize);
  EXPECT_EQ(pool_.num_active(), 4);
  EXPECT_EQ(pool_.num_committed(), 4);
  pool_.batch_put(pages);
}

TEST_F(PhysicalPagePoolTest,
       FailedArenaGrowthLeavesActivationAndOwnershipIntact) {
  reset_with_active_pages(/*initial_pages=*/1);
  auto page = pool_.get();
  ASSERT_NE(page, nullptr);
  const PhysicalPage* original = page.get();
  fail_on_attempt_ = allocation_attempts_ + 2;
  EXPECT_TRUE(pool_.batch_get(/*count=*/3).empty());
  EXPECT_EQ(pool_.num_active(), 1);
  EXPECT_EQ(pool_.num_available(), 0);
  EXPECT_EQ(pool_.num_committed(), 1);
  EXPECT_EQ(pool_.get_all_pages()[0], original);
  EXPECT_EQ(pool_.get_all_pages()[1], nullptr);
  pool_.put(std::move(page));
  fail_on_attempt_ = 0;
  now_ += std::chrono::milliseconds(250);
  auto pages = pool_.batch_get(/*count=*/3);
  ASSERT_EQ(pages.size(), 3);
  EXPECT_EQ(pages.front().get(), original);
  EXPECT_EQ(pool_.num_active(), 3);
  pool_.batch_put(pages);
}

TEST_F(PhysicalPagePoolTest, RejectsGrowthBeyondTheReservedArena) {
  reset_with_active_pages(/*initial_pages=*/1);
  auto pages = pool_.batch_get(kCapacity);
  ASSERT_EQ(pages.size(), kCapacity);
  EXPECT_EQ(pool_.num_active(), kCapacity);
  EXPECT_EQ(pool_.num_allocatable(), 0);
  EXPECT_EQ(pool_.get(), nullptr);
  EXPECT_EQ(pool_.allocate_contiguous_from_right(/*count=*/1), -1);
  EXPECT_TRUE(pool_.allocate_pages_from_right(/*count=*/1).empty());
  pool_.batch_put(pages);
}

TEST_F(PhysicalPagePoolTest, WeightGrowthUsesStableIdsAtTheRightArenaBoundary) {
  reset_with_active_pages(/*initial_pages=*/2);
  auto page = pool_.get();
  ASSERT_NE(page, nullptr);
  EXPECT_EQ(page->page_id(), 0);
  const page_id_t start = pool_.allocate_contiguous_from_right(/*count=*/2);
  ASSERT_EQ(start, 4);
  EXPECT_EQ(pool_.num_active(), 4);
  EXPECT_EQ(pool_.num_available(), 1);
  EXPECT_EQ(pool_.num_committed(), 3);
  const auto ids = pool_.allocate_pages_from_right(/*count=*/2);
  ASSERT_EQ(ids, std::vector<page_id_t>({3, 2}));
  EXPECT_EQ(pool_.num_active(), kCapacity);
  EXPECT_EQ(pool_.num_available(), 1);
  EXPECT_EQ(pool_.num_allocatable(), 1);
  pool_.release_reserved_pages(ids);
  pool_.release_reserved_pages({start, start + 1});
  pool_.put(std::move(page));
  EXPECT_EQ(pool_.num_available(), kCapacity);
  EXPECT_EQ(pool_.trim_idle(), 5);
}

TEST_F(PhysicalPagePoolTest, FailedWeightGrowthDoesNotActivateRightHandSlots) {
  reset_with_active_pages(/*initial_pages=*/1);
  fail_on_attempt_ = 2;
  EXPECT_EQ(pool_.allocate_contiguous_from_right(/*count=*/3), -1);
  EXPECT_EQ(pool_.num_active(), 1);
  EXPECT_EQ(pool_.num_available(), 1);
  EXPECT_EQ(pool_.num_committed(), 0);
  fail_on_attempt_ = allocation_attempts_ + 2;
  now_ += std::chrono::milliseconds(250);
  EXPECT_TRUE(pool_.allocate_pages_from_right(/*count=*/3).empty());
  EXPECT_EQ(pool_.num_active(), 1);
  EXPECT_EQ(pool_.num_available(), 1);
  EXPECT_EQ(pool_.num_committed(), 0);
}

TEST_F(PhysicalPagePoolTest,
       GrowthReserveAndExecutionHeadroomUseTheLargerLimit) {
  reset_with_active_pages(/*initial_pages=*/1);
  pool_.set_growth_reserve(2 * kPageSize);
  pool_.set_allocation_headroom(kPageSize);
  free_bytes_ = 4 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 2);
  EXPECT_TRUE(pool_.batch_get(/*count=*/3).empty());
  EXPECT_EQ(pool_.num_active(), 1);
  EXPECT_EQ(allocation_attempts_, 0);
  auto pages = pool_.batch_get(/*count=*/2);
  ASSERT_EQ(pages.size(), 2);
  pool_.batch_put(pages);
  free_bytes_ = 0;
  EXPECT_EQ(pool_.num_allocatable(), 2);
  pages = pool_.batch_get(/*count=*/2);
  ASSERT_EQ(pages.size(), 2);
  pool_.batch_put(pages);
  free_bytes_ = 4 * kPageSize;
  pool_.set_allocation_headroom(3 * kPageSize);
  EXPECT_EQ(pool_.num_allocatable(), 3);
  EXPECT_TRUE(pool_.batch_get(/*count=*/4).empty());
  EXPECT_EQ(pool_.num_active(), 2);
  EXPECT_EQ(pool_.num_committed(), 2);
}

TEST_F(PhysicalPagePoolTest, PhysicalGrowthUsesLiveBudgetIndependentOfRatio) {
  const VmmArenaCapacity capacity = calculate_vmm_arena_capacity(
      /*available_memory=*/16 * kPageSize,
      /*total_memory=*/32 * kPageSize,
      /*max_memory_utilization=*/0.75,
      /*lazy=*/true,
      /*max_cache_size=*/0);
  ASSERT_TRUE(pool_.reset());
  init_pool(capacity.maximum_bytes / kPageSize,
            capacity.initial_bytes / kPageSize);
  pool_.set_growth_reserve(capacity.growth_memory_reserve_bytes);
  pool_.set_allocation_headroom(2 * kPageSize);
  pool_.page_factory_ = [this](page_id_t page_id) {
    ++allocation_attempts_;
    free_bytes_ -= kPageSize;
    return pool_.make_page(page_id);
  };

  // Resident execution cache already reduces live free memory.
  allocator_stats_ = AllocatorMemoryStats{10 * kPageSize, 10 * kPageSize};
  free_bytes_ = 6 * kPageSize;
  pool_.observe_execution_memory();
  auto pages = pool_.batch_get(/*count=*/4);
  ASSERT_EQ(pages.size(), 4);
  EXPECT_EQ(free_bytes_, 2 * kPageSize);

  // Released execution cache must remain recoverable alongside explicit
  // headroom, even though the ratio does not constrain live free bytes.
  allocator_stats_ = AllocatorMemoryStats{6 * kPageSize, 10 * kPageSize};
  free_bytes_ = 6 * kPageSize;
  EXPECT_TRUE(pool_.batch_get(/*count=*/1).empty());
  EXPECT_EQ(allocation_attempts_, 4);
  free_bytes_ += kPageSize;
  auto growth_pages = pool_.batch_get(/*count=*/1);
  ASSERT_EQ(growth_pages.size(), 1);
  EXPECT_EQ(free_bytes_, 6 * kPageSize);
  pool_.batch_put(growth_pages);
  pool_.batch_put(pages);
}

TEST_F(PhysicalPagePoolTest, MapsPaddingPagesAfterPersistentStateAllocation) {
  constexpr int64_t kAvailableBytes = 100 * kPageSize;
  constexpr int64_t kResidentStateBytes = 60 * kPageSize;
  constexpr size_t kPaddingPages = 34;
  const VmmArenaCapacity capacity =
      calculate_vmm_arena_capacity(kAvailableBytes,
                                   /*total_memory=*/200 * kPageSize,
                                   /*max_memory_utilization=*/0.0,
                                   /*lazy=*/true,
                                   /*max_cache_size=*/0,
                                   /*reserved_memory_bytes=*/0,
                                   kResidentStateBytes);
  ASSERT_TRUE(pool_.reset());
  init_pool(capacity.maximum_bytes / kPageSize,
            capacity.initial_bytes / kPageSize);
  pool_.set_growth_reserve(capacity.growth_memory_reserve_bytes);
  // CONV/SSM tensors become resident before the first padding page group.
  free_bytes_ = kAvailableBytes - kResidentStateBytes;
  pool_.page_factory_ = [this](page_id_t page_id) {
    free_bytes_ -= kPageSize;
    return pool_.make_page(page_id);
  };

  auto pages = pool_.batch_get(kPaddingPages);
  ASSERT_EQ(pages.size(), kPaddingPages);
  EXPECT_EQ(pool_.num_committed(), kPaddingPages);
  EXPECT_EQ(free_bytes_, 6 * kPageSize);
  pool_.batch_put(pages);
}

TEST_F(PhysicalPagePoolTest, PartialAllocationFailurePublishesNoBacking) {
  fail_on_attempt_ = 2;
  EXPECT_TRUE(pool_.batch_get(/*count=*/3).empty());
  EXPECT_EQ(allocation_attempts_, 2);
  EXPECT_EQ(pool_.num_available(), kCapacity);
  EXPECT_EQ(pool_.num_committed(), 0);
  for (const PhysicalPage* page : pool_.get_all_pages()) {
    EXPECT_EQ(page, nullptr);
  }
  fail_on_attempt_ = 0;
  EXPECT_TRUE(pool_.batch_get(/*count=*/3).empty());
  EXPECT_EQ(allocation_attempts_, 2);
  now_ += std::chrono::milliseconds(250);
  auto pages = pool_.batch_get(/*count=*/3);
  ASSERT_EQ(pages.size(), 3);
  EXPECT_EQ(pages.front()->page_id(), 0);
  EXPECT_EQ(pool_.num_committed(), 3);
  pool_.batch_put(pages);
}

TEST_F(PhysicalPagePoolTest, FailedGrowthPreservesResidentBackingAndFreeSlots) {
  auto page = pool_.get();
  ASSERT_NE(page, nullptr);
  const PhysicalPage* original = page.get();
  pool_.put(std::move(page));
  fail_on_attempt_ = allocation_attempts_ + 2;
  EXPECT_TRUE(pool_.batch_get(/*count=*/3).empty());
  EXPECT_EQ(pool_.num_committed(), 1);
  EXPECT_EQ(pool_.num_available(), kCapacity);
  EXPECT_EQ(pool_.get_all_pages()[0], original);
  EXPECT_EQ(pool_.get_all_pages()[1], nullptr);
  const size_t attempts_after_failure = allocation_attempts_;
  free_bytes_ = 0;
  EXPECT_EQ(pool_.num_allocatable(), 1);
  page = pool_.get();
  ASSERT_NE(page, nullptr);
  EXPECT_EQ(page.get(), original);
  pool_.put(std::move(page));
  free_bytes_ = kCapacity * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 1);
  EXPECT_EQ(pool_.batch_get_with_reason(/*count=*/2).failure_reason,
            PhysicalPagePoolFailureReason::GROWTH_BACKOFF);
  EXPECT_EQ(allocation_attempts_, attempts_after_failure);
}

TEST_F(PhysicalPagePoolTest,
       GrowthFailuresBackOffExponentiallyWithoutBlocking) {
  const std::vector<std::chrono::milliseconds> delays = {
      std::chrono::milliseconds(250),
      std::chrono::milliseconds(500),
      std::chrono::milliseconds(1000),
      std::chrono::milliseconds(2000),
      std::chrono::milliseconds(4000),
      std::chrono::milliseconds(4000)};
  for (const std::chrono::milliseconds delay : delays) {
    fail_on_attempt_ = allocation_attempts_ + 1;
    EXPECT_EQ(pool_.batch_get_with_reason(/*count=*/1).failure_reason,
              PhysicalPagePoolFailureReason::PHYSICAL_PAGE_CREATION);
    EXPECT_EQ(allocation_attempts_, fail_on_attempt_);
    now_ += delay - std::chrono::milliseconds(1);
    EXPECT_EQ(pool_.num_allocatable(), 0);
    const PhysicalPageBatchResult result =
        pool_.batch_get_with_reason(/*count=*/1);
    EXPECT_EQ(result.failure_reason,
              PhysicalPagePoolFailureReason::GROWTH_BACKOFF);
    EXPECT_STREQ(physical_page_pool_failure_reason_name(result.failure_reason),
                 "growth_backoff");
    EXPECT_EQ(allocation_attempts_, fail_on_attempt_);
    now_ += std::chrono::milliseconds(1);
    EXPECT_EQ(pool_.num_allocatable(), kCapacity);
  }
  fail_on_attempt_ = 0;
  auto page = pool_.get();
  ASSERT_NE(page, nullptr);
  pool_.put(std::move(page));
}

TEST_F(PhysicalPagePoolTest, WholePageBudgetRecoveryAllowsAnEarlierProbe) {
  allocator_stats_ = AllocatorMemoryStats{};
  free_bytes_ = 2 * kPageSize;
  fail_on_attempt_ = 1;
  EXPECT_EQ(pool_.batch_get_with_reason(/*count=*/1).failure_reason,
            PhysicalPagePoolFailureReason::PHYSICAL_PAGE_CREATION);
  free_bytes_ += kPageSize - 1;
  EXPECT_EQ(pool_.num_allocatable(), 0);
  EXPECT_EQ(pool_.batch_get_with_reason(/*count=*/1).failure_reason,
            PhysicalPagePoolFailureReason::GROWTH_BACKOFF);
  EXPECT_EQ(allocation_attempts_, 1);
  ++free_bytes_;
  EXPECT_EQ(pool_.num_allocatable(), 3);
  EXPECT_EQ(pool_.num_allocatable(), 3);
  fail_on_attempt_ = 2;
  EXPECT_EQ(pool_.batch_get_with_reason(/*count=*/1).failure_reason,
            PhysicalPagePoolFailureReason::PHYSICAL_PAGE_CREATION);
  EXPECT_EQ(allocation_attempts_, 2);
  free_bytes_ = kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 0);
  EXPECT_EQ(pool_.batch_get_with_reason(/*count=*/1).failure_reason,
            PhysicalPagePoolFailureReason::GROWTH_BACKOFF);
  EXPECT_EQ(allocation_attempts_, 2);
  free_bytes_ = 3 * kPageSize;
  EXPECT_EQ(pool_.batch_get_with_reason(/*count=*/1).failure_reason,
            PhysicalPagePoolFailureReason::GROWTH_BACKOFF);
  EXPECT_EQ(allocation_attempts_, 2);
  now_ += std::chrono::milliseconds(500);
  auto page = pool_.get();
  ASSERT_NE(page, nullptr);
  pool_.put(std::move(page));
}

TEST_F(PhysicalPagePoolTest, PartialRollbackDoesNotCountAsBudgetRecovery) {
  free_bytes_ = 3 * kPageSize;
  pool_.page_factory_ = [this](page_id_t page_id) {
    ++allocation_attempts_;
    if (allocation_attempts_ == 2) {
      now_ += std::chrono::seconds(1);
      return std::unique_ptr<PhysicalPage>{};
    }
    free_bytes_ -= kPageSize;
    return pool_.make_page(page_id);
  };
  EXPECT_TRUE(pool_.batch_get(/*count=*/3).empty());
  EXPECT_EQ(allocation_attempts_, 2);
  EXPECT_EQ(pool_.num_committed(), 0);
  free_bytes_ = 3 * kPageSize;
  use_default_page_factory();
  now_ += std::chrono::milliseconds(249);
  EXPECT_EQ(pool_.num_allocatable(), 0);
  EXPECT_EQ(pool_.batch_get_with_reason(/*count=*/3).failure_reason,
            PhysicalPagePoolFailureReason::GROWTH_BACKOFF);
  EXPECT_EQ(allocation_attempts_, 2);
  now_ += std::chrono::milliseconds(1);
  auto pages = pool_.batch_get(/*count=*/3);
  ASSERT_EQ(pages.size(), 3);
  pool_.batch_put(pages);
}

TEST_F(PhysicalPagePoolTest, SuccessfulGrowthResetsTheFailureDelay) {
  fail_on_attempt_ = 1;
  EXPECT_TRUE(pool_.batch_get(/*count=*/1).empty());
  now_ += std::chrono::milliseconds(250);
  fail_on_attempt_ = 2;
  EXPECT_TRUE(pool_.batch_get(/*count=*/1).empty());
  now_ += std::chrono::milliseconds(500);
  auto page = pool_.get();
  ASSERT_NE(page, nullptr);
  fail_on_attempt_ = allocation_attempts_ + 1;
  EXPECT_TRUE(pool_.batch_get(/*count=*/1).empty());
  EXPECT_EQ(pool_.num_allocatable(), 0);
  now_ += std::chrono::milliseconds(250);
  auto next_page = pool_.get();
  ASSERT_NE(next_page, nullptr);
  pool_.put(std::move(page));
  pool_.put(std::move(next_page));
}

TEST_F(PhysicalPagePoolTest, ResetClearsGrowthBackoff) {
  fail_on_attempt_ = 1;
  EXPECT_TRUE(pool_.batch_get(/*count=*/1).empty());
  EXPECT_EQ(pool_.num_allocatable(), 0);
  reset_with_active_pages(kCapacity);
  EXPECT_EQ(pool_.num_allocatable(), kCapacity);
  auto page = pool_.get();
  ASSERT_NE(page, nullptr);
  pool_.put(std::move(page));
}

TEST_F(PhysicalPagePoolTest,
       HeadroomChecksGrowthWithoutChargingIdlePagesAgain) {
  pool_.set_allocation_headroom(kPageSize);
  free_bytes_ = 3 * kPageSize - 1;
  EXPECT_EQ(pool_.num_allocatable(), 1);
  EXPECT_TRUE(pool_.batch_get(/*count=*/2).empty());
  EXPECT_EQ(allocation_attempts_, 0);
  free_bytes_ = 3 * kPageSize;
  auto pages = pool_.batch_get(/*count=*/2);
  ASSERT_EQ(pages.size(), 2);
  pool_.batch_put(pages);
  free_bytes_ = 0;
  EXPECT_EQ(pool_.num_allocatable(), 2);
  pages = pool_.batch_get(/*count=*/2);
  EXPECT_EQ(pages.size(), 2);
  pool_.batch_put(pages);
  pool_.set_allocation_headroom(std::numeric_limits<size_t>::max());
  EXPECT_TRUE(pool_.batch_get(/*count=*/3).empty());
  EXPECT_EQ(pool_.num_committed(), 2);
}

TEST_F(PhysicalPagePoolTest,
       ExecutionWatermarkAvoidsChargingResidentCachesTwice) {
  free_bytes_ = 3 * kPageSize;
  pool_.observe_execution_memory();
  free_bytes_ = 6 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 3);
  EXPECT_TRUE(pool_.batch_get(/*count=*/4).empty());
  auto pages = pool_.batch_get(/*count=*/2);
  ASSERT_EQ(pages.size(), 2);
  // KV growth reduces free bytes but does not increase execution reserve.
  free_bytes_ = 4 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 1);
  // Resident workspace already reduces free bytes; do not charge it twice.
  free_bytes_ = kPageSize;
  pool_.observe_execution_memory();
  EXPECT_EQ(pool_.num_allocatable(), 1);
  pool_.batch_put(pages);
  EXPECT_EQ(pool_.num_allocatable(), 3);
  free_bytes_ = 4 * kPageSize;
  EXPECT_EQ(pool_.num_allocatable(), 3);
  pool_.set_allocation_headroom(kPageSize);
  EXPECT_EQ(pool_.num_allocatable(), 2);
}

TEST_F(PhysicalPagePoolTest, TrimmingKeepsLiveIdsAndConfiguredIdleBacking) {
  auto pages = pool_.batch_get(/*count=*/4);
  ASSERT_EQ(pages.size(), 4);
  const page_id_t active_id = pages.front()->page_id();
  const PhysicalPage* active_ptr = pages.front().get();
  for (size_t i = 1; i < pages.size(); ++i) {
    pool_.put(std::move(pages[i]));
  }
  EXPECT_EQ(pool_.trim_idle(/*keep_pages=*/1), 2);
  EXPECT_EQ(pool_.num_total(), kCapacity);
  EXPECT_EQ(pool_.num_committed(), 2);
  EXPECT_EQ(pages.front()->page_id(), active_id);
  EXPECT_EQ(pages.front().get(), active_ptr);
  EXPECT_FALSE(pool_.reset());
  pool_.batch_put(pages);
  EXPECT_EQ(pool_.trim_idle(/*keep_pages=*/0), 2);
  EXPECT_EQ(pool_.num_committed(), 0);
  EXPECT_EQ(pool_.num_available(), kCapacity);
}

TEST_F(PhysicalPagePoolTest, WeightReservationsPinBackingUntilReleased) {
  const page_id_t start = pool_.allocate_contiguous_from_right(/*count=*/2);
  ASSERT_EQ(start, static_cast<page_id_t>(kCapacity - 2));
  auto kv_page = pool_.get();
  ASSERT_NE(kv_page, nullptr);
  pool_.put(std::move(kv_page));
  EXPECT_EQ(pool_.trim_idle(/*keep_pages=*/0), 1);
  EXPECT_EQ(pool_.num_committed(), 2);
  EXPECT_EQ(pool_.num_available(), kCapacity - 2);
  pool_.release_reserved_pages({start, start + 1});
  free_bytes_ = 0;
  EXPECT_EQ(pool_.num_allocatable(), 2);
  // Returned resident weight slots must be reused before empty logical slots.
  auto pages = pool_.batch_get(/*count=*/2);
  ASSERT_EQ(pages.size(), 2);
  EXPECT_GE(pages.front()->page_id(), start);
  pool_.batch_put(pages);
  EXPECT_EQ(pool_.trim_idle(/*keep_pages=*/0), 2);
}

TEST_F(PhysicalPagePoolTest, FailedWeightReservationLeavesNoPinnedSlots) {
  fail_on_attempt_ = 2;
  EXPECT_EQ(pool_.allocate_contiguous_from_right(/*count=*/3), -1);
  EXPECT_EQ(pool_.num_committed(), 0);
  EXPECT_EQ(pool_.num_available(), kCapacity);
  fail_on_attempt_ = allocation_attempts_ + 2;
  now_ += std::chrono::milliseconds(250);
  EXPECT_TRUE(pool_.allocate_pages_from_right(/*count=*/3).empty());
  EXPECT_EQ(pool_.num_committed(), 0);
  EXPECT_EQ(pool_.num_available(), kCapacity);
}

TEST_F(PhysicalPagePoolTest, RejectsFragmentedContiguousAllocation) {
  auto pages = pool_.batch_get(kCapacity);
  ASSERT_EQ(pages.size(), kCapacity);

  std::vector<std::unique_ptr<PhysicalPage>> held_pages;
  held_pages.reserve(3);
  for (size_t i = 0; i < pages.size(); ++i) {
    if (i % 2 == 0) {
      held_pages.emplace_back(std::move(pages[i]));
    } else {
      pool_.put(std::move(pages[i]));
    }
  }

  EXPECT_EQ(pool_.num_available(), 3);
  EXPECT_EQ(pool_.allocate_contiguous_from_right(/*count=*/2), -1);
  EXPECT_EQ(pool_.num_available(), 3);

  pool_.batch_put(held_pages);
  EXPECT_EQ(pool_.num_available(), kCapacity);
}

TEST_F(PhysicalPagePoolTest, ConcurrentGrowthRechecksMemoryUnderOnePoolLock) {
  std::atomic<int64_t> free_bytes(3 * kPageSize);
  pool_.free_memory_query_ = [&free_bytes]() { return free_bytes.load(); };
  pool_.page_factory_ = [this, &free_bytes](page_id_t page_id) {
    free_bytes.fetch_sub(kPageSize);
    return pool_.make_page(page_id);
  };
  std::vector<std::unique_ptr<PhysicalPage>> first;
  std::vector<std::unique_ptr<PhysicalPage>> second;
  std::thread first_thread([&]() { first = pool_.batch_get(/*count=*/2); });
  std::thread second_thread([&]() { second = pool_.batch_get(/*count=*/2); });
  first_thread.join();
  second_thread.join();
  EXPECT_EQ(first.size() + second.size(), 2);
  EXPECT_EQ(pool_.num_committed(), 2);
  EXPECT_EQ(pool_.num_available(), kCapacity - 2);
  pool_.batch_put(first);
  pool_.batch_put(second);
}

}  // namespace
}  // namespace xllm

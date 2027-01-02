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

#include "core/runtime/worker_memory_resources.h"

#include <acl/acl.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/framework/allocator/global_virtual_memory_region.h"
#include "core/framework/allocator/virtual_memory/physical_page_pool.h"
#include "core/platform/stream.h"
#include "tests/core/framework/allocator/virtual_memory_test_utils.h"
#include "tests/npu_test_environment.h"

namespace xllm {

class WorkerMemoryResourcesTestPeer final {
 public:
  static void release_resources() {
    WorkerMemoryResources::get_instance().destroy();
  }
};

namespace {

constexpr char kModelId[] = "virtual-memory-kv-regression";
constexpr size_t kPoolPages = 10;

class WorkerMemoryEnvironment final : public ::testing::Environment {
 public:
  void SetUp() override {
    testing::init_npu_test_runtime();
    google::InitGoogleLogging("worker_memory_resources_test");
  }

  void TearDown() override {
    testing::finalize_npu_test_runtime();
    google::ShutdownGoogleLogging();
  }
};

::testing::Environment* const kEnvironment =
    ::testing::AddGlobalTestEnvironment(new WorkerMemoryEnvironment);

class WorkerMemoryResourcesTest : public ::testing::Test {
 protected:
  void SetUp() override {
    uint32_t device_count = 0;
    ASSERT_EQ(aclrtGetDeviceCount(&device_count), ACL_SUCCESS);
    if (device_count == 0) {
      GTEST_SKIP() << "No NPU device available";
    }
    ASSERT_EQ(aclrtSetDevice(/*device_id=*/0), ACL_SUCCESS);

    const torch::Device device("npu:0");
    WorkerMemoryResources::get_instance().init(device);
    auto& pool = PhysicalPagePool::get_instance();
    const size_t page_size = vmm::get_recommended_granularity(device.index());
    pool.init(device, kPoolPages, page_size);
    GlobalVirtualMemoryRegion::get_instance().init(device);
    resources_initialized_ = true;
    ASSERT_TRUE(GlobalVirtualMemoryRegion::get_instance().is_initialized());
    ASSERT_EQ(pool.num_available(), kPoolPages);
  }

  void TearDown() override {
    if (!resources_initialized_) {
      return;
    }
    auto& pool = PhysicalPagePool::get_instance();
    pool.release_reserved_pages(blocking_page_ids_);
    WorkerMemoryResourcesTestPeer::release_resources();
    VirtualMemoryTestPeer::release_resources();
  }

  void create_state(const std::string& model_id, CacheNamespace ns) {
    auto& pool = PhysicalPagePool::get_instance();
    auto& registry = WorkerMemoryResources::get_instance().kv_cache_memory();
    for (const auto role : {KVCacheTensorRole::CONV, KVCacheTensorRole::SSM}) {
      registry.create_tensors(model_id,
                              {ns, 1},
                              role,
                              {4, static_cast<int64_t>(pool.page_size() / 2)},
                              torch::kUInt8,
                              /*num_layers=*/1,
                              /*layer_owned=*/{});
    }
  }

  bool resources_initialized_ = false;
  std::vector<page_id_t> blocking_page_ids_;
};

TEST_F(WorkerMemoryResourcesTest, BlockAbortPreservesLiveAndReusedPages) {
  auto& resources = WorkerMemoryResources::get_instance();
  auto& registry = resources.kv_cache_memory();
  auto& pool = PhysicalPagePool::get_instance();
  const VmmKVPartition target{};
  const VmmKVPartition draft{CacheNamespace::SPEC_DRAFT, 0};
  for (const auto partition : {target, draft}) {
    registry.create_tensors(kModelId,
                            partition,
                            KVCacheTensorRole::KEY,
                            {4, static_cast<int64_t>(pool.page_size() / 2)},
                            torch::kUInt8,
                            1,
                            {});
  }
  const VmmKVBlocks base{{target, {0}}};
  ASSERT_TRUE(resources.prepare_kv_blocks(
      /*transaction_id=*/1, kModelId, base, /*expected_pages=*/1));
  ASSERT_TRUE(resources.commit_kv_mapping(/*transaction_id=*/1));
  const VmmKVBlocks shared{{target, {1}}};
  EXPECT_EQ(resources.count_missing_pages(kModelId, shared), 0u);
  ASSERT_TRUE(resources.prepare_kv_blocks(
      /*transaction_id=*/2, kModelId, shared, /*expected_pages=*/0));
  ASSERT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/2));
  EXPECT_EQ(resources.count_missing_pages(kModelId, shared), 0u);
  EXPECT_EQ(pool.num_available(), kPoolPages - 1);

  const VmmKVBlocks batch{{target, {1, 2}}, {draft, {2}}};
  ASSERT_EQ(resources.count_missing_pages(kModelId, batch), 2u);
  ASSERT_TRUE(resources.prepare_kv_blocks(
      /*transaction_id=*/3, kModelId, batch, /*expected_pages=*/2));
  EXPECT_TRUE(resources.prepare_kv_blocks(
      /*transaction_id=*/3, kModelId, batch, /*expected_pages=*/2));
  EXPECT_FALSE(resources.prepare_kv_blocks(
      /*transaction_id=*/3, kModelId, batch, /*expected_pages=*/1));
  ASSERT_TRUE(resources.commit_kv_mapping(/*transaction_id=*/3));
  // A normally released draft ID may have been reused before a late abort.
  ASSERT_EQ(resources.unmap_kv_blocks(kModelId, {{draft, {2}}}), 1u);
  ASSERT_TRUE(registry.map_blocks(kModelId, draft, {2}));
  ASSERT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/3));
  EXPECT_EQ(pool.num_available(), kPoolPages - 2);
  EXPECT_EQ(resources.unmap_kv_blocks(kModelId, {{draft, {2}}, {target, {0}}}),
            2u);
  EXPECT_EQ(pool.num_available(), kPoolPages);
}

TEST_F(WorkerMemoryResourcesTest, BlockAbortReleasesAllBoundStatePartitions) {
  auto& resources = WorkerMemoryResources::get_instance();
  auto& registry = resources.kv_cache_memory();
  auto& pool = PhysicalPagePool::get_instance();
  create_state(kModelId, CacheNamespace::MAIN);
  create_state("draft", CacheNamespace::SPEC_DRAFT);
  ASSERT_TRUE(registry.bind_mapping_group(kModelId, {kModelId, "draft"}));

  const VmmKVPartition state{CacheNamespace::MAIN, 1};
  const VmmKVBlocks padding{{state, {0}}};
  ASSERT_TRUE(resources.prepare_kv_blocks(
      /*transaction_id=*/1, kModelId, padding, /*expected_pages=*/4));
  ASSERT_TRUE(resources.commit_kv_mapping(/*transaction_id=*/1));

  // Slot 1 shares padding's pages. Slot 2 needs new pages in both members.
  const VmmKVBlocks growth{{state, {1}}, {state, {1, 2}}};
  ASSERT_EQ(resources.count_missing_pages(kModelId, growth), 4u);
  ASSERT_TRUE(resources.prepare_kv_blocks(
      /*transaction_id=*/2, kModelId, growth, /*expected_pages=*/4));
  EXPECT_EQ(pool.num_available(), kPoolPages - 8);
  ASSERT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/2));
  EXPECT_EQ(resources.count_missing_pages(kModelId, growth), 4u);
  EXPECT_EQ(pool.num_available(), kPoolPages - 4);
  EXPECT_EQ(resources.unmap_kv_blocks(kModelId, padding), 4u);
  EXPECT_EQ(pool.num_available(), kPoolPages);
}

TEST_F(WorkerMemoryResourcesTest, PaddingWaitAllowsOtherModelsToProgress) {
  using namespace std::chrono_literals;
  auto& resources = WorkerMemoryResources::get_instance();
  auto& pool = PhysicalPagePool::get_instance();
  const VmmKVPartition state{CacheNamespace::MAIN, 1};
  const VmmKVBlocks padding{{state, {0}}};
  create_state(kModelId, CacheNamespace::MAIN);
  create_state("peer", CacheNamespace::MAIN);
  // Releasing slot 2 while slot 3 is live requires no device unmap.
  ASSERT_TRUE(resources.kv_cache_memory().map_blocks("peer", state, {2, 3}));
  ASSERT_EQ(pool.num_available(), kPoolPages - 2);

  Stream stream(resources.device());
  std::promise<void> release;
  auto gate = release.get_future();
  ASSERT_EQ(aclrtLaunchHostFunc(
                stream.get_stream()->stream(),
                [](void* data) {
                  static_cast<std::future<void>*>(data)->wait_for(10s);
                },
                &gate),
            ACL_SUCCESS);
  auto prepare = std::async(std::launch::async, [&] {
    auto guard = stream.set_stream_guard();
    return resources.prepare_kv_blocks(1, kModelId, padding, 2);
  });
  // Observe the reservation independently of both locks before probing them.
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (pool.num_available() != kPoolPages - 4 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  EXPECT_EQ(pool.num_available(), kPoolPages - 4);
  auto commit = std::async(std::launch::async,
                           [&] { return resources.commit_kv_mapping(1); });
  auto same_model = std::async(std::launch::async, [&] {
    return resources.count_missing_pages(kModelId, {{state, {1}}});
  });
  auto peer = std::async(std::launch::async, [&] {
    const VmmKVBlocks slot{{state, {2}}};
    return resources.unmap_kv_blocks("peer", slot) == 0u &&
           resources.count_missing_pages("peer", slot) == 0u;
  });
  const auto progress = peer.wait_for(2s);
  const auto early_commit = commit.wait_for(100ms);
  const auto early_quote = same_model.wait_for(0ms);
  const auto early_prepare = prepare.wait_for(0ms);
  release.set_value();
  EXPECT_TRUE(prepare.get());
  EXPECT_TRUE(commit.get());
  EXPECT_TRUE(peer.get());
  EXPECT_EQ(same_model.get(), 0u);
  EXPECT_EQ(stream.synchronize(), ACL_SUCCESS);
  EXPECT_EQ(progress, std::future_status::ready);
  EXPECT_EQ(early_prepare, std::future_status::timeout);
  EXPECT_EQ(early_commit, std::future_status::timeout);
  EXPECT_EQ(early_quote, std::future_status::timeout);
  EXPECT_TRUE(resources.abort_kv_mapping(1));
  EXPECT_EQ(resources.unmap_kv_blocks("peer", {{state, {3}}}), 2u);
  EXPECT_EQ(pool.num_available(), kPoolPages);
}

TEST_F(WorkerMemoryResourcesTest, KvShortageLeavesEveryLayerUnmapped) {
  auto& pool = PhysicalPagePool::get_instance();
  auto& allocator = WorkerMemoryResources::get_instance();
  const size_t page_size =
      GlobalVirtualMemoryRegion::get_instance().page_size();
  const std::vector<int64_t> dims = {static_cast<int64_t>(page_size)};
  const auto k_tensors = allocator.create_k_tensors(
      kModelId, dims, torch::kUInt8, /*num_layers=*/2);
  const auto v_tensors = allocator.create_v_tensors(
      kModelId, dims, torch::kUInt8, /*num_layers=*/2);
  ASSERT_EQ(k_tensors.size(), 2);
  ASSERT_EQ(v_tensors.size(), 2);
  blocking_page_ids_ = pool.allocate_pages_from_right(kPoolPages - 3);
  ASSERT_EQ(pool.num_available(), 3);

  EXPECT_FALSE(allocator.map_to_kv_tensors(kModelId, {/*offset=*/0}));
  EXPECT_EQ(pool.num_available(), 3);
  for (int64_t layer_id = 0; layer_id < 2; ++layer_id) {
    const auto offsets = allocator.get_global_offsets_for_block(
        kModelId, layer_id, /*block_id=*/0, page_size);
    EXPECT_EQ(offsets.first, std::numeric_limits<uint64_t>::max());
    EXPECT_EQ(offsets.second, std::numeric_limits<uint64_t>::max());
  }

  pool.release_reserved_pages(blocking_page_ids_);
  blocking_page_ids_.clear();
  ASSERT_TRUE(allocator.map_to_kv_tensors(kModelId, {/*offset=*/0}));
  EXPECT_EQ(pool.num_available(), kPoolPages - 4);
  ASSERT_TRUE(allocator.unmap_from_kv_tensors(kModelId, {/*offset=*/0}));
  EXPECT_EQ(pool.num_available(), kPoolPages);
}

TEST_F(WorkerMemoryResourcesTest,
       CommittedMappingRemainsReversibleUntilRetired) {
  auto& resources = WorkerMemoryResources::get_instance();
  auto& pool = PhysicalPagePool::get_instance();
  const size_t page_size = pool.page_size();
  const std::vector<int64_t> dims = {static_cast<int64_t>(2 * page_size)};
  const auto keys = resources.create_k_tensors(
      kModelId, dims, torch::kUInt8, /*num_layers=*/1);
  const auto values = resources.create_v_tensors(
      kModelId, dims, torch::kUInt8, /*num_layers=*/1);
  ASSERT_TRUE(resources.prepare_kv_mapping(
      /*transaction_id=*/1, kModelId, {/*offset=*/0}));
  EXPECT_EQ(pool.num_available(), kPoolPages - 2);
  ASSERT_TRUE(resources.prepare_kv_mapping(
      /*transaction_id=*/1, kModelId, {/*offset=*/0}));
  EXPECT_EQ(pool.num_available(), kPoolPages - 2);
  ASSERT_TRUE(resources.commit_kv_mapping(/*transaction_id=*/1));
  EXPECT_TRUE(resources.commit_kv_mapping(/*transaction_id=*/1));

  // A lost commit reply must still permit complete distributed rollback.
  ASSERT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/1));
  EXPECT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/1));
  EXPECT_EQ(pool.num_available(), kPoolPages);
  EXPECT_FALSE(resources.commit_kv_mapping(/*transaction_id=*/1));
  EXPECT_FALSE(resources.prepare_kv_mapping(
      /*transaction_id=*/1, kModelId, {/*offset=*/0}));
}

TEST_F(WorkerMemoryResourcesTest, AbortBeforePrepareBlocksDelayedRpc) {
  auto& resources = WorkerMemoryResources::get_instance();
  auto& pool = PhysicalPagePool::get_instance();
  const std::vector<int64_t> dims = {static_cast<int64_t>(pool.page_size())};
  const auto keys = resources.create_k_tensors(
      kModelId, dims, torch::kUInt8, /*num_layers=*/1);
  const auto values = resources.create_v_tensors(
      kModelId, dims, torch::kUInt8, /*num_layers=*/1);
  ASSERT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/42));
  EXPECT_FALSE(resources.prepare_kv_mapping(
      /*transaction_id=*/42, kModelId, {/*offset=*/0}));
  EXPECT_FALSE(resources.prepare_kv_mapping(
      /*transaction_id=*/7, kModelId, {/*offset=*/0}));
  EXPECT_EQ(pool.num_available(), kPoolPages);

  // DP routing may skip transaction numbers for this worker.
  ASSERT_TRUE(resources.prepare_kv_mapping(
      /*transaction_id=*/99, kModelId, {/*offset=*/0}));
  ASSERT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/99));
  EXPECT_EQ(pool.num_available(), kPoolPages);
}

TEST_F(WorkerMemoryResourcesTest, ExistingMappingsAreNeverOwnedByRollback) {
  auto& resources = WorkerMemoryResources::get_instance();
  auto& pool = PhysicalPagePool::get_instance();
  const size_t page_size = pool.page_size();
  const std::vector<int64_t> dims = {static_cast<int64_t>(2 * page_size)};
  const auto keys = resources.create_k_tensors(
      kModelId, dims, torch::kUInt8, /*num_layers=*/1);
  const auto values = resources.create_v_tensors(
      kModelId, dims, torch::kUInt8, /*num_layers=*/1);
  ASSERT_TRUE(resources.map_to_kv_tensors(kModelId, {/*offset=*/0}));
  const auto before = resources.get_global_offsets_for_block(
      kModelId, /*layer_id=*/0, /*block_id=*/0, page_size);
  ASSERT_NE(before.first, std::numeric_limits<uint64_t>::max());

  EXPECT_FALSE(resources.prepare_kv_mapping(
      /*transaction_id=*/1,
      kModelId,
      {/*offset=*/0, static_cast<offset_t>(page_size)}));
  ASSERT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/1));
  EXPECT_EQ(pool.num_available(), kPoolPages - 2);
  EXPECT_EQ(resources.get_global_offsets_for_block(
                kModelId, /*layer_id=*/0, /*block_id=*/0, page_size),
            before);
  ASSERT_TRUE(resources.unmap_from_kv_tensors(kModelId, {/*offset=*/0}));
}

TEST_F(WorkerMemoryResourcesTest, LateAbortCannotTouchNewerMappings) {
  auto& resources = WorkerMemoryResources::get_instance();
  auto& pool = PhysicalPagePool::get_instance();
  const size_t page_size = pool.page_size();
  const std::vector<int64_t> dims = {static_cast<int64_t>(2 * page_size)};
  const auto keys = resources.create_k_tensors(
      kModelId, dims, torch::kUInt8, /*num_layers=*/1);
  const auto values = resources.create_v_tensors(
      kModelId, dims, torch::kUInt8, /*num_layers=*/1);
  ASSERT_TRUE(resources.prepare_kv_mapping(
      /*transaction_id=*/1, kModelId, {/*offset=*/0}));
  ASSERT_TRUE(resources.commit_kv_mapping(/*transaction_id=*/1));
  ASSERT_TRUE(resources.prepare_kv_mapping(
      /*transaction_id=*/2, kModelId, {static_cast<offset_t>(page_size)}));
  ASSERT_TRUE(resources.commit_kv_mapping(/*transaction_id=*/2));
  EXPECT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/1));
  EXPECT_EQ(pool.num_available(), kPoolPages - 4);
  EXPECT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/2));
  EXPECT_EQ(pool.num_available(), kPoolPages - 2);
  ASSERT_TRUE(resources.unmap_from_kv_tensors(kModelId, {/*offset=*/0}));
}

TEST_F(WorkerMemoryResourcesTest, FailedPrepareDoesNotRetainPhysicalPages) {
  auto& resources = WorkerMemoryResources::get_instance();
  auto& pool = PhysicalPagePool::get_instance();
  const std::vector<int64_t> dims = {static_cast<int64_t>(pool.page_size())};
  const auto keys = resources.create_k_tensors(
      kModelId, dims, torch::kUInt8, /*num_layers=*/2);
  const auto values = resources.create_v_tensors(
      kModelId, dims, torch::kUInt8, /*num_layers=*/2);
  blocking_page_ids_ = pool.allocate_pages_from_right(kPoolPages - 3);
  EXPECT_FALSE(resources.prepare_kv_mapping(
      /*transaction_id=*/1, kModelId, {/*offset=*/0}));
  EXPECT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/1));
  EXPECT_EQ(pool.num_available(), 3);
}

TEST_F(WorkerMemoryResourcesTest, LateAbortPreservesNormallyRemappedKvPages) {
  auto& resources = WorkerMemoryResources::get_instance();
  auto& pool = PhysicalPagePool::get_instance();
  const size_t page_size = pool.page_size();
  const offset_t second_offset = static_cast<offset_t>(page_size);
  const std::vector<int64_t> dims{static_cast<int64_t>(2 * page_size)};
  resources.create_k_tensors(kModelId, dims, torch::kUInt8, /*num_layers=*/1);
  resources.create_v_tensors(kModelId, dims, torch::kUInt8, /*num_layers=*/1);
  ASSERT_TRUE(resources.prepare_kv_mapping(
      /*transaction_id=*/1, kModelId, {0, second_offset}));
  ASSERT_TRUE(resources.commit_kv_mapping(/*transaction_id=*/1));
  ASSERT_TRUE(resources.unmap_from_kv_tensors(kModelId, {0}));
  ASSERT_TRUE(resources.map_to_kv_tensors(kModelId, {0}));
  const auto reused = resources.get_global_offsets_for_block(
      kModelId, /*layer_id=*/0, /*block_id=*/0, page_size);

  ASSERT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/1));
  EXPECT_TRUE(resources.abort_kv_mapping(/*transaction_id=*/1));
  EXPECT_EQ(pool.num_available(), kPoolPages - 2);
  EXPECT_EQ(resources.get_global_offsets_for_block(
                kModelId, /*layer_id=*/0, /*block_id=*/0, page_size),
            reused);
  EXPECT_EQ(resources.get_global_offsets_for_block(
                kModelId, /*layer_id=*/0, /*block_id=*/1, page_size),
            std::make_pair(UINT64_MAX, UINT64_MAX));
  EXPECT_TRUE(resources.unmap_from_kv_tensors(kModelId, {0}));
}

TEST_F(WorkerMemoryResourcesTest, LateAbortPreservesReusedWeightModelName) {
  auto& resources = WorkerMemoryResources::get_instance();
  auto& pool = PhysicalPagePool::get_instance();
  ASSERT_TRUE(resources.prepare_weight_pages(
      /*transaction_id=*/1, kModelId, /*num_pages=*/2));
  ASSERT_TRUE(resources.commit_weight_pages(/*transaction_id=*/1));
  ASSERT_EQ(resources.free_weight(kModelId), 2);
  ASSERT_TRUE(resources.alloc_weight_pages(kModelId, /*num_pages=*/2));
  const auto reused = resources.get_weight_allocation_info(kModelId);
  ASSERT_TRUE(reused.has_value());

  ASSERT_TRUE(resources.abort_weight_pages(/*transaction_id=*/1));
  EXPECT_FALSE(resources.prepare_weight_pages(
      /*transaction_id=*/1, kModelId, /*num_pages=*/2));
  const auto actual = resources.get_weight_allocation_info(kModelId);
  ASSERT_TRUE(actual.has_value());
  EXPECT_EQ(actual->base_ptr, reused->base_ptr);
  EXPECT_EQ(actual->num_pages, reused->num_pages);
  EXPECT_EQ(pool.num_available(), kPoolPages - 2);
  EXPECT_EQ(resources.free_weight(kModelId), 2);
}

TEST_F(WorkerMemoryResourcesTest, ExecutionHeadroomNeverShrinksAcrossProfiles) {
  auto& resources = WorkerMemoryResources::get_instance();
  const size_t page_size = PhysicalPagePool::get_instance().page_size();
  resources.set_execution_memory_reserve(2 * page_size);
  resources.set_execution_memory_reserve(page_size);
  const WorkerMemoryCapacity capacity = resources.memory_capacity_snapshot();
  EXPECT_TRUE(capacity.pool_initialized);
  EXPECT_EQ(capacity.pool_capacity_pages, kPoolPages);
  EXPECT_EQ(capacity.execution_memory_reserve_bytes, 2 * page_size);
}

TEST_F(WorkerMemoryResourcesTest, WeightPrepareRollbackReleasesOnlyFreshPages) {
  auto& resources = WorkerMemoryResources::get_instance();
  auto& pool = PhysicalPagePool::get_instance();
  ASSERT_TRUE(resources.alloc_weight_pages(kModelId, /*num_pages=*/2));
  const auto before = resources.get_weight_allocation_info(kModelId);
  ASSERT_TRUE(before.has_value());
  EXPECT_FALSE(resources.prepare_weight_pages(
      /*transaction_id=*/1, kModelId, /*num_pages=*/2));
  ASSERT_TRUE(resources.abort_weight_pages(/*transaction_id=*/1));
  EXPECT_EQ(pool.num_available(), kPoolPages - 2);
  const auto after = resources.get_weight_allocation_info(kModelId);
  ASSERT_TRUE(after.has_value());
  EXPECT_EQ(after->base_ptr, before->base_ptr);
  EXPECT_EQ(after->num_pages, before->num_pages);
  EXPECT_EQ(resources.free_weight(kModelId), 2);

  ASSERT_TRUE(resources.prepare_weight_pages(
      /*transaction_id=*/2, kModelId, /*num_pages=*/3));
  EXPECT_EQ(pool.num_available(), kPoolPages - 3);
  ASSERT_TRUE(resources.commit_weight_pages(/*transaction_id=*/2));
  ASSERT_TRUE(resources.abort_weight_pages(/*transaction_id=*/2));
  EXPECT_TRUE(resources.abort_weight_pages(/*transaction_id=*/2));
  EXPECT_EQ(pool.num_available(), kPoolPages);
}

TEST_F(WorkerMemoryResourcesTest, WeightAbortPreventsDelayedAllocation) {
  auto& resources = WorkerMemoryResources::get_instance();
  auto& pool = PhysicalPagePool::get_instance();
  ASSERT_TRUE(resources.abort_weight_pages(/*transaction_id=*/17));
  EXPECT_FALSE(resources.prepare_weight_pages(
      /*transaction_id=*/17, kModelId, /*num_pages=*/2));
  EXPECT_FALSE(resources.commit_weight_pages(/*transaction_id=*/17));
  EXPECT_EQ(pool.num_available(), kPoolPages);
}

TEST_F(WorkerMemoryResourcesTest, WeightShortageIsAnAtomicRejection) {
  auto& resources = WorkerMemoryResources::get_instance();
  auto& pool = PhysicalPagePool::get_instance();
  blocking_page_ids_ = pool.allocate_pages_from_right(kPoolPages - 1);
  EXPECT_FALSE(resources.prepare_weight_pages(
      /*transaction_id=*/1, kModelId, /*num_pages=*/2));
  EXPECT_TRUE(resources.abort_weight_pages(/*transaction_id=*/1));
  EXPECT_EQ(pool.num_available(), 1);
  const auto allocation = resources.get_weight_allocation_info(kModelId);
  EXPECT_TRUE(!allocation.has_value() || allocation->num_pages == 0);
}

}  // namespace
}  // namespace xllm

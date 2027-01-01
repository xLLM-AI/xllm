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

#include "core/distributed_runtime/distributed_vmm_coordinator.h"

#include <brpc/closure_guard.h>
#include <brpc/server.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/service_config.h"
#include "core/kv_cache/storage/kv_cache_mapping_plan.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator_impl.h"
#include "core/runtime/worker_memory_resources.h"
#include "tests/core/distributed_runtime/distributed_vmm_coordinator_test_peer.h"

namespace xllm {

class WorkerMemoryResourcesTestPeer final {
 public:
  // Simulate the RPC publication boundary without allocating device memory.
  static bool begin_initialization() {
    auto& resources = WorkerMemoryResources::get_instance();
    std::lock_guard<std::mutex> lock(resources.mutex_);
    if (resources.initialized_) {
      return false;
    }
    resources.initialized_ = true;
    resources.pool_capacity_pages_ = 0;
    return true;
  }

  static void publish_capacity(int64_t num_pages) {
    auto& resources = WorkerMemoryResources::get_instance();
    {
      std::lock_guard<std::mutex> lock(resources.mutex_);
      resources.pool_capacity_pages_ = num_pages;
    }
    resources.pool_ready_cv_.notify_all();
  }

  static void reset_initialization() {
    auto& resources = WorkerMemoryResources::get_instance();
    {
      std::lock_guard<std::mutex> lock(resources.mutex_);
      resources.pool_capacity_pages_ = 0;
      resources.initialized_ = false;
    }
    resources.pool_ready_cv_.notify_all();
  }
};

namespace {

class NonLeaderPoolInitializationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto& config = ServiceConfig::get_instance();
    previous_timeout_ms_ = config.rpc_channel_timeout_ms();
    config.rpc_channel_timeout_ms(1000);
    auto& kv_config = KVCacheConfig::get_instance();
    previous_elastic_ = kv_config.vmm_elastic();
    previous_startup_timeout_ms_ = kv_config.vmm_startup_timeout_ms();
    kv_config.vmm_elastic(true);
    kv_config.vmm_startup_timeout_ms(1000);
    resources_initialized_ =
        WorkerMemoryResourcesTestPeer::begin_initialization();
    ASSERT_TRUE(resources_initialized_);
    coordinator_ = DistributedVmmCoordinatorTestPeer::create();
    DistributedVmmCoordinatorTestPeer::configure_node(*coordinator_,
                                                      /*node_rank=*/1);
  }

  void TearDown() override {
    // Clear the simulated state before coordinator teardown can destroy it.
    if (resources_initialized_) {
      WorkerMemoryResourcesTestPeer::reset_initialization();
    }
    coordinator_.reset();
    ServiceConfig::get_instance().rpc_channel_timeout_ms(previous_timeout_ms_);
    KVCacheConfig::get_instance().vmm_elastic(previous_elastic_);
    KVCacheConfig::get_instance().vmm_startup_timeout_ms(
        previous_startup_timeout_ms_);
  }

  std::shared_ptr<DistributedVmmCoordinator> coordinator_;

 private:
  int32_t previous_timeout_ms_ = -1;
  int32_t previous_startup_timeout_ms_ = 120000;
  bool previous_elastic_ = false;
  bool resources_initialized_ = false;
};

TEST_F(NonLeaderPoolInitializationTest, WaitsForMasterCapacityWithoutClients) {
  // Bootstrap may outlive a single worker RPC's configured timeout.
  ServiceConfig::get_instance().rpc_channel_timeout_ms(1);
  auto result = std::async(std::launch::async, [this]() {
    return coordinator_->init_physical_page_pools(0.1, 1);
  });
  EXPECT_EQ(result.wait_for(std::chrono::milliseconds(20)),
            std::future_status::timeout);

  WorkerMemoryResourcesTestPeer::publish_capacity(37);
  EXPECT_EQ(result.get(), 37);
  EXPECT_FALSE(DistributedVmmCoordinatorTestPeer::has_worker_capacity_tracking(
      *coordinator_));
}

TEST_F(NonLeaderPoolInitializationTest, AcceptsCapacityPublishedBeforeWaiting) {
  WorkerMemoryResourcesTestPeer::publish_capacity(37);

  EXPECT_EQ(coordinator_->init_physical_page_pools(0.1, 1), 37);
  EXPECT_FALSE(DistributedVmmCoordinatorTestPeer::has_worker_capacity_tracking(
      *coordinator_));
}

TEST_F(NonLeaderPoolInitializationTest, WorkerPoolWaitTimesOutWithoutMaster) {
  KVCacheConfig::get_instance().vmm_startup_timeout_ms(20);
  auto result = std::async(std::launch::async, [this]() {
    return coordinator_->init_physical_page_pools(0.1, 1);
  });
  const std::future_status status = result.wait_for(std::chrono::seconds(1));
  if (status != std::future_status::ready) {
    // Keep a broken timeout implementation from leaving a blocked test thread.
    WorkerMemoryResourcesTestPeer::publish_capacity(37);
  }

  EXPECT_EQ(status, std::future_status::ready);
  EXPECT_EQ(result.get(), 0);
  EXPECT_FALSE(DistributedVmmCoordinatorTestPeer::has_worker_capacity_tracking(
      *coordinator_));
}

TEST_F(NonLeaderPoolInitializationTest,
       LeaderStillRejectsMissingWorkerClients) {
  DistributedVmmCoordinatorTestPeer::configure_node(*coordinator_,
                                                    /*node_rank=*/0);
  WorkerMemoryResourcesTestPeer::publish_capacity(37);

  EXPECT_EQ(coordinator_->init_physical_page_pools(0.8, 0), 0);
}

enum class MappingFailure {
  NONE,
  PREPARE,
  PREPARE_REPLY,
  COMMIT,
  WEIGHT,
  WEIGHT_PREPARE_REPLY,
  WEIGHT_COMMIT,
  WEIGHT_COMMIT_REPLY,
};

// Exercise the real brpc transport without requiring device allocations.
class TransactionTestService final : public proto::ModelMemoryDist {
 public:
  explicit TransactionTestService(MappingFailure failure = MappingFailure::NONE,
                                  size_t allocatable_pages = 10,
                                  int64_t available_memory = 0,
                                  int64_t total_memory = 0)
      : failure_(failure),
        allocatable_pages_(allocatable_pages),
        available_memory_(available_memory),
        total_memory_(total_memory) {}

  void Hello(google::protobuf::RpcController* /*controller*/,
             const proto::Status* /*request*/,
             proto::Status* response,
             google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    response->set_ok(true);
  }

  void GetMemoryInfo(google::protobuf::RpcController* controller,
                     const proto::Status* /*request*/,
                     proto::MemoryInfoResponse* response,
                     google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    std::function<void()> reply_barrier;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      response->set_available_memory(available_memory_);
      response->set_total_memory(total_memory_);
      response->set_pool_initialized(true);
      response->set_pool_allocatable_pages(allocatable_pages_);
      if (allocated_pages_.has_value()) {
        response->set_pool_allocated_pages(*allocated_pages_);
      }
      ++memory_info_calls_;
      if (memory_info_failure_after_ >= 0 &&
          memory_info_calls_ > memory_info_failure_after_) {
        controller->SetFailed("injected memory info query failure");
        return;
      }
      reply_barrier = memory_info_reply_barrier_;
    }
    if (reply_barrier) {
      reply_barrier();
    }
  }

  void set_memory_info_reply_barrier(std::function<void()> barrier) {
    std::lock_guard<std::mutex> lock(mutex_);
    memory_info_reply_barrier_ = std::move(barrier);
  }

  void set_memory_info_failure_after(int32_t calls) {
    std::lock_guard<std::mutex> lock(mutex_);
    memory_info_failure_after_ = calls;
  }

  void set_allocatable_pages(size_t pages,
                             std::optional<size_t> allocated = std::nullopt) {
    std::lock_guard<std::mutex> lock(mutex_);
    allocatable_pages_ = pages;
    allocated_pages_ = allocated;
  }

  void InitPhysicalPagePool(google::protobuf::RpcController* /*controller*/,
                            const proto::InitPhysicalPagePoolRequest* request,
                            proto::Status* response,
                            google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    std::lock_guard<std::mutex> lock(mutex_);
    initialized_pages_ = request->num_pages();
    initial_pages_ = request->initial_pages();
    growth_memory_reserve_bytes_ = request->growth_memory_reserve_bytes();
    lazy_ = request->lazy();
    response->set_ok(true);
  }

  void set_missing_pages(size_t pages) {
    std::lock_guard<std::mutex> lock(mutex_);
    missing_pages_ = pages;
  }

  int32_t block_prepare_calls() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return block_prepare_calls_;
  }

  void CountMissingPages(google::protobuf::RpcController* /*controller*/,
                         const proto::KvBlocksRequest* request,
                         proto::KvPageCount* response,
                         google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    std::lock_guard<std::mutex> lock(mutex_);
    if (request->partitions_size() == 2) {
      response->set_pages(missing_pages_);
    }
  }

  void PrepareKvBlocks(google::protobuf::RpcController* /*controller*/,
                       const proto::PrepareKvBlocksRequest* request,
                       proto::Status* response,
                       google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    std::lock_guard<std::mutex> lock(mutex_);
    ++block_prepare_calls_;
    mapped_ = request->blocks().partitions_size() == 2 &&
              request->expected_pages() == missing_pages_;
    response->set_ok(mapped_);
  }

  void UnmapKvBlocks(google::protobuf::RpcController* /*controller*/,
                     const proto::KvBlocksRequest* /*request*/,
                     proto::KvPageCount* response,
                     google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    std::lock_guard<std::mutex> lock(mutex_);
    if (mapped_) {
      mapped_ = false;
      response->set_pages(missing_pages_);
    }
  }

  void PrepareKvMapping(google::protobuf::RpcController* controller,
                        const proto::PrepareKvMappingRequest* /*request*/,
                        proto::Status* response,
                        google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    std::lock_guard<std::mutex> lock(mutex_);
    if (failure_ == MappingFailure::PREPARE) {
      response->set_ok(false);
      return;
    }
    mapped_ = true;
    if (failure_ == MappingFailure::PREPARE_REPLY) {
      controller->SetFailed("injected prepare reply loss after mapping");
      return;
    }
    response->set_ok(true);
  }

  void CommitKvMapping(google::protobuf::RpcController* /*controller*/,
                       const proto::KvMappingTransactionRequest* /*request*/,
                       proto::Status* response,
                       google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    response->set_ok(failure_ != MappingFailure::COMMIT);
  }

  void AbortKvMapping(google::protobuf::RpcController* /*controller*/,
                      const proto::KvMappingTransactionRequest* /*request*/,
                      proto::Status* response,
                      google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    std::lock_guard<std::mutex> lock(mutex_);
    mapped_ = false;
    ++abort_calls_;
    response->set_ok(true);
  }

  void PrepareWeightPages(google::protobuf::RpcController* controller,
                          const proto::PrepareWeightPagesRequest* /*request*/,
                          proto::Status* response,
                          google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    std::lock_guard<std::mutex> lock(mutex_);
    weights_ = failure_ != MappingFailure::WEIGHT;
    if (failure_ == MappingFailure::WEIGHT_PREPARE_REPLY) {
      controller->SetFailed("injected prepare reply loss after allocation");
      return;
    }
    response->set_ok(weights_);
  }

  void CommitWeightPages(google::protobuf::RpcController* controller,
                         const proto::KvMappingTransactionRequest* /*request*/,
                         proto::Status* response,
                         google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    if (failure_ == MappingFailure::WEIGHT_COMMIT_REPLY) {
      controller->SetFailed("injected commit reply loss after allocation");
      return;
    }
    response->set_ok(failure_ != MappingFailure::WEIGHT_COMMIT);
  }

  void AbortWeightPages(google::protobuf::RpcController* /*controller*/,
                        const proto::KvMappingTransactionRequest* /*request*/,
                        proto::Status* response,
                        google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    std::lock_guard<std::mutex> lock(mutex_);
    weights_ = false;
    ++abort_calls_;
    response->set_ok(true);
  }

  bool has_mappings() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return mapped_ || weights_;
  }
  int32_t abort_calls() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return abort_calls_;
  }
  int64_t initialized_pages() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return initialized_pages_;
  }
  int64_t initial_pages() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return initial_pages_;
  }
  uint64_t growth_memory_reserve_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return growth_memory_reserve_bytes_;
  }
  bool lazy() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return lazy_;
  }
  int32_t memory_info_calls() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return memory_info_calls_;
  }

 private:
  const MappingFailure failure_;
  size_t allocatable_pages_;
  std::optional<size_t> allocated_pages_;
  const int64_t available_memory_;
  const int64_t total_memory_;
  mutable std::mutex mutex_;
  size_t missing_pages_ = 0;
  int32_t block_prepare_calls_ = 0;
  bool mapped_ = false;
  bool weights_ = false;
  int32_t abort_calls_ = 0;
  int64_t initialized_pages_ = 0;
  int64_t initial_pages_ = 0;
  uint64_t growth_memory_reserve_bytes_ = 0;
  bool lazy_ = false;
  int32_t memory_info_calls_ = 0;
  int32_t memory_info_failure_after_ = -1;
  std::function<void()> memory_info_reply_barrier_;
};

class TransactionTestServer final {
 public:
  explicit TransactionTestServer(MappingFailure failure = MappingFailure::NONE,
                                 size_t allocatable_pages = 10,
                                 int64_t available_memory = 0,
                                 int64_t total_memory = 0)
      : service_(failure, allocatable_pages, available_memory, total_memory) {}

  ~TransactionTestServer() {
    server_.Stop(/*timeout_ms=*/0);
    server_.Join();
  }

  int32_t start() {
    const int32_t result =
        server_.AddService(&service_, brpc::SERVER_DOESNT_OWN_SERVICE);
    if (result != 0) {
      return result;
    }
    return server_.Start("127.0.0.1:0", nullptr);
  }

  std::string address() const {
    return "127.0.0.1:" + std::to_string(server_.listen_address().port);
  }
  TransactionTestService& service() { return service_; }

 private:
  TransactionTestService service_;
  brpc::Server server_;
};

class ElasticPoolInitializationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto& config = KVCacheConfig::get_instance();
    previous_elastic_ = config.vmm_elastic();
    config.vmm_elastic(true);
  }
  void TearDown() override {
    KVCacheConfig::get_instance().vmm_elastic(previous_elastic_);
  }

 private:
  bool previous_elastic_ = false;
};

TEST_F(ElasticPoolInitializationTest,
       HeterogeneousWorkerCapacitiesIgnoreUtilizationRatio) {
  for (double ratio : {0.75, 0.9, 1.0}) {
    SCOPED_TRACE(ratio);
    const int64_t page_size =
        KVCacheConfig::get_instance().phy_page_granularity_size();
    TransactionTestServer first(
        MappingFailure::NONE, 10, 20 * page_size, 80 * page_size);
    TransactionTestServer second(
        MappingFailure::NONE, 10, 36 * page_size, 40 * page_size);
    ASSERT_EQ(first.start(), 0);
    ASSERT_EQ(second.start(), 0);
    auto coordinator = DistributedVmmCoordinatorTestPeer::create();
    DistributedVmmCoordinatorTestPeer::connect(
        *coordinator, {first.address(), second.address()});

    EXPECT_EQ(coordinator->init_physical_page_pools(ratio, 0), 40);
    EXPECT_EQ(first.service().initialized_pages(), 40);
    EXPECT_EQ(second.service().initialized_pages(), 40);
    EXPECT_EQ(first.service().initial_pages(), 20);
    EXPECT_EQ(second.service().initial_pages(), 20);
    EXPECT_EQ(first.service().growth_memory_reserve_bytes(), 0);
    EXPECT_EQ(second.service().growth_memory_reserve_bytes(), 0);
  }
}

TEST_F(ElasticPoolInitializationTest,
       PreserveEncoderCacheReservationOnEveryWorker) {
  const int64_t page_size =
      KVCacheConfig::get_instance().phy_page_granularity_size();
  TransactionTestServer first(
      MappingFailure::NONE, 10, 20 * page_size, 80 * page_size);
  TransactionTestServer second(
      MappingFailure::NONE, 10, 36 * page_size, 40 * page_size);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});

  EXPECT_EQ(coordinator->init_physical_page_pools(
                /*max_memory_utilization=*/0.8,
                /*max_cache_size=*/0,
                /*reserved_memory_bytes=*/2 * page_size),
            38);
  EXPECT_EQ(first.service().initialized_pages(), 38);
  EXPECT_EQ(second.service().initialized_pages(), 38);
  EXPECT_EQ(first.service().initial_pages(), 18);
  EXPECT_EQ(second.service().initial_pages(), 18);
  EXPECT_EQ(first.service().growth_memory_reserve_bytes(), 2 * page_size);
  EXPECT_EQ(second.service().growth_memory_reserve_bytes(), 2 * page_size);
}

TEST_F(ElasticPoolInitializationTest,
       ResidentStatesDoNotIncreaseEncoderGrowthReserve) {
  const int64_t page_size =
      KVCacheConfig::get_instance().phy_page_granularity_size();
  TransactionTestServer first(
      MappingFailure::NONE, 10, 28 * page_size, 80 * page_size);
  TransactionTestServer second(
      MappingFailure::NONE, 10, 36 * page_size, 40 * page_size);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});

  EXPECT_EQ(coordinator->init_physical_page_pools(
                /*max_memory_utilization=*/0.8,
                /*max_cache_size=*/0,
                /*reserved_memory_bytes=*/2 * page_size,
                /*resident_memory_bytes=*/4 * page_size),
            34);
  EXPECT_EQ(first.service().initialized_pages(), 34);
  EXPECT_EQ(second.service().initialized_pages(), 34);
  EXPECT_EQ(first.service().initial_pages(), 22);
  EXPECT_EQ(second.service().initial_pages(), 22);
  EXPECT_EQ(first.service().growth_memory_reserve_bytes(), 2 * page_size);
  EXPECT_EQ(second.service().growth_memory_reserve_bytes(), 2 * page_size);
}

TEST_F(ElasticPoolInitializationTest,
       ZeroRatioAllowsFullDeviceAddressCapacity) {
  const int64_t page_size =
      KVCacheConfig::get_instance().phy_page_granularity_size();
  TransactionTestServer first(
      MappingFailure::NONE, 10, 20 * page_size, 80 * page_size);
  TransactionTestServer second(
      MappingFailure::NONE, 10, 36 * page_size, 40 * page_size);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});

  EXPECT_EQ(coordinator->init_physical_page_pools(0.0, 0), 40);
  EXPECT_EQ(first.service().initialized_pages(), 40);
  EXPECT_EQ(second.service().initialized_pages(), 40);
  EXPECT_EQ(first.service().initial_pages(), 20);
  EXPECT_EQ(second.service().initial_pages(), 20);
  EXPECT_EQ(first.service().growth_memory_reserve_bytes(), 0);
  EXPECT_EQ(second.service().growth_memory_reserve_bytes(), 0);
  EXPECT_TRUE(first.service().lazy());
  EXPECT_TRUE(second.service().lazy());
}

TEST_F(ElasticPoolInitializationTest,
       SmallRatioDoesNotReduceElasticAddressCapacity) {
  const int64_t page_size =
      KVCacheConfig::get_instance().phy_page_granularity_size();
  TransactionTestServer first(
      MappingFailure::NONE, 10, 20 * page_size, 80 * page_size);
  TransactionTestServer second(
      MappingFailure::NONE, 10, 36 * page_size, 40 * page_size);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});

  EXPECT_EQ(coordinator->init_physical_page_pools(0.1, 0), 40);
  EXPECT_EQ(first.service().initialized_pages(), 40);
  EXPECT_EQ(second.service().initialized_pages(), 40);
  EXPECT_EQ(first.service().initial_pages(), 20);
  EXPECT_EQ(second.service().initial_pages(), 20);
  EXPECT_EQ(first.service().growth_memory_reserve_bytes(), 0);
  EXPECT_EQ(second.service().growth_memory_reserve_bytes(), 0);
}

TEST_F(ElasticPoolInitializationTest, MaxCacheSizeCapsElasticAddressCapacity) {
  const int64_t page_size =
      KVCacheConfig::get_instance().phy_page_granularity_size();
  TransactionTestServer first(
      MappingFailure::NONE, 10, 20 * page_size, 80 * page_size);
  TransactionTestServer second(
      MappingFailure::NONE, 36 * page_size, 36 * page_size, 40 * page_size);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});

  EXPECT_EQ(coordinator->init_physical_page_pools(0.8, 12 * page_size), 12);
  EXPECT_EQ(first.service().initialized_pages(), 12);
  EXPECT_EQ(second.service().initialized_pages(), 12);
  EXPECT_EQ(first.service().initial_pages(), 12);
  EXPECT_EQ(second.service().initial_pages(), 12);
}

TEST_F(ElasticPoolInitializationTest, LowStartupFreeMemoryKeepsArenaForGrowth) {
  const int64_t page_size =
      KVCacheConfig::get_instance().phy_page_granularity_size();
  TransactionTestServer first(
      MappingFailure::NONE, 0, 8 * page_size, 80 * page_size);
  TransactionTestServer second(
      MappingFailure::NONE, 0, 36 * page_size, 40 * page_size);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});

  EXPECT_EQ(coordinator->init_physical_page_pools(0.8, 0), 40);
  EXPECT_EQ(first.service().initial_pages(), 8);
  EXPECT_EQ(second.service().initial_pages(), 8);
  EXPECT_EQ(first.service().growth_memory_reserve_bytes(), 0);
  EXPECT_EQ(second.service().growth_memory_reserve_bytes(), 0);
}

TEST_F(ElasticPoolInitializationTest, InitialSlotsUseMostConstrainedWorker) {
  const int64_t page_size =
      KVCacheConfig::get_instance().phy_page_granularity_size();
  TransactionTestServer first(
      MappingFailure::NONE, 3, 3 * page_size, 80 * page_size);
  TransactionTestServer second(
      MappingFailure::NONE, 10, 36 * page_size, 40 * page_size);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});

  EXPECT_EQ(coordinator->init_physical_page_pools(1.0, 0), 40);
  EXPECT_EQ(first.service().initialized_pages(), 40);
  EXPECT_EQ(second.service().initialized_pages(), 40);
  EXPECT_EQ(first.service().initial_pages(), 3);
  EXPECT_EQ(second.service().initial_pages(), 3);
  EXPECT_EQ(first.service().growth_memory_reserve_bytes(), 0);
  EXPECT_EQ(second.service().growth_memory_reserve_bytes(), 0);
}

TEST_F(ElasticPoolInitializationTest,
       FixedPoolRetainsStartupAvailableMemoryLimit) {
  auto& config = KVCacheConfig::get_instance();
  config.vmm_elastic(false);

  const int64_t page_size = config.phy_page_granularity_size();
  TransactionTestServer first(
      MappingFailure::NONE, 10, 20 * page_size, 80 * page_size);
  TransactionTestServer second(
      MappingFailure::NONE, 10, 36 * page_size, 40 * page_size);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});

  EXPECT_EQ(coordinator->init_physical_page_pools(0.8, 0), 4);
  EXPECT_FALSE(first.service().lazy());
  EXPECT_FALSE(second.service().lazy());
}

TEST(DistributedVmmCoordinatorTest, ReservesKvAndWeightsOnEveryTargetWorker) {
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  coordinator->init_page_budget(/*total_pages=*/10,
                                /*dp_size=*/2,
                                /*worker_count=*/4,
                                /*page_size=*/4096,
                                /*enable_prealloc=*/false);
  coordinator->set_model_parallel_strategy("model",
                                           /*dp_size=*/2,
                                           /*tp_size=*/2);
  coordinator->set_weight_page_count("model", /*num_pages=*/3);
  const KVCacheMappingPlan plan{/*physical_pages_per_virtual_page=*/2,
                                /*dp_group_page_ids=*/{{0}, {0, 1}}};

  EXPECT_TRUE(coordinator->try_reserve_model_memory("model", plan));
  EXPECT_EQ(coordinator->get_worker_free_page_counts(),
            std::vector<size_t>({5, 5, 3, 3}));
  EXPECT_EQ(coordinator->get_free_pages_for_model("model"), 3);
}

TEST(DistributedVmmCoordinatorTest,
     FailedJointReservationLeavesAllWorkersUntouched) {
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  coordinator->init_page_budget(/*total_pages=*/10,
                                /*dp_size=*/2,
                                /*worker_count=*/4,
                                /*page_size=*/4096,
                                /*enable_prealloc=*/false);
  coordinator->set_model_parallel_strategy("model",
                                           /*dp_size=*/2,
                                           /*tp_size=*/2);
  coordinator->set_weight_page_count("model", /*num_pages=*/3);
  ASSERT_TRUE(coordinator->try_reserve_pages("model",
                                             /*dp_rank=*/1,
                                             /*physical_pages=*/5));
  const auto before = coordinator->get_worker_free_page_counts();
  // KV alone fits on worker 2; adding weights exceeds its five free pages.
  const KVCacheMappingPlan plan{/*physical_pages_per_virtual_page=*/2,
                                /*dp_group_page_ids=*/{{0}, {0, 1}}};

  EXPECT_FALSE(coordinator->try_reserve_model_memory("model", plan));
  EXPECT_EQ(coordinator->get_worker_free_page_counts(), before);
  EXPECT_EQ(coordinator->get_weight_page_count("model"), 3);
}

TEST_F(ElasticPoolInitializationTest,
       FailedResumeReleasesWholeReservationAndPreservesWeightDemand) {
  TransactionTestServer worker;
  ASSERT_EQ(worker.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, std::vector<std::string>(4, worker.address()));
  coordinator->init_page_budget(/*total_pages=*/10,
                                /*dp_size=*/2,
                                /*worker_count=*/4,
                                /*page_size=*/4096,
                                /*enable_prealloc=*/false);
  coordinator->set_model_parallel_strategy(
      "model", /*dp_size=*/2, /*tp_size=*/2);
  coordinator->set_weight_page_count("model", /*num_pages=*/3);
  const KVCacheMappingPlan plan{/*physical_pages_per_virtual_page=*/2,
                                /*dp_group_page_ids=*/{{0}, {0, 1}}};
  const auto before = coordinator->get_worker_free_page_counts();
  ASSERT_TRUE(coordinator->try_reserve_model_memory("model", plan));
  coordinator->release_model_memory_budget("model", plan);
  EXPECT_EQ(coordinator->get_worker_free_page_counts(), before);
  EXPECT_EQ(coordinator->get_weight_page_count("model"), 3);
  EXPECT_TRUE(coordinator->try_reserve_model_memory("model", plan));
}

TEST(DistributedVmmCoordinatorTest, ForkModelUsesOnlyItsOwnDpAndTpWorkers) {
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  coordinator->init_page_budget(/*total_pages=*/10,
                                /*dp_size=*/2,
                                /*worker_count=*/4,
                                /*page_size=*/4096,
                                /*enable_prealloc=*/false);
  coordinator->set_model_parallel_strategy("fork",
                                           /*dp_size=*/1,
                                           /*tp_size=*/2);
  coordinator->set_weight_page_count("fork", /*num_pages=*/3);
  const KVCacheMappingPlan plan{/*physical_pages_per_virtual_page=*/2,
                                /*dp_group_page_ids=*/{{0, 1}, {}}};

  EXPECT_TRUE(coordinator->try_reserve_model_memory("fork", plan));
  EXPECT_EQ(coordinator->get_worker_free_page_counts(),
            std::vector<size_t>({3, 3, 10, 10}));
  EXPECT_EQ(coordinator->available_pages("fork", /*dp_rank=*/1), 0);
  EXPECT_FALSE(coordinator->try_reserve_pages("fork",
                                              /*dp_rank=*/1,
                                              /*physical_pages=*/1));
  coordinator->release_kv_mapping_budget("fork", plan);
  EXPECT_EQ(coordinator->get_worker_free_page_counts(),
            std::vector<size_t>({7, 7, 10, 10}));
}

TEST(DistributedVmmCoordinatorTest,
     ConcurrentJointReservationsCannotOvercommit) {
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  coordinator->init_page_budget(/*total_pages=*/10,
                                /*dp_size=*/1,
                                /*worker_count=*/2,
                                /*page_size=*/4096,
                                /*enable_prealloc=*/false);
  coordinator->set_weight_page_count("first", /*num_pages=*/4);
  coordinator->set_weight_page_count("second", /*num_pages=*/4);
  const KVCacheMappingPlan plan{/*physical_pages_per_virtual_page=*/2,
                                /*dp_group_page_ids=*/{{0}}};
  std::atomic<int32_t> successes{0};
  auto reserve = [&](const std::string& model_id) {
    if (coordinator->try_reserve_model_memory(model_id, plan)) {
      successes.fetch_add(1);
    }
  };
  std::thread first(reserve, "first");
  std::thread second(reserve, "second");
  first.join();
  second.join();

  EXPECT_EQ(successes.load(), 1);
  EXPECT_EQ(coordinator->get_worker_free_page_counts(),
            std::vector<size_t>({4, 4}));
}

std::shared_ptr<DistributedVmmCoordinator> create_block_coordinator(
    const TransactionTestServer& first,
    const TransactionTestServer& second,
    int32_t dp_size) {
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});
  coordinator->init_page_budget(/*total_pages=*/8,
                                dp_size,
                                /*worker_count=*/2,
                                /*page_size=*/4096,
                                /*enable_prealloc=*/false);
  DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
      *coordinator);
  return coordinator;
}

TEST_F(ElasticPoolInitializationTest,
       PartitionGrowthChecksEachWorkerBeforeMappingAnyBlocks) {
  TransactionTestServer first(MappingFailure::NONE, /*allocatable_pages=*/2);
  TransactionTestServer second(MappingFailure::NONE, /*allocatable_pages=*/4);
  first.service().set_missing_pages(2);
  second.service().set_missing_pages(5);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = create_block_coordinator(first, second, /*dp_size=*/1);
  auto& allocator = coordinator->vmm_kv_page_allocator();
  ASSERT_TRUE(allocator.register_model("model", /*num_layers=*/1));
  const VmmKVBlocks blocks{{{CacheNamespace::MAIN, 0}, {1, 2}},
                           {{CacheNamespace::SPEC_DRAFT, 0}, {1}}};
  const auto before = coordinator->get_worker_free_page_counts();

  EXPECT_FALSE(allocator.reserve_blocks("model", {blocks}));
  EXPECT_EQ(first.service().block_prepare_calls(), 0);
  EXPECT_EQ(second.service().block_prepare_calls(), 0);
  EXPECT_EQ(coordinator->get_worker_free_page_counts(), before);
  EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 2);

  // Both workers now fit exactly, despite having different physical demand.
  second.service().set_allocatable_pages(5);
  DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
      *coordinator);
  ASSERT_TRUE(allocator.reserve_blocks("model", {blocks}));
  ASSERT_TRUE(allocator.reserve_blocks("model", {blocks}));
  EXPECT_EQ(first.service().block_prepare_calls(), 1);
  EXPECT_EQ(second.service().block_prepare_calls(), 1);
  EXPECT_EQ(coordinator->get_worker_free_page_counts(),
            std::vector<size_t>({6, 3}));
  EXPECT_TRUE(allocator.release_blocks("model", {blocks}));
  EXPECT_EQ(coordinator->get_worker_free_page_counts(), before);
}

TEST(DistributedVmmCoordinatorTest, LastDpFailureRollsBackPartitionGrowth) {
  TransactionTestServer first;
  TransactionTestServer second(MappingFailure::COMMIT);
  first.service().set_missing_pages(3);
  second.service().set_missing_pages(2);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = create_block_coordinator(first, second, /*dp_size=*/2);
  auto& allocator = coordinator->vmm_kv_page_allocator();
  ASSERT_TRUE(allocator.register_model("model", /*num_layers=*/1));
  const VmmKVBlocks blocks{{{CacheNamespace::MAIN, 0}, {1}},
                           {{CacheNamespace::MAIN, 1}, {1}}};
  const auto before = coordinator->get_worker_free_page_counts();

  EXPECT_FALSE(allocator.reserve_blocks("model", {blocks, blocks}));
  EXPECT_EQ(first.service().block_prepare_calls(), 1);
  EXPECT_EQ(first.service().abort_calls(), 0);
  EXPECT_GT(second.service().abort_calls(), 0);
  EXPECT_FALSE(first.service().has_mappings());
  EXPECT_FALSE(second.service().has_mappings());
  EXPECT_EQ(coordinator->get_worker_free_page_counts(), before);
  EXPECT_TRUE(allocator.unregister_model("model"));
}

TEST_F(ElasticPoolInitializationTest,
       WeightLoadRespectsWorkerExecutionHeadroom) {
  TransactionTestServer first;
  TransactionTestServer second;
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = create_block_coordinator(first, second, /*dp_size=*/1);
  // The second worker needs the rest of its device memory for execution.
  second.service().set_allocatable_pages(2, 0);
  EXPECT_FALSE(coordinator->reserve_weight_pages("active", 3));
  EXPECT_FALSE(first.service().has_mappings());
  EXPECT_FALSE(second.service().has_mappings());
  EXPECT_EQ(coordinator->get_weight_page_count("active"), 0u);
  EXPECT_EQ(coordinator->get_worker_free_page_counts(),
            std::vector<size_t>({8, 8}));

  second.service().set_allocatable_pages(5, 0);
  ASSERT_TRUE(coordinator->reserve_weight_pages("active", 3));
  EXPECT_EQ(coordinator->available_pages("active", 0), 2u);
  EXPECT_FALSE(coordinator->try_reserve_pages("active", 0, 3));
  // The sleeping model can use the whole arena minus its own weights.
  coordinator->set_weight_page_count("sleeping", 2);
  EXPECT_EQ(coordinator->kv_cache_page_capacity("sleeping"), 6u);
  EXPECT_EQ(coordinator->kv_cache_page_capacity("active"), 5u);
  EXPECT_EQ(coordinator->kv_cache_page_capacity("kv_only"), 8u);
  coordinator->set_weight_page_count("oversized", 9);
  EXPECT_EQ(coordinator->kv_cache_page_capacity("oversized"), 0u);
}

TEST_F(ElasticPoolInitializationTest, RefreshKeepsPendingWeightPagesReserved) {
  TransactionTestServer first;
  TransactionTestServer second;
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = create_block_coordinator(first, second, /*dp_size=*/1);
  coordinator->set_weight_page_count("model", 3);
  const KVCacheMappingPlan plan{.physical_pages_per_virtual_page = 2,
                                .dp_group_page_ids = {{0}}};
  second.service().set_allocatable_pages(4, 0);
  EXPECT_FALSE(coordinator->try_reserve_model_memory("model", plan));
  EXPECT_EQ(coordinator->get_worker_free_page_counts(),
            std::vector<size_t>({8, 8}));

  second.service().set_allocatable_pages(6, 0);
  ASSERT_TRUE(coordinator->try_reserve_model_memory("model", plan));
  // KV is mapped but weights are still pending on the second worker.
  first.service().set_allocatable_pages(3, 5);
  second.service().set_allocatable_pages(4, 2);
  DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
      *coordinator);
  EXPECT_EQ(coordinator->available_pages("model", 0), 1u);
  EXPECT_FALSE(coordinator->try_reserve_pages("other", 0, 2));
  // Once mapped, weights are already excluded from the worker's free pages.
  second.service().set_allocatable_pages(1, 5);
  DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
      *coordinator);
  EXPECT_EQ(coordinator->available_pages("model", 0), 1u);
}

TEST_F(ElasticPoolInitializationTest,
       ResumeReusesPerWorkerBlockCountsAndRollsBackJointBudget) {
  TransactionTestServer first;
  TransactionTestServer second;
  first.service().set_missing_pages(2);
  second.service().set_missing_pages(3);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = create_block_coordinator(first, second, /*dp_size=*/1);
  auto& allocator = coordinator->vmm_kv_page_allocator();
  ASSERT_TRUE(allocator.register_model("model", /*num_layers=*/1));
  const VmmKVBlocks blocks{{{CacheNamespace::MAIN, 0}, {1, 2}},
                           {{CacheNamespace::MAIN, 1}, {1}}};
  const auto before = coordinator->get_worker_free_page_counts();
  ASSERT_TRUE(allocator.reserve_blocks("model", {blocks}));
  const auto suspend = allocator.begin_suspend("model");
  ASSERT_TRUE(suspend.has_value());
  allocator.unmap_pages("model", *suspend);
  coordinator->release_kv_mapping_budget("model", *suspend);
  allocator.finish_suspend("model");
  EXPECT_EQ(coordinator->get_worker_free_page_counts(), before);

  coordinator->set_weight_page_count("model", /*num_pages=*/3);
  second.service().set_allocatable_pages(5);
  DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
      *coordinator);
  const auto resume = allocator.begin_resume("model");
  ASSERT_TRUE(resume.has_value());
  EXPECT_FALSE(coordinator->try_reserve_model_memory("model", *resume));
  EXPECT_EQ(coordinator->get_worker_free_page_counts(), before);

  second.service().set_allocatable_pages(6);
  DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
      *coordinator);
  ASSERT_TRUE(coordinator->try_reserve_model_memory("model", *resume));
  EXPECT_EQ(coordinator->get_worker_free_page_counts(),
            std::vector<size_t>({3, 2}));

  // The second worker can no longer map the snapshot within its reservation.
  second.service().set_missing_pages(4);
  EXPECT_FALSE(allocator.map_pages("model", *resume));
  EXPECT_FALSE(first.service().has_mappings());
  EXPECT_FALSE(second.service().has_mappings());
  EXPECT_EQ(coordinator->get_worker_free_page_counts(),
            std::vector<size_t>({3, 2}));
  coordinator->release_model_memory_budget("model", *resume);
  allocator.finish_resume("model", /*success=*/false);
  EXPECT_TRUE(allocator.is_suspended("model"));
  EXPECT_EQ(coordinator->get_worker_free_page_counts(), before);
  // Dropping a block after failed resume must not release the budget twice.
  // Worker 0 still needs both shared pages, worker 1 now needs one less.
  ASSERT_TRUE(allocator.release_blocks("model", {VmmKVBlocks{{{}, {2}}}}));
  second.service().set_missing_pages(2);
  const auto retry = allocator.begin_resume("model");
  ASSERT_TRUE(retry);
  ASSERT_EQ(retry->dp_group_blocks.size(), 1u);
  EXPECT_EQ(retry->dp_group_blocks[0].pages_per_worker,
            std::vector<size_t>({2, 2}));
  allocator.finish_resume("model", /*success=*/false);
  ASSERT_TRUE(allocator.release_blocks("model", {blocks}));
  EXPECT_TRUE(allocator.unregister_model("model"));
  EXPECT_EQ(coordinator->get_worker_free_page_counts(), before);
}

TEST(DistributedVmmCoordinatorTest,
     MappingFailureRollsBackEveryWorkerIncludingUnknownResults) {
  for (MappingFailure failure : {MappingFailure::PREPARE,
                                 MappingFailure::PREPARE_REPLY,
                                 MappingFailure::COMMIT}) {
    SCOPED_TRACE(static_cast<int32_t>(failure));
    TransactionTestServer first;
    TransactionTestServer second(failure);
    ASSERT_EQ(first.start(), 0);
    ASSERT_EQ(second.start(), 0);
    auto coordinator = DistributedVmmCoordinatorTestPeer::create();
    coordinator->init_page_budget(/*total_pages=*/10,
                                  /*dp_size=*/1,
                                  /*worker_count=*/2,
                                  /*page_size=*/4096,
                                  /*enable_prealloc=*/false);
    DistributedVmmCoordinatorTestPeer::connect(
        *coordinator, {first.address(), second.address()});
    DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
        *coordinator);
    ASSERT_TRUE(coordinator->try_reserve_pages(
        "model", /*dp_rank=*/0, /*physical_pages=*/2));
    EXPECT_FALSE(coordinator->map_pages("model", /*dp_rank=*/0, {0}));
    EXPECT_FALSE(first.service().has_mappings());
    EXPECT_FALSE(second.service().has_mappings());
    EXPECT_GT(first.service().abort_calls(), 0);
    EXPECT_GT(second.service().abort_calls(), 0);
    // The allocator releases accounting only after the coordinator confirms
    // every physical rollback, including the worker with an unknown reply.
    coordinator->release_pages("model", /*dp_rank=*/0, /*physical_pages=*/2);
    EXPECT_EQ(coordinator->get_worker_free_page_counts(),
              std::vector<size_t>({10, 10}));
  }
}

TEST_F(ElasticPoolInitializationTest,
       CapacityQueryFailureDoesNotRejectStartupPadding) {
  const int64_t page_size =
      KVCacheConfig::get_instance().phy_page_granularity_size();
  TransactionTestServer first(
      MappingFailure::NONE, 10, 20 * page_size, 40 * page_size);
  TransactionTestServer second(
      MappingFailure::NONE, 10, 20 * page_size, 40 * page_size);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  // The bootstrap memory query succeeds, but every post-init query fails.
  first.service().set_memory_info_failure_after(1);
  second.service().set_memory_info_failure_after(1);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});
  ASSERT_EQ(coordinator->init_physical_page_pools(0.75, 0), 40);
  coordinator->init_page_budget(/*total_pages=*/40,
                                /*dp_size=*/1,
                                /*worker_count=*/2,
                                /*page_size=*/page_size,
                                /*enable_prealloc=*/false);

  ASSERT_TRUE(coordinator->try_reserve_pages(
      "model", /*dp_rank=*/0, /*physical_pages=*/2));
  EXPECT_TRUE(coordinator->map_pages("model", /*dp_rank=*/0, {0}));
  EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 38);
}

TEST_F(ElasticPoolInitializationTest,
       FailedCapacityQueryPreservesConsumedBudgetAndHealthyDp) {
  TransactionTestServer first(MappingFailure::NONE, /*allocatable_pages=*/3);
  TransactionTestServer second(MappingFailure::NONE, /*allocatable_pages=*/4);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  coordinator->init_page_budget(/*total_pages=*/10,
                                /*dp_size=*/2,
                                /*worker_count=*/2,
                                /*page_size=*/4096,
                                /*enable_prealloc=*/false);
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});
  coordinator->set_model_parallel_strategy(
      "model", /*dp_size=*/2, /*tp_size=*/1);
  DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
      *coordinator);
  first.service().set_memory_info_failure_after(0);
  second.service().set_allocatable_pages(7);
  std::promise<void> sampled;
  auto sampled_reply = sampled.get_future();
  std::promise<void> release_reply;
  auto released = release_reply.get_future().share();
  second.service().set_memory_info_reply_barrier([&sampled, released]() {
    sampled.set_value();
    released.wait();
  });
  auto refresh = std::async(std::launch::async, [&coordinator]() {
    DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
        *coordinator);
  });
  const auto status = sampled_reply.wait_for(std::chrono::seconds(1));
  EXPECT_EQ(status, std::future_status::ready);
  if (status == std::future_status::ready) {
    EXPECT_TRUE(coordinator->try_reserve_pages(
        "model", /*dp_rank=*/0, /*physical_pages=*/2));
    coordinator->release_pages("model", /*dp_rank=*/0, /*physical_pages=*/2);
  }
  release_reply.set_value();
  refresh.get();
  second.service().set_memory_info_reply_barrier({});
  EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 1);
  EXPECT_FALSE(coordinator->try_reserve_pages(
      "model", /*dp_rank=*/0, /*physical_pages=*/2));
  EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/1), 7);
  EXPECT_TRUE(coordinator->try_reserve_pages(
      "model", /*dp_rank=*/1, /*physical_pages=*/5));
}

TEST_F(ElasticPoolInitializationTest, FailedMappingDiscardsOlderCapacityReply) {
  TransactionTestServer first;
  TransactionTestServer second(MappingFailure::PREPARE);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  coordinator->init_page_budget(/*total_pages=*/10,
                                /*dp_size=*/1,
                                /*worker_count=*/2,
                                /*page_size=*/4096,
                                /*enable_prealloc=*/false);
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});
  DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
      *coordinator);
  ASSERT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 10);

  std::promise<void> sampled;
  auto sampled_reply = sampled.get_future();
  std::promise<void> release_reply;
  auto released = release_reply.get_future().share();
  second.service().set_memory_info_reply_barrier([&sampled, released]() {
    sampled.set_value();
    released.wait();
  });
  auto refresh = std::async(std::launch::async, [&coordinator]() {
    DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
        *coordinator);
  });
  const auto status = sampled_reply.wait_for(std::chrono::seconds(1));
  EXPECT_EQ(status, std::future_status::ready);
  if (status == std::future_status::ready) {
    EXPECT_TRUE(coordinator->try_reserve_pages(
        "model", /*dp_rank=*/0, /*physical_pages=*/2));
    EXPECT_FALSE(coordinator->map_pages("model", /*dp_rank=*/0, {0}));
    coordinator->release_pages("model", /*dp_rank=*/0, /*physical_pages=*/2);
    EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 0);
  }
  release_reply.set_value();
  refresh.get();
  second.service().set_memory_info_reply_barrier({});
  // The delayed reply sampled before the allocation failure cannot reopen
  // admission. Rolling back logical accounting does not prove recovery.
  EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 0);

  second.service().set_memory_info_failure_after(0);
  DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
      *coordinator);
  EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 0);
  EXPECT_FALSE(coordinator->try_reserve_pages(
      "model", /*dp_rank=*/0, /*physical_pages=*/2));
  second.service().set_memory_info_failure_after(-1);
  second.service().set_allocatable_pages(4);
  DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
      *coordinator);
  EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 4);
}

TEST(DistributedVmmCoordinatorTest,
     DynamicCapacityUsesTheMostConstrainedWorker) {
  TransactionTestServer first(MappingFailure::NONE, /*allocatable_pages=*/8);
  TransactionTestServer second(MappingFailure::NONE, /*allocatable_pages=*/3);
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  coordinator->init_page_budget(/*total_pages=*/10,
                                /*dp_size=*/1,
                                /*worker_count=*/2,
                                /*page_size=*/4096,
                                /*enable_prealloc=*/false);
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address()});
  auto& config = KVCacheConfig::get_instance();
  const bool previous_elastic = config.vmm_elastic();
  config.vmm_elastic(true);
  struct ElasticConfigGuard final {
    KVCacheConfig& config;
    bool previous_elastic;
    ~ElasticConfigGuard() { config.vmm_elastic(previous_elastic); }
  } config_guard{config, previous_elastic};
  DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
      *coordinator);
  EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 3);
  const int32_t first_calls = first.service().memory_info_calls();
  const int32_t second_calls = second.service().memory_info_calls();
  EXPECT_FALSE(coordinator->try_reserve_pages(
      "model", /*dp_rank=*/0, /*physical_pages=*/8));
  EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 3);
  ASSERT_TRUE(coordinator->try_reserve_pages(
      "model", /*dp_rank=*/0, /*physical_pages=*/2));
  EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 1);
  EXPECT_FALSE(coordinator->try_reserve_pages(
      "model", /*dp_rank=*/0, /*physical_pages=*/2));
  coordinator->release_pages("model", /*dp_rank=*/0, /*physical_pages=*/2);
  EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 1);
  EXPECT_EQ(first.service().memory_info_calls(), first_calls);
  EXPECT_EQ(second.service().memory_info_calls(), second_calls);
  DistributedVmmCoordinatorTestPeer::refresh_worker_capacity_snapshot(
      *coordinator);
  EXPECT_EQ(coordinator->available_pages("model", /*dp_rank=*/0), 3);
}

TEST(DistributedVmmCoordinatorTest,
     WeightShortageRollsBackWorkersAndRestoresLedger) {
  for (MappingFailure failure : {MappingFailure::WEIGHT,
                                 MappingFailure::WEIGHT_PREPARE_REPLY,
                                 MappingFailure::WEIGHT_COMMIT,
                                 MappingFailure::WEIGHT_COMMIT_REPLY}) {
    SCOPED_TRACE(static_cast<int32_t>(failure));
    TransactionTestServer first;
    TransactionTestServer second(failure);
    ASSERT_EQ(first.start(), 0);
    ASSERT_EQ(second.start(), 0);
    auto coordinator = DistributedVmmCoordinatorTestPeer::create();
    coordinator->init_page_budget(/*total_pages=*/10,
                                  /*dp_size=*/1,
                                  /*worker_count=*/2,
                                  /*page_size=*/4096,
                                  /*enable_prealloc=*/false);
    DistributedVmmCoordinatorTestPeer::connect(
        *coordinator, {first.address(), second.address()});
    EXPECT_FALSE(coordinator->reserve_weight_pages("model", /*num_pages=*/3));
    EXPECT_FALSE(first.service().has_mappings());
    EXPECT_FALSE(second.service().has_mappings());
    EXPECT_GT(first.service().abort_calls(), 0);
    EXPECT_GT(second.service().abort_calls(), 0);
    EXPECT_EQ(coordinator->get_worker_free_page_counts(),
              std::vector<size_t>({10, 10}));
    EXPECT_EQ(coordinator->get_weight_page_count("model"), 0);
  }
}

TEST(DistributedVmmCoordinatorTest,
     MappingTargetsOnlyWorkersInTheModelsDpGroup) {
  TransactionTestServer first;
  TransactionTestServer second;
  TransactionTestServer third;
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  ASSERT_EQ(third.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  coordinator->init_page_budget(/*total_pages=*/10,
                                /*dp_size=*/1,
                                /*worker_count=*/3,
                                /*page_size=*/4096,
                                /*enable_prealloc=*/false);
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address(), third.address()});
  coordinator->set_model_parallel_strategy(
      "model", /*dp_size=*/2, /*tp_size=*/1);

  ASSERT_TRUE(coordinator->map_pages("model", /*dp_rank=*/1, {0}));
  EXPECT_FALSE(first.service().has_mappings());
  EXPECT_TRUE(second.service().has_mappings());
  EXPECT_FALSE(third.service().has_mappings());
}

TEST(DistributedVmmCoordinatorTest,
     WeightAllocationTargetsOnlyWorkersInTheModel) {
  TransactionTestServer first;
  TransactionTestServer second;
  TransactionTestServer third;
  ASSERT_EQ(first.start(), 0);
  ASSERT_EQ(second.start(), 0);
  ASSERT_EQ(third.start(), 0);
  auto coordinator = DistributedVmmCoordinatorTestPeer::create();
  coordinator->init_page_budget(/*total_pages=*/10,
                                /*dp_size=*/1,
                                /*worker_count=*/3,
                                /*page_size=*/4096,
                                /*enable_prealloc=*/false);
  DistributedVmmCoordinatorTestPeer::connect(
      *coordinator, {first.address(), second.address(), third.address()});
  coordinator->set_model_parallel_strategy(
      "model", /*dp_size=*/1, /*tp_size=*/2);

  ASSERT_TRUE(coordinator->reserve_weight_pages("model", /*num_pages=*/3));
  EXPECT_TRUE(first.service().has_mappings());
  EXPECT_TRUE(second.service().has_mappings());
  EXPECT_FALSE(third.service().has_mappings());
  EXPECT_EQ(coordinator->get_worker_free_page_counts(),
            std::vector<size_t>({7, 7, 10}));
}

}  // namespace
}  // namespace xllm

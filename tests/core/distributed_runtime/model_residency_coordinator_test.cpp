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

#include "core/distributed_runtime/model_residency_coordinator.h"

#include <brpc/closure_guard.h>
#include <brpc/server.h>
#include <folly/futures/Future.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/scheduler_task_queue.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/distributed_runtime/worker_memory_client.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/model_loader/model_loader.h"
#include "core/framework/request/sequence.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator_impl.h"
#include "core/runtime/worker_client.h"
#include "tests/core/distributed_runtime/distributed_vmm_coordinator_test_peer.h"

namespace xllm {

namespace {

KVCacheManager::Options make_cache_options() {
  KVCacheManager::Options options;
  options.num_blocks(8).block_size(4);
  return options;
}

WakeupOptions make_wakeup_options(MasterStatus status) {
  WakeupOptions options;
  options.master_status = status;
  return options;
}

// Keep the coordinator's weight transactions on the real RPC path without
// requiring physical device allocations.
class WeightPageService final : public proto::ModelMemoryDist {
 public:
  void Hello(google::protobuf::RpcController* /*controller*/,
             const proto::Status* /*request*/,
             proto::Status* response,
             google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    response->set_ok(true);
  }
  void PrepareWeightPages(google::protobuf::RpcController* /*controller*/,
                          const proto::PrepareWeightPagesRequest* request,
                          proto::Status* response,
                          google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    response->set_ok(request->num_pages() == 2);
  }
  void CommitWeightPages(google::protobuf::RpcController* /*controller*/,
                         const proto::KvMappingTransactionRequest* /*request*/,
                         proto::Status* response,
                         google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    response->set_ok(true);
  }
  void AbortWeightPages(google::protobuf::RpcController* /*controller*/,
                        const proto::KvMappingTransactionRequest* /*request*/,
                        proto::Status* response,
                        google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    response->set_ok(true);
  }
  void FreeWeightPages(google::protobuf::RpcController* /*controller*/,
                       const proto::FreeWeightPagesRequest* /*request*/,
                       proto::Status* response,
                       google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    response->set_ok(true);
  }
};

class ResumePageMapper final : public KVCachePageMapper {
 public:
  bool map_pages(const std::string& /*model_id*/,
                 int32_t /*dp_rank*/,
                 const std::vector<int64_t>& /*offsets*/) override {
    ++map_calls_;
    mapped_ = map_result_;
    return map_result_;
  }
  bool unmap_pages(const std::string& /*model_id*/,
                   int32_t /*dp_rank*/,
                   const std::vector<int64_t>& /*offsets*/) override {
    mapped_ = false;
    ++unmap_calls_;
    return true;
  }

  // Both partitions fit on their padding pages. The second worker has an
  // additional state tensor, so only that rank runs out during a second wake.
  std::optional<std::vector<size_t>> count_missing_pages(
      const std::string& /*model_id*/,
      int32_t /*dp_rank*/,
      const VmmKVBlocks& blocks) override {
    return blocks.front().block_ids.front() == 0 ? std::vector<size_t>{2, 3}
                                                 : std::vector<size_t>{0, 0};
  }

  bool map_blocks(const std::string& model_id,
                  int32_t /*dp_rank*/,
                  const VmmKVBlockMapping& mapping) override {
    if (mapping.pages_per_worker.front() != 0) {
      EXPECT_TRUE(padding_owner_.empty());
      EXPECT_EQ(mapping.blocks.size(), 2u);
      padding_owner_ = model_id;
      ++map_calls_;
    }
    return true;
  }

  std::optional<std::vector<size_t>> unmap_blocks(
      const std::string& model_id,
      int32_t dp_rank,
      const VmmKVBlocks& blocks) override {
    EXPECT_EQ(padding_owner_, model_id);
    if (blocks.front().block_ids.front() == 0) {
      padding_owner_.clear();
      ++unmap_calls_;
    }
    return count_missing_pages(model_id, dp_rank, blocks);
  }

  std::string padding_owner_;
  // A single physical page reused across model mappings in the prefix test.
  std::array<int32_t, 4> block_values_{};
  bool map_result_ = true;
  bool mapped_ = false;
  int32_t map_calls_ = 0;
  int32_t unmap_calls_ = 0;
};

// Keep unrelated singleton models intact while injecting physical failures.
class ScopedResumePageAllocator final {
 public:
  explicit ScopedResumePageAllocator(ResumePageMapper& mapper) {
    auto& coordinator = DistributedVmmCoordinator::get_instance();
    previous_world_size_ = DistributedVmmCoordinatorTestPeer::set_world_size(
        coordinator, /*world_size=*/2);
    auto replacement =
        std::make_unique<VmmKVPageAllocatorImpl>(coordinator, mapper);
    replacement->init(
        /*total_pages=*/8,
        KVCacheConfig::get_instance().phy_page_granularity_size(),
        /*dp_size=*/1,
        /*enable_prealloc=*/false,
        /*max_reserved_pages=*/0);
    previous_ = DistributedVmmCoordinatorTestPeer::swap_allocator(
        coordinator, std::move(replacement));
  }
  ~ScopedResumePageAllocator() {
    auto& coordinator = DistributedVmmCoordinator::get_instance();
    DistributedVmmCoordinatorTestPeer::swap_allocator(coordinator,
                                                      std::move(previous_));
    DistributedVmmCoordinatorTestPeer::set_world_size(coordinator,
                                                      previous_world_size_);
  }

 private:
  std::unique_ptr<VmmKVPageAllocatorImpl> previous_;
  int32_t previous_world_size_ = 0;
};

class RecordingWorkerClient final : public WorkerClient {
 public:
  explicit RecordingWorkerClient(std::string model_id)
      : model_id_(std::move(model_id)) {}

  folly::SemiFuture<bool> sleep_async(MasterStatus master_status,
                                      uint64_t transition_id) override {
    ++sleep_calls_;
    sleep_status_ = master_status;
    sleep_transition_id_ = transition_id;
    pages_sleeping_at_sleep_ = DistributedVmmCoordinator::get_instance()
                                   .vmm_kv_page_allocator()
                                   .is_suspended(model_id_);
    if (sleep_exception_) {
      return folly::makeSemiFuture<bool>(folly::exception_wrapper(
          std::runtime_error("injected sleep failure")));
    }
    return folly::makeSemiFuture(sleep_result_);
  }

  folly::SemiFuture<bool> wakeup_async(const WakeupOptions& options) override {
    ++wakeup_calls_;
    wakeup_options_ = options;
    pages_awake_at_wakeup_ = !DistributedVmmCoordinator::get_instance()
                                  .vmm_kv_page_allocator()
                                  .is_suspended(model_id_);
    if (wakeup_exception_) {
      return folly::makeSemiFuture<bool>(folly::exception_wrapper(
          std::runtime_error("injected wakeup failure")));
    }
    return folly::makeSemiFuture(wakeup_result_);
  }

  bool sleep_result_ = true;
  bool wakeup_result_ = true;
  bool sleep_exception_ = false;
  bool wakeup_exception_ = false;
  int32_t sleep_calls_ = 0;
  int32_t wakeup_calls_ = 0;
  MasterStatus sleep_status_ = MasterStatus::WAKEUP;
  uint64_t sleep_transition_id_ = 0;
  WakeupOptions wakeup_options_;
  bool pages_sleeping_at_sleep_ = false;
  bool pages_awake_at_wakeup_ = false;

 private:
  const std::string model_id_;
};

class MetadataModelLoader final : public ModelLoader {
 public:
  std::unique_ptr<Tokenizer> tokenizer() const override { return nullptr; }

  std::vector<std::unique_ptr<StateDict>>& get_state_dicts() override {
    return state_dicts_;
  }

  std::string model_weights_path() const override { return {}; }

  int64_t get_total_weight_size() const override { return total_weight_size_; }

  int64_t get_non_decoder_weight_size() const override {
    return non_decoder_weight_size_;
  }

  int64_t get_max_decoder_layer_weight_size() const override {
    return max_decoder_layer_weight_size_;
  }

  int64_t total_weight_size_ = 0;
  int64_t non_decoder_weight_size_ = 0;
  int64_t max_decoder_layer_weight_size_ = -1;

 private:
  std::vector<std::unique_ptr<StateDict>> state_dicts_;
};

void expect_weight_segments(const std::vector<WeightSegment>& actual,
                            const std::vector<WeightSegment>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t index = 0; index < expected.size(); ++index) {
    EXPECT_EQ(actual[index].offset, expected[index].offset);
    EXPECT_EQ(actual[index].size, expected[index].size);
  }
}

void expect_wakeup_options(const WakeupOptions& actual,
                           const WakeupOptions& expected) {
  EXPECT_EQ(actual.master_status, expected.master_status);
  EXPECT_EQ(actual.remote_addrs, expected.remote_addrs);
  ASSERT_EQ(actual.src_weight_segments.size(),
            expected.src_weight_segments.size());
  for (size_t index = 0; index < expected.src_weight_segments.size(); ++index) {
    expect_weight_segments(actual.src_weight_segments[index],
                           expected.src_weight_segments[index]);
  }
}

}  // namespace

class ModelResidencyCoordinatorTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    // Empty models exercise lifecycle transitions without physical pages,
    // device initialization, distributed mapping, or background preallocation.
    DistributedVmmCoordinator::get_instance().init_page_budget(
        /*total_pages=*/8,
        /*dp_size=*/1,
        /*worker_count=*/2,
        KVCacheConfig::get_instance().phy_page_granularity_size(),
        /*enable_prealloc=*/false);
  }

  void SetUp() override {
    static uint64_t next_model_id = 0;
    model_id_ =
        "model_residency_coordinator_test_" + std::to_string(next_model_id++);
    ASSERT_TRUE(DistributedVmmCoordinator::get_instance()
                    .vmm_kv_page_allocator()
                    .register_model(model_id_, /*num_layers=*/2));

    auto& load_config = LoadConfig::get_instance();
    saved_enable_vmm_weights_ = load_config.enable_vmm_weights();
    load_config.enable_vmm_weights(true);
    saved_enable_rolling_load_ = load_config.enable_rolling_load();
    saved_cached_layers_ = load_config.rolling_load_num_cached_layers();
    load_config.enable_rolling_load(false);
    auto& cache_config = KVCacheConfig::get_instance();
    saved_enable_vmm_kvcache_ = cache_config.enable_vmm_kvcache();
    saved_vmm_elastic_ = cache_config.vmm_elastic();
    cache_config.enable_vmm_kvcache(true).vmm_elastic(false);
  }

  void TearDown() override {
    LoadConfig::get_instance()
        .enable_vmm_weights(saved_enable_vmm_weights_)
        .enable_rolling_load(saved_enable_rolling_load_)
        .rolling_load_num_cached_layers(saved_cached_layers_);
    KVCacheConfig::get_instance()
        .enable_vmm_kvcache(saved_enable_vmm_kvcache_)
        .vmm_elastic(saved_vmm_elastic_);
  }

  std::shared_ptr<DistributedWorkerManager> make_manager(
      std::vector<std::shared_ptr<RecordingWorkerClient>> clients) {
    std::vector<std::shared_ptr<WorkerClient>> worker_clients;
    worker_clients.reserve(clients.size());
    for (auto& client : clients) {
      worker_clients.emplace_back(std::move(client));
    }
    return std::shared_ptr<DistributedWorkerManager>(
        new DistributedWorkerManager(std::move(worker_clients)));
  }

  ModelResidencyCoordinator make_coordinator(
      bool enabled,
      std::shared_ptr<DistributedWorkerManager> manager) {
    return make_coordinator(enabled, std::move(manager), model_id_);
  }

  ModelResidencyCoordinator make_coordinator(
      bool enabled,
      std::shared_ptr<DistributedWorkerManager> manager,
      std::string model_id) {
    ModelResidencyCoordinator::Options options;
    options.enabled = enabled;
    options.model_id = std::move(model_id);
    return ModelResidencyCoordinator(std::move(options), std::move(manager));
  }

  void register_model_for_test(const std::string& model_id,
                               int32_t num_layers) {
    ASSERT_TRUE(DistributedVmmCoordinator::get_instance()
                    .vmm_kv_page_allocator()
                    .register_model(model_id, num_layers));
  }

  void suspend_model_pages() {
    auto& page_allocator =
        DistributedVmmCoordinator::get_instance().vmm_kv_page_allocator();
    const auto plan = page_allocator.begin_suspend(model_id_);
    ASSERT_TRUE(plan.has_value());
    page_allocator.finish_suspend(model_id_);
  }

  void expect_resume_failure(bool map_failure) {
    ResumePageMapper mapper;
    ScopedResumePageAllocator injected_pages(mapper);
    auto& memory = DistributedVmmCoordinator::get_instance();
    auto& pages = memory.vmm_kv_page_allocator();
    ASSERT_TRUE(pages.register_model(model_id_, /*num_layers=*/2));
    const auto page = pages.alloc_kv_cache_page(model_id_, /*dp_rank=*/0);
    ASSERT_NE(page, nullptr);
    auto first = std::make_shared<RecordingWorkerClient>(model_id_);
    auto second = std::make_shared<RecordingWorkerClient>(model_id_);
    auto coordinator =
        make_coordinator(/*enabled=*/true, make_manager({first, second}));
    ASSERT_TRUE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
    ASSERT_EQ(memory.get_worker_free_page_counts(),
              std::vector<size_t>({8, 8}));
    memory.set_weight_page_count(model_id_, /*num_pages=*/3);
    mapper.map_result_ = !map_failure;

    for (int32_t attempt = 0; attempt < 2; ++attempt) {
      EXPECT_FALSE(
          coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
      EXPECT_TRUE(pages.is_suspended(model_id_));
      EXPECT_FALSE(mapper.mapped_);
      EXPECT_EQ(memory.get_worker_free_page_counts(),
                std::vector<size_t>({8, 8}));
      EXPECT_EQ(memory.get_weight_page_count(model_id_), 3);
      EXPECT_EQ(first->wakeup_calls_, 0);
      EXPECT_EQ(second->wakeup_calls_, 0);
    }
    EXPECT_EQ(mapper.unmap_calls_, map_failure ? 1 : 3);
  }

  Sequence make_prompt() {
    const std::vector<int32_t> tokens = {1, 2, 3, 4, 5};
    SequenceParams params;
    params.seq_capacity = tokens.size() + 1;
    params.sampling_param = &sampling_;
    params.stopping_checker = &stopping_;
    return Sequence(/*index=*/0,
                    tokens,
                    torch::Tensor{},
                    MMData{},
                    IncrementalDecoder("",
                                       tokens.size(),
                                       /*echo=*/false,
                                       /*skip_special_tokens=*/false),
                    params);
  }

  KVCacheManager physical_cache_{make_cache_options()};
  RequestSamplingParam sampling_;
  StoppingChecker stopping_;
  std::string model_id_;

 private:
  bool saved_enable_vmm_weights_ = false;
  bool saved_enable_rolling_load_ = false;
  int32_t saved_cached_layers_ = 0;
  bool saved_enable_vmm_kvcache_ = false;
  bool saved_vmm_elastic_ = true;
};

TEST_F(ModelResidencyCoordinatorTest, SleepDropsDevicePrefixesBeforePageReuse) {
  ResumePageMapper mapper;
  ScopedResumePageAllocator injected_pages(mapper);
  auto& pages =
      DistributedVmmCoordinator::get_instance().vmm_kv_page_allocator();
  ASSERT_TRUE(pages.register_model(model_id_, /*num_layers=*/2));
  auto worker = std::make_shared<RecordingWorkerClient>(model_id_);
  auto coordinator = make_coordinator(/*enabled=*/true, make_manager({worker}));

  // Keep the prefix on the padding page so eviction alone cannot unmap it.
  auto options = make_cache_options();
  options.model_id(model_id_).enable_vmm_kvcache(true).virtual_block_bytes(
      pages.page_size() / mapper.block_values_.size());
  KVCacheManager cache(options, /*dp_size=*/1, &pages);
  cache.reserve_virtual_memory_padding_blocks();
  int32_t scheduler_runs = 0;
  cache.scheduler_tasks()->set_wakeup([&] {
    ++scheduler_runs;
    cache.scheduler_tasks()->run_ready();
  });

  auto seed = make_prompt();
  ASSERT_TRUE(cache.allocate(&seed, /*num_tokens=*/4));
  const int32_t block_id = seed.kv_state().blocks(BlockType::KV)[0].id();
  mapper.block_values_.at(block_id) = 42;
  ASSERT_FALSE(coordinator.sleep(MasterStatus::LIGHT_SLEEP, cache));
  EXPECT_EQ(mapper.unmap_calls_, 0);
  seed.kv_state().set_kv_cache_tokens_num(4);
  cache.deallocate(&seed);
  ASSERT_EQ(cache.num_blocks_in_prefix_cache(), std::vector<size_t>{1});

  EXPECT_FALSE(coordinator.sleep(MasterStatus::WAKEUP, cache));
  EXPECT_EQ(scheduler_runs, 1);
  auto reader = make_prompt();
  cache.allocate_shared(&reader);
  ASSERT_EQ(reader.kv_cache_tokens_num(), 4u);
  EXPECT_EQ(reader.kv_state().blocks(BlockType::KV)[0].id(), block_id);
  ASSERT_FALSE(coordinator.sleep(MasterStatus::LIGHT_SLEEP, cache));
  EXPECT_EQ(worker->sleep_calls_, 0);
  EXPECT_EQ(mapper.unmap_calls_, 0);
  EXPECT_FALSE(coordinator.is_suspended());
  cache.deallocate(&reader);

  worker->sleep_result_ = false;
  ASSERT_FALSE(coordinator.sleep(MasterStatus::LIGHT_SLEEP, cache));
  ASSERT_TRUE(coordinator.is_suspended());
  EXPECT_EQ(cache.num_blocks_in_prefix_cache(), std::vector<size_t>{0});
  EXPECT_EQ(mapper.unmap_calls_, 1);
  worker->sleep_result_ = true;
  ASSERT_TRUE(coordinator.sleep(MasterStatus::LIGHT_SLEEP, cache));
  EXPECT_EQ(scheduler_runs, 3);
  EXPECT_EQ(mapper.unmap_calls_, 1);

  const std::string other = model_id_ + "_other";
  ASSERT_TRUE(pages.register_model(other, /*num_layers=*/2));
  auto page = pages.alloc_kv_cache_page(other, /*dp_rank=*/0);
  ASSERT_NE(page, nullptr);
  ASSERT_TRUE(mapper.mapped_);
  mapper.block_values_.fill(99);
  pages.free_kv_cache_pages(other, /*dp_rank=*/0, {page->page_id()});
  ASSERT_TRUE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::LIGHT_SLEEP)));
  ASSERT_TRUE(mapper.mapped_);

  ASSERT_EQ(mapper.block_values_.at(block_id), 99);
  auto restored = make_prompt();
  cache.allocate_shared(&restored);
  ASSERT_EQ(restored.kv_cache_tokens_num(), 0u);
  ASSERT_TRUE(cache.allocate(&restored, /*num_tokens=*/4));
  mapper.block_values_.at(restored.kv_state().blocks(BlockType::KV)[0].id()) =
      42;
  restored.kv_state().set_kv_cache_tokens_num(4);
  cache.deallocate(&restored);
  auto next = make_prompt();
  cache.allocate_shared(&next);
  ASSERT_EQ(next.kv_cache_tokens_num(), 4u);
  EXPECT_EQ(
      mapper.block_values_.at(next.kv_state().blocks(BlockType::KV)[0].id()),
      42);
  cache.deallocate(&next);
}

TEST_F(ModelResidencyCoordinatorTest,
       HybridModelsAlternateWithinPerWorkerBudgetsAndDiscardOldPrefixes) {
  ResumePageMapper mapper;
  ScopedResumePageAllocator injected_pages(mapper);
  auto& memory = DistributedVmmCoordinator::get_instance();
  auto& pages = memory.vmm_kv_page_allocator();
  WeightPageService service;
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  const auto workers =
      DistributedVmmCoordinatorTestPeer::connect_weight_workers(
          memory, "127.0.0.1:" + std::to_string(server.listen_address().port));

  const std::array<std::string, 2> models{model_id_, model_id_ + "_other"};
  std::array<std::unique_ptr<KVCacheManager>, 2> caches;
  std::array<std::unique_ptr<ModelResidencyCoordinator>, 2> residents;
  const auto initial = memory.get_worker_free_page_counts();
  for (size_t i = 0; i < models.size(); ++i) {
    const auto& id = models[i];
    ASSERT_TRUE(pages.register_partitioned_model(id, /*num_layers=*/2));
    auto options = make_cache_options();
    options.model_id(id)
        .enable_vmm_kvcache(true)
        .enable_linear_state(true)
        .linear_state_num_slots(8)
        .linear_state_chunk_stride(4);
    caches[i] =
        std::make_unique<KVCacheManager>(options, /*dp_size=*/1, &pages);
    caches[i]->reserve_virtual_memory_padding_blocks();
    caches[i]->scheduler_tasks()->set_wakeup(
        [&cache = *caches[i]] { cache.scheduler_tasks()->run_ready(); });
    residents[i] = std::make_unique<ModelResidencyCoordinator>(
        ModelResidencyCoordinator::Options{.enabled = true, .model_id = id},
        make_manager({std::make_shared<RecordingWorkerClient>(id),
                      std::make_shared<RecordingWorkerClient>(id)}));
    memory.set_weight_page_count(id, /*num_pages=*/2);
    ASSERT_TRUE(residents[i]->finish_initialization(MasterStatus::DEEP_SLEEP));
    EXPECT_EQ(memory.get_worker_free_page_counts(), initial);
  }

  const auto wake = make_wakeup_options(MasterStatus::DEEP_SLEEP);
  for (size_t turn = 0; turn < 6; ++turn) {
    SCOPED_TRACE(turn);
    const size_t i = turn % models.size();
    auto& cache = *caches[i];
    ASSERT_TRUE(residents[i]->wakeup(wake));
    EXPECT_EQ(memory.get_worker_free_page_counts(),
              std::vector<size_t>({4, 3}));
    const int32_t maps = mapper.map_calls_;
    EXPECT_FALSE(residents[1 - i]->wakeup(wake));
    EXPECT_EQ(mapper.map_calls_, maps);
    EXPECT_EQ(mapper.padding_owner_, models[i]);
    EXPECT_EQ(memory.get_worker_free_page_counts(),
              std::vector<size_t>({4, 3}));

    auto seed = make_prompt();
    cache.allocate_shared(&seed);
    ASSERT_EQ(seed.kv_cache_tokens_num(), 0u);
    ASSERT_TRUE(cache.allocate(&seed, /*num_tokens=*/4));
    seed.kv_state().set_kv_cache_tokens_num(4);
    ASSERT_TRUE(cache.allocate(&seed, /*num_tokens=*/5));
    cache.deallocate(&seed);
    auto reader = make_prompt();
    cache.allocate_shared(&reader);
    ASSERT_EQ(reader.kv_cache_tokens_num(), 4u);
    cache.deallocate(&reader);
    ASSERT_TRUE(residents[i]->sleep(MasterStatus::DEEP_SLEEP, cache));
    EXPECT_EQ(cache.num_blocks_in_prefix_cache(), std::vector<size_t>{0});
    EXPECT_TRUE(mapper.padding_owner_.empty());
    EXPECT_EQ(memory.get_worker_free_page_counts(), initial);
  }
}

TEST_F(ModelResidencyCoordinatorTest,
       WeightFailureRollsBackEveryPartitionBeforeRetry) {
  ResumePageMapper mapper;
  ScopedResumePageAllocator injected_pages(mapper);
  auto& memory = DistributedVmmCoordinator::get_instance();
  auto& pages = memory.vmm_kv_page_allocator();
  const auto initial = memory.get_worker_free_page_counts();
  ASSERT_TRUE(pages.register_partitioned_model(model_id_, /*num_layers=*/2));
  const VmmKVBlocks padding{{{CacheNamespace::MAIN, 0}, {0}},
                            {{CacheNamespace::MAIN, 1}, {0}}};
  ASSERT_TRUE(pages.reserve_blocks(model_id_, {padding}));
  auto worker = std::make_shared<RecordingWorkerClient>(model_id_);
  auto coordinator = make_coordinator(/*enabled=*/true, make_manager({worker}));
  memory.set_weight_page_count(model_id_, /*num_pages=*/2);
  ASSERT_TRUE(coordinator.finish_initialization(MasterStatus::DEEP_SLEEP));

  // With no memory RPC clients, weight allocation fails after remapping KV.
  for (int32_t attempt = 0; attempt < 2; ++attempt) {
    const int32_t maps = mapper.map_calls_;
    EXPECT_FALSE(
        coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
    EXPECT_TRUE(coordinator.is_suspended());
    EXPECT_EQ(mapper.map_calls_, maps + 1);
    EXPECT_EQ(mapper.unmap_calls_, mapper.map_calls_);
    EXPECT_TRUE(mapper.padding_owner_.empty());
    EXPECT_EQ(worker->wakeup_calls_, 0);
    EXPECT_EQ(memory.get_worker_free_page_counts(), initial);
  }
}

TEST_F(ModelResidencyCoordinatorTest,
       KvRestoreFailureReleasesWeightsAndKvReservationBeforeRetry) {
  expect_resume_failure(/*map_failure=*/true);
}

TEST_F(ModelResidencyCoordinatorTest,
       WeightRestoreFailureUnmapsKvAndPreservesSuspendedModel) {
  expect_resume_failure(/*map_failure=*/false);
}

TEST_F(ModelResidencyCoordinatorTest,
       ElasticRemoteWakeupRejectsBeforeRestoringModelResources) {
  KVCacheConfig::get_instance().enable_vmm_kvcache(true).vmm_elastic(true);
  ResumePageMapper mapper;
  ScopedResumePageAllocator injected_pages(mapper);
  auto& memory = DistributedVmmCoordinator::get_instance();
  auto& pages = memory.vmm_kv_page_allocator();
  ASSERT_TRUE(pages.register_model(model_id_, /*num_layers=*/2));
  const auto page = pages.alloc_kv_cache_page(model_id_, /*dp_rank=*/0);
  ASSERT_NE(page, nullptr);
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));
  ASSERT_TRUE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  memory.set_weight_page_count(model_id_, /*num_pages=*/3);
  const auto free_pages = memory.get_worker_free_page_counts();
  const int32_t map_calls = mapper.map_calls_;
  const int32_t unmap_calls = mapper.unmap_calls_;
  WakeupOptions options;
  options.master_status = MasterStatus::DEEP_SLEEP;
  options.remote_addrs = {"remote-weight-source"};

  EXPECT_FALSE(coordinator.wakeup(options));
  EXPECT_TRUE(pages.is_suspended(model_id_));
  EXPECT_EQ(memory.get_worker_free_page_counts(), free_pages);
  EXPECT_EQ(memory.get_weight_page_count(model_id_), 3);
  EXPECT_EQ(mapper.map_calls_, map_calls);
  EXPECT_EQ(mapper.unmap_calls_, unmap_calls);
  EXPECT_FALSE(mapper.mapped_);
  EXPECT_EQ(first->wakeup_calls_, 0);
  EXPECT_EQ(second->wakeup_calls_, 0);
}

TEST_F(ModelResidencyCoordinatorTest,
       DisabledOperationsPreserveOutputsAndModelState) {
  auto worker = std::make_shared<RecordingWorkerClient>(model_id_);
  auto coordinator =
      make_coordinator(/*enabled=*/false, make_manager({worker}));
  const MetadataModelLoader model_loader{};
  EXPECT_TRUE(coordinator.initialize_model(model_loader,
                                           /*num_layers=*/0,
                                           /*dp_size=*/0,
                                           /*tp_size=*/0,
                                           MasterStatus::DEEP_SLEEP));
  EXPECT_TRUE(coordinator.finish_initialization(MasterStatus::DEEP_SLEEP));
  EXPECT_FALSE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  EXPECT_FALSE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
  EXPECT_FALSE(DistributedVmmCoordinator::get_instance()
                   .vmm_kv_page_allocator()
                   .is_suspended(model_id_));
  EXPECT_EQ(worker->sleep_calls_, 0);
  EXPECT_EQ(worker->wakeup_calls_, 0);

  std::vector<size_t> free_pages = {3, 5};
  std::unordered_map<std::string, std::vector<WeightSegment>> weight_segments =
      {{"existing", {{7, 11}}}};
  coordinator.get_virtual_memory_info(free_pages, weight_segments);
  EXPECT_EQ(free_pages, std::vector<size_t>({3, 5}));
  ASSERT_EQ(weight_segments.size(), 1);
  ASSERT_EQ(weight_segments.count("existing"), 1);
  expect_weight_segments(weight_segments.at("existing"), {{7, 11}});
}

TEST_F(ModelResidencyCoordinatorTest,
       KvOnlyDoesNotRequireWeightMetadataOrReserveWeightPages) {
  LoadConfig::get_instance().enable_vmm_weights(false);
  auto worker = std::make_shared<RecordingWorkerClient>(model_id_);
  auto coordinator = make_coordinator(/*enabled=*/true, make_manager({worker}));
  const MetadataModelLoader model_loader{};
  auto& memory = DistributedVmmCoordinator::get_instance();
  const auto free_pages = memory.get_worker_free_page_counts();

  EXPECT_TRUE(coordinator.initialize_model(model_loader,
                                           /*num_layers=*/2,
                                           /*dp_size=*/1,
                                           /*tp_size=*/1,
                                           MasterStatus::WAKEUP));
  EXPECT_EQ(memory.get_weight_page_count(model_id_), 0);
  EXPECT_EQ(memory.get_worker_free_page_counts(), free_pages);
  EXPECT_TRUE(coordinator.finish_initialization(MasterStatus::DEEP_SLEEP));
  EXPECT_FALSE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  EXPECT_FALSE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
  EXPECT_FALSE(coordinator.is_suspended());
  EXPECT_EQ(worker->sleep_calls_, 0);
  EXPECT_EQ(worker->wakeup_calls_, 0);
}

TEST_F(ModelResidencyCoordinatorTest,
       WeightOnlyRestoresResidencyWithoutVirtualKvTensors) {
  KVCacheConfig::get_instance().enable_vmm_kvcache(false);
  const std::string model_id = model_id_ + "_weights_only";
  auto worker = std::make_shared<RecordingWorkerClient>(model_id);
  auto coordinator = make_coordinator(
      /*enabled=*/true, make_manager({worker}), model_id);
  MetadataModelLoader model_loader{};
  model_loader.total_weight_size_ = 1;
  auto& memory = DistributedVmmCoordinator::get_instance();
  const auto free_pages = memory.get_worker_free_page_counts();

  ASSERT_TRUE(coordinator.initialize_model(model_loader,
                                           /*num_layers=*/2,
                                           /*dp_size=*/1,
                                           /*tp_size=*/1,
                                           MasterStatus::DEEP_SLEEP));
  EXPECT_EQ(memory.get_weight_page_count(model_id), 21);
  ASSERT_TRUE(coordinator.finish_initialization(MasterStatus::DEEP_SLEEP));
  EXPECT_TRUE(coordinator.is_suspended());
  // Empty the recorded weight demand to exercise worker acknowledgements
  // without requiring a physical allocator or a device in this unit test.
  memory.set_weight_page_count(model_id, /*num_pages=*/0);
  EXPECT_TRUE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
  EXPECT_FALSE(coordinator.is_suspended());
  EXPECT_EQ(worker->wakeup_calls_, 1);
  EXPECT_EQ(memory.get_worker_free_page_counts(), free_pages);
  auto seed = make_prompt();
  ASSERT_TRUE(physical_cache_.allocate(&seed, /*num_tokens=*/4));
  seed.kv_state().set_kv_cache_tokens_num(4);
  physical_cache_.deallocate(&seed);
  ASSERT_TRUE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  EXPECT_EQ(physical_cache_.num_blocks_in_prefix_cache(),
            std::vector<size_t>{1});
  EXPECT_TRUE(coordinator.is_suspended());
  EXPECT_EQ(worker->sleep_calls_, 1);
}

TEST_F(ModelResidencyCoordinatorTest,
       RecordsSleepingWeightPagesWithoutAllocation) {
  const int64_t page_size =
      KVCacheConfig::get_instance().phy_page_granularity_size();
  MetadataModelLoader model_loader{};
  model_loader.total_weight_size_ = 5 * page_size + 1;
  const std::vector<MasterStatus> statuses = {MasterStatus::LIGHT_SLEEP,
                                              MasterStatus::DEEP_SLEEP};

  for (size_t index = 0; index < statuses.size(); ++index) {
    const std::string model_id =
        model_id_ + "_bootstrap_" + std::to_string(index);
    register_model_for_test(model_id, /*num_layers=*/2);
    auto first = std::make_shared<RecordingWorkerClient>(model_id);
    auto second = std::make_shared<RecordingWorkerClient>(model_id);
    auto coordinator = make_coordinator(
        /*enabled=*/true, make_manager({first, second}), model_id);

    ASSERT_TRUE(coordinator.initialize_model(model_loader,
                                             /*num_layers=*/2,
                                             /*dp_size=*/1,
                                             /*tp_size=*/2,
                                             statuses[index]));

    auto& memory_coordinator = DistributedVmmCoordinator::get_instance();
    EXPECT_EQ(memory_coordinator.get_model_parallel_strategy(model_id),
              std::make_pair(/*dp_size=*/1, /*tp_size=*/2));
    // 5 pages + 1 byte across two TP ranks needs 3 pages per worker, plus
    // the existing 20-page weight safety margin.
    EXPECT_EQ(memory_coordinator.get_weight_page_count(model_id), 23);
    EXPECT_EQ(memory_coordinator.get_worker_free_page_counts(),
              std::vector<size_t>({8, 8}));
    EXPECT_FALSE(
        memory_coordinator.vmm_kv_page_allocator().is_suspended(model_id));

    EXPECT_TRUE(coordinator.finish_initialization(statuses[index]));
    EXPECT_TRUE(
        memory_coordinator.vmm_kv_page_allocator().is_suspended(model_id));
    EXPECT_EQ(memory_coordinator.get_weight_page_count(model_id), 23);
    EXPECT_EQ(memory_coordinator.get_worker_free_page_counts(),
              std::vector<size_t>({8, 8}));
    EXPECT_EQ(first->sleep_calls_, 0);
    EXPECT_EQ(second->sleep_calls_, 0);
  }
}

TEST_F(ModelResidencyCoordinatorTest,
       RollingLoadBudgetsOnlyCachedDecoderLayers) {
  LoadConfig::get_instance()
      .enable_rolling_load(true)
      .rolling_load_num_cached_layers(2);
  const int64_t page_size =
      KVCacheConfig::get_instance().phy_page_granularity_size();
  MetadataModelLoader model_loader{};
  model_loader.total_weight_size_ = 100 * page_size;
  model_loader.non_decoder_weight_size_ = page_size + 1;
  model_loader.max_decoder_layer_weight_size_ = 3 * page_size + 1;
  const std::string model_id = model_id_ + "_rolling";
  register_model_for_test(model_id, /*num_layers=*/10);
  auto first = std::make_shared<RecordingWorkerClient>(model_id);
  auto second = std::make_shared<RecordingWorkerClient>(model_id);
  auto coordinator = make_coordinator(
      /*enabled=*/true, make_manager({first, second}), model_id);

  ASSERT_TRUE(coordinator.initialize_model(model_loader,
                                           /*num_layers=*/10,
                                           /*dp_size=*/1,
                                           /*tp_size=*/2,
                                           MasterStatus::LIGHT_SLEEP));

  auto& memory_coordinator = DistributedVmmCoordinator::get_instance();
  // Non-decoder weights + two cached layers total 7 pages + 3 bytes.
  // Two TP ranks need 4 pages each, plus the 20-page weight safety margin.
  EXPECT_EQ(memory_coordinator.get_weight_page_count(model_id), 24);
  EXPECT_EQ(memory_coordinator.get_worker_free_page_counts(),
            std::vector<size_t>({8, 8}));
  EXPECT_TRUE(coordinator.finish_initialization(MasterStatus::LIGHT_SLEEP));
  EXPECT_TRUE(
      memory_coordinator.vmm_kv_page_allocator().is_suspended(model_id));
  EXPECT_EQ(memory_coordinator.get_weight_page_count(model_id), 24);
}

TEST_F(ModelResidencyCoordinatorTest,
       InvalidWeightMetadataDoesNotAllocatePages) {
  LoadConfig::get_instance().enable_rolling_load(true);
  struct WeightMetadata {
    int64_t total_size;
    int64_t non_decoder_size;
    int64_t max_layer_size;
  };
  const std::vector<WeightMetadata> invalid_metadata = {
      {0, 16, 32}, {128, 0, 32}, {128, 129, 32}, {128, 16, 0}, {128, 16, -1}};

  for (size_t index = 0; index < invalid_metadata.size(); ++index) {
    MetadataModelLoader model_loader{};
    model_loader.total_weight_size_ = invalid_metadata[index].total_size;
    model_loader.non_decoder_weight_size_ =
        invalid_metadata[index].non_decoder_size;
    model_loader.max_decoder_layer_weight_size_ =
        invalid_metadata[index].max_layer_size;
    const std::string model_id =
        model_id_ + "_invalid_" + std::to_string(index);
    auto first = std::make_shared<RecordingWorkerClient>(model_id);
    auto second = std::make_shared<RecordingWorkerClient>(model_id);
    auto coordinator = make_coordinator(
        /*enabled=*/true, make_manager({first, second}), model_id);

    EXPECT_FALSE(coordinator.initialize_model(model_loader,
                                              /*num_layers=*/2,
                                              /*dp_size=*/1,
                                              /*tp_size=*/2,
                                              MasterStatus::DEEP_SLEEP));
    EXPECT_EQ(
        DistributedVmmCoordinator::get_instance().get_worker_free_page_counts(),
        std::vector<size_t>({8, 8}));
  }
}

TEST_F(ModelResidencyCoordinatorTest, AwakeInitializationLeavesModelAwake) {
  auto coordinator = make_coordinator(/*enabled=*/true, make_manager({}));

  EXPECT_TRUE(coordinator.finish_initialization(MasterStatus::WAKEUP));
  EXPECT_FALSE(DistributedVmmCoordinator::get_instance()
                   .vmm_kv_page_allocator()
                   .is_suspended(model_id_));
}

TEST_F(ModelResidencyCoordinatorTest, MissingWorkerManagerPreservesModelState) {
  auto coordinator = make_coordinator(/*enabled=*/true, nullptr);
  MetadataModelLoader model_loader{};
  model_loader.total_weight_size_ = 1;
  EXPECT_FALSE(coordinator.initialize_model(model_loader,
                                            /*num_layers=*/2,
                                            /*dp_size=*/1,
                                            /*tp_size=*/1,
                                            MasterStatus::DEEP_SLEEP));
  EXPECT_EQ(
      DistributedVmmCoordinator::get_instance().get_model_parallel_strategy(
          model_id_),
      std::make_pair(/*dp_size=*/1, /*tp_size=*/2));
  EXPECT_FALSE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  EXPECT_FALSE(DistributedVmmCoordinator::get_instance()
                   .vmm_kv_page_allocator()
                   .is_suspended(model_id_));

  suspend_model_pages();
  EXPECT_FALSE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
  EXPECT_TRUE(DistributedVmmCoordinator::get_instance()
                  .vmm_kv_page_allocator()
                  .is_suspended(model_id_));
}

TEST_F(ModelResidencyCoordinatorTest, EmptyWorkerManagerPreservesModelState) {
  auto coordinator = make_coordinator(/*enabled=*/true, make_manager({}));
  MetadataModelLoader model_loader{};
  model_loader.total_weight_size_ = 1;
  EXPECT_FALSE(coordinator.initialize_model(model_loader,
                                            /*num_layers=*/2,
                                            /*dp_size=*/1,
                                            /*tp_size=*/1,
                                            MasterStatus::DEEP_SLEEP));
  EXPECT_EQ(
      DistributedVmmCoordinator::get_instance().get_model_parallel_strategy(
          model_id_),
      std::make_pair(/*dp_size=*/1, /*tp_size=*/2));
  EXPECT_FALSE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  EXPECT_FALSE(DistributedVmmCoordinator::get_instance()
                   .vmm_kv_page_allocator()
                   .is_suspended(model_id_));

  suspend_model_pages();
  EXPECT_FALSE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
  EXPECT_TRUE(DistributedVmmCoordinator::get_instance()
                  .vmm_kv_page_allocator()
                  .is_suspended(model_id_));
}

TEST_F(ModelResidencyCoordinatorTest, ReportsSharedPageCountsWithoutWorkerRpc) {
  auto coordinator = make_coordinator(/*enabled=*/true, nullptr);
  std::vector<size_t> free_pages = {3, 5};
  std::unordered_map<std::string, std::vector<WeightSegment>> weight_segments =
      {{"stale", {{7, 11}}}};

  coordinator.get_virtual_memory_info(free_pages, weight_segments);

  EXPECT_EQ(free_pages, std::vector<size_t>({8, 8}));
  EXPECT_TRUE(weight_segments.empty());
}

TEST_F(ModelResidencyCoordinatorTest, BroadcastsLifecycleAfterPageTransitions) {
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));

  // An awake model cannot wake up again and must not dispatch to workers.
  EXPECT_FALSE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
  EXPECT_TRUE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  EXPECT_FALSE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  WakeupOptions options;
  options.master_status = MasterStatus::DEEP_SLEEP;
  EXPECT_TRUE(coordinator.wakeup(options));

  for (const auto& worker : {first, second}) {
    EXPECT_EQ(worker->sleep_calls_, 1);
    EXPECT_EQ(worker->sleep_status_, MasterStatus::DEEP_SLEEP);
    EXPECT_EQ(worker->sleep_transition_id_, 1);
    EXPECT_TRUE(worker->pages_sleeping_at_sleep_);
    EXPECT_EQ(worker->wakeup_calls_, 1);
    EXPECT_FALSE(worker->pages_awake_at_wakeup_);
    expect_wakeup_options(worker->wakeup_options_, options);
    EXPECT_EQ(worker->wakeup_options_.transition_id, 1);
  }
}

TEST_F(ModelResidencyCoordinatorTest,
       ReportsSleepFailureAfterCallingEveryWorker) {
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  first->sleep_result_ = false;
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));

  EXPECT_FALSE(coordinator.sleep(MasterStatus::LIGHT_SLEEP, physical_cache_));
  EXPECT_TRUE(DistributedVmmCoordinator::get_instance()
                  .vmm_kv_page_allocator()
                  .is_suspended(model_id_));
  EXPECT_EQ(first->sleep_calls_, 1);
  EXPECT_EQ(second->sleep_calls_, 1);
  EXPECT_TRUE(coordinator.is_suspended());

  // Successful workers keep their host state; only the missing ack retries.
  EXPECT_EQ(first->sleep_transition_id_, 1);
  EXPECT_EQ(second->sleep_transition_id_, 1);
  first->sleep_result_ = true;
  EXPECT_TRUE(coordinator.sleep(MasterStatus::LIGHT_SLEEP, physical_cache_));
  EXPECT_EQ(first->sleep_calls_, 2);
  EXPECT_EQ(second->sleep_calls_, 1);
  EXPECT_TRUE(coordinator.is_suspended());
  EXPECT_EQ(first->sleep_transition_id_, 1);
  EXPECT_EQ(second->sleep_transition_id_, 1);
}

TEST_F(ModelResidencyCoordinatorTest, SleepExceptionPreservesPendingState) {
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  first->sleep_exception_ = true;
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));

  EXPECT_FALSE(coordinator.sleep(MasterStatus::LIGHT_SLEEP, physical_cache_));
  EXPECT_TRUE(coordinator.is_suspended());
  EXPECT_EQ(first->sleep_calls_, 1);
  EXPECT_EQ(second->sleep_calls_, 1);
  EXPECT_FALSE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  EXPECT_EQ(first->sleep_calls_, 1);
  EXPECT_EQ(second->sleep_calls_, 1);

  first->sleep_exception_ = false;
  EXPECT_TRUE(coordinator.sleep(MasterStatus::LIGHT_SLEEP, physical_cache_));
  EXPECT_EQ(first->sleep_calls_, 2);
  EXPECT_EQ(second->sleep_calls_, 1);
}

TEST_F(ModelResidencyCoordinatorTest, InvalidSleepModeLeavesModelAwake) {
  auto worker = std::make_shared<RecordingWorkerClient>(model_id_);
  auto coordinator = make_coordinator(/*enabled=*/true, make_manager({worker}));
  EXPECT_FALSE(coordinator.sleep(MasterStatus::WAKEUP, physical_cache_));
  EXPECT_FALSE(coordinator.is_suspended());
  EXPECT_EQ(worker->sleep_calls_, 0);
}

TEST_F(ModelResidencyCoordinatorTest, WrongWakeupModePreservesSuspendedPages) {
  ResumePageMapper mapper;
  ScopedResumePageAllocator injected_pages(mapper);
  auto& memory = DistributedVmmCoordinator::get_instance();
  auto& pages = memory.vmm_kv_page_allocator();
  ASSERT_TRUE(pages.register_model(model_id_, /*num_layers=*/2));
  const auto page = pages.alloc_kv_cache_page(model_id_, /*dp_rank=*/0);
  ASSERT_NE(page, nullptr);
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  first->sleep_result_ = false;
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));
  ASSERT_FALSE(coordinator.sleep(MasterStatus::LIGHT_SLEEP, physical_cache_));
  const int32_t map_calls = mapper.map_calls_;
  const int32_t unmap_calls = mapper.unmap_calls_;

  for (const MasterStatus status :
       {MasterStatus::WAKEUP, MasterStatus::DEEP_SLEEP}) {
    EXPECT_FALSE(coordinator.wakeup(make_wakeup_options(status)));
    EXPECT_TRUE(coordinator.is_suspended());
    EXPECT_FALSE(mapper.mapped_);
    EXPECT_EQ(mapper.map_calls_, map_calls);
    EXPECT_EQ(mapper.unmap_calls_, unmap_calls);
    EXPECT_EQ(memory.get_worker_free_page_counts(),
              std::vector<size_t>({8, 8}));
    EXPECT_EQ(first->sleep_calls_, 1);
    EXPECT_EQ(second->sleep_calls_, 1);
    EXPECT_EQ(first->wakeup_calls_, 0);
    EXPECT_EQ(second->wakeup_calls_, 0);
  }

  first->sleep_result_ = true;
  EXPECT_TRUE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::LIGHT_SLEEP)));
  EXPECT_FALSE(coordinator.is_suspended());
  EXPECT_TRUE(mapper.mapped_);
  ASSERT_TRUE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  EXPECT_EQ(memory.get_worker_free_page_counts(), std::vector<size_t>({8, 8}));
}

TEST_F(ModelResidencyCoordinatorTest, NewSleepAdvancesTransitionGeneration) {
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));

  for (uint64_t generation = 1; generation <= 2; ++generation) {
    ASSERT_TRUE(coordinator.sleep(MasterStatus::LIGHT_SLEEP, physical_cache_));
    WakeupOptions options;
    options.master_status = MasterStatus::LIGHT_SLEEP;
    options.transition_id = 99;
    ASSERT_TRUE(coordinator.wakeup(options));
    for (const auto& worker : {first, second}) {
      EXPECT_EQ(worker->sleep_transition_id_, generation);
      EXPECT_EQ(worker->wakeup_options_.transition_id, generation);
    }
  }
}

TEST_F(ModelResidencyCoordinatorTest, WakeupCompletesPendingSleepBeforeMap) {
  ResumePageMapper mapper;
  ScopedResumePageAllocator injected_pages(mapper);
  auto& memory = DistributedVmmCoordinator::get_instance();
  auto& pages = memory.vmm_kv_page_allocator();
  ASSERT_TRUE(pages.register_model(model_id_, /*num_layers=*/2));
  const auto page = pages.alloc_kv_cache_page(model_id_, /*dp_rank=*/0);
  ASSERT_NE(page, nullptr);
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  first->sleep_result_ = false;
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));
  EXPECT_FALSE(coordinator.sleep(MasterStatus::LIGHT_SLEEP, physical_cache_));
  const int32_t map_calls = mapper.map_calls_;
  const int32_t unmap_calls = mapper.unmap_calls_;

  EXPECT_FALSE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::LIGHT_SLEEP)));
  EXPECT_TRUE(coordinator.is_suspended());
  EXPECT_FALSE(mapper.mapped_);
  EXPECT_EQ(mapper.map_calls_, map_calls);
  EXPECT_EQ(mapper.unmap_calls_, unmap_calls);
  EXPECT_EQ(memory.get_worker_free_page_counts(), std::vector<size_t>({8, 8}));
  EXPECT_EQ(first->sleep_calls_, 2);
  EXPECT_EQ(second->sleep_calls_, 1);
  EXPECT_EQ(first->wakeup_calls_, 0);
  EXPECT_EQ(second->wakeup_calls_, 0);

  first->sleep_result_ = true;
  EXPECT_TRUE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::LIGHT_SLEEP)));
  EXPECT_FALSE(coordinator.is_suspended());
  EXPECT_TRUE(mapper.mapped_);
  EXPECT_EQ(first->sleep_calls_, 3);
  EXPECT_EQ(second->sleep_calls_, 1);
  EXPECT_EQ(first->wakeup_calls_, 1);
  EXPECT_EQ(second->wakeup_calls_, 1);
  EXPECT_EQ(mapper.map_calls_, map_calls + 1);
  EXPECT_EQ(first->sleep_transition_id_, 1);
  EXPECT_EQ(second->sleep_transition_id_, 1);
  EXPECT_EQ(first->wakeup_options_.transition_id, 1);
  EXPECT_EQ(second->wakeup_options_.transition_id, 1);
  ASSERT_TRUE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  EXPECT_EQ(memory.get_worker_free_page_counts(), std::vector<size_t>({8, 8}));
}

TEST_F(ModelResidencyCoordinatorTest,
       AssignsP2pSourcesAndSegmentsByWorkerRank) {
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));
  suspend_model_pages();

  WakeupOptions options;
  options.master_status = MasterStatus::DEEP_SLEEP;
  options.remote_addrs = {"source-0", "source-1"};
  options.src_weight_segments = {{{32, 8}, {64, 16}}, {{128, 32}}};
  EXPECT_TRUE(coordinator.wakeup(options));

  WakeupOptions first_options;
  first_options.master_status = MasterStatus::DEEP_SLEEP;
  first_options.remote_addrs = {"source-0"};
  first_options.src_weight_segments = {{{32, 8}, {64, 16}}};
  expect_wakeup_options(first->wakeup_options_, first_options);
  WakeupOptions second_options;
  second_options.master_status = MasterStatus::DEEP_SLEEP;
  second_options.remote_addrs = {"source-1"};
  second_options.src_weight_segments = {{{128, 32}}};
  expect_wakeup_options(second->wakeup_options_, second_options);
  EXPECT_EQ(first->wakeup_calls_, 1);
  EXPECT_EQ(second->wakeup_calls_, 1);
}

TEST_F(ModelResidencyCoordinatorTest,
       MissingP2pSegmentsStayEmptyForTheCorrespondingRank) {
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));
  suspend_model_pages();

  WakeupOptions options;
  options.master_status = MasterStatus::LIGHT_SLEEP;
  options.remote_addrs = {"source-0", "source-1"};
  options.src_weight_segments = {{{32, 8}}};
  EXPECT_TRUE(coordinator.wakeup(options));

  WakeupOptions second_options;
  second_options.master_status = MasterStatus::LIGHT_SLEEP;
  second_options.remote_addrs = {"source-1"};
  expect_wakeup_options(second->wakeup_options_, second_options);
  ASSERT_EQ(first->wakeup_options_.src_weight_segments.size(), 1);
  expect_weight_segments(first->wakeup_options_.src_weight_segments.front(),
                         {{32, 8}});
}

TEST_F(ModelResidencyCoordinatorTest,
       BroadcastsSharedSourcesWhenRankCountsDiffer) {
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));
  suspend_model_pages();

  WakeupOptions options;
  options.master_status = MasterStatus::DEEP_SLEEP;
  options.remote_addrs = {"shared-source"};
  options.src_weight_segments = {{{32, 8}, {64, 16}}};
  EXPECT_TRUE(coordinator.wakeup(options));

  expect_wakeup_options(first->wakeup_options_, options);
  expect_wakeup_options(second->wakeup_options_, options);
}

TEST_F(ModelResidencyCoordinatorTest,
       ReportsWakeupFailureAfterCallingEveryWorker) {
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  first->wakeup_result_ = false;
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));
  suspend_model_pages();

  EXPECT_FALSE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
  EXPECT_EQ(first->wakeup_calls_, 1);
  EXPECT_EQ(second->wakeup_calls_, 1);
  EXPECT_TRUE(coordinator.is_suspended());

  first->wakeup_result_ = true;
  EXPECT_TRUE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
  EXPECT_FALSE(coordinator.is_suspended());
  EXPECT_EQ(first->wakeup_calls_, 2);
  EXPECT_EQ(second->wakeup_calls_, 1);
}

TEST_F(ModelResidencyCoordinatorTest, WakeupRetryRetainsMappedPagesAndBudget) {
  ResumePageMapper mapper;
  ScopedResumePageAllocator injected_pages(mapper);
  auto& memory = DistributedVmmCoordinator::get_instance();
  auto& pages = memory.vmm_kv_page_allocator();
  ASSERT_TRUE(pages.register_model(model_id_, /*num_layers=*/2));
  const auto page = pages.alloc_kv_cache_page(model_id_, /*dp_rank=*/0);
  ASSERT_NE(page, nullptr);
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));
  ASSERT_TRUE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  first->wakeup_result_ = false;
  const int32_t map_calls = mapper.map_calls_;
  const int32_t unmap_calls = mapper.unmap_calls_;

  EXPECT_FALSE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
  EXPECT_TRUE(coordinator.is_suspended());
  EXPECT_TRUE(mapper.mapped_);
  EXPECT_EQ(mapper.map_calls_, map_calls + 1);
  EXPECT_EQ(mapper.unmap_calls_, unmap_calls);
  const auto reserved_free_pages = memory.get_worker_free_page_counts();
  EXPECT_EQ(reserved_free_pages, std::vector<size_t>({4, 4}));
  // A conflicting transition must reject instead of waiting on RESUMING.
  EXPECT_FALSE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));

  first->wakeup_result_ = true;
  EXPECT_TRUE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
  EXPECT_FALSE(coordinator.is_suspended());
  EXPECT_TRUE(mapper.mapped_);
  EXPECT_EQ(mapper.map_calls_, map_calls + 1);
  EXPECT_EQ(mapper.unmap_calls_, unmap_calls);
  EXPECT_EQ(memory.get_worker_free_page_counts(), reserved_free_pages);
  EXPECT_EQ(first->wakeup_calls_, 2);
  EXPECT_EQ(second->wakeup_calls_, 1);
  ASSERT_TRUE(coordinator.sleep(MasterStatus::DEEP_SLEEP, physical_cache_));
  EXPECT_EQ(memory.get_worker_free_page_counts(), std::vector<size_t>({8, 8}));
}

TEST_F(ModelResidencyCoordinatorTest, WakeupExceptionPreservesPendingState) {
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  first->wakeup_exception_ = true;
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));
  suspend_model_pages();

  EXPECT_FALSE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
  EXPECT_TRUE(coordinator.is_suspended());
  EXPECT_EQ(first->wakeup_calls_, 1);
  EXPECT_EQ(second->wakeup_calls_, 1);

  first->wakeup_exception_ = false;
  EXPECT_TRUE(
      coordinator.wakeup(make_wakeup_options(MasterStatus::DEEP_SLEEP)));
  EXPECT_FALSE(coordinator.is_suspended());
  EXPECT_EQ(first->wakeup_calls_, 2);
  EXPECT_EQ(second->wakeup_calls_, 1);
}

TEST_F(ModelResidencyCoordinatorTest, WakeupRetryRejectsChangedOptions) {
  KVCacheConfig::get_instance().enable_vmm_kvcache(true).vmm_elastic(false);
  auto first = std::make_shared<RecordingWorkerClient>(model_id_);
  auto second = std::make_shared<RecordingWorkerClient>(model_id_);
  first->wakeup_result_ = false;
  auto coordinator =
      make_coordinator(/*enabled=*/true, make_manager({first, second}));
  suspend_model_pages();
  WakeupOptions options;
  options.master_status = MasterStatus::LIGHT_SLEEP;
  options.remote_addrs = {"source-0", "source-1"};
  options.src_weight_segments = {{{32, 8}}, {{64, 16}}};
  EXPECT_FALSE(coordinator.wakeup(options));

  std::vector<WakeupOptions> changed_options(6, options);
  changed_options[0].master_status = MasterStatus::DEEP_SLEEP;
  changed_options[1].remote_addrs[0] = "another-source";
  changed_options[2].src_weight_segments.clear();
  changed_options[3].src_weight_segments[0][0].offset = 128;
  changed_options[4].src_weight_segments[1][0].size = 32;
  changed_options[5].src_weight_segments[0].clear();
  for (const auto& changed : changed_options) {
    EXPECT_FALSE(coordinator.wakeup(changed));
    EXPECT_TRUE(coordinator.is_suspended());
    EXPECT_EQ(first->wakeup_calls_, 1);
    EXPECT_EQ(second->wakeup_calls_, 1);
  }

  first->wakeup_result_ = true;
  options.transition_id = 123;
  EXPECT_TRUE(coordinator.wakeup(options));
  EXPECT_FALSE(coordinator.is_suspended());
  EXPECT_EQ(first->wakeup_calls_, 2);
  EXPECT_EQ(second->wakeup_calls_, 1);
  EXPECT_EQ(first->wakeup_options_.transition_id, 0);
  EXPECT_EQ(second->wakeup_options_.transition_id, 0);
  WakeupOptions first_options;
  first_options.master_status = options.master_status;
  first_options.remote_addrs = {"source-0"};
  first_options.src_weight_segments = {{{32, 8}}};
  expect_wakeup_options(first->wakeup_options_, first_options);
}

}  // namespace xllm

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

#include "core/kv_cache/transfer/hierarchy_kv_transfer.h"

#include <gtest/gtest.h>

#if defined(USE_NPU)
#include <acl/acl.h>

#include "core/framework/parallel_state/process_group.h"
#endif

#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string_view>
#include <vector>

#include "core/framework/batch/batch_group.h"
#include "core/framework/request/sequence.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/manager/block_manager_pool.h"
#include "core/kv_cache/transfer/kv_transfer_coordinator_base.h"
#include "framework/model/model_args.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "tests/core/kv_cache/dcp_indexer_test_fixture.h"

namespace xllm {
namespace {

TEST(HierarchyKVTransferTest, RoundTripPublishesStrategyLayerReadyGranularity) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator device is required for hierarchy KV transfer.";
  }

  constexpr int64_t kBlockCount = 2;
  constexpr int64_t kBlockSize = 4;
  constexpr int64_t kLayerCount = 4;
  constexpr int64_t kSourceBlockId = 0;
  constexpr int64_t kDestinationBlockId = 1;
  constexpr uint64_t kBatchId = 7;

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  KVCacheCapacity capacity;
  capacity.n_blocks(kBlockCount).block_size(kBlockSize);
  ModelArgs model_args;
  model_args.model_type("test_model")
      .n_layers(kLayerCount)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(8);
  const KVCacheShape cache_shape(capacity, model_args, /*world_size=*/1);

  KVCacheCreateOptions create_options;
  create_options.device(device.unwrap())
      .dtype(torch::kFloat32)
      .num_layers(kLayerCount)
      .model_type("test_model");
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, cache_shape, create_options);
  ASSERT_EQ(caches.size(), static_cast<size_t>(kLayerCount));

  for (size_t layer_index = 0; layer_index < caches.size(); ++layer_index) {
    const double layer_value = static_cast<double>(layer_index);
    caches[layer_index].get_k_cache()[kSourceBlockId].fill_(3.0 + layer_value);
    caches[layer_index].get_v_cache()[kSourceBlockId].fill_(7.0 + layer_value);
    caches[layer_index].get_k_cache()[kDestinationBlockId].zero_();
    caches[layer_index].get_v_cache()[kDestinationBlockId].zero_();
  }
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  HierarchyKVTransfer::Options transfer_options;
  transfer_options.layers(kLayerCount)
      .host_blocks_factor(2.0)
      .layers_wise_copy_batchs(2);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  HierarchyKVTransfer transfer(transfer_options,
                               device.unwrap(),
                               compute_stream.get(),
                               &caches,
                               cache_shape,
                               create_options);

  GTEST_FLAG_SET(death_test_style, "threadsafe");
  LlmModelParams missing_storage;
  ModelParamsView missing(missing_storage);
  missing.meta.batch_id = kBatchId;
  missing.meta.requires_host_restore = true;
  EXPECT_DEATH(transfer.bind_load_synchronizer(missing),
               "Missing Host restore handle");

  BlockTransferInfo offload_info(kSourceBlockId, /*dst_block_id=*/0);
  offload_info.block_type = BlockType::KV;
  offload_info.transfer_type = TransferType::D2H2G;
  EXPECT_EQ(transfer.transfer_kv_blocks(kBatchId, {offload_info}), 1U);

  BlockTransferInfo load_info(/*src_block_id=*/0, kDestinationBlockId);
  load_info.block_type = BlockType::KV;
  load_info.transfer_type = TransferType::H2D;
  EXPECT_EQ(transfer.transfer_kv_blocks(kBatchId, {load_info}), 1U);

  LlmModelParams input_storage;
  ModelParamsView input_params(input_storage);
  input_params.meta.batch_id = kBatchId;
  input_params.meta.requires_host_restore = true;
  transfer.bind_load_synchronizer(input_params);
  ASSERT_NE(input_params.parallel.layer_wise_load_synchronizer, nullptr);
  EXPECT_FALSE(input_params.meta.requires_host_restore);
  const auto synchronizer = input_params.parallel.layer_wise_load_synchronizer;
  transfer.bind_load_synchronizer(input_params);
  EXPECT_EQ(input_params.parallel.layer_wise_load_synchronizer, synchronizer);
  EXPECT_FALSE(input_params.meta.requires_host_restore);
  missing.meta.batch_id = kBatchId;
  EXPECT_DEATH(transfer.bind_load_synchronizer(missing),
               "Missing Host restore handle");
  EXPECT_EQ(input_params.parallel.layer_wise_load_synchronizer->size(), 2U);
  EXPECT_EQ(input_params.parallel.layers_per_event, 2U);
  for (uint32_t layer_index = 0; layer_index < kLayerCount; ++layer_index) {
    ASSERT_TRUE(input_params.parallel.synchronize_layer(layer_index));
  }

  for (KVCache& cache : caches) {
    EXPECT_TRUE(torch::equal(cache.get_k_cache()[kSourceBlockId],
                             cache.get_k_cache()[kDestinationBlockId]));
    EXPECT_TRUE(torch::equal(cache.get_v_cache()[kSourceBlockId],
                             cache.get_v_cache()[kDestinationBlockId]));
  }
}

// Uses real Host tensors and DMA while keeping the manager test independent
// of RPC setup. The transfer adapter certifies the same physical completion.
class DirectHierarchyTransfer final : public KVTransferCoordinatorBase {
 public:
  explicit DirectHierarchyTransfer(HierarchyKVTransfer& transfer)
      : transfer_(transfer) {}

  std::vector<folly::SemiFuture<uint32_t>> transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      const std::vector<BlockTransferInfo>& infos) override {
    std::vector<folly::SemiFuture<uint32_t>> results;
    results.reserve(1);
    results.emplace_back(folly::makeSemiFuture(
        transfer_.transfer_kv_blocks(/*batch_id=*/0, infos)));
    return results;
  }

  std::vector<folly::SemiFuture<uint32_t>> transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      uint64_t batch_id,
      const std::vector<BlockTransferInfo>& infos) override {
    const uint32_t copied = transfer_.transfer_kv_blocks(batch_id, infos);
    EXPECT_TRUE(transfer_.wait_for_load(batch_id));
    std::vector<folly::SemiFuture<uint32_t>> results;
    results.reserve(1);
    results.emplace_back(folly::makeSemiFuture(copied));
    return results;
  }

  void prefetch_from_storage(
      uint32_t /*dp_rank*/,
      std::shared_ptr<const StoragePrefetchRequest> /*request*/,
      PrefetchResult::StopPredicate /*stop_requested*/,
      PrefetchResult::DoneCallback /*done*/) override {
    ADD_FAILURE() << "Host round trip does not read Store.";
  }

 private:
  HierarchyKVTransfer& transfer_;
};

void check_host_restore_after_source_reuse(bool fabric) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "An accelerator device is required for Host offload.";
  }
  constexpr int64_t kBlockSize = 4;
  constexpr int64_t kBlockCount = 8;
  constexpr int64_t kLayers = 2;
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  ModelArgs model_args;
  model_args.model_type("test_model")
      .n_layers(kLayers)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(8);
  KVCacheCapacity capacity;
  capacity.n_blocks(kBlockCount).block_size(kBlockSize);
  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);
  KVCacheCreateOptions create;
  create.device(device.unwrap())
      .dtype(torch::kFloat32)
      .num_layers(kLayers)
      .model_type("test_model");
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, create);
  HierarchyKVTransfer::Options transfer_options;
  transfer_options.layers(kLayers)
      .enable_fabric_host_kv(fabric)
      .host_blocks_factor(2.0)
      .layers_wise_copy_batchs(2);
  auto stream = device.current_stream();
  HierarchyKVTransfer transfer(
      transfer_options, device.unwrap(), stream.get(), &caches, shape, create);
  auto adapter = std::make_shared<DirectHierarchyTransfer>(transfer);
  BlockManagerPool::Options options;
  options.num_blocks(kBlockCount)
      .host_num_blocks(2 * kBlockCount)
      .block_size(kBlockSize)
      .enable_prefix_cache(true)
      .enable_host_offload(true);
  BlockManagerPool pool(options,
                        /*dp_size=*/1,
                        /*page_allocator=*/nullptr,
                        std::nullopt,
                        std::nullopt,
                        adapter);
  RequestSamplingParam sampling;
  StoppingChecker stopping;
  stopping.set_max_generated_tokens(16);
  SequenceParams params;
  params.seq_capacity = 64;
  params.sampling_param = &sampling;
  params.stopping_checker = &stopping;
  const std::vector<int32_t> tokens{1, 2, 3, 4, 5, 6, 7, 8, 9};
  Sequence source(/*index=*/0,
                  tokens,
                  torch::Tensor(),
                  MMData(),
                  IncrementalDecoder("", 1, false, false),
                  params);
  ASSERT_TRUE(pool.allocate(&source, tokens.size()));
  std::vector<std::vector<torch::Tensor>> expected;
  expected.resize(caches.size());
  for (size_t layer = 0; layer < caches.size(); ++layer) {
    expected[layer].reserve(4);
    for (size_t block = 0; block < 2; ++block) {
      const int32_t id = source.kv_state().blocks(BlockType::KV)[block].id();
      const double value = static_cast<double>(layer * 100 + block * 10);
      caches[layer].get_k_cache()[id].fill_(value + 3);
      caches[layer].get_v_cache()[id].fill_(value + 7);
      expected[layer].emplace_back(caches[layer].get_k_cache()[id].cpu());
      expected[layer].emplace_back(caches[layer].get_v_cache()[id].cpu());
    }
  }
  ASSERT_EQ(device.synchronize_default_stream(), 0);
  source.kv_state().set_kv_cache_tokens_num(8);
  pool.deallocate(&source);
  pool.transfer_blocks();
  EXPECT_TRUE(pool.has_pending_async_block_release());
  pool.drain_prefetch_completions();
  EXPECT_FALSE(pool.has_pending_async_block_release());

  // Allocate the full usable device pool, evicting source prefixes, then
  // overwrite the original tensor contents before restoring from Host.
  Sequence pressure(/*index=*/1,
                    std::vector<int32_t>(29, 99),
                    torch::Tensor(),
                    MMData(),
                    IncrementalDecoder("", 1, false, false),
                    params);
  ASSERT_TRUE(pool.allocate(&pressure, /*num_tokens=*/28));
  pool.deallocate_without_cache(&pressure);
  for (KVCache& cache : caches) {
    cache.get_k_cache().zero_();
    cache.get_v_cache().zero_();
  }
  ASSERT_EQ(device.synchronize_default_stream(), 0);
  Sequence restored(/*index=*/2,
                    tokens,
                    torch::Tensor(),
                    MMData(),
                    IncrementalDecoder("", 1, false, false),
                    params);
  ASSERT_TRUE(pool.allocate(&restored, tokens.size()));
  EXPECT_EQ(restored.kv_cache_tokens_num(), 8u);
  EXPECT_EQ(restored.kv_state().num_cached_blocks(BlockType::KV), 0u);
  BatchGroup batches(/*dp_size=*/1);
  batches[0].add(&restored, /*allowed_max_token=*/1);
  pool.transfer_blocks(batches);
  pool.drain_prefetch_completions();
  EXPECT_EQ(restored.kv_state().num_cached_blocks(BlockType::KV), 2u);
  for (size_t layer = 0; layer < caches.size(); ++layer) {
    for (size_t block = 0; block < 2; ++block) {
      const int32_t id = restored.kv_state().blocks(BlockType::KV)[block].id();
      EXPECT_TRUE(torch::equal(caches[layer].get_k_cache()[id].cpu(),
                               expected[layer][block * 2]));
      EXPECT_TRUE(torch::equal(caches[layer].get_v_cache()[id].cpu(),
                               expected[layer][block * 2 + 1]));
    }
  }
  pool.deallocate_without_cache(&restored);
  transfer.shutdown();
}

TEST(HierarchyKVTransferTest,
     CacheOffloadCoordinatorRestoresValuesAfterSourceReuse) {
  check_host_restore_after_source_reuse(/*fabric=*/false);
}

#if defined(USE_NPU)
::testing::AssertionResult fabric_available(int64_t required_pages) {
  if (Platform::device_count() < 1) {
    return ::testing::AssertionFailure()
           << "Fabric KV transfer requires an NPU.";
  }
  const char* soc = aclrtGetSocName();
  const std::string_view model = soc ? soc : "";
  if (model != "Ascend910_9382" && model != "Ascend910_9392" &&
      model != "Ascend910B2") {
    return ::testing::AssertionFailure()
           << "Fabric KV transfer is unavailable on " << model;
  }
  std::ifstream free_pages(
      "/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages");
  int64_t pages = 0;
  if (!(free_pages >> pages) || pages < required_pages) {
    return ::testing::AssertionFailure()
           << "Requires " << required_pages << " free 2 MiB HugeTLB pages.";
  }
  return ::testing::AssertionSuccess();
}

TEST(HierarchyKVTransferTest, FabricRestoresValuesAfterSourceReuse) {
  const auto available = fabric_available(4);
  if (!available) {
    GTEST_SKIP() << available.message();
  }
  check_host_restore_after_source_reuse(/*fabric=*/true);
}

// Launch with torchrun --standalone --nproc-per-node=4 --no-python and this
// test's gtest filter. A second rendezvous port is supplied for the C++ group.
TEST(HierarchyKVTransferTest, FabricRestoresSharedShardsAcrossTpLayouts) {
  const char* port = std::getenv("XLLM_TEST_PROCESS_GROUP_PORT");
  if (port == nullptr || std::getenv("LOCAL_WORLD_SIZE") == nullptr ||
      std::string_view(std::getenv("LOCAL_WORLD_SIZE")) != "4") {
    GTEST_SKIP() << "Requires four local ranks and a C++ rendezvous port.";
  }
  const auto available = fabric_available(16);
  if (!available) GTEST_SKIP() << available.message();

  const int rank = std::stoi(std::getenv("LOCAL_RANK"));
  Device device(rank);
  device.set_device();
  device.init_device_context();
  auto group = create_process_group(rank,
                                    4,
                                    4,
                                    std::stoi(port),
                                    false,
                                    "127.0.0.1",
                                    "fabric_host_test",
                                    device.unwrap());
  auto stream = device.current_stream();
  struct Layout {
    int tp_size;
    int kv_heads;
    std::array<int, 4> expected_writer_tp;
  };
  const Layout layouts[] = {{2, 1, {0, 0, 0, 0}},
                            {2, 4, {0, 1, 0, 1}},
                            {4, 2, {0, 0, 2, 2}},
                            {4, 4, {0, 1, 2, 3}}};
  for (const auto& [tp_size, kv_heads, expected_writer_tp] : layouts) {
    SCOPED_TRACE(tp_size);
    SCOPED_TRACE(kv_heads);
    const int tp_rank = rank % tp_size;
    const int source_dp_start = 4 - tp_size;
    ModelArgs model;
    model.model_type("test_model")
        .n_layers(1)
        .n_heads(24)
        .n_kv_heads(kv_heads)
        .head_dim(256);
    KVCacheCapacity capacity;
    capacity.n_blocks(2).block_size(128);
    KVCacheShape shape(capacity, model, tp_size);
    shape.set_shared_fabric_host_storage(true);
    KVCacheCreateOptions create;
    create.device(device.unwrap())
        .dtype(torch::kBFloat16)
        .num_layers(1)
        .model_type("test_model");
    std::vector<KVCache> caches;
    allocate_kv_caches(caches, shape, create);

    HierarchyKVTransfer::Options options;
    options.world_group = group.get();
    options.workers_per_dp(tp_size)
        .layers(1)
        .enable_fabric_host_kv(true)
        .host_blocks_factor(2.0);
    HierarchyKVTransfer transfer(options, device.unwrap());
    HierarchyKVTransfer::CacheRegistration registration;
    registration.tensor_layout.tp_size = tp_size;
    registration.tensor_layout.tp_rank = tp_rank;
    registration.tensor_layout.kv_head_count = kv_heads;
    registration.kv_cache_shape = shape;
    registration.device_kv_caches = &caches;
    registration.create_options = create;
    registration.producer_stream = stream.get();
    transfer.register_cache(std::move(registration));
    ASSERT_TRUE(transfer.finalize_registration());

    auto key = caches.front().get_k_cache();
    auto value = caches.front().get_v_cache();
    key.zero_();
    value.zero_();
    if (rank >= source_dp_start) {
      key[0].fill_(17 + tp_rank);
      value[0].fill_(53 + tp_rank);
    }
    BlockTransferInfo save(/*src=*/0, /*dst=*/0);
    save.transfer_type = TransferType::D2H2G;
    // Later replicas carry distinct poison values. They must leave the owner's
    // Host row intact, while genuine shards must each write their own bytes.
    for (int writer = source_dp_start; writer < 4; ++writer) {
      if (rank == writer) EXPECT_EQ(transfer.transfer_kv_blocks(0, {save}), 1u);
      group->barrier();
    }
    key[0].zero_();
    value[0].zero_();
    if (rank < tp_size) {
      BlockTransferInfo load(/*src=*/0, /*dst=*/1);
      load.transfer_type = TransferType::H2D;
      EXPECT_EQ(transfer.transfer_kv_blocks(1, {load}), 1u);
      EXPECT_TRUE(transfer.wait_for_load(1));
      const int shard = expected_writer_tp[rank];
      EXPECT_TRUE(key[1].cpu().eq(17 + shard).all().item<bool>());
      EXPECT_TRUE(value[1].cpu().eq(53 + shard).all().item<bool>());
      EXPECT_TRUE(key[0].cpu().eq(0).all().item<bool>());
    }
    group->barrier();
    transfer.shutdown();
  }
}

TEST(HierarchyKVTransferTest, FabricRestoresHybridTargetAndDraftCheckpoints) {
  const auto available = fabric_available(12);
  if (!available) {
    GTEST_SKIP() << available.message();
  }
  Device device(0);
  device.set_device();
  device.init_device_context();
  auto stream = device.current_stream();
  constexpr int64_t kSlots = 4;
  constexpr int64_t kDraftWidth = 3;
  KVCacheCapacity capacity;
  capacity.n_blocks(kSlots)
      .block_size(4)
      .num_linear_state_blocks(kSlots)
      .linear_conv_state_len(3 + kDraftWidth)
      .linear_ssm_checkpoint_stride(1 + kDraftWidth);
  ModelArgs args;
  args.model_type("qwen3_5_text")
      .n_layers(2)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(16)
      .full_attention_interval(2)
      .linear_num_key_heads(1)
      .linear_num_value_heads(1)
      .linear_key_head_dim(16)
      .linear_value_head_dim(16);
  const KVCacheShape shape(capacity, args, 1);
  KVCacheCreateOptions options;
  options.device(device.unwrap())
      .dtype(torch::kBFloat16)
      .ssm_dtype(torch::kFloat32)
      .model_type(args.model_type())
      .num_layers(2)
      .enable_linear_attention(true)
      .full_attention_interval(2)
      .layer_types({"linear_attention", "full_attention"});
  std::vector<KVCache> target, draft;
  allocate_kv_caches(target, shape, options);
  auto draft_options = options;
  draft_options.num_layers(1).enable_linear_attention(false).layer_types(
      {"full_attention"});
  allocate_kv_caches(draft, shape, draft_options);
  HierarchyKVTransfer::Options transfer_options;
  transfer_options.host_blocks_factor(2.0)
      .enable_fabric_host_kv(true)
      .layers_wise_copy_batchs(2);
  HierarchyKVTransfer transfer(transfer_options, device.unwrap());
  transfer.register_cache({.role = HierarchyKVTransfer::CacheRole::TARGET,
                           .device_kv_caches = &target,
                           .kv_cache_shape = shape,
                           .create_options = options,
                           .producer_stream = stream.get()});
  transfer.register_cache({.role = HierarchyKVTransfer::CacheRole::DRAFT,
                           .device_kv_caches = &draft,
                           .kv_cache_shape = shape,
                           .create_options = draft_options,
                           .producer_stream = stream.get()});
  ASSERT_TRUE(transfer.finalize_registration());

  // Flatten each physical slot into rows. Only the committed prefix of a
  // linear slot is transferable. Its speculative rows must remain untouched.
  std::vector<torch::Tensor> slots = {
      target[1].get_k_cache().view({kSlots, 1, -1}),
      target[1].get_v_cache().view({kSlots, 1, -1}),
      draft[0].get_k_cache().view({kSlots, 1, -1}),
      draft[0].get_v_cache().view({kSlots, 1, -1}),
      target[0].get_conv_cache().view({kSlots, 3 + kDraftWidth, -1}),
      target[0].get_ssm_cache().view({kSlots, 1 + kDraftWidth, -1})};
  const std::vector<int64_t> committed_rows{1, 1, 1, 1, 3, 1};
  for (uint64_t round = 0; round < 2; ++round) {
    std::vector<torch::Tensor> expected;
    for (size_t role = 0; role < slots.size(); ++role) {
      auto& slot = slots[role];
      auto source = torch::arange(slot[2].numel(), torch::kInt64)
                        .remainder(97)
                        .add(static_cast<int64_t>(7 * role + round))
                        .to(slot.scalar_type())
                        .view(slot[2].sizes());
      slot[2].copy_(source);
      auto result =
          torch::full(slot.sizes(), -1, torch::dtype(slot.scalar_type()));
      result[0]
          .narrow(0, 0, committed_rows[role])
          .copy_(source.narrow(0, 0, committed_rows[role]));
      expected.emplace_back(std::move(result));
    }
    std::vector<BlockTransferInfo> backup, restore;
    for (const auto type : {BlockType::KV, BlockType::LINEAR}) {
      auto& write = backup.emplace_back(2, 5);
      write.block_type = type;
      write.transfer_type = TransferType::D2H2G;
      auto& read = restore.emplace_back(5, 0);
      read.block_type = type;
      read.transfer_type = TransferType::H2D;
    }
    ASSERT_EQ(transfer.transfer_kv_blocks(round, backup), backup.size());
    for (auto& slot : slots) {
      slot.fill_(-1);
    }
    ASSERT_EQ(transfer.transfer_kv_blocks(round, restore), restore.size());
    LlmModelParams input;
    ModelParamsView params(input);
    params.meta.batch_id = round;
    params.meta.requires_host_restore = true;
    transfer.bind_load_synchronizer(params);
    ASSERT_TRUE(params.parallel.synchronize_layer(/*layer_idx=*/0));
    ASSERT_TRUE(params.parallel.synchronize_layer(/*layer_idx=*/1));
    transfer.bind_load_synchronizer(
        params, /*role=*/HierarchyKVTransfer::CacheRole::DRAFT);
    ASSERT_NE(params.parallel.layer_wise_load_synchronizer, nullptr);
    ASSERT_TRUE(params.parallel.synchronize_layer(/*layer_idx=*/0));
    for (size_t role = 0; role < slots.size(); ++role) {
      EXPECT_TRUE(torch::equal(slots[role].cpu(), expected[role]))
          << "role=" << role << ", round=" << round;
    }
    ASSERT_TRUE(transfer.wait_for_load(round));
  }
}

TEST(HierarchyKVTransferTest, FabricTransfersMoreThanOneBlockTable) {
  const auto available = fabric_available(4);
  if (!available) {
    GTEST_SKIP() << available.message();
  }
  // The final mapping rewrites the same control slot as the first 16K.
  constexpr int32_t kBlocks = 16 * 1024 + 1;
  Device device(0);
  device.set_device();
  device.init_device_context();
  auto stream = device.current_stream();
  KVCacheCapacity capacity;
  capacity.n_blocks(kBlocks).block_size(4);
  ModelArgs args;
  args.model_type("test_model")
      .n_layers(1)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(4);
  const KVCacheShape shape(capacity, args, 1);
  KVCacheCreateOptions options;
  options.device(device.unwrap())
      .dtype(torch::kBFloat16)
      .num_layers(1)
      .model_type(args.model_type());
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);
  HierarchyKVTransfer::Options transfer_options;
  transfer_options.host_blocks_factor(2.0).enable_fabric_host_kv(true);
  HierarchyKVTransfer transfer(
      transfer_options, device.unwrap(), stream.get(), &caches, shape, options);
  auto keys = caches.front().get_k_cache();
  auto values = caches.front().get_v_cache();
  auto expected = torch::arange(keys.numel(), torch::kInt64)
                      .remainder(127)
                      .to(torch::kBFloat16)
                      .view(keys.sizes());
  keys.copy_(expected);
  values.copy_(-expected);
  std::vector<BlockTransferInfo> write, read;
  for (int32_t id = 0; id < kBlocks; ++id) {
    auto& backup = write.emplace_back(id, id + 1);
    backup.block_type = BlockType::KV;
    backup.transfer_type = TransferType::D2H2G;
    auto& restore = read.emplace_back(id + 1, kBlocks - 1 - id);
    restore.block_type = BlockType::KV;
    restore.transfer_type = TransferType::H2D;
  }
  ASSERT_EQ(transfer.transfer_kv_blocks(0, write), kBlocks);
  keys.fill_(-999);
  values.fill_(-999);
  ASSERT_EQ(transfer.transfer_kv_blocks(1, read), kBlocks);
  ASSERT_TRUE(transfer.wait_for_load(1));
  EXPECT_TRUE(torch::equal(keys.cpu(), expected.flip({0})));
  EXPECT_TRUE(torch::equal(values.cpu(), (-expected).flip({0})));
}

class HierarchyIndexerTransferTest : public test::DcpIndexerConfigTest {};

TEST_P(HierarchyIndexerTransferTest,
       RoundTripRestoresEveryPhysicalIndexerPageAndScale) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator device is required for hierarchy KV transfer.";
  }

  constexpr int64_t kBlockCount = 3;
  constexpr int64_t kBlockSize = 16;
  constexpr int64_t kSourceBlockId = 1;
  constexpr int64_t kDestinationBlockId = 2;
  constexpr int64_t kUntouchedBlockId = 0;
  constexpr uint64_t kBatchId = 11;

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  ModelArgs model_args;
  model_args.n_layers(1)
      .n_heads(2)
      .n_kv_heads(2)
      .head_dim(16)
      .index_n_heads(1)
      .index_head_dim(16);
  KVCacheCapacity capacity;
  capacity.n_blocks(kBlockCount)
      .block_size(kBlockSize)
      .kv_split_size(effective_kv_split_size())
      .enable_indexer_cache_quant(true);
  const KVCacheShape cache_shape(capacity, model_args, /*world_size=*/1);
  ASSERT_TRUE(cache_shape.has_index_cache_shape());
  ASSERT_TRUE(cache_shape.has_index_cache_scale_shape());
  ASSERT_EQ(cache_shape.index_cache_shape()[0],
            kBlockCount * expected_factor());

  KVCacheCreateOptions create_options;
  create_options.device(device.unwrap())
      .dtype(torch::kBFloat16)
      .num_layers(1)
      .model_type("test_model")
      .enable_lighting_indexer(true)
      .enable_indexer_cache_quant(true);
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, cache_shape, create_options);
  ASSERT_EQ(caches.size(), 1U);

  KVCache& cache = caches.front();
  torch::Tensor index_cache = cache.get_index_cache();
  std::optional<torch::Tensor> index_scale = cache.get_indexer_cache_scale();
  ASSERT_TRUE(index_scale.has_value());
  const int64_t pages_per_block = expected_factor();
  ASSERT_GT(pages_per_block, 0);
  ASSERT_EQ(index_cache.size(0), kBlockCount * pages_per_block);
  ASSERT_EQ(index_scale->size(0), kBlockCount * pages_per_block);

  const torch::indexing::Slice source_pages(
      kSourceBlockId * pages_per_block, (kSourceBlockId + 1) * pages_per_block);
  const torch::indexing::Slice destination_pages(
      kDestinationBlockId * pages_per_block,
      (kDestinationBlockId + 1) * pages_per_block);
  const torch::indexing::Slice untouched_pages(
      kUntouchedBlockId * pages_per_block,
      (kUntouchedBlockId + 1) * pages_per_block);
  index_cache.zero_();
  index_scale->zero_();
  index_cache.index({untouched_pages}).fill_(9);
  index_scale->index({untouched_pages}).fill_(9.0);
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  HierarchyKVTransfer::Options transfer_options;
  transfer_options.layers(1)
      .host_blocks_factor(1.5)
      .layers_wise_copy_batchs(1)
      .kv_split_size(GetParam())
      .kv_split_rank(0);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  HierarchyKVTransfer transfer(transfer_options,
                               device.unwrap(),
                               compute_stream.get(),
                               &caches,
                               cache_shape,
                               create_options);

  // Updates after registration must remain visible through the transfer view.
  for (int64_t page = kSourceBlockId * pages_per_block;
       page < (kSourceBlockId + 1) * pages_per_block;
       ++page) {
    index_cache[page].fill_(page + 2);
    (*index_scale)[page].fill_((page + 1) / 8.0);
  }
  ASSERT_EQ(device.synchronize_default_stream(), 0);
  const torch::Tensor expected_index =
      index_cache.index({source_pages}).clone();
  const torch::Tensor expected_scale =
      index_scale->index({source_pages}).clone();

  BlockTransferInfo offload_info(kSourceBlockId, /*dst_block_id=*/0);
  offload_info.block_type = BlockType::KV;
  offload_info.transfer_type = TransferType::D2H2G;
  ASSERT_EQ(transfer.transfer_kv_blocks(kBatchId, {offload_info}), 1U);

  index_cache.index({source_pages}).fill_(-1);
  index_scale->index({source_pages}).fill_(-1.0);
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  BlockTransferInfo load_info(/*src_block_id=*/0, kDestinationBlockId);
  load_info.block_type = BlockType::KV;
  load_info.transfer_type = TransferType::H2D;
  ASSERT_EQ(transfer.transfer_kv_blocks(kBatchId, {load_info}), 1U);
  LlmModelParams input_storage;
  ModelParamsView input_params(input_storage);
  input_params.meta.batch_id = kBatchId;
  input_params.meta.requires_host_restore = true;
  transfer.bind_load_synchronizer(input_params);
  ASSERT_TRUE(input_params.parallel.synchronize_layer(/*layer_idx=*/0));
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  EXPECT_TRUE(
      torch::equal(index_cache.index({destination_pages}), expected_index));
  EXPECT_TRUE(
      torch::equal(index_scale->index({destination_pages}), expected_scale));
  EXPECT_TRUE(
      torch::equal(index_cache.index({untouched_pages}),
                   torch::full_like(index_cache.index({untouched_pages}), 9)));
  EXPECT_TRUE(torch::equal(
      index_scale->index({untouched_pages}),
      torch::full_like(index_scale->index({untouched_pages}), 9.0)));
}

INSTANTIATE_TEST_SUITE_P(KvSplitSizes,
                         HierarchyIndexerTransferTest,
                         ::testing::Values(2, 4));
#endif

TEST(HierarchyKVTransferTest, RejectsMixedOffloadBatchBeforeSubmission) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator device is required for hierarchy KV transfer.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  KVCacheCapacity capacity;
  capacity.n_blocks(2).block_size(4);
  ModelArgs model_args;
  model_args.model_type("test_model")
      .n_layers(1)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(8);
  const KVCacheShape cache_shape(capacity, model_args, /*world_size=*/1);
  KVCacheCreateOptions create_options;
  create_options.device(device.unwrap())
      .dtype(torch::kFloat32)
      .num_layers(1)
      .model_type("test_model");
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, cache_shape, create_options);

  HierarchyKVTransfer::Options transfer_options;
  transfer_options.layers(1).host_blocks_factor(2.0).layers_wise_copy_batchs(1);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  HierarchyKVTransfer transfer(transfer_options,
                               device.unwrap(),
                               compute_stream.get(),
                               &caches,
                               cache_shape,
                               create_options);

  BlockTransferInfo d2h_info(/*src_block_id=*/0, /*dst_block_id=*/0);
  d2h_info.block_type = BlockType::KV;
  d2h_info.transfer_type = TransferType::D2H2G;
  BlockTransferInfo h2d_info(/*src_block_id=*/0, /*dst_block_id=*/1);
  h2d_info.block_type = BlockType::KV;
  h2d_info.transfer_type = TransferType::H2D;

  EXPECT_DEATH(
      {
        (void)transfer.transfer_kv_blocks(/*batch_id=*/7, {d2h_info, h2d_info});
      },
      "mixed transfer types");
}

}  // namespace
}  // namespace xllm

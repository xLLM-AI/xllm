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

#include <cstdint>
#include <memory>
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
  EXPECT_DEATH(transfer.set_layer_synchronizer(missing),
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
  transfer.set_layer_synchronizer(input_params);
  ASSERT_NE(input_params.parallel.layer_wise_load_synchronizer, nullptr);
  EXPECT_FALSE(input_params.meta.requires_host_restore);
  const auto synchronizer = input_params.parallel.layer_wise_load_synchronizer;
  transfer.set_layer_synchronizer(input_params);
  EXPECT_EQ(input_params.parallel.layer_wise_load_synchronizer, synchronizer);
  EXPECT_FALSE(input_params.meta.requires_host_restore);
  missing.meta.batch_id = kBatchId;
  EXPECT_DEATH(transfer.set_layer_synchronizer(missing),
               "Missing Host restore handle");
  EXPECT_EQ(input_params.parallel.layer_wise_load_synchronizer->size(), 2U);
  EXPECT_EQ(input_params.parallel.layers_per_event, 2U);
  for (uint32_t layer_index = 0; layer_index < kLayerCount; ++layer_index) {
    ASSERT_TRUE(input_params.synchronize_layer(layer_index));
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

TEST(HierarchyKVTransferTest,
     CacheOffloadCoordinatorRestoresValuesAfterSourceReuse) {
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

#if defined(USE_NPU)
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
  transfer.set_layer_synchronizer(input_params);
  ASSERT_TRUE(input_params.synchronize_layer(0));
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

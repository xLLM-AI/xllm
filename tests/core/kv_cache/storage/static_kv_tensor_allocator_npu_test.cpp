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

#include <acl/acl.h>

#if defined(USE_NPU)
#ifdef TORCH_HIGHER_THAN_PTA6
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#else
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#endif
#endif
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/prefix/prefix_cache_producer.h"
#include "core/kv_cache/storage/static_kv_tensor_allocator.h"
#include "core/util/tensor_helper.h"

namespace xllm {
namespace {

struct NpuCacheViews {
  std::vector<torch::Tensor> keys;
  std::vector<torch::Tensor> values;
  std::vector<torch::Tensor> conv;
  std::vector<torch::Tensor> ssm;
};

NpuCacheViews allocate_views(StaticKVTensorAllocator& allocator,
                             const StaticKVLayoutSpec& spec,
                             const torch::Device& device) {
  NpuCacheViews views;
  views.keys.reserve(spec.full_layer_ids.size());
  views.values.reserve(spec.full_layer_ids.size());
  views.conv.reserve(spec.linear_layer_ids.size());
  views.ssm.reserve(spec.linear_layer_ids.size());
  for (const int64_t layer : spec.full_layer_ids) {
    allocator.begin_layer(layer);
    views.keys.emplace_back(allocator.allocate(
        KVCacheTensorRole::KEY, {8, 2, 4}, torch::kBFloat16, device));
    views.values.emplace_back(allocator.allocate(
        KVCacheTensorRole::VALUE, {8, 2, 4}, torch::kBFloat16, device));
  }
  for (const int64_t layer : spec.linear_layer_ids) {
    allocator.begin_layer(layer);
    views.conv.emplace_back(allocator.allocate(
        KVCacheTensorRole::CONV, {8, 4}, torch::kBFloat16, device));
    views.ssm.emplace_back(allocator.allocate(
        KVCacheTensorRole::SSM,
        {8 * static_cast<int64_t>(spec.checkpoint_stride), 2, 4},
        torch::kFloat32,
        device));
  }
  return views;
}

TEST(StaticKVTensorAllocatorNpuTest, KeepsDenseNdViewsInOnePhysicalArena) {
  uint32_t device_count = 0;
  ASSERT_EQ(aclrtGetDeviceCount(&device_count), ACL_SUCCESS);
  if (device_count == 0) {
    GTEST_SKIP() << "An NPU is required to verify storage descriptors.";
  }
  const torch::Device device("npu:0");
  StaticKVLayoutSpec spec;
  spec.num_slots = 8;
  spec.num_slabs = 20;
  spec.full_row_bytes = 16;
  spec.conv_row_bytes = 8;
  spec.ssm_row_bytes = 32;
  spec.dtype = torch::kBFloat16;
  spec.ssm_dtype = torch::kFloat32;
  spec.full_layer_ids = {0, 2};
  spec.linear_layer_ids = {1, 3};
  spec.draft_layer_count = 1;
  const auto allocator =
      std::make_shared<StaticKVTensorAllocator>(StaticKVLayout(spec), device);
  NpuCacheViews views = allocate_views(*allocator, spec, device);
  const auto draft = create_static_draft_kv_tensor_allocator(allocator);
  draft->begin_layer(/*layer_id=*/0);
  views.keys.emplace_back(draft->allocate(
      KVCacheTensorRole::KEY, {8, 2, 4}, torch::kBFloat16, device));
  views.values.emplace_back(draft->allocate(
      KVCacheTensorRole::VALUE, {8, 2, 4}, torch::kBFloat16, device));
  EXPECT_TRUE(views.keys.back().is_alias_of(views.keys.front()));
  std::vector<torch::Tensor> tensors;
  tensors.reserve(10);
  tensors.insert(tensors.end(), views.keys.begin(), views.keys.end());
  tensors.insert(tensors.end(), views.values.begin(), views.values.end());
  tensors.insert(tensors.end(), views.conv.begin(), views.conv.end());
  tensors.insert(tensors.end(), views.ssm.begin(), views.ssm.end());
  for (const torch::Tensor& tensor : tensors) {
    EXPECT_TRUE(tensor.is_contiguous());
#ifdef TORCH_HIGHER_THAN_PTA6
    EXPECT_EQ(at_npu::native::get_npu_format(tensor), ACL_FORMAT_ND);
#else
    EXPECT_EQ(at_npu::native::NPUNativeFunctions::get_npu_format(tensor),
              ACL_FORMAT_ND);
#endif
  }
  EXPECT_NE(views.keys[0][16].data_ptr(), views.keys[1][16].data_ptr());
  EXPECT_EQ(views.keys[0][16].data_ptr(), views.conv[0][32].data_ptr());
  EXPECT_EQ(views.keys[0][16].data_ptr(), views.ssm[0][8].data_ptr());
  EXPECT_EQ(views.keys[1][16].data_ptr(), views.conv[1][112].data_ptr());
  EXPECT_EQ(views.keys[1][16].data_ptr(), views.ssm[1][28].data_ptr());
  for (size_t layer = 0; layer < views.keys.size(); ++layer) {
    views.keys[layer][16].fill_(static_cast<int64_t>(17 + layer));
    views.values[layer][16].fill_(static_cast<int64_t>(23 + layer));
  }
  for (size_t layer = 0; layer < views.keys.size(); ++layer) {
    EXPECT_TRUE(views.keys[layer][16].eq(17 + layer).all().item<bool>());
    EXPECT_TRUE(views.values[layer][16].eq(23 + layer).all().item<bool>());
  }
  views.conv[0][32].fill_(29);
  EXPECT_TRUE(
      views.keys[0][16].reshape({8}).slice(0, 0, 4).eq(29).all().item<bool>());
  EXPECT_TRUE(
      views.keys[0][16].reshape({8}).slice(0, 4, 8).eq(17).all().item<bool>());
  EXPECT_TRUE(views.keys[1][16].eq(18).all().item<bool>());
}

TEST(StaticKVTensorAllocatorNpuTest,
     InitializesFreshFullPairsWithoutChangingScratchOrPrefixes) {
  uint32_t device_count = 0;
  ASSERT_EQ(aclrtGetDeviceCount(&device_count), ACL_SUCCESS);
  if (device_count == 0) {
    GTEST_SKIP() << "An NPU is required to verify shared arena initialization.";
  }
  const torch::Device device("npu:0");
  StaticKVLayoutSpec spec;
  spec.num_slots = 8;
  spec.num_slabs = 20;
  spec.full_row_bytes = 16;
  spec.conv_row_bytes = 8;
  spec.ssm_row_bytes = 32;
  spec.checkpoint_stride = 2;
  spec.dtype = torch::kBFloat16;
  spec.ssm_dtype = torch::kFloat32;
  spec.full_layer_ids = {0, 2, 4, 6};
  spec.linear_layer_ids = {1, 3};
  spec.draft_layer_count = 2;
  const StaticKVLayout layout(spec);
  const auto allocator =
      std::make_shared<StaticKVTensorAllocator>(layout, device);
  NpuCacheViews views = allocate_views(*allocator, spec, device);
  const auto draft = create_static_draft_kv_tensor_allocator(allocator);
  for (int64_t layer = 0; layer < 2; ++layer) {
    draft->begin_layer(layer);
    views.keys.emplace_back(draft->allocate(
        KVCacheTensorRole::KEY, {8, 2, 4}, torch::kBFloat16, device));
    views.values.emplace_back(draft->allocate(
        KVCacheTensorRole::VALUE, {8, 2, 4}, torch::kBFloat16, device));
  }
  for (size_t layer = 0; layer < views.keys.size(); ++layer) {
    views.keys[layer][0].fill_(std::numeric_limits<float>::quiet_NaN());
    views.values[layer][0].fill_(std::numeric_limits<float>::quiet_NaN());
    views.keys[layer][8].fill_(std::numeric_limits<float>::quiet_NaN());
    views.values[layer][8].fill_(std::numeric_limits<float>::quiet_NaN());
    views.keys[layer][12].fill_(17);
    views.values[layer][12].fill_(19);
  }
  for (size_t layer = 0; layer < views.conv.size(); ++layer) {
    const int64_t bank_conv_offset =
        static_cast<int64_t>(layer * layout.bank_bytes() / spec.conv_row_bytes);
    const int64_t bank_ssm_offset =
        static_cast<int64_t>(layer * layout.bank_bytes() / spec.ssm_row_bytes);
    views.conv[layer][bank_conv_offset + 40].fill_(31);
    views.ssm[layer].narrow(0, bank_ssm_offset + 12, 2).fill_(43);
  }
  const std::vector<int32_t> rows = {0, 0, 0, 0, 0, 1, 8, 8, 8, 8};
  EXPECT_TRUE(allocator->needs_full_block_initialization(
      rows, /*lease_epochs=*/{0, 1}));
  allocator->initialize_full_blocks(rows, /*lease_epochs=*/{0, 1});
  for (size_t layer = 0; layer < views.keys.size(); ++layer) {
    EXPECT_TRUE(views.keys[layer][8].eq(0).all().item<bool>());
    EXPECT_TRUE(views.values[layer][8].eq(0).all().item<bool>());
    views.keys[layer][8].fill_(7);
    views.values[layer][8].fill_(9);
  }
  EXPECT_FALSE(allocator->needs_full_block_initialization(
      rows, /*lease_epochs=*/{0, 1}));
  allocator->initialize_full_blocks(rows, /*lease_epochs=*/{0, 1});
  for (size_t layer = 0; layer < views.keys.size(); ++layer) {
    EXPECT_TRUE(views.keys[layer][8].eq(7).all().item<bool>());
    EXPECT_TRUE(views.values[layer][8].eq(9).all().item<bool>());
  }
  allocator->initialize_full_blocks(rows, /*lease_epochs=*/{0, 2});
  for (size_t layer = 0; layer < views.keys.size(); ++layer) {
    EXPECT_TRUE(views.keys[layer][8].eq(0).all().item<bool>());
    views.keys[layer][8].fill_(7);
    views.values[layer][8].fill_(9);
    for (const int64_t page : {16, 28}) {
      views.keys[layer][page].fill_(std::numeric_limits<float>::quiet_NaN());
      views.values[layer][page].fill_(std::numeric_limits<float>::quiet_NaN());
    }
  }
  // Fresh bundles surround live Conv and SSM groups in both banks.
  const std::vector<int32_t> mixed_rows = {
      3, 16, 16, 16, 16, 1, 8, 8, 8, 8, 4, 28, 28, 28, 28};
  const std::vector<uint64_t> epochs = {1, 2, 1};
  EXPECT_TRUE(allocator->needs_full_block_initialization(mixed_rows, epochs));
  allocator->initialize_full_blocks(mixed_rows, epochs);
  EXPECT_FALSE(allocator->needs_full_block_initialization(mixed_rows, epochs));
  for (size_t layer = 0; layer < views.keys.size(); ++layer) {
    for (const int64_t page : {16, 28}) {
      EXPECT_TRUE(views.keys[layer][page].eq(0).all().item<bool>());
      EXPECT_TRUE(views.values[layer][page].eq(0).all().item<bool>());
      views.keys[layer][page].fill_(11);
      views.values[layer][page].fill_(13);
    }
    EXPECT_TRUE(torch::isnan(views.keys[layer][0]).all().item<bool>());
    EXPECT_TRUE(torch::isnan(views.values[layer][0]).all().item<bool>());
    EXPECT_TRUE(views.keys[layer][8].eq(7).all().item<bool>());
    EXPECT_TRUE(views.values[layer][8].eq(9).all().item<bool>());
    EXPECT_TRUE(views.keys[layer][12].eq(17).all().item<bool>());
    EXPECT_TRUE(views.values[layer][12].eq(19).all().item<bool>());
    EXPECT_TRUE(views.keys[layer][layout.full_read_padding_page()]
                    .eq(0)
                    .all()
                    .item<bool>());
    EXPECT_TRUE(views.values[layer][layout.full_read_padding_page()]
                    .eq(0)
                    .all()
                    .item<bool>());
  }
  allocator->initialize_full_blocks(mixed_rows, epochs);
  for (size_t layer = 0; layer < views.keys.size(); ++layer) {
    for (const int64_t page : {16, 28}) {
      EXPECT_TRUE(views.keys[layer][page].eq(11).all().item<bool>());
      EXPECT_TRUE(views.values[layer][page].eq(13).all().item<bool>());
    }
  }
  for (size_t layer = 0; layer < views.conv.size(); ++layer) {
    const int64_t conv_row = static_cast<int64_t>(layer * layout.bank_bytes() /
                                                  spec.conv_row_bytes) +
                             40;
    const int64_t ssm_row =
        static_cast<int64_t>(layer * layout.bank_bytes() / spec.ssm_row_bytes) +
        12;
    EXPECT_TRUE(views.conv[layer][conv_row].eq(31).all().item<bool>());
    EXPECT_TRUE(
        views.ssm[layer].narrow(0, ssm_row, 2).eq(43).all().item<bool>());
  }
}

TEST(StaticKVTensorAllocatorNpuTest,
     ForwardLeaseProtectsPrefixStorageUntilRetirementAndReuse) {
  uint32_t device_count = 0;
  ASSERT_EQ(aclrtGetDeviceCount(&device_count), ACL_SUCCESS);
  if (device_count == 0) {
    GTEST_SKIP() << "An NPU is required to verify shared arena lifetimes.";
  }
  const torch::Device device("npu:0");
  for (const bool complete_forward : {false, true}) {
    SCOPED_TRACE(complete_forward);
    StaticKVLayoutSpec spec;
    spec.num_slots = 8;
    spec.num_slabs = 20;
    spec.full_row_bytes = 16;
    spec.conv_row_bytes = 8;
    spec.ssm_row_bytes = 32;
    spec.checkpoint_stride = 2;
    spec.dtype = torch::kBFloat16;
    spec.ssm_dtype = torch::kFloat32;
    spec.full_layer_ids = {0, 2};
    spec.linear_layer_ids = {1, 3};
    const StaticKVLayout layout(spec);
    StaticKVTensorAllocator allocator(layout, device);
    const NpuCacheViews views = allocate_views(allocator, spec, device);
    auto block_pool = std::make_shared<StaticKVBlockPool>(
        static_cast<uint32_t>(spec.num_slots), layout);
    BlockManager::Options options;
    options.num_blocks(static_cast<uint32_t>(spec.num_slots))
        .block_size(4)
        .enable_prefix_cache(true)
        .shared_block_pool(block_pool);
    BlockManagerImpl history(options);
    options.block_type(BlockType::LINEAR).enable_prefix_cache(false);
    BlockManagerImpl recurrent(options);
    const size_t initial_free_bytes = block_pool->num_free_slots();
    auto source = history.allocate(/*num_blocks=*/1);
    auto live = history.allocate(/*num_blocks=*/1);
    auto state = recurrent.allocate(/*num_blocks=*/1);
    ASSERT_EQ(source.size(), 1U);
    ASSERT_EQ(live.size(), 1U);
    ASSERT_EQ(state.size(), 1U);
    const int32_t source_id = source.front().id();
    std::vector<int32_t> source_rows{source_id};
    std::vector<uint64_t> source_epochs;
    block_pool->append_full_block_rows(source_id, &source_rows, &source_epochs);
    const int32_t source_page = source_rows.at(/*pos=*/1);
    std::vector<int32_t> live_pages;
    block_pool->append_final_full_pages(live, &live_pages);
    const int32_t live_page = live_pages.at(/*pos=*/0);
    allocator.initialize_full_blocks(source_rows, source_epochs);
    for (size_t layer = 0; layer < views.keys.size(); ++layer) {
      views.keys[layer][source_page].fill_(17);
      views.values[layer][source_page].fill_(19);
      views.keys[layer][live_page].fill_(23);
      views.values[layer][live_page].fill_(29);
    }
    std::vector<int32_t> state_rows;
    block_pool->append_linear_state_slots(state.front().id(), state_rows);
    for (size_t layer = 0; layer < views.conv.size(); ++layer) {
      views.conv[layer][state_rows[2 * layer]].fill_(31);
      views.ssm[layer]
          .narrow(/*dim=*/0, /*start=*/state_rows[2 * layer + 1], /*length=*/2)
          .fill_(37);
    }

    const std::vector<int32_t> tokens(4, 7);
    const std::vector<int32_t> live_tokens(4, 11);
    history.cache(live_tokens, live);
    auto producer = std::make_shared<PrefixCacheProducer>(
        PrefixCacheProducer::new_domain(), /*step=*/1);
    auto lease = std::make_shared<KVCacheBlockLease>(
        source, std::vector<std::shared_ptr<KVCacheBlockLease>>{}, producer);
    history.cache(tokens,
                  source,
                  /*existed_shared_blocks_num=*/0,
                  MMData(),
                  {},
                  producer);
    lease->submit_forward();
    Block::release(std::move(source));
    const size_t pinned_free_bytes = block_pool->num_free_slots();
    EXPECT_EQ(history.capacity_snapshot().used_blocks, 2U);
    EXPECT_TRUE(history.allocate_shared(tokens).empty());
    EXPECT_EQ(history.evict_prefix_cache(/*num_blocks=*/1), 0U);
    EXPECT_FALSE(
        allocator.needs_full_block_initialization(source_rows, source_epochs));
    if (complete_forward) {
      lease->complete_forward();
      auto matched = history.allocate_shared(tokens);
      ASSERT_EQ(matched.size(), 1U);
      EXPECT_EQ(matched.front().id(), source_id);
      Block::release(std::move(matched));
      EXPECT_EQ(history.evict_prefix_cache(/*num_blocks=*/1), 0U);
    }
    for (size_t layer = 0; layer < views.keys.size(); ++layer) {
      EXPECT_TRUE(views.keys[layer][source_page].eq(17).all().item<bool>());
      EXPECT_TRUE(views.values[layer][source_page].eq(19).all().item<bool>());
    }
    EXPECT_EQ(block_pool->num_free_slots(), pinned_free_bytes);
    lease.reset();
    EXPECT_EQ(producer->aborted(), !complete_forward);
    if (!complete_forward) {
      EXPECT_TRUE(history.allocate_shared(tokens).empty());
    }
    EXPECT_EQ(history.capacity_snapshot().used_blocks, 1U);
    EXPECT_EQ(history.evict_prefix_cache(/*num_blocks=*/1), 1U);
    EXPECT_GT(block_pool->num_free_slots(), pinned_free_bytes);

    auto reused = history.allocate(/*num_blocks=*/1);
    ASSERT_EQ(reused.size(), 1U);
    ASSERT_EQ(reused.front().id(), source_id);
    std::vector<int32_t> reused_rows{source_id};
    std::vector<uint64_t> reused_epochs;
    block_pool->append_full_block_rows(source_id, &reused_rows, &reused_epochs);
    const int32_t reused_page = reused_rows.at(/*pos=*/1);
    EXPECT_EQ(reused_page, source_page);
    ASSERT_EQ(reused_epochs.size(), 1U);
    ASSERT_EQ(source_epochs.size(), 1U);
    EXPECT_GT(reused_epochs.front(), source_epochs.front());
    EXPECT_TRUE(
        allocator.needs_full_block_initialization(reused_rows, reused_epochs));
    allocator.initialize_full_blocks(reused_rows, reused_epochs);
    for (size_t layer = 0; layer < views.keys.size(); ++layer) {
      EXPECT_TRUE(views.keys[layer][reused_page].eq(0).all().item<bool>());
      EXPECT_TRUE(views.values[layer][reused_page].eq(0).all().item<bool>());
      EXPECT_TRUE(views.keys[layer][live_page].eq(23).all().item<bool>());
      EXPECT_TRUE(views.values[layer][live_page].eq(29).all().item<bool>());
    }
    for (size_t layer = 0; layer < views.conv.size(); ++layer) {
      EXPECT_TRUE(
          views.conv[layer][state_rows[2 * layer]].eq(31).all().item<bool>());
      EXPECT_TRUE(views.ssm[layer]
                      .narrow(/*dim=*/0,
                              /*start=*/state_rows[2 * layer + 1],
                              /*length=*/2)
                      .eq(37)
                      .all()
                      .item<bool>());
    }
    Block::release(std::move(reused));
    Block::release(std::move(live));
    Block::release(std::move(state));
    EXPECT_EQ(history.evict_prefix_cache(/*num_blocks=*/1), 1U);
    EXPECT_EQ(history.num_blocks_in_prefix_cache(), 0U);
    EXPECT_EQ(history.capacity_snapshot().used_blocks, 0U);
    EXPECT_EQ(recurrent.capacity_snapshot().used_blocks, 0U);
    EXPECT_EQ(block_pool->num_free_slots(), initial_free_bytes);
  }
}

}  // namespace
}  // namespace xllm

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

#include "core/kv_cache/layout/vmm_kv_layout.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <utility>

#include "core/framework/model/model_args.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "tests/core/kv_cache/deepseek_v41_flash_args.h"

namespace xllm {
namespace {

constexpr size_t kPageSize = 2 * 1024 * 1024;

void attach_model_layout(KVCacheCapacity& capacity, const ModelArgs& args) {
  CacheLayoutOptions options;
  options.block_size = 128;
  capacity.model_layout(
      std::make_shared<const ModelCacheLayout>(args, options));
}

TEST(VmmKVLayoutTest, CombinesDifferentTargetAndDraftTensorWidths) {
  ModelArgs target_args;
  target_args.n_layers(8).head_dim(128).n_heads(4).n_kv_heads(4);
  KVCacheCapacity target_capacity;
  target_capacity.n_blocks(128).block_size(128).n_layers(8);
  attach_model_layout(target_capacity, target_args);
  VmmKVLayout layout(target_capacity);

  ModelArgs draft_args;
  draft_args.n_layers(1).head_dim(128).n_heads(1).n_kv_heads(1);
  KVCacheCapacity draft_capacity;
  draft_capacity.n_blocks(128).block_size(128).n_layers(1);
  attach_model_layout(draft_capacity, draft_args);
  VmmKVLayout draft_layout(draft_capacity);
  layout.append(std::move(draft_layout));

  // One group covers 64 shared block IDs: four pages per target tensor
  // and one page per draft tensor, across eight target layers and one draft.
  EXPECT_EQ(layout.physical_pages(kPageSize), 66U);
  EXPECT_EQ(layout.block_capacity(65, kPageSize), 0U);
  EXPECT_EQ(layout.block_capacity(66, kPageSize), 64U);
  EXPECT_EQ(layout.block_capacity(131, kPageSize), 64U);
  EXPECT_EQ(layout.block_capacity(132, kPageSize), 128U);
}

TEST(VmmKVLayoutTest, CountsHybridTargetAndFullAttentionDraftLayers) {
  ModelArgs target_args;
  target_args.model_type("qwen3_5_text")
      .n_layers(8)
      .head_dim(128)
      .n_heads(4)
      .n_kv_heads(4)
      .full_attention_interval(4)
      .linear_num_key_heads(4)
      .linear_num_value_heads(4)
      .linear_key_head_dim(128)
      .linear_value_head_dim(128)
      .linear_conv_kernel_dim(4);
  KVCacheCapacity target_capacity;
  target_capacity.n_blocks(128)
      .block_size(128)
      .n_layers(8)
      .num_linear_state_blocks(8);
  attach_model_layout(target_capacity, target_args);
  VmmKVLayout layout(target_capacity);
  EXPECT_EQ(layout.partition_pages(0, 15, kPageSize), 4U);
  EXPECT_EQ(layout.partition_pages(1, 1, kPageSize), 12U);

  ModelArgs explicit_target = target_args;
  explicit_target.layer_types({"linear_attention",
                               "linear_attention",
                               "linear_attention",
                               "attention",
                               "linear_attention",
                               "linear_attention",
                               "linear_attention",
                               "deepseek_sparse_attention"});
  attach_model_layout(target_capacity, explicit_target);
  EXPECT_EQ(VmmKVLayout(target_capacity).partition_pages(0, 15, kPageSize), 4U);

  // MTP's sole layer uses paged attention despite the target's interval.
  ModelArgs draft_args = target_args;
  draft_args.n_layers(1).n_heads(1).n_kv_heads(1).layer_types(
      {"full_attention"});
  KVCacheCapacity draft_capacity;
  draft_capacity.n_blocks(128).block_size(128).n_layers(1);
  attach_model_layout(draft_capacity, draft_args);
  VmmKVLayout draft_layout(draft_capacity);
  layout.append(std::move(draft_layout));

  EXPECT_EQ(layout.draft_partitions(), (std::vector<uint32_t>{0}));
  EXPECT_EQ(layout.partition_pages(0, 63, kPageSize), 18U);
  EXPECT_EQ(layout.partition_pages(1, 1, kPageSize), 12U);
  EXPECT_EQ(layout.block_capacity(17, kPageSize), 0U);
  EXPECT_EQ(layout.block_capacity(18, kPageSize), 16U);
  EXPECT_EQ(layout.block_capacity(30, kPageSize), 64U);
}

#if defined(USE_NPU)
TEST(VmmKVLayoutTest, CompressedHistoryPaysForEveryTensorPageAndPadding) {
  ModelArgs args;
  args.model_type("deepseek_v4")
      .n_layers(2)
      .head_dim(512)
      .index_head_dim(128)
      .sliding_window(128)
      .compress_ratios({4, 128});
  KVCacheCapacity capacity;
  capacity.n_blocks(128).block_size(128).swa_count(8);
  attach_model_layout(capacity, args);
  const VmmKVLayout layout(capacity);

  // Two windows, two C128 state pages and four C4 state pages cover
  // padding. At block four the C4 KV and score each need a second page.
  const auto& tables = capacity.model_layout()->cache_tables();
  const uint32_t window = tables.slots().front().partition_id.ordinal;
  EXPECT_FALSE(layout.has_recurrent_state());
  EXPECT_EQ(layout.partition_pages(window, 0, kPageSize), 8u);
  EXPECT_EQ(layout.partition_pages(window, 3, kPageSize), 8u);
  EXPECT_EQ(layout.partition_pages(window, 4, kPageSize), 10u);
  EXPECT_EQ(layout.partition_pages(window, 7, kPageSize), 10u);
  EXPECT_EQ(layout.block_capacity(9, kPageSize), 0u);
  // After ten window pages, seven more pages fit two C128 blocks
  // (including padding) and all 64 matching C4 blocks.
  EXPECT_EQ(layout.block_capacity(16, kPageSize), 0u);
  EXPECT_EQ(layout.block_capacity(17, kPageSize), 256u);
  // Beyond 128 C4 blocks the INDEX needs a second page, while its scale
  // and the other partition's KEY still use one each.
  EXPECT_EQ(layout.block_capacity(23, kPageSize), 512u);
  EXPECT_EQ(layout.block_capacity(24, kPageSize), 640u);
}

TEST(VmmKVLayoutTest, BoundedReplayChargesEachWindowLayerOnce) {
  auto args = test::deepseek_v41_flash_args();
  KVCacheCapacity capacity;
  capacity.n_blocks(128).block_size(128).swa_count(9);
  attach_model_layout(capacity, args);
  const VmmKVLayout layout(capacity);
  const auto& tables = capacity.model_layout()->cache_tables();
  const uint32_t encoder = tables.slots().front().partition_id.ordinal;
  ASSERT_NE(tables.decoder_window(), nullptr);
  const uint32_t decoder = tables.decoder_window()->partition_id.ordinal;
  // Only the encoder's three C2 sources have two FP32 accumulators each.
  EXPECT_EQ(layout.partition_pages(encoder, 0, kPageSize), 26u);
  EXPECT_EQ(layout.partition_pages(encoder, 8, kPageSize), 32u);
  EXPECT_EQ(layout.partition_pages(decoder, 8, kPageSize), 20u);

  args.enable_swa_bounded_replay(false);
  attach_model_layout(capacity, args);
  const VmmKVLayout shared(capacity);
  EXPECT_EQ(shared.partition_pages(encoder, 8, kPageSize), 52u);
  ASSERT_GT(layout.block_capacity(100, kPageSize), 0u);
  EXPECT_EQ(layout.block_capacity(100, kPageSize),
            shared.block_capacity(100, kPageSize));
}

TEST(VmmKVLayoutTest, UnownedIndexerDoesNotChangePageAlignment) {
  ModelArgs args;
  args.n_layers(2)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(128)
      .index_n_heads(1)
      .index_head_dim(64)
      .indexer_enabled_layers({false, false});
  KVCacheCapacity capacity;
  capacity.n_blocks(128).block_size(128).n_layers(2);
  attach_model_layout(capacity, args);
  const VmmKVLayout layout(capacity);

  // The narrower INDEX would double the number of blocks per group.
  EXPECT_EQ(layout.physical_pages(kPageSize), 4u);
  EXPECT_EQ(layout.block_capacity(4, kPageSize), 64u);
  EXPECT_FALSE(layout.has_recurrent_state());
}

TEST(VmmKVLayoutTest, SparseIndexerOwnershipChangesPagesWithoutChangingBlocks) {
  ModelArgs args;
  args.model_type("glm_moe_dsa")
      .n_layers(4)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(128)
      .enable_mla(true)
      .kv_lora_rank(512)
      .qk_rope_head_dim(64)
      .index_n_heads(1)
      .index_head_dim(128)
      .index_topk(8)
      .index_topk_pattern("FSFS");
  KVCacheCapacity capacity;
  capacity.n_blocks(128).block_size(128).n_layers(4);
  attach_model_layout(capacity, args);
  VmmKVLayout sparse(capacity);
  // 128 blocks per group: 32 key pages + 4 rotary + 4 index pages.
  const auto pages = sparse.page_layout(kPageSize);
  EXPECT_EQ(pages.pages_per_tensor(0), 8u);
  EXPECT_EQ(pages.pages_per_tensor(1), 1u);
  EXPECT_EQ(pages.pages_per_tensor(2), 2u);
  EXPECT_EQ(sparse.physical_pages(kPageSize), 40u);
  EXPECT_EQ(sparse.block_capacity(40, kPageSize), 128u);
  args.index_topk_pattern("FFFF");
  attach_model_layout(capacity, args);
  VmmKVLayout dense(capacity);
  EXPECT_EQ(dense.physical_pages(kPageSize), 44u);
  EXPECT_EQ(dense.block_capacity(40, kPageSize), 0u);
}
#endif

}  // namespace
}  // namespace xllm

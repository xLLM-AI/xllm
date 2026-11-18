/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <utility>
#include <vector>

#include "common/global_flags.h"
#include "core/common/prefill_policy.h"
#include "core/framework/batch/batch.h"
#include "core/framework/block/block_manager_test_utils.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/block/linear_state_block_manager.h"
#include "core/kv_cache/layout/cache_partition_builder.h"
#include "core/kv_cache/layout/history_growth_plan.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/manager/kv_cache_manager_factory.h"
#include "framework/model/model_params.h"
#include "framework/request/incremental_decoder.h"

namespace xllm {

namespace {

template <typename T>
class ScopedValue final {
 public:
  ScopedValue(T* target, T value) : target_(target), old_(*target) {
    *target_ = value;
  }
  ~ScopedValue() { *target_ = old_; }

  ScopedValue(const ScopedValue&) = delete;
  ScopedValue& operator=(const ScopedValue&) = delete;

 private:
  T* target_;
  T old_;
};

XXH3Key make_prefix_hash(uint8_t tag) {
  XXH3Key hash;
  std::fill_n(hash.data, sizeof(hash.data), tag);
  return hash;
}

int32_t insert_linear_state_checkpoint(BlockManager* cache,
                                       const XXH3Key& hash) {
  const auto checkpoints = cache->prefix_cache_entries();
  const auto checkpoint =
      std::find_if(checkpoints.begin(),
                   checkpoints.end(),
                   [&hash](const PrefixCacheEntry& checkpoint) {
                     return checkpoint.hash == hash;
                   });
  if (checkpoint != checkpoints.end()) {
    return checkpoint->block_id;
  }
  std::vector<Block> blocks = cache->allocate(/*num_blocks=*/1);
  if (blocks.empty()) {
    return -1;
  }
  blocks.front().set_hash_value(hash.data);
  cache->cache(blocks);
  return blocks.front().id();
}

class TestKVCacheManager : public KVCacheManager {
 public:
  using KVCacheManager::KVCacheManager;

  BlockManager* leaf(int32_t dp_rank, BlockType type) const {
    return device_blocks_->at(dp_rank).leaf_of(type);
  }
};

bool allocate_kv_prefix_for_test(TestKVCacheManager& pool, Sequence& sequence) {
  const int32_t dp_rank = pool.select_dp_rank();
  BlockManager* leaf = pool.leaf(dp_rank, /*type=*/BlockType::KV);
  const HistoryGrowthPlan plan(
      leaf->block_size(),
      sequence.kv_state().num_blocks(leaf->partition_id()),
      sequence.num_tokens());
  auto blocks = leaf->allocate(plan.additional_blocks());
  if (!plan.is_satisfied_by(blocks.size())) {
    return false;
  }
  sequence.set_dp_rank(dp_rank);
  sequence.add_blocks(BlockType::KV, std::move(blocks));
  return true;
}

bool allocate_next_linear_chunk(KVCacheManager& pool, Sequence& sequence) {
  pool.allocate_shared(&sequence);
  const size_t chunk_stride =
      test::recurrent_capacity(pool).value().token_stride;
  const size_t target = std::min(sequence.num_tokens(),
                                 sequence.kv_cache_tokens_num() + chunk_stride);
  return pool.allocate(&sequence, target);
}

class KVCacheManagerTest : public ::testing::Test {
 protected:
  KVCacheManagerTest() { sampling_param_.is_embeddings = false; }

  Sequence make_sequence(size_t index,
                         const std::vector<int32_t>& prompt_tokens) {
    SequenceParams params;
    params.seq_capacity = prompt_tokens.size() + 8;
    params.echo = false;
    params.skip_special_tokens = true;
    params.streaming = false;
    params.enable_schedule_overlap = false;
    params.request_id = "kv_cache_manager_test";
    params.sampling_param = &sampling_param_;
    params.stopping_checker = &stopping_checker_;

    IncrementalDecoder decoder(
        /*prompt=*/"prompt",
        /*num_prompt_tokens=*/prompt_tokens.size(),
        /*echo=*/params.echo,
        /*skip_special_tokens=*/params.skip_special_tokens);

    return Sequence(index,
                    prompt_tokens,
                    /*input_embedding=*/torch::Tensor(),
                    /*mm_data=*/MMData(),
                    decoder,
                    params);
  }

  RequestSamplingParam sampling_param_;
  StoppingChecker stopping_checker_;
};

KVCacheManager::Options make_linear_state_pool_options(
    int32_t linear_state_num_slots) {
  KVCacheManager::Options options;
  options.num_blocks(8).host_num_blocks(0).block_size(4).enable_prefix_cache(
      true);
  // The EMBEDDING pool is sized directly by num_embedding_blocks and is only
  // built under spec decode, so opt in here.
  options.max_seqs_per_batch(0)
      .num_embedding_blocks(4)
      .num_speculative_tokens(1)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(linear_state_num_slots);
  return options;
}

ModelArgs make_shared_cache_model_args() {
  ModelArgs args;
  args.model_type("qwen3_next")
      .n_layers(4)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(1)
      .full_attention_interval(2)
      .linear_num_key_heads(1)
      .linear_num_value_heads(1)
      .linear_key_head_dim(1)
      .linear_value_head_dim(1)
      .linear_conv_kernel_dim(2)
      .mamba_ssm_dtype("float32");
  return args;
}

void attach_model_layout(KVCacheCapacity& capacity,
                         const ModelArgs& args,
                         int64_t block_size,
                         CacheLayoutOptions options = {}) {
  options.block_size = block_size;
  capacity.model_layout(
      std::make_shared<const ModelCacheLayout>(args, options));
}

KVCacheCapacity make_shared_cache_capacity() {
  // Two banks mirror 32-byte Full slices: global group = 64 bytes.
  // Logical IDs and physical slabs have independent capacities.
  KVCacheCapacity capacity;
  capacity.n_blocks(53)
      .block_size(8)
      .num_linear_state_blocks(53)
      .linear_conv_state_len(1)
      .linear_ssm_checkpoint_stride(1)
      .shared_slot_bytes(64)
      .shared_slab_count(12)
      .shared_min_slab_count(5)
      .shared_reserved_slab_count(2)
      .shared_linear_state_slots(4);
  attach_model_layout(
      capacity, make_shared_cache_model_args(), /*block_size=*/8);
  return capacity;
}

}  // namespace

TEST_F(KVCacheManagerTest, GroupedFactoryBindsHistoryAndWindowGeometry) {
  ModelArgs args;
  args.model_type("deepseek_v4")
      .n_layers(4)
      .sliding_window(/*value=*/128)
      .max_seq_len(64)
      .compress_ratios({1, 4, 128, 4});
  KVCacheCapacity capacity;
  capacity.n_blocks(256).block_size(8).swa_count(32).c4_count(64).c128_count(2);
  KVCacheManager::Options options;
  // Logical stride includes KV split; the SWA ring uses physical rows.
  options.num_blocks(256).block_size(16).model_id("grouped");
  attach_model_layout(capacity, args, /*block_size=*/8);
  auto result = KVCacheManagerFactory::create(
      capacity,
      args,
      /*world_size=*/1,
      torch::kBFloat16,
      options,
      PrefillPolicy(/*max_batch_tokens=*/512,
                    /*chunk_tokens=*/512,
                    /*enable_chunked_prefill=*/false,
                    /*enable_fair_budget=*/false),
      /*transfer_coordinator=*/nullptr);
  auto& pool = static_cast<KVCacheManager&>(*result.manager);
  EXPECT_EQ(result.shape.key_cache_shape(), (std::vector<int64_t>{32, 64, 2}));

  Sequence sequence = make_sequence(/*index=*/0, std::vector<int32_t>(64, 7));
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/64));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::C4), 1u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::C128), 1u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::SWA), 4u);
  pool.deallocate_without_cache(&sequence);
}

TEST_F(KVCacheManagerTest, GroupedFactoryKeepsV41SourceOwnershipAndPrefixGate) {
  ModelArgs args;
  args.model_type("deepseek_v41")
      .n_layers(4)
      .sliding_window(/*value=*/16)
      .compress_ratios({1, 2, 1, 2})
      .kv_source_layer_ids({1, 2});
  KVCacheCapacity capacity;
  capacity.n_blocks(32).block_size(8).swa_count(32).c1_count(32).c2_count(16);
  KVCacheManager::Options options;
  options.num_blocks(32).block_size(8).enable_prefix_cache(true);
  CacheLayoutOptions layout_options;
  layout_options.indexer_cache_dtype = "int8";
  attach_model_layout(capacity, args, /*block_size=*/8, layout_options);
  auto result = KVCacheManagerFactory::create(
      capacity,
      args,
      /*world_size=*/1,
      torch::kBFloat16,
      options,
      PrefillPolicy(/*max_batch_tokens=*/512,
                    /*chunk_tokens=*/512,
                    /*enable_chunked_prefill=*/false,
                    /*enable_fair_budget=*/false),
      /*transfer_coordinator=*/nullptr);
  auto& pool = static_cast<KVCacheManager&>(*result.manager);
  const auto partitions = build_grouped_cache_partitions(
      options.model_id(), *capacity.model_layout(), options.block_size());
  ASSERT_EQ(partitions.size(), 3u);
  const auto* c1 = partitions[1].find_component(CacheComponentRole::KEY);
  const auto* c2 = partitions[2].find_component(CacheComponentRole::INDEX);
  const auto* state =
      partitions[0].find_component(CacheComponentRole::COMPRESS_KV_STATE);
  ASSERT_NE(c1, nullptr);
  ASSERT_NE(c2, nullptr);
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(c1->layers, (std::vector<int32_t>{2}));
  EXPECT_EQ(c2->layers, (std::vector<int32_t>{1}));
  EXPECT_EQ(c2->dtype, CacheScalarType::INT8);
  const auto* scale =
      partitions[2].find_component(CacheComponentRole::INDEX_SCALE);
  ASSERT_NE(scale, nullptr);
  EXPECT_EQ(scale->dtype, CacheScalarType::FLOAT16);
  EXPECT_EQ(state->layers, (std::vector<int32_t>{1}));
  EXPECT_TRUE(partitions[1].enable_prefix_cache());
  EXPECT_TRUE(partitions[2].enable_prefix_cache());
  Sequence sequence = make_sequence(/*index=*/0, std::vector<int32_t>(32, 7));
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/32));
  sequence.kv_state().set_kv_cache_tokens_num(32);
  pool.publish_prefix(&sequence);
  pool.deallocate(&sequence);
  ASSERT_EQ(pool.num_blocks_in_prefix_cache().size(), 1u);
  EXPECT_GT(pool.num_blocks_in_prefix_cache().front(), 0u);
}

TEST_F(KVCacheManagerTest, GroupedFactoryPreservesWindowOnlyDraft) {
  ModelArgs args;
  args.model_type("deepseek_v4_mtp")
      .n_layers(1)
      .sliding_window(/*value=*/16)
      .compress_ratios({1});
  KVCacheCapacity capacity;
  capacity.n_blocks(1).block_size(8).swa_count(16);
  KVCacheManager::Options options;
  options.num_blocks(1).block_size(8).enable_prefix_cache(false);
  attach_model_layout(capacity, args, /*block_size=*/8);
  auto result = KVCacheManagerFactory::create(
      capacity,
      args,
      /*world_size=*/1,
      torch::kBFloat16,
      options,
      PrefillPolicy(/*max_batch_tokens=*/64,
                    /*chunk_tokens=*/64,
                    /*enable_chunked_prefill=*/false,
                    /*enable_fair_budget=*/false),
      /*transfer_coordinator=*/nullptr);
  auto& pool = static_cast<KVCacheManager&>(*result.manager);
  Sequence sequence = make_sequence(/*index=*/0, std::vector<int32_t>(16, 7));
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/16));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::SWA), 2u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::C4), 0u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::C128), 0u);
  pool.deallocate(&sequence);
}

TEST_F(KVCacheManagerTest,
       SharedFactoryRequiresChunkingAndAlignedStateCheckpoints) {
  KVCacheManager::Options options;
  // A chunk may align to the capacity block without filling a KV-split block.
  options.block_size(16)
      .enable_linear_state(true)
      .linear_state_chunk_stride(8)
      .enable_prefix_cache(true);
  const auto create_manager = [&options](bool enable_chunked_prefill) {
    return KVCacheManagerFactory::create(
        make_shared_cache_capacity(),
        make_shared_cache_model_args(),
        /*world_size=*/1,
        torch::kBFloat16,
        options,
        PrefillPolicy(/*max_batch_tokens=*/512,
                      options.linear_state_chunk_stride(),
                      enable_chunked_prefill,
                      /*enable_fair_budget=*/false),
        /*transfer_coordinator=*/nullptr);
  };
  auto result = create_manager(/*enable_chunked_prefill=*/true);
  ASSERT_NE(result.manager, nullptr);
  auto& pool = static_cast<KVCacheManager&>(*result.manager);
  EXPECT_EQ(test::recurrent_capacity(pool).value().token_stride, 8u);
  EXPECT_DEATH(create_manager(/*enable_chunked_prefill=*/false),
               "requires block-aligned chunked");
  options.linear_state_chunk_stride(12);
  EXPECT_DEATH(create_manager(/*enable_chunked_prefill=*/true),
               "must be a multiple of block_size");
  options.linear_state_chunk_stride(-1);
  auto automatic = create_manager(/*enable_chunked_prefill=*/true);
  ASSERT_NE(automatic.manager, nullptr);
  auto& automatic_pool = static_cast<KVCacheManager&>(*automatic.manager);
  EXPECT_EQ(test::recurrent_capacity(automatic_pool).value().token_stride,
            512u);
}

TEST_F(KVCacheManagerTest,
       SharedFactoryAllowsUnusedPrefillSettingsWithoutStatePrefixes) {
  for (const bool is_decode : {false, true}) {
    KVCacheManager::Options options;
    options.block_size(8)
        .enable_linear_state(true)
        .enable_prefix_cache(is_decode)
        .instance_is_decode(is_decode);
    auto result = KVCacheManagerFactory::create(
        make_shared_cache_capacity(),
        make_shared_cache_model_args(),
        /*world_size=*/1,
        torch::kBFloat16,
        options,
        PrefillPolicy(/*max_batch_tokens=*/512,
                      options.linear_state_chunk_stride(),
                      /*enable_chunked_prefill=*/false,
                      /*enable_fair_budget=*/false),
        /*transfer_coordinator=*/nullptr);
    ASSERT_NE(result.manager, nullptr);
  }
}

TEST_F(KVCacheManagerTest, FactoryAllowsNonChunkedPrefillWithoutLinearState) {
  KVCacheCapacity capacity;
  capacity.n_blocks(64).block_size(4);
  ModelArgs model_args;
  model_args.model_type("test_model")
      .n_layers(2)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(8);
  KVCacheManager::Options options;
  options.num_blocks(64).block_size(4).enable_prefix_cache(true);
  attach_model_layout(capacity, model_args, /*block_size=*/4);
  auto result = KVCacheManagerFactory::create(
      capacity,
      model_args,
      /*world_size=*/1,
      torch::kBFloat16,
      options,
      PrefillPolicy(/*max_batch_tokens=*/512,
                    options.linear_state_chunk_stride(),
                    /*enable_chunked_prefill=*/false,
                    /*enable_fair_budget=*/false),
      /*transfer_coordinator=*/nullptr);
  ASSERT_NE(result.manager, nullptr);
}

TEST_F(KVCacheManagerTest,
       QwenFactoryKeepsLiveStateIndependentOfHistoryGrowth) {
  KVCacheCapacity capacity;
  capacity.n_blocks(16)
      .block_size(4)
      .n_layers(4)
      .num_linear_state_blocks(8)
      .linear_ssm_checkpoint_stride(3)
      .linear_conv_state_len(5);
  ModelArgs args = make_shared_cache_model_args();
  args.model_type("qwen3_5_text")
      .full_attention_interval(4)
      .layer_types({"linear_attention",
                    "full_attention",
                    "linear_attention",
                    "linear_attention"});
  KVCacheManager::Options options;
  options.num_blocks(16)
      .block_size(4)
      .model_id("target")
      .enable_prefix_cache(false)
      .enable_linear_state(true)
      .num_speculative_tokens(2);
  CacheLayoutOptions layout_options;
  layout_options.num_speculative_tokens = 2;
  layout_options.linear_ssm_checkpoint_stride =
      capacity.linear_ssm_checkpoint_stride();
  attach_model_layout(capacity, args, /*block_size=*/4, layout_options);
  auto result = KVCacheManagerFactory::create(
      capacity,
      args,
      /*world_size=*/1,
      torch::kBFloat16,
      options,
      PrefillPolicy(/*max_batch_tokens=*/128,
                    /*chunk_tokens=*/8,
                    /*enable_chunked_prefill=*/true,
                    /*enable_fair_budget=*/false),
      /*transfer_coordinator=*/nullptr);
  auto& pool = static_cast<KVCacheManager&>(*result.manager);
  EXPECT_EQ(test::recurrent_capacity(pool).value().token_stride, 8u);
  EXPECT_EQ(result.shape.conv_cache_shape().front(), 8);
  EXPECT_EQ(result.shape.ssm_cache_shape().front(), 24);
  const size_t free_states =
      test::recurrent_capacity(pool).value().blocks.free_blocks;
  const auto free_history = pool.num_free_blocks();
  Sequence source = make_sequence(/*index=*/0, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  ASSERT_TRUE(pool.allocate(&source));
  const int32_t live_slot = source.get_linear_state_slot_id();
  ASSERT_GE(live_slot, 0);
  EXPECT_EQ(source.kv_state().num_blocks(BlockType::KV), 3u);
  EXPECT_EQ(test::recurrent_capacity(pool).value().blocks.free_blocks,
            free_states - 1);
  source.kv_state().set_kv_cache_tokens_num(source.num_tokens());
  ASSERT_TRUE(pool.allocate(&source, /*num_tokens=*/13));
  EXPECT_EQ(source.kv_state().num_blocks(BlockType::KV), 4u);
  EXPECT_EQ(source.get_linear_state_slot_id(), live_slot);
  EXPECT_EQ(test::recurrent_capacity(pool).value().blocks.free_blocks,
            free_states - 1);
  pool.deallocate(&source);
  EXPECT_EQ(test::recurrent_capacity(pool).value().blocks.free_blocks,
            free_states);
  EXPECT_EQ(pool.num_free_blocks(), free_history);
}

TEST_F(KVCacheManagerTest, QwenDraftFullLayerOverridesTargetInterval) {
  KVCacheCapacity capacity;
  capacity.n_blocks(16).block_size(4).n_layers(1);
  ModelArgs args = make_shared_cache_model_args();
  args.model_type("qwen3_5_mtp")
      .n_layers(1)
      .full_attention_interval(4)
      .layer_types({"full_attention"});
  KVCacheManager::Options options;
  options.num_blocks(16).block_size(4).model_id("target::mtp_draft");
  attach_model_layout(capacity, args, /*block_size=*/4);
  auto result = KVCacheManagerFactory::create(
      capacity,
      args,
      /*world_size=*/1,
      torch::kBFloat16,
      options,
      PrefillPolicy(/*max_batch_tokens=*/128,
                    /*chunk_tokens=*/8,
                    /*enable_chunked_prefill=*/false,
                    /*enable_fair_budget=*/false),
      /*transfer_coordinator=*/nullptr);
  auto& pool = static_cast<KVCacheManager&>(*result.manager);
  const auto snapshot = pool.capacity_snapshot(/*dp_rank=*/0);
  ASSERT_TRUE(snapshot.has_value());
  ASSERT_EQ(snapshot->partitions.size(), 1u);
  EXPECT_EQ(snapshot->partitions.front().partition_id.model_id,
            "target::mtp_draft");
  EXPECT_FALSE(result.shape.has_ssm_cache_shape());
  auto sequence = make_sequence(/*index=*/0,
                                std::vector<int32_t>(/*count=*/9, /*value=*/7));
  ASSERT_TRUE(pool.allocate(&sequence));
  EXPECT_EQ(sequence.kv_state().num_blocks(/*type=*/BlockType::KV), 3u);
  pool.deallocate_without_cache(&sequence);
}

TEST_F(KVCacheManagerTest, PagedPartitionKeepsSplitStrideAndPoolAccounting) {
  KVCacheCapacity capacity;
  capacity.n_blocks(16).block_size(4).n_layers(2);
  ModelArgs args;
  args.n_layers(2).n_heads(2).n_kv_heads(2).head_dim(16);
  KVCacheManager::Options options;
  options.num_blocks(16).block_size(8).model_id("target");
  attach_model_layout(capacity, args, /*block_size=*/4);
  auto result = KVCacheManagerFactory::create(
      capacity,
      args,
      /*world_size=*/1,
      torch::kBFloat16,
      options,
      PrefillPolicy(/*max_batch_tokens=*/512,
                    /*chunk_tokens=*/128,
                    /*enable_chunked_prefill=*/false,
                    /*enable_fair_budget=*/false),
      /*transfer_coordinator=*/nullptr,
      /*dp_size=*/2);
  auto& pool = static_cast<KVCacheManager&>(*result.manager);
  EXPECT_EQ(pool.model_id(), "target");
  EXPECT_EQ(pool.block_size(), 8);
  const KVCacheShape expected_shape(capacity, args, /*world_size=*/1);
  EXPECT_EQ(result.shape.key_cache_shape(), expected_shape.key_cache_shape());
  EXPECT_EQ(result.shape.value_cache_shape(),
            expected_shape.value_cache_shape());
  const auto free_before = pool.num_free_blocks();
  auto sequence = make_sequence(/*index=*/0,
                                std::vector<int32_t>(/*count=*/9, /*value=*/7));
  sequence.set_dp_rank(/*dp_rank=*/1);
  ASSERT_TRUE(pool.allocate(&sequence));
  EXPECT_EQ(sequence.kv_state().num_blocks(/*type=*/BlockType::KV), 2u);
  EXPECT_EQ(pool.num_free_blocks()[1], free_before[1] - 2);
  pool.deallocate_without_cache(&sequence);
  EXPECT_EQ(pool.num_free_blocks(), free_before);
}

TEST_F(KVCacheManagerTest, PagedPartitionDrivesLeafGrowthAndPrefixCapability) {
  KVCacheManager::Options options;
  options.num_blocks(16).block_size(4).enable_prefix_cache(true);
  PagedCachePartition partition(
      CachePartitionId{"draft", 0},
      /*token_stride=*/8,
      /*enable_prefix_cache=*/false,
      {{CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}},
       {CacheComponentRole::VALUE, CacheScalarType::BFLOAT16, {0}}});
  KVCacheManager pool(
      options, /*dp_size=*/1, /*page_allocator=*/nullptr, std::move(partition));
  EXPECT_EQ(pool.block_size(), 8);
  EXPECT_EQ(pool.model_id(), "draft");
  auto source = make_sequence(/*index=*/0, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  ASSERT_TRUE(pool.allocate(&source));
  EXPECT_EQ(source.kv_state().num_blocks(/*type=*/BlockType::KV), 2u);
  source.kv_state().set_kv_cache_tokens_num(source.num_tokens());
  pool.publish_prefix(&source);
  pool.deallocate(&source);
  EXPECT_EQ(pool.num_blocks_in_prefix_cache(), (std::vector<size_t>{0}));
  auto repeated = make_sequence(/*index=*/1, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  pool.allocate_shared(&repeated);
  EXPECT_EQ(repeated.kv_cache_tokens_num(), 0u);
}

#if defined(USE_NPU)
TEST_F(KVCacheManagerTest, MlaKeepsComponentsInOneHistoryPartition) {
  for (const bool packed_mla : {false, true}) {
    SCOPED_TRACE(packed_mla);
    KVCacheCapacity capacity;
    capacity.n_blocks(16)
        .block_size(128)
        .n_layers(4)
        .enable_mla_kv_cache_quant(packed_mla)
        .enable_indexer_cache_quant(true);
    ModelArgs args;
    args.model_type("glm_moe_dsa")
        .n_layers(4)
        .enable_mla(true)
        .kv_lora_rank(512)
        .qk_rope_head_dim(64)
        .index_n_heads(1)
        .index_head_dim(128)
        .index_topk(8)
        .index_topk_pattern("FSFS");
    KVCacheManager::Options options;
    options.num_blocks(16).block_size(128).model_id("target");
    CacheLayoutOptions layout_options;
    layout_options.kv_cache_dtype = packed_mla ? "int8" : "auto";
    layout_options.indexer_cache_dtype = "int8";
    attach_model_layout(capacity, args, /*block_size=*/128, layout_options);
    auto result = KVCacheManagerFactory::create(
        capacity,
        args,
        /*world_size=*/1,
        torch::kBFloat16,
        options,
        PrefillPolicy(/*max_batch_tokens=*/512,
                      /*chunk_tokens=*/128,
                      /*enable_chunked_prefill=*/false,
                      /*enable_fair_budget=*/false),
        /*transfer_coordinator=*/nullptr);
    auto& pool = static_cast<KVCacheManager&>(*result.manager);
    const auto snapshot = pool.capacity_snapshot(/*dp_rank=*/0);
    ASSERT_TRUE(snapshot.has_value());
    ASSERT_EQ(snapshot->partitions.size(), 1u);
    EXPECT_EQ(result.shape.key_cache_shape(),
              (std::vector<int64_t>{16, 128, 1, packed_mla ? 656 : 512}));
    EXPECT_EQ(result.shape.value_cache_shape(),
              (std::vector<int64_t>{16, 128, 1, packed_mla ? 656 : 64}));
    auto sequence = make_sequence(
        /*index=*/0, std::vector<int32_t>(/*count=*/129, /*value=*/7));
    ASSERT_TRUE(pool.allocate(&sequence));
    EXPECT_EQ(sequence.kv_state().num_blocks(/*type=*/BlockType::KV), 2u);
    pool.deallocate_without_cache(&sequence);
  }
}

TEST_F(KVCacheManagerTest, GlmMtpTailOnlyUsesCheckpointStateWithoutSsmRows) {
  ModelArgs args;
  args.model_type("glm5_next_mtp")
      .n_layers(1)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(16)
      .enable_mla(true)
      .kv_lora_rank(16)
      .qk_rope_head_dim(8)
      .index_n_heads(1)
      .index_head_dim(8)
      .index_topk(2)
      .index_kpool(4)
      .index_kpool_compress(true)
      .index_kpool_always_select_tail(true)
      .full_attention_interval(4)
      .layer_types({"deepseek_sparse_attention"})
      .indexer_types({"full"});
  KVCacheCapacity capacity;
  capacity.n_blocks(16)
      .block_size(8)
      .n_layers(1)
      .num_linear_state_blocks(8)
      .linear_ssm_checkpoint_stride(5)
      .kpool_layout(KPoolCacheLayout::COMPRESSED_WITH_TAIL)
      .kpool_tail_len(9);
  KVCacheManager::Options options;
  options.num_blocks(16)
      .block_size(8)
      .model_id("target::mtp_draft")
      .enable_prefix_cache(true)
      .enable_linear_state(true);
  CacheLayoutOptions layout_options;
  layout_options.block_size = 8;
  layout_options.kpool_layout = KPoolCacheLayout::COMPRESSED_WITH_TAIL;
  layout_options.kpool_tail_len = capacity.kpool_tail_len();
  auto model_layout = ModelCacheLayout::for_storage(args, layout_options);
  capacity.model_layout(
      std::make_shared<const ModelCacheLayout>(std::move(model_layout)));
  auto result = KVCacheManagerFactory::create(
      capacity,
      args,
      /*world_size=*/1,
      torch::kBFloat16,
      options,
      PrefillPolicy(/*max_batch_tokens=*/128,
                    /*chunk_tokens=*/16,
                    /*enable_chunked_prefill=*/true,
                    /*enable_fair_budget=*/false),
      /*transfer_coordinator=*/nullptr);
  auto& pool = static_cast<KVCacheManager&>(*result.manager);
  const auto recurrent = test::recurrent_capacity(pool);
  ASSERT_TRUE(recurrent.has_value());
  EXPECT_EQ(recurrent->partition_id.model_id, "target::mtp_draft");
  EXPECT_EQ(recurrent->token_stride, 16u);
  EXPECT_FALSE(result.shape.has_conv_cache_shape());
  EXPECT_FALSE(result.shape.has_ssm_cache_shape());
  Sequence source = make_sequence(
      0, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17});
  ASSERT_TRUE(pool.allocate(&source, /*num_tokens=*/16));
  ASSERT_GE(source.get_linear_state_slot_id(), 0);
  source.kv_state().set_kv_cache_tokens_num(/*num=*/16);
  ASSERT_TRUE(pool.allocate(&source));
  ASSERT_EQ(source.kv_state().num_cached_blocks(/*type=*/BlockType::LINEAR),
            1u);
  pool.deallocate_without_cache(&source);
  Sequence repeated = make_sequence(
      1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17});
  pool.allocate_shared(&repeated);
  EXPECT_EQ(repeated.kv_cache_tokens_num(), 16u);
  pool.deallocate_without_cache(&repeated);
}

#endif

TEST(KVCacheManagerFactoryTest,
     ValidatesVirtualMemoryHostOffloadProviderBeforeAllocation) {
  KVCacheCapacity capacity;
  capacity.n_blocks(64).block_size(4);
  ModelArgs model_args;
  model_args.model_type("test_model")
      .n_layers(2)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(8);
  KVCacheManager::Options options;
  options.enable_vmm_kvcache(true).enable_host_offload(true);
  HostCacheValidationOptions host_options;
  host_options.host_blocks_factor = 2.0;

  attach_model_layout(capacity, model_args, /*block_size=*/4);
  EXPECT_DEATH(KVCacheManagerFactory::create(
                   capacity,
                   model_args,
                   /*world_size=*/1,
                   torch::kBFloat16,
                   options,
                   PrefillPolicy(/*max_batch_tokens=*/512,
                                 options.linear_state_chunk_stride(),
                                 /*enable_chunked_prefill=*/true,
                                 /*enable_fair_budget=*/false),
                   /*transfer_coordinator=*/nullptr,
                   /*dp_size=*/1,
                   host_options),
               "current platform has no host KV offload");
}

TEST(KVCacheManagerFactoryTest,
     ValidatesVirtualMemoryHostOffloadPrefixCacheBeforeAllocation) {
  KVCacheCapacity capacity;
  capacity.n_blocks(64).block_size(4);
  ModelArgs model_args;
  model_args.model_type("test_model")
      .n_layers(2)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(8);
  KVCacheManager::Options options;
  options.enable_vmm_kvcache(true).enable_host_offload(true);
  HostCacheValidationOptions host_options;
  host_options.host_blocks_factor = 2.0;
  host_options.supports_host_kv_offload = true;
  host_options.enable_prefix_cache = false;

  attach_model_layout(capacity, model_args, /*block_size=*/4);
  EXPECT_DEATH(KVCacheManagerFactory::create(
                   capacity,
                   model_args,
                   /*world_size=*/1,
                   torch::kBFloat16,
                   options,
                   PrefillPolicy(/*max_batch_tokens=*/512,
                                 options.linear_state_chunk_stride(),
                                 /*enable_chunked_prefill=*/true,
                                 /*enable_fair_budget=*/false),
                   /*transfer_coordinator=*/nullptr,
                   /*dp_size=*/1,
                   host_options),
               "prefix caching is disabled");
}

TEST_F(KVCacheManagerTest, SharedFactorySeparatesLogicalIdsAndPhysicalBudget) {
  KVCacheManager::Options options;
  options.block_size(8)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .enable_prefix_cache(false);
  auto result = KVCacheManagerFactory::create(
      make_shared_cache_capacity(),
      make_shared_cache_model_args(),
      /*world_size=*/1,
      torch::kBFloat16,
      options,
      PrefillPolicy(/*max_batch_tokens=*/512,
                    options.linear_state_chunk_stride(),
                    /*enable_chunked_prefill=*/true,
                    /*enable_fair_budget=*/false),
      /*transfer_coordinator=*/nullptr);
  EXPECT_EQ(result.shape.key_cache_shape().front(), 53);
  EXPECT_EQ(result.shape.conv_cache_shape().front(), 53);
  EXPECT_EQ(result.manager->block_resource_units(BlockType::KV, 2), 128);
  EXPECT_EQ(result.manager->block_resource_units(BlockType::LINEAR, 1), 20);
  ASSERT_EQ(result.manager->num_free_blocks(), std::vector<size_t>{640});
  auto sequence = make_sequence(0, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  ASSERT_TRUE(result.manager->allocate(&sequence));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 2);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1);
  EXPECT_EQ(result.manager->num_free_blocks(), std::vector<size_t>{492});
  result.manager->deallocate(&sequence);
  EXPECT_EQ(result.manager->num_free_blocks(), std::vector<size_t>{640});
}

TEST_F(KVCacheManagerTest, SharedFactoryAccountsForTypedSlabFragmentation) {
  KVCacheManager::Options options;
  options.block_size(8)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .enable_prefix_cache(false);
  KVCacheCapacity capacity = make_shared_cache_capacity();
  capacity.shared_slab_count(5);
  auto result = KVCacheManagerFactory::create(
      capacity,
      make_shared_cache_model_args(),
      /*world_size=*/1,
      torch::kBFloat16,
      options,
      PrefillPolicy(/*max_batch_tokens=*/512,
                    options.linear_state_chunk_stride(),
                    /*enable_chunked_prefill=*/true,
                    /*enable_fair_budget=*/false),
      /*transfer_coordinator=*/nullptr);
  auto first = make_sequence(0, {1, 2, 3, 4, 5, 6, 7, 8});
  auto second = make_sequence(1, {9, 10, 11, 12, 13, 14, 15, 16});
  EXPECT_EQ(result.manager->check_cache_capacity(
                {{&first, 8}}, CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::CAN_ATTEMPT);
  // Two Full blocks plus one state cost 148 B, below the 192 B budget,
  // but require two KV groups and one group for each recurrent role.
  EXPECT_EQ(result.manager->check_cache_capacity(
                {{&first, 16}}, CacheCapacityCheck::TOTAL_CAPACITY),
            CacheCapacityStatus::EXCEEDS_CAPACITY);
  EXPECT_EQ(
      result.manager->check_cache_capacity({{&first, 8}, {&second, 8}},
                                           CacheCapacityCheck::TOTAL_CAPACITY),
      CacheCapacityStatus::EXCEEDS_CAPACITY);
  ASSERT_TRUE(result.manager->allocate(&first));
  EXPECT_FALSE(result.manager->allocate(&second));
  result.manager->deallocate(&first);
  EXPECT_EQ(result.manager->num_free_blocks(), std::vector<size_t>{192});
}

TEST(KVCacheManagerFactoryTest, RejectsSharedStorageCostMismatch) {
  KVCacheManager::Options options;
  options.block_size(8)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .enable_prefix_cache(false);
  auto capacity = make_shared_cache_capacity();
  capacity.shared_linear_state_slots(3);
  EXPECT_DEATH(KVCacheManagerFactory::create(
                   capacity,
                   make_shared_cache_model_args(),
                   /*world_size=*/1,
                   torch::kBFloat16,
                   options,
                   PrefillPolicy(/*max_batch_tokens=*/512,
                                 options.linear_state_chunk_stride(),
                                 /*enable_chunked_prefill=*/true,
                                 /*enable_fair_budget=*/false),
                   /*transfer_coordinator=*/nullptr),
               "num_linear_groups");
}

TEST(BlockManagerTest, Basic) {
  constexpr uint32_t n_blocks = 10;
  constexpr size_t usable_blocks = n_blocks - 1;
  BlockManager::Options options;
  options.num_blocks(n_blocks).block_size(/*value=*/2);
  BlockManagerImpl manager(options);

  {
    const std::vector<Block> blocks = manager.allocate(usable_blocks);
    ASSERT_EQ(blocks.size(), usable_blocks);
    for (size_t i = 0; i < usable_blocks; ++i) {
      EXPECT_EQ(blocks[i].id(), i + 1);
    }
    EXPECT_TRUE(manager.allocate(/*num_blocks=*/1).empty());
  }
  EXPECT_EQ(manager.num_free_blocks(), usable_blocks);

  std::vector<Block> blocks = manager.allocate(/*num_blocks=*/2);
  ASSERT_EQ(blocks.size(), 2u);
  Block& block = blocks[0];
  {
    const Block alias = block;
    EXPECT_EQ(alias.id(), block.id());
    EXPECT_EQ(block.ref_count(), 2);
  }
  blocks.back() = block;
  EXPECT_EQ(blocks.back().id(), block.id());
  EXPECT_EQ(block.ref_count(), 2);
  blocks.pop_back();
  EXPECT_EQ(block.ref_count(), 1);

  {
    const Block pinned(block, /*pin_block=*/true);
    EXPECT_EQ(block.ref_count(), 2);
    EXPECT_EQ(block.unpinned_ref_count(), 1);
  }
  const int32_t id = block.id();
  const Block moved = std::move(block);
  EXPECT_EQ(moved.id(), id);
  EXPECT_EQ(moved.ref_count(), 1);
}

TEST_F(KVCacheManagerTest, ManagerContractAssignsDpAndReleasesEmbedding) {
  KVCacheManagerOptions options;
  options.num_blocks(8)
      .block_size(4)
      .enable_prefix_cache(false)
      .num_speculative_tokens(1)
      .num_embedding_blocks(3)
      .model_id("contract-test");
  KVCacheManager pool(options, /*dp_size=*/2);
  KVCacheManager& manager = pool;
  Sequence first = make_sequence(0, {1, 2, 3, 4});
  Sequence second = make_sequence(1, {5, 6, 7, 8});

  ASSERT_TRUE(manager.allocate(&first));
  ASSERT_TRUE(manager.allocate_for_profiling(&second, second.num_tokens()));
  EXPECT_NE(first.dp_rank(), second.dp_rank());
  EXPECT_GT(first.get_embedding_block_id(), 0);
  EXPECT_GT(second.get_embedding_block_id(), 0);
  EXPECT_EQ(manager.model_id(), "contract-test");
  EXPECT_FALSE(manager.uses_virtual_memory());
  EXPECT_EQ(manager.num_used_blocks(), (std::vector<size_t>{1, 1}));

  manager.deallocate(&first);
  manager.deallocate_without_cache(&second);
  EXPECT_FALSE(first.has_any_blocks());
  EXPECT_FALSE(second.has_any_blocks());
  EXPECT_EQ(manager.num_used_blocks(), (std::vector<size_t>{0, 0}));
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), (std::vector<size_t>{0, 0}));
  ASSERT_TRUE(manager.allocate(&first));
  EXPECT_GT(first.get_embedding_block_id(), 0);
  manager.deallocate_without_cache(&first);
}

TEST_F(KVCacheManagerTest, ManagerContractKeepsAverageAndAdmissionUsage) {
  KVCacheManagerOptions options;
  options.num_blocks(8).block_size(4).enable_prefix_cache(false);
  KVCacheManager pool(options, /*dp_size=*/2);
  KVCacheManager& manager = pool;
  Sequence sequence = make_sequence(0, {1, 2, 3, 4});
  sequence.set_dp_rank(0);
  ASSERT_TRUE(manager.allocate(&sequence));
  EXPECT_GT(manager.average_cache_utilization(), 0.0f);
  EXPECT_DOUBLE_EQ(manager.kv_cache_utilization(), 0.0);
  manager.deallocate_without_cache(&sequence);
  EXPECT_FLOAT_EQ(manager.average_cache_utilization(), 0.0f);
}

TEST_F(KVCacheManagerTest, ManagerContractKeepsPermanentDecodeBound) {
  KVCacheManagerOptions options;
  options.num_blocks(3)
      .block_size(4)
      .enable_prefix_cache(false)
      .instance_is_decode(true);
  KVCacheManager pool(options);
  KVCacheManager& manager = pool;
  Sequence fits = make_sequence(0, std::vector<int32_t>(8, 1));
  Sequence too_long = make_sequence(1, std::vector<int32_t>(9, 1));
  ASSERT_TRUE(manager.allocate(&fits));
  EXPECT_FALSE(manager.exceeds_decode_capacity(&fits));
  EXPECT_TRUE(manager.exceeds_decode_capacity(&too_long));
  manager.deallocate_without_cache(&fits);
  EXPECT_TRUE(manager.exceeds_decode_capacity(&too_long));
}

TEST_F(KVCacheManagerTest, AllocateAssignsSingleBlockWhenEnabled) {
  ScopedValue<int32_t> max_seqs_guard(
      &SchedulerConfig::get_instance().max_seqs_per_batch(), 0);

  KVCacheManager::Options options;
  options.num_blocks(8).host_num_blocks(0).block_size(1).enable_prefix_cache(
      false);
  options.num_embedding_blocks(FLAGS_max_seqs_per_batch + 2)
      .num_speculative_tokens(1)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(64);
  KVCacheManager pool(options, /*dp_size=*/1);

  Sequence seq = make_sequence(0, /*prompt_tokens=*/{1, 2, 3});
  EXPECT_TRUE(pool.allocate(&seq));
  EXPECT_GT(seq.get_embedding_block_id(), 0);
}

TEST_F(KVCacheManagerTest, EqualAvailableCapacityRotatesAcrossDpRanks) {
  KVCacheManager::Options options;
  options.num_blocks(1).block_size(1).enable_prefix_cache(false);
  KVCacheManager pool(options, /*dp_size=*/3);

  EXPECT_EQ(pool.select_dp_rank(), 0);
  EXPECT_EQ(pool.select_dp_rank(), 1);
  EXPECT_EQ(pool.select_dp_rank(), 2);
  EXPECT_EQ(pool.select_dp_rank(), 0);
}

TEST_F(KVCacheManagerTest, DpLinearStateAndPrefixCachesAreIsolated) {
  KVCacheManager::Options options;
  options.num_blocks(8)
      .host_num_blocks(0)
      .block_size(4)
      .enable_prefix_cache(true)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(4);
  TestKVCacheManager pool(options, /*dp_size=*/2);

  Sequence first = make_sequence(0, /*prompt_tokens=*/{1, 2, 3, 4});
  Sequence second = make_sequence(1, /*prompt_tokens=*/{5, 6, 7, 8});
  first.set_dp_rank(0);
  second.set_dp_rank(1);

  ASSERT_TRUE(pool.allocate(&first));
  ASSERT_TRUE(pool.allocate(&second));
  EXPECT_EQ(first.dp_rank(), 0);
  EXPECT_EQ(second.dp_rank(), 1);
  // Slot 0 is reserved independently in each DP-local slot namespace, so both
  // replicas may validly assign the same positive slot id.
  const int32_t second_output_id = second.get_linear_state_slot_id();
  EXPECT_GT(second_output_id, 0);
  EXPECT_EQ(first.get_linear_state_slot_id(), second_output_id);

  BlockManager* first_linear =
      pool.leaf(/*dp_rank=*/0, /*type=*/BlockType::LINEAR);
  BlockManager* second_linear =
      pool.leaf(/*dp_rank=*/1, /*type=*/BlockType::LINEAR);
  ASSERT_NE(first_linear, nullptr);
  ASSERT_NE(second_linear, nullptr);
  ASSERT_NE(first_linear, second_linear);

  const XXH3Key first_only_hash = make_prefix_hash(/*tag=*/42);
  ASSERT_GE(insert_linear_state_checkpoint(first_linear, first_only_hash), 1);
  EXPECT_TRUE(test::contains_checkpoint(first_linear, first_only_hash));
  EXPECT_FALSE(test::contains_checkpoint(second_linear, first_only_hash));

  pool.deallocate_without_cache(&first);
  EXPECT_EQ(second.dp_rank(), 1);
  EXPECT_EQ(second.get_linear_state_slot_id(), second_output_id);
  pool.deallocate_without_cache(&second);
}

TEST_F(KVCacheManagerTest, DpSelectionCountsEvictablePrefixBlocksAsAvailable) {
  KVCacheManager::Options options;
  options.num_blocks(4).block_size(1).enable_prefix_cache(true);
  KVCacheManager pool(options, /*dp_size=*/2);

  Sequence active = make_sequence(0, /*prompt_tokens=*/{1});
  active.set_dp_rank(0);
  ASSERT_TRUE(pool.allocate(&active));

  Sequence cached = make_sequence(1, /*prompt_tokens=*/{2, 3, 4});
  cached.set_dp_rank(1);
  ASSERT_TRUE(pool.allocate(&cached));
  cached.kv_state().set_kv_cache_tokens_num(cached.num_tokens());
  pool.deallocate(&cached);

  const std::vector<size_t> free_blocks = pool.num_free_blocks();
  const std::vector<size_t> used_blocks = pool.num_used_blocks();
  ASSERT_EQ(free_blocks.size(), 2u);
  ASSERT_EQ(used_blocks.size(), 2u);
  EXPECT_GT(free_blocks[0], free_blocks[1]);
  EXPECT_GT(used_blocks[0], used_blocks[1]);
  EXPECT_DOUBLE_EQ(pool.kv_cache_utilization(), 0.0);
  EXPECT_EQ(pool.select_dp_rank(), 1);

  pool.deallocate(&active);
}

TEST_F(KVCacheManagerTest, DeallocateReleasesSingleBlockId) {
  ScopedValue<int32_t> max_seqs_guard(
      &SchedulerConfig::get_instance().max_seqs_per_batch(), 0);

  KVCacheManager::Options options;
  options.num_blocks(8).host_num_blocks(0).block_size(1).enable_prefix_cache(
      false);
  options.num_embedding_blocks(FLAGS_max_seqs_per_batch + 2)
      .num_speculative_tokens(1)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(64);
  KVCacheManager pool(options, /*dp_size=*/1);

  Sequence seq1 = make_sequence(0, /*prompt_tokens=*/{1, 2, 3});
  ASSERT_TRUE(pool.allocate(&seq1));
  const int32_t id1 = seq1.get_embedding_block_id();
  pool.deallocate(&seq1);
  EXPECT_FALSE(seq1.get_embedding_block_id() >= 0);

  Sequence seq2 = make_sequence(1, /*prompt_tokens=*/{4, 5, 6});
  ASSERT_TRUE(pool.allocate(&seq2));
  EXPECT_EQ(seq2.get_embedding_block_id(), id1);
}

TEST_F(KVCacheManagerTest, EmbeddingBlockCapacityUsesNumEmbeddingBlocks) {
  ScopedValue<int32_t> max_seqs_guard(
      &SchedulerConfig::get_instance().max_seqs_per_batch(), 0);

  KVCacheManager::Options options;
  // The EMBEDDING pool is sized directly by num_embedding_blocks (id 0 is
  // reserved for padding, so 5 exposes 4 usable ids for the 4 sequences).
  options.num_blocks(16)
      .host_num_blocks(0)
      .block_size(1)
      .enable_prefix_cache(false)
      .max_seqs_per_batch(4);
  options.num_embedding_blocks(5)
      .num_speculative_tokens(1)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(64);
  KVCacheManager pool(options, /*dp_size=*/1);

  constexpr size_t kSequenceCount = 4;
  std::vector<std::unique_ptr<Sequence>> sequences;
  sequences.reserve(kSequenceCount);
  for (size_t i = 0; i < kSequenceCount; ++i) {
    auto sequence = std::unique_ptr<Sequence>(
        new Sequence(make_sequence(i, /*prompt_tokens=*/{1})));
    EXPECT_TRUE(pool.allocate(sequence.get()));
    EXPECT_TRUE(sequence->get_embedding_block_id() >= 0);
    sequences.push_back(std::move(sequence));
  }
}

TEST_F(KVCacheManagerTest, AllocateKvFailureRollsBackSingleBlock) {
  KVCacheManager::Options options;
  options.num_blocks(3).host_num_blocks(0).block_size(1).enable_prefix_cache(
      false);
  // id 0 is reserved for padding, so capacity 3 exposes 2 usable single-block
  // ids, enough for the two sequences allocated after the rollback. Zero out
  // max_seqs_per_batch so num_embedding_blocks alone drives the EMBEDDING pool
  // size.
  options.max_seqs_per_batch(0)
      .num_embedding_blocks(3)
      .num_speculative_tokens(1)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(64);
  KVCacheManager pool(options, /*dp_size=*/1);

  std::vector<int32_t> huge_prompt(4, 1);
  Sequence fail_seq = make_sequence(0, huge_prompt);
  EXPECT_FALSE(pool.allocate(&fail_seq));
  EXPECT_FALSE(fail_seq.get_embedding_block_id() >= 0);

  // The unified slot must have been rolled back, leaving enough capacity for
  // two new sequences to allocate.
  Sequence seq1 = make_sequence(1, /*prompt_tokens=*/{1});
  Sequence seq2 = make_sequence(2, /*prompt_tokens=*/{2});
  EXPECT_TRUE(pool.allocate(&seq1));
  EXPECT_TRUE(pool.allocate(&seq2));
  EXPECT_TRUE(seq1.get_embedding_block_id() >= 0);
  EXPECT_TRUE(seq2.get_embedding_block_id() >= 0);
}

TEST_F(KVCacheManagerTest, SingleBlockCapacityCanBeLowerThanMaxSeqs) {
  KVCacheManager::Options options;
  // The EMBEDDING pool is sized directly by num_embedding_blocks, independent
  // of max_seqs_per_batch. id 0 is reserved for padding, so 4 exposes 3 usable
  // ids -- a deliberately smaller pool than the scheduler's max_seqs view.
  options.num_blocks(16)
      .host_num_blocks(0)
      .block_size(1)
      .max_seqs_per_batch(0)
      .num_embedding_blocks(4)
      .enable_prefix_cache(false);
  options.num_speculative_tokens(1)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(64);
  KVCacheManager pool(options, /*dp_size=*/1);

  Sequence seq0 = make_sequence(0, /*prompt_tokens=*/{1});
  Sequence seq1 = make_sequence(1, /*prompt_tokens=*/{2});
  Sequence seq2 = make_sequence(2, /*prompt_tokens=*/{3});
  Sequence seq3 = make_sequence(3, /*prompt_tokens=*/{4});

  EXPECT_TRUE(pool.allocate(&seq0));
  EXPECT_TRUE(pool.allocate(&seq1));
  EXPECT_TRUE(pool.allocate(&seq2));
  EXPECT_FALSE(pool.allocate(&seq3));

  EXPECT_TRUE(seq0.get_embedding_block_id() >= 0);
  EXPECT_TRUE(seq1.get_embedding_block_id() >= 0);
  EXPECT_TRUE(seq2.get_embedding_block_id() >= 0);
  EXPECT_FALSE(seq3.get_embedding_block_id() >= 0);
}

TEST_F(KVCacheManagerTest, DpRankSelectionSkipsExhaustedSingleBlockPool) {
  KVCacheManager::Options options;
  // id 0 is reserved for padding, so capacity 2 exposes 1 usable block per
  // rank. Zero out max_seqs_per_batch so num_embedding_blocks alone drives the
  // EMBEDDING pool size.
  options.num_blocks(16)
      .host_num_blocks(0)
      .block_size(1)
      .max_seqs_per_batch(0)
      .num_embedding_blocks(2)
      .enable_prefix_cache(false);
  options.num_speculative_tokens(1)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(64);
  KVCacheManager pool(options, /*dp_size=*/2);

  Sequence seq0 = make_sequence(0, /*prompt_tokens=*/{1});
  ASSERT_TRUE(pool.allocate(&seq0));
  EXPECT_EQ(seq0.dp_rank(), 0);

  Sequence seq1 = make_sequence(1, /*prompt_tokens=*/{2});
  ASSERT_TRUE(pool.allocate(&seq1));
  EXPECT_EQ(seq1.dp_rank(), 1);
}

TEST_F(KVCacheManagerTest, SingleBlockExhaustionBehavesLikeKvBlockExhaustion) {
  KVCacheManager::Options options;
  // id 0 is reserved for padding, so capacity 2 exposes 1 usable block per
  // rank. Zero out max_seqs_per_batch so num_embedding_blocks alone drives the
  // EMBEDDING pool size.
  options.num_blocks(16)
      .host_num_blocks(0)
      .block_size(1)
      .max_seqs_per_batch(0)
      .num_embedding_blocks(2)
      .enable_prefix_cache(false);
  options.num_speculative_tokens(1)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(64);
  KVCacheManager pool(options, /*dp_size=*/2);

  Sequence seq0 = make_sequence(0, /*prompt_tokens=*/{1});
  Sequence seq1 = make_sequence(1, /*prompt_tokens=*/{2});
  ASSERT_TRUE(pool.allocate(&seq0));
  ASSERT_TRUE(pool.allocate(&seq1));

  Sequence retry = make_sequence(2, /*prompt_tokens=*/{3});
  EXPECT_FALSE(pool.allocate(&retry));
  const int32_t retry_dp_rank = retry.dp_rank();
  ASSERT_TRUE(retry_dp_rank == seq0.dp_rank() ||
              retry_dp_rank == seq1.dp_rank());

  Sequence* selected_sequence = retry_dp_rank == seq0.dp_rank() ? &seq0 : &seq1;
  pool.deallocate(selected_sequence);
  ASSERT_TRUE(pool.allocate(&retry));
  EXPECT_EQ(retry.dp_rank(), retry_dp_rank);
}

TEST_F(KVCacheManagerTest, AllocateAssignsSingleBlockWhenLinearStateDisabled) {
  ScopedValue<int32_t> max_seqs_guard(
      &SchedulerConfig::get_instance().max_seqs_per_batch(), 2);

  KVCacheManager::Options options;
  options.num_blocks(8).host_num_blocks(0).block_size(1).enable_prefix_cache(
      false);
  options.num_speculative_tokens(1).num_embedding_blocks(4);
  KVCacheManager pool(options, /*dp_size=*/1);

  Sequence seq = make_sequence(0, /*prompt_tokens=*/{1, 2});
  EXPECT_TRUE(pool.allocate(&seq));
  EXPECT_TRUE(seq.get_embedding_block_id() >= 0);
}

TEST_F(KVCacheManagerTest, CapacityReportsKvPoolWhenLinearStateEnabled) {
  ScopedValue<int32_t> max_seqs_guard(&FLAGS_max_seqs_per_batch, 4);

  // KV blocks are coarse (block_size=8) while the LINEAR leaf's slot pool has
  // block_size=1 and many more slots. The scheduler-facing capacity must follow
  // the KV admission leaf; the LINEAR leaf is a per-sequence resource slot and
  // must never win capacity_leaf() (it would otherwise report the linear slot
  // pool and hand the scheduler a wrong block budget). num_linear_state_slots
  // is set well above num_blocks so the two pools are unambiguous.
  constexpr size_t kKvBlocks = 32;
  constexpr int32_t kLinearStateSlots = 256;
  KVCacheManager::Options options;
  options.num_blocks(kKvBlocks)
      .host_num_blocks(0)
      .block_size(8)
      .enable_prefix_cache(false);
  options.num_embedding_blocks(FLAGS_max_seqs_per_batch + 2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(8)
      .linear_state_num_slots(kLinearStateSlots);
  KVCacheManager pool(options, /*dp_size=*/1);

  // Each leaf reserves slot 0 as padding, so a fresh KV pool reports
  // kKvBlocks - 1 free. The key invariant: capacity tracks the KV pool, never
  // the (much larger) linear slot pool.
  const std::vector<size_t> free = pool.num_free_blocks();
  ASSERT_EQ(free.size(), 1u);
  EXPECT_EQ(free[0], kKvBlocks - 1);
  EXPECT_LT(free[0], static_cast<size_t>(kLinearStateSlots));
}

TEST_F(KVCacheManagerTest, AllocateAfterPrefixCacheHitAllocatesSuffixBlocks) {
  ScopedValue<int32_t> max_seqs_guard(&FLAGS_max_seqs_per_batch, 2);

  KVCacheManager::Options options;
  options.num_blocks(16).host_num_blocks(0).block_size(4).enable_prefix_cache(
      true);
  KVCacheManager pool(options, /*dp_size=*/1);

  Sequence cached_seq =
      make_sequence(0, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8});
  ASSERT_TRUE(pool.allocate(&cached_seq));
  cached_seq.kv_state().set_kv_cache_tokens_num(cached_seq.num_tokens());
  pool.publish_prefix(&cached_seq);
  pool.deallocate(&cached_seq);

  Sequence hit_seq =
      make_sequence(1, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  ASSERT_TRUE(pool.allocate(&hit_seq, hit_seq.num_tokens()));
  EXPECT_EQ(hit_seq.kv_state().shared_blocks_num(BlockType::KV), 2);
  EXPECT_GE(hit_seq.kv_state().current_max_tokens_capacity(),
            hit_seq.num_tokens());
}

TEST_F(KVCacheManagerTest, PdPrefillPublishesReusableComputedPrefix) {
  auto journal = std::make_shared<KVCacheEventJournal>();
  KVCacheManager::Options options;
  options.num_blocks(16)
      .block_size(4)
      .enable_prefix_cache(true)
      .enable_disagg_pd(true)
      .event_journal(journal);
  KVCacheManager pool(options, /*dp_size=*/1);

  Sequence source =
      make_sequence(0, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8});
  ASSERT_TRUE(pool.allocate(&source));
  EXPECT_TRUE(journal->read("", 0)["events"].empty());
  source.kv_state().set_kv_cache_tokens_num(source.num_tokens());
  pool.publish_prefix(&source);
  pool.deallocate(&source);

  const nlohmann::json snapshot = journal->read("", 0);
  ASSERT_EQ(snapshot["events"].size(), 2);
  for (const auto& event : snapshot["events"]) {
    EXPECT_EQ(event["medium"], "gpu");
  }
  Sequence hit =
      make_sequence(1, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  ASSERT_TRUE(pool.allocate(&hit, hit.num_tokens()));
  EXPECT_EQ(hit.kv_state().shared_blocks_num(BlockType::KV), 2);
  pool.deallocate(&hit);
}

TEST_F(KVCacheManagerTest, PdDecodeCannotPublishUnconfirmedRemoteKv) {
  KVCacheManager::Options options;
  options.num_blocks(16)
      .block_size(4)
      .enable_prefix_cache(true)
      .enable_disagg_pd(true)
      .instance_is_decode(true)
      .event_journal(std::make_shared<KVCacheEventJournal>());
  EXPECT_DEATH(KVCacheManager(options, /*dp_size=*/1),
               "KV events in disaggregated PD require a PREFILL instance");
}

TEST_F(KVCacheManagerTest, LinearStateBlockManagerMatchesOnlyCheckpointHashes) {
  ScopedValue<int32_t> max_seqs_guard(&FLAGS_max_seqs_per_batch, 4);

  KVCacheManager::Options options;
  options.num_blocks(8).host_num_blocks(0).block_size(4).enable_prefix_cache(
      true);
  options.num_embedding_blocks(FLAGS_max_seqs_per_batch + 2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(64);
  TestKVCacheManager pool(options, /*dp_size=*/1);

  Sequence cached_seq =
      make_sequence(0, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8});
  ASSERT_TRUE(allocate_kv_prefix_for_test(pool, cached_seq));
  cached_seq.kv_state().set_kv_cache_tokens_num(cached_seq.num_tokens());
  pool.publish_prefix(&cached_seq);
  cached_seq.update_linear_state_hashes(options.block_size());
  const XXH3Key checkpoint_hash = cached_seq.linear_state_hashes().back();
  pool.deallocate_without_cache(&cached_seq);

  // Without a linear-state checkpoint for the prefix boundary, prefix reuse is
  // trimmed away: the recurrent state cannot be restored, so a hit would be
  // unsafe.
  Sequence miss_seq =
      make_sequence(1, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8});
  const std::vector<size_t> used_blocks_before_miss = pool.num_used_blocks();
  ASSERT_TRUE(allocate_next_linear_chunk(pool, miss_seq));
  EXPECT_EQ(miss_seq.kv_state().shared_blocks_num(BlockType::KV), 0u);
  pool.deallocate_without_cache(&miss_seq);
  EXPECT_EQ(pool.num_used_blocks(), used_blocks_before_miss);

  // Pin a checkpoint for the boundary hash directly in the slot pool, the same
  // way the scheduler does while resolving cache ops. Now the prefix is
  // reusable up to that boundary.
  BlockManager* prefix_cache =
      pool.leaf(/*dp_rank=*/0, /*type=*/BlockType::LINEAR);
  ASSERT_NE(prefix_cache, nullptr);
  EXPECT_GE(insert_linear_state_checkpoint(prefix_cache, checkpoint_hash), 1);
  EXPECT_TRUE(test::contains_checkpoint(prefix_cache, checkpoint_hash));

  Sequence hit_seq =
      make_sequence(2,
                    /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  ASSERT_TRUE(allocate_next_linear_chunk(pool, hit_seq));
  EXPECT_EQ(hit_seq.kv_state().shared_blocks_num(BlockType::KV), 2u);
  pool.deallocate_without_cache(&hit_seq);
}

// An exact prompt match must leave at least one token for the current forward.
// The matched tail boundary (h2 here) is checkpointed, but reusing it would pop
// back to the previous, uncheckpointed boundary (h1) and lose restorable state,
// so prefix reuse must be 0 instead.
TEST_F(KVCacheManagerTest, ExactPromptCannotReuseUncheckpointedTailBoundary) {
  ScopedValue<int32_t> max_seqs_guard(&FLAGS_max_seqs_per_batch, 4);

  KVCacheManager::Options options;
  options.num_blocks(32).host_num_blocks(0).block_size(4).enable_prefix_cache(
      true);
  options.num_embedding_blocks(FLAGS_max_seqs_per_batch + 2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(64);
  TestKVCacheManager pool(options, /*dp_size=*/1);

  Sequence cached_seq =
      make_sequence(0, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8});
  ASSERT_TRUE(allocate_kv_prefix_for_test(pool, cached_seq));
  cached_seq.kv_state().set_kv_cache_tokens_num(cached_seq.num_tokens());
  pool.publish_prefix(&cached_seq);
  cached_seq.update_linear_state_hashes(options.block_size());
  const XXH3Key tail_hash = cached_seq.linear_state_hashes().back();
  pool.deallocate_without_cache(&cached_seq);

  BlockManager* prefix_cache =
      pool.leaf(/*dp_rank=*/0, /*type=*/BlockType::LINEAR);
  ASSERT_NE(prefix_cache, nullptr);
  EXPECT_GE(insert_linear_state_checkpoint(prefix_cache, tail_hash), 1);

  // Exact 8-token prompt: max_reusable_blocks = floor((8 - 1) / 4) = 1, so the
  // checkpointed boundary at block 2 is out of reach and reuse falls to 0.
  Sequence exact_seq =
      make_sequence(1, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8});
  ASSERT_TRUE(allocate_next_linear_chunk(pool, exact_seq));
  EXPECT_EQ(exact_seq.kv_state().shared_blocks_num(BlockType::KV), 0u);
  pool.deallocate_without_cache(&exact_seq);
}

TEST_F(KVCacheManagerTest, PromptPastCheckpointReusesCheckpointBoundary) {
  ScopedValue<int32_t> max_seqs_guard(&FLAGS_max_seqs_per_batch, 4);

  KVCacheManager::Options options;
  options.num_blocks(32).host_num_blocks(0).block_size(4).enable_prefix_cache(
      true);
  options.num_embedding_blocks(FLAGS_max_seqs_per_batch + 2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(64);
  TestKVCacheManager pool(options, /*dp_size=*/1);

  Sequence cached_seq =
      make_sequence(0, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8});
  ASSERT_TRUE(allocate_kv_prefix_for_test(pool, cached_seq));
  cached_seq.kv_state().set_kv_cache_tokens_num(cached_seq.num_tokens());
  pool.publish_prefix(&cached_seq);
  cached_seq.update_linear_state_hashes(options.block_size());
  const XXH3Key tail_hash = cached_seq.linear_state_hashes().back();
  pool.deallocate_without_cache(&cached_seq);

  BlockManager* prefix_cache =
      pool.leaf(/*dp_rank=*/0, /*type=*/BlockType::LINEAR);
  ASSERT_NE(prefix_cache, nullptr);
  EXPECT_GE(insert_linear_state_checkpoint(prefix_cache, tail_hash), 1);

  Sequence hit_seq =
      make_sequence(1, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8, 9});
  ASSERT_TRUE(allocate_next_linear_chunk(pool, hit_seq));
  EXPECT_EQ(hit_seq.kv_state().shared_blocks_num(BlockType::KV), 2u);
  ASSERT_EQ(hit_seq.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_TRUE(hit_seq.kv_state().blocks(BlockType::LINEAR)[0].is_valid());
  pool.deallocate_without_cache(&hit_seq);
}

TEST_F(KVCacheManagerTest, LinearAllocationEvictsOnlyUnpinnedCheckpoint) {
  TestKVCacheManager pool(
      make_linear_state_pool_options(/*linear_state_num_slots=*/4),
      /*dp_size=*/1);
  BlockManager* leaf = pool.leaf(/*dp_rank=*/0, /*type=*/BlockType::LINEAR);
  ASSERT_NE(leaf, nullptr);
  Sequence sequence = make_sequence(0, {1, 2, 3, 4, 5, 6, 7, 8});
  ASSERT_TRUE(pool.allocate(&sequence, 4));
  Batch batch(&sequence);
  sequence.kv_state().set_kv_cache_tokens_num(4);
  const int32_t source_id = sequence.get_linear_state_slot_id();
  const Block retained_old_read =
      sequence.kv_state().blocks(BlockType::LINEAR)[0];
  const XXH3Key evictable_hash = make_prefix_hash(/*tag=*/2);
  const XXH3Key pinned_hash = make_prefix_hash(/*tag=*/1);
  ASSERT_GE(insert_linear_state_checkpoint(leaf, evictable_hash), 1);
  std::vector<Block> pinned = leaf->allocate(/*num_blocks=*/1);
  ASSERT_EQ(pinned.size(), 1u);
  pinned.front().set_hash_value(pinned_hash.data);
  leaf->cache(pinned);
  ASSERT_TRUE(pool.allocate(&sequence, 8));
  EXPECT_NE(sequence.get_linear_state_slot_id(), source_id);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR)[0].id(), source_id);
  EXPECT_TRUE(test::contains_checkpoint(leaf, pinned_hash));
  EXPECT_FALSE(test::contains_checkpoint(leaf, evictable_hash));
  sequence.update_linear_state_hashes(4);
  EXPECT_TRUE(
      test::contains_checkpoint(leaf, sequence.linear_state_hashes()[0]));
  pool.deallocate_without_cache(&sequence);
}

TEST_F(KVCacheManagerTest, PrefixMountSurvivesOutputAllocationFailureAndRetry) {
  TestKVCacheManager pool(
      make_linear_state_pool_options(/*linear_state_num_slots=*/3),
      /*dp_size=*/1);
  BlockManager* leaf = pool.leaf(/*dp_rank=*/0, /*type=*/BlockType::LINEAR);
  ASSERT_NE(leaf, nullptr);
  Sequence cached = make_sequence(0, {1, 2, 3, 4, 5, 6, 7, 8});
  ASSERT_TRUE(allocate_kv_prefix_for_test(pool, cached));
  cached.kv_state().set_kv_cache_tokens_num(8);
  pool.publish_prefix(&cached);
  cached.update_linear_state_hashes(4);
  const int32_t source_id =
      insert_linear_state_checkpoint(leaf, cached.linear_state_hashes()[1]);
  ASSERT_GE(source_id, 1);
  pool.deallocate_without_cache(&cached);
  std::vector<Block> occupied = leaf->allocate(1);
  ASSERT_EQ(occupied.size(), 1u);
  Sequence consumer = make_sequence(1, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  pool.allocate_shared(&consumer);
  ASSERT_EQ(consumer.kv_cache_tokens_num(), 8u);
  const Slice<Block> restored = consumer.kv_state().blocks(BlockType::LINEAR);
  std::vector<int32_t> restored_ids;
  restored_ids.reserve(restored.size());
  for (const Block& block : restored) {
    restored_ids.emplace_back(block.id());
  }
  const size_t restored_shared =
      consumer.kv_state().shared_blocks_num(BlockType::LINEAR);
  const auto published = consumer.kv_state().num_cached_blocks();
  const size_t used = leaf->num_used_blocks();
  EXPECT_FALSE(pool.allocate(&consumer, 9));
  ASSERT_EQ(consumer.kv_state().num_blocks(BlockType::LINEAR),
            restored_ids.size());
  for (size_t index = 0; index < restored_ids.size(); ++index) {
    EXPECT_EQ(consumer.kv_state().blocks(BlockType::LINEAR)[index].id(),
              restored_ids[index]);
  }
  EXPECT_EQ(consumer.kv_state().shared_blocks_num(BlockType::LINEAR),
            restored_shared);
  EXPECT_EQ(consumer.kv_state().num_cached_blocks(), published);
  EXPECT_EQ(consumer.kv_cache_tokens_num(), 8u);
  EXPECT_EQ(leaf->num_used_blocks(), used);
  EXPECT_EQ(consumer.get_linear_state_slot_id(), source_id);
  pool.allocate_shared(&consumer);
  EXPECT_EQ(consumer.get_linear_state_slot_id(), source_id);
  leaf->deallocate(occupied);
  occupied.clear();
  ASSERT_TRUE(pool.allocate(&consumer, 9));
  ASSERT_EQ(consumer.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(consumer.kv_state().blocks(BlockType::LINEAR)[0].id(), source_id);
  pool.deallocate_without_cache(&consumer);
}

TEST_F(KVCacheManagerTest, PlannedPrefixFollowsBatchSubmissionAndCompletion) {
  KVCacheManager::Options options;
  options.num_blocks(32).block_size(4).enable_prefix_cache(true);
  TestKVCacheManager pool(options, /*dp_size=*/1);
  Sequence producer = make_sequence(0, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  Sequence same_batch = make_sequence(1, {1, 2, 3, 4, 5, 6, 7, 8, 10});
  Sequence outside = make_sequence(2, {1, 2, 3, 4, 5, 6, 7, 8, 11});
  pool.begin_prefix_batch();
  ASSERT_TRUE(pool.allocate(&producer, 9));
  pool.prepare_prefix_consumer(&producer);
  pool.publish_prefix(&producer, 8);
  pool.prepare_prefix_consumer(&same_batch);
  pool.allocate_shared(&same_batch);
  EXPECT_EQ(same_batch.kv_cache_tokens_num(), 8u);
  EXPECT_EQ(same_batch.kv_state().blocks(BlockType::KV).front().id(),
            producer.kv_state().blocks(BlockType::KV).front().id());
  BatchGroup first(/*dp_size=*/1);
  first[0].add(&producer);
  first[0].add(&same_batch);
  pool.bind_prefix_batch(first);
  pool.allocate_shared(&outside);
  EXPECT_EQ(outside.kv_cache_tokens_num(), 0u);
  first[0].process_sample_output(RawForwardOutput(),
                                 BatchOutputAction::RESERVE_PENDING);
  pool.begin_prefix_batch();
  pool.prepare_prefix_consumer(&outside);
  pool.allocate_shared(&outside);
  EXPECT_EQ(outside.kv_cache_tokens_num(), 8u);
  BatchGroup second(/*dp_size=*/1);
  second[0].add(&outside);
  pool.bind_prefix_batch(second);
  Sequence independent = make_sequence(3, {1, 2, 3, 4, 5, 6, 7, 8, 12});
  pool.allocate_shared(&independent);
  EXPECT_EQ(independent.kv_cache_tokens_num(), 0u);
  first[0].process_sample_output(RawForwardOutput(),
                                 BatchOutputAction::COMMIT_PENDING);
  pool.allocate_shared(&independent);
  EXPECT_EQ(independent.kv_cache_tokens_num(), 8u);
}

TEST_F(KVCacheManagerTest, RpcAdmissionCannotInheritTheSchedulerPrefixScope) {
  KVCacheManager::Options options;
  options.num_blocks(32)
      .block_size(4)
      .enable_prefix_cache(true)
      .enable_disagg_pd(true);
  TestKVCacheManager pool(options, /*dp_size=*/1);
  Sequence producer = make_sequence(0, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  pool.begin_prefix_batch();
  pool.prepare_prefix_consumer(&producer);
  ASSERT_TRUE(pool.allocate(&producer, 9));
  pool.publish_prefix(&producer, 8);
  Sequence rpc = make_sequence(1, {1, 2, 3, 4, 5, 6, 7, 8, 10});
  EXPECT_TRUE(std::async(std::launch::async, [&] {
                return pool.reserve_pd_receive(&rpc);
              }).get());
  EXPECT_EQ(rpc.kv_state().shared_blocks_num(BlockType::KV), 0u);
  EXPECT_NE(rpc.kv_state().blocks(BlockType::KV).front().id(),
            producer.kv_state().blocks(BlockType::KV).front().id());
  Sequence sibling = make_sequence(2, {1, 2, 3, 4, 5, 6, 7, 8, 11});
  pool.prepare_prefix_consumer(&sibling);
  pool.allocate_shared(&sibling);
  EXPECT_EQ(sibling.kv_cache_tokens_num(), 8u);
  BatchGroup batch(/*dp_size=*/1);
  batch[0].add(&producer);
  batch[0].add(&sibling);
  pool.bind_prefix_batch(batch);
}

TEST_F(KVCacheManagerTest, UnusedConsumerScopePreservesSubmittedCacheProgress) {
  KVCacheManager::Options options;
  options.num_blocks(32).block_size(4).enable_prefix_cache(true);
  TestKVCacheManager pool(options, /*dp_size=*/1);
  Sequence sequence = make_sequence(0, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  ASSERT_TRUE(pool.allocate(&sequence, 9));
  auto submitted = std::make_shared<PrefixCacheProducer>(
      PrefixCacheProducer::new_domain(), 1);
  submitted->submit();
  sequence.kv_state().set_prefix_producer(submitted);
  sequence.kv_state().set_kv_cache_tokens_num(4);
  const int32_t block_id = sequence.kv_state().blocks(BlockType::KV)[0].id();
  pool.begin_prefix_batch();
  pool.prepare_prefix_consumer(&sequence);
  {
    BatchGroup empty(/*dp_size=*/1);
    pool.bind_prefix_batch(empty);
  }
  pool.begin_prefix_batch();
  pool.prepare_prefix_consumer(&sequence);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 4u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::KV)[0].id(), block_id);
  EXPECT_EQ(sequence.kv_state().prefix_producer(), submitted);
  BatchGroup empty(/*dp_size=*/1);
  pool.bind_prefix_batch(empty);
  submitted->complete();
}

TEST_F(KVCacheManagerTest, RetryRestampsAnAbandonedPlannedRange) {
  KVCacheManager::Options options;
  options.num_blocks(32).block_size(4).enable_prefix_cache(true);
  TestKVCacheManager pool(options, /*dp_size=*/1);
  Sequence producer = make_sequence(0, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  pool.begin_prefix_batch();
  ASSERT_TRUE(pool.allocate(&producer, 9));
  pool.prepare_prefix_consumer(&producer);
  pool.publish_prefix(&producer, 8);
  {
    BatchGroup abandoned(/*dp_size=*/1);
    abandoned[0].add(&producer);
    pool.bind_prefix_batch(abandoned);
  }
  EXPECT_EQ(producer.kv_cache_tokens_num(), 0u);
  EXPECT_EQ(producer.kv_state().num_cached_blocks(BlockType::KV), 2u);
  pool.begin_prefix_batch();
  pool.prepare_prefix_consumer(&producer);
  pool.publish_prefix(&producer, 8);
  Sequence same_batch = make_sequence(1, {1, 2, 3, 4, 5, 6, 7, 8, 10});
  pool.prepare_prefix_consumer(&same_batch);
  pool.allocate_shared(&same_batch);
  EXPECT_EQ(same_batch.kv_cache_tokens_num(), 8u);
  BatchGroup retried(/*dp_size=*/1);
  retried[0].add(&producer);
  retried[0].add(&same_batch);
  pool.bind_prefix_batch(retried);
  retried[0].process_sample_output(RawForwardOutput(),
                                   BatchOutputAction::IMMEDIATE);
  Sequence independent = make_sequence(2, {1, 2, 3, 4, 5, 6, 7, 8, 11});
  pool.allocate_shared(&independent);
  EXPECT_EQ(independent.kv_cache_tokens_num(), 8u);
}

TEST_F(KVCacheManagerTest,
       DroppedBatchWithdrawsPlannedPrefixAfterCancellation) {
  KVCacheManager::Options options;
  options.num_blocks(32).block_size(4).enable_prefix_cache(true);
  TestKVCacheManager pool(options, /*dp_size=*/1);
  Sequence producer = make_sequence(0, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  pool.begin_prefix_batch();
  ASSERT_TRUE(pool.allocate(&producer, 9));
  pool.prepare_prefix_consumer(&producer);
  pool.publish_prefix(&producer, 8);
  Sequence mounted = make_sequence(3, {1, 2, 3, 4, 5, 6, 7, 8, 12});
  pool.prepare_prefix_consumer(&mounted);
  pool.allocate_shared(&mounted);
  ASSERT_EQ(mounted.kv_cache_tokens_num(), 8u);
  {
    BatchGroup abandoned(/*dp_size=*/1);
    abandoned[0].add(&producer);
    abandoned[0].add(&mounted);
    pool.bind_prefix_batch(abandoned);
    pool.deallocate(&producer);
  }
  Sequence recomputed = make_sequence(1, {1, 2, 3, 4, 5, 6, 7, 8, 10});
  pool.begin_prefix_batch();
  pool.prepare_prefix_consumer(&mounted);
  EXPECT_EQ(mounted.kv_cache_tokens_num(), 0u);
  EXPECT_FALSE(mounted.kv_state().has_any_blocks());
  pool.allocate_shared(&mounted);
  EXPECT_EQ(mounted.kv_cache_tokens_num(), 0u);
  pool.allocate_shared(&recomputed);
  EXPECT_EQ(recomputed.kv_cache_tokens_num(), 0u);
  ASSERT_TRUE(pool.allocate(&recomputed, 9));
  pool.prepare_prefix_consumer(&recomputed);
  pool.publish_prefix(&recomputed, 8);
  BatchGroup completed(/*dp_size=*/1);
  completed[0].add(&recomputed);
  pool.bind_prefix_batch(completed);
  completed[0].process_sample_output(RawForwardOutput(),
                                     BatchOutputAction::IMMEDIATE);
  Sequence reader = make_sequence(2, {1, 2, 3, 4, 5, 6, 7, 8, 11});
  pool.allocate_shared(&reader);
  EXPECT_EQ(reader.kv_cache_tokens_num(), 8u);
  EXPECT_EQ(reader.kv_state().blocks(BlockType::KV).front().id(),
            recomputed.kv_state().blocks(BlockType::KV).front().id());
}

TEST_F(KVCacheManagerTest, PrefixUsesOnlyExactLinearStateCheckpoint) {
  constexpr int32_t kCanonicalBlockSize = 256;
  constexpr int32_t kChunkStride = 128;
  ScopedValue<int32_t> max_seqs_guard(&FLAGS_max_seqs_per_batch, 4);

  const auto check_prefix = [this, kCanonicalBlockSize, kChunkStride](
                                std::initializer_list<size_t> checkpoints,
                                size_t expected_tokens) {
    KVCacheManager::Options options;
    options.num_blocks(8)
        .host_num_blocks(0)
        .block_size(kCanonicalBlockSize)
        .enable_prefix_cache(true);
    options.num_embedding_blocks(FLAGS_max_seqs_per_batch + 2)
        .enable_linear_state(true)
        .linear_state_chunk_stride(kChunkStride)
        .linear_state_num_slots(16);
    TestKVCacheManager pool(options, /*dp_size=*/1);

    const std::vector<int32_t> prompt_tokens(513, 1);
    Sequence cached_seq = make_sequence(0, prompt_tokens);
    ASSERT_TRUE(allocate_kv_prefix_for_test(pool, cached_seq));
    cached_seq.kv_state().set_kv_cache_tokens_num(cached_seq.num_tokens());
    pool.publish_prefix(&cached_seq);

    BlockManager* prefix_cache =
        pool.leaf(/*dp_rank=*/0, /*type=*/BlockType::LINEAR);
    ASSERT_NE(prefix_cache, nullptr);
    cached_seq.update_linear_state_hashes(kChunkStride);
    const Slice<XXH3Key> hashes = cached_seq.linear_state_hashes();
    int32_t expected_slot = -1;
    for (size_t checkpoint : checkpoints) {
      const int32_t slot = insert_linear_state_checkpoint(
          prefix_cache, hashes[checkpoint / kChunkStride - 1]);
      ASSERT_GE(slot, 1);
      if (checkpoint == expected_tokens) {
        expected_slot = slot;
      }
    }
    pool.deallocate_without_cache(&cached_seq);

    Sequence hit_seq = make_sequence(1, prompt_tokens);
    ASSERT_TRUE(allocate_next_linear_chunk(pool, hit_seq));
    EXPECT_EQ(hit_seq.kv_state().kv_cache_tokens_num(), expected_tokens);
    EXPECT_EQ(hit_seq.kv_state().shared_blocks_num(BlockType::KV),
              expected_tokens / kCanonicalBlockSize);
    if (expected_tokens == 0) {
      EXPECT_EQ(hit_seq.kv_state().num_blocks(BlockType::LINEAR), 1u);
    } else {
      const Slice<Block> blocks = hit_seq.kv_state().blocks(BlockType::LINEAR);
      ASSERT_EQ(blocks.size(), 2u);
      EXPECT_EQ(blocks.front().id(), expected_slot);
    }
    pool.deallocate_without_cache(&hit_seq);
  };

  check_prefix({384}, 0);
  check_prefix({256, 384}, 256);
  check_prefix({512}, 512);
}

TEST_F(KVCacheManagerTest, SparseLinearStateCheckpointCannotExceedKVMatch) {
  ScopedValue<int32_t> max_seqs_guard(&FLAGS_max_seqs_per_batch, 4);

  KVCacheManager::Options options;
  options.num_blocks(48).host_num_blocks(0).block_size(4).enable_prefix_cache(
      true);
  options.num_embedding_blocks(FLAGS_max_seqs_per_batch + 2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(64);
  TestKVCacheManager pool(options, /*dp_size=*/1);

  Sequence short_cached_seq =
      make_sequence(0, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8});
  ASSERT_TRUE(allocate_kv_prefix_for_test(pool, short_cached_seq));
  short_cached_seq.kv_state().set_kv_cache_tokens_num(
      short_cached_seq.num_tokens());
  pool.publish_prefix(&short_cached_seq);
  pool.deallocate_without_cache(&short_cached_seq);

  Sequence long_cached_seq =
      make_sequence(1,
                    /*prompt_tokens=*/{
                        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
  ASSERT_TRUE(allocate_kv_prefix_for_test(pool, long_cached_seq));
  long_cached_seq.update_linear_state_hashes(options.block_size());
  const XXH3Key kv_boundary_hash = long_cached_seq.linear_state_hashes()[1];
  const XXH3Key long_checkpoint_hash =
      long_cached_seq.linear_state_hashes().back();
  pool.deallocate_without_cache(&long_cached_seq);

  BlockManager* prefix_cache =
      pool.leaf(/*dp_rank=*/0, /*type=*/BlockType::LINEAR);
  ASSERT_NE(prefix_cache, nullptr);
  EXPECT_GE(insert_linear_state_checkpoint(prefix_cache, kv_boundary_hash), 1);
  EXPECT_GE(insert_linear_state_checkpoint(prefix_cache, long_checkpoint_hash),
            1);

  Sequence hit_seq =
      make_sequence(2, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7, 8, 17});
  ASSERT_TRUE(allocate_next_linear_chunk(pool, hit_seq));
  EXPECT_EQ(hit_seq.kv_state().shared_blocks_num(BlockType::KV), 2u);
  pool.deallocate_without_cache(&hit_seq);
}

TEST_F(KVCacheManagerTest, ExactPromptStopsAtEarlierCheckpoint) {
  ScopedValue<int32_t> max_seqs_guard(&FLAGS_max_seqs_per_batch, 4);

  KVCacheManager::Options options;
  options.num_blocks(32).host_num_blocks(0).block_size(4).enable_prefix_cache(
      true);
  options.num_embedding_blocks(FLAGS_max_seqs_per_batch + 2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(4)
      .linear_state_num_slots(64);
  TestKVCacheManager pool(options, /*dp_size=*/1);

  Sequence cached_seq =
      make_sequence(0,
                    /*prompt_tokens=*/{
                        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
  ASSERT_TRUE(allocate_kv_prefix_for_test(pool, cached_seq));
  cached_seq.kv_state().set_kv_cache_tokens_num(cached_seq.num_tokens());
  pool.publish_prefix(&cached_seq);
  cached_seq.update_linear_state_hashes(options.block_size());
  const XXH3Key inner_hash = cached_seq.linear_state_hashes()[1];
  const XXH3Key tail_hash = cached_seq.linear_state_hashes().back();
  pool.deallocate_without_cache(&cached_seq);

  BlockManager* prefix_cache =
      pool.leaf(/*dp_rank=*/0, /*type=*/BlockType::LINEAR);
  ASSERT_NE(prefix_cache, nullptr);
  EXPECT_GE(insert_linear_state_checkpoint(prefix_cache, inner_hash), 1);
  EXPECT_GE(insert_linear_state_checkpoint(prefix_cache, tail_hash), 1);

  // Exact 16-token prompt: max_reusable_blocks = floor((16 - 1) / 4) = 3, so
  // the tail checkpoint at block 4 is out of reach; reuse stops at the inner
  // checkpoint (block 2).
  Sequence exact_seq =
      make_sequence(1,
                    /*prompt_tokens=*/{
                        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
  ASSERT_TRUE(allocate_next_linear_chunk(pool, exact_seq));
  EXPECT_EQ(exact_seq.kv_state().shared_blocks_num(BlockType::KV), 2u);
  pool.deallocate_without_cache(&exact_seq);
}

TEST_F(KVCacheManagerTest, SequenceUpdateBlockHashes) {
  constexpr uint32_t block_size = 4;
  const uint32_t n_blocks = 5;
  std::vector<int32_t> prompt;
  prompt.reserve(n_blocks * block_size);
  for (uint32_t i = 0; i < n_blocks * block_size; ++i) {
    prompt.push_back(static_cast<int32_t>(i * 7 + 1));
  }

  Sequence seq = make_sequence(/*index=*/0, /*prompt_tokens=*/prompt);
  constexpr size_t block_bytes = block_size * sizeof(int32_t);
  const uint64_t seed = KVCacheConfig::get_instance().xxh3_128bits_seed();
  std::vector<XXH3Key> expected{hash_bytes(prompt.data(), block_bytes, seed)};
  std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN + block_bytes> input;
  for (size_t block = 1; block < n_blocks; ++block) {
    std::memcpy(
        input.data(), expected.back().data, XXH3_128BITS_HASH_VALUE_LEN);
    std::memcpy(input.data() + XXH3_128BITS_HASH_VALUE_LEN,
                prompt.data() + block * block_size,
                block_bytes);
    expected.emplace_back(hash_bytes(input.data(), input.size(), seed));
  }

  EXPECT_TRUE(seq.block_hashes(block_size) == expected);
  EXPECT_EQ(seq.block_hashes(/*block_size=*/2 * block_size).size(),
            n_blocks / 2);
  EXPECT_TRUE(seq.block_hashes(block_size) == expected);
}

// In-batch prefix cache publishes only the full blocks covered by the given
// token budget. When the budget is overestimated, publish_prefix() clamps to
// the sequence's own tokens and registers just the complete blocks.
TEST_F(KVCacheManagerTest,
       CachePrefixClampsToSequenceTokensWhenBudgetIsOverestimated) {
  ScopedValue<int32_t> max_seqs_guard(
      &SchedulerConfig::get_instance().max_seqs_per_batch(), 2);

  KVCacheManager::Options options;
  options.num_blocks(16).host_num_blocks(0).block_size(4).enable_prefix_cache(
      true);
  KVCacheManager pool(options, /*dp_size=*/1);

  Sequence seq = make_sequence(0, /*prompt_tokens=*/{1, 2, 3, 4, 5, 6, 7});
  ASSERT_TRUE(pool.allocate(&seq));
  pool.publish_prefix(&seq, /*num_tokens=*/8);
  EXPECT_EQ(pool.num_blocks_in_prefix_cache()[0], 0u);
  pool.begin_prefix_batch();
  pool.prepare_prefix_consumer(&seq);

  // num_tokens (8) is larger than the 7 real tokens. Publication clamps to the
  // sequence tokens, so only the single full block (tokens [0, 4)) is cached.
  EXPECT_NO_FATAL_FAILURE(pool.publish_prefix(&seq, /*num_tokens=*/8));
  EXPECT_EQ(pool.num_blocks_in_prefix_cache()[0], 1u);
  BatchGroup batch(/*dp_size=*/1);
  batch[0].add(&seq);
  pool.bind_prefix_batch(batch);
}

}  // namespace xllm

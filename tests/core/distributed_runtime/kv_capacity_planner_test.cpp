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

#include "core/distributed_runtime/kv_capacity_planner.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/model/model_args.h"
#include "core/runtime/options.h"

namespace xllm {
namespace {

constexpr int64_t kPageSize = 2 * 1024 * 1024;

class KVCapacityPlannerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    config_.enable_vmm_kvcache(true)
        .vmm_elastic(true)
        .enable_shared_kv_cache(false)
        .phy_page_granularity_size(kPageSize);
    LoadConfig::get_instance().enable_vmm_weights(false);
    options_.model_id("target").devices(
        {torch::Device(torch::kPrivateUse1, 0)});
    args_.n_layers(2).head_dim(128).n_heads(4).n_kv_heads(4);
    estimate_.block_size = 128;
    estimate_.cache_size_in_bytes = 64 * kPageSize;
    estimate_.max_seqs_per_batch = 2;
    estimate_.max_tokens_per_batch = 256;
  }

  void TearDown() override {
    config_ = saved_config_;
    LoadConfig::get_instance().enable_vmm_weights(saved_weights_);
  }

  void configure_packed_mla() {
    args_.model_type("glm_moe_dsa")
        .enable_mla(true)
        .head_dim(192)
        .kv_lora_rank(512)
        .qk_rope_head_dim(64)
        .index_n_heads(1)
        .index_head_dim(128)
        .index_topk(2048)
        .index_topk_pattern("FS");
    estimate_.kv_cache_dtype = "int8";
    estimate_.indexer_cache_dtype = "int8";
    options_.model_impl("python");
  }

  KVCacheCapacity capacity() const {
    return KVCacheEstimator(args_).estimate(estimate_);
  }

  void expect_rejection(KVCacheCapacity target,
                        const char* reason,
                        const KVCacheCapacity* draft = nullptr) {
    // Reaching the pool exits successfully, which fails the death assertion.
    EXPECT_DEATH(KVCapacityPlanner::prepare_virtual_memory(
                     options_,
                     target,
                     draft,
                     [](int64_t) -> size_t { std::_Exit(EXIT_SUCCESS); }),
                 reason);
  }

  KVCacheConfig& config_ = KVCacheConfig::get_instance();
  runtime::Options options_;
  ModelArgs args_;
  KVCacheEstimateOptions estimate_;

 private:
  KVCacheConfig saved_config_ = config_;
  bool saved_weights_ = LoadConfig::get_instance().enable_vmm_weights();
};

TEST_F(KVCapacityPlannerTest, PhysicalCacheSkipsVirtualPoolAndRestrictions) {
  config_.enable_vmm_kvcache(false);
  options_.layerwise_split_size(2);
  KVCacheCapacity target = capacity();
  const int64_t blocks = target.n_blocks();
  const auto layout = KVCapacityPlanner::prepare_virtual_memory(
      options_, target, nullptr, [](int64_t) -> size_t {
        ADD_FAILURE() << "Unexpected virtual pool initialization";
        return 0;
      });
  EXPECT_FALSE(layout);
  EXPECT_EQ(target.n_blocks(), blocks);
}

TEST_F(KVCapacityPlannerTest, RejectsUnsupportedDeviceBeforePool) {
  options_.devices({torch::Device(torch::kCPU)});
  expect_rejection(capacity(), "requires NPU devices");
}

#if defined(USE_NPU)
TEST_F(KVCapacityPlannerTest,
       ChargesPackedMlaOncePerOwnerAcrossPageBoundaries) {
  configure_packed_mla();
  auto target = capacity();
  const auto layout = KVCapacityPlanner::prepare_virtual_memory(
      options_, target, nullptr, [](int64_t reserved) -> size_t {
        EXPECT_EQ(reserved, 0);
        return 6;
      });
  ASSERT_TRUE(layout);
  // 24 blocks of 128 packed 656-byte rows fit each 2 MiB KEY page.
  // The shared layer has no index or scale and VALUE aliases KEY.
  EXPECT_EQ(layout->block_capacity(3, kPageSize), 0u);
  EXPECT_EQ(layout->block_capacity(4, kPageSize), 24u);
  EXPECT_EQ(layout->block_capacity(5, kPageSize), 24u);
  EXPECT_EQ(target.n_blocks(), 49);
  EXPECT_EQ(layout->partition_pages(0, 23, kPageSize), 4u);
  EXPECT_EQ(layout->partition_pages(0, 24, kPageSize), 6u);
  // The 129th block starts a new INT8 index page. FP16 scales still fit.
  EXPECT_EQ(layout->partition_pages(0, 127, kPageSize), 14u);
  EXPECT_EQ(layout->partition_pages(0, 128, kPageSize), 15u);
  estimate_.indexer_cache_dtype = "auto";
  const VmmKVLayout bf16(capacity());
  EXPECT_EQ(bf16.partition_pages(0, 23, kPageSize), 3u);
  EXPECT_EQ(bf16.partition_pages(0, 64, kPageSize), 8u);
}

TEST_F(KVCapacityPlannerTest, PackedMlaDraftSharesIdsButOwnsItsPages) {
  configure_packed_mla();
  auto target = capacity();
  args_.model_type("glm_moe_dsa_mtp").n_layers(1).index_topk_pattern("F");
  estimate_.cache_namespace = CacheNamespace::SPEC_DRAFT;
  const auto draft = capacity();
  options_.speculative_algorithm("mtp");
  const auto layout = KVCapacityPlanner::prepare_virtual_memory(
      options_, target, &draft, [](int64_t) -> size_t { return 7; });
  ASSERT_TRUE(layout);
  EXPECT_EQ(target.n_blocks(), 24);
  EXPECT_EQ(layout->partition_pages(0, 23, kPageSize), 7u);
  EXPECT_EQ(layout->partition_pages(0, 24, kPageSize), 10u);
}

TEST_F(KVCapacityPlannerTest, RejectsUnsupportedPackedMlaExecutionBeforePool) {
  configure_packed_mla();
  const auto target = capacity();
  options_.model_impl("cpp");
  expect_rejection(target, "Python NPU executor");
  options_.model_impl("py").enable_disagg_pd(true);
  expect_rejection(target, "device-only");
  options_.enable_disagg_pd(false).host_blocks_factor(2.0);
  expect_rejection(target, "device-only");
  options_.host_blocks_factor(0.0).enable_kvcache_store(true);
  expect_rejection(target, "device-only");
  options_.enable_kvcache_store(false).cp_size(2);
  expect_rejection(target, "without CP");
  options_.cp_size(1);
  estimate_.kv_split_size = 2;
  expect_rejection(capacity(), "sharded indexer");
  estimate_.kv_split_size = 1;
  estimate_.dtype = torch::kFloat16;
  expect_rejection(capacity(), "BF16 RoPE");
  estimate_.dtype = torch::kBFloat16;
  args_.indexer_enabled_layers({true, false});
  expect_rejection(capacity(), "sparse attention");
  args_.model_type("deepseek_v32");
  expect_rejection(capacity(), "quantized KV cache");
  estimate_.kv_cache_dtype = "auto";
  expect_rejection(capacity(), "quantized indexer cache");
}

TEST_F(KVCapacityPlannerTest, RejectsKPoolAndGroupedDraftBeforePool) {
  const auto target = capacity();
  args_.model_type("glm5_next")
      .index_n_heads(1)
      .index_head_dim(16)
      .index_kpool(4)
      .index_kpool_compress(true);
  const auto draft = capacity();
  expect_rejection(target, "KPool", &draft);

  ModelArgs grouped;
  grouped.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios({1, 4, 128});
  const auto grouped_draft = KVCacheEstimator(grouped).estimate(estimate_);
  expect_rejection(target, "grouped draft", &grouped_draft);
}

TEST_F(KVCapacityPlannerTest, BudgetsDeepSeekV4ProWindowAndHistoryPages) {
  std::vector<int32_t> ratios(61, 128);
  for (size_t layer = 2; layer < ratios.size(); layer += 2) {
    ratios[layer] = 4;
  }
  args_.model_type("deepseek_v4")
      .n_layers(61)
      .head_dim(512)
      .index_head_dim(128)
      .sliding_window(128)
      .compress_ratios(std::move(ratios));
  estimate_.cache_size_in_bytes = 1024 * kPageSize;
  auto target = capacity();
  ASSERT_EQ(target.swa_count(), 8);
  // Eight window rows fit one BF16 page per layer. Only the C4 KV and
  // score accumulators need a second page each at their doubled width.
  constexpr size_t kWindowPages = 61 + 30 * 6 + 31 * 2;
  // 96 C4 blocks need 6 KEY, 1 INDEX and 1 scale page on each of
  // 30 layers. Three C128 blocks need 1 KEY page on each of 31 layers.
  constexpr size_t kPages = kWindowPages + 30 * 8 + 31;
  LoadConfig::get_instance().enable_vmm_weights(true);
  const auto layout = KVCapacityPlanner::prepare_virtual_memory(
      options_, target, nullptr, [&](int64_t reserved) -> size_t {
        EXPECT_EQ(reserved, 0);
        return kPages;
      });
  ASSERT_TRUE(layout);
  EXPECT_EQ(target.swa_count(), 8);
  EXPECT_EQ(target.c4_count(), 96);
  EXPECT_EQ(target.c128_count(), 3);
  EXPECT_EQ(target.n_blocks(), 384);
  EXPECT_EQ(target.cache_size_in_bytes(), kPages * kPageSize);
  EXPECT_EQ(layout->block_capacity(kPages - 1, kPageSize), 256u);
}

TEST_F(KVCapacityPlannerTest, BudgetsDeepSeekV41SourceLayersOnly) {
  args_.model_type("deepseek_v41")
      .n_layers(6)
      .head_dim(512)
      .index_head_dim(128)
      .sliding_window(128)
      .compress_ratios({0, 2, 2, 1, 1, 1})
      .kv_source_layer_ids({1, 3})
      .index_source_layer_ids({1, 3, 4})
      .enable_swa_bounded_replay(true);
  options_.enable_prefix_cache(true);
  estimate_.enable_prefix_cache = true;
  estimate_.indexer_cache_dtype = "int8";
  auto target = capacity();
  // The two SWA tables split six window layers. Only the C2 owner has
  // two accumulator pages, both addressed by the encoder table.
  constexpr size_t kWindowPages = 6 + 2;
  // Three KEY pages cover 32 C1 and 16 C2 blocks. Each source also
  // pays for its own INT8 index and FP16 scale, including padding.
  const auto layout = KVCapacityPlanner::prepare_virtual_memory(
      options_, target, nullptr, [&](int64_t reserved) -> size_t {
        EXPECT_EQ(reserved, 0);
        return kWindowPages + 7;
      });
  ASSERT_TRUE(layout);
  EXPECT_EQ(target.n_blocks(), 32);
  EXPECT_EQ(target.c1_count(), 32);
  EXPECT_EQ(target.c2_count(), 16);
  EXPECT_EQ(target.c4_count(), 0);
  EXPECT_EQ(target.c128_count(), 0);
  EXPECT_EQ(target.cache_size_in_bytes(), (kWindowPages + 7) * kPageSize);
  EXPECT_EQ(layout->block_capacity(kWindowPages + 6, kPageSize), 16u);
}

TEST_F(KVCapacityPlannerTest, PlansV41SourceTransfersAcrossTwoNpus) {
  args_.model_type("deepseek_v41")
      .n_layers(4)
      .head_dim(512)
      .index_head_dim(128)
      .sliding_window(128)
      .compress_ratios({2, 2, 1, 1})
      .kv_source_layer_ids({0, 2})
      .index_source_layer_ids({0, 2})
      .enable_swa_bounded_replay(false);
  estimate_.world_size = 2;
  options_.model_impl("python").devices(
      {torch::Device(torch::kPrivateUse1, 0),
       torch::Device(torch::kPrivateUse1, 1)});
  expect_rejection(capacity(), "one NPU");

  options_.enable_disagg_pd(true);
  for (const bool elastic : {false, true}) {
    SCOPED_TRACE(elastic);
    config_.vmm_elastic(elastic);
    auto target = capacity();
    const auto layout = KVCapacityPlanner::prepare_virtual_memory(
        options_, target, nullptr, [](int64_t reserved) -> size_t {
          EXPECT_EQ(reserved, 0);
          return 16;
        });
    ASSERT_TRUE(layout);
    EXPECT_TRUE(layout->uses_block_mapping());
    EXPECT_GT(target.swa_count(), 0);
    EXPECT_GT(target.c2_count(), 0);
    EXPECT_EQ(target.c1_count(), target.n_blocks());
    EXPECT_EQ(target.c2_count() * 2, target.n_blocks());
    EXPECT_EQ(target.cache_size_in_bytes(), 16 * kPageSize);
  }
}

TEST_F(KVCapacityPlannerTest, SupportsSingleSourceHistoryWithoutPrefix) {
  args_.model_type("deepseek_v41")
      .n_layers(2)
      .head_dim(512)
      .index_head_dim(128)
      .sliding_window(128)
      .kv_source_layer_ids({0});
  options_.enable_prefix_cache(false);
  // A C1 source has no compressed checkpoint. A C2-only source still
  // uses the second count in the worker shape, even at table slot one.
  for (const int32_t ratio : {1, 2}) {
    SCOPED_TRACE(ratio);
    args_.compress_ratios({ratio, 1});
    auto target = capacity();
    const size_t window_pages = ratio == 1 ? 2 : 4;
    const auto layout = KVCapacityPlanner::prepare_virtual_memory(
        options_, target, nullptr, [window_pages](int64_t) -> size_t {
          return window_pages + 3;
        });
    ASSERT_TRUE(layout);
    const int64_t blocks = target.enable_indexer_cache_quant() ? 16 : 32;
    EXPECT_EQ(target.n_blocks(), blocks * ratio);
    EXPECT_EQ(target.c1_count(), ratio == 1 ? blocks : 0);
    EXPECT_EQ(target.c2_count(), ratio == 2 ? blocks : 0);
  }
}

TEST_F(KVCapacityPlannerTest, RejectsUnsupportedCompressedHistoryBeforePool) {
  args_.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(512)
      .index_head_dim(128)
      .sliding_window(128)
      .compress_ratios({1, 4, 128});
  const auto target = capacity();
  expect_rejection(target, "speculative", &target);
  options_.devices({torch::Device(torch::kPrivateUse1, 0),
                    torch::Device(torch::kPrivateUse1, 1)});
  expect_rejection(target, "one NPU");
  options_.devices({torch::Device(torch::kPrivateUse1, 0)});
  options_.enable_disagg_pd(true);
  expect_rejection(target, "local device-only");
  options_.enable_disagg_pd(false).host_blocks_factor(2.0);
  expect_rejection(target, "local device-only");
  options_.host_blocks_factor(0.0);
  options_.enable_prefix_cache(true);
  args_.compress_ratios({1, 4, 4});
  expect_rejection(capacity(), "requires both C4 and C128");
  args_.model_type("deepseek_v41").compress_ratios({0, 1, 2});
  // A reuse layer with the other ratio does not provide a source checkpoint.
  for (const int32_t source : {1, 2}) {
    args_.kv_source_layer_ids({source});
    expect_rejection(capacity(), "requires both C1 and C2 sources");
  }
}

TEST_F(KVCapacityPlannerTest, RejectsUnsupportedStorageFormatsBeforePool) {
  estimate_.kv_cache_dtype = "fp8_e4m3";
  expect_rejection(capacity(), "FP8");
  estimate_.kv_cache_dtype = "auto";
  estimate_.use_npu_nz_layout = true;
  args_.model_type("deepseek_v3")
      .enable_mla(true)
      .kv_lora_rank(512)
      .qk_rope_head_dim(64);
  expect_rejection(capacity(), "NPU NZ");
}

TEST_F(KVCapacityPlannerTest, RejectsInvalidIndexerBlocksBeforePool) {
  config_.vmm_elastic(false);
  options_.enable_disagg_pd(true);
  args_.index_n_heads(1).index_head_dim(0);
  expect_rejection(capacity(), "positive size for index");
  args_.index_head_dim(64);
  estimate_.kv_split_size = 2;
  expect_rejection(capacity(), "sharded indexer");
}

TEST_F(KVCapacityPlannerTest, RejectsIncompatiblePlacementBeforePool) {
  const auto target = capacity();
  options_.layerwise_split_size(2);
  expect_rejection(target, "layerwise split");
  options_.layerwise_split_size(1);
  config_.enable_shared_kv_cache(true);
  expect_rejection(target, "static shared");
}

TEST_F(KVCapacityPlannerTest, ChecksPageAlignmentAfterCombiningDraft) {
  args_.n_kv_heads(3);
  auto target = capacity();
  expect_rejection(target, "common block size");
  args_.n_layers(1).n_kv_heads(1);
  const auto draft = capacity();
  int32_t calls = 0;
  const auto layout = KVCapacityPlanner::prepare_virtual_memory(
      options_, target, &draft, [&](int64_t reserved) -> size_t {
        ++calls;
        EXPECT_EQ(reserved, 0);
        return 27;
      });
  ASSERT_TRUE(layout);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(layout->physical_pages(kPageSize), 14u);
  EXPECT_EQ(target.n_blocks(), 64);
  EXPECT_EQ(target.cache_size_in_bytes(), 27 * kPageSize);
}

TEST_F(KVCapacityPlannerTest, ChargesHybridStateInsideThePageBudget) {
  args_.model_type("qwen3_5_text")
      .full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3);
  auto target = capacity();
  const int64_t state = target.linear_cache_size_in_bytes();
  ASSERT_GT(state, 0);
  LoadConfig::get_instance().enable_vmm_weights(true);
  expect_rejection(target, "without virtual weights", &target);
  options_.host_blocks_factor(2.0);
  expect_rejection(target, "device-only main cache");
  options_.host_blocks_factor(0.0).enable_kvcache_store(true);
  expect_rejection(target, "device-only main cache");
  options_.enable_kvcache_store(false);
  config_.vmm_elastic(false);
  options_.enable_disagg_pd(true);
  expect_rejection(target, "only K/V/INDEX");
  options_.enable_disagg_pd(false);
  const auto layout = KVCapacityPlanner::prepare_virtual_memory(
      options_, target, nullptr, [](int64_t reserved) -> size_t {
        EXPECT_EQ(reserved, 0);
        return 16;
      });
  ASSERT_TRUE(layout);
  EXPECT_EQ(target.cache_size_in_bytes(), 16 * kPageSize);
  // One Conv and one SSM page leave seven K/V pairs of 16 blocks.
  EXPECT_EQ(target.n_blocks(), 112);
  EXPECT_EQ(layout->block_capacity(3, kPageSize), 0u);
  EXPECT_EQ(layout->block_capacity(4, kPageSize), 16u);
}

TEST_F(KVCapacityPlannerTest, SharesSlotIdsAcrossTargetAndDraftState) {
  args_.model_type("qwen3_5_text")
      .n_layers(4)
      .full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3)
      .mamba_ssm_dtype("float32");
  estimate_.num_speculative_tokens = 2;
  auto target = capacity();
  args_.n_layers(2);
  estimate_.num_speculative_tokens = 0;
  estimate_.cache_namespace = CacheNamespace::SPEC_DRAFT;
  const auto draft = capacity();

  const auto layout = KVCapacityPlanner::prepare_virtual_memory(
      options_, target, &draft, [](int64_t reserved) -> size_t {
        EXPECT_EQ(reserved, 0);
        return 12;
      });
  ASSERT_TRUE(layout);
  EXPECT_EQ(layout->partition_pages(0, 15, kPageSize), 6u);
  EXPECT_EQ(layout->partition_pages(1, 1, kPageSize), 6u);
  // With 512-byte pages two slots span three SSM pages per target
  // layer (three snapshots each) and one SSM page for the draft.
  EXPECT_EQ(layout->partition_pages(1, 1, 512), 10u);
  EXPECT_EQ(target.n_blocks(), 16);
  EXPECT_EQ(target.cache_size_in_bytes(), 12 * kPageSize);
}

TEST_F(KVCapacityPlannerTest, RequiresMainCacheForTransfer) {
  auto target = capacity();
  options_.instance_role(InstanceRole::PREFILL);
  expect_rejection(target, "main cache namespace", &target);
  const auto layout = KVCapacityPlanner::prepare_virtual_memory(
      options_, target, nullptr, [](int64_t) -> size_t { return 16; });
  ASSERT_TRUE(layout);
  EXPECT_EQ(target.n_blocks(), 64);
}

TEST_F(KVCapacityPlannerTest, OnlyFixedPDRequiresEachTensorToDivideThePage) {
  args_.enable_mla(true).kv_lora_rank(384).qk_rope_head_dim(64);
  auto target = capacity();
  config_.vmm_elastic(false);
  options_.enable_disagg_pd(true);
  expect_rejection(target, "tensor blocks must divide");
  config_.vmm_elastic(true);
  const auto layout = KVCapacityPlanner::prepare_virtual_memory(
      options_, target, nullptr, [](int64_t) -> size_t { return 14; });
  ASSERT_TRUE(layout);
  EXPECT_EQ(target.n_blocks(), 128);
}
#endif

}  // namespace
}  // namespace xllm

/* Copyright 2025-2026 The xLLM Authors.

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

#include "core/kv_cache/layout/kv_cache_estimation.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/distributed_runtime/runtime_options_creator.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/kv_cache/layout/cache_partition_builder.h"
#include "core/kv_cache/layout/cache_table_layout.h"
#include "core/kv_cache/layout/deepseek_v4_cache_policy.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/layout/static_kv_layout.h"
#include "core/kv_cache/storage/kv_cache_create_options.h"
#include "core/kv_cache/storage/kv_tensor_allocator.h"
#include "core/platform/platform.h"
#include "core/util/scope_guard.h"
#include "framework/model/model_args.h"
#include "runtime/options.h"
#include "tests/core/kv_cache/dcp_indexer_test_fixture.h"

namespace xllm {
namespace {

#if defined(USE_NPU)
constexpr int64_t kInt8IndexScaleBytes = 2;
#else
constexpr int64_t kInt8IndexScaleBytes = 4;
#endif

class DcpIndexerEstimationTest : public test::DcpIndexerConfigTest {};

class VirtualMemoryPrefixEstimationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    KVCacheConfig::get_instance().enable_vmm_kvcache(true);
  }

  void TearDown() override { KVCacheConfig::get_instance() = saved_config_; }

 private:
  KVCacheConfig saved_config_ = KVCacheConfig::get_instance();
};

class SharedStaticRuntimeEstimationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    KVCacheConfig::get_instance().enable_shared_kv_cache(true);
  }

  void TearDown() override { KVCacheConfig::get_instance() = saved_config_; }

 private:
  KVCacheConfig saved_config_ = KVCacheConfig::get_instance();
};

ModelArgs make_standard_args() {
  ModelArgs model_args;
  model_args.n_layers(4).head_dim(16).n_heads(4).n_kv_heads(4);
  return model_args;
}

KVCacheEstimateOptions make_estimate_options() {
  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat16;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 1024 * 1024;
  options.block_size = 16;
  options.world_size = 1;
  options.n_local_kv_heads = 2;
  options.max_seqs_per_batch = 8;
  return options;
}

}  // namespace

TEST(KVCacheEstimationTest, RejectsUnsupportedFormatsBeforeBudgeting) {
  const ModelArgs args = make_standard_args();
  KVCacheEstimateOptions options = make_estimate_options();
  for (const std::string& dtype : {"fp8_e5m2", "fp8", "int_8", ""}) {
    SCOPED_TRACE(dtype);
    options.kv_cache_dtype = dtype;
    EXPECT_DEATH(estimate_kv_cache_capacity(args, options),
                 "Unsupported kv_cache_dtype");
  }
}

TEST(ModelCacheLayoutTest, RejectsUnsupportedFormatsAtBothEntrypoints) {
  const ModelArgs args = make_standard_args();
  CacheLayoutOptions options;
  options.block_size = 16;
  for (const std::string& dtype : {"fp8_e5m2", "fp8", "int_8", ""}) {
    SCOPED_TRACE(dtype);
    options.kv_cache_dtype = dtype;
    EXPECT_DEATH(ModelCacheLayout(args, options), "Unsupported kv_cache_dtype");
    EXPECT_DEATH(ModelCacheLayout::for_storage(args, options),
                 "Unsupported kv_cache_dtype");
  }
}

TEST(ModelCacheLayoutTest, StorageRetainsSupportedFormats) {
  ModelArgs args = make_standard_args();
  args.head_dim(128);
  CacheLayoutOptions options;
  options.block_size = 16;
  for (const std::string& dtype : {"auto", "int8", "fp8_e4m3"}) {
    SCOPED_TRACE(dtype);
    options.kv_cache_dtype = dtype;
    const ModelCacheLayout layout =
        ModelCacheLayout::for_storage(args, options);
    EXPECT_EQ(layout.enable_kv_cache_quant(), dtype == "int8");
    EXPECT_EQ(layout.full_kv_dtype(),
              dtype == "fp8_e4m3"
                  ? std::optional(CacheScalarType::FLOAT8_E4M3FN)
                  : std::nullopt);
  }
}

#if defined(USE_CUDA)
TEST(ModelCacheLayoutTest, StorageRetainsNativeFp8Restrictions) {
  ModelArgs args = make_standard_args();
  args.head_dim(128);
  CacheLayoutOptions options;
  options.block_size = 16;
  options.kv_cache_dtype = "fp8_e4m3";
  options.kv_split_size = 2;
  EXPECT_DEATH(ModelCacheLayout::for_storage(args, options),
               "local attention pages");
  options.kv_split_size = 1;
  args.enable_mla(true);
  EXPECT_DEATH(ModelCacheLayout::for_storage(args, options),
               "standard full attention");
}
#endif

TEST(KVCacheEstimationTest, FullKVComponentsMatchResidentBudget) {
  ModelArgs args;
  args.n_layers(4).head_dim(256).n_heads(24).n_kv_heads(4);
  KVCacheEstimateOptions options = make_estimate_options();
  options.dtype = torch::kBFloat16;
  options.cache_size_in_bytes = 64 * 1024 * 1024;
  options.n_local_kv_heads = 4;
  auto check_format = [&](const std::string& format,
                          CacheScalarType dtype,
                          int64_t bytes_per_token,
                          int64_t scale_bytes) {
    SCOPED_TRACE(format);
    options.kv_cache_dtype = format;
    const KVCacheCapacity capacity = estimate_kv_cache_capacity(args, options);
    EXPECT_EQ(capacity.slot_size(), bytes_per_token);
    EXPECT_EQ(capacity.scale_slot_size(), scale_bytes);
    EXPECT_LE(capacity.n_blocks() * options.block_size * args.n_layers() *
                  (bytes_per_token + scale_bytes),
              options.cache_size_in_bytes);
    const auto paged =
        build_paged_cache_partition("",
                                    *capacity.model_layout(),
                                    /*token_stride=*/16,
                                    /*enable_prefix_cache=*/true);
    ASSERT_TRUE(paged.has_value());
    for (const auto role :
         {CacheComponentRole::KEY, CacheComponentRole::VALUE}) {
      const auto* component = paged->find_component(role);
      ASSERT_NE(component, nullptr);
      EXPECT_EQ(component->dtype, dtype);
    }
    for (const auto role :
         {CacheComponentRole::KEY_SCALE, CacheComponentRole::VALUE_SCALE}) {
      const auto* scale = paged->find_component(role);
      if (scale_bytes == 0) {
        EXPECT_EQ(scale, nullptr);
      } else {
        ASSERT_NE(scale, nullptr);
        EXPECT_EQ(scale->dtype, CacheScalarType::FLOAT32);
      }
    }
  };
  check_format("auto", CacheScalarType::BFLOAT16, 4096, 0);
  check_format("fp8_e4m3", CacheScalarType::FLOAT8_E4M3FN, 2048, 0);
  check_format("int8", CacheScalarType::INT8, 2048, 32);

#if defined(USE_CUDA)
  options.kv_cache_dtype = "fp8_e4m3";
  options.kv_split_size = 2;
  EXPECT_DEATH(estimate_kv_cache_capacity(args, options),
               "local attention pages");
#endif
}

#if defined(USE_NPU)
TEST(KVCacheEstimationTest, PackedMlaSharesOneRowAndChargesOnlyOwnedIndices) {
  ModelArgs args;
  args.model_type("glm_moe_dsa")
      .n_layers(2)
      .enable_mla(true)
      .n_heads(8)
      .n_kv_heads(2)
      .head_dim(576)
      .kv_lora_rank(512)
      .qk_rope_head_dim(64)
      .index_n_heads(1)
      .index_head_dim(128)
      .index_topk(4)
      .indexer_types({"full", "shared"});
  auto options = make_estimate_options();
  options.kv_cache_dtype = "int8";
  options.indexer_cache_dtype = "int8";
  options.kv_split_size = 2;
  const auto capacity = estimate_kv_cache_capacity(args, options);
  const auto& layout = *capacity.model_layout();
  const KVCacheShape shape(capacity, layout);
  const auto* key = layout.find_standard_row(KVCacheTensorRole::KEY);
  ASSERT_NE(key, nullptr);
  ASSERT_EQ(key->packing(), CachePacking::MLA_C8);
  ASSERT_EQ(key->views().size(), 1u);
  EXPECT_EQ(key->views().front().role, KVCacheTensorRole::VALUE);
  EXPECT_EQ(layout.find_standard_row(KVCacheTensorRole::VALUE), nullptr);
  EXPECT_EQ(shape.key_cache_shape(), shape.value_cache_shape());
  EXPECT_EQ(shape.key_cache_shape().back(), 656);
  EXPECT_EQ(shape.index_cache_shape().front(), 2 * capacity.n_blocks());
  EXPECT_EQ(shape.index_cache_scale_shape().front(), 2 * capacity.n_blocks());
  const auto keys = torch::empty(shape.key_cache_shape(), torch::kInt8);
  const auto index = torch::empty(shape.index_cache_shape(), torch::kInt8);
  const auto scale =
      torch::empty(shape.index_cache_scale_shape(), torch::kFloat16);
  const int64_t bytes = 2 * keys.nbytes() + index.nbytes() + scale.nbytes();
  EXPECT_EQ(bytes, capacity.n_blocks() * standard_block_bytes(capacity));
  EXPECT_LE(bytes, options.cache_size_in_bytes);
  EXPECT_GT(bytes + standard_block_bytes(capacity),
            options.cache_size_in_bytes);
}
#endif

TEST(KVCacheEstimationTest, RuntimeBudgetUsesMinimumAcrossWorkers) {
  ModelArgs model_args = make_standard_args();
  runtime::Options runtime_options;
  runtime_options.max_memory_utilization(0.8).block_size(16);

  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.world_size = 1;
  context.worker_memory = {{8 * 1024 * 1024, 10 * 1024 * 1024},
                           {16 * 1024 * 1024, 20 * 1024 * 1024}};

  const KVCacheCapacity capacity =
      KVCacheEstimator(model_args).estimate(runtime_options, context);

  // The workers have effective budgets of 6 MiB and 12 MiB respectively.
  EXPECT_EQ(capacity.cache_size_in_bytes(), 6 * 1024 * 1024);
}

TEST(KVCacheEstimationTest, RuntimeBudgetCapsBeforeVlmEncoderReservation) {
  ModelArgs model_args = make_standard_args();
  runtime::Options runtime_options;
  runtime_options.max_memory_utilization(0.8)
      .max_cache_size(5 * 1024 * 1024)
      .max_encoder_cache_size(1)
      .block_size(16);

  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.worker_memory = {
      {8 * 1024 * 1024, 10 * 1024 * 1024},
  };
  runtime_options.multimodal(/*value=*/true);
  const KVCacheCapacity text =
      KVCacheEstimator(model_args).estimate(runtime_options, context);
  EXPECT_EQ(text.cache_size_in_bytes(), 5 * 1024 * 1024);

  model_args.supports_multimodal(/*value=*/true);
  const KVCacheCapacity capacity =
      KVCacheEstimator(model_args).estimate(runtime_options, context);

  // min(8 MiB - 20%, 5 MiB) - 1 MiB = 4 MiB.
  EXPECT_EQ(capacity.cache_size_in_bytes(), 4 * 1024 * 1024);

  runtime_options.cache_namespace(
      /*cache_namespace=*/CacheNamespace::SPEC_DRAFT);
  const KVCacheCapacity draft =
      KVCacheEstimator(model_args).estimate(runtime_options, context);
  EXPECT_EQ(draft.cache_size_in_bytes(), text.cache_size_in_bytes());
}

TEST(KVCacheEstimationTest, SleepingWeightsKeepTheirFutureDeviceCapacity) {
  ModelArgs model_args = make_standard_args();
  runtime::Options runtime_options;
  runtime_options.max_memory_utilization(0.9).block_size(16);

  constexpr int64_t kGiB = 1024LL * 1024 * 1024;
  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.worker_memory = {{80 * kGiB, 80 * kGiB}};
  // The residency coordinator includes TP rounding and its safety pages.
  context.reserved_memory_bytes = 10 * kGiB;

  const KVCacheCapacity capacity =
      KVCacheEstimator(model_args).estimate(runtime_options, context);

  // Keep both the 10 GiB weight demand and the 8 GiB utilization headroom.
  EXPECT_EQ(capacity.cache_size_in_bytes(), 62 * kGiB);
}

TEST(KVCacheEstimationTest, SleepingWeightReservationPrecedesExplicitKvCap) {
  ModelArgs model_args = make_standard_args();
  runtime::Options runtime_options;
  runtime_options.max_memory_utilization(1.0)
      .max_cache_size(4 * 1024 * 1024)
      .block_size(16);

  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.worker_memory = {{16 * 1024 * 1024, 16 * 1024 * 1024}};
  context.reserved_memory_bytes = 8 * 1024 * 1024;

  const KVCacheCapacity capacity =
      KVCacheEstimator(model_args).estimate(runtime_options, context);

  EXPECT_EQ(capacity.cache_size_in_bytes(), 4 * 1024 * 1024);
}

TEST(KVCacheEstimationTest, VirtualMemoryBudgetBypassesWorkerAndRuntimeCaps) {
  ModelArgs model_args = make_standard_args();
  runtime::Options runtime_options;
  model_args.supports_multimodal(/*value=*/true);
  runtime_options.max_memory_utilization(0.1)
      .max_cache_size(1024)
      .max_encoder_cache_size(/*value=*/1)
      .block_size(16);

  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.virtual_memory_cache_size = 7 * 1024 * 1024;

  const KVCacheCapacity capacity =
      KVCacheEstimator(model_args).estimate(runtime_options, context);

  EXPECT_EQ(capacity.cache_size_in_bytes(), 7 * 1024 * 1024);
}

TEST(KVCacheEstimationTest, RuntimeEstimatorDerivesTensorParallelHeads) {
  ModelArgs model_args = make_standard_args();
  model_args.n_heads(8).n_kv_heads(4);
  runtime::Options runtime_options;
  runtime_options.block_size(16);

  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.world_size = 2;
  context.virtual_memory_cache_size = 1024 * 1024;

  const KVCacheCapacity capacity =
      KVCacheEstimator(model_args).estimate(runtime_options, context);

  // 2 local KV heads: 2 (K/V) * 2-byte dtype * 16 head dim * 2 heads.
  EXPECT_EQ(capacity.slot_size(), 128);
}

TEST(KVCacheEstimationTest, DraftTp1OverridesTensorParallelHeadDerivation) {
  ModelArgs model_args = make_standard_args();
  model_args.n_heads(8).n_kv_heads(4);
  runtime::Options runtime_options;
  runtime_options.block_size(16)
      .enable_mtp_draft_body_tp1(true)
      .cp_size(2)
      .kv_split_size(0)
      .cache_namespace(/*cache_namespace=*/CacheNamespace::SPEC_DRAFT);

  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.world_size = 2;
  context.virtual_memory_cache_size = 1024 * 1024;

  const KVCacheCapacity capacity =
      KVCacheEstimator(model_args).estimate(runtime_options, context);

  // TP1 draft uses all four KV heads instead of the target's local two.
  EXPECT_EQ(capacity.slot_size(), 256);
  EXPECT_EQ(capacity.kv_split_size(), 1);

  runtime_options.speculative_algorithm("DFlash");
  const auto parallel_draft =
      KVCacheEstimator(model_args).estimate(runtime_options, context);
  EXPECT_EQ(parallel_draft.slot_size(), 128);
  EXPECT_EQ(parallel_draft.kv_split_size(), 2);
}

TEST(KVCacheEstimationTest, RuntimeLayerwiseBudgetsIgnoreGlobalSplit) {
  ParallelConfig& config = ParallelConfig::get_instance();
  const int32_t saved_split_size = config.layerwise_split_size();
  ScopeGuard restore_config([&config, saved_split_size]() {
    config.layerwise_split_size(saved_split_size);
  });

  ModelArgs model_args = make_standard_args();
  Options split_options;
  split_options.block_size(/*value=*/16).layerwise_split_size(/*value=*/2);
  Options unsplit_options = split_options;
  unsplit_options.layerwise_split_size(/*value=*/1);

  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.world_size = 2;
  context.virtual_memory_cache_size = 1024 * 1024;
  ModelArgs multimodal_args = model_args;
  multimodal_args.supports_multimodal(/*value=*/true);

  for (const int32_t global_split_size : {1, 4}) {
    SCOPED_TRACE(global_split_size);
    config.layerwise_split_size(global_split_size);
    runtime::Options split_runtime = create_runtime_options(split_options, {});
    split_runtime.tp_size(/*value=*/2);
    runtime::Options unsplit_runtime =
        create_runtime_options(unsplit_options, {});
    unsplit_runtime.tp_size(/*value=*/2);
    runtime::Options draft_runtime = split_runtime;
    draft_runtime.cache_namespace(
        /*cache_namespace=*/CacheNamespace::SPEC_DRAFT);
    const KVCacheCapacity split =
        KVCacheEstimator(model_args).estimate(split_runtime, context);
    const KVCacheCapacity unsplit =
        KVCacheEstimator(model_args).estimate(unsplit_runtime, context);
    const KVCacheCapacity draft =
        KVCacheEstimator(model_args).estimate(draft_runtime, context);
    const KVCacheCapacity multimodal =
        KVCacheEstimator(multimodal_args).estimate(split_runtime, context);

    // A full-attention layer costs 2048 bytes per block. Split ranks retain
    // two owned layers and one scratch layer; unsplit paths retain all four.
    EXPECT_EQ(split.n_blocks(), 170);
    EXPECT_EQ(unsplit.n_blocks(), 128);
    EXPECT_EQ(draft.n_blocks(), 128);
    EXPECT_EQ(multimodal.n_blocks(), split.n_blocks());
  }
}

TEST(KVCacheEstimationTest, RuntimeEstimatorRejectsMissingWorkerBudget) {
  ModelArgs model_args = make_standard_args();
  runtime::Options runtime_options;
  KVCacheEstimateContext context;

  EXPECT_DEATH(
      (void)KVCacheEstimator(model_args).estimate(runtime_options, context),
      "requires worker memory snapshots");
}

TEST(KVCacheEstimationTest, RuntimeEstimatorRejectsNonPositiveWorkerBudget) {
  ModelArgs model_args = make_standard_args();
  runtime::Options runtime_options;
  KVCacheEstimateContext context;
  context.worker_memory = {{0, 0}};

  EXPECT_DEATH(
      (void)KVCacheEstimator(model_args).estimate(runtime_options, context),
      "Available kv cache size must be greater than 0");
}

TEST(KVCacheEstimationTest, RuntimeEstimatorDerivesLinearHeadCounts) {
  ModelArgs model_args = make_standard_args();
  model_args.full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3);
  runtime::Options runtime_options;
  runtime_options.block_size(16);

  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.world_size = 2;
  context.virtual_memory_cache_size = 2 * 1024 * 1024;

  const KVCacheCapacity capacity =
      KVCacheEstimator(model_args).estimate(runtime_options, context);

  // One local key/value head per linear-attention layer after TP sharding.
  EXPECT_EQ(capacity.linear_slot_size(), 128);
  EXPECT_EQ(capacity.num_linear_attention_layers(), 2);
  EXPECT_GT(capacity.num_linear_state_blocks(), 0);
}

TEST(KVCacheEstimationTest, EstimatesStandardAttentionBlocks) {
  ModelArgs model_args = make_standard_args();
  KVCacheEstimateOptions options = make_estimate_options();

  KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.cache_size_in_bytes(), 1024 * 1024);
  EXPECT_EQ(capacity.block_size(), 16);
  EXPECT_EQ(capacity.slot_size(), 128);
  EXPECT_EQ(capacity.n_layers(), 4);
  EXPECT_EQ(capacity.num_full_attention_layers(), 4);
  EXPECT_EQ(capacity.num_linear_attention_layers(), 0);
  EXPECT_EQ(capacity.n_blocks(), 128);
}

TEST(KVCacheEstimationTest, EmbeddingContextSharesTheAvailableMemoryBudget) {
  ModelArgs model_args = make_standard_args();
  KVCacheEstimateOptions options = make_estimate_options();
  options.embedding_context_bytes_per_block = 2048;
  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);
  EXPECT_EQ(capacity.n_blocks(), 102);
  EXPECT_LE(capacity.n_blocks() * (8192 + 2048), options.cache_size_in_bytes);
  EXPECT_GT((capacity.n_blocks() + 1) * (8192 + 2048),
            options.cache_size_in_bytes);
}

TEST(KVCacheEstimationTest, IgnoresLinearStateSlotsWithoutLinearAttention) {
  ModelArgs model_args = make_standard_args();
  KVCacheEstimateOptions options = make_estimate_options();
  options.max_linear_state_cache_slots = 32;

  KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.num_linear_attention_layers(), 0);
  EXPECT_EQ(capacity.num_linear_state_blocks(), 2);
  EXPECT_EQ(capacity.linear_cache_size_in_bytes(), 0);
}

TEST(KVCacheEstimationTest, UserIndexerCacheDtypeDirectlyControlsQuantization) {
  ModelArgs model_args = make_standard_args();
  model_args.model_type("unsupported_model")
      .index_n_heads(1)
      .index_head_dim(16);
  KVCacheEstimateOptions options = make_estimate_options();

  options.indexer_cache_dtype = "auto";
  KVCacheCapacity auto_capacity =
      estimate_kv_cache_capacity(model_args, options);
  EXPECT_EQ(auto_capacity.index_slot_size(), 32);
  EXPECT_FALSE(auto_capacity.enable_indexer_cache_quant());

  options.indexer_cache_dtype = "int8";
  KVCacheCapacity int8_capacity =
      estimate_kv_cache_capacity(model_args, options);
  EXPECT_EQ(int8_capacity.index_slot_size(), 16 + kInt8IndexScaleBytes);
  EXPECT_TRUE(int8_capacity.enable_indexer_cache_quant());

#if defined(USE_NPU)
  ModelArgs kpool_args = make_standard_args();
  kpool_args.model_type("glm5_next")
      .index_n_heads(32)
      .index_head_dim(128)
      .index_kpool(4)
      .index_kpool_compress(true);
  KVCacheEstimateOptions kpool_options = make_estimate_options();
  kpool_options.block_size = 128;
  kpool_options.dtype = torch::kBFloat16;

  const KVCacheCapacity packed_capacity =
      estimate_kv_cache_capacity(kpool_args, kpool_options);
  EXPECT_EQ(packed_capacity.kpool_layout(), KPoolCacheLayout::PACKED);

  kpool_args.index_kpool_always_select_tail(true);
  kpool_options.num_speculative_tokens = 3;
  const KVCacheCapacity compressed_capacity =
      estimate_kv_cache_capacity(kpool_args, kpool_options);
  EXPECT_EQ(compressed_capacity.kpool_layout(),
            KPoolCacheLayout::COMPRESSED_WITH_TAIL);
  EXPECT_EQ(compressed_capacity.kpool_tail_len(), 7);

  kpool_args.model_type("deepseek_v32").index_n_heads(1).index_head_dim(16);
  const KVCacheCapacity non_target_capacity =
      estimate_kv_cache_capacity(kpool_args, kpool_options);
  EXPECT_EQ(non_target_capacity.kpool_layout(), KPoolCacheLayout::PACKED);

  kpool_args.model_type("glm5_next")
      .index_n_heads(32)
      .index_head_dim(128)
      .index_kpool(4)
      .index_kpool_compress(true)
      .index_kpool_always_select_tail(true);
  kpool_options.indexer_cache_dtype = "int8";

  EXPECT_DEATH((void)estimate_kv_cache_capacity(kpool_args, kpool_options),
               "KPool cache layouts do not support.*int8");
#endif
}

TEST(KVCacheEstimationTest, IndexerScaleUsesLogicalCacheCapacity) {
  ModelArgs model_args = make_standard_args();
  model_args.model_type("deepseek_v32").index_n_heads(1).index_head_dim(16);
  KVCacheEstimateOptions options = make_estimate_options();
  options.indexer_cache_dtype = "int8";
  options.cache_size_in_bytes = 10 * 1024 * 1024;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  const int64_t bytes_per_token = 128 + 16 + kInt8IndexScaleBytes;
  EXPECT_EQ(capacity.n_blocks(),
            options.cache_size_in_bytes /
                (model_args.n_layers() * options.block_size * bytes_per_token));
}

#if defined(USE_MLU) || defined(USE_NPU)
TEST(KVCacheEstimationTest, SharedDsaLayersDoNotConsumeIndexerCacheBudget) {
  ModelArgs model_args = make_standard_args();
  model_args.model_type("glm_moe_dsa")
      .index_n_heads(1)
      .index_head_dim(16)
      .index_topk(8)
      .index_topk_pattern("FSFS");
  KVCacheEstimateOptions options = make_estimate_options();

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.num_full_attention_layers(), 4);
  EXPECT_EQ(capacity.num_indexer_layers(), 2);
  EXPECT_EQ(capacity.n_blocks(), 113);
}

TEST(KVCacheEstimationTest, GlmSharedIndexerFreqAllocatesOnlyFullLayers) {
  ModelArgs model_args = make_standard_args();
  model_args.model_type("glm_moe_dsa")
      .n_layers(78)
      .index_n_heads(1)
      .index_head_dim(16)
      .index_topk(8)
      .index_topk_freq(4)
      .index_skip_topk_offset(3);

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, make_estimate_options());

  EXPECT_EQ(capacity.num_full_attention_layers(), 78);
  EXPECT_EQ(capacity.num_indexer_layers(), 21);
  const auto& layout = *capacity.model_layout();
  EXPECT_EQ(layout.indexer_layers(),
            (std::vector<int32_t>{0,  1,  2,  6,  10, 14, 18, 22, 26, 30, 34,
                                  38, 42, 46, 50, 54, 58, 62, 66, 70, 74}));
  const KVCacheCreateOptions storage(layout);
  int32_t shared = 0;
  for (int32_t id = 0; id < model_args.n_layers(); ++id) {
    const auto& layer = layout.layer(id);
    EXPECT_EQ(layer.kv_source, id);
    EXPECT_EQ(layer.owns_index, storage.indexer_cache_enabled_layers()[id]);
    if (!layer.owns_index) {
      ++shared;
      ASSERT_TRUE(layer.topk_source.has_value());
      EXPECT_LT(*layer.topk_source, id);
      EXPECT_TRUE(layout.layer(*layer.topk_source).owns_index);
    }
  }
  EXPECT_EQ(shared, 57);
  EXPECT_EQ(layout.layer(5).topk_source, 2);
  EXPECT_EQ(layout.layer(77).topk_source, 74);
}

TEST(KVCacheEstimationTest, SplitChargesTheRankOwningBothIndexersAndScratch) {
  ModelArgs args = make_standard_args();
  args.index_n_heads(1).index_head_dim(16).index_topk(8).indexer_types(
      {"full", "shared", "full", "shared"});
  auto options = make_estimate_options();
  options.layerwise_split_size = 2;
  const auto capacity = estimate_kv_cache_capacity(args, options);
  // Rank 0 owns two indexed layers and one indexed scratch layer.
  EXPECT_EQ(capacity.n_blocks(), options.cache_size_in_bytes / (3 * 16 * 160));
  EXPECT_EQ(capacity.model_layout()->layer_mask_for_rank(/*rank=*/3),
            (std::vector<bool>{false, true, false, true}));
  options.cache_namespace = CacheNamespace::SPEC_DRAFT;
  const auto draft = estimate_kv_cache_capacity(args, options);
  EXPECT_EQ(draft.n_blocks(),
            options.cache_size_in_bytes / (16 * (4 * 128 + 2 * 32)));
  EXPECT_TRUE(draft.model_layout()->layer_mask_for_rank(/*rank=*/3).empty());
}

TEST(ModelCacheLayoutTest, IndexerPresenceDoesNotImplyTopkSharing) {
  ModelArgs args = make_standard_args();
  args.index_n_heads(1).index_head_dim(16).index_topk(8).indexer_enabled_layers(
      {1, 0, 0, 1});
  CacheLayoutOptions options;
  options.block_size = 16;
  const ModelCacheLayout layout(args, options);
  EXPECT_EQ(layout.indexer_layers(), (std::vector<int32_t>{0, 3}));
  EXPECT_FALSE(layout.layer(1).topk_source.has_value());
  EXPECT_EQ(layout.layer(3).topk_source, 3);
}

#endif

namespace {

ModelArgs make_linear_attention_args(int64_t head_dim = 16) {
  ModelArgs model_args = make_standard_args();
  model_args.head_dim(head_dim)
      .full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3);
  return model_args;
}

KVCacheEstimateOptions make_linear_attention_options() {
  KVCacheEstimateOptions options = make_estimate_options();
  options.n_local_linear_k_heads = 2;
  options.n_local_linear_v_heads = 2;
  return options;
}

}  // namespace

TEST(KVCacheEstimationTest, AsymmetricStateStorageMatchesBudgetedBytes) {
  for (const int64_t world_size : {1, 2}) {
    SCOPED_TRACE(world_size);
    ModelArgs args = make_linear_attention_args();
    args.model_type("qwen3_next")
        .linear_num_key_heads(2 * world_size)
        .linear_num_value_heads(4 * world_size)
        .linear_key_head_dim(64)
        .linear_value_head_dim(128)
        .linear_conv_kernel_dim(4)
        .mamba_ssm_dtype("float32");
    KVCacheEstimateOptions options = make_linear_attention_options();
    options.world_size = world_size;
    options.n_local_linear_v_heads = 4;
    options.cache_size_in_bytes = 64 * 1024 * 1024;
    const KVCacheCapacity capacity = estimate_kv_cache_capacity(args, options);
    const ModelCacheLayout& layout = *capacity.model_layout();
    EXPECT_EQ(layout.conv_row_bytes(), 4608);
    EXPECT_EQ(layout.ssm_row_bytes(), 131072);
    EXPECT_EQ(capacity.linear_slot_size(), 135680);
    const KVCacheShape shape(capacity, layout);
    const int64_t slots = capacity.num_linear_state_blocks();
    ASSERT_GT(slots, 0);
#if defined(USE_MUSA)
    const std::vector<int64_t> expected_conv = {slots, 768, 3};
#else
    const std::vector<int64_t> expected_conv = {slots, 3, 768};
#endif
#if defined(USE_MUSA) || defined(USE_MLU)
    const std::vector<int64_t> expected_ssm = {slots, 4, 128, 64};
#else
    const std::vector<int64_t> expected_ssm = {slots, 4, 64, 128};
#endif
    ASSERT_EQ(shape.conv_cache_shape(), expected_conv);
    ASSERT_EQ(shape.ssm_cache_shape(), expected_ssm);
    const auto allocator = default_kv_tensor_allocator();
    const torch::Tensor conv = allocator->allocate(KVCacheTensorRole::CONV,
                                                   shape.conv_cache_shape(),
                                                   torch::kFloat16,
                                                   torch::kCPU);
    const torch::Tensor ssm = allocator->allocate(KVCacheTensorRole::SSM,
                                                  shape.ssm_cache_shape(),
                                                  torch::kFloat32,
                                                  torch::kCPU);
    EXPECT_EQ(conv.sizes().vec(), expected_conv);
    EXPECT_EQ(ssm.sizes().vec(), expected_ssm);
    EXPECT_EQ(conv.nbytes(), static_cast<size_t>(slots * 4608));
    EXPECT_EQ(ssm.nbytes(), static_cast<size_t>(slots * 131072));
    EXPECT_EQ(ssm.stride(1), 8192);
    EXPECT_EQ(ssm.stride(2), expected_ssm.back());
    EXPECT_EQ(conv.nbytes() + ssm.nbytes(),
              static_cast<size_t>(slots * capacity.linear_slot_size()));
  }
}

TEST(ModelCacheLayoutTest, StorageBoundaryPreservesUnequalStateDimensions) {
  ModelArgs args = make_linear_attention_args();
  args.linear_num_value_heads(4).linear_key_head_dim(64).linear_value_head_dim(
      128);
  CacheLayoutOptions options;
  options.block_size = 16;
  options.linear_conv_state_len = 5;
  options.linear_ssm_checkpoint_stride = 3;
  const ModelCacheLayout layout = ModelCacheLayout::for_storage(args, options);
  const auto* conv = layout.find_standard_row(KVCacheTensorRole::CONV);
  const auto* ssm = layout.find_standard_row(KVCacheTensorRole::SSM);
  ASSERT_NE(conv, nullptr);
  ASSERT_NE(ssm, nullptr);
#if defined(USE_MUSA)
  EXPECT_EQ(conv->shape(), (std::vector<int64_t>{768, 5}));
#else
  EXPECT_EQ(conv->shape(), (std::vector<int64_t>{5, 768}));
#endif
#if defined(USE_MUSA) || defined(USE_MLU)
  EXPECT_EQ(ssm->shape(), (std::vector<int64_t>{4, 128, 64}));
#else
  EXPECT_EQ(ssm->shape(), (std::vector<int64_t>{4, 64, 128}));
#endif
  EXPECT_EQ(layout.linear_ssm_checkpoint_stride(), 3);
}

TEST(ModelCacheLayoutTest, EqualStateDimensionsKeepExistingGeometry) {
  ModelArgs args = make_linear_attention_args();
  args.linear_num_value_heads(4).linear_key_head_dim(128).linear_value_head_dim(
      128);
  CacheLayoutOptions options;
  options.block_size = 16;
  const ModelCacheLayout layout(args, options);
  const auto* conv = layout.find_standard_row(KVCacheTensorRole::CONV);
  const auto* ssm = layout.find_standard_row(KVCacheTensorRole::SSM);
  ASSERT_NE(conv, nullptr);
  ASSERT_NE(ssm, nullptr);
#if defined(USE_MUSA)
  EXPECT_EQ(conv->shape(), (std::vector<int64_t>{1024, 2}));
#else
  EXPECT_EQ(conv->shape(), (std::vector<int64_t>{2, 1024}));
#endif
  EXPECT_EQ(ssm->shape(), (std::vector<int64_t>{4, 128, 128}));
}

TEST(KVCacheEstimationTest, ReservesLinearAttentionState) {
  ModelArgs model_args = make_linear_attention_args();
  KVCacheEstimateOptions options = make_linear_attention_options();

  KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.num_full_attention_layers(), 2);
  EXPECT_EQ(capacity.num_linear_attention_layers(), 2);
  EXPECT_EQ(capacity.num_linear_state_blocks(), 10);
  EXPECT_EQ(capacity.linear_slot_size(), 256);
  EXPECT_EQ(capacity.linear_cache_size_in_bytes(), 5120);
  EXPECT_EQ(capacity.n_blocks(), 254);
}

TEST(KVCacheEstimationTest, SharedStaticCapacityUsesTheWholeArenaBudget) {
  ModelArgs model_args = make_linear_attention_args();
  model_args.linear_value_head_dim(4).mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  // Each of two banks mirrors a 2 KiB Full bundle and 128-byte SSM rows.
  // Conv rows align within the 2 KiB slice instead of inflating its LCM.
  constexpr int64_t kSlabBytes = 4096;
  options.cache_size_in_bytes = 25 * kSlabBytes + kSlabBytes - 1;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.shared_slot_bytes(), kSlabBytes);
  EXPECT_EQ(capacity.shared_slab_count(), 25);
  EXPECT_EQ(capacity.n_blocks(), 211);
  EXPECT_EQ(capacity.num_linear_state_blocks(), 211);
  EXPECT_EQ(capacity.cache_size_in_bytes(), 25 * kSlabBytes);
  EXPECT_EQ(capacity.linear_cache_size_in_bytes(), 0);
}

TEST_F(SharedStaticRuntimeEstimationTest, VlmTp4UsesOnlyDecoderCacheGeometry) {
  ModelArgs args;
  args.model_type("qwen3_5")
      .hidden_size(4096)
      .n_layers(4)
      .n_heads(32)
      .n_kv_heads(8)
      .head_dim(128)
      .layer_types({"linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention"})
      .linear_num_key_heads(16)
      .linear_num_value_heads(32)
      .linear_key_head_dim(128)
      .linear_value_head_dim(128)
      .linear_conv_kernel_dim(4)
      .mamba_ssm_dtype("float32")
      .mm_num_hidden_layers(27)
      .mm_hidden_size(1152)
      .mm_projection_dim(4096);
  runtime::Options options;
  options.multimodal(/*value=*/true)
      .block_size(128)
      .num_speculative_tokens(4)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(512);
  KVCacheEstimateContext context;
  context.dtype = torch::kBFloat16;
  context.world_size = 4;
  args.supports_multimodal(/*value=*/true);
  context.virtual_memory_cache_size = 256 * 1024 * 1024;
  const KVCacheCapacity vlm = KVCacheEstimator(args).estimate(options, context);
  const KVCacheShape vlm_shape(vlm, args, /*world_size=*/4);

  args.model_type("qwen3_5_text").mm_num_hidden_layers(0).mm_hidden_size(0);
  options.multimodal(/*value=*/false);
  args.supports_multimodal(/*value=*/false);
  const KVCacheCapacity text =
      KVCacheEstimator(args).estimate(options, context);
  const KVCacheShape text_shape(text, args, /*world_size=*/4);

  EXPECT_EQ(vlm.n_layers(), 4);
  EXPECT_EQ(vlm.num_full_attention_layers(), 1);
  EXPECT_EQ(vlm.num_linear_attention_layers(), 3);
  EXPECT_EQ(vlm.linear_ssm_checkpoint_stride(), 5);
  EXPECT_EQ(vlm.shared_slot_bytes(), text.shared_slot_bytes());
  EXPECT_EQ(vlm.shared_slab_count(), text.shared_slab_count());
  EXPECT_EQ(vlm_shape.shared_slab_count(), vlm.shared_slab_count());
  EXPECT_EQ(vlm.shared_linear_state_slots(), text.shared_linear_state_slots());
  EXPECT_EQ(vlm.n_blocks(), text.n_blocks());
  EXPECT_EQ(vlm_shape.key_cache_shape(), text_shape.key_cache_shape());
  EXPECT_EQ(vlm_shape.value_cache_shape(), text_shape.value_cache_shape());
  EXPECT_EQ(vlm_shape.conv_cache_shape(), text_shape.conv_cache_shape());
  EXPECT_EQ(vlm_shape.ssm_cache_shape(), text_shape.ssm_cache_shape());
}

TEST(KVCacheEstimationTest, SharedStaticIgnoresSeparateMegaGdnSlotLimit) {
  ModelArgs model_args = make_linear_attention_args();
  model_args.model_type("qwen3_5_text")
      .linear_value_head_dim(4)
      .mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.linear_state_cache_block_limit = 1024;
  options.cache_size_in_bytes = 4096 * 4096;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.shared_slab_count(), 4096);
  EXPECT_EQ(capacity.n_blocks(), 37431);
  EXPECT_EQ(capacity.num_linear_state_blocks(), 37431);
  EXPECT_EQ(capacity.cache_size_in_bytes(), options.cache_size_in_bytes);
}

TEST(KVCacheEstimationTest, SharedStaticCostsMatchTheStorageLayout) {
  ModelArgs model_args = make_linear_attention_args();
  model_args.linear_value_head_dim(4).mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;

  StaticKVLayoutSpec spec;
  spec.full_row_bytes = 1024;
  spec.conv_row_bytes = 96;
  spec.ssm_row_bytes = 128;
  spec.dtype = torch::kFloat16;
  spec.ssm_dtype = torch::kFloat32;
  spec.full_layer_ids = {1, 3};
  spec.linear_layer_ids = {0, 2};
  const StaticKVLayout layout(std::move(spec));
  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.shared_slot_bytes(), layout.slab_bytes());
  EXPECT_EQ(capacity.shared_reserved_slab_count(), layout.num_reserved_slabs());
  EXPECT_EQ(capacity.shared_linear_state_slots(), layout.num_linear_groups());
  EXPECT_EQ(capacity.shared_linear_state_slots(), 4);
  EXPECT_EQ(capacity.cache_size_in_bytes(),
            capacity.shared_slab_count() * layout.slab_bytes());
}

TEST(KVCacheEstimationTest, SharedStaticDoesNotReserveLinearMemoryTwice) {
  ModelArgs model_args = make_linear_attention_args();
  model_args.linear_value_head_dim(4).mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.cache_size_in_bytes = 25 * 4096;
  const KVCacheCapacity base = estimate_kv_cache_capacity(model_args, options);

  options.max_seqs_per_batch = 64;
  options.enable_prefix_cache = true;
  const KVCacheCapacity cached =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(base.shared_slab_count(), 25);
  EXPECT_EQ(base.n_blocks(), 211);
  EXPECT_EQ(cached.n_blocks(), base.n_blocks());
  EXPECT_EQ(cached.cache_size_in_bytes(), options.cache_size_in_bytes);
  EXPECT_EQ(cached.linear_cache_size_in_bytes(), 0);
}

TEST(KVCacheEstimationTest, SharedStaticRequiresOneHybridWorkingSet) {
  ModelArgs model_args = make_linear_attention_args();
  model_args.linear_value_head_dim(4).mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.cache_size_in_bytes = 4 * 4096;

  EXPECT_DEATH((void)estimate_kv_cache_capacity(model_args, options),
               "cannot fit padding and one hybrid sequence");

  // Scratch and padding plus Full, Conv and SSM mirrored groups.
  options.cache_size_in_bytes = 5 * 4096;
  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);
  EXPECT_EQ(capacity.shared_min_slab_count(), 5);
  EXPECT_EQ(capacity.shared_slab_count(), 5);
  EXPECT_EQ(capacity.n_blocks(), 28);
}

TEST(KVCacheEstimationTest,
     SharedStaticRequiresSeparateReadPaddingWhenFullScratchFillsASlab) {
  ModelArgs model_args = make_linear_attention_args();
  model_args.linear_value_head_dim(4).linear_num_value_heads(4).mamba_ssm_dtype(
      "float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.n_local_linear_v_heads = 4;
  // Each bank's 2 KiB Full bundle fills one slice, so writable scratch
  // and immutable padding require two reserved mirrored groups.
  constexpr int64_t kSlabBytes = 4096;
  options.cache_size_in_bytes = 4 * kSlabBytes;
  EXPECT_DEATH((void)estimate_kv_cache_capacity(model_args, options),
               "cannot fit padding and one hybrid sequence");

  // The minimum needs one mirrored group each for Full, Conv and SSM.
  options.cache_size_in_bytes = 5 * kSlabBytes;
  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);
  EXPECT_EQ(capacity.shared_slot_bytes(), kSlabBytes);
  EXPECT_EQ(capacity.shared_reserved_slab_count(), 2);
  EXPECT_EQ(capacity.shared_min_slab_count(), 5);
  EXPECT_EQ(capacity.shared_slab_count(), 5);
  // Three groups hold 12 KiB; each two-layer Linear state consumes 768 bytes.
  EXPECT_EQ(capacity.n_blocks(), 17);
  EXPECT_EQ(capacity.num_linear_state_blocks(), 17);

  StaticKVLayoutSpec spec;
  spec.num_slots = capacity.n_blocks();
  spec.num_slabs = capacity.shared_slab_count();
  spec.full_row_bytes = 1024;
  spec.conv_row_bytes = 128;
  spec.ssm_row_bytes = 256;
  spec.dtype = torch::kFloat16;
  spec.ssm_dtype = torch::kFloat32;
  spec.full_layer_ids = {1, 3};
  spec.linear_layer_ids = {0, 2};
  const StaticKVLayout layout(std::move(spec));
  EXPECT_EQ(layout.num_reserved_slabs(), 2u);
  EXPECT_EQ(layout.full_read_padding_row(), 2u);
  EXPECT_TRUE(layout.can_fit(/*full_blocks=*/1, /*linear_states=*/1));
  EXPECT_FALSE(layout.can_fit(/*full_blocks=*/2, /*linear_states=*/1));
}

TEST(KVCacheEstimationTest, SharedStaticRejectsIndependentLinearSlotOverride) {
  ModelArgs model_args = make_linear_attention_args();
  model_args.linear_value_head_dim(4).mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.max_linear_state_cache_slots = 2;

  EXPECT_DEATH((void)estimate_kv_cache_capacity(model_args, options),
               "derives linear capacity from its arena");
}

TEST(KVCacheEstimationTest, SharedStaticBoundsDenseInt32TokenSlots) {
  ModelArgs model_args = make_linear_attention_args(/*head_dim=*/1);
  model_args.linear_value_head_dim(4).mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.n_local_kv_heads = 1;
  options.cache_size_in_bytes = int64_t{256} << 30;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  // Eight 32-byte Full rows occupy each bank-local slice. One element per
  // token makes the int32 token slot limit stricter than the FIA byte span.
  constexpr int64_t kSlabBytes = 512;
  const int64_t tokens_per_slab = 8 * options.block_size;
  const int64_t max_index = std::numeric_limits<int32_t>::max();
  const int64_t expected_slabs = max_index / tokens_per_slab;
  EXPECT_EQ(capacity.shared_slot_bytes(), kSlabBytes);
  EXPECT_EQ(capacity.shared_slab_count(), expected_slabs);
  EXPECT_LE(expected_slabs * tokens_per_slab, max_index);
  EXPECT_GT((expected_slabs + 1) * tokens_per_slab, max_index);
  EXPECT_EQ(capacity.cache_size_in_bytes(), expected_slabs * kSlabBytes);
  EXPECT_GT(capacity.n_blocks(), capacity.shared_slab_count());
  EXPECT_LT(capacity.cache_size_in_bytes(), options.cache_size_in_bytes);
}

TEST(KVCacheEstimationTest, SharedStaticBoundsFullBankFiaElements) {
  ModelArgs model_args = make_linear_attention_args();
  model_args.linear_value_head_dim(4).mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.cache_size_in_bytes = int64_t{256} << 30;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  constexpr int64_t kElementsPerFullRow = 512;
  constexpr int64_t kFullRowsPerSlice = 2;
  constexpr int64_t kFiaElementSpan = int64_t{1} << 32;
  constexpr int64_t kSlabBytes = 4096;
  const int64_t expected_slabs =
      kFiaElementSpan / kElementsPerFullRow / kFullRowsPerSlice;
  EXPECT_EQ(capacity.shared_slab_count(), expected_slabs);
  EXPECT_LE(expected_slabs * kFullRowsPerSlice * kElementsPerFullRow,
            kFiaElementSpan);
  EXPECT_GT((expected_slabs + 1) * kFullRowsPerSlice * kElementsPerFullRow,
            kFiaElementSpan);
  EXPECT_EQ(capacity.cache_size_in_bytes(), expected_slabs * kSlabBytes);
  EXPECT_LT(capacity.cache_size_in_bytes(), options.cache_size_in_bytes);
}

TEST(KVCacheEstimationTest, SharedStaticBoundsDenseConvIndices) {
  ModelArgs model_args = make_linear_attention_args(/*head_dim=*/128);
  model_args.n_layers(64)
      .linear_num_key_heads(1)
      .linear_num_value_heads(1)
      .linear_key_head_dim(8)
      .linear_value_head_dim(8)
      .mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.n_local_linear_k_heads = 1;
  options.n_local_linear_v_heads = 1;
  options.cache_size_in_bytes = int64_t{256} << 40;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  // Thirty-two banks each hold a 16 KiB slice. Conv rows span the arena
  // with ceil(512 KiB / 96) native rows per mirrored group.
  constexpr int64_t kSlabBytes = 524288;
  constexpr int64_t kConvRowsPerSlab = 5462;
  const int64_t max_index = std::numeric_limits<int32_t>::max();
  const int64_t expected_slabs = max_index / kConvRowsPerSlab;
  EXPECT_EQ(capacity.shared_slot_bytes(), kSlabBytes);
  EXPECT_EQ(capacity.shared_slab_count(), expected_slabs);
  EXPECT_LE(expected_slabs * kConvRowsPerSlab, max_index);
  EXPECT_GT((expected_slabs + 1) * kConvRowsPerSlab, max_index);
  EXPECT_EQ(capacity.cache_size_in_bytes(), expected_slabs * kSlabBytes);
}

TEST(KVCacheEstimationTest, SharedStaticQwen38MtpSubdividesTypedSlabs) {
  ModelArgs model_args = make_linear_attention_args(/*head_dim=*/256);
  model_args.model_type("qwen3_5_text")
      .n_layers(64)
      .n_heads(24)
      .n_kv_heads(4)
      .full_attention_interval(4)
      .linear_num_key_heads(16)
      .linear_num_value_heads(48)
      .linear_key_head_dim(128)
      .linear_value_head_dim(128)
      .linear_conv_kernel_dim(4)
      .mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.dtype = torch::kBFloat16;
  options.world_size = 2;
  options.block_size = 128;
  options.n_local_kv_heads = 2;
  options.n_local_linear_k_heads = 8;
  options.n_local_linear_v_heads = 24;
  options.num_speculative_tokens = 4;
  // Sixteen banks mirror 7.5 MiB slices; Conv alignment does not inflate
  // the group beyond 120 MiB. Each slice contains thirty Full bundles.
  constexpr int64_t kSlabBytes = 125829120;
  options.cache_size_in_bytes = 25 * kSlabBytes + kSlabBytes - 1;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.shared_slot_bytes(), kSlabBytes);
  EXPECT_EQ(capacity.shared_slab_count(), 25);
  EXPECT_EQ(capacity.shared_min_slab_count(), 7);
  EXPECT_EQ(capacity.shared_linear_state_slots(), 96);
  EXPECT_EQ(capacity.linear_conv_state_len(), 7);
  EXPECT_EQ(capacity.linear_ssm_checkpoint_stride(), 5);
  EXPECT_EQ(capacity.n_blocks(), 691);
  EXPECT_EQ(capacity.num_linear_state_blocks(), 691);
  EXPECT_EQ(capacity.cache_size_in_bytes(), 25 * kSlabBytes);
}

TEST(KVCacheEstimationTest, SharedStaticQwen38MtpBoundsFiaBankAddressSpan) {
  ModelArgs model_args = make_linear_attention_args(/*head_dim=*/256);
  model_args.model_type("qwen3_5_text")
      .n_layers(64)
      .n_heads(24)
      .n_kv_heads(4)
      .full_attention_interval(4)
      .linear_num_key_heads(16)
      .linear_num_value_heads(48)
      .linear_key_head_dim(128)
      .linear_value_head_dim(128)
      .linear_conv_kernel_dim(4)
      .mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.dtype = torch::kBFloat16;
  options.world_size = 2;
  options.block_size = 128;
  options.n_local_kv_heads = 2;
  options.n_local_linear_k_heads = 8;
  options.n_local_linear_v_heads = 24;
  options.num_speculative_tokens = 4;
  constexpr int64_t kSliceBytes = 7864320;
  constexpr int64_t kSlabBytes = 16 * kSliceBytes;
  constexpr int64_t kElementsPerFullRow = 65536;
  constexpr int64_t kFullPagesPerSlice = 60;
  constexpr int64_t kFiaElementSpan = int64_t{1} << 32;
  constexpr int64_t kExpectedSlabs =
      kFiaElementSpan / kElementsPerFullRow / kFullPagesPerSlice;
  // The pre-bank implementation logged this Qwen run as 319 slabs at
  // 55,050,240 bytes each. Preserve that byte budget when checking the
  // mirrored layout: one new group is 16 bank slices, so 139 groups fit.
  constexpr int64_t kHistoricalArenaBytes = 17561026560;
  constexpr int64_t kExpectedProductionSlabs =
      kHistoricalArenaBytes / kSlabBytes;
  options.cache_size_in_bytes = kHistoricalArenaBytes;

  const KVCacheCapacity production_capacity =
      estimate_kv_cache_capacity(model_args, options);
  EXPECT_EQ(kExpectedProductionSlabs, 139);
  EXPECT_EQ(production_capacity.shared_slab_count(), kExpectedProductionSlabs);
  EXPECT_EQ(production_capacity.cache_size_in_bytes(),
            kExpectedProductionSlabs * kSlabBytes);
  EXPECT_LE(kExpectedProductionSlabs * kFullPagesPerSlice * kElementsPerFullRow,
            kFiaElementSpan);

  options.cache_size_in_bytes = int64_t{256} << 30;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  // The 16 Full layers form 16 mirrored banks. Each bank exposes 60 native
  // Full pages per 7.5 MiB slice, so 1092 groups are the largest FIA-safe
  // arena before a 32-bit element offset reaches 2^32.
  EXPECT_EQ(kExpectedSlabs, 1092);
  EXPECT_EQ(capacity.shared_slab_count(), kExpectedSlabs);
  EXPECT_EQ(capacity.shared_slot_bytes(), kSlabBytes);
  EXPECT_EQ(capacity.shared_reserved_slab_count(), 2);
  EXPECT_EQ(capacity.shared_min_slab_count(), 7);
  EXPECT_EQ(capacity.cache_size_in_bytes(), kExpectedSlabs * kSlabBytes);
  EXPECT_EQ(capacity.num_full_attention_layers(), 16);
  EXPECT_EQ(capacity.num_linear_attention_layers(), 48);

  StaticKVLayoutSpec spec;
  spec.num_slabs = static_cast<size_t>(kExpectedSlabs);
  spec.full_row_bytes = 131072;
  spec.conv_row_bytes = 71680;
  spec.ssm_row_bytes = 1572864;
  spec.checkpoint_stride = 5;
  spec.dtype = torch::kBFloat16;
  spec.ssm_dtype = torch::kFloat32;
  for (int64_t layer = 0; layer < 64; ++layer) {
    if ((layer + 1) % 4 == 0) {
      spec.full_layer_ids.emplace_back(layer);
    } else {
      spec.linear_layer_ids.emplace_back(layer);
    }
  }
  const StaticKVLayout layout(std::move(spec));
  EXPECT_EQ(layout.bank_count(), 16u);
  EXPECT_EQ(layout.full_layers_per_bank(), 1u);
  EXPECT_EQ(layout.linear_layers_per_bank(), 3u);
  EXPECT_EQ(layout.slice_bytes(), static_cast<size_t>(kSliceBytes));
  EXPECT_EQ(layout.slab_bytes(), static_cast<size_t>(kSlabBytes));
  EXPECT_EQ(layout.full_pages_per_slab(),
            static_cast<size_t>(kFullPagesPerSlice));
  EXPECT_EQ(layout.max_slab_count(), static_cast<size_t>(kExpectedSlabs));
}

TEST(KVCacheEstimationTest, SharedStaticRejectsQuantizedFullPageGeometry) {
  ModelArgs model_args = make_linear_attention_args();
  model_args.linear_value_head_dim(4).mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.kv_cache_dtype = "fp8_e4m3";

  EXPECT_DEATH((void)estimate_kv_cache_capacity(model_args, options),
               "requires model-dtype Full KV rows");
}

TEST(KVCacheEstimationTest, SharedStaticFlagPreservesDefaultSeparateBudgets) {
  ModelArgs model_args = make_linear_attention_args();
  KVCacheEstimateOptions options = make_linear_attention_options();
  ASSERT_FALSE(options.enable_shared_kv_cache);

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.shared_slot_bytes(), 0);
  EXPECT_EQ(capacity.num_linear_state_blocks(), 10);
  EXPECT_EQ(capacity.linear_cache_size_in_bytes(), 5120);
  EXPECT_EQ(capacity.n_blocks(), 254);
}

TEST(KVCacheEstimationTest, SharedStaticReservesEveryMtpCheckpoint) {
  ModelArgs model_args = make_linear_attention_args();
  model_args.model_type("qwen3_5_text")
      .linear_value_head_dim(4)
      .mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.num_speculative_tokens = 4;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  StaticKVLayoutSpec spec;
  spec.dtype = torch::kFloat16;
  spec.ssm_dtype = torch::kFloat32;
  spec.full_row_bytes = 1024;
  spec.conv_row_bytes = 288;
  spec.ssm_row_bytes = 128;
  spec.checkpoint_stride = 5;
  spec.full_layer_ids = {1, 3};
  spec.linear_layer_ids = {0, 2};
  const StaticKVLayout layout(std::move(spec));
  EXPECT_EQ(capacity.linear_conv_state_len(), 6);
  EXPECT_EQ(capacity.linear_ssm_checkpoint_stride(), 5);
  EXPECT_EQ(capacity.shared_slot_bytes(), layout.slab_bytes());
  EXPECT_EQ(capacity.shared_reserved_slab_count(), layout.num_reserved_slabs());
  EXPECT_EQ(capacity.n_blocks(), capacity.num_linear_state_blocks());
  EXPECT_LE(capacity.cache_size_in_bytes(), options.cache_size_in_bytes);
}

TEST_F(SharedStaticRuntimeEstimationTest, FullOnlyDraftKeepsDenseKvRows) {
  ModelArgs model_args = make_standard_args();
  model_args.model_type("qwen3_5_mtp")
      .n_layers(1)
      .num_nextn_predict_layers(1)
      .layer_types({"full_attention"});
  runtime::Options options;
  options.block_size(16)
      .cache_namespace(/*cache_namespace=*/CacheNamespace::SPEC_DRAFT)
      .speculative_algorithm("mtp")
      .num_speculative_tokens(4);
  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.virtual_memory_cache_size = 1024 * 1024;

  const KVCacheCapacity capacity =
      KVCacheEstimator(model_args).estimate(options, context);

  EXPECT_EQ(capacity.shared_slot_bytes(), 0);
  EXPECT_EQ(capacity.num_full_attention_layers(), 1);
  EXPECT_EQ(capacity.num_linear_attention_layers(), 0);
  EXPECT_EQ(capacity.linear_cache_size_in_bytes(), 0);
  EXPECT_EQ(capacity.n_blocks(), 256);
}

TEST(KVCacheEstimationTest, SharedStaticPlanPlacesDraftInsideArenaBudget) {
  ModelArgs target_args = make_linear_attention_args();
  target_args.linear_value_head_dim(4).mamba_ssm_dtype("float32");
  KVCacheEstimateOptions target_options = make_linear_attention_options();
  target_options.enable_shared_kv_cache = true;
  const KVCacheCapacity target =
      estimate_kv_cache_capacity(target_args, target_options);
  ModelArgs draft_args = make_standard_args();
  draft_args.n_layers(2);
  const KVCacheCapacity draft =
      estimate_kv_cache_capacity(draft_args, make_estimate_options());

  const KVCacheCapacity plan = plan_shared_static_kv_cache(target, draft);

  EXPECT_EQ(plan.shared_draft_layers(), 2);
  EXPECT_EQ(plan.shared_slot_bytes(), 8192);
  EXPECT_EQ(plan.shared_slab_count(), 128);
  EXPECT_EQ(plan.n_blocks(), plan.num_linear_state_blocks());
  EXPECT_EQ(plan.cache_size_in_bytes(), 1024 * 1024);
}

TEST(KVCacheEstimationTest, SharedStaticDraftPlanRequiresOneHybridWorkingSet) {
  ModelArgs target_args = make_linear_attention_args();
  target_args.linear_value_head_dim(4).mamba_ssm_dtype("float32");
  KVCacheEstimateOptions target_options = make_linear_attention_options();
  target_options.enable_shared_kv_cache = true;
  target_options.cache_size_in_bytes = 5 * 4096;
  const KVCacheCapacity target =
      estimate_kv_cache_capacity(target_args, target_options);
  ModelArgs draft_args = make_standard_args();
  draft_args.n_layers(2);
  const KVCacheCapacity draft =
      estimate_kv_cache_capacity(draft_args, make_estimate_options());

  EXPECT_DEATH((void)plan_shared_static_kv_cache(target, draft),
               "budget cannot fit one hybrid sequence");
}

TEST(KVCacheEstimationTest, SharedStaticDraftRejectsMismatchedFullRows) {
  ModelArgs target_args = make_linear_attention_args();
  target_args.linear_value_head_dim(4).mamba_ssm_dtype("float32");
  KVCacheEstimateOptions target_options = make_linear_attention_options();
  target_options.enable_shared_kv_cache = true;
  const KVCacheCapacity target =
      estimate_kv_cache_capacity(target_args, target_options);
  ModelArgs draft_args = make_standard_args();
  draft_args.head_dim(32).n_layers(1);
  const KVCacheCapacity draft =
      estimate_kv_cache_capacity(draft_args, make_estimate_options());

  EXPECT_DEATH((void)plan_shared_static_kv_cache(target, draft),
               "requires the target Full row geometry");
}

TEST(KVCacheEstimationTest, SharedStaticQwen38DraftSharesAllBanksWithGdn) {
  ModelArgs target_args = make_linear_attention_args(/*head_dim=*/256);
  target_args.model_type("qwen3_5_text")
      .n_layers(64)
      .n_heads(24)
      .n_kv_heads(4)
      .full_attention_interval(4)
      .linear_num_key_heads(16)
      .linear_num_value_heads(48)
      .linear_key_head_dim(128)
      .linear_value_head_dim(128)
      .linear_conv_kernel_dim(4)
      .mamba_ssm_dtype("float32");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.enable_shared_kv_cache = true;
  options.dtype = torch::kBFloat16;
  options.world_size = 2;
  options.block_size = 128;
  options.n_local_kv_heads = 2;
  options.n_local_linear_k_heads = 8;
  options.n_local_linear_v_heads = 24;
  options.num_speculative_tokens = 4;
  options.cache_size_in_bytes = 18710000000;
  const KVCacheCapacity target =
      estimate_kv_cache_capacity(target_args, options);
  ModelArgs draft_args = make_standard_args();
  draft_args.n_layers(1).head_dim(256).n_heads(24).n_kv_heads(4);
  KVCacheEstimateOptions draft_options = options;
  draft_options.enable_shared_kv_cache = false;
  const KVCacheCapacity draft =
      estimate_kv_cache_capacity(draft_args, draft_options);

  const KVCacheCapacity plan = plan_shared_static_kv_cache(target, draft);

  EXPECT_EQ(plan.shared_slot_bytes(), 17 * 7864320);
  EXPECT_EQ(plan.shared_slab_count(), 139);
  EXPECT_EQ(plan.shared_draft_layers(), 1);
  EXPECT_EQ(plan.cache_size_in_bytes(), int64_t{18583388160});
}

TEST(KVCacheEstimationTest, MultimodalRuntimeReservesMtpCheckpoints) {
  ModelArgs model_args = make_linear_attention_args();
  model_args.model_type("qwen3_5");
  runtime::Options runtime_options;
  runtime_options.block_size(16)
      .max_seqs_per_batch(8)
      .max_linear_state_cache_slots(16)
      .num_speculative_tokens(4);

  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.world_size = 1;
  context.virtual_memory_cache_size = 1024 * 1024;
  model_args.supports_multimodal(/*value=*/true);

  const KVCacheCapacity capacity =
      KVCacheEstimator(model_args).estimate(runtime_options, context);

  EXPECT_EQ(capacity.linear_ssm_checkpoint_stride(), 5);
  EXPECT_EQ(capacity.linear_conv_state_len(), 6);

  runtime_options.num_speculative_tokens(0);
  const KVCacheCapacity without_mtp =
      KVCacheEstimator(model_args).estimate(runtime_options, context);
  EXPECT_EQ(without_mtp.linear_ssm_checkpoint_stride(), 1);
  EXPECT_EQ(without_mtp.linear_conv_state_len(), 2);
}

#if defined(USE_MLU)
TEST(KVCacheEstimationTest, KPoolReservesSpeculativeTailWithRequestState) {
  ModelArgs args = make_linear_attention_args();
  args.index_n_heads(1).index_head_dim(16).index_kpool(4).index_kpool_compress(
      true);
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.dtype = torch::kBFloat16;
  options.num_speculative_tokens = 5;
  const KVCacheCapacity capacity = estimate_kv_cache_capacity(args, options);
  // Two recurrent layers and two indexer layers. Each tail keeps K + W
  // BF16 key/gate rows; W includes the verify base token and prelaunch room.
  EXPECT_EQ(capacity.num_linear_state_blocks(), 10);
  EXPECT_EQ(capacity.linear_cache_size_in_bytes(), 25600);
  EXPECT_EQ(
      capacity.num_linear_attention_layers() * capacity.linear_slot_size(),
      512);
  EXPECT_EQ(capacity.num_indexer_layers() * capacity.kpool_tail_slot_size(),
            2048);
  EXPECT_EQ(capacity.kpool_tail_len(), 16);
  EXPECT_LE(capacity.n_blocks() * 16 * (2 * 128 + 2 * 8) +
                capacity.linear_cache_size_in_bytes(),
            options.cache_size_in_bytes);
  args.num_nextn_predict_layers(2);
  const KVCacheCapacity speculative = estimate_kv_cache_capacity(args, options);
  EXPECT_EQ(speculative.num_full_attention_layers(), 2);
  EXPECT_EQ(speculative.num_indexer_layers(), 2);
  EXPECT_EQ(speculative.linear_cache_size_in_bytes(),
            capacity.linear_cache_size_in_bytes());
  EXPECT_EQ(speculative.n_blocks(), capacity.n_blocks());
}
#endif

TEST(KVCacheEstimationTest, SharedKPoolPlanAlignsStateBeforeBudgeting) {
  // Supply the compressed-tail layout directly: backend estimators select
  // different layouts, while the shared planner operates on capacities.
  KVCacheCapacity target_cap;
  target_cap.kpool_layout(KPoolCacheLayout::COMPRESSED_WITH_TAIL)
      .block_size(32)
      .n_layers(2)
      .num_full_attention_layers(2)
      .num_indexer_layers(2)
      .slot_size(64)
      .index_slot_size(16)
      .index_block_bytes(512)
      .num_linear_state_blocks(4)
      .kpool_tail_len(16)
      .kpool_tail_slot_size(2048)
      .linear_cache_size_in_bytes(16384)
      .cache_size_in_bytes(65536);

  for (const int32_t draft_kpool : {4, 32}) {
    for (const int64_t draft_slots : {3, 5}) {
      SCOPED_TRACE(::testing::Message() << "draft_kpool=" << draft_kpool
                                        << ", draft_slots=" << draft_slots);
      ModelArgs draft_args;
      draft_args.model_type("glm5_next_mtp")
          .n_layers(1)
          .n_heads(1)
          .head_dim(32)
          .index_n_heads(1)
          .index_head_dim(64)
          .index_kpool(draft_kpool)
          .index_kpool_compress(true);
      CacheLayoutOptions layout_options;
      layout_options.dtype = torch::kBFloat16;
      layout_options.block_size = 32;
      layout_options.kpool_layout = KPoolCacheLayout::COMPRESSED_WITH_TAIL;
      KVCacheCapacity draft_cap;
      draft_cap.model_layout(
          std::make_shared<ModelCacheLayout>(draft_args, layout_options));
      draft_cap.kpool_layout(KPoolCacheLayout::COMPRESSED_WITH_TAIL)
          .block_size(32)
          .n_layers(1)
          .num_full_attention_layers(1)
          .num_indexer_layers(1)
          .slot_size(128)
          .index_slot_size(draft_kpool == 4 ? 32 : 4)
          .index_block_bytes(draft_kpool == 4 ? 1024 : 128)
          .num_linear_state_blocks(draft_slots)
          .kpool_tail_len(draft_kpool)
          .kpool_tail_slot_size(draft_kpool == 4 ? 1024 : 8192)
          .linear_cache_size_in_bytes(draft_slots *
                                      (draft_kpool == 4 ? 1024 : 8192))
          .cache_size_in_bytes(131072);
      const KVCacheCapacity plan =
          plan_shared_kpool(target_cap, draft_cap, draft_args);

      EXPECT_EQ(plan.n_blocks(), draft_kpool == 4 ? 3 : 1);
      EXPECT_EQ(plan.cache_size_in_bytes(), 65536);
    }
  }
}

TEST(KVCacheEstimationTest, SharedKPoolPlanRejectsInsufficientMemory) {
  ModelArgs draft_args;
  draft_args.model_type("glm5_next_mtp")
      .n_layers(1)
      .n_heads(1)
      .head_dim(16)
      .index_n_heads(1)
      .index_kpool(4)
      .index_head_dim(16)
      .index_kpool_compress(true);
  CacheLayoutOptions layout_options;
  layout_options.dtype = torch::kBFloat16;
  layout_options.block_size = 16;
  layout_options.kpool_layout = KPoolCacheLayout::COMPRESSED_WITH_TAIL;
  KVCacheCapacity capacity;
  capacity.model_layout(
      std::make_shared<ModelCacheLayout>(draft_args, layout_options));
  capacity.block_size(16)
      .slot_size(64)
      .index_slot_size(8)
      .index_block_bytes(128)
      .num_full_attention_layers(1)
      .num_indexer_layers(1)
      .num_linear_state_blocks(5)
      .kpool_tail_len(16)
      .kpool_tail_slot_size(1024)
      .linear_cache_size_in_bytes(5120)
      .cache_size_in_bytes(10240);
  EXPECT_DEATH(plan_shared_kpool(capacity, capacity, draft_args),
               "target and draft KPool request state");
  capacity.cache_size_in_bytes(10241);
  EXPECT_DEATH(plan_shared_kpool(capacity, capacity, draft_args),
               "no memory for a shared KPool block");
}

TEST(KVCacheEstimationTest, LinearStateCapacityVariants) {
  struct TestCase {
    const char* name;
    int64_t head_dim;
    int64_t cache_size_in_bytes;
    int64_t block_size;
    int64_t n_local_kv_heads;
    int64_t max_seqs_per_batch;
    int64_t max_concurrent_requests;
    InstanceRole instance_role;
    bool enable_prefix_cache;
    int64_t max_linear_state_cache_slots;
    int64_t expected_num_linear_state_blocks;
    int64_t min_num_linear_state_blocks;
  };

  const std::vector<TestCase> test_cases = {
      {"PrefixCacheGrowsLinearStateCheckpointPool",
       /*head_dim=*/16,
       /*cache_size_in_bytes=*/64LL << 30,
       /*block_size=*/16,
       /*n_local_kv_heads=*/2,
       /*max_seqs_per_batch=*/200,
       /*max_concurrent_requests=*/0,
       /*instance_role=*/InstanceRole::DEFAULT,
       /*enable_prefix_cache=*/true,
       /*max_linear_state_cache_slots=*/0,
       /*expected_num_linear_state_blocks=*/-1,
       /*min_num_linear_state_blocks=*/202},
      {"PrefixCacheUsesLinearStateMemoryRatio",
       /*head_dim=*/1,
       /*cache_size_in_bytes=*/1024 * 1024,
       /*block_size=*/1,
       /*n_local_kv_heads=*/1,
       /*max_seqs_per_batch=*/8,
       /*max_concurrent_requests=*/0,
       /*instance_role=*/InstanceRole::DEFAULT,
       /*enable_prefix_cache=*/true,
       /*max_linear_state_cache_slots=*/0,
       /*expected_num_linear_state_blocks=*/970,
       /*min_num_linear_state_blocks=*/-1},
      {"NoPrefixCacheBoundsLinearStateByConcurrentSequences",
       /*head_dim=*/16,
       /*cache_size_in_bytes=*/1024 * 1024,
       /*block_size=*/16,
       /*n_local_kv_heads=*/2,
       /*max_seqs_per_batch=*/8,
       /*max_concurrent_requests=*/0,
       /*instance_role=*/InstanceRole::DEFAULT,
       /*enable_prefix_cache=*/false,
       /*max_linear_state_cache_slots=*/0,
       /*expected_num_linear_state_blocks=*/10,
       /*min_num_linear_state_blocks=*/-1},
      {"NoPrefixCacheDecodeUsesSingleSlotPerSequence",
       /*head_dim=*/16,
       /*cache_size_in_bytes=*/1024 * 1024,
       /*block_size=*/16,
       /*n_local_kv_heads=*/2,
       /*max_seqs_per_batch=*/8,
       /*max_concurrent_requests=*/0,
       /*instance_role=*/InstanceRole::DECODE,
       /*enable_prefix_cache=*/false,
       /*max_linear_state_cache_slots=*/0,
       /*expected_num_linear_state_blocks=*/10,
       /*min_num_linear_state_blocks=*/-1},
      {"ConcurrencyLimitBoundsLinearStateSeats",
       /*head_dim=*/16,
       /*cache_size_in_bytes=*/1024 * 1024,
       /*block_size=*/16,
       /*n_local_kv_heads=*/2,
       /*max_seqs_per_batch=*/64,
       /*max_concurrent_requests=*/4,
       /*instance_role=*/InstanceRole::DEFAULT,
       /*enable_prefix_cache=*/false,
       /*max_linear_state_cache_slots=*/0,
       /*expected_num_linear_state_blocks=*/6,
       /*min_num_linear_state_blocks=*/-1},
      {"NoPrefixCacheCapsLinearStateBlocksByBudget",
       /*head_dim=*/16,
       /*cache_size_in_bytes=*/1024 * 1024,
       /*block_size=*/16,
       /*n_local_kv_heads=*/2,
       /*max_seqs_per_batch=*/100000,
       /*max_concurrent_requests=*/0,
       /*instance_role=*/InstanceRole::DEFAULT,
       /*enable_prefix_cache=*/false,
       /*max_linear_state_cache_slots=*/0,
       /*expected_num_linear_state_blocks=*/229,
       /*min_num_linear_state_blocks=*/-1},
      {"UnboundedConcurrencyUsesPhysicalLinearStateCap",
       /*head_dim=*/16,
       /*cache_size_in_bytes=*/1024 * 1024,
       /*block_size=*/16,
       /*n_local_kv_heads=*/2,
       /*max_seqs_per_batch=*/0,
       /*max_concurrent_requests=*/0,
       /*instance_role=*/InstanceRole::DEFAULT,
       /*enable_prefix_cache=*/false,
       /*max_linear_state_cache_slots=*/0,
       /*expected_num_linear_state_blocks=*/229,
       /*min_num_linear_state_blocks=*/-1},
      {"ExplicitLinearStateSlotsOverrideAutoSizing",
       /*head_dim=*/16,
       /*cache_size_in_bytes=*/64LL << 30,
       /*block_size=*/16,
       /*n_local_kv_heads=*/2,
       /*max_seqs_per_batch=*/200,
       /*max_concurrent_requests=*/0,
       /*instance_role=*/InstanceRole::DEFAULT,
       /*enable_prefix_cache=*/true,
       /*max_linear_state_cache_slots=*/32,
       /*expected_num_linear_state_blocks=*/34,
       /*min_num_linear_state_blocks=*/-1},
      {"ExplicitLinearStateSlotsOverrideBoundedSizing",
       /*head_dim=*/16,
       /*cache_size_in_bytes=*/64LL << 30,
       /*block_size=*/16,
       /*n_local_kv_heads=*/2,
       /*max_seqs_per_batch=*/200,
       /*max_concurrent_requests=*/0,
       /*instance_role=*/InstanceRole::DEFAULT,
       /*enable_prefix_cache=*/false,
       /*max_linear_state_cache_slots=*/32,
       /*expected_num_linear_state_blocks=*/34,
       /*min_num_linear_state_blocks=*/-1},
  };

  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.name);
    ModelArgs model_args = make_linear_attention_args(test_case.head_dim);
    KVCacheEstimateOptions options = make_linear_attention_options();
    options.cache_size_in_bytes = test_case.cache_size_in_bytes;
    options.block_size = test_case.block_size;
    options.n_local_kv_heads = test_case.n_local_kv_heads;
    options.max_seqs_per_batch = test_case.max_seqs_per_batch;
    options.max_concurrent_requests = test_case.max_concurrent_requests;
    options.instance_role = test_case.instance_role;
    options.enable_prefix_cache = test_case.enable_prefix_cache;
    options.max_linear_state_cache_slots =
        test_case.max_linear_state_cache_slots;

    KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

    if (test_case.expected_num_linear_state_blocks >= 0) {
      EXPECT_EQ(capacity.num_linear_state_blocks(),
                test_case.expected_num_linear_state_blocks);
    }
    if (test_case.min_num_linear_state_blocks >= 0) {
      EXPECT_GT(capacity.num_linear_state_blocks(),
                test_case.min_num_linear_state_blocks);
    }
    EXPECT_GT(capacity.n_blocks(), 0);
    EXPECT_LE(capacity.linear_cache_size_in_bytes(),
              test_case.cache_size_in_bytes);
  }
}

TEST(KVCacheEstimationTest, InstanceConcurrencyLimitBoundsLinearStateCapacity) {
  ModelArgs model_args = make_linear_attention_args();
  Options options;
  options.block_size(16).max_seqs_per_batch(8).enable_prefix_cache(false);
  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.virtual_memory_cache_size = 1024 * 1024;

  auto& config = ServiceConfig::get_instance();
  const int32_t previous_limit = config.max_concurrent_requests();
  ScopeGuard restore([&] { config.max_concurrent_requests(previous_limit); });
  config.max_concurrent_requests(1);
  for (const int32_t limit : {0, 4, 16}) {
    SCOPED_TRACE(limit);
    options.max_concurrent_requests(limit);
    const KVCacheCapacity capacity =
        KVCacheEstimator(model_args)
            .estimate(create_runtime_options(options, {}), context);

    EXPECT_EQ(capacity.num_linear_state_blocks(), limit == 4 ? 6 : 10);
    EXPECT_GT(capacity.n_blocks(), 0);
  }
}

TEST(KVCacheEstimationTest, CapsPhysicalLinearStateSlotsForSelectedBackend) {
  ModelArgs model_args = make_linear_attention_args(/*head_dim=*/1);
  model_args.model_type("qwen3_5");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.cache_size_in_bytes = 64LL << 30;
  options.enable_prefix_cache = true;

  KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

  EXPECT_GT(capacity.num_linear_state_blocks(), 1024);
  options.linear_state_cache_block_limit = 1024;
  capacity = estimate_kv_cache_capacity(model_args, options);
  EXPECT_EQ(capacity.num_linear_state_blocks(), 1024);
}

TEST(KVCacheEstimationTest, RejectsExplicitSlotsBeyondSelectedBackendLimit) {
  ModelArgs model_args = make_linear_attention_args(/*head_dim=*/1);
  model_args.model_type("qwen3_5");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.cache_size_in_bytes = 64LL << 30;
  options.enable_prefix_cache = true;
  options.max_linear_state_cache_slots = 1023;
  options.linear_state_cache_block_limit = 1024;

  EXPECT_DEATH(
      (void)estimate_kv_cache_capacity(model_args, options),
      "Selected backend supports at most 1024 physical linear-state slots");
}

TEST(KVCacheEstimationTest, Qwen35MtpExpandsConvStateLen) {
  ModelArgs model_args = make_standard_args();
  model_args.model_type("qwen3_5")
      .full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3);
  KVCacheEstimateOptions options = make_estimate_options();
  options.n_local_linear_k_heads = 2;
  options.n_local_linear_v_heads = 2;
  options.num_speculative_tokens = 1;

  KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.linear_conv_state_len(), 3);
  EXPECT_EQ(capacity.linear_ssm_checkpoint_stride(), 2);
  EXPECT_EQ(capacity.linear_slot_size(), 448);
  EXPECT_EQ(capacity.linear_cache_size_in_bytes(), 8960);
}

TEST(KVCacheEstimationTest, MultimodalMtpReservesPerTokenRecurrentCheckpoints) {
  ModelArgs model_args = make_standard_args();
  model_args.model_type("qwen3_5")
      .full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3);
  runtime::Options options;
  options.max_memory_utilization(1.0)
      .block_size(16)
      .max_seqs_per_batch(4)
      .max_tokens_per_batch(64)
      .max_linear_state_cache_slots(16)
      .enable_prefix_cache(false)
      .num_speculative_tokens(0);
  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.world_size = 1;
  context.worker_memory = {{256LL << 20, 256LL << 20}};
  model_args.supports_multimodal(/*value=*/true);
  const KVCacheCapacity ordinary =
      KVCacheEstimator(model_args).estimate(options, context);
  options.num_speculative_tokens(4);
  const KVCacheCapacity speculative =
      KVCacheEstimator(model_args).estimate(options, context);

  EXPECT_EQ(ordinary.linear_ssm_checkpoint_stride(), 1);
  EXPECT_EQ(speculative.linear_conv_state_len(), 6);
  EXPECT_EQ(speculative.linear_ssm_checkpoint_stride(), 5);
  EXPECT_GT(speculative.linear_cache_size_in_bytes(),
            ordinary.linear_cache_size_in_bytes());
  EXPECT_LT(speculative.n_blocks(), ordinary.n_blocks());
}

TEST_F(VirtualMemoryPrefixEstimationTest, ReservesReusableLinearStateSlots) {
  ModelArgs model_args = make_standard_args();
  model_args.model_type("qwen3_5")
      .full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3);
  runtime::Options options;
  options.block_size(16)
      .max_seqs_per_batch(4)
      .max_tokens_per_batch(64)
      .max_linear_state_cache_slots(0)
      .enable_prefix_cache(false)
      .num_speculative_tokens(0);
  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.world_size = 1;
  context.virtual_memory_cache_size = 1LL << 20;
  const KVCacheCapacity without_prefix =
      KVCacheEstimator(model_args).estimate(options, context);
  options.enable_prefix_cache(true);
  const KVCacheCapacity with_prefix =
      KVCacheEstimator(model_args).estimate(options, context);

  EXPECT_GT(with_prefix.num_linear_state_blocks(),
            without_prefix.num_linear_state_blocks());
  EXPECT_GT(with_prefix.linear_cache_size_in_bytes(),
            without_prefix.linear_cache_size_in_bytes());
  EXPECT_LT(with_prefix.n_blocks(), without_prefix.n_blocks());
}

TEST(KVCacheEstimationTest, Qwen35MtpDraftUsesFullAttentionCacheBudget) {
  ModelArgs draft_args = make_linear_attention_args();
  draft_args.model_type(/*value=*/"qwen3_5_mtp")
      .n_layers(/*value=*/2)
      .num_nextn_predict_layers(/*value=*/2)
      .full_attention_interval(/*value=*/1)
      .layer_types(/*value=*/{"full_attention", "full_attention"});
  KVCacheEstimateOptions draft_options = make_linear_attention_options();
  const KVCacheCapacity draft_capacity =
      estimate_kv_cache_capacity(draft_args, draft_options);
  EXPECT_EQ(draft_capacity.linear_cache_size_in_bytes(), 0);
  EXPECT_EQ(draft_capacity.n_blocks(), 256);
}

#if defined(USE_NPU)
TEST(KVCacheEstimationTest, QwenMtpPrefillLinearStateLayout) {
  ModelArgs args = make_linear_attention_args();
  args.model_type("qwen3_5").linear_conv_kernel_dim(4);
  auto options = make_linear_attention_options();
  options.num_speculative_tokens = 3;
  const auto mixed = estimate_kv_cache_capacity(args, options);
  options.enable_disagg_pd = true;
  options.instance_role = InstanceRole::PREFILL;
  const auto prefill = estimate_kv_cache_capacity(args, options);
  if (Platform::is_ascend950()) {
    EXPECT_EQ(prefill.linear_conv_state_len(), 3);
    EXPECT_EQ(prefill.linear_ssm_checkpoint_stride(), 1);
  } else {
    EXPECT_EQ(prefill.linear_conv_state_len(), 6);
    EXPECT_EQ(prefill.linear_ssm_checkpoint_stride(), 4);
    EXPECT_EQ(prefill.linear_slot_size(), mixed.linear_slot_size());
  }
}
#endif

TEST(KVCacheEstimationTest, GlmMtpAllocatesFrameworkCheckpointsOnlyForDecode) {
  for (const std::string& model_type : {"glm5_3_flash", "glm5_next"}) {
    ModelArgs model_args = make_standard_args();
    model_args.model_type(model_type)
        .full_attention_interval(2)
        .linear_num_key_heads(2)
        .linear_num_value_heads(2)
        .linear_key_head_dim(4)
        .linear_value_head_dim(8)
        .linear_conv_kernel_dim(3);
    KVCacheEstimateOptions options = make_estimate_options();
    options.n_local_linear_k_heads = 2;
    options.n_local_linear_v_heads = 2;
    options.num_speculative_tokens = 3;
    const KVCacheCapacity decode =
        estimate_kv_cache_capacity(model_args, options);
    EXPECT_EQ(decode.linear_conv_state_len(), 5);
    EXPECT_EQ(decode.linear_ssm_checkpoint_stride(), 4);
    options.instance_role = InstanceRole::PREFILL;
    const KVCacheCapacity prefill =
        estimate_kv_cache_capacity(model_args, options);
    EXPECT_EQ(prefill.linear_conv_state_len(), 2);
    EXPECT_EQ(prefill.linear_ssm_checkpoint_stride(), 1);
    EXPECT_GT(decode.linear_slot_size(), prefill.linear_slot_size());
  }
}

TEST(KVCacheEstimationTest, Qwen35TextMtpUsesSsmCheckpointStride) {
  ModelArgs model_args = make_standard_args();
  model_args.model_type("qwen3_5_text")
      .full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3);
  KVCacheEstimateOptions options = make_estimate_options();
  options.n_local_linear_k_heads = 2;
  options.n_local_linear_v_heads = 2;
  options.num_speculative_tokens = 1;

  KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.linear_conv_state_len(), 3);
  EXPECT_EQ(capacity.linear_ssm_checkpoint_stride(), 2);
  EXPECT_EQ(capacity.linear_slot_size(), 448);
  EXPECT_EQ(capacity.linear_cache_size_in_bytes(), 8960);
}

TEST(KVCacheEstimationTest, EstimatesDeepSeekV4Pools) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 4, 128});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes =
      2818048 + /*sixteen_additional_swa_blocks=*/16 * 90112;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;
  options.max_tokens_per_batch = 2176;

  KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.swa_count(), 35);
#if defined(USE_MLU)
  EXPECT_EQ(capacity.c4_count(), 64);
  EXPECT_EQ(capacity.c128_count(), 2);
  EXPECT_EQ(capacity.n_blocks(), 256);
#else
  EXPECT_EQ(capacity.c4_count(), 96);
  EXPECT_EQ(capacity.c128_count(), 3);
  EXPECT_EQ(capacity.n_blocks(), 384);
#endif
}

TEST(KVCacheEstimationTest, DeepSeekV4RejectsBudgetWithoutCompressedCacheUnit) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/128)
      .compress_ratios({1, 4, 128});

  constexpr int64_t kSwaCount = 7;
  constexpr int64_t kSwaBytesPerBlock =
      /*c1=*/128 * 16 * 4 +
      /*c4=*/128 * (16 * 4 + 2 * 16 * 4 * 2 + 2 * 8 * 4 * 2) +
      /*c128=*/128 * (16 * 4 + 16 * 4 * 2);
  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes =
      kSwaCount * kSwaBytesPerBlock + /*remaining_bytes=*/1;
  options.block_size = 128;
  options.max_seqs_per_batch = 1;
  options.max_tokens_per_batch = 384;
  options.max_tokens_per_chunk_for_prefill = 128;

  EXPECT_DEATH(
      estimate_kv_cache_capacity(model_args, options),
      "minimum DSV4 SWA cache leaves insufficient memory for one compressed "
      "cache unit");
}

TEST(KVCacheEstimationTest, DeepSeekV4PdPrefillUsesBatchTokenCapacity) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 4, 128});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 16 * 1024 * 1024;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;
  options.max_tokens_per_batch = 385;
  options.max_tokens_per_chunk_for_prefill = 385;
  options.enable_disagg_pd = true;
  options.instance_role = InstanceRole::PREFILL;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  // Four sequences retain three window blocks each, plus four burst blocks,
  // four per-sequence tail blocks, and two guard blocks.
  EXPECT_EQ(capacity.swa_count(), 22);
}

TEST(KVCacheEstimationTest, DeepSeekV4MixUsesBatchTokenCapacity) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 4, 128});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 16 * 1024 * 1024;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;
  options.max_tokens_per_batch = 16384;
  options.max_tokens_per_chunk_for_prefill = 385;
  options.instance_role = InstanceRole::MIX;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.swa_count(), 146);
}

TEST(KVCacheEstimationTest,
     DeepSeekV4PdPrefillWithoutChunkingUsesBatchCapacity) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 4, 128});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 16 * 1024 * 1024;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;
  options.max_tokens_per_batch = 385;
  options.max_tokens_per_chunk_for_prefill = 129;
  options.enable_chunked_prefill = false;
  options.enable_disagg_pd = true;
  options.instance_role = InstanceRole::PREFILL;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  // Chunking does not affect SWA sizing.
  EXPECT_EQ(capacity.swa_count(), 22);
}

TEST(KVCacheEstimationTest, DeepSeekV4PdDecodeUsesBatchTokenCapacity) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 4, 128});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 16 * 1024 * 1024;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;
  options.max_tokens_per_batch = 385;
  options.instance_role = InstanceRole::DECODE;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.swa_count(), 22);
}

TEST(KVCacheEstimationTest,
     DeepSeekV4PdDecodeSwaCapacityIgnoresScheduleOverlap) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/128)
      .compress_ratios({1, 4, 128});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 16 * 1024 * 1024;
  options.block_size = 128;
  options.max_seqs_per_batch = 1;
  options.max_tokens_per_batch = 385;
  options.num_speculative_tokens = 65;
  options.enable_disagg_pd = true;
  options.instance_role = InstanceRole::DECODE;

  options.enable_schedule_overlap = false;
  const KVCacheCapacity non_overlap_capacity =
      estimate_kv_cache_capacity(model_args, options);
  EXPECT_EQ(non_overlap_capacity.swa_count(), 8);

  options.enable_schedule_overlap = true;
  const KVCacheCapacity overlap_capacity =
      estimate_kv_cache_capacity(model_args, options);
  EXPECT_EQ(overlap_capacity.swa_count(), 8);
}

TEST(KVCacheEstimationTest, DeepSeekV4PrefixCacheKeepsOperationalSwaPool) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 4, 128});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 128 * 1024 * 1024;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;
  options.max_tokens_per_batch = 385;
  options.max_tokens_per_chunk_for_prefill = 385;
  options.enable_disagg_pd = true;
  options.instance_role = InstanceRole::PREFILL;
  options.enable_prefix_cache = true;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  ASSERT_GT(capacity.c128_count(), 0);
  EXPECT_EQ(capacity.c4_count(), 32 * capacity.c128_count());
  EXPECT_EQ(capacity.swa_count(), 22);
}

TEST(KVCacheEstimationTest,
     DeepSeekV4RealisticMixBudgetRetainsCompressedPools) {
  std::vector<int32_t> compress_ratios{0, 0};
  compress_ratios.reserve(43);
  for (int32_t layer_id = 2; layer_id < 43; ++layer_id) {
    compress_ratios.emplace_back(layer_id % 2 == 0 ? 4 : 128);
  }

  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(43)
      .head_dim(512)
      .index_head_dim(128)
      .sliding_window(/*value=*/128)
      .max_seq_len(1048576)
      .compress_ratios(std::move(compress_ratios));

  KVCacheEstimateOptions options;
  options.dtype = torch::kBFloat16;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = int64_t{16} * 1024 * 1024 * 1024;
  options.block_size = 128;
  options.max_seqs_per_batch = 10;
  options.max_tokens_per_batch = 10240;
  options.max_tokens_per_chunk_for_prefill = 2048;
  options.enable_prefix_cache = true;
  options.instance_role = InstanceRole::MIX;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.swa_count(), 102);
  EXPECT_GT(capacity.c4_count(), 0);
  EXPECT_GT(capacity.c128_count(), 0);
  EXPECT_EQ(capacity.c4_count(), 32 * capacity.c128_count());
}

TEST(KVCacheEstimationTest,
     DeepSeekV4PdPrefillFairBudgetKeepsPrefixCachePublishUnit) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 4, 128});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 64 * 1024 * 1024;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;
  options.max_tokens_per_batch = 16384;
  options.max_tokens_per_chunk_for_prefill = 4096;
  options.enable_chunked_prefill = true;
  options.enable_prefix_cache = true;
  options.enable_dp_fair_token_budget = true;
  options.dp_size = 4;
  options.enable_disagg_pd = true;
  options.instance_role = InstanceRole::PREFILL;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.swa_count(), 146);

  KVCacheEstimateOptions no_prefix_options = options;
  no_prefix_options.enable_prefix_cache = false;
  const KVCacheCapacity no_prefix_capacity =
      estimate_kv_cache_capacity(model_args, no_prefix_options);
  EXPECT_EQ(no_prefix_capacity.swa_count(), 50);
}

TEST(KVCacheEstimationTest, InstancePrefillSettingsControlSwaBurstReservation) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 4, 128});
  Options options;
  options.block_size(128)
      .max_seqs_per_batch(4)
      .max_tokens_per_batch(16384)
      .max_tokens_per_chunk_for_prefill(4096)
      .enable_chunked_prefill(true)
      .enable_prefix_cache(false)
      .enable_disagg_pd(true)
      .instance_role(InstanceRole::PREFILL)
      .dp_size(4);
  KVCacheEstimateContext context;
  context.dtype = torch::kFloat32;
  context.virtual_memory_cache_size = 64 * 1024 * 1024;

  const SchedulerConfig saved_config = SchedulerConfig::get_instance();
  for (const bool fair : {false, true}) {
    SchedulerConfig::get_instance().enable_dp_fair_token_budget(!fair);
    options.enable_dp_fair_token_budget(fair);
    const runtime::Options runtime_options =
        create_runtime_options(options, {});
    const KVCacheCapacity capacity =
        KVCacheEstimator(model_args).estimate(runtime_options, context);
    EXPECT_EQ(capacity.swa_count(), fair ? 50 : 146);

    ModelArgs multimodal_args = model_args;
    multimodal_args.supports_multimodal(/*value=*/true);
    const KVCacheCapacity multimodal =
        KVCacheEstimator(multimodal_args).estimate(runtime_options, context);
    EXPECT_EQ(multimodal.swa_count(), capacity.swa_count());
  }
  options.max_tokens_per_chunk_for_prefill(-1);
  const KVCacheCapacity automatic_capacity =
      KVCacheEstimator(model_args)
          .estimate(create_runtime_options(options, {}), context);
  EXPECT_EQ(automatic_capacity.swa_count(), 146);
  options.max_tokens_per_chunk_for_prefill(4096).enable_chunked_prefill(false);
  const KVCacheCapacity full_prefill_capacity =
      KVCacheEstimator(model_args)
          .estimate(create_runtime_options(options, {}), context);
  EXPECT_EQ(full_prefill_capacity.swa_count(), 146);
  SchedulerConfig::get_instance() = saved_config;
}

TEST(KVCacheEstimationTest, DeepSeekV4DecodeKeepsOperationalSwaPool) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 4, 128});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 128 * 1024 * 1024;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;
  options.max_tokens_per_batch = 385;
  options.enable_disagg_pd = true;
  options.instance_role = InstanceRole::DECODE;
  options.enable_prefix_cache = true;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.swa_count(), 22);
  EXPECT_GT(capacity.c128_count(), 0);
}

TEST(KVCacheEstimationTest, DeepSeekV4SwaOnlyPrefixKeepsOperationalSwaPool) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4_dspark")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 1, 1});

  constexpr int64_t kSwaBytesPerBlock = 3 * 128 * 16 * 4;
  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 43 * kSwaBytesPerBlock;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;
  options.max_tokens_per_batch = 385;
  options.max_tokens_per_chunk_for_prefill = 385;
  options.enable_disagg_pd = true;
  options.instance_role = InstanceRole::PREFILL;
  options.enable_prefix_cache = true;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.swa_count(), 22);
  EXPECT_EQ(capacity.c4_count(), 0);
  EXPECT_EQ(capacity.c128_count(), 0);
}

TEST(KVCacheEstimationTest, EstimatesDeepSeekV4DSparkSwaPool) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4_dspark")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 1, 1});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 2818048;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;
  options.max_tokens_per_batch = 2176;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.swa_count(), 35);
  EXPECT_EQ(capacity.c4_count(), 0);
  EXPECT_EQ(capacity.c128_count(), 0);
  EXPECT_EQ(capacity.n_blocks(), 1);
}

TEST(KVCacheEstimationTest,
     DeepSeekV4SpeculativeBudgetIncludesDSparkDraftSwaPool) {
  ModelArgs target_args;
  target_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 4, 128});
  ModelArgs draft_args;
  draft_args.model_type("deepseek_v4_dspark")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/257)
      .compress_ratios({1, 1, 1});

  KVCacheEstimateOptions target_options;
  target_options.dtype = torch::kFloat32;
  target_options.kv_cache_dtype = "auto";
  const DeepSeekV4CachePolicy cache_policy =
      get_dsv4_cache_policy(target_options.dtype);
  const int64_t scale_bytes =
      cache_policy.has_indexer_cache_scale ? cache_policy.scale_dtype_size : 0;
  const int64_t c4_block_bytes =
      128 * (16 * 4 + 8 * cache_policy.index_dtype_size + scale_bytes);
  const int64_t c128_block_bytes = 128 * 16 * 4;
  const int64_t compressed_unit_bytes = 32 * c4_block_bytes + c128_block_bytes;
  constexpr int64_t kTargetSwaBytes = 35 * 90112;
  constexpr int64_t kDraftSwaBytes =
      /*layers=*/3 * /*swa_count=*/35 * /*block_size=*/128 *
      /*head_dim=*/16 * /*float32_bytes=*/4;
  // Reserve both SWA pools and exactly two compressed units for either
  // the model-dtype indexer cache or the quantized indexer cache with scales.
  target_options.cache_size_in_bytes =
      kTargetSwaBytes + kDraftSwaBytes + 2 * compressed_unit_bytes;
  target_options.block_size = 128;
  target_options.max_seqs_per_batch = 4;
  target_options.max_tokens_per_batch = 2176;
  KVCacheEstimateOptions draft_options = target_options;

  const KVCacheCapacity target_only_capacity =
      estimate_kv_cache_capacity(target_args, target_options);

  target_options.draft_model_args = &draft_args;
  target_options.draft_options = &draft_options;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(target_args, target_options);

  EXPECT_LE(capacity.cache_size_in_bytes() + kDraftSwaBytes,
            target_options.cache_size_in_bytes);
  EXPECT_EQ(capacity.swa_count(), 35);
  EXPECT_EQ(capacity.c4_count(), 64);
  EXPECT_EQ(capacity.c128_count(), 2);
  EXPECT_EQ(capacity.swa_count(), target_only_capacity.swa_count());
  EXPECT_EQ(capacity.c4_count() + 64, target_only_capacity.c4_count());
  EXPECT_EQ(capacity.c128_count() + 2, target_only_capacity.c128_count());
  EXPECT_LT(capacity.n_blocks(), target_only_capacity.n_blocks());
}

#if defined(USE_CUDA)
TEST(KVCacheEstimationTest, PhysicalHeadWidthControlsCacheBudget) {
  ModelArgs model_args = make_standard_args();
  model_args.head_dim(/*value=*/96)
      .n_heads(/*value=*/8)
      .n_kv_heads(/*value=*/4);
  runtime::Options runtime_options;
  runtime_options.block_size(/*value=*/16).model_impl(/*value=*/"python");
  KVCacheEstimateContext context;
  context.dtype = torch::kBFloat16;
  context.world_size = 2;
  context.virtual_memory_cache_size = 1024 * 1024;

  const KVCacheCapacity capacity =
      KVCacheEstimator(model_args).estimate(runtime_options, context);

  EXPECT_EQ(capacity.slot_size(), 2 * 2 * 128 * 2);
  EXPECT_EQ(model_args.head_dim(), 96);
}
#endif

TEST_P(DcpIndexerEstimationTest, RuntimeDtypeControlsCapacityAndScaleLayout) {
  KVCacheConfig& config = KVCacheConfig::get_instance();
  const std::string previous_dtype = config.indexer_cache_dtype();
  ScopeGuard restore_config(
      [&] { config.indexer_cache_dtype(previous_dtype); });

  ModelArgs model_args = make_standard_args();
  model_args.index_n_heads(1).index_head_dim(16);
  Options ordinary_options;
  ordinary_options.block_size(/*value=*/16)
      .indexer_cache_dtype(/*value=*/"auto")
      .kv_split_size(GetParam())
      .cp_size(/*value=*/4);
  Options quantized_options = ordinary_options;
  quantized_options.indexer_cache_dtype(/*value=*/"int8");
  KVCacheEstimateContext context;
  context.dtype = torch::kFloat16;
  context.world_size = 1;
  context.virtual_memory_cache_size = 1024 * 1024;

  for (const bool global_quantized : {false, true}) {
    SCOPED_TRACE(global_quantized);
    config.indexer_cache_dtype(global_quantized ? "auto" : "int8");
    ParallelConfig::get_instance().kv_split_size(8).cp_size(8);
    const runtime::Options ordinary_runtime =
        create_runtime_options(ordinary_options, {});
    const runtime::Options quantized_runtime =
        create_runtime_options(quantized_options, {});
    config.indexer_cache_dtype(global_quantized ? "int8" : "auto");
    const KVCacheCapacity ordinary =
        KVCacheEstimator(model_args).estimate(ordinary_runtime, context);
    const KVCacheCapacity quantized =
        KVCacheEstimator(model_args).estimate(quantized_runtime, context);
    EXPECT_EQ(ordinary.index_slot_size(), 32 * expected_factor());
    EXPECT_EQ(ordinary.kv_split_size(), effective_kv_split_size());
    EXPECT_EQ(quantized.index_slot_size(),
              (16 + kInt8IndexScaleBytes) * expected_factor());
    EXPECT_EQ(quantized.slot_size(), ordinary.slot_size());
    EXPECT_GT(quantized.n_blocks(), ordinary.n_blocks());
    const KVCacheShape ordinary_shape(ordinary, model_args, /*world_size=*/1);
    const KVCacheShape quantized_shape(quantized, model_args, /*world_size=*/1);
    EXPECT_FALSE(ordinary_shape.has_index_cache_scale_shape());
    EXPECT_TRUE(quantized_shape.has_index_cache_scale_shape());
    EXPECT_EQ(config.indexer_cache_dtype(), global_quantized ? "int8" : "auto");
  }
}

TEST_P(DcpIndexerEstimationTest, IncludesAllIndexerBytes) {
  ModelArgs model_args = make_standard_args();
  model_args.index_n_heads(1).index_head_dim(16);
  KVCacheEstimateOptions options = make_estimate_options();
  options.kv_split_size = effective_kv_split_size();
  options.indexer_cache_dtype = "auto";
  const KVCacheCapacity ordinary =
      estimate_kv_cache_capacity(model_args, options);
  EXPECT_EQ(ordinary.index_slot_size(), 32 * expected_factor());

  options.indexer_cache_dtype = "int8";
  const KVCacheCapacity quantized =
      estimate_kv_cache_capacity(model_args, options);
  EXPECT_EQ(quantized.index_slot_size(),
            (16 + kInt8IndexScaleBytes) * expected_factor());
  EXPECT_EQ(quantized.slot_size(), ordinary.slot_size());

  model_args.index_n_heads(0);
  const KVCacheCapacity absent =
      estimate_kv_cache_capacity(model_args, options);
  EXPECT_EQ(absent.index_slot_size(), 0);
}

INSTANTIATE_TEST_SUITE_P(KvSplits,
                         DcpIndexerEstimationTest,
                         ::testing::Values(1, 2, 4, 0));

TEST(KVCacheEstimationTest, EstimatesDeepSeekV41Pools) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v41")
      .n_layers(6)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/128)
      .compress_ratios({0, 0, 2, 2, 1, 1})
      .kv_source_layer_ids({2, 4});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;
  options.max_tokens_per_batch = 2176;

  // Two C1 blocks and one C2 block share a token range. Each row holds
  // 16 FP32 KV values and either 8 FP32 indices or 8 INT8 indices + FP16 scale.
  for (const std::string format : {"auto", "int8"}) {
    SCOPED_TRACE(format);
    options.indexer_cache_dtype = format;
    const bool quantized = format == "int8" || Platform::is_ascend_a3();
    const int64_t bytes_per_unit = quantized ? 28416 : 36864;
    options.cache_size_in_bytes = /*swa=*/27 * 65536 + 10 * bytes_per_unit;
    const auto capacity = estimate_kv_cache_capacity(model_args, options);
    EXPECT_EQ(capacity.swa_count(), 27);
    EXPECT_EQ(capacity.c1_count(), 20);
    EXPECT_EQ(capacity.c2_count(), 10);
    EXPECT_EQ(capacity.c4_count(), 0);
    EXPECT_EQ(capacity.c128_count(), 0);
    EXPECT_EQ(capacity.n_blocks(), 20);

    --options.cache_size_in_bytes;
    const auto smaller = estimate_kv_cache_capacity(model_args, options);
    EXPECT_EQ(smaller.c1_count(), 18);
    EXPECT_EQ(smaller.c2_count(), 9);
  }
}

TEST(KVCacheEstimationTest, DeepSeekV41CountsOnlyKvSourceLayersForTokenGroups) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v41")
      .n_layers(6)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(/*value=*/128)
      .compress_ratios({0, 0, 2, 2, 1, 1})
      .kv_source_layer_ids({2});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 16 * 1024 * 1024;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;
  options.max_tokens_per_batch = 2176;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(model_args, options);

  EXPECT_GT(capacity.c2_count(), 0);
  EXPECT_EQ(capacity.c1_count(), 0);
  EXPECT_EQ(capacity.c4_count(), 0);
  EXPECT_EQ(capacity.c128_count(), 0);
  EXPECT_EQ(capacity.n_blocks(), 2 * capacity.c2_count());
}

#if defined(USE_NPU)
TEST(KVCacheIndexCacheBytesTest, CompressedTailChargesWholePools) {
  ModelArgs args;
  args.n_layers(4).head_dim(16).n_heads(4).n_kv_heads(4);
  args.model_type("glm5_next")
      .index_n_heads(1)
      .index_head_dim(128)
      .index_kpool(3)
      .index_kpool_compress(true)
      .index_kpool_always_select_tail(true);
  KVCacheEstimateOptions options;
  options.dtype = torch::kBFloat16;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 1024 * 1024;
  options.block_size = 96;
  options.world_size = 1;
  options.n_local_kv_heads = 2;
  options.max_seqs_per_batch = 8;
  const KVCacheCapacity capacity = estimate_kv_cache_capacity(args, options);
  const int64_t pool_bytes = 2 * 128;
  EXPECT_EQ(capacity.index_slot_size(), (pool_bytes + 3 - 1) / 3);
  EXPECT_EQ(capacity.index_block_bytes(), 96 / 3 * pool_bytes);
  EXPECT_NE(capacity.index_block_bytes(),
            capacity.index_slot_size() * options.block_size);
}
#endif

TEST(KVCacheEstimationTest,
     RetainsValidatedPartitionsWhenCapacityAndModelChange) {
  ModelArgs args = make_linear_attention_args();
  args.model_type("qwen3_5");
  KVCacheEstimateOptions options = make_linear_attention_options();
  const KVCacheCapacity smaller = estimate_kv_cache_capacity(args, options);
  options.cache_size_in_bytes *= 2;
  KVCacheCapacity larger = estimate_kv_cache_capacity(args, options);
  ASSERT_LT(smaller.n_blocks(), larger.n_blocks());
  ASSERT_NE(smaller.model_layout(), nullptr);
  ASSERT_NE(larger.model_layout(), nullptr);
  EXPECT_EQ(smaller.model_layout()->full_layers(),
            larger.model_layout()->full_layers());
  EXPECT_EQ(smaller.model_layout()->linear_layers(),
            larger.model_layout()->linear_layers());
  EXPECT_EQ(smaller.slot_size(), larger.slot_size());
  EXPECT_EQ(smaller.linear_slot_size(), larger.linear_slot_size());

  args.layer_types({"full_attention",
                    "full_attention",
                    "full_attention",
                    "full_attention"})
      .linear_num_value_heads(0)
      .head_dim(128);
  larger.n_blocks(0).num_linear_state_blocks(0).slot_size(0).linear_slot_size(
      0);
  const auto paged = build_paged_cache_partition("retained",
                                                 *larger.model_layout(),
                                                 /*token_stride=*/16,
                                                 /*enable_prefix_cache=*/true);
  const auto recurrent =
      build_recurrent_cache_partition("retained",
                                      *larger.model_layout(),
                                      /*checkpoint_stride=*/32,
                                      /*enable_prefix_cache=*/true);
  ASSERT_TRUE(paged.has_value());
  ASSERT_TRUE(recurrent.has_value());
  EXPECT_EQ(paged->find_component(CacheComponentRole::KEY)->layers,
            (std::vector<int32_t>{1, 3}));
  EXPECT_EQ(recurrent->find_component(CacheComponentRole::SSM)->layers,
            (std::vector<int32_t>{0, 2}));
  EXPECT_EQ(recurrent->checkpoint_stride(), 32);
  EXPECT_EQ(paged->id(), (CachePartitionId{"retained", 0}));
  EXPECT_EQ(recurrent->id(), (CachePartitionId{"retained", 1}));
  EXPECT_TRUE(larger.model_layout()->cache_tables().slots().empty());
}

TEST(KVCacheEstimationTest, GroupedOwnershipSurvivesZeroedPoolCounts) {
  ModelArgs args;
  args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios({1, 4, 128});
  KVCacheEstimateOptions options;
  options.dtype = torch::kBFloat16;
  options.block_size = 128;
  options.max_seqs_per_batch = 2;
  options.max_tokens_per_batch = 256;
  options.cache_size_in_bytes = 16 * 1024 * 1024;
  KVCacheCapacity capacity = estimate_kv_cache_capacity(args, options);
  ASSERT_GT(capacity.c4_count(), 0);
  ASSERT_GT(capacity.c128_count(), 0);
  capacity.swa_count(0).c4_count(0).c128_count(0);
  args.compress_ratios({1, 1, 1});
  const auto partitions = build_grouped_cache_partitions(
      "retained", *capacity.model_layout(), /*token_stride=*/128);
  ASSERT_EQ(partitions.size(), 3u);
  EXPECT_TRUE(partitions[0].is_sliding_window());
  EXPECT_EQ(partitions[1].compression_ratio(), 4);
  EXPECT_EQ(partitions[1].find_component(CacheComponentRole::KEY)->layers,
            std::vector<int32_t>{1});
  EXPECT_EQ(partitions[2].compression_ratio(), 128);
  EXPECT_EQ(partitions[2].find_component(CacheComponentRole::KEY)->layers,
            std::vector<int32_t>{2});
}

TEST(KVCacheEstimationTest,
     DirectHeadOverridesRemainDistinctFromTopologyDefaults) {
  const ModelArgs args = make_standard_args();
  KVCacheEstimateOptions direct_options = make_estimate_options();
  const KVCacheCapacity direct =
      estimate_kv_cache_capacity(args, direct_options);
  const KVCacheCapacity topology =
      KVCacheEstimator(args).estimate(direct_options);
  EXPECT_EQ(direct.slot_size(), 128);
  EXPECT_EQ(topology.slot_size(), 256);
  EXPECT_EQ(direct.n_blocks(), 2 * topology.n_blocks());
}

TEST(KVCacheEstimationTest,
     UnmigratedHybridBudgetDoesNotInventTypedPartitions) {
  ModelArgs args = make_linear_attention_args();
  args.model_type("unmigrated_hybrid");
  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(args, make_linear_attention_options());
  EXPECT_GT(capacity.n_blocks(), 0);
  EXPECT_GT(capacity.linear_cache_size_in_bytes(), 0);
  EXPECT_FALSE(capacity.model_layout()->paged_partition().has_value());
  EXPECT_FALSE(capacity.model_layout()->recurrent_partition().has_value());
}

TEST(CacheTableLayoutTest, ReplaySplitsWindowsWithoutDuplicatingStorage) {
  ModelArgs args;
  args.model_type("deepseek_v41")
      .n_layers(6)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios({0, 0, 2, 4, 1, 1})
      .kv_source_layer_ids({4, 2, 2});
  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.block_size = 128;
  options.cache_size_in_bytes = 16 * 1024 * 1024;
  options.max_seqs_per_batch = 1;
  const auto base = estimate_kv_cache_capacity(args, options);
  args.enable_swa_bounded_replay(true);
  const auto replay = estimate_kv_cache_capacity(args, options);
  const auto& layout = *replay.model_layout();
  auto partitions = build_grouped_cache_partitions("target", layout, 128);
  ASSERT_EQ(partitions.size(), 3u);
  std::swap(partitions.front(), partitions.back());
  const auto tables = layout.cache_tables().bind("target", partitions);
  ASSERT_EQ(tables->slots().size(), 4u);
  EXPECT_EQ(tables->slots().front().partition_id, partitions.back().id());
  EXPECT_EQ(tables->history_slot(1), 1);
  EXPECT_EQ(tables->history_slot(2), 2);
  EXPECT_EQ(tables->pool(partitions.front().id()), BlockType::C2);
  ASSERT_NE(tables->decoder_window(), nullptr);
  EXPECT_EQ(tables->decoder_swa_start_layer(), 4);
  EXPECT_EQ(tables->decoder_window()->partition_id,
            (CachePartitionId{"target", 3}));
  EXPECT_EQ(tables->decoder_window()->pool, BlockType::SWA);
  EXPECT_EQ(layout.bytes_per_unit(BlockType::SWA),
            base.model_layout()->bytes_per_unit(BlockType::SWA));
  EXPECT_EQ(replay.swa_count(), base.swa_count());
  EXPECT_EQ(replay.c1_count(), base.c1_count());
  EXPECT_EQ(replay.c2_count(), base.c2_count());
}

TEST(CacheTableLayoutTest, RejectsMissingDuplicateAndIncompatibleTables) {
  ModelArgs args;
  args.model_type("deepseek_v4")
      .n_layers(2)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios({1, 128, 4});
  KVCacheEstimateOptions options;
  options.dtype = torch::kBFloat16;
  options.block_size = 128;
  options.cache_size_in_bytes = 16 * 1024 * 1024;
  options.max_seqs_per_batch = 1;
  const auto capacity = estimate_kv_cache_capacity(args, options);
  const auto& layout = *capacity.model_layout();
  auto partitions = build_grouped_cache_partitions("target", layout, 128);
  const auto& tables = layout.cache_tables();
  ASSERT_EQ(partitions.size(), 2u);
  EXPECT_EQ(tables.history_slot(128), 1);
  EXPECT_DEATH(tables.history_slot(4), "Missing C4");
  args.compress_ratios({1, 4});
  EXPECT_DEATH(CacheTableLayout(args).bind("target", partitions),
               "does not match");
  partitions[1] = partitions[0];
  EXPECT_DEATH(tables.bind("target", partitions), "duplicate");
  partitions.pop_back();
  EXPECT_DEATH(tables.bind("target", partitions), "Missing");
  args.compress_ratios({1, 2});
  EXPECT_DEATH((void)CacheTableLayout(args), "Unsupported DeepSeek V4");
  args.model_type("deepseek_v41")
      .kv_source_layer_ids({1})
      .enable_swa_bounded_replay(true);
  EXPECT_DEATH((void)CacheTableLayout(args), "requires both C1 and C2");
  args.compress_ratios({1, 4});
  EXPECT_DEATH((void)CacheTableLayout(args), "Unsupported DeepSeek V4.1");
}

TEST(KVCacheEstimationTest, PrefixBurstKeepsCheckpointRatioOfReusedLayers) {
  ModelArgs args;
  args.model_type("deepseek_v41")
      .n_layers(6)
      .head_dim(16)
      .index_head_dim(8)
      .sliding_window(128)
      .compress_ratios({0, 0, 2, 4, 1, 1})
      .kv_source_layer_ids({2, 4});
  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.block_size = 128;
  options.cache_size_in_bytes = 16 * 1024 * 1024;
  options.max_seqs_per_batch = 1;
  options.enable_dp_fair_token_budget = true;
  options.dp_size = 2;
  options.instance_role = InstanceRole::PREFILL;
  options.enable_prefix_cache = true;
  const KVCacheCapacity capacity = estimate_kv_cache_capacity(args, options);
  EXPECT_EQ(capacity.swa_count(), 8);
  EXPECT_EQ(capacity.c4_count(), 0);
  ASSERT_EQ(capacity.model_layout()->grouped_partitions().size(), 3u);
  EXPECT_EQ(
      capacity.model_layout()->grouped_partitions()[2].compression_ratio(), 2);
}

TEST(KVCacheEstimationTest, BindsPhysicalShapesToRetainedModelGeometry) {
  ModelArgs args = make_linear_attention_args();
  args.model_type("qwen3_5");
  KVCacheEstimateOptions options = make_linear_attention_options();
  options.world_size = 2;
  KVCacheCapacity capacity = KVCacheEstimator(args).estimate(options);
  const ModelCacheLayout& layout = *capacity.model_layout();
  const KVCacheShape original(capacity, args, options.world_size);
  const KVCacheShape bound(capacity, layout);
  EXPECT_EQ(bound.key_cache_shape(), original.key_cache_shape());
  EXPECT_EQ(bound.value_cache_shape(), original.value_cache_shape());
  EXPECT_EQ(bound.conv_cache_shape(), original.conv_cache_shape());
  EXPECT_EQ(bound.ssm_cache_shape(), original.ssm_cache_shape());

  args.head_dim(128).full_attention_interval(1);
  capacity.block_size(64)
      .linear_conv_state_len(99)
      .linear_ssm_checkpoint_stride(99);
  const KVCacheShape retained(capacity, layout);
  EXPECT_EQ(retained.key_cache_shape(), bound.key_cache_shape());
  EXPECT_EQ(retained.conv_cache_shape(), bound.conv_cache_shape());
  EXPECT_EQ(retained.ssm_cache_shape(), bound.ssm_cache_shape());
  capacity.n_blocks(capacity.n_blocks() + 1);
  const KVCacheShape grown(capacity, layout);
  EXPECT_EQ(grown.key_cache_shape().front(),
            bound.key_cache_shape().front() + 1);
  EXPECT_EQ(grown.conv_cache_shape(), bound.conv_cache_shape());
}

TEST(KVCacheEstimationTest, DirectHeadOverridesBindTheBudgetedPhysicalRows) {
  const ModelArgs args = make_standard_args();
  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(args, make_estimate_options());
  const KVCacheShape bound(capacity, *capacity.model_layout());
  EXPECT_EQ(bound.key_cache_shape().back(), args.head_dim());
#if defined(USE_MLU) || defined(USE_ILU)
  EXPECT_EQ(bound.key_cache_shape()[1], 2);
#else
  EXPECT_EQ(bound.key_cache_shape()[2], 2);
#endif
  const KVCacheShape boundary(capacity, args, /*world_size=*/1);
#if defined(USE_MLU) || defined(USE_ILU)
  EXPECT_EQ(boundary.key_cache_shape()[1], 4);
#else
  EXPECT_EQ(boundary.key_cache_shape()[2], 4);
#endif
}

TEST(KVCacheEstimationTest, StorageBoundaryKeepsUnmigratedRecurrentGeometry) {
  ModelArgs args = make_linear_attention_args();
  args.model_type("unmigrated_hybrid");
  CacheLayoutOptions options;
  options.block_size = 16;
  options.world_size = 2;
  options.linear_conv_state_len = 7;
  options.linear_ssm_checkpoint_stride = 3;
  const ModelCacheLayout layout = ModelCacheLayout::for_storage(args, options);
  KVCacheCapacity capacity;
  capacity.block_size(16)
      .n_blocks(11)
      .num_linear_state_blocks(5)
      .linear_conv_state_len(7)
      .linear_ssm_checkpoint_stride(3);
  const KVCacheShape bound(capacity, layout);
  const KVCacheShape boundary(capacity, args, /*world_size=*/2);
  EXPECT_EQ(bound.key_cache_shape(), boundary.key_cache_shape());
  EXPECT_EQ(bound.conv_cache_shape(), boundary.conv_cache_shape());
  EXPECT_EQ(bound.ssm_cache_shape(), boundary.ssm_cache_shape());
  EXPECT_TRUE(layout.enable_linear_attention());
  EXPECT_EQ(layout.linear_layers(), (std::vector<int32_t>{0, 2}));
  const CacheTensorLayoutContext context =
      layout.tensor_layout_context(/*tp_rank=*/1, /*tp_size=*/2);
  EXPECT_EQ(context.tp_rank, 1);
  EXPECT_EQ(context.tp_size, 2);
  EXPECT_EQ(context.kv_head_count, args.n_kv_heads().value_or(args.n_heads()));
  EXPECT_EQ(context.linear_ssm_checkpoint_stride, 3);
  EXPECT_EQ(layout.fingerprint(), "unmigrated_hybrid:4:4:16:0");
}

TEST(KVCacheEstimationTest, SharesExplicitAttentionLayerOwnershipWithStorage) {
  ModelArgs args = make_linear_attention_args();
  args.model_type("glm5_next")
      .layer_types({"linear_attention",
                    "attention",
                    "deepseek_sparse_attention",
                    "full_attention"});
  const auto capacity =
      estimate_kv_cache_capacity(args, make_linear_attention_options());
  CacheLayoutOptions options;
  options.block_size = 16;
  const auto storage = ModelCacheLayout::for_storage(args, options);
  const KVCacheCreateOptions create_options(storage);

  EXPECT_EQ(capacity.num_full_attention_layers(), 3);
  EXPECT_EQ(capacity.num_linear_attention_layers(), 1);
  EXPECT_EQ(capacity.model_layout()->full_layers(),
            (std::vector<int32_t>{1, 2, 3}));
  EXPECT_EQ(storage.full_layers(), (std::vector<int32_t>{1, 2, 3}));
  EXPECT_EQ(create_options.linear_layer_ids(), (std::vector<int32_t>{0}));
}

TEST(ModelCacheLayoutTest, QwenBackboneAndDraftHaveIndependentOwners) {
  ModelArgs args = make_linear_attention_args();
  args.model_type("qwen3_5").n_layers(64).full_attention_interval(1);
  std::vector<std::string> types;
  types.reserve(64);
  for (int32_t group = 0; group < 16; ++group) {
    types.insert(types.end(),
                 {"linear_attention",
                  "linear_attention",
                  "linear_attention",
                  "full_attention"});
  }
  args.layer_types(std::move(types));
  CacheLayoutOptions options;
  options.block_size = 16;
  options.layerwise_split_size = 2;
  const ModelCacheLayout target(args, options);
  EXPECT_EQ(target.full_layers().size(), 16u);
  EXPECT_EQ(target.linear_layers().size(), 48u);
  EXPECT_EQ(target.layer(63).kv_source, 63);
  EXPECT_EQ(target.layer(63).owner_rank, 1);
  EXPECT_FALSE(target.layer(62).owner_rank.has_value());
  EXPECT_TRUE(target.layer_mask_for_rank(/*rank=*/0)[62]);
  EXPECT_FALSE(target.layer_mask_for_rank(/*rank=*/0)[63]);
  EXPECT_FALSE(target.full_layer_mask()[62]);
  EXPECT_TRUE(target.full_layer_mask()[63]);

  args.model_type("qwen3_5_mtp")
      .n_layers(1)
      .mtp_start_layer_idx(64)
      .layer_types({"full_attention"});
  options.cache_namespace = CacheNamespace::SPEC_DRAFT;
  const auto draft = ModelCacheLayout::for_storage(args, options);
  EXPECT_EQ(draft.full_layers(), (std::vector<int32_t>{0}));
  EXPECT_TRUE(draft.linear_layers().empty());
  EXPECT_TRUE(draft.layer_mask_for_rank(/*rank=*/0).empty());
  EXPECT_EQ(draft.layer(0).kv_source, 0);
}

TEST(ModelCacheLayoutTest, SharedTopkSkipsRecurrentLayers) {
  ModelArgs args = make_linear_attention_args();
  args.model_type("glm5_next")
      .index_n_heads(1)
      .index_head_dim(16)
      .index_topk(8)
      .layer_types({"linear_attention",
                    "deepseek_sparse_attention",
                    "linear_attention",
                    "deepseek_sparse_attention"})
      .indexer_types({"full", "full", "full", "shared", "full"});
  CacheLayoutOptions options;
  options.block_size = 16;
  const ModelCacheLayout target(args, options);
  EXPECT_EQ(target.layer(3).topk_source, 1);
  EXPECT_FALSE(target.layer(2).topk_source.has_value());
  EXPECT_FALSE(target.layer(2).owns_index);
  EXPECT_EQ(target.layer(3).owns_index,
            !Platform::supports_dsa_indexer_cache_elision());
}

TEST(ModelCacheLayoutTest, Glm52UsesPatternWhenIndexerTableIncludesDraft) {
  ModelArgs args = make_standard_args();
  args.model_type("glm_moe_dsa")
      .index_n_heads(1)
      .index_head_dim(16)
      .index_topk(8)
      .indexer_types({"full", "shared", "shared", "shared", "full"})
      .index_topk_pattern("FSFS");
  CacheLayoutOptions options;
  options.block_size = 16;
  const ModelCacheLayout layout(args, options);
  EXPECT_EQ(layout.layer(1).topk_source, 0);
  EXPECT_EQ(layout.layer(2).topk_source, 2);
  EXPECT_EQ(layout.layer(3).topk_source, 2);
}

TEST(ModelCacheLayoutTest, WindowOnlyLayerPreservesPreviousTopkSource) {
  ModelArgs args;
  args.model_type("deepseek_v41")
      .n_layers(3)
      .head_dim(16)
      .compress_ratios({2, 0, 2})
      .kv_source_layer_ids({0})
      .index_source_layer_ids({0, 1});
  CacheLayoutOptions options;
  options.block_size = 128;
  const ModelCacheLayout layout(args, options);
  EXPECT_FALSE(layout.layer(1).kv_source.has_value());
  EXPECT_FALSE(layout.layer(1).topk_source.has_value());
  EXPECT_FALSE(layout.layer(1).reindex);
  EXPECT_EQ(layout.layer(2).kv_source, 0);
  EXPECT_EQ(layout.layer(2).topk_source, 0);
  EXPECT_EQ(layout.indexer_layers(), (std::vector<int32_t>{0}));
}

TEST(ModelCacheLayoutTest, ExplicitLinearLayersOverrideFullAttentionInterval) {
  ModelArgs args = make_linear_attention_args();
  args.full_attention_interval(1).layer_types(
      std::vector<std::string>(args.n_layers(), "linear_attention"));
  CacheLayoutOptions options;
  options.block_size = 16;
  const ModelCacheLayout layout(args, options);
  const auto storage = ModelCacheLayout::for_storage(args, options);
  EXPECT_TRUE(layout.full_layers().empty());
  EXPECT_TRUE(storage.full_layers().empty());
  EXPECT_EQ(layout.linear_layers(), (std::vector<int32_t>{0, 1, 2, 3}));
  EXPECT_EQ(storage.linear_layers(), layout.linear_layers());
}

#if defined(USE_NPU)
TEST(KVCacheEstimationTest, ExplicitNzChoiceIgnoresPrefixConfigForMtpDraft) {
  const KVCacheConfig saved = KVCacheConfig::get_instance();
  ScopeGuard restore([&saved]() { KVCacheConfig::get_instance() = saved; });
  ModelArgs args = make_standard_args();
  args.model_type("deepseek_v3_mtp")
      .enable_mla(true)
      .kv_lora_rank(130)
      .qk_rope_head_dim(18);
  for (const bool use_nz : {false, true}) {
    SCOPED_TRACE(use_nz);
    KVCacheConfig::get_instance().enable_prefix_cache(!use_nz);
    CacheLayoutOptions options;
    options.block_size = 16;
    // Draft prefix reuse is independent of the explicitly selected format.
    options.enable_prefix_cache = false;
    options.use_npu_nz_layout = use_nz;
    const ModelCacheLayout retained(args, options);
    const ModelCacheLayout storage =
        ModelCacheLayout::for_storage(args, options);
    KVCacheConfig::get_instance().enable_prefix_cache(use_nz);
    KVCacheCapacity capacity;
    capacity.n_blocks(5);
    const KVCacheShape shape(capacity, retained);
    const KVCacheShape storage_shape(capacity, storage);
    const KVCacheCreateOptions create_options(retained);
    EXPECT_EQ(retained.use_npu_nz_layout(), use_nz);
    EXPECT_EQ(storage.use_npu_nz_layout(), use_nz);
    EXPECT_EQ(create_options.use_npu_nz_layout(), use_nz);
    const std::vector<int64_t> expected_key =
        use_nz ? std::vector<int64_t>{5, 9, 16, 16}
               : std::vector<int64_t>{5, 16, 1, 130};
    const std::vector<int64_t> expected_value =
        use_nz ? std::vector<int64_t>{5, 2, 16, 16}
               : std::vector<int64_t>{5, 16, 1, 18};
    EXPECT_EQ(shape.key_cache_shape(), expected_key);
    EXPECT_EQ(shape.value_cache_shape(), expected_value);
    EXPECT_EQ(storage_shape.key_cache_shape(), expected_key);
    EXPECT_EQ(storage_shape.value_cache_shape(), expected_value);
    EXPECT_EQ(retained.slot_size(), use_nz ? 352 : 296);
    const auto* key = retained.find_standard_row(KVCacheTensorRole::KEY);
    ASSERT_NE(key, nullptr);
    EXPECT_EQ(key->alignment_elements(), use_nz ? 16 : 1);
  }
}

TEST(KVCacheEstimationTest, RuntimeNzSelectionPreservesMtpPhysicalFormat) {
  const KVCacheConfig saved = KVCacheConfig::get_instance();
  ScopeGuard restore([&saved]() { KVCacheConfig::get_instance() = saved; });
  ModelArgs args = make_standard_args();
  args.model_type("deepseek_v3_mtp")
      .enable_mla(true)
      .kv_lora_rank(130)
      .qk_rope_head_dim(18);
  runtime::Options options;
  options.max_memory_utilization(1.0)
      .block_size(16)
      .max_seqs_per_batch(4)
      .max_tokens_per_batch(64)
      .cache_namespace(CacheNamespace::SPEC_DRAFT);
  KVCacheEstimateContext context;
  context.worker_memory = {{1LL << 20, 1LL << 20}};
  for (const bool enable_prefix_cache : {false, true}) {
    SCOPED_TRACE(enable_prefix_cache);
    options.enable_prefix_cache(enable_prefix_cache);
    KVCacheConfig::get_instance().enable_prefix_cache(!enable_prefix_cache);
    const KVCacheCapacity capacity =
        KVCacheEstimator(args).estimate(options, context);
    const ModelCacheLayout& retained = *capacity.model_layout();
    EXPECT_EQ(retained.use_npu_nz_layout(), enable_prefix_cache);
    EXPECT_EQ(retained.slot_size(), enable_prefix_cache ? 352 : 296);
    const KVCacheShape bound(capacity, retained);
    const KVCacheShape legacy(capacity, args, /*world_size=*/1);
    EXPECT_EQ(legacy.key_cache_shape(), bound.key_cache_shape());
    EXPECT_EQ(legacy.value_cache_shape(), bound.value_cache_shape());
    const KVCacheShape draft_shape =
        build_speculative_draft_kv_cache_shape(bound,
                                               KVCacheCapacity{},
                                               args,
                                               options.block_size(),
                                               /*draft_world_size=*/1,
                                               options.kv_cache_dtype(),
                                               retained.use_npu_nz_layout());
    EXPECT_EQ(draft_shape.key_cache_shape(), bound.key_cache_shape());
    EXPECT_EQ(draft_shape.value_cache_shape(), bound.value_cache_shape());
    KVCacheEstimateOptions explicit_options = make_estimate_options();
    explicit_options.use_npu_nz_layout = enable_prefix_cache;
    const KVCacheCapacity direct =
        estimate_kv_cache_capacity(args, explicit_options);
    EXPECT_EQ(direct.model_layout()->use_npu_nz_layout(), enable_prefix_cache);
    EXPECT_EQ(direct.model_layout()
                  ->find_standard_row(KVCacheTensorRole::KEY)
                  ->shape(),
              retained.find_standard_row(KVCacheTensorRole::KEY)->shape());
  }
}
#endif

}  // namespace xllm

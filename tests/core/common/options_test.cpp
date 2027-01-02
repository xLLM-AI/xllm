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

#include "core/common/options.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "core/common/prefill_policy.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/platform/platform.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

TEST(OptionsTest, IndexerCacheDtypeValidatesInstanceInput) {
  KVCacheConfig& cache_config = KVCacheConfig::get_instance();
  const std::string previous_dtype = cache_config.indexer_cache_dtype();
  ScopeGuard restore([&] { cache_config.indexer_cache_dtype(previous_dtype); });

  struct DtypeCase {
    const char* instance_dtype;
    const char* global_dtype;
  };
  constexpr DtypeCase kValidCases[] = {{"auto", "int8"}, {"int8", "auto"}};
  Options options;
  for (const DtypeCase& test_case : kValidCases) {
    SCOPED_TRACE(test_case.instance_dtype);
    cache_config.indexer_cache_dtype(test_case.global_dtype);
    options.indexer_cache_dtype(test_case.instance_dtype).validate();
    EXPECT_EQ(cache_config.indexer_cache_dtype(), test_case.global_dtype);
  }

  for (const char* dtype : {"", "fp8", "INT8", " int8 "}) {
    SCOPED_TRACE(dtype);
    EXPECT_DEATH(options.indexer_cache_dtype(dtype).validate(),
                 "indexer_cache_dtype.*auto.*int8");
  }
}

TEST(OptionsTest, KvSplitValidationUsesInstanceTopology) {
  ParallelConfig& parallel = ParallelConfig::get_instance();
  const ParallelConfig previous_parallel = parallel;
  ScopeGuard restore([&] { parallel = previous_parallel; });
  parallel.cp_size(/*value=*/8)
      .kv_split_size(/*value=*/-1)
      .layerwise_split_size(/*value=*/1);
  Options options;
  options.validate();
  EXPECT_EQ(options.kv_split_size_effective(), 1);
  options.cp_size(/*value=*/4).kv_split_size(/*value=*/0);
  options.validate();
  EXPECT_EQ(options.kv_split_size_effective(), 4);
  options.cp_size(/*value=*/2);
  EXPECT_EQ(options.kv_split_size_effective(), 2);
  options.kv_split_size(/*value=*/1);
  EXPECT_EQ(options.kv_split_size_effective(), 1);

  parallel.kv_split_size(/*value=*/1);
  EXPECT_DEATH(options.kv_split_size(/*value=*/-1).validate(),
               "kv_split_size must be nonnegative");
  parallel.kv_split_size(/*value=*/8);
  options.nnodes(/*value=*/2)
      .cp_size(/*value=*/1)
      .kv_split_size(/*value=*/0)
      .layerwise_split_size(/*value=*/2);
  options.validate();
  parallel.kv_split_size(/*value=*/1);
  EXPECT_DEATH(options.kv_split_size(/*value=*/2).validate(),
               "layerwise_split_size > 1 does not support KV split");
}

TEST(OptionsTest, LayerwiseSplitValidationUsesInstanceTopologyAndNativeModel) {
  ParallelConfig& parallel = ParallelConfig::get_instance();
  const int32_t previous_layerwise_split = parallel.layerwise_split_size();
  ScopeGuard restore(
      [&] { parallel.layerwise_split_size(previous_layerwise_split); });
  parallel.layerwise_split_size(/*value=*/0);
  Options options;
  options.nnodes(/*value=*/8)
      .dp_size(/*value=*/2)
      .host_blocks_factor(/*value=*/1.0);
  for (const int32_t split : {1, 2, 4}) {
    SCOPED_TRACE(split);
    options.layerwise_split_size(split).validate();
  }

  parallel.layerwise_split_size(/*value=*/1);
  for (const int32_t split : {0, -1}) {
    SCOPED_TRACE(split);
    EXPECT_DEATH(options.layerwise_split_size(split).validate(),
                 "layerwise_split_size must be >= 1");
  }
  options.layerwise_split_size(/*value=*/2);
  EXPECT_DEATH(options.cp_size(/*value=*/2).validate(),
               "does not support context parallelism");
  EXPECT_DEATH(options.host_blocks_factor(/*value=*/1.5).validate(),
               "does not support hierarchy host cache");
  EXPECT_DEATH(options.dp_size(/*value=*/3).validate(),
               "must be divisible by dp_size \\* layerwise_split_size");
  for (const char* model_type : {"deepseek_v32", "glm_moe_dsa"}) {
    SCOPED_TRACE(model_type);
    options.validate(model_type);
  }
  EXPECT_DEATH(options.validate(/*model_type=*/"qwen3"),
               "only supported for deepseek_v32 and glm_moe_dsa");
}

TEST(OptionsTest, PythonExecutionChecksUseInstanceGraphSettings) {
  ExecutionConfig& execution = ExecutionConfig::get_instance();
  ModelConfig& model = ModelConfig::get_instance();
  ParallelConfig& parallel = ParallelConfig::get_instance();
  const ExecutionConfig previous_execution = execution;
  const ModelConfig previous_model = model;
  const int32_t previous_layerwise_split = parallel.layerwise_split_size();
  ScopeGuard restore([&] {
    execution = previous_execution;
    model = previous_model;
    parallel.layerwise_split_size(previous_layerwise_split);
  });
  model.model_impl(/*value=*/"native");
  parallel.layerwise_split_size(/*value=*/1);
  execution.enable_graph(/*value=*/false).enable_torch_compile(/*value=*/true);
  Options options;
  options.model_impl(/*value=*/"python");
  options.dp_size(/*value=*/2).enable_graph(/*value=*/true);
  options.validate();

  options.enable_graph(/*value=*/false).enable_torch_compile(/*value=*/true);
  execution.enable_torch_compile(/*value=*/false);
  EXPECT_DEATH(options.validate(),
               "Python data parallel execution does not support torch.compile");
  options.dp_size(/*value=*/1).enable_graph(/*value=*/true);
  EXPECT_DEATH(
      options.validate(),
      "enable_graph and enable_torch_compile cannot be enabled together");

  options.nnodes(/*value=*/2)
      .layerwise_split_size(/*value=*/2)
      .enable_graph(/*value=*/false)
      .enable_torch_compile(/*value=*/false);
  execution.enable_graph(/*value=*/true);
  options.validate(/*model_type=*/"glm_moe_dsa");
  execution.enable_graph(/*value=*/false).enable_torch_compile(/*value=*/true);
  options.validate(/*model_type=*/"glm_moe_dsa");
  EXPECT_DEATH(options.validate(/*model_type=*/"deepseek_v32"),
               "Python layerwise split is supported only for GLM5.2");

  options.enable_graph(/*value=*/true);
  execution.enable_torch_compile(/*value=*/false);
  EXPECT_DEATH(options.validate(/*model_type=*/"glm_moe_dsa"),
               "layerwise split requires eager execution");
  options.enable_graph(/*value=*/false).enable_torch_compile(/*value=*/true);
  EXPECT_DEATH(options.validate(/*model_type=*/"glm_moe_dsa"),
               "layerwise split requires eager execution");
#if defined(USE_NPU)
  parallel.layerwise_split_size(/*value=*/2);
  options.layerwise_split_size(/*value=*/1)
      .enable_torch_compile(/*value=*/false);
  execution.enable_torch_compile(/*value=*/true);
  options.validate(/*model_type=*/"glm_moe_dsa_mtp");
  options.enable_torch_compile(/*value=*/true);
  execution.enable_torch_compile(/*value=*/false);
  EXPECT_DEATH(options.validate(/*model_type=*/"glm_moe_dsa_mtp"),
               "Python NPU GLM MTP does not support torch.compile");
#endif
}

TEST(OptionsTest, AttentionDpShardingValidatesInstanceSettings) {
  ExecutionConfig& execution = ExecutionConfig::get_instance();
  ModelConfig& model = ModelConfig::get_instance();
  const bool previous_sharding = execution.enable_attn_dp_weight_sharding();
  const std::string previous_model_impl = model.model_impl();
  ScopeGuard restore([&] {
    execution.enable_attn_dp_weight_sharding(previous_sharding);
    model.model_impl(previous_model_impl);
  });

  model.model_impl(/*value=*/"native");
  for (const char* model_impl : {"python", "py"}) {
    SCOPED_TRACE(model_impl);
    execution.enable_attn_dp_weight_sharding(/*value=*/true);
    Options options;
    options.model_impl(model_impl);
    options.validate(/*model_type=*/"qwen3");
    options.enable_attn_dp_weight_sharding(/*value=*/false);
    options.validate(/*model_type=*/"qwen3");

    execution.enable_attn_dp_weight_sharding(/*value=*/false);
    options.enable_attn_dp_weight_sharding(/*value=*/true);
    for (const char* model_type : {"glm_moe_dsa", "glm_moe_dsa_mtp"}) {
      SCOPED_TRACE(model_type);
      options.validate(model_type);
    }
    for (const char* model_type : {"qwen3", ""}) {
      SCOPED_TRACE(model_type);
      EXPECT_DEATH(
          options.validate(model_type),
          "enable_attn_dp_weight_sharding only supports Python GLM MLA models");
    }
  }

  execution.enable_attn_dp_weight_sharding(/*value=*/false);
  model.model_impl(/*value=*/"python");
  Options native_options;
  native_options.enable_attn_dp_weight_sharding(/*value=*/true);
  for (const char* model_impl : {"", "native", "cpp"}) {
    SCOPED_TRACE(model_impl);
    native_options.model_impl(model_impl).validate(/*model_type=*/"qwen3");
  }
}

TEST(OptionsTest, ValidatesNativeFP8BeforeEngineCreation) {
  constexpr std::string_view kModelType = "qwen3_5";
  Options options;
  options.kv_cache_dtype("fp8_e4m3");
#if defined(USE_CUDA)
  ExecutionConfig& execution = ExecutionConfig::get_instance();
  const bool previous_compile = execution.enable_torch_compile();
  ScopeGuard restore_compile(
      [&] { execution.enable_torch_compile(previous_compile); });
  execution.enable_torch_compile(/*value=*/true);
  options.model_impl(/*value=*/"py");
  options.validate(kModelType);
  execution.enable_torch_compile(/*value=*/false);
  EXPECT_DEATH(
      options.enable_torch_compile(/*value=*/true).validate(kModelType),
      "Native FP8 KV does not support torch.compile");
  EXPECT_DEATH(
      { options.model_impl(/*value=*/"cpp").validate(kModelType); },
      "CUDA Python Executor");
  EXPECT_DEATH(
      {
        KVCacheConfig::get_instance().enable_vmm_kvcache(true);
        options.validate(kModelType);
      },
      "VMM");
  EXPECT_DEATH(options.speculative_algorithm("Suffix")
                   .num_speculative_tokens(/*value=*/1)
                   .validate(kModelType),
               "ordinary autoregressive decoding");
  EXPECT_DEATH(options.cp_size(/*value=*/2).validate(kModelType),
               "local attention pages");
  EXPECT_DEATH(options.host_blocks_factor(/*value=*/2.0).validate(kModelType),
               "host offload");
  EXPECT_DEATH(
      options.enable_kvcache_store(/*value=*/true).validate(kModelType),
      "external stores");
  EXPECT_DEATH(options.enable_disagg_pd(/*value=*/true).validate(kModelType),
               "PD disaggregation");
#else
  EXPECT_DEATH(options.validate(kModelType), "supported only on CUDA");
#endif
  options.kv_cache_dtype("auto").host_blocks_factor(/*value=*/2.0);
  options.validate(kModelType);
}

TEST(OptionsTest, V41AllowsHostAndStoreOffloadWithoutDraft) {
  constexpr std::string_view kModelType = "deepseek_v41";
  Options options;
  options.model_impl("python").host_blocks_factor(/*value=*/2.0);
  options.validate(kModelType);
  options.enable_kvcache_store(/*value=*/true).validate(kModelType);
  EXPECT_DEATH(options.speculative_algorithm("dspark")
                   .num_speculative_tokens(/*value=*/5)
                   .validate(kModelType),
               "DSpark does not support host KV offload");
}

TEST(OptionsTest, V41PdRequiresOneWindowAndUnsplitSourceRows) {
  constexpr std::string_view kModelType = "deepseek_v41";
  auto& cache = KVCacheConfig::get_instance();
  const bool previous = cache.enable_swa_bounded_replay();
  ScopeGuard restore([&] { cache.enable_swa_bounded_replay(previous); });
  cache.enable_swa_bounded_replay(false);
  Options options;
  options.model_impl("python").enable_disagg_pd(true);
  options.validate(kModelType);
  EXPECT_DEATH(options.speculative_algorithm("dspark")
                   .num_speculative_tokens(5)
                   .validate(kModelType),
               "PD does not support DSpark");
  EXPECT_DEATH(options.cp_size(2).validate(kModelType),
               "unsplit source cache rows");
  EXPECT_DEATH(options.kv_split_size(2).validate(kModelType),
               "unsplit source cache rows");

  cache.enable_swa_bounded_replay(true);
  EXPECT_DEATH(options.validate(kModelType), "enable_swa_bounded_replay=false");
  options.enable_disagg_pd(false).instance_role(InstanceRole::DECODE);
  EXPECT_DEATH(options.validate(kModelType), "enable_swa_bounded_replay=false");
  cache.enable_swa_bounded_replay(false);
  options.validate(kModelType);
}

TEST(OptionsTest, RejectsNativeV41BoundedReplayAtStartup) {
  EXPECT_DEATH(
      {
        KVCacheConfig::get_instance().enable_swa_bounded_replay(true);
        Options options;
        options.model_impl("native").validate("deepseek_v41");
      },
      "SWA bounded replay requires the Python model");
}

TEST(OptionsTest, RejectsNativeDSparkAtBothStartupEntries) {
  auto& cache = KVCacheConfig::get_instance();
  const bool previous = cache.enable_swa_bounded_replay();
  ScopeGuard restore([&] { cache.enable_swa_bounded_replay(previous); });
  cache.enable_swa_bounded_replay(/*value=*/false);
  Options options;
  options.model_impl(/*value=*/"native")
      .speculative_algorithm(/*value=*/"dspark")
      .num_speculative_tokens(/*value=*/5);
  EXPECT_DEATH(options.validate(), "requires --model_impl=python");
  EXPECT_DEATH(options.validate(/*model_type=*/"deepseek_v41"),
               "requires --model_impl=python");
  options.num_speculative_tokens(/*value=*/0)
      .validate(/*model_type=*/"deepseek_v41");
}

TEST(OptionsTest, PythonDeepSeekV4RejectsEnabledEplb) {
  EPLBConfig config;
  config.enable_eplb(/*value=*/true);
  Options options;
  options.model_impl(/*value=*/"py").ep_size(/*value=*/2);
  options.initialize_eplb_options(config);
  EXPECT_DEATH(options.validate(/*model_type=*/"deepseek_v4"),
               "does not support EPLB");
  options.model_impl(/*value=*/"native").validate(/*model_type=*/"deepseek_v4");
  config.enable_eplb(/*value=*/false);
  options.initialize_eplb_options(config);
  options.model_impl(/*value=*/"python").validate(/*model_type=*/"deepseek_v4");
}

TEST(OptionsTest, V41DSparkDraftRequiresPython) {
  Options options;
  options.model_impl("python").validate("deepseek_v41_dspark");
  EXPECT_DEATH(options.model_impl("native").validate("deepseek_v41_dspark"),
               "DeepSeek-V4.1 DSpark requires the Python model implementation");
}

TEST(OptionsTest, ResolvePrefillAutoAndExplicitChunks) {
  Options default_options;
  default_options.resolve_prefill_options();
  EXPECT_EQ(default_options.max_tokens_per_chunk_for_prefill(),
            default_options.max_tokens_per_batch());
  for (const int32_t requested : {-1, -8, 128, 1024}) {
    Options options;
    options.max_tokens_per_batch(512).max_tokens_per_chunk_for_prefill(
        requested);
    options.resolve_prefill_options();
    EXPECT_EQ(options.max_tokens_per_chunk_for_prefill(),
              requested < 0 ? 512 : requested);
  }
}

TEST(OptionsTest, ResolvePrefillRejectsZeroChunkAndInvalidBatch) {
  Options options;
  options.max_tokens_per_chunk_for_prefill(0);
  EXPECT_DEATH(options.resolve_prefill_options(),
               "max_tokens_per_chunk_for_prefill");
  options.max_tokens_per_chunk_for_prefill(-1).max_tokens_per_batch(0);
  EXPECT_DEATH(options.resolve_prefill_options(), "max_tokens_per_batch");
}

TEST(OptionsTest, ResolvePrefillPreservesDisabledAndMultimodalEmbeddingModes) {
  Options options;
  options.max_tokens_per_batch(512).enable_chunked_prefill(false);
  options.resolve_prefill_options();
  EXPECT_EQ(options.max_tokens_per_chunk_for_prefill(), 512);
  EXPECT_FALSE(options.enable_chunked_prefill());

  Options embedding;
  embedding.task_type("mm_embed").max_tokens_per_batch(256);
  embedding.resolve_prefill_options();
  EXPECT_FALSE(embedding.enable_chunked_prefill());
  EXPECT_FALSE(embedding.enable_prefix_cache());
  EXPECT_EQ(embedding.max_tokens_per_chunk_for_prefill(), 256);
}

TEST(OptionsTest, SuffixProposalsAreOnlyUsedForGeneration) {
  Options options;
  options.task_type("generate")
      .speculative_algorithm("Suffix")
      .num_speculative_tokens(3);
  options.resolve_prefill_options();
  EXPECT_EQ(options.num_speculative_tokens(), 3);

  for (const auto* task : {"embed", "mm_embed"}) {
    options.task_type(task).num_speculative_tokens(3);
    options.resolve_prefill_options();
    EXPECT_EQ(options.num_speculative_tokens(), 0) << task;
  }
}

TEST(PrefillPolicyTest, FairBudgetPreservesChunkFloorAndRoleSemantics) {
  const PrefillPolicy chunked(/*max_batch_tokens=*/10,
                              /*requested_chunk_tokens=*/2,
                              /*enable_chunked_prefill=*/true,
                              /*enable_fair_budget=*/true);
  EXPECT_EQ(chunked.per_dp_group(3, InstanceRole::PREFILL), 4);
  EXPECT_EQ(chunked.per_dp_group(1, InstanceRole::PREFILL), 10);
  EXPECT_EQ(chunked.per_dp_group(3, InstanceRole::DECODE), 10);
  EXPECT_EQ(chunked.per_dp_group(3, InstanceRole::MIX), 10);
  const PrefillPolicy unfair(/*max_batch_tokens=*/10,
                             /*requested_chunk_tokens=*/2,
                             /*enable_chunked_prefill=*/true,
                             /*enable_fair_budget=*/false);
  EXPECT_EQ(unfair.per_dp_group(3, InstanceRole::PREFILL), 10);

  const PrefillPolicy large_chunk(/*max_batch_tokens=*/10,
                                  /*requested_chunk_tokens=*/6,
                                  /*enable_chunked_prefill=*/true,
                                  /*enable_fair_budget=*/true);
  EXPECT_EQ(large_chunk.per_dp_group(3, InstanceRole::PREFILL), 6);
  const PrefillPolicy oversized_chunk(/*max_batch_tokens=*/10,
                                      /*requested_chunk_tokens=*/16,
                                      /*enable_chunked_prefill=*/true,
                                      /*enable_fair_budget=*/true);
  EXPECT_EQ(oversized_chunk.chunk_tokens(), 16);
  EXPECT_EQ(oversized_chunk.per_dp_group(3, InstanceRole::PREFILL), 10);
  const PrefillPolicy full_prefill(/*max_batch_tokens=*/10,
                                   /*requested_chunk_tokens=*/2,
                                   /*enable_chunked_prefill=*/false,
                                   /*enable_fair_budget=*/true);
  EXPECT_EQ(full_prefill.per_dp_group(3, InstanceRole::PREFILL), 10);
}

TEST(PrefillPolicyTest, AutomaticChunkAndBudgetStayConsistent) {
  for (const int64_t requested : {-1, -8}) {
    const PrefillPolicy policy(/*max_batch_tokens=*/10,
                               requested,
                               /*enable_chunked_prefill=*/true,
                               /*enable_fair_budget=*/true);
    EXPECT_EQ(policy.chunk_tokens(), 10);
    EXPECT_EQ(policy.per_dp_group(3, InstanceRole::PREFILL), 10);
  }
}

TEST(OptionsTest, DecodeWarmupUsesInstanceGeometryAndClampsNpuLimit) {
  for (const int32_t limit : {-2, 0, 1, 7}) {
    Options options;
    options.num_speculative_tokens(3)
        .speculative_algorithm("DSpark")
        .enable_graph_mode_decode_no_padding(true)
        .acl_graph_decode_batch_size_limit(limit);
    const DecodeGraphWarmupConfig warmup = options.decode_graph_warmup_config();
    options.num_speculative_tokens(1).acl_graph_decode_batch_size_limit(8);
    EXPECT_EQ(warmup.num_speculative_tokens, 3);
    EXPECT_EQ(warmup.speculative_algorithm, "DSpark");
    EXPECT_TRUE(warmup.enable_graph_mode_decode_no_padding);
    EXPECT_EQ(warmup.max_graph_batch_size,
              Platform::is_npu() ? std::max<int32_t>(1, limit) : 0);
  }
}

TEST(OptionsTest, ValidatesQwen35PythonSpeculativeDecode) {
  Options options;
  options.model_impl(/*value=*/"py")
      .draft_model_path(/*value=*/"draft")
      .speculative_algorithm(/*value=*/"MTP");

  options.num_speculative_tokens(/*value=*/16);
#if defined(USE_NPU)
  options.npu_kernel_backend(/*value=*/"TORCH")
      .validate(/*model_type=*/"qwen3_5_text");
#else
  EXPECT_DEATH(options.validate(/*model_type=*/"qwen3_5_text"),
               "supports dense NPU MTP");
#endif
  EXPECT_DEATH(options.validate(/*model_type=*/"qwen3_5_moe_text"),
               "supports dense NPU MTP");
  options.num_speculative_tokens(/*value=*/17);
  EXPECT_DEATH(options.validate(/*model_type=*/"qwen3_5_text"),
               "1 to 16 speculative tokens");
#if defined(USE_NPU)
  options.num_speculative_tokens(/*value=*/7);
  for (const char* algorithm : {"DFlash2", "DSpark"}) {
    options.speculative_algorithm(algorithm).validate(
        /*model_type=*/"qwen3_5_text");
    EXPECT_DEATH(options.validate(/*model_type=*/"qwen3_5_mtp"),
                 "supports dense NPU MTP");
  }
#endif
}

}  // namespace
}  // namespace xllm

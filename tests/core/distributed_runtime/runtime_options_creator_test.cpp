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

#include "core/distributed_runtime/runtime_options_creator.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/profile_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"

namespace xllm {
namespace {

class RuntimeOptionsCreatorTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override { options_.multimodal(GetParam()); }

  void TearDown() override {
    EPLBConfig::get_instance() = eplb_config_;
    ExecutionConfig::get_instance() = execution_config_;
    KVCacheConfig::get_instance() = kv_cache_config_;
    ModelConfig::get_instance() = model_config_;
    ParallelConfig::get_instance() = parallel_config_;
    ProfileConfig::get_instance() = profile_config_;
    SchedulerConfig::get_instance() = scheduler_config_;
    ServiceConfig::get_instance() = service_config_;
  }

  Options options_;

 private:
  const EPLBConfig eplb_config_ = EPLBConfig::get_instance();
  const ExecutionConfig execution_config_ = ExecutionConfig::get_instance();
  const KVCacheConfig kv_cache_config_ = KVCacheConfig::get_instance();
  const ModelConfig model_config_ = ModelConfig::get_instance();
  const ParallelConfig parallel_config_ = ParallelConfig::get_instance();
  const ProfileConfig profile_config_ = ProfileConfig::get_instance();
  const SchedulerConfig scheduler_config_ = SchedulerConfig::get_instance();
  const ServiceConfig service_config_ = ServiceConfig::get_instance();
};

TEST_P(RuntimeOptionsCreatorTest,
       OrdinaryGenerationPreservesRoutingAndTransferEndpoint) {
  options_.transfer_listen_port(27123).enable_service_routing(true).server_idx(
      37);

  const runtime::Options actual = create_runtime_options(options_, {});

  EXPECT_EQ(actual.multimodal(), GetParam());
  EXPECT_EQ(actual.transfer_listen_port(), 27123);
  EXPECT_TRUE(actual.enable_service_routing());
  EXPECT_EQ(actual.server_idx(), 37);
  EXPECT_FALSE(actual.enable_disagg_pd());
}

TEST_P(RuntimeOptionsCreatorTest, SuffixUsesTargetOnlyAndPreservesCacheLimits) {
  options_.num_speculative_tokens(/*value=*/3)
      .speculative_algorithm(/*value=*/"sUfFiX")
      .draft_model_path(/*value=*/"unused")
      .speculative_suffix_cache_max_depth(/*value=*/17)
      .speculative_suffix_max_cached_requests(/*value=*/0);
  const runtime::Options actual = create_runtime_options(options_, {});

  EXPECT_EQ(actual.num_speculative_tokens(), 3);
  EXPECT_EQ(actual.speculative_algorithm(), "sUfFiX");
  EXPECT_EQ(actual.speculative_suffix_cache_max_depth(), 17);
  EXPECT_EQ(actual.speculative_suffix_max_cached_requests(), 0);
  EXPECT_FALSE(actual.draft_model_path().has_value());
}

TEST_P(RuntimeOptionsCreatorTest, SuffixEmbeddingUsesNonOverlappingPooling) {
  for (const auto* task : {"embed", "mm_embed"}) {
    options_.task_type(task)
        .enable_schedule_overlap(/*value=*/true)
        .speculative_algorithm(/*value=*/"Suffix")
        .num_speculative_tokens(/*value=*/3);
    options_.resolve_prefill_options();

    const runtime::Options actual = create_runtime_options(options_, {});

    EXPECT_EQ(actual.num_speculative_tokens(), 0) << task;
    EXPECT_FALSE(actual.enable_schedule_overlap()) << task;
  }
}

TEST_P(RuntimeOptionsCreatorTest,
       DisabledSpeculationDoesNotLoadConfiguredDraft) {
  options_.num_speculative_tokens(/*value=*/0)
      .draft_model_path(/*value=*/"unused")
      .speculative_algorithm(/*value=*/"DFlash2")
      .enable_probabilistic_draft(/*value=*/true);
  const runtime::Options actual = create_runtime_options(options_, {});

  EXPECT_EQ(actual.num_speculative_tokens(), 0);
  EXPECT_FALSE(actual.draft_model_path().has_value());
  EXPECT_FALSE(actual.enable_probabilistic_draft());
}

TEST_P(RuntimeOptionsCreatorTest, ModelBasedSpeculationPreservesDraftSettings) {
  options_.num_speculative_tokens(/*value=*/4)
      .draft_model_path(/*value=*/"draft")
      .enable_probabilistic_draft(/*value=*/true)
      .enable_mtp_draft_body_tp1(/*value=*/true);
  const runtime::Options actual = create_runtime_options(options_, {});

  EXPECT_EQ(actual.num_speculative_tokens(), 4);
  EXPECT_EQ(actual.speculative_algorithm(), "MTP");
  EXPECT_EQ(actual.draft_model_path(), "draft");
  EXPECT_TRUE(actual.enable_probabilistic_draft());
  EXPECT_TRUE(actual.enable_mtp_draft_body_tp1());
}

TEST_P(RuntimeOptionsCreatorTest, CopiesResolvedEplbPolicyAndWorkerSettings) {
  EPLBConfig& config = EPLBConfig::get_instance();
  config.enable_eplb(true)
      .redundant_experts_num(2)
      .eplb_update_interval(7)
      .eplb_min_peak_load_improvement(0.25)
      .eplb_prepare_timeout_seconds(13)
      .eplb_policy_kind("greedy")
      .eplb_use_decode_only_load(true);

  options_.initialize_eplb_options(config);
  config.enable_eplb(false).redundant_experts_num(0);
  const runtime::Options actual = create_runtime_options(options_, {});

  const auto& controller = actual.eplb_controller_config();
  EXPECT_TRUE(controller.enabled);
  EXPECT_EQ(controller.policy.redundant_experts_num, 2);
  EXPECT_EQ(controller.policy.eplb_update_interval, 7);
  EXPECT_DOUBLE_EQ(controller.policy.eplb_min_peak_load_improvement, 0.25);
  EXPECT_EQ(controller.policy.eplb_prepare_timeout_seconds, 13);
  EXPECT_EQ(controller.policy.eplb_policy_kind, "greedy");
  const auto& worker = actual.eplb_worker_config();
  EXPECT_TRUE(worker.enabled);
  EXPECT_EQ(worker.redundant_experts_num, 2);
  EXPECT_TRUE(worker.use_decode_only_load);
}

TEST_P(RuntimeOptionsCreatorTest, EplbOverridesBelongToOneInstance) {
  EPLBConfig& config = EPLBConfig::get_instance();
  config.enable_eplb(/*value=*/true)
      .redundant_experts_num(/*value=*/4)
      .eplb_update_interval(/*value=*/17)
      .eplb_min_peak_load_improvement(/*value=*/0.25);

  options_.enable_eplb(/*value=*/false)
      .redundant_experts_num(/*value=*/0)
      .eplb_update_interval(/*value=*/0)
      .eplb_min_peak_load_improvement(/*value=*/0.0);
  options_.initialize_eplb_options(config);
  Options inherited;
  inherited.initialize_eplb_options(config);
  const runtime::Options overridden = create_runtime_options(options_, {});
  const runtime::Options baseline = create_runtime_options(inherited, {});
  const EplbControllerConfig& controller = overridden.eplb_controller_config();
  const EplbWorkerConfig& worker = overridden.eplb_worker_config();

#if defined(USE_NPU)
  EXPECT_FALSE(controller.enabled);
  EXPECT_EQ(controller.policy.redundant_experts_num, 0);
  EXPECT_EQ(controller.policy.eplb_update_interval, 0);
  EXPECT_DOUBLE_EQ(controller.policy.eplb_min_peak_load_improvement, 0.0);
  EXPECT_FALSE(worker.enabled);
  EXPECT_EQ(worker.redundant_experts_num, 0);
#else
  EXPECT_TRUE(controller.enabled);
  EXPECT_EQ(controller.policy.redundant_experts_num, 4);
  EXPECT_EQ(controller.policy.eplb_update_interval, 17);
  EXPECT_DOUBLE_EQ(controller.policy.eplb_min_peak_load_improvement, 0.25);
  EXPECT_TRUE(worker.enabled);
  EXPECT_EQ(worker.redundant_experts_num, 4);
#endif

  EXPECT_TRUE(baseline.eplb_worker_config().enabled);
  EXPECT_EQ(baseline.eplb_worker_config().redundant_experts_num, 4);
  EXPECT_TRUE(baseline.eplb_controller_config().enabled);
  EXPECT_EQ(baseline.eplb_controller_config().policy.eplb_update_interval, 17);
  EXPECT_DOUBLE_EQ(
      baseline.eplb_controller_config().policy.eplb_min_peak_load_improvement,
      0.25);
  EXPECT_TRUE(config.enable_eplb());
  EXPECT_EQ(config.redundant_experts_num(), 4);
  EXPECT_EQ(config.eplb_update_interval(), 17);
  EXPECT_DOUBLE_EQ(config.eplb_min_peak_load_improvement(), 0.25);
}

TEST_P(RuntimeOptionsCreatorTest, PreservesDisaggregatedPdIdentity) {
  options_.model_path("/models/qwen")
      .model_id("qwen-instance")
      .enable_disagg_pd(true)
      .instance_role(InstanceRole::DECODE)
      .kv_cache_transfer_mode("PUSH")
      .transfer_listen_port(28123)
      .enable_service_routing(true)
      .server_idx(42);

  const runtime::Options actual = create_runtime_options(options_, {});

  EXPECT_EQ(actual.model_path(), "/models/qwen");
  EXPECT_EQ(actual.model_id(), "qwen-instance");
  EXPECT_TRUE(actual.enable_disagg_pd());
  EXPECT_EQ(actual.instance_role(), InstanceRole::DECODE);
  EXPECT_EQ(actual.kv_cache_transfer_mode(), "PUSH");
  EXPECT_EQ(actual.transfer_listen_port(), 28123);
  EXPECT_TRUE(actual.enable_service_routing());
  EXPECT_EQ(actual.server_idx(), 42);
}

TEST_P(RuntimeOptionsCreatorTest, EmbeddingOutputUsesInstanceSettings) {
  ModelConfig& config = ModelConfig::get_instance();
  config.enable_return_mm_full_embeddings(/*value=*/false)
      .enable_return_embedding_modality_tags(/*value=*/false);
  options_.enable_return_mm_full_embeddings(/*value=*/true)
      .enable_return_embedding_modality_tags(/*value=*/true);
  const runtime::Options full_output = create_runtime_options(options_, {});

  config.enable_return_mm_full_embeddings(/*value=*/true)
      .enable_return_embedding_modality_tags(/*value=*/true);
  Options defaults;
  defaults.multimodal(GetParam());
  const runtime::Options pooled_output = create_runtime_options(defaults, {});

  EXPECT_TRUE(full_output.enable_return_mm_full_embeddings());
  EXPECT_TRUE(full_output.enable_return_embedding_modality_tags());
  EXPECT_FALSE(pooled_output.enable_return_mm_full_embeddings());
  EXPECT_FALSE(pooled_output.enable_return_embedding_modality_tags());
}

TEST_P(RuntimeOptionsCreatorTest, ModelImplementationFollowsEachInstance) {
  ModelConfig& config = ModelConfig::get_instance();
  config.model_impl(/*value=*/"native");
  options_.model_impl(/*value=*/"py");
  const runtime::Options python = create_runtime_options(options_, {});

  config.model_impl(/*value=*/"python");
  options_.model_impl(/*value=*/"native");
  const runtime::Options native = create_runtime_options(options_, {});
  Options defaults;
  defaults.multimodal(GetParam());
  const runtime::Options default_runtime = create_runtime_options(defaults, {});

  EXPECT_EQ(python.model_impl(), "py");
  EXPECT_EQ(native.model_impl(), "native");
  EXPECT_TRUE(default_runtime.model_impl().empty());
}

TEST_P(RuntimeOptionsCreatorTest,
       PythonExecutionSettingsUseIndependentInstanceSnapshots) {
  ExecutionConfig& config = ExecutionConfig::get_instance();
  config.enable_dsa_multi_stream(/*value=*/false)
      .enable_attn_dp_weight_sharding(/*value=*/true);
  options_.enable_dsa_multi_stream(/*value=*/true)
      .enable_attn_dp_weight_sharding(/*value=*/false);
  const runtime::Options enabled = create_runtime_options(options_, {});

  config.enable_dsa_multi_stream(/*value=*/true)
      .enable_attn_dp_weight_sharding(/*value=*/false);
  options_.enable_dsa_multi_stream(/*value=*/false)
      .enable_attn_dp_weight_sharding(/*value=*/true);
  const runtime::Options disabled = create_runtime_options(options_, {});

  Options default_options;
  default_options.multimodal(GetParam());
  config.enable_attn_dp_weight_sharding(/*value=*/true);
  const runtime::Options defaults = create_runtime_options(default_options, {});
  options_.enable_dsa_multi_stream(/*value=*/true)
      .enable_attn_dp_weight_sharding(/*value=*/false);
  config.enable_dsa_multi_stream(/*value=*/false)
      .enable_attn_dp_weight_sharding(/*value=*/false);

  EXPECT_TRUE(enabled.enable_dsa_multi_stream());
  EXPECT_FALSE(enabled.enable_attn_dp_weight_sharding());
  EXPECT_FALSE(disabled.enable_dsa_multi_stream());
  EXPECT_TRUE(disabled.enable_attn_dp_weight_sharding());
  EXPECT_FALSE(defaults.enable_dsa_multi_stream());
  EXPECT_FALSE(defaults.enable_attn_dp_weight_sharding());
}

TEST_P(RuntimeOptionsCreatorTest,
       ParallelExecutionUsesIndependentInstanceSnapshots) {
  ParallelConfig& config = ParallelConfig::get_instance();
  config.layerwise_split_size(/*value=*/1)
      .enable_mm_encoder_dp(/*value=*/false);
  options_.layerwise_split_size(/*value=*/2)
      .enable_mm_encoder_dp(/*value=*/true);
  const runtime::Options first = create_runtime_options(options_, {});

  Options second_options;
  second_options.multimodal(GetParam())
      .layerwise_split_size(/*value=*/1)
      .enable_mm_encoder_dp(/*value=*/false);
  config.layerwise_split_size(/*value=*/4).enable_mm_encoder_dp(/*value=*/true);
  const runtime::Options second = create_runtime_options(second_options, {});

  options_.layerwise_split_size(/*value=*/4)
      .enable_mm_encoder_dp(/*value=*/false);
  second_options.layerwise_split_size(/*value=*/2)
      .enable_mm_encoder_dp(/*value=*/true);
  config.layerwise_split_size(/*value=*/8).enable_mm_encoder_dp(/*value=*/true);
  Options default_options;
  default_options.multimodal(GetParam());
  const runtime::Options defaults = create_runtime_options(default_options, {});

  EXPECT_EQ(first.layerwise_split_size(), 2);
  EXPECT_TRUE(first.enable_mm_encoder_dp());
  EXPECT_EQ(second.layerwise_split_size(), 1);
  EXPECT_FALSE(second.enable_mm_encoder_dp());
  EXPECT_EQ(defaults.layerwise_split_size(), 1);
  EXPECT_FALSE(defaults.enable_mm_encoder_dp());
}

TEST_P(RuntimeOptionsCreatorTest, KvSplitUsesIndependentInstanceSnapshots) {
  ParallelConfig& config = ParallelConfig::get_instance();
  for (const int32_t kv_split_size : {0, 1, 2}) {
    SCOPED_TRACE(kv_split_size);
    config.kv_split_size(/*value=*/8).cp_size(/*value=*/8);
    options_.kv_split_size(kv_split_size).cp_size(/*value=*/4);
    const runtime::Options first = create_runtime_options(options_, {});

    config.kv_split_size(/*value=*/2).cp_size(/*value=*/2);
    options_.kv_split_size(/*value=*/4).cp_size(/*value=*/8);
    const runtime::Options second = create_runtime_options(options_, {});

    options_.kv_split_size(/*value=*/1).cp_size(/*value=*/1);
    config.kv_split_size(/*value=*/16).cp_size(/*value=*/16);

    EXPECT_EQ(first.kv_split_size(), kv_split_size);
    EXPECT_EQ(first.cp_size(), 4);
    EXPECT_EQ(second.kv_split_size(), 4);
    EXPECT_EQ(second.cp_size(), 8);
  }

  Options default_options;
  default_options.multimodal(GetParam()).cp_size(/*value=*/4);
  const runtime::Options defaults = create_runtime_options(default_options, {});
  EXPECT_EQ(defaults.kv_split_size(), 1);
  EXPECT_EQ(defaults.cp_size(), 4);
}

TEST_P(RuntimeOptionsCreatorTest,
       IndexerCacheDtypeUsesIndependentInstanceSnapshots) {
  KVCacheConfig& config = KVCacheConfig::get_instance();
  config.indexer_cache_dtype(/*value=*/"int8");
  options_.indexer_cache_dtype(/*value=*/"auto");
  const runtime::Options ordinary = create_runtime_options(options_, {});

  Options quantized_options;
  quantized_options.multimodal(GetParam())
      .indexer_cache_dtype(/*value=*/"int8");
  config.indexer_cache_dtype(/*value=*/"auto");
  const runtime::Options quantized =
      create_runtime_options(quantized_options, {});

  options_.indexer_cache_dtype(/*value=*/"int8");
  quantized_options.indexer_cache_dtype(/*value=*/"auto");
  config.indexer_cache_dtype(/*value=*/"int8");
  Options default_options;
  default_options.multimodal(GetParam());
  const runtime::Options defaults = create_runtime_options(default_options, {});

  EXPECT_EQ(ordinary.indexer_cache_dtype(), "auto");
  EXPECT_EQ(quantized.indexer_cache_dtype(), "int8");
  EXPECT_EQ(defaults.indexer_cache_dtype(), "auto");
}

TEST_P(RuntimeOptionsCreatorTest,
       GraphExecutionUsesIndependentInstanceSnapshots) {
  ExecutionConfig& config = ExecutionConfig::get_instance();
  config.enable_fia_decode(/*value=*/false)
      .enable_torch_compile(/*value=*/true)
      .enable_graph_vmm_pool(/*value=*/true)
      .enable_graph_mm_encoder(/*value=*/false)
      .mm_encoder_graph_capture_shapes(/*value=*/8);
  options_.enable_fia_decode(/*value=*/true)
      .enable_torch_compile(/*value=*/false)
      .enable_graph_vmm_pool(/*value=*/false)
      .enable_graph_mm_encoder(/*value=*/true)
      .mm_encoder_graph_capture_shapes(/*value=*/12);
  const runtime::Options first = create_runtime_options(options_, {});

  options_.enable_fia_decode(/*value=*/false)
      .enable_torch_compile(/*value=*/true)
      .enable_graph_vmm_pool(/*value=*/true)
      .enable_graph_mm_encoder(/*value=*/false)
      .mm_encoder_graph_capture_shapes(/*value=*/0);
  config.enable_fia_decode(/*value=*/true)
      .enable_torch_compile(/*value=*/false)
      .enable_graph_vmm_pool(/*value=*/false)
      .enable_graph_mm_encoder(/*value=*/true)
      .mm_encoder_graph_capture_shapes(/*value=*/12);
  const runtime::Options second = create_runtime_options(options_, {});

  options_.enable_fia_decode(/*value=*/true)
      .enable_torch_compile(/*value=*/false)
      .enable_graph_vmm_pool(/*value=*/false)
      .enable_graph_mm_encoder(/*value=*/true)
      .mm_encoder_graph_capture_shapes(/*value=*/24);
  config.enable_torch_compile(/*value=*/true)
      .mm_encoder_graph_capture_shapes(/*value=*/24);
  Options default_options;
  default_options.multimodal(GetParam());
  const runtime::Options defaults = create_runtime_options(default_options, {});

  EXPECT_TRUE(first.enable_fia_decode());
  EXPECT_FALSE(first.enable_torch_compile());
  EXPECT_FALSE(first.enable_graph_vmm_pool());
  EXPECT_TRUE(first.enable_graph_mm_encoder());
  EXPECT_EQ(first.mm_encoder_graph_capture_shapes(), 12);
  EXPECT_FALSE(second.enable_fia_decode());
  EXPECT_TRUE(second.enable_torch_compile());
  EXPECT_TRUE(second.enable_graph_vmm_pool());
  EXPECT_FALSE(second.enable_graph_mm_encoder());
  EXPECT_EQ(second.mm_encoder_graph_capture_shapes(), 0);
  EXPECT_FALSE(defaults.enable_fia_decode());
  EXPECT_FALSE(defaults.enable_torch_compile());
  EXPECT_TRUE(defaults.enable_graph_vmm_pool());
  EXPECT_FALSE(defaults.enable_graph_mm_encoder());
  EXPECT_EQ(defaults.mm_encoder_graph_capture_shapes(), 8);
}

TEST_P(RuntimeOptionsCreatorTest, ConcurrencyLimitUsesInstanceOptions) {
  for (const int32_t limit : {0, 3, 200}) {
    SCOPED_TRACE(limit);
    options_.max_concurrent_requests(limit);
    ServiceConfig::get_instance().max_concurrent_requests(1);

    const runtime::Options actual = create_runtime_options(options_, {});
    options_.max_concurrent_requests(2);
    ServiceConfig::get_instance().max_concurrent_requests(2);

    EXPECT_EQ(actual.max_concurrent_requests(), limit);
  }
}

TEST_P(RuntimeOptionsCreatorTest, RandomSeedUsesAnIndependentInstanceSnapshot) {
  ExecutionConfig& config = ExecutionConfig::get_instance();
  for (const int32_t seed : {-1, 0, 42}) {
    SCOPED_TRACE(seed);
    options_.random_seed(seed);
    config.random_seed(101);

    const runtime::Options first = create_runtime_options(options_, {});
    options_.random_seed(202);
    config.random_seed(303);

    Options second_options;
    second_options.multimodal(GetParam()).random_seed(404);
    const runtime::Options second = create_runtime_options(second_options, {});

    EXPECT_EQ(first.random_seed(), seed);
    EXPECT_EQ(second.random_seed(), 404);
  }
}

TEST_P(RuntimeOptionsCreatorTest, ProfilingUsesIndependentInstanceSnapshots) {
  ProfileConfig& config = ProfileConfig::get_instance();
  config.profile_backend("cuda").profile_dir("/global profiles");
  options_.profile_backend("ascend").profile_dir("/instance profiles/run one");
  const runtime::Options first = create_runtime_options(options_, {});

  options_.profile_backend("torch").profile_dir("");
  config.profile_backend("ascend").profile_dir("/changed global profiles");
  const runtime::Options second = create_runtime_options(options_, {});

  options_.profile_backend("cuda").profile_dir("/changed instance profiles");
  config.profile_backend("cuda").profile_dir("/latest global profiles");
  EXPECT_EQ(first.profile_backend(), "ascend");
  EXPECT_EQ(first.profile_dir(), "/instance profiles/run one");
  EXPECT_EQ(second.profile_backend(), "torch");
  EXPECT_TRUE(second.profile_dir().empty());
}

TEST_P(RuntimeOptionsCreatorTest, DpFairTokenBudgetUsesInstanceOptions) {
  for (const bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    options_.enable_dp_fair_token_budget(enabled);
    SchedulerConfig::get_instance().enable_dp_fair_token_budget(!enabled);

    const runtime::Options actual = create_runtime_options(options_, {});
    options_.enable_dp_fair_token_budget(!enabled);
    SchedulerConfig::get_instance().enable_dp_fair_token_budget(enabled);

    EXPECT_EQ(actual.enable_dp_fair_token_budget(), enabled);
  }
}

TEST_P(RuntimeOptionsCreatorTest, JsonObjectOutputUsesInstanceOptions) {
  for (const bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    options_.enable_json_object_output(enabled);
    ServiceConfig::get_instance().enable_json_object_output(!enabled);

    const runtime::Options actual = create_runtime_options(options_, {});
    options_.enable_json_object_output(!enabled);
    ServiceConfig::get_instance().enable_json_object_output(enabled);

    EXPECT_EQ(actual.enable_json_object_output(), enabled);
  }
}

TEST_P(RuntimeOptionsCreatorTest, OwnsDevicesAndConvertsShmMegabytesToBytes) {
  options_.input_shm_size(3).output_shm_size(5).enable_shm(true);
  std::vector<torch::Device> devices = {torch::Device(torch::kCPU)};

  const runtime::Options actual = create_runtime_options(options_, devices);
  devices.clear();
  options_.input_shm_size(7);

  ASSERT_EQ(actual.devices().size(), 1);
  EXPECT_EQ(actual.devices().front(), torch::Device(torch::kCPU));
  EXPECT_TRUE(actual.enable_shm());
  EXPECT_EQ(actual.input_shm_size(), 3 * 1024 * 1024);
  EXPECT_EQ(actual.output_shm_size(), 5 * 1024 * 1024);
}

TEST_P(RuntimeOptionsCreatorTest, PreservesCacheAndSchedulingLimits) {
  options_.enable_prefix_cache(false)
      .max_cache_size(4096)
      .max_linear_state_cache_slots(23)
      .host_blocks_factor(1.5)
      .enable_schedule_overlap(false)
      .enable_chunked_prefill(true)
      .max_tokens_per_batch(1024)
      .max_tokens_per_chunk_for_prefill(256)
      .max_seqs_per_batch(7)
      .enable_graph(true)
      .enable_graph_double_buffer(false)
      .enable_graph_mode_decode_no_padding(true)
      .acl_graph_decode_batch_size_limit(7)
      .max_tokens_for_graph_mode(14);

  const runtime::Options actual = create_runtime_options(options_, {});

  EXPECT_FALSE(actual.enable_prefix_cache());
  EXPECT_EQ(actual.max_cache_size(), 4096);
  EXPECT_EQ(actual.max_linear_state_cache_slots(), 23);
  EXPECT_DOUBLE_EQ(actual.host_blocks_factor(), 1.5);
  EXPECT_FALSE(actual.enable_schedule_overlap());
  EXPECT_TRUE(actual.enable_chunked_prefill());
  EXPECT_EQ(actual.max_tokens_per_batch(), 1024);
  EXPECT_EQ(actual.max_tokens_per_chunk_for_prefill(), 256);
  EXPECT_EQ(actual.max_seqs_per_batch(), 7);
  EXPECT_TRUE(actual.enable_graph());
  EXPECT_FALSE(actual.enable_graph_double_buffer());
  EXPECT_TRUE(actual.enable_graph_mode_decode_no_padding());
  EXPECT_EQ(actual.acl_graph_decode_batch_size_limit(), 7);
  EXPECT_EQ(actual.max_tokens_for_graph_mode(), 14);
}

INSTANTIATE_TEST_SUITE_P(LoadingModes,
                         RuntimeOptionsCreatorTest,
                         ::testing::Bool());

}  // namespace
}  // namespace xllm

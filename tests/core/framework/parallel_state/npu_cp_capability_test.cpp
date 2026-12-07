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

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>

#include "core/framework/config/execution_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/parallel_config_validation.h"
#include "core/framework/config/scheduler_config.h"
#include "core/platform/platform.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

const EngineType kLlmEngine = EngineType::LLM;
const EngineType kSsmEngine = EngineType::SSM;
const EngineType kVlmEngine = EngineType::VLM;
const std::string kGlm52 = "glm_moe_dsa";
const std::string kGlm5Next = "glm5_next";
const std::string kQwen3 = "qwen3";
const std::string kQwen35 = "qwen3_5";
const std::string kQwen35Text = "qwen3_5_text";

TEST(NpuCpCapabilityTest, VlmTextDecoderRetainsLlmCpCapabilityChecks) {
  ModelConfig& model_config = ModelConfig::get_instance();
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  const std::string original_impl = model_config.model_impl();
  const int32_t original_split = parallel_config.kv_split_size();
  const ExecutionConfig original_execution_config = execution_config;
  ScopeGuard restore([&] {
    model_config.model_impl(original_impl);
    parallel_config.kv_split_size(original_split);
    execution_config = original_execution_config;
  });
  model_config.model_impl("python");
  parallel_config.kv_split_size(1);
  execution_config.enable_graph(/*value=*/false);
  Options options;
  options.nnodes(/*value=*/4);
  options.task_type("generate").cp_size(2).dp_size(1).ep_size(1);
  EXPECT_FALSE(validate_context_parallel_config(options, kVlmEngine, kQwen3)
                   .has_value());
  options.dp_size(2);
  EXPECT_TRUE(validate_context_parallel_config(options, kVlmEngine, kQwen3)
                  .has_value());
  options.dp_size(1);
  EXPECT_TRUE(validate_context_parallel_config(options, kVlmEngine, kQwen35)
                  .has_value());
}

TEST(NpuCpCapabilityTest, VlmNativeDcpUsesTextDecoderLimits) {
  ModelConfig& model_config = ModelConfig::get_instance();
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  const std::string original_impl = model_config.model_impl();
  const int32_t original_split = parallel_config.kv_split_size();
  const bool original_fia = execution_config.enable_fia_decode();
  ScopeGuard restore([&] {
    model_config.model_impl(original_impl);
    parallel_config.kv_split_size(original_split);
    execution_config.enable_fia_decode(original_fia);
  });
  model_config.model_impl("native");
  parallel_config.kv_split_size(2);
  execution_config.enable_fia_decode(/*value=*/false);
  Options options;
  options.nnodes(/*value=*/8);
  options.task_type("generate")
      .cp_size(1)
      .dp_size(1)
      .ep_size(1)
      .is_local(true)
      .npu_kernel_backend("TORCH")
      .enable_eplb(false)
      .expert_parallel_degree(1)
      .host_blocks_factor(0.0)
      .enable_fia_decode(/*value=*/true);
  EXPECT_EQ(validate_context_parallel_config(options, kVlmEngine, kQwen35Text),
            validate_context_parallel_config(options, kLlmEngine, kQwen35Text));
  EXPECT_EQ(validate_context_parallel_config(options, kVlmEngine, kQwen35Text)
                .has_value(),
            Platform::is_ascend950());
  EXPECT_EQ(validate_context_parallel_config(options, kVlmEngine, kQwen35)
                .has_value(),
            Platform::is_ascend950());
  options.enable_fia_decode(/*value=*/false);
  execution_config.enable_fia_decode(/*value=*/true);
  const std::string expected_error =
      Platform::is_ascend950() ? "Qwen3.5 DCP is not supported on Ascend950"
                               : "enable_fia_decode=true";
  EXPECT_NE(validate_context_parallel_config(options, kVlmEngine, kQwen35Text)
                .value_or(/*default_value=*/"")
                .find(expected_error),
            std::string::npos);

  options.enable_fia_decode(/*value=*/true).enable_disagg_pd(/*value=*/true);
  execution_config.enable_fia_decode(/*value=*/false);
  EXPECT_TRUE(validate_context_parallel_config(options, kVlmEngine, kQwen35Text)
                  .has_value());
}

TEST(NpuCpCapabilityTest, PythonDcpRejectsCrossDpGroupsBeforePcpEarlyReturn) {
  ModelConfig& model_config = ModelConfig::get_instance();
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  const std::string original_model_impl = model_config.model_impl();
  const int32_t original_kv_split_size = parallel_config.kv_split_size();
  ScopeGuard config_guard([&] {
    model_config.model_impl(original_model_impl);
    parallel_config.kv_split_size(original_kv_split_size);
  });
  model_config.model_impl("python");
  parallel_config.kv_split_size(2);
  Options options;
  options.nnodes(/*value=*/8);
  options.cp_size(1).dp_size(2).instance_role(InstanceRole::DECODE);

  const std::optional<std::string> error =
      validate_context_parallel_config(options, kLlmEngine, kGlm52);
  ASSERT_TRUE(error.has_value());
  EXPECT_NE(error->find("Python DCP requires dp_size == 1"), std::string::npos);

  model_config.model_impl("py");
  EXPECT_TRUE(validate_context_parallel_config(options, kLlmEngine, kGlm52)
                  .has_value());
  options.dp_size(1);
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kGlm52)
                   .has_value());
  options.dp_size(2);
  parallel_config.kv_split_size(1);
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kGlm52)
                   .has_value());
  parallel_config.kv_split_size(2);
  model_config.model_impl("native");
  EXPECT_TRUE(validate_context_parallel_config(options, kLlmEngine, kGlm52)
                  .has_value());
}

TEST(NpuCpCapabilityTest, PythonCpAllowsAclGraphAndRejectsTorchCompile) {
  ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  ModelConfig& model_config = ModelConfig::get_instance();
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  const ExecutionConfig original_execution_config = execution_config;
  const std::string original_model_impl = model_config.model_impl();
  const int32_t original_kv_split_size = parallel_config.kv_split_size();
  ScopeGuard config_guard([&] {
    parallel_config.kv_split_size(original_kv_split_size);
    model_config.model_impl(original_model_impl);
    execution_config = original_execution_config;
  });
  execution_config.enable_torch_compile(/*value=*/true)
      .enable_graph(/*value=*/false);
  model_config.model_impl("python");
  parallel_config.kv_split_size(1);

  Options options;
  options.nnodes(/*value=*/16);
  options.task_type("generate")
      .cp_size(4)
      .dp_size(1)
      .ep_size(16)
      .instance_role(/*value=*/InstanceRole::PREFILL)
      .enable_graph(/*value=*/true)
      .enable_torch_compile(/*value=*/false);
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kGlm52)
                   .has_value());

  options.enable_graph(/*value=*/false);
  execution_config.enable_graph(/*value=*/true);
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kGlm52)
                   .has_value());

  options.enable_torch_compile(/*value=*/true);
  execution_config.enable_torch_compile(/*value=*/false);
  EXPECT_NE(validate_context_parallel_config(options, kLlmEngine, kGlm52)
                .value_or(std::string{})
                .find(/*str=*/"enable_torch_compile=false"),
            std::string::npos);
}

TEST(NpuCpCapabilityTest, PythonCpPreservesQwenAndRestrictsGlm) {
  ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  ModelConfig& model_config = ModelConfig::get_instance();
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  const ExecutionConfig original_execution_config = execution_config;
  const std::string original_model_impl = model_config.model_impl();
  const int32_t original_kv_split_size = parallel_config.kv_split_size();
  ScopeGuard config_guard([&] {
    parallel_config.kv_split_size(original_kv_split_size);
    model_config.model_impl(original_model_impl);
    execution_config = original_execution_config;
  });
  execution_config.enable_graph(/*value=*/false);
  model_config.model_impl("python");
  parallel_config.kv_split_size(1);

  Options options;
  options.nnodes(/*value=*/16);
  options.task_type("generate")
      .cp_size(4)
      .dp_size(1)
      .ep_size(16)
      .instance_role(InstanceRole::PREFILL)
      .enable_graph(false)
      .speculative_algorithm("MTP");
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kQwen3)
                   .has_value());
  EXPECT_FALSE(validate_context_parallel_config(options, kSsmEngine, kQwen3)
                   .has_value());
  EXPECT_FALSE(validate_context_parallel_config(options, kSsmEngine, kGlm52)
                   .has_value());

  options.speculative_algorithm("DSpark");
  EXPECT_NE(validate_context_parallel_config(options, kSsmEngine, kGlm52)
                .value_or(std::string{})
                .find(/*str=*/"aux-hidden-capture"),
            std::string::npos);

  options.cp_size(1).instance_role(InstanceRole::DECODE).enable_disagg_pd(true);
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kGlm52)
                   .has_value());
  options.cp_size(4)
      .instance_role(InstanceRole::PREFILL)
      .enable_disagg_pd(false)
      .speculative_algorithm("MTP");

  // EP topology validation belongs to model construction, not this Python CP
  // capability gate.
  options.ep_size(2);
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kGlm52)
                   .has_value());

  parallel_config.kv_split_size(2);
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kQwen3)
                   .has_value());
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kGlm52)
                   .has_value());

  parallel_config.kv_split_size(1);
  EXPECT_NE(validate_context_parallel_config(
                options, kLlmEngine, /*model_type=*/"glm_moe_dsa_mtp")
                .value_or("")
                .find("model_type=glm_moe_dsa_mtp"),
            std::string::npos);

  parallel_config.kv_split_size(3);
  EXPECT_NE(validate_context_parallel_config(options, kLlmEngine, kGlm52)
                .value_or(std::string{})
                .find(/*str=*/"positive divisor of cp_size"),
            std::string::npos);
}

TEST(NpuCpCapabilityTest, PythonGlm5NextCapabilityGate) {
  ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  ModelConfig& model_config = ModelConfig::get_instance();
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  SchedulerConfig& scheduler_config = SchedulerConfig::get_instance();
  const ExecutionConfig original_execution_config = execution_config;
  const std::string original_model_impl = model_config.model_impl();
  const int32_t original_kv_split_size = parallel_config.kv_split_size();
  const bool original_mix_batch = scheduler_config.enable_mix_batch();
  ScopeGuard config_guard([&] {
    scheduler_config.enable_mix_batch(original_mix_batch);
    parallel_config.kv_split_size(original_kv_split_size);
    model_config.model_impl(original_model_impl);
    execution_config = original_execution_config;
  });
  model_config.model_impl("python");
  execution_config.enable_graph(/*value=*/false);
  parallel_config.kv_split_size(1);
  scheduler_config.enable_mix_batch(false);

  Options options;
  options.nnodes(/*value=*/8);
  options.task_type("generate")
      .cp_size(2)
      .dp_size(1)
      .ep_size(1)
      .instance_role(InstanceRole::PREFILL)
      .enable_graph(/*value=*/false)
      .enable_chunked_prefill(/*value=*/false)
      .enable_prefix_cache(/*value=*/false)
      .enable_schedule_overlap(/*value=*/false);
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                   .has_value());

  options.instance_role(InstanceRole::DEFAULT);
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                   .has_value());
  options.instance_role(InstanceRole::PREFILL);

  execution_config.enable_graph(/*value=*/true);
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                   .has_value());

  EXPECT_NE(validate_context_parallel_config(options, kSsmEngine, kGlm5Next)
                .value_or(std::string{})
                .find(/*str=*/"target-side speculative verification"),
            std::string::npos);

  execution_config.enable_graph(/*value=*/false);
  for (int32_t dp_size : {1, 2}) {
    for (int32_t ep_size : {1, 2, 8}) {
      options.dp_size(dp_size).ep_size(ep_size);
      EXPECT_FALSE(
          validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
              .has_value());
    }
  }
  options.dp_size(1);
  for (int32_t ep_size : {0, 3}) {
    options.ep_size(ep_size);
    EXPECT_NE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                  .value_or(std::string{})
                  .find(/*str=*/"ep_size to be a positive divisor"),
              std::string::npos);
  }
  options.ep_size(1);

  options.expert_parallel_degree(2).ep_size(8);
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                   .has_value());
  options.ep_size(4);
  EXPECT_NE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                .value_or(std::string{})
                .find(/*str=*/"ep_size equal to world_size"),
            std::string::npos);
  options.expert_parallel_degree(1).ep_size(1);

  parallel_config.kv_split_size(2);
  EXPECT_NE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                .value_or(std::string{})
                .find(/*str=*/"kv_split_size == 1"),
            std::string::npos);
  parallel_config.kv_split_size(1);

  options.enable_chunked_prefill(/*value=*/true);
  EXPECT_NE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                .value_or(std::string{})
                .find(/*str=*/"enable_chunked_prefill=false"),
            std::string::npos);
  options.enable_chunked_prefill(/*value=*/false);

  scheduler_config.enable_mix_batch(true);
  EXPECT_FALSE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                   .has_value());
  EXPECT_TRUE(scheduler_config.enable_mix_batch());
  scheduler_config.enable_mix_batch(false);

  options.enable_prefix_cache(/*value=*/true);
  EXPECT_NE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                .value_or(std::string{})
                .find(/*str=*/"enable_prefix_cache=false"),
            std::string::npos);
  options.enable_prefix_cache(/*value=*/false);

  options.enable_schedule_overlap(/*value=*/true);
  EXPECT_NE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                .value_or(std::string{})
                .find(/*str=*/"enable_schedule_overlap=false"),
            std::string::npos);
  options.enable_schedule_overlap(/*value=*/false);

  options.enable_disagg_pd(true);
  EXPECT_NE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                .value_or(std::string{})
                .find(/*str=*/"disaggregated PD"),
            std::string::npos);
  options.instance_role(InstanceRole::DEFAULT);
  EXPECT_NE(validate_context_parallel_config(options, kLlmEngine, kGlm5Next)
                .value_or(std::string{})
                .find(/*str=*/"disaggregated PD"),
            std::string::npos);
}

TEST(NpuCpCapabilityTest, PythonGlmMtpSupportsCpWithDecodeAclGraph) {
  ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  ModelConfig& model_config = ModelConfig::get_instance();
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  const ExecutionConfig original_execution_config = execution_config;
  const std::string original_model_impl = model_config.model_impl();
  const int32_t original_kv_split_size = parallel_config.kv_split_size();
  const int32_t original_cp_size = parallel_config.cp_size();
  ScopeGuard config_guard([&] {
    parallel_config.cp_size(original_cp_size);
    parallel_config.kv_split_size(original_kv_split_size);
    model_config.model_impl(original_model_impl);
    execution_config = original_execution_config;
  });
  model_config.model_impl("python");
  execution_config.enable_graph(/*value=*/true);
  parallel_config.cp_size(2).kv_split_size(2);

  Options options;
  options.nnodes(/*value=*/16);
  options.task_type("generate")
      .cp_size(2)
      .dp_size(1)
      .ep_size(1)
      .instance_role(InstanceRole::DEFAULT)
      .enable_graph(true)
      .speculative_algorithm("MTP");
  EXPECT_FALSE(validate_context_parallel_config(options, kSsmEngine, kGlm52)
                   .has_value());

  // The automatic KV split follows CP and uses the same DCP owners during
  // prefill, target verification and draft decoding.
  options.instance_role(InstanceRole::PREFILL).enable_disagg_pd(true);
  parallel_config.kv_split_size(0);
  EXPECT_FALSE(validate_context_parallel_config(options, kSsmEngine, kGlm52)
                   .has_value());
}

}  // namespace
}  // namespace xllm

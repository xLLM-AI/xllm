/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <gtest/gtest.h>

#include <cstdint>

#include "common/options.h"
#include "core/framework/config/parallel_config_validation.h"
#include "core/util/scope_guard.h"
#include "framework/config/parallel_config.h"

namespace xllm {
namespace {

const EngineType kLlmEngine = EngineType::LLM;
const std::string kDeepSeekV4 = "deepseek_v4";
const std::string kGlm52 = "glm_moe_dsa";

Options make_cp_options(int32_t world_size) {
  Options options;
  options.nnodes(world_size)
      .cp_size(/*value=*/2)
      .dp_size(1)
      .ep_size(world_size)
      .task_type("generate")
      .instance_role(InstanceRole::PREFILL)
      .speculative_algorithm("Suffix");
  return options;
}

TEST(MluCpCapabilityTest, AcceptsOrthogonalDeepseekV4TargetAndSuffix) {
  constexpr int32_t kWorldSize = 8;
  const Options options = make_cp_options(kWorldSize);

  EXPECT_FALSE(
      validate_context_parallel_config(options, kLlmEngine, kDeepSeekV4)
          .has_value());
  Options suffix_decode_options = options;
  suffix_decode_options.num_speculative_tokens(/*value=*/2);
  EXPECT_FALSE(validate_context_parallel_config(
                   suffix_decode_options, kLlmEngine, kDeepSeekV4)
                   .has_value());
}

TEST(MluCpCapabilityTest, SupportsGlmPcpDcpAndRejectsLegacyDraftTargets) {
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  const int32_t original_kv_split = parallel_config.kv_split_size();
  const int32_t original_cp_size = parallel_config.cp_size();
  ScopeGuard restore([&] {
    parallel_config.kv_split_size(original_kv_split).cp_size(original_cp_size);
  });
  parallel_config.kv_split_size(/*value=*/3).cp_size(/*value=*/3);
  constexpr int32_t kWorldSize = 8;
  const Options options = make_cp_options(kWorldSize);
  Options glm_options = options;
  glm_options.enable_schedule_overlap(false);

  EXPECT_TRUE(validate_context_parallel_config(
                  options, kLlmEngine, /*model_type=*/"deepseek_v32")
                  .has_value());
  EXPECT_FALSE(validate_context_parallel_config(glm_options, kLlmEngine, kGlm52)
                   .has_value());

  glm_options.kv_split_size(/*value=*/kWorldSize);
  EXPECT_FALSE(validate_context_parallel_config(glm_options, kLlmEngine, kGlm52)
                   .has_value());
  glm_options.kv_split_size(/*value=*/2);
  EXPECT_FALSE(validate_context_parallel_config(glm_options, kLlmEngine, kGlm52)
                   .has_value());
  glm_options.kv_split_size(/*value=*/4);
  EXPECT_TRUE(validate_context_parallel_config(glm_options, kLlmEngine, kGlm52)
                  .has_value());
  glm_options.kv_split_size(/*value=*/0);
  EXPECT_EQ(glm_options.kv_split_size_effective(), 2);
  EXPECT_FALSE(validate_context_parallel_config(glm_options, kLlmEngine, kGlm52)
                   .has_value());
  glm_options.cp_size(/*value=*/4);
  EXPECT_EQ(glm_options.kv_split_size_effective(), 4);
  EXPECT_FALSE(validate_context_parallel_config(glm_options, kLlmEngine, kGlm52)
                   .has_value());

  EXPECT_TRUE(validate_context_parallel_config(
                  options, kLlmEngine, /*model_type=*/"deepseek_v4_mtp")
                  .has_value());
}

TEST(MluCpCapabilityTest, RejectsUnsupportedTopologyAndAcceptsMtp) {
  constexpr int32_t kWorldSize = 8;

  Options invalid_world = make_cp_options(kWorldSize);
  invalid_world.nnodes(/*value=*/7);
  EXPECT_TRUE(
      validate_context_parallel_config(invalid_world, kLlmEngine, kDeepSeekV4)
          .has_value());

  Options invalid_ep = make_cp_options(kWorldSize);
  invalid_ep.ep_size(4);
  EXPECT_TRUE(
      validate_context_parallel_config(invalid_ep, kLlmEngine, kDeepSeekV4)
          .has_value());

  Options mtp_options = make_cp_options(kWorldSize);
  mtp_options.speculative_algorithm(/*value=*/"MTP")
      .num_speculative_tokens(/*value=*/2);
  EXPECT_FALSE(validate_context_parallel_config(mtp_options, kLlmEngine, kGlm52)
                   .has_value());

  Options invalid_kv_split = make_cp_options(kWorldSize);
  invalid_kv_split.kv_split_size(/*value=*/2);
  EXPECT_TRUE(validate_context_parallel_config(
                  invalid_kv_split, kLlmEngine, kDeepSeekV4)
                  .has_value());
}

}  // namespace
}  // namespace xllm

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

#include "common/options.h"
#include "core/framework/config/parallel_config_validation.h"
#include "framework/config/parallel_config.h"

namespace xllm {
namespace {

Options make_cp_options(int32_t world_size) {
  Options options;
  options.nnodes(world_size);
  options.cp_size(2)
      .dp_size(1)
      .ep_size(world_size)
      .task_type("generate")
      .instance_role(InstanceRole::PREFILL)
      .speculative_algorithm("Suffix");
  ParallelConfig::get_instance().kv_split_size(1);
  return options;
}

TEST(MluCpCapabilityTest, AcceptsOrthogonalDeepseekV4TargetAndSuffix) {
  constexpr int32_t kWorldSize = 8;
  const Options options = make_cp_options(kWorldSize);

  EXPECT_FALSE(validate_context_parallel_config(options,
                                                /*engine_type=*/EngineType::LLM,
                                                /*model_type=*/"deepseek_v4")
                   .has_value());
  Options suffix_decode_options = options;
  suffix_decode_options.num_speculative_tokens(/*value=*/2);
  EXPECT_FALSE(validate_context_parallel_config(suffix_decode_options,
                                                /*engine_type=*/EngineType::LLM,
                                                /*model_type=*/"deepseek_v4")
                   .has_value());
}

TEST(MluCpCapabilityTest, SupportsGlmPcpDcpAndRejectsLegacyDraftTargets) {
  constexpr int32_t kWorldSize = 8;
  const Options options = make_cp_options(kWorldSize);
  Options glm_options = options;
  glm_options.enable_schedule_overlap(false);

  EXPECT_TRUE(validate_context_parallel_config(options,
                                               /*engine_type=*/EngineType::LLM,
                                               /*model_type=*/"deepseek_v32")
                  .has_value());
  EXPECT_FALSE(validate_context_parallel_config(glm_options,
                                                /*engine_type=*/EngineType::LLM,
                                                /*model_type=*/"glm_moe_dsa")
                   .has_value());

  ParallelConfig::get_instance().kv_split_size(kWorldSize);
  EXPECT_FALSE(validate_context_parallel_config(glm_options,
                                                /*engine_type=*/EngineType::LLM,
                                                /*model_type=*/"glm_moe_dsa")
                   .has_value());
  ParallelConfig::get_instance().kv_split_size(2);
  EXPECT_FALSE(validate_context_parallel_config(glm_options,
                                                /*engine_type=*/EngineType::LLM,
                                                /*model_type=*/"glm_moe_dsa")
                   .has_value());
  ParallelConfig::get_instance().kv_split_size(4);
  EXPECT_TRUE(validate_context_parallel_config(glm_options,
                                               /*engine_type=*/EngineType::LLM,
                                               /*model_type=*/"glm_moe_dsa")
                  .has_value());
  ParallelConfig::get_instance().kv_split_size(1);

  EXPECT_TRUE(validate_context_parallel_config(options,
                                               /*engine_type=*/EngineType::LLM,
                                               /*model_type=*/"deepseek_v4_mtp")
                  .has_value());
}

TEST(MluCpCapabilityTest, RejectsUnsupportedTopologyAndAcceptsMtp) {
  constexpr int32_t kWorldSize = 8;

  Options invalid_world = make_cp_options(kWorldSize);
  invalid_world.nnodes(/*value=*/7);
  EXPECT_TRUE(validate_context_parallel_config(invalid_world,
                                               /*engine_type=*/EngineType::LLM,
                                               /*model_type=*/"deepseek_v4")
                  .has_value());

  Options invalid_ep = make_cp_options(kWorldSize);
  invalid_ep.ep_size(4);
  EXPECT_TRUE(validate_context_parallel_config(invalid_ep,
                                               /*engine_type=*/EngineType::LLM,
                                               /*model_type=*/"deepseek_v4")
                  .has_value());

  Options mtp_options = make_cp_options(kWorldSize);
  mtp_options.speculative_algorithm(/*value=*/"MTP")
      .num_speculative_tokens(/*value=*/2);
  EXPECT_FALSE(validate_context_parallel_config(mtp_options,
                                                /*engine_type=*/EngineType::LLM,
                                                /*model_type=*/"glm_moe_dsa")
                   .has_value());

  Options invalid_kv_split = make_cp_options(kWorldSize);
  ParallelConfig::get_instance().kv_split_size(2);
  EXPECT_TRUE(validate_context_parallel_config(invalid_kv_split,
                                               /*engine_type=*/EngineType::LLM,
                                               /*model_type=*/"deepseek_v4")
                  .has_value());
  ParallelConfig::get_instance().kv_split_size(1);
}

}  // namespace
}  // namespace xllm

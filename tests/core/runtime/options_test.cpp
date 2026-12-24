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

#include "core/runtime/options.h"

#include <gtest/gtest.h>

#include "core/framework/config/execution_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/parallel_state/parallel_args.h"

namespace xllm::runtime {
namespace {

class RuntimeOptionsTest : public ::testing::Test {
 protected:
  void TearDown() override {
    ExecutionConfig::get_instance() = previous_execution_;
    ModelConfig::get_instance() = previous_model_;
  }

 private:
  const ExecutionConfig previous_execution_ = ExecutionConfig::get_instance();
  const ModelConfig previous_model_ = ModelConfig::get_instance();
};

TEST_F(RuntimeOptionsTest, BlockDiffusionRequiresPythonWhenEnabled) {
  Options options;
  options.model_impl(/*value=*/"native").num_speculative_tokens(/*value=*/5);
  for (const char* algorithm : {"DSpark", "DFlash", "DFlash2"}) {
    options.speculative_algorithm(algorithm);
    EXPECT_DEATH(options.validate_startup(), "requires --model_impl=python");
    EXPECT_DEATH(options.validate(/*model_type=*/"deepseek_v41"),
                 "requires --model_impl=python");
  }
  options.model_impl(/*value=*/"py").validate_startup();
}

TEST_F(RuntimeOptionsTest, EnabledShardingChecksIndependentPythonSnapshots) {
  const ParallelArgs parallel_args(/*rank=*/0,
                                   /*world_size=*/1,
                                   /*process_group=*/nullptr);
  ModelConfig::get_instance().model_impl(/*value=*/"native");
  ExecutionConfig::get_instance().enable_attn_dp_weight_sharding(
      /*value=*/false);
  for (const char* model_impl : {"python", "py"}) {
    SCOPED_TRACE(model_impl);
    Options source;
    source.model_impl(model_impl)
        .is_draft_engine(/*value=*/true)
        .enable_attn_dp_weight_sharding(/*value=*/true);
    const Options snapshot = source;
    source.model_impl(/*value=*/"native")
        .enable_attn_dp_weight_sharding(/*value=*/false);

    for (const char* model_type : {"glm_moe_dsa", "glm_moe_dsa_mtp"}) {
      SCOPED_TRACE(model_type);
      snapshot.validate(model_type);
      snapshot.validate(model_type, parallel_args);
    }
    for (const char* model_type : {"qwen3", ""}) {
      SCOPED_TRACE(model_type);
      EXPECT_DEATH(
          snapshot.validate(model_type),
          "enable_attn_dp_weight_sharding only supports Python GLM MLA models");
      EXPECT_DEATH(
          snapshot.validate(model_type, parallel_args),
          "enable_attn_dp_weight_sharding only supports Python GLM MLA models");
    }
  }
}

TEST_F(RuntimeOptionsTest, DisabledAndDefaultShardingIgnoreGlobalSettings) {
  const ParallelArgs parallel_args(/*rank=*/0,
                                   /*world_size=*/1,
                                   /*process_group=*/nullptr);
  ModelConfig::get_instance().model_impl(/*value=*/"native");
  ExecutionConfig::get_instance().enable_attn_dp_weight_sharding(
      /*value=*/true);
  for (const char* model_impl : {"python", "py"}) {
    SCOPED_TRACE(model_impl);
    Options defaults;
    defaults.model_impl(model_impl).is_draft_engine(/*value=*/true);
    defaults.validate(/*model_type=*/"qwen3");
    defaults.validate(/*model_type=*/"qwen3", parallel_args);

    Options source = defaults;
    source.enable_attn_dp_weight_sharding(/*value=*/false);
    const Options snapshot = source;
    source.enable_attn_dp_weight_sharding(/*value=*/true);
    snapshot.validate(/*model_type=*/"qwen3");
    snapshot.validate(/*model_type=*/"qwen3", parallel_args);
  }
}

TEST_F(RuntimeOptionsTest,
       NativeImplementationsIgnorePythonShardingRestriction) {
  const ParallelArgs parallel_args(/*rank=*/0,
                                   /*world_size=*/1,
                                   /*process_group=*/nullptr);
  ModelConfig::get_instance().model_impl(/*value=*/"python");
  ExecutionConfig::get_instance().enable_attn_dp_weight_sharding(
      /*value=*/true);
  for (const char* model_impl : {"", "native", "cpp"}) {
    SCOPED_TRACE(model_impl);
    Options options;
    options.model_impl(model_impl)
        .is_draft_engine(/*value=*/true)
        .enable_attn_dp_weight_sharding(/*value=*/true);
    options.validate(/*model_type=*/"qwen3");
    options.validate(/*model_type=*/"qwen3", parallel_args);
  }
}

}  // namespace
}  // namespace xllm::runtime

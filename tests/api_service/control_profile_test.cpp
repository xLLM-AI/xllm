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

#include <gtest/gtest.h>

#include <memory>

#include "core/common/options.h"
#include "core/distributed_runtime/master.h"
#include "core/distributed_runtime/master_manager.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/profile_config.h"
#include "core/platform/platform.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

class ProfileTestMaster final : public Master {
 public:
  using Master::Master;

  const ModelArgs* model_args() const override { return nullptr; }
};

TEST(ControlProfileTest, GateFollowsDefaultInstanceInsteadOfGlobalConfig) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "Master construction requires a visible device.";
  }
  ProfileConfig& config = ProfileConfig::get_instance();
  const bool previous_enabled = config.enable_online_profile();
  ParallelConfig& parallel = ParallelConfig::get_instance();
  const ParallelConfig previous_parallel = parallel;
  ScopeGuard restore([&] {
    config.enable_online_profile(previous_enabled);
    parallel = previous_parallel;
  });

  Options options;
  options.model_id("default");
  for (const bool instance_enabled : {false, true}) {
    SCOPED_TRACE(instance_enabled);
    config.enable_online_profile(!instance_enabled);
    MasterManager manager(std::make_unique<ProfileTestMaster>(
        options.enable_online_profile(instance_enabled)));
    const auto expected =
        instance_enabled ? StatusCode::UNKNOWN : StatusCode::UNAVAILABLE;
    EXPECT_EQ(manager.set_profiling(/*enable=*/true).code(), expected);
    EXPECT_EQ(manager.set_profiling(/*enable=*/false).code(), expected);
  }
}

}  // namespace
}  // namespace xllm

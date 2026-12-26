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

#include "api_service/control_service_impl.h"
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
  explicit ProfileTestMaster(const Options& options) : Master(options) {}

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
  options.backend(/*value=*/"llm").model_id(/*value=*/"default");
  constexpr char kDisabledMessage[] =
      "Profiling is disabled. Start the server with "
      "--enable_online_profile=true.";

  for (const bool instance_enabled : {false, true}) {
    SCOPED_TRACE(instance_enabled);
    config.enable_online_profile(!instance_enabled);
    auto manager =
        std::make_shared<MasterManager>(std::make_shared<ProfileTestMaster>(
            options.enable_online_profile(instance_enabled)));
    ControlServiceImpl service(manager);

    const StatusCode code =
        instance_enabled ? StatusCode::UNKNOWN : StatusCode::UNAVAILABLE;
    const Status start = service.start_profile();
    EXPECT_EQ(start.code(), code);
    EXPECT_EQ(start.message(),
              instance_enabled ? "Failed to start profiler" : kDisabledMessage);
    const Status stop = service.stop_profile();
    EXPECT_EQ(stop.code(), code);
    EXPECT_EQ(stop.message(),
              instance_enabled ? "Failed to stop profiler" : kDisabledMessage);
  }
}

}  // namespace
}  // namespace xllm

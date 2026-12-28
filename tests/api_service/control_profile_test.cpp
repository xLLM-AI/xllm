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
  explicit ProfileTestMaster(const Options& options)
      : Master(options, EngineType::LLM) {}

  const ModelArgs* model_args() const override { return nullptr; }
};

TEST(ControlProfileTest, MissingMasterPreservesErrorsRegardlessOfGlobalGate) {
  ProfileConfig& config = ProfileConfig::get_instance();
  const bool previous_enabled = config.enable_online_profile();
  ScopeGuard restore([&] { config.enable_online_profile(previous_enabled); });
  auto manager = std::make_shared<MasterManager>();
  ControlServiceImpl service(manager);

  for (const bool enabled : {false, true}) {
    config.enable_online_profile(enabled);
    const Status start = service.start_profile();
    EXPECT_EQ(start.code(), StatusCode::UNKNOWN);
    EXPECT_EQ(start.message(), "No master available to start profiling");
    const Status stop = service.stop_profile();
    EXPECT_EQ(stop.code(), StatusCode::UNKNOWN);
    EXPECT_EQ(stop.message(), "No master available to stop profiling");
  }
}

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

  Options disabled_options;
  disabled_options.backend(/*value=*/"llm")
      .enable_online_profile(/*value=*/false);
  Options enabled_options;
  enabled_options.backend(/*value=*/"llm")
      .enable_online_profile(/*value=*/true);
  auto manager = std::make_shared<MasterManager>();
  ASSERT_TRUE(manager->register_master(
      /*model_id=*/"disabled",
      std::make_unique<ProfileTestMaster>(disabled_options)));
  ASSERT_TRUE(manager->register_master(
      /*model_id=*/"enabled",
      std::make_unique<ProfileTestMaster>(enabled_options)));
  ControlServiceImpl service(manager);

  struct ProfileCase {
    const char* model_id;
    bool global_enabled;
    StatusCode expected_code;
    const char* start_message;
    const char* stop_message;
  };
  constexpr char kDisabledMessage[] =
      "Profiling is disabled. Start the server with "
      "--enable_online_profile=true.";
  const ProfileCase cases[] = {{"disabled",
                                true,
                                StatusCode::UNAVAILABLE,
                                kDisabledMessage,
                                kDisabledMessage},
                               {"enabled",
                                false,
                                StatusCode::UNKNOWN,
                                "Failed to start profiler",
                                "Failed to stop profiler"},
                               {"disabled",
                                true,
                                StatusCode::UNAVAILABLE,
                                kDisabledMessage,
                                kDisabledMessage}};

  // The stub has no profiling backend, so passing the gate reaches the
  // existing unsupported-master failure without starting a profiler.
  for (const ProfileCase& test_case : cases) {
    SCOPED_TRACE(test_case.model_id);
    ASSERT_TRUE(manager->set_default_model(test_case.model_id));
    config.enable_online_profile(test_case.global_enabled);
    const Status start = service.start_profile();
    const Status stop = service.stop_profile();
    EXPECT_EQ(start.code(), test_case.expected_code);
    EXPECT_EQ(start.message(), test_case.start_message);
    EXPECT_EQ(stop.code(), test_case.expected_code);
    EXPECT_EQ(stop.message(), test_case.stop_message);
  }
}

}  // namespace
}  // namespace xllm

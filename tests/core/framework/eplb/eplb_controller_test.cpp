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

#include "core/framework/eplb/eplb_controller.h"

#include <folly/Try.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "core/framework/config/eplb_config.h"
#include "core/framework/model/model_args.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/options.h"

namespace xllm {
namespace {

template <typename Input>
class EplbControllerTest : public testing::Test {
 protected:
  ~EplbControllerTest() override {
    EPLBConfig::get_instance() = previous_config_;
  }

 private:
  const EPLBConfig previous_config_ = EPLBConfig::get_instance();
};

using EplbInputs = testing::Types<ForwardInput>;
TYPED_TEST_SUITE(EplbControllerTest, EplbInputs);

ModelArgs make_model_args() {
  ModelArgs args;
  args.n_layers(1).n_routed_experts(2);
  return args;
}

TYPED_TEST(EplbControllerTest, ReturnsNullWhenDisabled) {
  EPLBConfig::get_instance().enable_eplb(true);
  EplbControllerConfig config;
  config.policy.redundant_experts_num = -1;
  config.policy.eplb_update_interval = -1;
  config.policy.eplb_min_peak_load_improvement =
      std::numeric_limits<double>::quiet_NaN();
  config.policy.eplb_prepare_timeout_seconds = 0;

  EXPECT_EQ(EplbController::create(ModelArgs{},
                                   /*worker_num=*/0,
                                   /*ep_size=*/0,
                                   std::move(config)),
            nullptr);
  EXPECT_TRUE(EPLBConfig::get_instance().enable_eplb());
}

TYPED_TEST(EplbControllerTest, AnnotatesInputsAndSubmitsWorkerResults) {
  EPLBConfig::get_instance().enable_eplb(false);
  std::unique_ptr<EplbController> controller =
      EplbController::create(make_model_args(),
                             /*worker_num=*/2,
                             /*ep_size=*/2,
                             EplbControllerConfig{.enabled = true});
  ASSERT_NE(controller, nullptr);

  std::vector<TypeParam> inputs;
  inputs.resize(2);
  inputs[0].token_ids_host = torch::tensor({1, 2}, torch::kInt64);
  inputs[1].token_ids_host = torch::tensor({3}, torch::kInt64);
  inputs[0].input_params.expert.eplb_decode_token_mask =
      torch::tensor({true, false}, torch::kBool);
  inputs[1].input_params.expert.eplb_decode_token_mask =
      torch::tensor({true}, torch::kBool);

  controller->annotate_inputs(inputs,
                              /*dp_token_counts=*/{2, 1},
                              /*allow_eplb_command=*/false);

  EXPECT_TRUE(torch::equal(inputs[0].input_params.expert.eplb_decode_token_mask,
                           torch::tensor({true, false, true}, torch::kBool)));
  EXPECT_TRUE(torch::equal(inputs[1].input_params.expert.eplb_decode_token_mask,
                           torch::tensor({true, false, true}, torch::kBool)));
  EXPECT_EQ(inputs[0].input_params.expert.eplb_info.activation_token, -1);
  EXPECT_EQ(inputs[1].input_params.expert.eplb_info.activation_token, -1);

  controller->on_step_dispatched(inputs, /*is_graph_warmup=*/false);
  std::vector<folly::Try<std::optional<RawForwardOutput>>> results;
  results.reserve(2);
  for (const std::vector<int64_t>& expert_load_data :
       std::vector<std::vector<int64_t>>{{1, 2}, {3, 4}}) {
    RawForwardOutput output;
    output.expert_load_data = expert_load_data;
    results.emplace_back(std::optional<RawForwardOutput>(std::move(output)));
  }
  controller->on_step_completed(results, /*is_graph_warmup=*/false);
}

TYPED_TEST(EplbControllerTest, AnnotatesGlobalMaskAcrossEmptyDpRank) {
  EPLBConfig::get_instance().enable_eplb(false);
  std::unique_ptr<EplbController> controller =
      EplbController::create(make_model_args(),
                             /*worker_num=*/2,
                             /*ep_size=*/2,
                             EplbControllerConfig{.enabled = true});
  ASSERT_NE(controller, nullptr);

  std::vector<TypeParam> inputs(2);
  inputs[0].token_ids_host = torch::tensor({1, 2}, torch::kInt64);
  inputs[0].input_params.expert.eplb_decode_token_mask =
      torch::tensor({false, true}, torch::kBool);
  // An empty DP rank has no local mask. The controller must materialize an
  // empty one before concatenating the global mask used by every rank.
  inputs[1].token_ids_host = torch::empty({0}, torch::kInt64);

  controller->annotate_inputs(inputs,
                              /*dp_token_counts=*/{2, 0},
                              /*allow_eplb_command=*/false);

  const torch::Tensor expected_mask =
      torch::tensor({false, true}, torch::kBool);
  for (const TypeParam& input : inputs) {
    EXPECT_TRUE(torch::equal(input.input_params.expert.eplb_decode_token_mask,
                             expected_mask));
    // The false eligibility bit must prevent a command from being handed out,
    // even while the input mask is still annotated.
    EXPECT_EQ(input.input_params.expert.eplb_info.activation_token, -1);
    EXPECT_EQ(input.input_params.expert.eplb_info.prepare_token, -1);
    EXPECT_EQ(input.input_params.expert.eplb_info.update_layer_id, -1);
  }
}

TYPED_TEST(EplbControllerTest, ActivatesOnlyAfterAllWorkersPrepare) {
  ModelArgs args;
  args.n_layers(1).n_routed_experts(4);
  EplbControllerConfig config{.enabled = true};
  config.policy.redundant_experts_num = 0;
  config.policy.eplb_update_interval = 0;
  config.policy.eplb_min_peak_load_improvement = 0;
  config.policy.eplb_prepare_timeout_seconds = 5;
  auto controller = EplbController::create(
      args, /*worker_num=*/2, /*ep_size=*/2, std::move(config));

  auto make_inputs = [&](bool allow_command) {
    std::vector<TypeParam> inputs(2);
    for (TypeParam& input : inputs) {
      input.token_ids_host = torch::tensor({1}, torch::kInt32);
      input.input_params.expert.eplb_decode_token_mask =
          torch::tensor({true}, torch::kBool);
    }
    controller->annotate_inputs(
        inputs, /*dp_token_counts=*/{1, 1}, allow_command);
    return inputs;
  };
  auto complete = [&](const std::vector<TypeParam>& inputs,
                      int64_t first_token,
                      int64_t second_token) {
    controller->on_step_dispatched(inputs, /*is_graph_warmup=*/false);
    std::vector<folly::Try<std::optional<RawForwardOutput>>> results;
    results.reserve(2);
    for (int32_t rank = 0; rank < 2; ++rank) {
      RawForwardOutput output;
      // Worker counters are cumulative across physical expert slots.
      output.expert_load_data = rank == 0 ? std::vector<int64_t>{100, 200}
                                          : std::vector<int64_t>{1, 2};
      output.prepared_token = rank == 0 ? first_token : second_token;
      results.emplace_back(std::optional<RawForwardOutput>(std::move(output)));
    }
    controller->on_step_completed(results, /*is_graph_warmup=*/false);
  };
  auto wait_for_command = [&](bool activation) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    auto inputs = make_inputs(/*allow_command=*/true);
    while (std::chrono::steady_clock::now() < deadline) {
      const EplbInfo& info = inputs.front().input_params.expert.eplb_info;
      if ((activation ? info.activation_token : info.prepare_token) > 0) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      inputs = make_inputs(/*allow_command=*/true);
    }
    return inputs;
  };

  complete(make_inputs(/*allow_command=*/false), -1, -1);
  auto prepare = wait_for_command(/*activation=*/false);
  const EplbInfo prepare_info = prepare.front().input_params.expert.eplb_info;
  ASSERT_GT(prepare_info.prepare_token, 0);
  ASSERT_EQ(prepare_info.prepare_layer_id, 0);
  ASSERT_EQ(prepare_info.expert_ids.size(), 4u);
  EXPECT_EQ(prepare[1].input_params.expert.eplb_info.prepare_token,
            prepare_info.prepare_token);

  complete(prepare, prepare_info.prepare_token, -1);
  const auto partial_deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
  while (std::chrono::steady_clock::now() < partial_deadline) {
    const auto inputs = make_inputs(/*allow_command=*/true);
    EXPECT_EQ(inputs.front().input_params.expert.eplb_info.update_layer_id, -1);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  // A worker's acknowledgement can arrive in a later overlap result. The
  // controller must retain the first worker's acknowledgement across steps.
  complete(
      make_inputs(/*allow_command=*/false), -1, prepare_info.prepare_token);
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  const auto prefill = make_inputs(/*allow_command=*/false);
  EXPECT_EQ(prefill.front().input_params.expert.eplb_info.update_layer_id, -1);
  auto activation = wait_for_command(/*activation=*/true);
  ASSERT_GT(activation.front().input_params.expert.eplb_info.activation_token,
            0);
  EXPECT_EQ(activation.front().input_params.expert.eplb_info.update_layer_id,
            0);
  EXPECT_EQ(activation[1].input_params.expert.eplb_info.activation_token,
            activation.front().input_params.expert.eplb_info.activation_token);
  complete(activation, -1, -1);
}

TYPED_TEST(EplbControllerTest, InjectedPolicyRemainsStableWhenGlobalsDisagree) {
  EPLBConfig& global = EPLBConfig::get_instance();
  global.enable_eplb(false)
      .redundant_experts_num(3)
      .eplb_update_interval(17)
      .eplb_min_peak_load_improvement(0.75)
      .eplb_prepare_timeout_seconds(19)
      .eplb_policy_kind("balanced");
  EplbControllerConfig config;
  config.enabled = true;
  config.policy.redundant_experts_num = 0;
  config.policy.eplb_update_interval = 0;
  config.policy.eplb_min_peak_load_improvement = 0.0;
  config.policy.eplb_prepare_timeout_seconds = 2;
  config.policy.eplb_policy_kind = "greedy";
  std::unique_ptr<EplbController> controller =
      EplbController::create(make_model_args(),
                             /*worker_num=*/2,
                             /*ep_size=*/2,
                             config);
  ASSERT_NE(controller, nullptr);
  config.policy.redundant_experts_num = 9;

  std::vector<TypeParam> inputs(1);
  controller->on_step_dispatched(inputs, /*is_graph_warmup=*/false);
  std::vector<folly::Try<std::optional<RawForwardOutput>>> results;
  results.reserve(2);
  for (int32_t rank = 0; rank < 2; ++rank) {
    RawForwardOutput output;
    // Two logical experts on two workers with no redundancy produce one
    // physical expert per worker, despite the conflicting global value.
    output.expert_load_data = {rank + 1};
    results.emplace_back(std::optional<RawForwardOutput>(std::move(output)));
  }
  controller->on_step_completed(results, /*is_graph_warmup=*/false);

  EXPECT_FALSE(global.enable_eplb());
  EXPECT_EQ(global.redundant_experts_num(), 3);
  EXPECT_EQ(global.eplb_update_interval(), 17);
  EXPECT_DOUBLE_EQ(global.eplb_min_peak_load_improvement(), 0.75);
  EXPECT_EQ(global.eplb_prepare_timeout_seconds(), 19);
  EXPECT_EQ(global.eplb_policy_kind(), "balanced");
}

TYPED_TEST(EplbControllerTest, RejectsInvalidEnabledTopologyBeforeRuntime) {
  const EplbControllerConfig config{.enabled = true};
  EXPECT_DEATH(EplbController::create(make_model_args(),
                                      /*worker_num=*/2,
                                      /*ep_size=*/1,
                                      config),
               "worker_num.*ep_size");
  EXPECT_DEATH(EplbController::create(make_model_args(),
                                      /*worker_num=*/3,
                                      /*ep_size=*/3,
                                      config),
               "divisible");
}

TYPED_TEST(EplbControllerTest,
           RuntimeOptionsCopiesRetainIndependentControllerConfig) {
  EplbControllerConfig config;
  config.enabled = true;
  config.policy.redundant_experts_num = 0;
  config.policy.eplb_update_interval = 7;
  config.policy.eplb_min_peak_load_improvement = 0.25;
  config.policy.eplb_prepare_timeout_seconds = 11;
  config.policy.eplb_policy_kind = "deepseek-hier";
  runtime::Options original;
  original.eplb_controller_config(std::move(config));

  runtime::Options target = original;
  runtime::Options draft = original;
  draft.is_draft_engine(true);
  original.eplb_controller_config().enabled = false;
  original.eplb_controller_config().policy.eplb_policy_kind = "greedy";

  for (const runtime::Options* copy : {&target, &draft}) {
    const EplbControllerConfig& copied = copy->eplb_controller_config();
    EXPECT_TRUE(copied.enabled);
    EXPECT_EQ(copied.policy.redundant_experts_num, 0);
    EXPECT_EQ(copied.policy.eplb_update_interval, 7);
    EXPECT_DOUBLE_EQ(copied.policy.eplb_min_peak_load_improvement, 0.25);
    EXPECT_EQ(copied.policy.eplb_prepare_timeout_seconds, 11);
    EXPECT_EQ(copied.policy.eplb_policy_kind, "deepseek-hier");
  }
}

}  // namespace
}  // namespace xllm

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

#include "core/framework/diffusion_accel/diffusion_accel_strategy.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace xllm {
namespace {

std::vector<double> make_time_grid(int64_t steps, double shift) {
  std::vector<double> grid;
  grid.reserve(static_cast<size_t>(steps + 1));
  for (int64_t index = 0; index <= steps; ++index) {
    const double base =
        1.0 - static_cast<double>(index) / static_cast<double>(steps);
    const double sigma = shift * base / (1.0 + (shift - 1.0) * base);
    grid.emplace_back(1.0 - sigma);
  }
  return grid;
}

AccelSchedulerStepFn make_euler_scheduler(const std::vector<double>& grid,
                                          int64_t& cursor) {
  return [&grid, &cursor](const torch::Tensor& velocity,
                          const torch::Tensor& /*timestep*/,
                          const torch::Tensor& sample) {
    const double dt = grid[static_cast<size_t>(cursor + 1)] -
                      grid[static_cast<size_t>(cursor)];
    ++cursor;
    return sample + static_cast<float>(dt) * velocity;
  };
}

torch::Tensor make_video_rows(int64_t total_rows) {
  return torch::arange(static_cast<float>(total_rows * 4),
                       torch::TensorOptions().dtype(torch::kFloat32))
             .reshape({1, total_rows, 4}) /
         100.0f;
}

torch::Tensor make_audio_rows(int64_t total_rows) {
  return torch::arange(static_cast<float>(total_rows * 2),
                       torch::TensorOptions().dtype(torch::kFloat32))
             .reshape({1, total_rows, 2}) /
         50.0f;
}

TEST(DiffusionAccelStrategyTest, DisabledPathAllocatesNoCache) {
  const int64_t steps = 6;
  const std::vector<double> video_grid = make_time_grid(steps, 12.0);
  const std::vector<double> audio_grid = make_time_grid(steps, 3.0);
  DiffusionAccelOptions options;
  options.enabled = false;

  DiffusionAccelStrategy strategy;
  strategy.initialize("disabled_request",
                      options,
                      video_grid,
                      audio_grid,
                      /*video_condition_rows=*/2,
                      /*audio_condition_rows=*/1,
                      DiffusionGridShape{2, 2, 2});
  EXPECT_TRUE(strategy.is_enabled() == false);
  EXPECT_EQ(strategy.active_cache_bytes(), 0);

  torch::Tensor video_rows = make_video_rows(10);
  torch::Tensor audio_rows = make_audio_rows(7);
  const torch::Tensor video_condition =
      video_rows.slice(/*dim=*/1, 0, 2).clone();
  const torch::Tensor audio_condition =
      audio_rows.slice(/*dim=*/1, 0, 1).clone();
  int64_t video_cursor = 0;
  int64_t audio_cursor = 0;
  int64_t forward_calls = 0;

  for (int64_t step = 0; step < steps; ++step) {
    torch::Tensor video_t = torch::tensor(
        {static_cast<float>(video_grid[static_cast<size_t>(step)])});
    torch::Tensor audio_t = torch::tensor(
        {static_cast<float>(audio_grid[static_cast<size_t>(step)])});
    AccelBeforeResult before = strategy.before_step(
        step, video_rows, audio_rows, [&]() -> AccelVelocityPair {
          ++forward_calls;
          return {torch::full_like(video_rows, 0.5f),
                  torch::full_like(audio_rows, -0.25f)};
        });
    EXPECT_EQ(before.branch, AccelBranch::REFRESH);
    EXPECT_EQ(before.reason, AccelReason::DISABLED);
    AccelAfterResult after = strategy.after_step(step,
                                                 video_rows,
                                                 audio_rows,
                                                 before.video_velocity,
                                                 before.audio_velocity);
    strategy.scheduler_step(video_rows,
                            audio_rows,
                            after.video_velocity,
                            after.audio_velocity,
                            video_t,
                            audio_t,
                            make_euler_scheduler(video_grid, video_cursor),
                            make_euler_scheduler(audio_grid, audio_cursor));
    AccelApplyResult applied =
        strategy.apply_correction(video_rows, audio_rows);
    EXPECT_FALSE(applied.applied_video);
    EXPECT_FALSE(applied.applied_audio);
    strategy.verify_step(step, video_cursor, audio_cursor);
    EXPECT_EQ(strategy.active_cache_bytes(), 0);
  }
  EXPECT_EQ(forward_calls, steps);
  EXPECT_TRUE(torch::equal(video_rows.slice(1, 0, 2), video_condition));
  EXPECT_TRUE(torch::equal(audio_rows.slice(1, 0, 1), audio_condition));
}

TEST(DiffusionAccelStrategyTest, RefreshReuseRefreshCorrectsOnce) {
  const int64_t steps = 10;
  const std::vector<double> video_grid = make_time_grid(steps, 12.0);
  const std::vector<double> audio_grid = make_time_grid(steps, 3.0);
  DiffusionAccelOptions options;
  options.enabled = true;
  options.threshold = 1000.0;
  options.warmup_steps = 1;
  options.tail_steps = 2;
  options.raic_gain = 0.5;
  options.velocity_gain = 0.5;
  options.log_steps = true;

  DiffusionAccelStrategy strategy;
  strategy.initialize("refresh_reuse_refresh",
                      options,
                      video_grid,
                      audio_grid,
                      /*video_condition_rows=*/2,
                      /*audio_condition_rows=*/1,
                      DiffusionGridShape{2, 2, 2});

  torch::Tensor video_rows = make_video_rows(10);
  torch::Tensor audio_rows = make_audio_rows(7);
  const torch::Tensor video_condition =
      video_rows.slice(/*dim=*/1, 0, 2).clone();
  const torch::Tensor audio_condition =
      audio_rows.slice(/*dim=*/1, 0, 1).clone();
  int64_t video_cursor = 0;
  int64_t audio_cursor = 0;
  int64_t forward_calls = 0;
  int64_t correction_steps = 0;

  for (int64_t step = 0; step < steps; ++step) {
    torch::Tensor video_t = torch::tensor(
        {static_cast<float>(video_grid[static_cast<size_t>(step)])});
    torch::Tensor audio_t = torch::tensor(
        {static_cast<float>(audio_grid[static_cast<size_t>(step)])});
    AccelBeforeResult before = strategy.before_step(
        step, video_rows, audio_rows, [&]() -> AccelVelocityPair {
          ++forward_calls;
          const float slide = static_cast<float>(0.2 * step);
          return {torch::full_like(video_rows, 0.5f + slide),
                  torch::full_like(audio_rows, -0.25f - slide)};
        });
    AccelAfterResult after = strategy.after_step(step,
                                                 video_rows,
                                                 audio_rows,
                                                 before.video_velocity,
                                                 before.audio_velocity);
    strategy.scheduler_step(video_rows,
                            audio_rows,
                            after.video_velocity,
                            after.audio_velocity,
                            video_t,
                            audio_t,
                            make_euler_scheduler(video_grid, video_cursor),
                            make_euler_scheduler(audio_grid, audio_cursor));
    AccelApplyResult applied =
        strategy.apply_correction(video_rows, audio_rows);
    if (applied.applied_video || applied.applied_audio) {
      ++correction_steps;
    }
    strategy.verify_step(step, video_cursor, audio_cursor);
  }

  EXPECT_EQ(forward_calls, 4);
  EXPECT_EQ(correction_steps, 1);
  EXPECT_TRUE(torch::equal(video_rows.slice(1, 0, 2), video_condition));
  EXPECT_TRUE(torch::equal(audio_rows.slice(1, 0, 1), audio_condition));
  const AccelSummary summary = strategy.summary();
  EXPECT_EQ(summary.total_steps, steps);
  EXPECT_EQ(summary.full_steps, 4);
  EXPECT_EQ(summary.reuse_steps, 6);
  EXPECT_EQ(summary.corrections, 1);
  EXPECT_GT(summary.peak_cache_bytes, 0);
  EXPECT_EQ(strategy.step_logs().size(), static_cast<size_t>(steps));
  strategy.reset();
  strategy.reset();
  EXPECT_EQ(strategy.active_cache_bytes(), 0);
}

TEST(DiffusionAccelStrategyTest, PeerRefreshForcesRefreshBeforeForward) {
  const int64_t steps = 6;
  const std::vector<double> video_grid = make_time_grid(steps, 12.0);
  const std::vector<double> audio_grid = make_time_grid(steps, 3.0);
  DiffusionAccelOptions options;
  options.enabled = true;
  options.threshold = 1000.0;
  options.warmup_steps = 0;
  options.tail_steps = 1;
  options.log_steps = true;

  int64_t peer_step = 2;
  DiffusionAccelStrategy strategy;
  strategy.initialize("peer_refresh",
                      options,
                      video_grid,
                      audio_grid,
                      /*video_condition_rows=*/2,
                      /*audio_condition_rows=*/1,
                      DiffusionGridShape{2, 2, 2},
                      /*sp_group=*/nullptr,
                      /*cfg_group=*/nullptr,
                      /*tp_group=*/nullptr,
                      [&peer_step](int32_t local_force, int32_t local_want) {
                        const int32_t peer_force = peer_step == 2 ? 1 : 0;
                        return std::array<int32_t, 2>{
                            (local_force > 0 || peer_force > 0) ? 1 : 0,
                            local_want > 0 ? 1 : 0};
                      });

  torch::Tensor video_rows = make_video_rows(10);
  torch::Tensor audio_rows = make_audio_rows(7);
  int64_t video_cursor = 0;
  int64_t audio_cursor = 0;
  int64_t forward_calls = 0;

  for (int64_t step = 0; step < steps; ++step) {
    peer_step = step;
    torch::Tensor video_t = torch::tensor(
        {static_cast<float>(video_grid[static_cast<size_t>(step)])});
    torch::Tensor audio_t = torch::tensor(
        {static_cast<float>(audio_grid[static_cast<size_t>(step)])});
    AccelBeforeResult before = strategy.before_step(
        step, video_rows, audio_rows, [&]() -> AccelVelocityPair {
          ++forward_calls;
          return {torch::full_like(video_rows, 0.1f),
                  torch::full_like(audio_rows, 0.2f)};
        });
    if (step == 2) {
      EXPECT_EQ(before.branch, AccelBranch::REFRESH);
      EXPECT_EQ(before.reason, AccelReason::PEER_REFRESH);
    }
    AccelAfterResult after = strategy.after_step(step,
                                                 video_rows,
                                                 audio_rows,
                                                 before.video_velocity,
                                                 before.audio_velocity);
    strategy.scheduler_step(video_rows,
                            audio_rows,
                            after.video_velocity,
                            after.audio_velocity,
                            video_t,
                            audio_t,
                            make_euler_scheduler(video_grid, video_cursor),
                            make_euler_scheduler(audio_grid, audio_cursor));
    strategy.apply_correction(video_rows, audio_rows);
    strategy.verify_step(step, video_cursor, audio_cursor);
  }
  EXPECT_EQ(forward_calls, 4);
  EXPECT_EQ(strategy.summary().peer_refresh, 1);
}

TEST(DiffusionAccelStrategyTest, NonFiniteLatentRefreshesAndClearsAnchors) {
  const int64_t steps = 6;
  const std::vector<double> video_grid = make_time_grid(steps, 12.0);
  const std::vector<double> audio_grid = make_time_grid(steps, 3.0);
  DiffusionAccelOptions options;
  options.enabled = true;
  options.threshold = 1000.0;
  options.warmup_steps = 1;
  options.tail_steps = 0;
  options.log_steps = true;

  DiffusionAccelStrategy strategy;
  strategy.initialize("nonfinite_state",
                      options,
                      video_grid,
                      audio_grid,
                      /*video_condition_rows=*/2,
                      /*audio_condition_rows=*/1,
                      DiffusionGridShape{2, 2, 2});
  torch::Tensor video_rows = make_video_rows(10);
  torch::Tensor audio_rows = make_audio_rows(7);
  int64_t video_cursor = 0;
  int64_t audio_cursor = 0;

  for (int64_t step = 0; step < steps; ++step) {
    if (step == 2) {
      video_rows.slice(/*dim=*/0, 0, 1)
          .slice(/*dim=*/1, 3, 4)
          .slice(/*dim=*/2, 0, 1)
          .fill_(std::numeric_limits<float>::quiet_NaN());
    }
    if (step == 3) {
      video_rows.slice(/*dim=*/0, 0, 1)
          .slice(/*dim=*/1, 3, 4)
          .slice(/*dim=*/2, 0, 1)
          .fill_(0.0f);
    }
    torch::Tensor video_t = torch::tensor(
        {static_cast<float>(video_grid[static_cast<size_t>(step)])});
    torch::Tensor audio_t = torch::tensor(
        {static_cast<float>(audio_grid[static_cast<size_t>(step)])});
    AccelBeforeResult before = strategy.before_step(
        step, video_rows, audio_rows, [&]() -> AccelVelocityPair {
          return {torch::full_like(video_rows, 0.1f),
                  torch::full_like(audio_rows, 0.2f)};
        });
    if (step == 2) {
      EXPECT_EQ(before.branch, AccelBranch::REFRESH);
      EXPECT_EQ(before.reason, AccelReason::INVALID_STATE);
    }
    if (step == 3) {
      EXPECT_EQ(before.branch, AccelBranch::REFRESH);
      EXPECT_EQ(before.reason, AccelReason::CACHE_NOT_READY);
    }
    AccelAfterResult after = strategy.after_step(step,
                                                 video_rows,
                                                 audio_rows,
                                                 before.video_velocity,
                                                 before.audio_velocity);
    strategy.scheduler_step(video_rows,
                            audio_rows,
                            after.video_velocity,
                            after.audio_velocity,
                            video_t,
                            audio_t,
                            make_euler_scheduler(video_grid, video_cursor),
                            make_euler_scheduler(audio_grid, audio_cursor));
    strategy.apply_correction(video_rows, audio_rows);
    strategy.verify_step(step, video_cursor, audio_cursor);
  }
}

}  // namespace
}  // namespace xllm

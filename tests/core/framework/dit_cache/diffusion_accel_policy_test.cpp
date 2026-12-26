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

#include "core/framework/dit_cache/diffusion_accel_policy.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <limits>
#include <vector>

namespace xllm {
namespace {

std::vector<double> make_shifted_t_grid(int64_t num_steps, double shift) {
  std::vector<double> grid;
  grid.reserve(static_cast<size_t>(num_steps + 1));
  for (int64_t i = 0; i <= num_steps; ++i) {
    const double base =
        1.0 - static_cast<double>(i) / static_cast<double>(num_steps);
    const double sigma = shift * base / (1.0 + (shift - 1.0) * base);
    grid.emplace_back(1.0 - sigma);
  }
  return grid;
}

DiffusionSchedulerStepFn make_euler_scheduler(const std::vector<double>& t_grid,
                                              int64_t& step_index) {
  return [&t_grid, &step_index](const torch::Tensor& velocity,
                                const torch::Tensor& /*timestep*/,
                                const torch::Tensor& suffix_rows) {
    const double dt = t_grid[static_cast<size_t>(step_index + 1)] -
                      t_grid[static_cast<size_t>(step_index)];
    ++step_index;
    return suffix_rows + static_cast<float>(dt) * velocity;
  };
}

TEST(DiffusionAccelPolicyTest, DisabledAllocatesZeroCacheAndAlwaysRefreshes) {
  const std::vector<double> t_video = make_shifted_t_grid(6, 12.0);
  const std::vector<double> t_audio = make_shifted_t_grid(6, 3.0);
  DiffusionAccelConfig config;
  config.enabled = false;
  DiffusionAccelPolicy policy;
  policy.initialize("req_disabled",
                    config,
                    t_video,
                    t_audio,
                    /*condition_rows_video=*/2,
                    /*condition_rows_audio=*/1,
                    DiffusionGridShape{2, 2, 2});

  EXPECT_EQ(policy.active_cache_bytes(), 0);
  torch::Tensor video_rows = torch::randn({1, 10, 4}, torch::kFloat32);
  torch::Tensor audio_rows = torch::randn({1, 5, 2}, torch::kFloat32);
  torch::Tensor cond_v_orig = video_rows.slice(1, 0, 2).clone();
  torch::Tensor cond_a_orig = audio_rows.slice(1, 0, 1).clone();
  int64_t sched_v = 0;
  int64_t sched_a = 0;
  int64_t forward_calls = 0;

  for (int64_t step = 0; step < 6; ++step) {
    torch::Tensor tv = torch::tensor({static_cast<float>(t_video[step])});
    torch::Tensor ta = torch::tensor({static_cast<float>(t_audio[step])});
    auto before = policy.before_step(
        step, video_rows, audio_rows, [&]() -> DiffusionVelocityPair {
          ++forward_calls;
          return {torch::full_like(video_rows, 0.5f),
                  torch::full_like(audio_rows, -0.25f)};
        });
    EXPECT_EQ(before.branch, DiffusionBranch::REFRESH);
    EXPECT_EQ(before.reason, DiffusionRefreshReason::DISABLED);
    EXPECT_EQ(policy.active_cache_bytes(), 0);
    auto after = policy.after_step(
        step, video_rows, audio_rows, before.video_velocity,
        before.audio_velocity);
    policy.scheduler_step(video_rows,
                          audio_rows,
                          after.video_velocity,
                          after.audio_velocity,
                          tv,
                          ta,
                          make_euler_scheduler(t_video, sched_v),
                          make_euler_scheduler(t_audio, sched_a));
    auto corr = policy.apply_correction(video_rows, audio_rows);
    EXPECT_FALSE(corr.applied_video);
    EXPECT_FALSE(corr.applied_audio);
    policy.verify_step(step, sched_v, sched_a);
  }
  EXPECT_EQ(forward_calls, 6);
  EXPECT_TRUE(torch::equal(video_rows.slice(1, 0, 2), cond_v_orig));
  EXPECT_TRUE(torch::equal(audio_rows.slice(1, 0, 1), cond_a_orig));
}

TEST(DiffusionAccelPolicyTest,
     ConditionRowsUntouchedAndRaicCorrectsWithoutDoubleApply) {
  const int64_t steps = 8;
  const std::vector<double> t_video = make_shifted_t_grid(steps, 2.0);
  const std::vector<double> t_audio = make_shifted_t_grid(steps, 1.5);
  DiffusionAccelConfig config;
  config.enabled = true;
  config.threshold = 100.0;  // Encourage reuse once two anchors exist.
  config.power = 3.0;
  config.force_last_step_refresh = true;
  config.log_steps = true;

  DiffusionAccelPolicy policy;
  policy.initialize("req_raic",
                    config,
                    t_video,
                    t_audio,
                    /*condition_rows_video=*/2,
                    /*condition_rows_audio=*/1,
                    DiffusionGridShape{2, 2, 2});

  torch::Tensor video_rows = torch::ones({1, 10, 4}, torch::kFloat32);
  torch::Tensor audio_rows = torch::ones({1, 5, 2}, torch::kFloat32);
  torch::Tensor cond_v_orig = video_rows.slice(1, 0, 2).clone();
  torch::Tensor cond_a_orig = audio_rows.slice(1, 0, 1).clone();

  int64_t sched_v = 0;
  int64_t sched_a = 0;
  int64_t forward_calls = 0;
  int64_t applied_corrections = 0;

  for (int64_t step = 0; step < steps; ++step) {
    const double tv_d = t_video[static_cast<size_t>(step)];
    const double ta_d = t_audio[static_cast<size_t>(step)];
    torch::Tensor tv = torch::tensor({static_cast<float>(tv_d)});
    torch::Tensor ta = torch::tensor({static_cast<float>(ta_d)});
    auto before = policy.before_step(
        step, video_rows, audio_rows, [&]() -> DiffusionVelocityPair {
          ++forward_calls;
          // Mildly nonlinear velocity so RAIC receives a non-zero residual.
          torch::Tensor vv =
              torch::full_like(video_rows, static_cast<float>(1.0 + 0.5 * tv_d * tv_d));
          torch::Tensor va =
              torch::full_like(audio_rows, static_cast<float>(0.5 - 0.3 * ta_d * ta_d));
          return {vv, va};
        });
    auto after = policy.after_step(
        step, video_rows, audio_rows, before.video_velocity,
        before.audio_velocity);
    policy.scheduler_step(video_rows,
                          audio_rows,
                          after.video_velocity,
                          after.audio_velocity,
                          tv,
                          ta,
                          make_euler_scheduler(t_video, sched_v),
                          make_euler_scheduler(t_audio, sched_a));
    auto corr = policy.apply_correction(video_rows, audio_rows);
    if (corr.applied_video || corr.applied_audio) {
      ++applied_corrections;
    }
    policy.verify_step(step, sched_v, sched_a);
  }

  EXPECT_EQ(forward_calls, 3);  // steps 0, 1, and final step 7
  EXPECT_EQ(applied_corrections, 1);
  EXPECT_TRUE(torch::equal(video_rows.slice(1, 0, 2), cond_v_orig));
  EXPECT_TRUE(torch::equal(audio_rows.slice(1, 0, 1), cond_a_orig));
  EXPECT_GT(policy.peak_cache_bytes(), 0);
  policy.reset();
  policy.reset();  // idempotent
  EXPECT_EQ(policy.active_cache_bytes(), 0);
}

TEST(DiffusionAccelPolicyTest, PeerInvalidationForcesSynchronizedRefresh) {
  const std::vector<double> t_video = make_shifted_t_grid(5, 2.0);
  const std::vector<double> t_audio = make_shifted_t_grid(5, 1.5);
  DiffusionAccelConfig config;
  config.enabled = true;
  config.threshold = 100.0;
  config.force_last_step_refresh = false;

  DiffusionAccelPolicy policy;
  int64_t step_ref = 0;
  policy.initialize(
      "req_peer",
      config,
      t_video,
      t_audio,
      0,
      0,
      DiffusionGridShape{2, 2, 2},
      nullptr,
      nullptr,
      nullptr,
      [&step_ref](int32_t local_force, int32_t local_want) {
        const int32_t peer_force = (step_ref == 2) ? 1 : 0;
        return std::array<int32_t, 2>{
            (local_force > 0 || peer_force > 0) ? 1 : 0,
            local_want > 0 ? 1 : 0};
      });

  torch::Tensor video_rows = torch::ones({1, 8, 2}, torch::kFloat32);
  torch::Tensor audio_rows = torch::ones({1, 4, 2}, torch::kFloat32);
  int64_t sched_v = 0;
  int64_t sched_a = 0;

  for (int64_t step = 0; step < 5; ++step) {
    step_ref = step;
    torch::Tensor tv = torch::tensor({static_cast<float>(t_video[step])});
    torch::Tensor ta = torch::tensor({static_cast<float>(t_audio[step])});
    auto before = policy.before_step(
        step, video_rows, audio_rows, [&]() -> DiffusionVelocityPair {
          return {torch::ones_like(video_rows), torch::ones_like(audio_rows)};
        });
    if (step == 2) {
      EXPECT_EQ(before.branch, DiffusionBranch::REFRESH);
      EXPECT_EQ(before.reason, DiffusionRefreshReason::PEER_FALLBACK);
    }
    auto after = policy.after_step(
        step, video_rows, audio_rows, before.video_velocity,
        before.audio_velocity);
    policy.scheduler_step(video_rows,
                          audio_rows,
                          after.video_velocity,
                          after.audio_velocity,
                          tv,
                          ta,
                          make_euler_scheduler(t_video, sched_v),
                          make_euler_scheduler(t_audio, sched_a));
    policy.apply_correction(video_rows, audio_rows);
    policy.verify_step(step, sched_v, sched_a);
  }
  EXPECT_EQ(policy.summary().peer_fallback_count, 1);
}

TEST(DiffusionAccelPolicyTest, NonFiniteLatentTriggersRefreshAndIsolation) {
  const std::vector<double> t_video = make_shifted_t_grid(4, 2.0);
  const std::vector<double> t_audio = make_shifted_t_grid(4, 1.5);
  DiffusionAccelConfig config;
  config.enabled = true;
  config.threshold = 100.0;

  DiffusionAccelPolicy req_a;
  DiffusionAccelPolicy req_b;
  req_a.initialize("req_a", config, t_video, t_audio, 0, 0, {2, 2, 2});
  req_b.initialize("req_b", config, t_video, t_audio, 0, 0, {2, 2, 2});

  torch::Tensor bad_video = torch::full(
      {1, 8, 2}, std::numeric_limits<float>::quiet_NaN(), torch::kFloat32);
  torch::Tensor good_video = torch::ones({1, 8, 2}, torch::kFloat32);
  torch::Tensor audio = torch::ones({1, 4, 2}, torch::kFloat32);

  auto before_a = req_a.before_step(
      1, bad_video, audio, [&]() -> DiffusionVelocityPair {
        return {torch::ones_like(bad_video), torch::ones_like(audio)};
      });
  EXPECT_EQ(before_a.branch, DiffusionBranch::REFRESH);
  EXPECT_EQ(before_a.reason, DiffusionRefreshReason::INVALID_STATE);

  auto before_b = req_b.before_step(
      0, good_video, audio, [&]() -> DiffusionVelocityPair {
        return {torch::ones_like(good_video), torch::ones_like(audio)};
      });
  EXPECT_EQ(before_b.branch, DiffusionBranch::REFRESH);
  EXPECT_EQ(before_b.reason, DiffusionRefreshReason::WARMUP_INITIAL);

  req_a.reset();
  EXPECT_EQ(req_a.active_cache_bytes(), 0);
  EXPECT_TRUE(req_b.is_initialized());
  req_b.reset();
  EXPECT_EQ(req_b.active_cache_bytes(), 0);
}

TEST(DiffusionAccelPolicyTest, WarmupTailAndPerModalityBetaAudioGain) {
  const int64_t steps = 8;
  const std::vector<double> t_video = make_shifted_t_grid(steps, 2.0);
  const std::vector<double> t_audio = make_shifted_t_grid(steps, 1.5);
  DiffusionAccelConfig config;
  config.enabled = true;
  config.threshold = 100.0;
  config.warmup_full_steps = 3;
  config.tail_full_steps = 2;
  config.sgve_beta_video = 0.0;
  config.sgve_beta_audio = 1.0;
  config.raic_gain = 0.4;
  config.raic_gain_audio = 0.0;

  DiffusionAccelPolicy policy;
  policy.initialize("req_warm_tail",
                    config,
                    t_video,
                    t_audio,
                    /*condition_rows_video=*/0,
                    /*condition_rows_audio=*/0,
                    DiffusionGridShape{2, 2, 2});

  torch::Tensor video_rows = torch::ones({1, 8, 2}, torch::kFloat32);
  torch::Tensor audio_rows = torch::ones({1, 4, 2}, torch::kFloat32);
  int64_t sched_v = 0;
  int64_t sched_a = 0;
  int64_t forward_calls = 0;
  int64_t video_corr = 0;
  int64_t audio_corr = 0;

  for (int64_t step = 0; step < steps; ++step) {
    const double tv_d = t_video[static_cast<size_t>(step)];
    const double ta_d = t_audio[static_cast<size_t>(step)];
    torch::Tensor tv = torch::tensor({static_cast<float>(tv_d)});
    torch::Tensor ta = torch::tensor({static_cast<float>(ta_d)});
    auto before = policy.before_step(
        step, video_rows, audio_rows, [&]() -> DiffusionVelocityPair {
          ++forward_calls;
          return {
              torch::full_like(video_rows, static_cast<float>(1.0 + tv_d)),
              torch::full_like(audio_rows, static_cast<float>(0.5 + 0.4 * ta_d))};
        });
    if (step < 3) {
      EXPECT_EQ(before.branch, DiffusionBranch::REFRESH);
      EXPECT_EQ(before.reason, DiffusionRefreshReason::WARMUP_INITIAL);
    } else if (step >= steps - 2) {
      EXPECT_EQ(before.branch, DiffusionBranch::REFRESH);
      EXPECT_EQ(before.reason, DiffusionRefreshReason::FORCE_LAST_STEP);
    } else {
      EXPECT_EQ(before.branch, DiffusionBranch::REUSE);
    }
    auto after = policy.after_step(
        step, video_rows, audio_rows, before.video_velocity,
        before.audio_velocity);
    if (step == 3) {
      // beta_video=0 holds anchor velocity at step 2 (1.0 + t_video[2]).
      EXPECT_NEAR(after.video_velocity[0][0][0].item<double>(),
                  1.0 + t_video[2],
                  1e-5);
      // beta_audio=1 extrapolates beyond anchor velocity at step 2.
      EXPECT_GT(after.audio_velocity[0][0][0].item<double>(),
                0.5 + 0.4 * t_audio[2]);
    }
    policy.scheduler_step(video_rows,
                          audio_rows,
                          after.video_velocity,
                          after.audio_velocity,
                          tv,
                          ta,
                          make_euler_scheduler(t_video, sched_v),
                          make_euler_scheduler(t_audio, sched_a));
    auto corr = policy.apply_correction(video_rows, audio_rows);
    if (corr.applied_video) {
      ++video_corr;
    }
    if (corr.applied_audio) {
      ++audio_corr;
    }
    policy.verify_step(step, sched_v, sched_a);
  }
  EXPECT_EQ(forward_calls, 5);  // steps 0,1,2,6,7
  EXPECT_EQ(video_corr, 1);
  EXPECT_EQ(audio_corr, 0);  // raic_gain_audio == 0 disables audio correction
  policy.reset();
  EXPECT_EQ(policy.active_cache_bytes(), 0);
}

TEST(DiffusionAccelPolicyTest,
     DenoisedX0ExtrapMatchesFlowMatchingFormulaAndResetsCleanly) {
  const int64_t steps = 6;
  const std::vector<double> t_video = make_shifted_t_grid(steps, 1.5);
  const std::vector<double> t_audio = make_shifted_t_grid(steps, 1.5);
  DiffusionAccelConfig config;
  config.enabled = true;
  config.threshold = 100.0;
  config.warmup_full_steps = 2;
  config.tail_full_steps = 1;
  config.sgve_beta_video = 0.0;
  config.sgve_beta_audio = 0.0;
  config.use_denoised_x0_extrap = true;

  DiffusionAccelPolicy policy;
  policy.initialize("req_x0",
                    config,
                    t_video,
                    t_audio,
                    0,
                    0,
                    DiffusionGridShape{2, 2, 2});

  // For constant clean target x1 = 3.0, velocity at t is (3 - x_t) / (1 - t).
  const float x1_target = 3.0f;
  torch::Tensor video_rows = torch::full({1, 8, 2}, 0.0f, torch::kFloat32);
  torch::Tensor audio_rows = torch::full({1, 4, 2}, -1.0f, torch::kFloat32);
  int64_t sched_v = 0;
  int64_t sched_a = 0;
  for (int64_t step = 0; step < steps; ++step) {
    const double t_d = t_video[static_cast<size_t>(step)];
    const double sigma = 1.0 - t_d;
    torch::Tensor tv = torch::tensor({static_cast<float>(t_d)});
    torch::Tensor ta = torch::tensor({static_cast<float>(t_d)});
    auto before = policy.before_step(
        step, video_rows, audio_rows, [&]() -> DiffusionVelocityPair {
          return {(x1_target - video_rows) / static_cast<float>(sigma),
                  (x1_target - audio_rows) / static_cast<float>(sigma)};
        });
    auto after = policy.after_step(
        step, video_rows, audio_rows, before.video_velocity,
        before.audio_velocity);
    if (step >= 2 && step < steps - 1) {
      const float expected_vv =
          (x1_target - video_rows[0][0][0].item<float>()) /
          static_cast<float>(sigma);
      EXPECT_NEAR(after.video_velocity[0][0][0].item<float>(),
                  expected_vv,
                  1e-4f);
    }
    policy.scheduler_step(video_rows,
                          audio_rows,
                          after.video_velocity,
                          after.audio_velocity,
                          tv,
                          ta,
                          make_euler_scheduler(t_video, sched_v),
                          make_euler_scheduler(t_audio, sched_a));
    policy.apply_correction(video_rows, audio_rows);
    policy.verify_step(step, sched_v, sched_a);
  }
  EXPECT_NEAR(video_rows[0][0][0].item<float>(), x1_target, 1e-4f);
  EXPECT_NEAR(audio_rows[0][0][0].item<float>(), x1_target, 1e-4f);
  policy.reset();
  EXPECT_EQ(policy.active_cache_bytes(), 0);
}

TEST(DiffusionAccelPolicyTest,
     AudioGateWeightTriggersJointRefreshWhenAudioJumps) {
  const int64_t steps = 5;
  const std::vector<double> t_video = make_shifted_t_grid(steps, 1.5);
  const std::vector<double> t_audio = make_shifted_t_grid(steps, 1.5);
  DiffusionAccelConfig config;
  config.enabled = true;
  config.threshold = 0.5;
  config.force_last_step_refresh = false;
  config.audio_gate_weight = 1.0;

  DiffusionAccelPolicy policy;
  policy.initialize("req_audio_gate",
                    config,
                    t_video,
                    t_audio,
                    0,
                    0,
                    DiffusionGridShape{2, 2, 2});

  torch::Tensor video_rows = torch::ones({1, 8, 2}, torch::kFloat32);
  torch::Tensor audio_rows = torch::ones({1, 4, 2}, torch::kFloat32);
  int64_t sched_v = 0;
  int64_t sched_a = 0;
  for (int64_t step = 0; step < steps; ++step) {
    if (step == 2) {
      // Inject a large audio jump while video stays nearly constant.
      audio_rows = audio_rows + 5.0f;
    }
    torch::Tensor tv = torch::tensor({static_cast<float>(t_video[step])});
    torch::Tensor ta = torch::tensor({static_cast<float>(t_audio[step])});
    auto before = policy.before_step(
        step, video_rows, audio_rows, [&]() -> DiffusionVelocityPair {
          return {torch::zeros_like(video_rows), torch::zeros_like(audio_rows)};
        });
    if (step == 2) {
      EXPECT_EQ(before.branch, DiffusionBranch::REFRESH);
      EXPECT_EQ(before.reason, DiffusionRefreshReason::SPECTRAL_GATE);
    }
    auto after = policy.after_step(
        step, video_rows, audio_rows, before.video_velocity,
        before.audio_velocity);
    policy.scheduler_step(video_rows,
                          audio_rows,
                          after.video_velocity,
                          after.audio_velocity,
                          tv,
                          ta,
                          make_euler_scheduler(t_video, sched_v),
                          make_euler_scheduler(t_audio, sched_a));
    policy.apply_correction(video_rows, audio_rows);
    policy.verify_step(step, sched_v, sched_a);
  }
  policy.reset();
  EXPECT_EQ(policy.active_cache_bytes(), 0);
}

}  // namespace
}  // namespace xllm

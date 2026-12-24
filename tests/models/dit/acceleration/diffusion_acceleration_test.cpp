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

#include "models/dit/acceleration/diffusion_acceleration.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace xllm {
namespace {

constexpr int64_t kGridFrames = 2;
constexpr int64_t kGridHeight = 4;
constexpr int64_t kGridWidth = 4;
constexpr int64_t kVideoFeatureDim = 2;
constexpr int64_t kVideoGenRows = kGridFrames * kGridHeight * kGridWidth;
constexpr int64_t kAudioGenRows = 6;
constexpr int64_t kAudioFeatureDim = 3;
constexpr int64_t kCondVideoRows = 3;
constexpr int64_t kCondAudioRows = 2;
constexpr double kConditionVideoValue = 7.5;
constexpr double kConditionAudioValue = -3.25;

torch::TensorOptions float32_options() {
  return torch::TensorOptions().dtype(torch::kFloat32);
}

bool tensor_all_finite(const torch::Tensor& tensor) {
  return tensor.defined() && tensor.numel() > 0 &&
         torch::isfinite(tensor).all().item<bool>();
}

std::vector<double> uniform_times(int64_t num_steps) {
  std::vector<double> times;
  times.reserve(static_cast<size_t>(num_steps + 1));
  for (int64_t index = 0; index <= num_steps; ++index) {
    times.push_back(static_cast<double>(index) /
                    static_cast<double>(num_steps));
  }
  return times;
}

torch::Tensor times_to_tensor(const std::vector<double>& times) {
  return torch::tensor(times, torch::TensorOptions().dtype(torch::kFloat64));
}

torch::Tensor make_base_video_field() {
  return torch::arange(0, kVideoGenRows * kVideoFeatureDim, float32_options())
                 .reshape({1, kVideoGenRows, kVideoFeatureDim}) *
             0.01 +
         0.5;
}

torch::Tensor make_base_audio_field() {
  return torch::arange(0, kAudioGenRows * kAudioFeatureDim, float32_options())
                 .reshape({1, kAudioGenRows, kAudioFeatureDim}) *
             0.01 +
         0.2;
}

torch::Tensor make_video_rows(int64_t condition_rows) {
  torch::Tensor generated =
      torch::arange(0, kVideoGenRows * kVideoFeatureDim, float32_options())
              .reshape({1, kVideoGenRows, kVideoFeatureDim}) *
          0.01 +
      1.0;
  torch::Tensor rows =
      torch::full({1, condition_rows + kVideoGenRows, kVideoFeatureDim},
                  kConditionVideoValue,
                  float32_options());
  if (condition_rows > 0) {
    rows.slice(1, condition_rows).copy_(generated);
  } else {
    rows.copy_(generated);
  }
  return rows;
}

torch::Tensor make_audio_rows(int64_t condition_rows) {
  torch::Tensor generated =
      torch::arange(0, kAudioGenRows * kAudioFeatureDim, float32_options())
              .reshape({1, kAudioGenRows, kAudioFeatureDim}) *
          0.03 +
      0.5;
  torch::Tensor rows =
      torch::full({1, condition_rows + kAudioGenRows, kAudioFeatureDim},
                  kConditionAudioValue,
                  float32_options());
  if (condition_rows > 0) {
    rows.slice(1, condition_rows).copy_(generated);
  } else {
    rows.copy_(generated);
  }
  return rows;
}

DiTAccelerationConfig make_config(bool enabled = true,
                                  double threshold = 0.3,
                                  double power = 3.0,
                                  int64_t max_reuse_steps = 4) {
  DiTAccelerationConfig config;
  config.enabled = enabled;
  config.spectral_threshold = threshold;
  config.spectral_power = power;
  config.max_reuse_steps = max_reuse_steps;
  return config;
}

DiTAccelerationRequestConfig make_request(
    const DiTAccelerationConfig& config,
    const std::vector<double>& video_times,
    const std::vector<double>& audio_times,
    int64_t cond_video_rows = kCondVideoRows,
    int64_t cond_audio_rows = kCondAudioRows,
    const std::string& request_id = "request-0") {
  DiTAccelerationRequestConfig request;
  request.request_id = request_id;
  request.config = config;
  request.video_times = times_to_tensor(video_times);
  request.audio_times = times_to_tensor(audio_times);
  request.num_condition_video_rows = cond_video_rows;
  request.num_condition_audio_rows = cond_audio_rows;
  request.video_spatial_grid =
      DiTAccelerationSpatialGrid{kGridFrames, kGridHeight, kGridWidth};
  return request;
}

// Velocity function returns the generated-suffix velocities of the next step.
using VelocityFn = std::function<std::pair<torch::Tensor, torch::Tensor>(
    const torch::Tensor& video_rows,
    const torch::Tensor& audio_rows,
    int64_t step,
    double video_time,
    double audio_time)>;

std::pair<torch::Tensor, torch::Tensor> pack_prediction(
    const std::pair<torch::Tensor, torch::Tensor>& generated_velocity,
    const torch::Tensor& video_rows,
    const torch::Tensor& audio_rows,
    int64_t condition_video_rows,
    int64_t condition_audio_rows) {
  torch::Tensor video_prediction = torch::zeros_like(video_rows);
  torch::Tensor audio_prediction = torch::zeros_like(audio_rows);
  if (condition_video_rows > 0) {
    video_prediction.slice(1, 0, condition_video_rows).fill_(12345.0);
  }
  if (condition_audio_rows > 0) {
    audio_prediction.slice(1, 0, condition_audio_rows).fill_(-12345.0);
  }
  torch::Tensor video_generated =
      condition_video_rows > 0 ? video_prediction.slice(1, condition_video_rows)
                               : video_prediction;
  torch::Tensor audio_generated =
      condition_audio_rows > 0 ? audio_prediction.slice(1, condition_audio_rows)
                               : audio_prediction;
  video_generated.copy_(generated_velocity.first.to(video_rows.scalar_type()));
  audio_generated.copy_(generated_velocity.second.to(audio_rows.scalar_type()));
  return {video_prediction, audio_prediction};
}

// Simulates the MiniMax-H3 scheduler step: generated += dt * velocity.
DiTAccelerationModalityStepFn make_scheduler_step_fn(double dt,
                                                     int64_t condition_rows) {
  return
      [dt, condition_rows](torch::Tensor& rows, const torch::Tensor& velocity) {
        torch::Tensor generated =
            condition_rows > 0 ? rows.slice(1, condition_rows) : rows;
        torch::Tensor updated =
            generated.to(torch::kFloat32) + velocity.to(torch::kFloat32) * dt;
        generated.copy_(updated.to(generated.scalar_type()));
      };
}

using StepHook = std::function<
    void(int64_t step, torch::Tensor& video_rows, torch::Tensor& audio_rows)>;

std::vector<DiTAccelerationStepLog> run_denoising(
    DiffusionAccelerationStrategy& strategy,
    DiTAccelerationRequestContext& context,
    torch::Tensor& video_rows,
    torch::Tensor& audio_rows,
    int64_t num_steps,
    const std::vector<double>& video_times,
    const std::vector<double>& audio_times,
    int64_t condition_video_rows,
    int64_t condition_audio_rows,
    const VelocityFn& velocity_fn,
    int64_t* forward_calls,
    std::string* error,
    const StepHook& hook = nullptr,
    bool apply_correction = true) {
  for (int64_t step = 0; step < num_steps; ++step) {
    if (hook) {
      hook(step, video_rows, audio_rows);
    }
    const double video_time = video_times[step];
    const double audio_time = audio_times[step];
    const double video_dt = video_times[step + 1] - video_time;
    const double audio_dt = audio_times[step + 1] - audio_time;
    const DiTAccelerationForwardFn forward_fn = [&]() {
      ++(*forward_calls);
      std::pair<torch::Tensor, torch::Tensor> velocity =
          velocity_fn(video_rows, audio_rows, step, video_time, audio_time);
      return pack_prediction(velocity,
                             video_rows,
                             audio_rows,
                             condition_video_rows,
                             condition_audio_rows);
    };
    DiTAccelerationBeforeStepResult before =
        strategy.before_step(context, video_rows, audio_rows, step, forward_fn);
    if (!before.ok) {
      *error = "before_step failed: " + before.error;
      return {};
    }
    DiTAccelerationAfterStepResult after =
        strategy.after_step(context,
                            video_rows,
                            audio_rows,
                            before.video_velocity,
                            before.audio_velocity,
                            before,
                            step);
    if (!after.ok) {
      *error = "after_step failed: " + after.error;
      return {};
    }
    DiTAccelerationSchedulerStepResult scheduler = strategy.scheduler_step(
        context,
        video_rows,
        audio_rows,
        after.video_velocity,
        after.audio_velocity,
        step,
        make_scheduler_step_fn(video_dt, condition_video_rows),
        make_scheduler_step_fn(audio_dt, condition_audio_rows));
    if (!scheduler.ok) {
      *error = "scheduler_step failed: " + scheduler.error;
      return {};
    }
    if (apply_correction) {
      DiTAccelerationCorrectionResult correction =
          strategy.apply_correction(context, video_rows, audio_rows, step);
      if (!correction.ok) {
        *error = "apply_correction failed: " + correction.error;
        return {};
      }
    }
    DiTAccelerationVerifyResult verify = strategy.verify_step(context, step);
    if (!verify.ok) {
      *error = "verify_step failed: " + verify.error;
      return {};
    }
  }
  return context.step_log();
}

VelocityFn constant_velocity(double video_value, double audio_value) {
  return
      [video_value, audio_value](
          const torch::Tensor&, const torch::Tensor&, int64_t, double, double) {
        return std::make_pair(torch::full({1, kVideoGenRows, kVideoFeatureDim},
                                          video_value,
                                          float32_options()),
                              torch::full({1, kAudioGenRows, kAudioFeatureDim},
                                          audio_value,
                                          float32_options()));
      };
}

class FakeDecisionSync final : public DiTAccelerationDecisionSync {
 public:
  explicit FakeDecisionSync(bool force_refresh)
      : force_refresh(force_refresh) {}
  bool any_refresh(bool local_refresh) override {
    ++calls;
    last_local = local_refresh;
    local_flags.push_back(local_refresh);
    return local_refresh || force_refresh;
  }
  bool force_refresh = false;
  int calls = 0;
  bool last_local = false;
  std::vector<bool> local_flags;
};

std::vector<DiTAccelerationTrigger> triggers_from_log(
    const std::vector<DiTAccelerationStepLog>& log) {
  std::vector<DiTAccelerationTrigger> triggers;
  triggers.reserve(log.size());
  for (const DiTAccelerationStepLog& entry : log) {
    triggers.push_back(entry.trigger);
  }
  return triggers;
}

std::vector<DiTAccelerationBranch> branches_from_log(
    const std::vector<DiTAccelerationStepLog>& log) {
  std::vector<DiTAccelerationBranch> branches;
  branches.reserve(log.size());
  for (const DiTAccelerationStepLog& entry : log) {
    branches.push_back(entry.branch);
  }
  return branches;
}

// ===========================================================================
// Configuration and request validation
// ===========================================================================

TEST(DiffusionAccelerationConfigTest, DefaultsAndValidation) {
  DiffusionAccelerationStrategy strategy;
  DiTAccelerationConfig defaults;
  EXPECT_FALSE(defaults.enabled);
  EXPECT_DOUBLE_EQ(defaults.spectral_threshold, 0.3);
  EXPECT_DOUBLE_EQ(defaults.spectral_power, 3.0);
  EXPECT_EQ(defaults.max_reuse_steps, 4);
  EXPECT_TRUE(strategy.validate_config(defaults).ok);

  DiTAccelerationConfig bad_threshold = make_config(true, 0.0);
  EXPECT_FALSE(strategy.validate_config(bad_threshold).ok);
  bad_threshold = make_config(true, -1.0);
  EXPECT_FALSE(strategy.validate_config(bad_threshold).ok);
  bad_threshold = make_config(true, std::numeric_limits<double>::quiet_NaN());
  EXPECT_FALSE(strategy.validate_config(bad_threshold).ok);
  bad_threshold = make_config(true, std::numeric_limits<double>::infinity());
  EXPECT_FALSE(strategy.validate_config(bad_threshold).ok);

  DiTAccelerationConfig bad_power = make_config(true, 0.3, 0.0);
  EXPECT_FALSE(strategy.validate_config(bad_power).ok);
  bad_power = make_config(true, 0.3, -2.0);
  EXPECT_FALSE(strategy.validate_config(bad_power).ok);
  bad_power = make_config(true, 0.3, std::numeric_limits<double>::quiet_NaN());
  EXPECT_FALSE(strategy.validate_config(bad_power).ok);

  DiTAccelerationConfig bad_reuse = make_config(true, 0.3, 3.0, -1);
  EXPECT_FALSE(strategy.validate_config(bad_reuse).ok);
  bad_reuse = make_config(true, 0.3, 3.0, 100000);
  EXPECT_FALSE(strategy.validate_config(bad_reuse).ok);
}

TEST(DiffusionAccelerationConfigTest, RequestValidationRejectsBadInputs) {
  DiffusionAccelerationStrategy strategy;
  const std::vector<double> times = uniform_times(4);
  DiTAccelerationRequestConfig request =
      make_request(make_config(), times, times);

  DiTAccelerationRequestConfig bad_times = request;
  std::vector<double> nan_times = times;
  nan_times[2] = std::numeric_limits<double>::quiet_NaN();
  bad_times.video_times = times_to_tensor(nan_times);
  std::unique_ptr<DiTAccelerationRequestContext> context;
  DiTAccelerationValidationResult result =
      strategy.initialize(bad_times, &context);
  EXPECT_FALSE(result.ok);
  EXPECT_FALSE(result.error.empty());
  EXPECT_EQ(context, nullptr);

  DiTAccelerationRequestConfig mismatched = request;
  mismatched.audio_times = times_to_tensor(uniform_times(3));
  EXPECT_FALSE(strategy.initialize(mismatched, &context).ok);

  DiTAccelerationRequestConfig short_times = request;
  short_times.video_times = times_to_tensor(std::vector<double>{0.0});
  short_times.audio_times = times_to_tensor(std::vector<double>{0.0});
  EXPECT_FALSE(strategy.initialize(short_times, &context).ok);

  DiTAccelerationRequestConfig bad_grid = request;
  bad_grid.video_spatial_grid = DiTAccelerationSpatialGrid{0, 4, 4};
  EXPECT_FALSE(strategy.initialize(bad_grid, &context).ok);

  DiTAccelerationRequestConfig bad_condition = request;
  bad_condition.num_condition_video_rows = -1;
  EXPECT_FALSE(strategy.initialize(bad_condition, &context).ok);

  DiTAccelerationRequestConfig bad_config =
      make_request(make_config(true, -0.5), times, times);
  EXPECT_FALSE(strategy.initialize(bad_config, &context).ok);

  EXPECT_TRUE(strategy.initialize(request, &context).ok);
  ASSERT_NE(context, nullptr);
  EXPECT_EQ(context->request_id(), "request-0");
  EXPECT_EQ(context->num_steps(), 4);
  EXPECT_FALSE(context->has_cached_state());
  EXPECT_TRUE(context->step_log().empty());
}

TEST(DiffusionAccelerationConfigTest, DisabledRequestAcceptsEmptyTimes) {
  DiffusionAccelerationStrategy strategy;
  DiTAccelerationRequestConfig request =
      make_request(make_config(false), {}, {});
  std::unique_ptr<DiTAccelerationRequestContext> context;
  EXPECT_TRUE(strategy.initialize(request, &context).ok);
  ASSERT_NE(context, nullptr);
  EXPECT_FALSE(context->enabled());
}

// ===========================================================================
// Disabled path: native loop, no caches
// ===========================================================================

TEST(DiffusionAccelerationBehaviorTest, DisabledPathRunsNativeLoopOnly) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 4;
  const std::vector<double> times = uniform_times(num_steps);
  ASSERT_TRUE(
      strategy
          .initialize(make_request(make_config(false), times, times), &context)
          .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  const torch::Tensor initial_video_generated =
      video_rows.slice(1, kCondVideoRows).clone();
  const torch::Tensor initial_audio_generated =
      audio_rows.slice(1, kCondAudioRows).clone();
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log =
      run_denoising(strategy,
                    *context,
                    video_rows,
                    audio_rows,
                    num_steps,
                    times,
                    times,
                    kCondVideoRows,
                    kCondAudioRows,
                    constant_velocity(0.25, -0.5),
                    &forward_calls,
                    &error);
  ASSERT_TRUE(error.empty()) << error;
  ASSERT_EQ(log.size(), static_cast<size_t>(num_steps));
  EXPECT_EQ(forward_calls, num_steps);
  for (const DiTAccelerationStepLog& entry : log) {
    EXPECT_EQ(entry.branch, DiTAccelerationBranch::kRefresh);
    EXPECT_EQ(entry.trigger, DiTAccelerationTrigger::kDisabled);
  }
  EXPECT_FALSE(context->has_cached_state());
  EXPECT_EQ(context->refresh_count(), 0);
  EXPECT_EQ(context->reuse_count(), 0);
  EXPECT_EQ(context->correction_count(), 0);
  // Generated rows advance with the true velocity over the full schedule.
  EXPECT_TRUE(torch::allclose(video_rows.slice(1, kCondVideoRows),
                              initial_video_generated + 0.25,
                              1e-5,
                              1e-5));
  EXPECT_TRUE(torch::allclose(audio_rows.slice(1, kCondAudioRows),
                              initial_audio_generated - 0.5,
                              1e-5,
                              1e-5));
  // Condition rows are never touched.
  EXPECT_TRUE(
      torch::all(video_rows.slice(1, 0, kCondVideoRows) == kConditionVideoValue)
          .item<bool>());
  EXPECT_TRUE(
      torch::all(audio_rows.slice(1, 0, kCondAudioRows) == kConditionAudioValue)
          .item<bool>());
}

// ===========================================================================
// Trigger sequence and cache warmup
// ===========================================================================

TEST(DiffusionAccelerationBehaviorTest, TriggerSequenceWithMaxReuse) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 12;
  const std::vector<double> times = uniform_times(num_steps);
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 0.3, 3.0, 4), times, times),
                              &context)
                  .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  const torch::Tensor initial_video_generated =
      video_rows.slice(1, kCondVideoRows).clone();
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log =
      run_denoising(strategy,
                    *context,
                    video_rows,
                    audio_rows,
                    num_steps,
                    times,
                    times,
                    kCondVideoRows,
                    kCondAudioRows,
                    constant_velocity(0.25, -0.5),
                    &forward_calls,
                    &error);
  ASSERT_TRUE(error.empty()) << error;
  ASSERT_EQ(log.size(), static_cast<size_t>(num_steps));

  const std::vector<DiTAccelerationTrigger> expected = {
      DiTAccelerationTrigger::kCacheNotReady,
      DiTAccelerationTrigger::kInsufficientHistory,
      DiTAccelerationTrigger::kReuseAccepted,
      DiTAccelerationTrigger::kReuseAccepted,
      DiTAccelerationTrigger::kReuseAccepted,
      DiTAccelerationTrigger::kReuseAccepted,
      DiTAccelerationTrigger::kMaxReuseReached,
      DiTAccelerationTrigger::kReuseAccepted,
      DiTAccelerationTrigger::kReuseAccepted,
      DiTAccelerationTrigger::kReuseAccepted,
      DiTAccelerationTrigger::kReuseAccepted,
      DiTAccelerationTrigger::kMaxReuseReached,
  };
  EXPECT_EQ(triggers_from_log(log), expected);
  EXPECT_EQ(forward_calls, 4);
  EXPECT_EQ(context->refresh_count(), 4);
  EXPECT_EQ(context->reuse_count(), 8);
  EXPECT_EQ(context->correction_count(), 2);
  // Constant velocity: RAIC error is zero and the trajectory is exact.
  EXPECT_TRUE(torch::allclose(video_rows.slice(1, kCondVideoRows),
                              initial_video_generated + 0.25,
                              1e-5,
                              1e-5));
  EXPECT_LT(log[6].video_correction_norm, 1e-5);

  const int64_t reuse_run = log[5].reuse_run_length;
  EXPECT_EQ(reuse_run, 4);
  EXPECT_EQ(log[6].reuse_run_length, 0);
  EXPECT_DOUBLE_EQ(log[6].video_sampling_time, times[6]);
}

TEST(DiffusionAccelerationBehaviorTest, ZeroVelocityReusesWithZeroGate) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 5;
  const std::vector<double> times = uniform_times(num_steps);
  ASSERT_TRUE(
      strategy.initialize(make_request(make_config(), times, times), &context)
          .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  const torch::Tensor initial_video = video_rows.clone();
  const torch::Tensor initial_audio = audio_rows.clone();
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log =
      run_denoising(strategy,
                    *context,
                    video_rows,
                    audio_rows,
                    num_steps,
                    times,
                    times,
                    kCondVideoRows,
                    kCondAudioRows,
                    constant_velocity(0.0, 0.0),
                    &forward_calls,
                    &error);
  ASSERT_TRUE(error.empty()) << error;
  EXPECT_EQ(forward_calls, 2);
  for (size_t step = 2; step < log.size(); ++step) {
    EXPECT_EQ(log[step].branch, DiTAccelerationBranch::kReuse);
    EXPECT_EQ(log[step].trigger, DiTAccelerationTrigger::kReuseAccepted);
    EXPECT_TRUE(log[step].gate_valid);
    EXPECT_LE(log[step].gate_value, 1e-12);
  }
  EXPECT_TRUE(torch::equal(video_rows, initial_video));
  EXPECT_TRUE(torch::equal(audio_rows, initial_audio));
}

TEST(DiffusionAccelerationBehaviorTest, SpectralChangeTriggersRefresh) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 5;
  const std::vector<double> times = uniform_times(num_steps);
  ASSERT_TRUE(
      strategy.initialize(make_request(make_config(), times, times), &context)
          .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  const torch::Tensor row_index =
      torch::arange(0, kVideoGenRows, float32_options())
          .reshape({1, kVideoGenRows, 1});
  const torch::Tensor perturbation =
      torch::where(torch::fmod(row_index, 2.0) == 0.0, 3.0, -3.0)
          .expand({1, kVideoGenRows, kVideoFeatureDim})
          .contiguous();
  const StepHook hook =
      [perturbation](int64_t step, torch::Tensor& video, torch::Tensor&) {
        if (step == 3) {
          video.slice(1, kCondVideoRows).add_(perturbation);
        }
      };
  const std::vector<DiTAccelerationStepLog> log =
      run_denoising(strategy,
                    *context,
                    video_rows,
                    audio_rows,
                    num_steps,
                    times,
                    times,
                    kCondVideoRows,
                    kCondAudioRows,
                    constant_velocity(0.25, -0.5),
                    &forward_calls,
                    &error,
                    hook);
  ASSERT_TRUE(error.empty()) << error;
  ASSERT_EQ(log.size(), static_cast<size_t>(num_steps));
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[3].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[3].trigger, DiTAccelerationTrigger::kSpectralChanged);
  EXPECT_TRUE(log[3].gate_valid);
  EXPECT_GT(log[3].gate_value, 0.3);
  EXPECT_EQ(forward_calls, 4);
  // RAIC corrects the drift on the refresh step, but the true history and the
  // gate reference keep the actual pre-correction refresh state, so the next
  // step observes the correction as a spectral change and refreshes again
  // (no RAIC is applied because the new segment had no reuse).
  EXPECT_TRUE(log[3].video_correction_applied);
  EXPECT_GT(log[3].video_correction_norm, 1.0);
  EXPECT_EQ(log[4].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[4].trigger, DiTAccelerationTrigger::kSpectralChanged);
  EXPECT_FALSE(log[4].video_correction_applied);
  EXPECT_TRUE(tensor_all_finite(video_rows));
}

// ===========================================================================
// SGVE estimator and independent audio/video schedules
// ===========================================================================

TEST(DiffusionAccelerationEstimatorTest, DampedSecantUsesPerDirectionTimes) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const std::vector<double> video_times = {0.0, 0.25, 0.5, 0.75, 1.0};
  const std::vector<double> audio_times = {0.0, 0.1, 0.25, 0.5, 1.0};
  const int64_t num_steps = 4;
  ASSERT_TRUE(strategy
                  .initialize(make_request(make_config(true, 100.0, 3.0, 4),
                                           video_times,
                                           audio_times),
                              &context)
                  .ok);
  const torch::Tensor base_video = make_base_video_field();
  const torch::Tensor base_audio = make_base_audio_field();
  const VelocityFn velocity_fn = [base_video, base_audio](const torch::Tensor&,
                                                          const torch::Tensor&,
                                                          int64_t,
                                                          double video_time,
                                                          double audio_time) {
    return std::make_pair(base_video * (1.0 + 2.0 * video_time),
                          base_audio * (1.0 - 2.0 * audio_time));
  };
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  const torch::Tensor initial_video_generated =
      video_rows.slice(1, kCondVideoRows).clone();
  const torch::Tensor initial_audio_generated =
      audio_rows.slice(1, kCondAudioRows).clone();
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log = run_denoising(strategy,
                                                                *context,
                                                                video_rows,
                                                                audio_rows,
                                                                num_steps,
                                                                video_times,
                                                                audio_times,
                                                                kCondVideoRows,
                                                                kCondAudioRows,
                                                                velocity_fn,
                                                                &forward_calls,
                                                                &error);
  ASSERT_TRUE(error.empty()) << error;
  ASSERT_EQ(log.size(), static_cast<size_t>(num_steps));
  EXPECT_EQ(log[0].trigger, DiTAccelerationTrigger::kCacheNotReady);
  EXPECT_EQ(log[1].trigger, DiTAccelerationTrigger::kInsufficientHistory);
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[3].branch, DiTAccelerationBranch::kReuse);

  // Recompute the expected estimates with the SGVE formula using each
  // direction's own schedule and history timestamps:
  // video tau(step2)=1, tau(step3)=2; audio tau(step2)=1.5, tau(step3)=4.
  const torch::Tensor video_v0 = base_video * 1.0;
  const torch::Tensor video_v1 = base_video * 1.5;
  const torch::Tensor expected_video_step2 =
      video_v1 + 0.5 * 1.0 * (video_v1 - video_v0);
  const torch::Tensor expected_video_step3 =
      video_v1 + 0.5 * 2.0 * (video_v1 - video_v0);
  const torch::Tensor audio_v0 = base_audio * 1.0;
  const torch::Tensor audio_v1 = base_audio * 0.8;
  const torch::Tensor expected_audio_step2 =
      audio_v1 + 0.5 * 1.5 * (audio_v1 - audio_v0);
  const torch::Tensor expected_audio_step3 =
      audio_v1 + 0.5 * 4.0 * (audio_v1 - audio_v0);

  torch::Tensor expected_video_final = initial_video_generated.clone();
  expected_video_final = expected_video_final + 0.25 * video_v0 +
                         0.25 * video_v1 + 0.25 * expected_video_step2 +
                         0.25 * expected_video_step3;
  torch::Tensor expected_audio_final = initial_audio_generated.clone();
  expected_audio_final = expected_audio_final + 0.1 * audio_v0 +
                         0.15 * audio_v1 + 0.25 * expected_audio_step2 +
                         0.5 * expected_audio_step3;
  EXPECT_TRUE(torch::allclose(
      video_rows.slice(1, kCondVideoRows), expected_video_final, 1e-4, 1e-4));
  EXPECT_TRUE(torch::allclose(
      audio_rows.slice(1, kCondAudioRows), expected_audio_final, 1e-4, 1e-4));
}

TEST(DiffusionAccelerationEstimatorTest, SgveExactOnLinearVelocityWhenTauTwo) {
  // With tau = 2 the damping weight 0.5 * tau = 1 reproduces the unity secant
  // extrapolation of a linear-in-time velocity field.
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const std::vector<double> times = {0.0, 0.25, 0.5, 0.75, 1.0};
  ASSERT_TRUE(
      strategy
          .initialize(
              make_request(make_config(true, 100.0, 3.0, 4), times, times),
              &context)
          .ok);
  const torch::Tensor base_video = make_base_video_field();
  const torch::Tensor base_audio = make_base_audio_field();
  const VelocityFn velocity_fn = [base_video, base_audio](const torch::Tensor&,
                                                          const torch::Tensor&,
                                                          int64_t,
                                                          double video_time,
                                                          double audio_time) {
    return std::make_pair(base_video * (2.0 + 4.0 * video_time),
                          base_audio * (3.0 - 2.0 * audio_time));
  };
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log = run_denoising(strategy,
                                                                *context,
                                                                video_rows,
                                                                audio_rows,
                                                                4,
                                                                times,
                                                                times,
                                                                kCondVideoRows,
                                                                kCondAudioRows,
                                                                velocity_fn,
                                                                &forward_calls,
                                                                &error);
  ASSERT_TRUE(error.empty()) << error;
  // Inspect the state after step 3: the step-3 estimate equals
  // v(0.25) + 1.0 * (v(0.25) - v(0)) = 2 * v(0.25) - v(0).
  const torch::Tensor v0 = base_video * 2.0;
  const torch::Tensor v1 = base_video * 3.0;
  const torch::Tensor expected_step3 = v1 + (v1 - v0);
  const torch::Tensor v0_a = base_audio * 3.0;
  const torch::Tensor v1_a = base_audio * 2.5;
  const torch::Tensor expected_step3_a = v1_a + (v1_a - v0_a);
  torch::Tensor expected_video =
      make_video_rows(kCondVideoRows).slice(1, kCondVideoRows).clone();
  expected_video = expected_video + 0.25 * v0 + 0.25 * v1 +
                   0.25 * (v1 + 0.5 * (v1 - v0)) + 0.25 * expected_step3;
  torch::Tensor expected_audio =
      make_audio_rows(kCondAudioRows).slice(1, kCondAudioRows).clone();
  expected_audio = expected_audio + 0.25 * v0_a + 0.25 * v1_a +
                   0.25 * (v1_a + 0.5 * (v1_a - v0_a)) +
                   0.25 * expected_step3_a;
  EXPECT_TRUE(torch::allclose(
      video_rows.slice(1, kCondVideoRows), expected_video, 1e-4, 1e-4));
  EXPECT_TRUE(torch::allclose(
      audio_rows.slice(1, kCondAudioRows), expected_audio, 1e-4, 1e-4));
}

// ===========================================================================
// RAIC correction on refresh after reuse
// ===========================================================================

TEST(DiffusionAccelerationRaicTest, CorrectsGeneratedRowsOnly) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 5;
  const std::vector<double> times = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0};
  ASSERT_TRUE(
      strategy
          .initialize(
              make_request(make_config(true, 100.0, 3.0, 2), times, times),
              &context)
          .ok);
  const torch::Tensor base_video = make_base_video_field();
  const torch::Tensor base_audio = make_base_audio_field();
  const VelocityFn velocity_fn = [base_video, base_audio](const torch::Tensor&,
                                                          const torch::Tensor&,
                                                          int64_t,
                                                          double video_time,
                                                          double audio_time) {
    return std::make_pair(base_video * (1.0 + 2.0 * video_time),
                          base_audio * (3.0 - 2.0 * audio_time));
  };
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  const torch::Tensor initial_video_condition =
      video_rows.slice(1, 0, kCondVideoRows).clone();
  const torch::Tensor initial_audio_condition =
      audio_rows.slice(1, 0, kCondAudioRows).clone();
  const torch::Tensor initial_video_generated =
      video_rows.slice(1, kCondVideoRows).clone();
  const torch::Tensor initial_audio_generated =
      audio_rows.slice(1, kCondAudioRows).clone();
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log = run_denoising(strategy,
                                                                *context,
                                                                video_rows,
                                                                audio_rows,
                                                                num_steps,
                                                                times,
                                                                times,
                                                                kCondVideoRows,
                                                                kCondAudioRows,
                                                                velocity_fn,
                                                                &forward_calls,
                                                                &error);
  ASSERT_TRUE(error.empty()) << error;
  EXPECT_EQ(log[0].trigger, DiTAccelerationTrigger::kCacheNotReady);
  EXPECT_EQ(log[1].trigger, DiTAccelerationTrigger::kInsufficientHistory);
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[3].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[4].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[4].trigger, DiTAccelerationTrigger::kMaxReuseReached);
  EXPECT_TRUE(log[4].video_correction_applied);
  EXPECT_TRUE(log[4].audio_correction_applied);

  // Video: anchor x1 = x0 + 0.2 * v(0), trapezoid corrected state
  // x1 + 0.5 * (0.8 - 0.2) * (v(0.2) + v(0.8)), then dt4 * v(0.8).
  const torch::Tensor x1 = initial_video_generated + 0.2 * (base_video * 1.0);
  const torch::Tensor corrected_video =
      x1 + 0.5 * 0.6 * (base_video * 1.4 + base_video * 2.6);
  const torch::Tensor expected_video = corrected_video + 0.2 * base_video * 2.6;
  const torch::Tensor actual_video = video_rows.slice(1, kCondVideoRows);
  EXPECT_TRUE(torch::allclose(actual_video, expected_video, 1e-4, 1e-4));
  const double expected_video_norm = 0.24 * base_video.norm().item<double>();
  EXPECT_NEAR(log[4].video_correction_norm,
              expected_video_norm,
              1e-3 * expected_video_norm + 1e-6);

  // Audio: anchor a1 = a0 + 0.2 * v(0), corrected state
  // a1 + 0.5 * 0.6 * (v(0.2) + v(0.8)), then dt4 * v(0.8).
  const torch::Tensor a1 = initial_audio_generated + 0.2 * (base_audio * 3.0);
  const torch::Tensor corrected_audio =
      a1 + 0.5 * 0.6 * (base_audio * 2.6 + base_audio * 1.4);
  const torch::Tensor expected_audio = corrected_audio + 0.2 * base_audio * 1.4;
  const torch::Tensor actual_audio = audio_rows.slice(1, kCondAudioRows);
  EXPECT_TRUE(torch::allclose(actual_audio, expected_audio, 1e-4, 1e-4));
  const double expected_audio_norm = 0.24 * base_audio.norm().item<double>();
  EXPECT_NEAR(log[4].audio_correction_norm,
              expected_audio_norm,
              1e-3 * expected_audio_norm + 1e-6);

  // Condition rows are bitwise untouched and corrections only hit generated
  // rows.
  EXPECT_TRUE(torch::equal(video_rows.slice(1, 0, kCondVideoRows),
                           initial_video_condition));
  EXPECT_TRUE(torch::equal(audio_rows.slice(1, 0, kCondAudioRows),
                           initial_audio_condition));
  EXPECT_EQ(context->correction_count(), 1);
}

TEST(DiffusionAccelerationRaicTest, NoCorrectionWithoutPrecedingReuse) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 4;
  const std::vector<double> times = uniform_times(num_steps);
  // max_reuse_steps = 0 forces a refresh every step: consecutive refreshes
  // must not invent an integration correction.
  ASSERT_TRUE(
      strategy
          .initialize(
              make_request(make_config(true, 100.0, 3.0, 0), times, times),
              &context)
          .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log =
      run_denoising(strategy,
                    *context,
                    video_rows,
                    audio_rows,
                    num_steps,
                    times,
                    times,
                    kCondVideoRows,
                    kCondAudioRows,
                    constant_velocity(0.25, -0.5),
                    &forward_calls,
                    &error);
  ASSERT_TRUE(error.empty()) << error;
  EXPECT_EQ(forward_calls, num_steps);
  for (const DiTAccelerationStepLog& entry : log) {
    EXPECT_EQ(entry.branch, DiTAccelerationBranch::kRefresh);
    EXPECT_FALSE(entry.video_correction_applied);
    EXPECT_FALSE(entry.audio_correction_applied);
    EXPECT_DOUBLE_EQ(entry.video_correction_norm, 0.0);
  }
  EXPECT_EQ(context->reuse_count(), 0);
  EXPECT_EQ(context->correction_count(), 0);
}

// ===========================================================================
// Invalid states, velocities, and time intervals
// ===========================================================================

TEST(DiffusionAccelerationRobustnessTest, InvalidVelocityIsSanitized) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 5;
  const std::vector<double> times = uniform_times(num_steps);
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 1e9, 3.0, 4), times, times),
                              &context)
                  .ok);
  const torch::Tensor base_video = make_base_video_field();
  const float nan_value = std::numeric_limits<float>::quiet_NaN();
  const VelocityFn velocity_fn = [base_video, nan_value](const torch::Tensor&,
                                                         const torch::Tensor&,
                                                         int64_t step,
                                                         double video_time,
                                                         double) {
    torch::Tensor video_velocity = torch::full(
        {1, kVideoGenRows, kVideoFeatureDim}, 0.25, float32_options());
    if (step == 1) {
      torch::Tensor nan_tensor = torch::full(
          {1, kVideoGenRows, kVideoFeatureDim}, nan_value, float32_options());
      const torch::Tensor mask =
          torch::arange(0, kVideoGenRows * kVideoFeatureDim, float32_options())
              .reshape({1, kVideoGenRows, kVideoFeatureDim}) == 0.0;
      video_velocity = torch::where(mask, nan_tensor, video_velocity);
    }
    torch::Tensor audio_velocity = torch::full(
        {1, kAudioGenRows, kAudioFeatureDim}, -0.5, float32_options());
    (void)base_video;
    (void)video_time;
    return std::make_pair(video_velocity, audio_velocity);
  };
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log = run_denoising(strategy,
                                                                *context,
                                                                video_rows,
                                                                audio_rows,
                                                                num_steps,
                                                                times,
                                                                times,
                                                                kCondVideoRows,
                                                                kCondAudioRows,
                                                                velocity_fn,
                                                                &forward_calls,
                                                                &error);
  ASSERT_TRUE(error.empty()) << error;
  ASSERT_EQ(log.size(), static_cast<size_t>(num_steps));
  EXPECT_EQ(log[0].trigger, DiTAccelerationTrigger::kCacheNotReady);
  EXPECT_TRUE(log[0].video_velocity_valid);
  EXPECT_EQ(log[1].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_FALSE(log[1].video_velocity_valid);
  EXPECT_EQ(log[1].trigger, DiTAccelerationTrigger::kStateInvalid);
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[2].trigger, DiTAccelerationTrigger::kStateInvalid);
  EXPECT_TRUE(log[2].video_velocity_valid);
  EXPECT_EQ(log[3].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[3].trigger, DiTAccelerationTrigger::kInsufficientHistory);
  EXPECT_EQ(log[4].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[4].trigger, DiTAccelerationTrigger::kReuseAccepted);
  EXPECT_EQ(forward_calls, 4);
  EXPECT_TRUE(tensor_all_finite(video_rows));
  EXPECT_TRUE(tensor_all_finite(audio_rows));
  // Invalid velocity was never written into the true history: the reuse
  // estimate uses the step-0 and step-2 refresh velocities only.
  EXPECT_TRUE(torch::allclose(
      video_rows.slice(1, kCondVideoRows),
      make_video_rows(kCondVideoRows).slice(1, kCondVideoRows) + 0.25,
      1e-4,
      1e-4));
}

TEST(DiffusionAccelerationRobustnessTest, InvalidStateIsSanitizedAndRecovers) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 6;
  const std::vector<double> times = uniform_times(num_steps);
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 1e9, 3.0, 4), times, times),
                              &context)
                  .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  const torch::Tensor initial_video_condition =
      video_rows.slice(1, 0, kCondVideoRows).clone();
  bool forward_saw_nonfinite = false;
  const VelocityFn velocity_fn = [&forward_saw_nonfinite](
                                     const torch::Tensor& video_in,
                                     const torch::Tensor& audio_in,
                                     int64_t,
                                     double,
                                     double) {
    if (!tensor_all_finite(video_in) || !tensor_all_finite(audio_in)) {
      forward_saw_nonfinite = true;
    }
    return std::make_pair(
        torch::full(
            {1, kVideoGenRows, kVideoFeatureDim}, 0.25, float32_options()),
        torch::full(
            {1, kAudioGenRows, kAudioFeatureDim}, -0.5, float32_options()));
  };
  const float nan_value = std::numeric_limits<float>::quiet_NaN();
  const StepHook hook =
      [nan_value](int64_t step, torch::Tensor& video, torch::Tensor&) {
        if (step == 2) {
          video.slice(1, kCondVideoRows)
              .slice(1, 0, 1)
              .slice(2, 0, 1)
              .fill_(nan_value);
        }
      };
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log = run_denoising(strategy,
                                                                *context,
                                                                video_rows,
                                                                audio_rows,
                                                                num_steps,
                                                                times,
                                                                times,
                                                                kCondVideoRows,
                                                                kCondAudioRows,
                                                                velocity_fn,
                                                                &forward_calls,
                                                                &error,
                                                                hook);
  ASSERT_TRUE(error.empty()) << error;
  ASSERT_EQ(log.size(), static_cast<size_t>(num_steps));
  EXPECT_FALSE(forward_saw_nonfinite);
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_TRUE(log[2].video_state_sanitized);
  EXPECT_FALSE(log[2].audio_state_sanitized);
  EXPECT_EQ(log[2].trigger, DiTAccelerationTrigger::kStateInvalid);
  EXPECT_EQ(log[3].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[3].trigger, DiTAccelerationTrigger::kStateInvalid);
  EXPECT_EQ(log[4].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[4].trigger, DiTAccelerationTrigger::kInsufficientHistory);
  EXPECT_EQ(log[5].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[5].trigger, DiTAccelerationTrigger::kReuseAccepted);
  EXPECT_EQ(forward_calls, 5);
  EXPECT_TRUE(tensor_all_finite(video_rows));
  EXPECT_TRUE(tensor_all_finite(audio_rows));
  EXPECT_TRUE(torch::equal(video_rows.slice(1, 0, kCondVideoRows),
                           initial_video_condition));
}

TEST(DiffusionAccelerationRobustnessTest, ZeroTimeDeltaFallsBackToRefresh) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const std::vector<double> times = {0.0, 0.1, 0.2, 0.5, 0.5, 1.0};
  const int64_t num_steps = 5;
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 1e9, 3.0, 4), times, times),
                              &context)
                  .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log =
      run_denoising(strategy,
                    *context,
                    video_rows,
                    audio_rows,
                    num_steps,
                    times,
                    times,
                    kCondVideoRows,
                    kCondAudioRows,
                    constant_velocity(0.25, -0.5),
                    &forward_calls,
                    &error);
  ASSERT_TRUE(error.empty()) << error;
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[3].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[3].trigger, DiTAccelerationTrigger::kTimeIntervalInvalid);
  EXPECT_TRUE(log[3].video_velocity_valid);
  EXPECT_EQ(log[4].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[4].trigger, DiTAccelerationTrigger::kStateInvalid);
  EXPECT_TRUE(tensor_all_finite(video_rows));
}

TEST(DiffusionAccelerationRobustnessTest,
     ExcessiveExtrapolationRatioFallsBackToRefresh) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const std::vector<double> times = {0.0, 0.01, 0.5, 0.6, 0.7};
  const int64_t num_steps = 4;
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 1e9, 3.0, 4), times, times),
                              &context)
                  .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log =
      run_denoising(strategy,
                    *context,
                    video_rows,
                    audio_rows,
                    num_steps,
                    times,
                    times,
                    kCondVideoRows,
                    kCondAudioRows,
                    constant_velocity(0.25, -0.5),
                    &forward_calls,
                    &error);
  ASSERT_TRUE(error.empty()) << error;
  // tau = (0.5 - 0.01) / (0.01 - 0.0) = 49 > 8 triggers a fallback refresh.
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[2].trigger, DiTAccelerationTrigger::kTimeIntervalInvalid);
  EXPECT_EQ(forward_calls, 3);
}

TEST(DiffusionAccelerationRobustnessTest,
     SgveDifferenceOverflowTriggersRefresh) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const std::vector<double> times = {0.0, 1.0, 1.01, 1.02};
  const int64_t num_steps = 3;
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 0.3, 3.0, 4), times, times),
                              &context)
                  .ok);
  const float huge = 3.0e38f;
  const VelocityFn velocity_fn = [huge](const torch::Tensor&,
                                        const torch::Tensor&,
                                        int64_t step,
                                        double,
                                        double) {
    const float audio_value = step == 0 ? huge : (step == 1 ? -huge : 0.25f);
    return std::make_pair(
        torch::full(
            {1, kVideoGenRows, kVideoFeatureDim}, 0.25f, float32_options()),
        torch::full({1, kAudioGenRows, kAudioFeatureDim},
                    audio_value,
                    float32_options()));
  };
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log = run_denoising(strategy,
                                                                *context,
                                                                video_rows,
                                                                audio_rows,
                                                                num_steps,
                                                                times,
                                                                times,
                                                                kCondVideoRows,
                                                                kCondAudioRows,
                                                                velocity_fn,
                                                                &forward_calls,
                                                                &error);
  ASSERT_TRUE(error.empty()) << error;
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[2].trigger, DiTAccelerationTrigger::kEstimateInvalid);
  EXPECT_EQ(forward_calls, 3);
  EXPECT_TRUE(tensor_all_finite(video_rows));
  EXPECT_TRUE(tensor_all_finite(audio_rows));
}

TEST(DiffusionAccelerationRobustnessTest,
     HalfPrecisionEstimateOverflowFallsBack) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 4;
  const std::vector<double> times = uniform_times(num_steps);
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 1e9, 3.0, 4), times, times),
                              &context)
                  .ok);
  const VelocityFn velocity_fn = [](const torch::Tensor&,
                                    const torch::Tensor&,
                                    int64_t step,
                                    double,
                                    double) {
    const float value = step == 0 ? 0.0f : 60000.0f;
    return std::make_pair(
        torch::full(
            {1, kVideoGenRows, kVideoFeatureDim}, value, float32_options()),
        torch::full(
            {1, kAudioGenRows, kAudioFeatureDim}, value, float32_options()));
  };
  torch::Tensor video_rows =
      make_video_rows(kCondVideoRows).to(torch::kFloat16);
  torch::Tensor audio_rows =
      make_audio_rows(kCondAudioRows).to(torch::kFloat16);
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log = run_denoising(strategy,
                                                                *context,
                                                                video_rows,
                                                                audio_rows,
                                                                num_steps,
                                                                times,
                                                                times,
                                                                kCondVideoRows,
                                                                kCondAudioRows,
                                                                velocity_fn,
                                                                &forward_calls,
                                                                &error);
  ASSERT_TRUE(error.empty()) << error;
  // The FP32 SGVE estimate 90000 is finite but overflows FP16; it must be
  // treated as invalid and replaced by the last-valid velocity.
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[2].trigger, DiTAccelerationTrigger::kEstimateInvalid);
  EXPECT_FALSE(log[2].video_velocity_valid);
  EXPECT_FALSE(log[2].audio_velocity_valid);
  EXPECT_EQ(log[3].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[3].trigger, DiTAccelerationTrigger::kStateInvalid);
  EXPECT_EQ(forward_calls, 3);
  EXPECT_TRUE(tensor_all_finite(video_rows));
  EXPECT_TRUE(tensor_all_finite(audio_rows));
}

TEST(DiffusionAccelerationRobustnessTest, OverflowingEstimateTriggersRefresh) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const std::vector<double> times = {0.0, 0.1, 0.2, 0.3, 0.4};
  const int64_t num_steps = 4;
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 0.3, 3.0, 4), times, times),
                              &context)
                  .ok);
  const float huge = 3.0e38f;
  const VelocityFn velocity_fn = [huge](const torch::Tensor&,
                                        const torch::Tensor&,
                                        int64_t step,
                                        double,
                                        double) {
    const float audio_value = step == 0 ? huge : (step == 1 ? -huge : 0.25f);
    return std::make_pair(
        torch::full(
            {1, kVideoGenRows, kVideoFeatureDim}, 0.25f, float32_options()),
        torch::full({1, kAudioGenRows, kAudioFeatureDim},
                    audio_value,
                    float32_options()));
  };
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log = run_denoising(strategy,
                                                                *context,
                                                                video_rows,
                                                                audio_rows,
                                                                num_steps,
                                                                times,
                                                                times,
                                                                kCondVideoRows,
                                                                kCondAudioRows,
                                                                velocity_fn,
                                                                &forward_calls,
                                                                &error);
  ASSERT_TRUE(error.empty()) << error;
  EXPECT_EQ(log[0].trigger, DiTAccelerationTrigger::kCacheNotReady);
  EXPECT_EQ(log[1].trigger, DiTAccelerationTrigger::kInsufficientHistory);
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[2].trigger, DiTAccelerationTrigger::kEstimateInvalid);
  EXPECT_EQ(forward_calls, 3);
  EXPECT_TRUE(tensor_all_finite(video_rows));
  EXPECT_TRUE(tensor_all_finite(audio_rows));
}

TEST(DiffusionAccelerationRobustnessTest, ExtremeStateForcesRefreshFallback) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const std::vector<double> times = {0.0, 0.1, 0.2, 0.3};
  const int64_t num_steps = 3;
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 0.3, 3.0, 4), times, times),
                              &context)
                  .ok);
  const float huge = 3.0e38f;
  const VelocityFn velocity_fn = [huge](const torch::Tensor&,
                                        const torch::Tensor&,
                                        int64_t step,
                                        double,
                                        double) {
    const float video_value = step == 0 ? huge : 0.25f;
    return std::make_pair(
        torch::full({1, kVideoGenRows, kVideoFeatureDim},
                    video_value,
                    float32_options()),
        torch::full(
            {1, kAudioGenRows, kAudioFeatureDim}, 0.1f, float32_options()));
  };
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log = run_denoising(strategy,
                                                                *context,
                                                                video_rows,
                                                                audio_rows,
                                                                num_steps,
                                                                times,
                                                                times,
                                                                kCondVideoRows,
                                                                kCondAudioRows,
                                                                velocity_fn,
                                                                &forward_calls,
                                                                &error);
  ASSERT_TRUE(error.empty()) << error;
  EXPECT_EQ(log[0].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[0].trigger, DiTAccelerationTrigger::kCacheNotReady);
  EXPECT_EQ(log[1].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[1].trigger, DiTAccelerationTrigger::kStateInvalid);
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[2].trigger, DiTAccelerationTrigger::kStateInvalid);
  EXPECT_EQ(forward_calls, 3);
  EXPECT_TRUE(tensor_all_finite(video_rows));
}

// ===========================================================================
// Condition rows and gate scope
// ===========================================================================

TEST(DiffusionAccelerationGatingTest, ConditionRowsNeverAffectGateOrState) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 4;
  const std::vector<double> times = uniform_times(num_steps);
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 0.3, 3.0, 4), times, times),
                              &context)
                  .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  const torch::Tensor initial_condition_video =
      video_rows.slice(1, 0, kCondVideoRows).clone();
  const torch::Tensor initial_condition_audio =
      audio_rows.slice(1, 0, kCondAudioRows).clone();
  const StepHook hook =
      [](int64_t step, torch::Tensor& video, torch::Tensor& audio) {
        if (step == 3) {
          video.slice(1, 0, kCondVideoRows).add_(100.0);
          audio.slice(1, 0, kCondAudioRows).add_(-50.0);
        }
      };
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log =
      run_denoising(strategy,
                    *context,
                    video_rows,
                    audio_rows,
                    num_steps,
                    times,
                    times,
                    kCondVideoRows,
                    kCondAudioRows,
                    constant_velocity(0.0, 0.0),
                    &forward_calls,
                    &error,
                    hook);
  ASSERT_TRUE(error.empty()) << error;
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[3].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[3].trigger, DiTAccelerationTrigger::kReuseAccepted);
  EXPECT_TRUE(log[3].gate_valid);
  EXPECT_LE(log[3].gate_value, 1e-12);
  // Condition rows only carry the test perturbation; strategy never rewrote
  // or sanitized them.
  EXPECT_TRUE(torch::allclose(video_rows.slice(1, 0, kCondVideoRows),
                              initial_condition_video + 100.0));
  EXPECT_TRUE(torch::allclose(audio_rows.slice(1, 0, kCondAudioRows),
                              initial_condition_audio - 50.0));
}

// ===========================================================================
// Distributed decision synchronization
// ===========================================================================

TEST(DiffusionAccelerationParallelTest, AnyRefreshForcesGlobalFallback) {
  auto sync = std::make_shared<FakeDecisionSync>(false);
  DiffusionAccelerationStrategy strategy(sync, /*rank=*/3);
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 4;
  const std::vector<double> times = uniform_times(num_steps);
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 1e9, 3.0, 4), times, times),
                              &context)
                  .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  const StepHook hook = [&sync](int64_t step, torch::Tensor&, torch::Tensor&) {
    if (step == 2) {
      sync->force_refresh = true;
    } else if (step == 3) {
      sync->force_refresh = false;
    }
  };
  const std::vector<DiTAccelerationStepLog> log =
      run_denoising(strategy,
                    *context,
                    video_rows,
                    audio_rows,
                    num_steps,
                    times,
                    times,
                    kCondVideoRows,
                    kCondAudioRows,
                    constant_velocity(0.25, -0.5),
                    &forward_calls,
                    &error,
                    hook);
  ASSERT_TRUE(error.empty()) << error;
  ASSERT_EQ(log.size(), static_cast<size_t>(num_steps));
  EXPECT_EQ(sync->calls, static_cast<int>(num_steps));
  ASSERT_EQ(sync->local_flags.size(), static_cast<size_t>(num_steps));
  EXPECT_TRUE(sync->local_flags[0]);
  EXPECT_TRUE(sync->local_flags[1]);
  EXPECT_FALSE(sync->local_flags[2]);
  EXPECT_FALSE(sync->local_flags[3]);
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[2].trigger, DiTAccelerationTrigger::kParallelFallback);
  EXPECT_TRUE(log[2].parallel_fallback);
  EXPECT_EQ(log[2].rank, 3);
  EXPECT_EQ(log[3].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[3].trigger, DiTAccelerationTrigger::kReuseAccepted);
  EXPECT_FALSE(log[3].parallel_fallback);
  EXPECT_EQ(forward_calls, 3);
}

// ===========================================================================
// Per-request isolation, reset, stage ordering, logging
// ===========================================================================

TEST(DiffusionAccelerationLifecycleTest, RequestsAreIsolatedAndResetReleases) {
  DiffusionAccelerationStrategy strategy;
  const std::vector<double> times = uniform_times(6);
  std::unique_ptr<DiTAccelerationRequestContext> context_a;
  std::unique_ptr<DiTAccelerationRequestContext> context_b;
  ASSERT_TRUE(strategy
                  .initialize(make_request(make_config(true, 1e9, 3.0, 4),
                                           times,
                                           times,
                                           kCondVideoRows,
                                           kCondAudioRows,
                                           "request-a"),
                              &context_a)
                  .ok);
  ASSERT_TRUE(strategy
                  .initialize(make_request(make_config(true, 1e9, 3.0, 1),
                                           times,
                                           times,
                                           kCondVideoRows,
                                           kCondAudioRows,
                                           "request-b"),
                              &context_b)
                  .ok);
  torch::Tensor video_a = make_video_rows(kCondVideoRows);
  torch::Tensor audio_a = make_audio_rows(kCondAudioRows);
  torch::Tensor video_b = make_video_rows(kCondVideoRows) + 0.5;
  torch::Tensor audio_b = make_audio_rows(kCondAudioRows) - 0.25;
  int64_t forward_a = 0;
  int64_t forward_b = 0;
  std::string error;
  for (int64_t step = 0; step < 6; ++step) {
    const double video_time = times[step];
    const double audio_time = times[step];
    const double dt = times[step + 1] - times[step];
    const auto velocity = constant_velocity(0.25, -0.5);
    auto run_one = [&](DiTAccelerationRequestContext& context,
                       torch::Tensor& video_rows,
                       torch::Tensor& audio_rows,
                       int64_t& forward_calls) {
      const DiTAccelerationForwardFn forward_fn = [&]() {
        ++forward_calls;
        return pack_prediction(
            velocity(video_rows, audio_rows, step, video_time, audio_time),
            video_rows,
            audio_rows,
            kCondVideoRows,
            kCondAudioRows);
      };
      DiTAccelerationBeforeStepResult before = strategy.before_step(
          context, video_rows, audio_rows, step, forward_fn);
      ASSERT_TRUE(before.ok) << before.error;
      DiTAccelerationAfterStepResult after =
          strategy.after_step(context,
                              video_rows,
                              audio_rows,
                              before.video_velocity,
                              before.audio_velocity,
                              before,
                              step);
      ASSERT_TRUE(after.ok) << after.error;
      DiTAccelerationSchedulerStepResult scheduler =
          strategy.scheduler_step(context,
                                  video_rows,
                                  audio_rows,
                                  after.video_velocity,
                                  after.audio_velocity,
                                  step,
                                  make_scheduler_step_fn(dt, kCondVideoRows),
                                  make_scheduler_step_fn(dt, kCondAudioRows));
      ASSERT_TRUE(scheduler.ok) << scheduler.error;
      DiTAccelerationCorrectionResult correction =
          strategy.apply_correction(context, video_rows, audio_rows, step);
      ASSERT_TRUE(correction.ok) << correction.error;
      DiTAccelerationVerifyResult verify = strategy.verify_step(context, step);
      ASSERT_TRUE(verify.ok) << verify.error;
    };
    run_one(*context_a, video_a, audio_a, forward_a);
    run_one(*context_b, video_b, audio_b, forward_b);
  }
  ASSERT_EQ(context_a->step_log().size(), 6U);
  ASSERT_EQ(context_b->step_log().size(), 6U);
  for (const DiTAccelerationStepLog& entry : context_a->step_log()) {
    EXPECT_EQ(entry.request_id, "request-a");
  }
  for (const DiTAccelerationStepLog& entry : context_b->step_log()) {
    EXPECT_EQ(entry.request_id, "request-b");
  }
  // Request A reuses every step after warmup (max_reuse=4), request B must
  // refresh every second step after warmup (max_reuse=1).
  EXPECT_EQ(context_a->step_log()[2].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(context_a->step_log()[3].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(context_a->step_log()[4].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(context_a->step_log()[5].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(context_b->step_log()[2].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(context_b->step_log()[3].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(context_b->step_log()[3].trigger,
            DiTAccelerationTrigger::kMaxReuseReached);
  EXPECT_EQ(context_b->step_log()[4].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(context_b->step_log()[5].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(forward_a, 2);
  EXPECT_EQ(forward_b, 4);
  EXPECT_TRUE(context_a->has_cached_state());
  EXPECT_TRUE(context_b->has_cached_state());

  strategy.reset(*context_a);
  EXPECT_FALSE(context_a->has_cached_state());
  EXPECT_EQ(context_a->reset_count(), 1);
  EXPECT_EQ(context_a->step_log().size(), 6U);
  strategy.reset(*context_a);
  EXPECT_EQ(context_a->reset_count(), 2);
  EXPECT_FALSE(context_a->has_cached_state());
  // Resetting A leaves B untouched.
  EXPECT_TRUE(context_b->has_cached_state());
  const size_t log_b_size = context_b->step_log().size();
  EXPECT_EQ(log_b_size, 6U);
}

TEST(DiffusionAccelerationLifecycleTest, StageOrderingRejectsOutOfOrderCalls) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const std::vector<double> times = uniform_times(2);
  ASSERT_TRUE(
      strategy.initialize(make_request(make_config(), times, times), &context)
          .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  const auto velocity = constant_velocity(0.25, -0.5);
  const DiTAccelerationForwardFn forward_fn = [&]() {
    return pack_prediction(velocity(video_rows, audio_rows, 0, 0.0, 0.0),
                           video_rows,
                           audio_rows,
                           kCondVideoRows,
                           kCondAudioRows);
  };
  DiTAccelerationBeforeStepResult wrong_before = strategy.before_step(
      *context, video_rows, audio_rows, /*step=*/1, forward_fn);
  EXPECT_FALSE(wrong_before.ok);
  EXPECT_NE(wrong_before.error.find("out of order"), std::string::npos);

  DiTAccelerationSchedulerStepResult wrong_scheduler = strategy.scheduler_step(
      *context,
      video_rows,
      audio_rows,
      torch::zeros({1, kVideoGenRows, kVideoFeatureDim}, float32_options()),
      torch::zeros({1, kAudioGenRows, kAudioFeatureDim}, float32_options()),
      /*step=*/0,
      make_scheduler_step_fn(0.5, kCondVideoRows),
      make_scheduler_step_fn(0.5, kCondAudioRows));
  EXPECT_FALSE(wrong_scheduler.ok);

  DiTAccelerationVerifyResult wrong_verify = strategy.verify_step(*context, 0);
  EXPECT_FALSE(wrong_verify.ok);

  DiTAccelerationBeforeStepResult before =
      strategy.before_step(*context, video_rows, audio_rows, 0, forward_fn);
  ASSERT_TRUE(before.ok) << before.error;
  DiTAccelerationAfterStepResult after =
      strategy.after_step(*context,
                          video_rows,
                          audio_rows,
                          before.video_velocity,
                          before.audio_velocity,
                          before,
                          0);
  ASSERT_TRUE(after.ok) << after.error;
  DiTAccelerationSchedulerStepResult scheduler =
      strategy.scheduler_step(*context,
                              video_rows,
                              audio_rows,
                              after.video_velocity,
                              after.audio_velocity,
                              0,
                              make_scheduler_step_fn(0.5, kCondVideoRows),
                              make_scheduler_step_fn(0.5, kCondAudioRows));
  ASSERT_TRUE(scheduler.ok) << scheduler.error;
  DiTAccelerationCorrectionResult correction =
      strategy.apply_correction(*context, video_rows, audio_rows, 0);
  ASSERT_TRUE(correction.ok) << correction.error;
  DiTAccelerationVerifyResult verify = strategy.verify_step(*context, 0);
  ASSERT_TRUE(verify.ok) << verify.error;
  EXPECT_EQ(verify.video_cursor, 1);
  EXPECT_EQ(verify.audio_cursor, 1);

  DiTAccelerationBeforeStepResult repeated =
      strategy.before_step(*context, video_rows, audio_rows, 0, forward_fn);
  EXPECT_FALSE(repeated.ok);
}

TEST(DiffusionAccelerationLifecycleTest, VerifyDetectsUnappliedCorrection) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const std::vector<double> times = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0};
  ASSERT_TRUE(
      strategy
          .initialize(
              make_request(make_config(true, 100.0, 3.0, 2), times, times),
              &context)
          .ok);
  const torch::Tensor base_video = make_base_video_field();
  const torch::Tensor base_audio = make_base_audio_field();
  const VelocityFn velocity_fn = [base_video, base_audio](const torch::Tensor&,
                                                          const torch::Tensor&,
                                                          int64_t,
                                                          double video_time,
                                                          double audio_time) {
    return std::make_pair(base_video * (1.0 + 2.0 * video_time),
                          base_audio * (3.0 - 2.0 * audio_time));
  };
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  // Run the first four steps normally (step 4 is the refresh with pending
  // RAIC correction, handled manually below).
  run_denoising(strategy,
                *context,
                video_rows,
                audio_rows,
                4,
                times,
                times,
                kCondVideoRows,
                kCondAudioRows,
                velocity_fn,
                &forward_calls,
                &error,
                nullptr,
                /*apply_correction=*/true);
  ASSERT_TRUE(error.empty()) << error;
  const int64_t step = 4;
  const DiTAccelerationForwardFn forward_fn = [&]() {
    ++forward_calls;
    return pack_prediction(
        velocity_fn(video_rows, audio_rows, step, times[step], times[step]),
        video_rows,
        audio_rows,
        kCondVideoRows,
        kCondAudioRows);
  };
  DiTAccelerationBeforeStepResult before =
      strategy.before_step(*context, video_rows, audio_rows, step, forward_fn);
  ASSERT_TRUE(before.ok) << before.error;
  DiTAccelerationAfterStepResult after =
      strategy.after_step(*context,
                          video_rows,
                          audio_rows,
                          before.video_velocity,
                          before.audio_velocity,
                          before,
                          step);
  ASSERT_TRUE(after.ok) << after.error;
  EXPECT_TRUE(after.video_correction_pending);
  DiTAccelerationSchedulerStepResult scheduler = strategy.scheduler_step(
      *context,
      video_rows,
      audio_rows,
      after.video_velocity,
      after.audio_velocity,
      step,
      make_scheduler_step_fn(times[step + 1] - times[step], kCondVideoRows),
      make_scheduler_step_fn(times[step + 1] - times[step], kCondAudioRows));
  ASSERT_TRUE(scheduler.ok) << scheduler.error;
  DiTAccelerationVerifyResult verify = strategy.verify_step(*context, step);
  EXPECT_FALSE(verify.ok);
  EXPECT_NE(verify.error.find("pending RAIC correction"), std::string::npos);
  DiTAccelerationCorrectionResult correction =
      strategy.apply_correction(*context, video_rows, audio_rows, step);
  ASSERT_TRUE(correction.ok) << correction.error;
  EXPECT_TRUE(correction.video_correction_applied);
  EXPECT_GT(correction.video_correction_norm, 0.0);
  EXPECT_TRUE(tensor_all_finite(video_rows));
}

TEST(DiffusionAccelerationLifecycleTest, StepLogJsonAndFileOutput) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 5;
  const std::vector<double> times = uniform_times(num_steps);
  ASSERT_TRUE(
      strategy.initialize(make_request(make_config(), times, times), &context)
          .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log =
      run_denoising(strategy,
                    *context,
                    video_rows,
                    audio_rows,
                    num_steps,
                    times,
                    times,
                    kCondVideoRows,
                    kCondAudioRows,
                    constant_velocity(0.25, -0.5),
                    &forward_calls,
                    &error);
  ASSERT_TRUE(error.empty()) << error;
  ASSERT_EQ(log.size(), static_cast<size_t>(num_steps));
  for (size_t step = 0; step < log.size(); ++step) {
    EXPECT_EQ(log[step].step, static_cast<int64_t>(step));
    EXPECT_EQ(log[step].request_id, "request-0");
    EXPECT_NEAR(log[step].video_sampling_time, times[step], 1e-12);
    EXPECT_NEAR(log[step].audio_sampling_time, times[step], 1e-12);
    EXPECT_GE(log[step].before_step_ms, 0.0);
    EXPECT_GE(log[step].gate_ms, 0.0);
    EXPECT_GE(log[step].sync_ms, 0.0);
    EXPECT_GE(log[step].dit_ms, 0.0);
    EXPECT_GE(log[step].after_step_ms, 0.0);
    EXPECT_GE(log[step].scheduler_ms, 0.0);
    EXPECT_GE(log[step].correction_ms, 0.0);
    EXPECT_GE(log[step].verify_ms, 0.0);
  }
  const std::string json = serialize_step_log_json(*context);
  EXPECT_EQ(json.front(), '[');
  EXPECT_EQ(json.back(), ']');
  EXPECT_NE(json.find("\"step\":0"), std::string::npos);
  EXPECT_NE(json.find("\"branch\":\"reuse\""), std::string::npos);
  EXPECT_NE(json.find("\"trigger_reason\":\"cache_not_ready\""),
            std::string::npos);
  EXPECT_NE(json.find("\"trigger_reason\":\"reuse_accepted\""),
            std::string::npos);

  const std::string path = "/tmp/dit_acceleration_step_log_test.jsonl";
  std::remove(path.c_str());
  std::string write_error;
  EXPECT_TRUE(append_step_log_jsonl(*context, path, &write_error))
      << write_error;
  EXPECT_TRUE(write_error.empty());
  {
    std::ifstream input(path);
    std::string line;
    int64_t lines = 0;
    while (std::getline(input, line)) {
      ++lines;
      EXPECT_EQ(line.front(), '{');
      EXPECT_EQ(line.back(), '}');
    }
    EXPECT_EQ(lines, num_steps);
  }
  std::remove(path.c_str());
  std::string missing_error;
  EXPECT_FALSE(append_step_log_jsonl(
      *context, "/nonexistent_dir/dit_acceleration.jsonl", &missing_error));
  EXPECT_FALSE(missing_error.empty());
}

TEST(DiffusionAccelerationLifecycleTest, RejectsMalformedLatentShapes) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const std::vector<double> times = uniform_times(2);
  ASSERT_TRUE(
      strategy.initialize(make_request(make_config(), times, times), &context)
          .ok);
  // Wrong generated row count for the configured grid.
  torch::Tensor wrong_rows = torch::zeros(
      {1, kCondVideoRows + 30, kVideoFeatureDim}, float32_options());
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  DiTAccelerationBeforeStepResult before =
      strategy.before_step(*context, wrong_rows, audio_rows, 0, []() {
        return std::make_pair(torch::Tensor(), torch::Tensor());
      });
  EXPECT_FALSE(before.ok);
  EXPECT_FALSE(before.error.empty());

  // Velocity shape mismatch returned by the forward callback.
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  DiTAccelerationBeforeStepResult second_before =
      strategy.before_step(*context, video_rows, audio_rows, 0, [&]() {
        return std::make_pair(torch::zeros({1, 5, 2}, float32_options()),
                              torch::zeros({1, 5, 3}, float32_options()));
      });
  EXPECT_FALSE(second_before.ok);
}

// ===========================================================================
// End-to-end synthetic trajectory: reuse fraction and accuracy vs native
// ===========================================================================

TEST(DiffusionAccelerationEndToEndTest, MatchesNativeWithinTolerance) {
  const int64_t num_steps = 16;
  const std::vector<double> times = uniform_times(num_steps);
  const torch::Tensor base_video = make_base_video_field() * 0.2;
  const torch::Tensor base_audio = make_base_audio_field() * 0.2;
  const VelocityFn velocity_fn = [base_video, base_audio](const torch::Tensor&,
                                                          const torch::Tensor&,
                                                          int64_t,
                                                          double video_time,
                                                          double audio_time) {
    return std::make_pair(base_video * (1.0 + 2.0 * video_time),
                          base_audio * (1.0 - video_time));
  };

  DiffusionAccelerationStrategy native_strategy;
  std::unique_ptr<DiTAccelerationRequestContext> native_context;
  ASSERT_TRUE(native_strategy
                  .initialize(make_request(make_config(false), times, times),
                              &native_context)
                  .ok);
  torch::Tensor native_video = make_video_rows(kCondVideoRows);
  torch::Tensor native_audio = make_audio_rows(kCondAudioRows);
  int64_t native_forwards = 0;
  std::string native_error;
  run_denoising(native_strategy,
                *native_context,
                native_video,
                native_audio,
                num_steps,
                times,
                times,
                kCondVideoRows,
                kCondAudioRows,
                velocity_fn,
                &native_forwards,
                &native_error);
  ASSERT_TRUE(native_error.empty()) << native_error;
  EXPECT_EQ(native_forwards, num_steps);

  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 1e9, 3.0, 4), times, times),
                              &context)
                  .ok);
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  run_denoising(strategy,
                *context,
                video_rows,
                audio_rows,
                num_steps,
                times,
                times,
                kCondVideoRows,
                kCondAudioRows,
                velocity_fn,
                &forward_calls,
                &error);
  ASSERT_TRUE(error.empty()) << error;
  EXPECT_EQ(forward_calls, 4);
  EXPECT_EQ(context->refresh_count(), 4);
  EXPECT_EQ(context->reuse_count(), 12);
  EXPECT_GE(static_cast<double>(context->reuse_count()) /
                static_cast<double>(num_steps),
            0.7);

  const torch::Tensor native_video_generated =
      native_video.slice(1, kCondVideoRows);
  const torch::Tensor video_generated = video_rows.slice(1, kCondVideoRows);
  const double relative_video_error =
      (video_generated - native_video_generated).norm().item<double>() /
      native_video_generated.norm().item<double>();
  const torch::Tensor native_audio_generated =
      native_audio.slice(1, kCondAudioRows);
  const torch::Tensor audio_generated = audio_rows.slice(1, kCondAudioRows);
  const double relative_audio_error =
      (audio_generated - native_audio_generated).norm().item<double>() /
      native_audio_generated.norm().item<double>();
  EXPECT_LT(relative_video_error, 0.05);
  EXPECT_LT(relative_audio_error, 0.05);
  EXPECT_TRUE(tensor_all_finite(video_rows));
  EXPECT_TRUE(tensor_all_finite(audio_rows));
}

TEST(DiffusionAccelerationEstimatorTest,
     BeforeStepLeavesReuseVelocityEmptyAndAfterStepEstimates) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 3;
  const std::vector<double> times = uniform_times(num_steps);
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 1e9, 3.0, 4), times, times),
                              &context)
                  .ok);
  const torch::Tensor base_video = make_base_video_field();
  const torch::Tensor base_audio = make_base_audio_field();
  const VelocityFn velocity_fn = [base_video, base_audio](const torch::Tensor&,
                                                          const torch::Tensor&,
                                                          int64_t,
                                                          double video_time,
                                                          double audio_time) {
    return std::make_pair(base_video * (1.0 + 2.0 * video_time),
                          base_audio * (3.0 - 2.0 * audio_time));
  };
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  for (int64_t step = 0; step < num_steps; ++step) {
    const double video_time = times[step];
    const double audio_time = times[step];
    const double dt = times[step + 1] - times[step];
    const DiTAccelerationForwardFn forward_fn = [&]() {
      ++forward_calls;
      return pack_prediction(
          velocity_fn(video_rows, audio_rows, step, video_time, audio_time),
          video_rows,
          audio_rows,
          kCondVideoRows,
          kCondAudioRows);
    };
    DiTAccelerationBeforeStepResult before = strategy.before_step(
        *context, video_rows, audio_rows, step, forward_fn);
    ASSERT_TRUE(before.ok) << before.error;
    if (step == 2) {
      EXPECT_EQ(before.branch, DiTAccelerationBranch::kReuse);
      EXPECT_FALSE(before.video_velocity.defined());
      EXPECT_FALSE(before.audio_velocity.defined());
    } else {
      EXPECT_EQ(before.branch, DiTAccelerationBranch::kRefresh);
      EXPECT_TRUE(before.video_velocity.defined());
      EXPECT_TRUE(before.audio_velocity.defined());
    }
    DiTAccelerationAfterStepResult after =
        strategy.after_step(*context,
                            video_rows,
                            audio_rows,
                            before.video_velocity,
                            before.audio_velocity,
                            before,
                            step);
    ASSERT_TRUE(after.ok) << after.error;
    if (step == 2) {
      // Uniform times {0, 1/3, 2/3, 1}, tau = 1.
      // Video: v(1/3) + 0.5 * (v(1/3) - v(0)) = (5/3) + (1/3) = 2.0.
      EXPECT_TRUE(
          torch::allclose(after.video_velocity, base_video * 2.0, 1e-5, 1e-5));
      // Audio: v(1/3) + 0.5 * (v(1/3) - v(0)) = (7/3) - (1/3) = 2.0.
      EXPECT_TRUE(
          torch::allclose(after.audio_velocity, base_audio * 2.0, 1e-5, 1e-5));
    }
    DiTAccelerationSchedulerStepResult scheduler =
        strategy.scheduler_step(*context,
                                video_rows,
                                audio_rows,
                                after.video_velocity,
                                after.audio_velocity,
                                step,
                                make_scheduler_step_fn(dt, kCondVideoRows),
                                make_scheduler_step_fn(dt, kCondAudioRows));
    ASSERT_TRUE(scheduler.ok) << scheduler.error;
    DiTAccelerationCorrectionResult correction =
        strategy.apply_correction(*context, video_rows, audio_rows, step);
    ASSERT_TRUE(correction.ok) << correction.error;
    DiTAccelerationVerifyResult verify = strategy.verify_step(*context, step);
    ASSERT_TRUE(verify.ok) << verify.error;
  }
  EXPECT_EQ(forward_calls, 2);
  EXPECT_TRUE(tensor_all_finite(video_rows));
  EXPECT_TRUE(tensor_all_finite(audio_rows));
}

TEST(DiffusionAccelerationRaicTest, HalfPrecisionCorrectionOverflowIsSkipped) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 4;
  const std::vector<double> times = {0.0, 1.0, 2.0, 3.0, 3.01};
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 0.3, 3.0, 1), times, times),
                              &context)
                  .ok);
  const VelocityFn velocity_fn = [](const torch::Tensor&,
                                    const torch::Tensor&,
                                    int64_t step,
                                    double,
                                    double) {
    const float video_value = step == 3 ? 65504.0f : 0.0f;
    return std::make_pair(
        torch::full({1, kVideoGenRows, kVideoFeatureDim},
                    video_value,
                    float32_options()),
        torch::full(
            {1, kAudioGenRows, kAudioFeatureDim}, 0.0f, float32_options()));
  };
  torch::Tensor video_rows =
      make_video_rows(kCondVideoRows).to(torch::kFloat16);
  torch::Tensor audio_rows =
      make_audio_rows(kCondAudioRows).to(torch::kFloat16);
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log = run_denoising(strategy,
                                                                *context,
                                                                video_rows,
                                                                audio_rows,
                                                                num_steps,
                                                                times,
                                                                times,
                                                                kCondVideoRows,
                                                                kCondAudioRows,
                                                                velocity_fn,
                                                                &forward_calls,
                                                                &error);
  ASSERT_TRUE(error.empty()) << error;
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[3].branch, DiTAccelerationBranch::kRefresh);
  // The FP32 RAIC sum is finite (~66160) but overflows FP16, so the correction
  // must be skipped rather than writing Inf into the output.
  EXPECT_FALSE(log[3].video_correction_applied);
  EXPECT_NEAR(log[3].video_correction_norm, 0.0, 1e-6);
  EXPECT_EQ(forward_calls, 3);
  EXPECT_TRUE(tensor_all_finite(video_rows));
  EXPECT_TRUE(tensor_all_finite(audio_rows));
}

TEST(DiffusionAccelerationRaicTest, TrueHistoryStoresUncorrectedRefreshState) {
  DiffusionAccelerationStrategy strategy;
  std::unique_ptr<DiTAccelerationRequestContext> context;
  const int64_t num_steps = 6;
  const std::vector<double> times = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2};
  ASSERT_TRUE(strategy
                  .initialize(make_request(
                                  make_config(true, 1e9, 3.0, 1), times, times),
                              &context)
                  .ok);
  const torch::Tensor base_video = make_base_video_field();
  const torch::Tensor base_audio = make_base_audio_field();
  const VelocityFn velocity_fn = [base_video, base_audio](const torch::Tensor&,
                                                          const torch::Tensor&,
                                                          int64_t,
                                                          double video_time,
                                                          double) {
    return std::make_pair(base_video * (1.0 + 2.0 * video_time), base_audio);
  };
  torch::Tensor video_rows = make_video_rows(kCondVideoRows);
  torch::Tensor audio_rows = make_audio_rows(kCondAudioRows);
  int64_t forward_calls = 0;
  std::string error;
  const std::vector<DiTAccelerationStepLog> log = run_denoising(strategy,
                                                                *context,
                                                                video_rows,
                                                                audio_rows,
                                                                num_steps,
                                                                times,
                                                                times,
                                                                kCondVideoRows,
                                                                kCondAudioRows,
                                                                velocity_fn,
                                                                &forward_calls,
                                                                &error);
  ASSERT_TRUE(error.empty()) << error;
  ASSERT_EQ(log.size(), static_cast<size_t>(num_steps));
  EXPECT_EQ(log[2].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[3].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[3].trigger, DiTAccelerationTrigger::kMaxReuseReached);
  EXPECT_EQ(log[4].branch, DiTAccelerationBranch::kReuse);
  EXPECT_EQ(log[5].branch, DiTAccelerationBranch::kRefresh);
  EXPECT_EQ(log[5].trigger, DiTAccelerationTrigger::kMaxReuseReached);
  EXPECT_EQ(forward_calls, 4);
  // The step-5 anchor must be the actual pre-correction step-3 latent state
  // (x3 = x0 + 0.8 * base) rather than the corrected state
  // (x3 + e3 = x0 + 0.92 * base). With the true state the trapezoidal
  // prediction cancels the realized trajectory exactly; using the corrected
  // anchor would leave a nonzero 0.12 * base correction norm.
  EXPECT_NEAR(log[5].video_correction_norm, 0.0, 1e-4);
  EXPECT_EQ(log[3].video_correction_applied, true);
  EXPECT_TRUE(tensor_all_finite(video_rows));
  EXPECT_TRUE(tensor_all_finite(audio_rows));
}

}  // namespace
}  // namespace xllm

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

#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

#include "core/framework/parallel_state/process_group.h"

namespace xllm {

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kMinSecantNormSq = 1e-12;
constexpr double kSecantScaleLimit = 4.0;

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

void push_unique_group(std::vector<ProcessGroup*>& groups,
                       ProcessGroup* group) {
  if (group == nullptr || group->world_size() <= 1) {
    return;
  }
  if (std::find(groups.begin(), groups.end(), group) == groups.end()) {
    groups.emplace_back(group);
  }
}

}  // namespace

const char* accel_branch_name(AccelBranch branch) {
  return branch == AccelBranch::REUSE ? "reuse" : "refresh";
}

const char* accel_reason_name(AccelReason reason) {
  switch (reason) {
    case AccelReason::NONE:
      return "none";
    case AccelReason::DISABLED:
      return "disabled";
    case AccelReason::WARMUP:
      return "warmup";
    case AccelReason::TAIL:
      return "tail";
    case AccelReason::SPECTRAL_GATE:
      return "spectral_gate";
    case AccelReason::MAX_REUSE:
      return "max_reuse";
    case AccelReason::CACHE_NOT_READY:
      return "cache_not_ready";
    case AccelReason::INVALID_OPTIONS:
      return "invalid_options";
    case AccelReason::INVALID_TIMESTEP:
      return "invalid_timestep";
    case AccelReason::INVALID_STATE:
      return "invalid_state";
    case AccelReason::INVALID_ESTIMATE:
      return "invalid_estimate";
    case AccelReason::PEER_REFRESH:
      return "peer_refresh";
    case AccelReason::ERROR_BUDGET:
      return "error_budget";
  }
  return "unknown";
}

DiffusionAccelStrategy::~DiffusionAccelStrategy() { reset(); }

bool DiffusionAccelStrategy::options_are_valid(
    const DiffusionAccelOptions& options) {
  if (!std::isfinite(options.threshold) || options.threshold < 0.0) {
    return false;
  }
  if (!std::isfinite(options.power) || options.power < 0.0) {
    return false;
  }
  if (!std::isfinite(options.raic_gain) || options.raic_gain < 0.0) {
    return false;
  }
  if (!std::isfinite(options.velocity_gain) || options.velocity_gain < 0.0) {
    return false;
  }
  if (!std::isfinite(options.error_budget) || options.error_budget < 0.0) {
    return false;
  }
  if (!std::isfinite(options.eps) || options.eps <= 0.0) {
    return false;
  }
  if (options.warmup_steps < 0 || options.tail_steps < 0 ||
      options.max_reuse_steps < 0) {
    return false;
  }
  return true;
}

bool DiffusionAccelStrategy::schedule_is_valid(
    const std::vector<double>& times) {
  if (times.size() < 2) {
    return false;
  }
  for (size_t index = 0; index < times.size(); ++index) {
    if (!std::isfinite(times[index])) {
      return false;
    }
    if (index > 0 && times[index] <= times[index - 1]) {
      return false;
    }
  }
  return true;
}

bool DiffusionAccelStrategy::tensor_is_finite(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.numel() == 0) {
    return false;
  }
  return torch::isfinite(tensor).all().item<bool>();
}

int64_t DiffusionAccelStrategy::tensor_bytes(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return 0;
  }
  return static_cast<int64_t>(tensor.nbytes());
}

void DiffusionAccelStrategy::clear_pending(ModalityTrack& track) {
  track.pending_delta = torch::Tensor();
  track.has_pending_delta = false;
}

void DiffusionAccelStrategy::clear_track(ModalityTrack& track) {
  track.has_previous = false;
  track.has_latest = false;
  track.previous_t = 0.0;
  track.latest_t = 0.0;
  track.previous_x = torch::Tensor();
  track.previous_v = torch::Tensor();
  track.latest_x = torch::Tensor();
  track.latest_v = torch::Tensor();
  track.reuse_in_segment = 0;
  track.reuse_time_sum = 0.0;
  track.trajectory_step = 0;
  clear_pending(track);
}

torch::Tensor DiffusionAccelStrategy::slice_generated(const torch::Tensor& rows,
                                                      int64_t condition_rows) {
  CHECK_EQ(rows.dim(), 3) << "Denoising rows must have shape [B, S, D]";
  CHECK_GE(condition_rows, 0);
  CHECK_LT(condition_rows, rows.size(1))
      << "condition_rows must leave generated rows";
  return condition_rows > 0 ? rows.slice(/*dim=*/1, condition_rows) : rows;
}

torch::TensorOptions DiffusionAccelStrategy::fp32_on(
    const torch::Device& device) const {
  return torch::TensorOptions().dtype(torch::kFloat32).device(device);
}

void DiffusionAccelStrategy::initialize(const std::string& request_id,
                                        const DiffusionAccelOptions& options,
                                        const std::vector<double>& video_t,
                                        const std::vector<double>& audio_t,
                                        int64_t video_condition_rows,
                                        int64_t audio_condition_rows,
                                        DiffusionGridShape grid,
                                        ProcessGroup* sp_group,
                                        ProcessGroup* cfg_group,
                                        ProcessGroup* tp_group,
                                        AccelDecisionSyncFn sync_override) {
  reset();
  request_id_ = request_id;
  options_ = options;
  video_t_ = video_t;
  audio_t_ = audio_t;
  video_condition_rows_ = video_condition_rows;
  audio_condition_rows_ = audio_condition_rows;
  grid_ = grid;
  sp_group_ = sp_group;
  cfg_group_ = cfg_group;
  tp_group_ = tp_group;
  sync_override_ = std::move(sync_override);

  CHECK_EQ(video_t_.size(), audio_t_.size())
      << "Video and audio solver grids must have equal length";
  CHECK_GE(video_t_.size(), static_cast<size_t>(2))
      << "Solver grid must contain at least two time points";
  CHECK_GE(video_condition_rows_, 0);
  CHECK_GE(audio_condition_rows_, 0);
  num_steps_ = static_cast<int64_t>(video_t_.size()) - 1;
  initialized_ = true;

  if (!options_.enabled) {
    // Disabled path owns no torch cache tensors.
    options_valid_ = true;
    return;
  }

  const bool grid_valid =
      grid_.frames > 0 && grid_.height > 0 && grid_.width > 0;
  options_valid_ = options_are_valid(options_) && schedule_is_valid(video_t_) &&
                   schedule_is_valid(audio_t_) && grid_valid;
  if (!options_valid_) {
    LOG(WARNING) << "Diffusion acceleration request " << request_id_
                 << " has invalid options, schedule, or spatial grid; all "
                    "steps will run the full denoiser.";
  }
  if (options_.log_steps) {
    step_logs_.reserve(static_cast<size_t>(num_steps_));
  }
}

void DiffusionAccelStrategy::build_spectral_weight(
    const torch::Device& device) {
  if (spectral_weight_ready_) {
    return;
  }
  const int64_t frames = grid_.frames;
  const int64_t height = grid_.height;
  const int64_t width = grid_.width;
  const torch::TensorOptions options = fp32_on(device);
  // Normalize frequencies so that the spatial Nyquist frequency maps to 1.0
  // and the low-pass weight covers the full [0, 1] radius range.
  torch::Tensor freq_t = (2.0 * torch::fft::fftfreq(frames, /*d=*/1.0, options))
                             .view({frames, 1, 1});
  torch::Tensor freq_h = (2.0 * torch::fft::fftfreq(height, /*d=*/1.0, options))
                             .view({1, height, 1});
  torch::Tensor freq_w = (2.0 * torch::fft::rfftfreq(width, /*d=*/1.0, options))
                             .view({1, 1, width / 2 + 1});
  torch::Tensor radius =
      torch::sqrt(freq_t.square() + freq_h.square() + freq_w.square());
  // Low-pass weight: |f|^power penalty, normalized to unit mean so the score
  // is comparable across different patch grids and power values.
  torch::Tensor weight =
      (1.0 + torch::pow(radius, options_.power)).reciprocal();
  weight = weight / (weight.mean() + options_.eps);
  spectral_weight_ = weight.unsqueeze(/*dim=*/-1).contiguous();
  spectral_weight_ready_ = true;
  refresh_cache_peak();
}

bool DiffusionAccelStrategy::spectral_change(const torch::Tensor& video_suffix,
                                             double solver_t,
                                             double& score) {
  score = 0.0;
  if (!gate_reference_video_.defined() || !video_suffix.defined()) {
    return false;
  }
  if (video_suffix.sizes() != gate_reference_video_.sizes()) {
    return false;
  }
  if (video_suffix.device() != gate_reference_video_.device()) {
    return false;
  }
  if (!std::isfinite(solver_t)) {
    return false;
  }
  const int64_t frames = grid_.frames;
  const int64_t height = grid_.height;
  const int64_t width = grid_.width;
  const int64_t expected_rows = frames * height * width;
  if (video_suffix.size(0) != 1 || video_suffix.size(1) != expected_rows) {
    return false;
  }
  build_spectral_weight(video_suffix.device());
  if (!spectral_weight_.defined() ||
      spectral_weight_.device() != video_suffix.device()) {
    return false;
  }
  const int64_t channels = video_suffix.size(2);
  torch::Tensor current_grid =
      video_suffix.to(torch::kFloat32).view({frames, height, width, channels});
  torch::Tensor reference_grid = gate_reference_video_.to(torch::kFloat32)
                                     .view({frames, height, width, channels});
  if (!tensor_is_finite(current_grid) || !tensor_is_finite(reference_grid)) {
    return false;
  }
  std::vector<int64_t> fft_size = {frames, height, width};
  std::vector<int64_t> fft_dims = {0, 1, 2};
  const std::optional<torch::IntArrayRef> size_opt =
      torch::IntArrayRef(fft_size);
  const std::optional<torch::IntArrayRef> dim_opt =
      torch::IntArrayRef(fft_dims);
  torch::Tensor current_fft =
      torch::fft::rfftn(current_grid, size_opt, dim_opt);
  torch::Tensor reference_fft =
      torch::fft::rfftn(reference_grid, size_opt, dim_opt);
  torch::Tensor delta_freq = current_fft - reference_fft;
  torch::Tensor delta_space =
      torch::fft::irfftn(delta_freq * spectral_weight_, size_opt, dim_opt);
  torch::Tensor reference_space =
      torch::fft::irfftn(reference_fft * spectral_weight_, size_opt, dim_opt);
  const double numerator = delta_space.abs().sum().item<double>();
  const double denominator =
      reference_space.abs().sum().item<double>() + options_.eps;
  if (!std::isfinite(numerator) || !std::isfinite(denominator) ||
      denominator <= 0.0) {
    return false;
  }
  const double relative_change = numerator / denominator;
  if (!std::isfinite(relative_change) || relative_change < 0.0) {
    return false;
  }
  score = relative_change;
  return true;
}

bool DiffusionAccelStrategy::compute_secant_scale(
    const ModalityTrack& track,
    const torch::Tensor& current_suffix,
    double current_t,
    double& scale,
    AccelReason& reason) const {
  scale = 0.0;
  reason = AccelReason::NONE;
  if (!track.has_previous || !track.has_latest) {
    reason = AccelReason::CACHE_NOT_READY;
    return false;
  }
  const double dt_secant = track.latest_t - track.previous_t;
  const double dt_current = current_t - track.latest_t;
  if (!std::isfinite(dt_secant) || !std::isfinite(dt_current) ||
      dt_secant <= options_.eps || dt_current < 0.0) {
    reason = AccelReason::INVALID_TIMESTEP;
    return false;
  }
  if (!current_suffix.defined() ||
      current_suffix.sizes() != track.latest_x.sizes() ||
      track.latest_x.sizes() != track.previous_x.sizes() ||
      track.latest_v.sizes() != track.previous_v.sizes()) {
    reason = AccelReason::INVALID_STATE;
    return false;
  }
  torch::Tensor dx_secant = track.latest_x - track.previous_x;
  torch::Tensor dx_current =
      current_suffix.to(torch::kFloat32) - track.latest_x;
  const double norm_sq = dx_secant.square().sum().item<double>();
  if (!std::isfinite(norm_sq) || norm_sq <= kMinSecantNormSq) {
    reason = AccelReason::INVALID_ESTIMATE;
    return false;
  }
  const double dot = (dx_current * dx_secant).sum().item<double>();
  const double projection = dot / norm_sq;
  if (!std::isfinite(projection)) {
    reason = AccelReason::INVALID_ESTIMATE;
    return false;
  }
  const double time_ratio = dt_current / dt_secant;
  const double limit = kSecantScaleLimit * std::max(1.0, std::abs(time_ratio));
  if (std::abs(projection) > limit) {
    reason = AccelReason::INVALID_ESTIMATE;
    return false;
  }
  scale = projection;
  return true;
}

bool DiffusionAccelStrategy::extrapolate_velocity(
    const ModalityTrack& track,
    const torch::Tensor& /*current_suffix*/,
    double /*current_t*/,
    double scale,
    torch::ScalarType dtype,
    const torch::Device& device,
    torch::Tensor& velocity) const {
  if (!track.has_previous || !track.has_latest) {
    return false;
  }
  torch::Tensor estimate =
      track.latest_v +
      (options_.velocity_gain * scale) * (track.latest_v - track.previous_v);
  if (!tensor_is_finite(estimate)) {
    return false;
  }
  torch::Tensor converted = estimate.to(device, dtype).contiguous();
  if (!tensor_is_finite(converted)) {
    return false;
  }
  velocity = std::move(converted);
  return true;
}

bool DiffusionAccelStrategy::compute_residual(
    const ModalityTrack& track,
    const torch::Tensor& current_suffix,
    const torch::Tensor& true_velocity_suffix,
    double current_t,
    double& residual) const {
  residual = 0.0;
  double scale = 0.0;
  AccelReason reason = AccelReason::NONE;
  if (!compute_secant_scale(track, current_suffix, current_t, scale, reason)) {
    return false;
  }
  torch::Tensor estimated;
  if (!extrapolate_velocity(track,
                            current_suffix,
                            current_t,
                            scale,
                            torch::kFloat32,
                            current_suffix.device(),
                            estimated)) {
    return false;
  }
  torch::Tensor truth = true_velocity_suffix.to(torch::kFloat32);
  torch::Tensor difference = estimated - truth;
  const double difference_norm_sq = difference.square().sum().item<double>();
  const double truth_norm_sq = truth.square().sum().item<double>();
  if (!std::isfinite(difference_norm_sq) || !std::isfinite(truth_norm_sq) ||
      difference_norm_sq < 0.0 || truth_norm_sq < 0.0) {
    return false;
  }
  const double relative =
      std::sqrt(difference_norm_sq) / (std::sqrt(truth_norm_sq) + options_.eps);
  if (!std::isfinite(relative) || relative < 0.0) {
    return false;
  }
  residual = relative;
  return true;
}

bool DiffusionAccelStrategy::prepare_correction(
    ModalityTrack& track,
    const torch::Tensor& current_suffix,
    const torch::Tensor& true_velocity_suffix,
    double current_t,
    bool& has_correction) {
  has_correction = false;
  clear_pending(track);
  if (options_.raic_gain <= 0.0 || track.reuse_in_segment <= 0) {
    return true;
  }
  const double dt_span = current_t - track.latest_t;
  if (!std::isfinite(dt_span) || dt_span <= options_.eps ||
      track.reuse_time_sum <= 0.0) {
    return true;
  }
  double scale = 0.0;
  AccelReason reason = AccelReason::NONE;
  if (!compute_secant_scale(track, current_suffix, current_t, scale, reason)) {
    return true;
  }
  torch::Tensor estimated_velocity;
  if (!extrapolate_velocity(track,
                            current_suffix,
                            current_t,
                            scale,
                            torch::kFloat32,
                            current_suffix.device(),
                            estimated_velocity)) {
    return true;
  }
  const double integral_weight = track.reuse_time_sum / dt_span;
  torch::Tensor delta =
      (-options_.raic_gain * integral_weight) *
      (estimated_velocity - true_velocity_suffix.to(torch::kFloat32));
  if (!tensor_is_finite(delta)) {
    return true;
  }
  track.pending_delta = delta.detach().to(torch::kFloat32).contiguous().clone();
  track.has_pending_delta = true;
  has_correction = true;
  return true;
}

std::array<int32_t, 2> DiffusionAccelStrategy::synchronize_decision(
    int32_t local_force,
    int32_t local_want,
    const torch::Device& fallback_device) const {
  if (sync_override_) {
    return sync_override_(local_force, local_want);
  }
  std::vector<ProcessGroup*> groups;
  groups.reserve(3);
  push_unique_group(groups, sp_group_);
  push_unique_group(groups, cfg_group_);
  push_unique_group(groups, tp_group_);
  int32_t force_flag = local_force > 0 ? 1 : 0;
  int32_t want_flag = local_want > 0 ? 1 : 0;
  if (groups.empty()) {
    return {force_flag, want_flag};
  }
  for (ProcessGroup* group : groups) {
    const torch::Device group_device = group->device().type() == torch::kCPU
                                           ? fallback_device
                                           : group->device();
    torch::Tensor flags = torch::tensor(
        {force_flag, want_flag},
        torch::TensorOptions().dtype(torch::kInt32).device(group_device));
    group->allreduce(flags);
    torch::Tensor host_flags = flags.to(torch::kCPU);
    force_flag = (force_flag != 0 || host_flags[0].item<int32_t>() > 0) ? 1 : 0;
    want_flag = (want_flag != 0 || host_flags[1].item<int32_t>() > 0) ? 1 : 0;
  }
  return {force_flag, want_flag};
}

AccelBeforeResult DiffusionAccelStrategy::before_step(
    int64_t step,
    const torch::Tensor& video_rows,
    const torch::Tensor& audio_rows,
    const AccelForwardFn& full_forward) {
  CHECK(initialized_) << "initialize must be called before before_step";
  CHECK(stage_ == Stage::IDLE)
      << "before_step called out of order; expected IDLE";
  CHECK_GE(step, 0);
  CHECK_LT(step, num_steps_);
  CHECK(static_cast<bool>(full_forward)) << "full_forward must be callable";

  active_step_ = step;
  active_spectral_score_ = 0.0;
  clear_pending(video_track_);
  clear_pending(audio_track_);
  current_log_ = AccelStepLog{};
  current_log_.step = step;
  current_log_.video_t = video_t_[static_cast<size_t>(step)];
  current_log_.audio_t = audio_t_[static_cast<size_t>(step)];

  AccelBeforeResult result;
  if (!options_.enabled) {
    active_branch_ = AccelBranch::REFRESH;
    active_reason_ = AccelReason::DISABLED;
    const Clock::time_point forward_start = Clock::now();
    AccelVelocityPair prediction = full_forward();
    const double forward_ms = elapsed_ms(forward_start, Clock::now());
    result.branch = active_branch_;
    result.reason = active_reason_;
    result.video_velocity = std::move(prediction.video);
    result.audio_velocity = std::move(prediction.audio);
    current_log_.branch = result.branch;
    current_log_.reason = result.reason;
    current_log_.forward_ms = forward_ms;
    stage_ = Stage::BEFORE_DONE;
    return result;
  }

  torch::Tensor video_suffix =
      slice_generated(video_rows, video_condition_rows_);
  torch::Tensor audio_suffix =
      slice_generated(audio_rows, audio_condition_rows_);

  int32_t local_force = 0;
  int32_t local_want = 0;
  AccelReason local_reason = AccelReason::NONE;
  double spectral_score = 0.0;

  const Clock::time_point gate_start = Clock::now();
  const double dt_video = video_t_[static_cast<size_t>(step + 1)] -
                          video_t_[static_cast<size_t>(step)];
  const double dt_audio = audio_t_[static_cast<size_t>(step + 1)] -
                          audio_t_[static_cast<size_t>(step)];
  if (!options_valid_) {
    local_force = 1;
    local_reason = AccelReason::INVALID_OPTIONS;
  } else if (step < options_.warmup_steps) {
    local_force = 1;
    local_reason = AccelReason::WARMUP;
  } else if (options_.tail_steps > 0 &&
             step >= num_steps_ - options_.tail_steps) {
    local_force = 1;
    local_reason = AccelReason::TAIL;
  } else if (!std::isfinite(dt_video) || !std::isfinite(dt_audio) ||
             dt_video <= options_.eps || dt_audio <= options_.eps) {
    local_force = 1;
    local_reason = AccelReason::INVALID_TIMESTEP;
  } else if (!tensor_is_finite(video_suffix) ||
             !tensor_is_finite(audio_suffix)) {
    local_force = 1;
    local_reason = AccelReason::INVALID_STATE;
  } else if (!video_track_.has_previous || !video_track_.has_latest ||
             !audio_track_.has_previous || !audio_track_.has_latest) {
    local_force = 1;
    local_reason = AccelReason::CACHE_NOT_READY;
  } else if (options_.max_reuse_steps > 0 &&
             consecutive_reuse_ >= options_.max_reuse_steps) {
    local_want = 1;
    local_reason = AccelReason::MAX_REUSE;
  } else if (options_.error_budget > 0.0 && consecutive_reuse_ > 0 &&
             residual_ema_ * static_cast<double>(consecutive_reuse_ + 1) >=
                 options_.error_budget) {
    local_want = 1;
    local_reason = AccelReason::ERROR_BUDGET;
  } else {
    double score = 0.0;
    if (!spectral_change(
            video_suffix, video_t_[static_cast<size_t>(step)], score)) {
      local_force = 1;
      local_reason = AccelReason::INVALID_STATE;
    } else {
      spectral_score = score;
      if (accumulated_score_ + score >= options_.threshold) {
        local_want = 1;
        local_reason = AccelReason::SPECTRAL_GATE;
      } else {
        // Validate the reuse estimate before making a skip decision so that a
        // numerical failure triggers a synchronized full refresh everywhere.
        double video_scale = 0.0;
        double audio_scale = 0.0;
        AccelReason video_reason = AccelReason::NONE;
        AccelReason audio_reason = AccelReason::NONE;
        const bool video_ok =
            compute_secant_scale(video_track_,
                                 video_suffix,
                                 video_t_[static_cast<size_t>(step)],
                                 video_scale,
                                 video_reason);
        const bool audio_ok =
            video_ok &&
            compute_secant_scale(audio_track_,
                                 audio_suffix,
                                 audio_t_[static_cast<size_t>(step)],
                                 audio_scale,
                                 audio_reason);
        if (!video_ok || !audio_ok) {
          local_force = 1;
          local_reason = video_ok ? audio_reason : video_reason;
        } else {
          torch::Tensor video_estimate;
          torch::Tensor audio_estimate;
          const bool video_estimate_ok =
              extrapolate_velocity(video_track_,
                                   video_suffix,
                                   video_t_[static_cast<size_t>(step)],
                                   video_scale,
                                   video_suffix.scalar_type(),
                                   video_suffix.device(),
                                   video_estimate);
          const bool audio_estimate_ok =
              video_estimate_ok &&
              extrapolate_velocity(audio_track_,
                                   audio_suffix,
                                   audio_t_[static_cast<size_t>(step)],
                                   audio_scale,
                                   audio_suffix.scalar_type(),
                                   audio_suffix.device(),
                                   audio_estimate);
          if (!video_estimate_ok || !audio_estimate_ok) {
            local_force = 1;
            local_reason = AccelReason::INVALID_ESTIMATE;
          }
        }
      }
    }
  }
  const double gate_ms = elapsed_ms(gate_start, Clock::now());
  const Clock::time_point sync_start = Clock::now();
  const std::array<int32_t, 2> consensus =
      synchronize_decision(local_force, local_want, video_rows.device());
  const double sync_ms = elapsed_ms(sync_start, Clock::now());
  const bool global_force = consensus[0] != 0;
  const bool global_want = consensus[1] != 0;
  double forward_ms = 0.0;

  if (global_force || global_want) {
    active_branch_ = AccelBranch::REFRESH;
    if (local_force != 0 || local_want != 0) {
      active_reason_ = local_reason;
    } else {
      active_reason_ = AccelReason::PEER_REFRESH;
      ++peer_refresh_steps_;
    }
    clear_pending(video_track_);
    clear_pending(audio_track_);
    const Clock::time_point forward_start = Clock::now();
    AccelVelocityPair prediction = full_forward();
    forward_ms = elapsed_ms(forward_start, Clock::now());
    result.video_velocity = std::move(prediction.video);
    result.audio_velocity = std::move(prediction.audio);
  } else {
    active_branch_ = AccelBranch::REUSE;
    active_reason_ = AccelReason::NONE;
    accumulated_score_ += spectral_score;
  }

  result.branch = active_branch_;
  result.reason = active_reason_;
  result.spectral_score = spectral_score;
  result.accumulated_score = accumulated_score_;
  current_log_.branch = result.branch;
  current_log_.reason = result.reason;
  current_log_.spectral_score = spectral_score;
  current_log_.accumulated_score = accumulated_score_;
  current_log_.gate_ms = gate_ms;
  current_log_.sync_ms = sync_ms;
  current_log_.forward_ms = forward_ms;
  stage_ = Stage::BEFORE_DONE;
  refresh_cache_peak();
  return result;
}

AccelAfterResult DiffusionAccelStrategy::after_step(
    int64_t step,
    const torch::Tensor& video_rows,
    const torch::Tensor& audio_rows,
    const torch::Tensor& video_true_velocity,
    const torch::Tensor& audio_true_velocity) {
  CHECK(stage_ == Stage::BEFORE_DONE)
      << "after_step called out of order; expected BEFORE_DONE";
  CHECK_EQ(step, active_step_);

  AccelAfterResult result;
  if (!options_.enabled) {
    result.video_velocity = video_true_velocity;
    result.audio_velocity = audio_true_velocity;
    stage_ = Stage::AFTER_DONE;
    return result;
  }

  const Clock::time_point estimate_start = Clock::now();
  torch::Tensor video_suffix =
      slice_generated(video_rows, video_condition_rows_);
  torch::Tensor audio_suffix =
      slice_generated(audio_rows, audio_condition_rows_);
  const double video_t = video_t_[static_cast<size_t>(step)];
  const double audio_t = audio_t_[static_cast<size_t>(step)];
  const double dt_video = video_t_[static_cast<size_t>(step + 1)] - video_t;
  const double dt_audio = audio_t_[static_cast<size_t>(step + 1)] - audio_t;

  if (active_branch_ == AccelBranch::REFRESH) {
    CHECK(video_true_velocity.defined() && audio_true_velocity.defined())
        << "REFRESH branch requires true denoiser velocities";
    torch::Tensor video_v =
        slice_generated(video_true_velocity, video_condition_rows_)
            .to(torch::kFloat32)
            .contiguous();
    torch::Tensor audio_v =
        slice_generated(audio_true_velocity, audio_condition_rows_)
            .to(torch::kFloat32)
            .contiguous();
    const bool cache_inputs_finite =
        tensor_is_finite(video_suffix) && tensor_is_finite(audio_suffix) &&
        tensor_is_finite(video_v) && tensor_is_finite(audio_v);
    if (cache_inputs_finite) {
      // Observe the normalized velocity residual at the refresh endpoint.
      // Its exponential moving average calibrates the optional error-budget
      // guard for the next reuse segment.
      double residual_sum = 0.0;
      int32_t residual_count = 0;
      if (video_track_.reuse_in_segment > 0) {
        double residual = 0.0;
        if (compute_residual(
                video_track_, video_suffix, video_v, video_t, residual)) {
          residual_sum += residual;
          ++residual_count;
        }
      }
      if (audio_track_.reuse_in_segment > 0) {
        double residual = 0.0;
        if (compute_residual(
                audio_track_, audio_suffix, audio_v, audio_t, residual)) {
          residual_sum += residual;
          ++residual_count;
        }
      }
      if (residual_count > 0) {
        const double batch_residual =
            residual_sum / static_cast<double>(residual_count);
        residual_ema_ = has_residual_ema_
                            ? 0.5 * residual_ema_ + 0.5 * batch_residual
                            : batch_residual;
        has_residual_ema_ = true;
      }

      bool has_video_correction = false;
      bool has_audio_correction = false;
      prepare_correction(
          video_track_, video_suffix, video_v, video_t, has_video_correction);
      prepare_correction(
          audio_track_, audio_suffix, audio_v, audio_t, has_audio_correction);
      result.has_video_correction = has_video_correction;
      result.has_audio_correction = has_audio_correction;

      auto commit_anchor = [](ModalityTrack& track,
                              const torch::Tensor& suffix,
                              const torch::Tensor& velocity,
                              double time) {
        if (track.has_latest) {
          track.previous_x = std::move(track.latest_x);
          track.previous_v = std::move(track.latest_v);
          track.previous_t = track.latest_t;
          track.has_previous = true;
        }
        track.latest_x =
            suffix.detach().to(torch::kFloat32).contiguous().clone();
        track.latest_v =
            velocity.detach().to(torch::kFloat32).contiguous().clone();
        track.latest_t = time;
        track.has_latest = true;
        track.reuse_in_segment = 0;
        track.reuse_time_sum = 0.0;
      };
      commit_anchor(video_track_, video_suffix, video_v, video_t);
      commit_anchor(audio_track_, audio_suffix, audio_v, audio_t);
    } else {
      LOG(WARNING) << "Diffusion acceleration request " << request_id_
                   << " step " << step
                   << " saw non-finite refresh inputs; clearing anchors.";
      const int64_t video_trajectory = video_track_.trajectory_step;
      const int64_t audio_trajectory = audio_track_.trajectory_step;
      clear_track(video_track_);
      clear_track(audio_track_);
      video_track_.trajectory_step = video_trajectory;
      audio_track_.trajectory_step = audio_trajectory;
      residual_ema_ = 0.0;
      has_residual_ema_ = false;
    }
    accumulated_score_ = 0.0;
    consecutive_reuse_ = 0;
    ++full_steps_;
    result.video_velocity = video_true_velocity;
    result.audio_velocity = audio_true_velocity;
  } else {
    double video_scale = 0.0;
    double audio_scale = 0.0;
    AccelReason video_reason = AccelReason::NONE;
    AccelReason audio_reason = AccelReason::NONE;
    const bool video_ok = compute_secant_scale(
        video_track_, video_suffix, video_t, video_scale, video_reason);
    CHECK(video_ok) << "REUSE video feasibility failed at step " << step << ": "
                    << accel_reason_name(video_reason);
    const bool audio_ok = compute_secant_scale(
        audio_track_, audio_suffix, audio_t, audio_scale, audio_reason);
    CHECK(audio_ok) << "REUSE audio feasibility failed at step " << step << ": "
                    << accel_reason_name(audio_reason);
    CHECK(extrapolate_velocity(video_track_,
                               video_suffix,
                               video_t,
                               video_scale,
                               video_suffix.scalar_type(),
                               video_suffix.device(),
                               result.video_velocity))
        << "REUSE video velocity estimate became invalid at step " << step;
    CHECK(extrapolate_velocity(audio_track_,
                               audio_suffix,
                               audio_t,
                               audio_scale,
                               audio_suffix.scalar_type(),
                               audio_suffix.device(),
                               result.audio_velocity))
        << "REUSE audio velocity estimate became invalid at step " << step;
    result.video_scale = video_scale;
    result.audio_scale = audio_scale;

    // Track how much reuse integration weight this segment carries so that a
    // later refresh can correct the accumulated drift.
    video_track_.reuse_time_sum += dt_video * (video_t - video_track_.latest_t);
    audio_track_.reuse_time_sum += dt_audio * (audio_t - audio_track_.latest_t);
    ++video_track_.reuse_in_segment;
    ++audio_track_.reuse_in_segment;
    ++consecutive_reuse_;
    ++reuse_steps_;
  }

  // Keep the reference latent for the next step's runtime spectral gate.
  gate_reference_video_ =
      video_suffix.detach().to(torch::kFloat32).contiguous().clone();
  ++video_track_.trajectory_step;
  ++audio_track_.trajectory_step;
  ++total_steps_;
  current_log_.estimate_ms = elapsed_ms(estimate_start, Clock::now());
  stage_ = Stage::AFTER_DONE;
  refresh_cache_peak();
  return result;
}

void DiffusionAccelStrategy::scheduler_step(
    torch::Tensor& video_rows,
    torch::Tensor& audio_rows,
    const torch::Tensor& video_velocity,
    const torch::Tensor& audio_velocity,
    const torch::Tensor& video_timestep,
    const torch::Tensor& audio_timestep,
    const AccelSchedulerStepFn& video_scheduler,
    const AccelSchedulerStepFn& audio_scheduler) {
  CHECK(stage_ == Stage::AFTER_DONE)
      << "scheduler_step called out of order; expected AFTER_DONE";
  CHECK(static_cast<bool>(video_scheduler));
  CHECK(static_cast<bool>(audio_scheduler));

  const Clock::time_point scheduler_start = Clock::now();
  torch::Tensor video_suffix =
      slice_generated(video_rows, video_condition_rows_);
  torch::Tensor audio_suffix =
      slice_generated(audio_rows, audio_condition_rows_);
  torch::Tensor video_velocity_generated =
      video_velocity.size(1) == video_suffix.size(1)
          ? video_velocity
          : slice_generated(video_velocity, video_condition_rows_);
  torch::Tensor audio_velocity_generated =
      audio_velocity.size(1) == audio_suffix.size(1)
          ? audio_velocity
          : slice_generated(audio_velocity, audio_condition_rows_);
  torch::Tensor next_video =
      video_scheduler(video_velocity_generated, video_timestep, video_suffix);
  torch::Tensor next_audio =
      audio_scheduler(audio_velocity_generated, audio_timestep, audio_suffix);
  if (video_condition_rows_ > 0) {
    video_suffix.copy_(next_video);
  } else {
    video_rows = std::move(next_video);
  }
  if (audio_condition_rows_ > 0) {
    audio_suffix.copy_(next_audio);
  } else {
    audio_rows = std::move(next_audio);
  }
  current_log_.scheduler_ms = elapsed_ms(scheduler_start, Clock::now());
  stage_ = Stage::SCHEDULER_DONE;
}

AccelApplyResult DiffusionAccelStrategy::apply_correction(
    torch::Tensor& video_rows,
    torch::Tensor& audio_rows) {
  CHECK(stage_ == Stage::SCHEDULER_DONE)
      << "apply_correction called out of order; expected SCHEDULER_DONE";
  AccelApplyResult result;
  if (!options_.enabled) {
    stage_ = Stage::CORRECTION_DONE;
    return result;
  }
  const Clock::time_point correction_start = Clock::now();
  auto apply_delta = [](ModalityTrack& track,
                        torch::Tensor& rows,
                        int64_t condition_rows,
                        bool& applied) {
    if (!track.has_pending_delta || !track.pending_delta.defined()) {
      return;
    }
    torch::Tensor suffix = slice_generated(rows, condition_rows);
    suffix.add_(track.pending_delta.to(suffix.device(), suffix.scalar_type()));
    applied = true;
  };
  apply_delta(
      video_track_, video_rows, video_condition_rows_, result.applied_video);
  apply_delta(
      audio_track_, audio_rows, audio_condition_rows_, result.applied_audio);
  if (result.applied_video || result.applied_audio) {
    ++correction_steps_;
  }
  clear_pending(video_track_);
  clear_pending(audio_track_);
  current_log_.corrected_video = result.applied_video;
  current_log_.corrected_audio = result.applied_audio;
  current_log_.correction_ms = elapsed_ms(correction_start, Clock::now());
  stage_ = Stage::CORRECTION_DONE;
  return result;
}

void DiffusionAccelStrategy::verify_step(int64_t step,
                                         int64_t video_scheduler_step_index,
                                         int64_t audio_scheduler_step_index) {
  CHECK(stage_ == Stage::CORRECTION_DONE)
      << "verify_step called out of order; expected CORRECTION_DONE";
  CHECK_EQ(step, active_step_);
  const int64_t expected_step = step + 1;
  CHECK_EQ(video_scheduler_step_index, expected_step)
      << "Video scheduler step mismatch at step " << step;
  CHECK_EQ(audio_scheduler_step_index, expected_step)
      << "Audio scheduler step mismatch at step " << step;
  if (options_.enabled) {
    CHECK_EQ(video_track_.trajectory_step, expected_step)
        << "Video trajectory step mismatch at step " << step;
    CHECK_EQ(audio_track_.trajectory_step, expected_step)
        << "Audio trajectory step mismatch at step " << step;
  }
  current_log_.cache_bytes = active_cache_bytes();
  if (options_.log_steps) {
    step_logs_.emplace_back(current_log_);
  }
  stage_ = Stage::IDLE;
  active_step_ = -1;
}

int64_t DiffusionAccelStrategy::active_cache_bytes() const {
  return tensor_bytes(gate_reference_video_) + tensor_bytes(spectral_weight_) +
         tensor_bytes(video_track_.previous_x) +
         tensor_bytes(video_track_.previous_v) +
         tensor_bytes(video_track_.latest_x) +
         tensor_bytes(video_track_.latest_v) +
         tensor_bytes(video_track_.pending_delta) +
         tensor_bytes(audio_track_.previous_x) +
         tensor_bytes(audio_track_.previous_v) +
         tensor_bytes(audio_track_.latest_x) +
         tensor_bytes(audio_track_.latest_v) +
         tensor_bytes(audio_track_.pending_delta);
}

void DiffusionAccelStrategy::refresh_cache_peak() {
  peak_cache_bytes_ = std::max(peak_cache_bytes_, active_cache_bytes());
}

AccelSummary DiffusionAccelStrategy::summary() const {
  AccelSummary result;
  result.total_steps = total_steps_;
  result.full_steps = full_steps_;
  result.reuse_steps = reuse_steps_;
  result.corrections = correction_steps_;
  result.peer_refresh = peer_refresh_steps_;
  result.peak_cache_bytes = peak_cache_bytes_;
  result.active_cache_bytes = active_cache_bytes();
  return result;
}

void DiffusionAccelStrategy::reset() {
  initialized_ = false;
  options_valid_ = true;
  request_id_.clear();
  options_ = DiffusionAccelOptions{};
  video_t_.clear();
  audio_t_.clear();
  num_steps_ = 0;
  video_condition_rows_ = 0;
  audio_condition_rows_ = 0;
  grid_ = DiffusionGridShape{};
  sp_group_ = nullptr;
  cfg_group_ = nullptr;
  tp_group_ = nullptr;
  sync_override_ = nullptr;

  stage_ = Stage::IDLE;
  active_step_ = -1;
  active_branch_ = AccelBranch::REFRESH;
  active_reason_ = AccelReason::NONE;
  active_spectral_score_ = 0.0;
  accumulated_score_ = 0.0;
  consecutive_reuse_ = 0;
  residual_ema_ = 0.0;
  has_residual_ema_ = false;
  gate_reference_video_ = torch::Tensor();
  spectral_weight_ = torch::Tensor();
  spectral_weight_ready_ = false;
  clear_track(video_track_);
  clear_track(audio_track_);
  total_steps_ = 0;
  full_steps_ = 0;
  reuse_steps_ = 0;
  correction_steps_ = 0;
  peer_refresh_steps_ = 0;
  peak_cache_bytes_ = 0;
  step_logs_.clear();
  current_log_ = AccelStepLog{};
}

}  // namespace xllm

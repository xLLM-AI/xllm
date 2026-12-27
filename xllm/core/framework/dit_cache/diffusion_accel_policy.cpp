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

#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

#include "core/framework/parallel_state/process_group.h"

namespace xllm {

namespace {

using SteadyClock = std::chrono::steady_clock;

double elapsed_ms(const SteadyClock::time_point& start,
                  const SteadyClock::time_point& end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

void add_unique_group(std::vector<ProcessGroup*>& groups, ProcessGroup* group) {
  if (group == nullptr || group->world_size() <= 1) {
    return;
  }
  if (std::find(groups.begin(), groups.end(), group) == groups.end()) {
    groups.emplace_back(group);
  }
}

void apply_suffix_delta(torch::Tensor& rows,
                        int64_t condition_rows,
                        const torch::Tensor& delta) {
  torch::Tensor suffix =
      condition_rows > 0 ? rows.slice(/*dim=*/1, condition_rows) : rows;
  suffix.add_(delta.to(suffix.device(), suffix.scalar_type()));
}

}  // namespace

const char* diffusion_branch_name(DiffusionBranch branch) {
  switch (branch) {
    case DiffusionBranch::REFRESH:
      return "refresh";
    case DiffusionBranch::REUSE:
      return "reuse";
  }
  return "unknown";
}

const char* diffusion_refresh_reason_name(DiffusionRefreshReason reason) {
  switch (reason) {
    case DiffusionRefreshReason::NONE:
      return "none";
    case DiffusionRefreshReason::DISABLED:
      return "disabled";
    case DiffusionRefreshReason::WARMUP_INITIAL:
      return "warmup_initial";
    case DiffusionRefreshReason::FORCE_LAST_STEP:
      return "force_last_step";
    case DiffusionRefreshReason::SPECTRAL_GATE:
      return "spectral_gate";
    case DiffusionRefreshReason::MAX_CONSECUTIVE_REUSE:
      return "max_consecutive_reuse";
    case DiffusionRefreshReason::CACHE_NOT_READY:
      return "cache_not_ready";
    case DiffusionRefreshReason::INVALID_CONFIG:
      return "invalid_config";
    case DiffusionRefreshReason::INVALID_STATE:
      return "invalid_state";
    case DiffusionRefreshReason::INVALID_TIMESTEP:
      return "invalid_timestep";
    case DiffusionRefreshReason::INVALID_ESTIMATE:
      return "invalid_estimate";
    case DiffusionRefreshReason::PEER_FALLBACK:
      return "peer_fallback";
  }
  return "unknown";
}

DiffusionAccelPolicy::~DiffusionAccelPolicy() { reset(); }

bool DiffusionAccelPolicy::is_valid_config(const DiffusionAccelConfig& config) {
  return std::isfinite(config.threshold) && config.threshold >= 0.0 &&
         std::isfinite(config.power) && config.power >= 0.0 &&
         std::isfinite(config.raic_gain) && config.raic_gain >= 0.0 &&
         std::isfinite(config.raic_gain_audio) &&
         config.max_consecutive_reuse >= 0 &&
         config.warmup_full_steps >= 1 && config.tail_full_steps >= 0 &&
         std::isfinite(config.sgve_beta_video) &&
         config.sgve_beta_video >= 0.0 &&
         std::isfinite(config.sgve_beta_audio) &&
         config.sgve_beta_audio >= 0.0 &&
         std::isfinite(config.audio_gate_weight) &&
         config.audio_gate_weight >= 0.0 &&
         std::isfinite(config.alpha_max) && config.alpha_max > 0.0 &&
         std::isfinite(config.min_secant_norm_sq) &&
         config.min_secant_norm_sq > 0.0 && std::isfinite(config.eps) &&
         config.eps > 0.0;
}

bool DiffusionAccelPolicy::is_valid_schedule(
    const std::vector<double>& schedule) {
  if (schedule.size() < 2) {
    return false;
  }
  for (size_t i = 0; i < schedule.size(); ++i) {
    if (!std::isfinite(schedule[i])) {
      return false;
    }
    if (i > 0 && schedule[i] <= schedule[i - 1]) {
      return false;
    }
  }
  return true;
}

bool DiffusionAccelPolicy::is_tensor_finite(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.numel() == 0) {
    return false;
  }
  return torch::isfinite(tensor).all().item<bool>();
}

torch::Tensor DiffusionAccelPolicy::slice_suffix(const torch::Tensor& rows,
                                                 int64_t condition_rows) {
  CHECK_EQ(rows.dim(), 3) << "Diffusion rows must have shape [B, S, D]";
  CHECK_GE(condition_rows, 0);
  CHECK_LT(condition_rows, rows.size(1))
      << "condition_rows must leave at least one generated row";
  return condition_rows > 0 ? rows.slice(/*dim=*/1, condition_rows) : rows;
}

void DiffusionAccelPolicy::clear_modality_temp(ModalityHistory& history) {
  history.pending_correction = torch::Tensor();
  history.has_pending_alpha = false;
  history.pending_alpha = 0.0;
  history.has_pending_extrap = false;
  history.pending_extrap = torch::Tensor();
}

void DiffusionAccelPolicy::clear_modality(ModalityHistory& history) {
  history.has_prev = false;
  history.has_curr = false;
  history.prev_t = 0.0;
  history.curr_t = 0.0;
  history.prev_x = torch::Tensor();
  history.prev_v = torch::Tensor();
  history.curr_x = torch::Tensor();
  history.curr_v = torch::Tensor();
  history.trajectory_step = 0;
  history.reuse_count_since_refresh = 0;
  history.last_anchor_t = 0.0;
  history.weighted_dt_sum = 0.0;
  clear_modality_temp(history);
}

int64_t DiffusionAccelPolicy::tensor_bytes(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return 0;
  }
  return static_cast<int64_t>(tensor.nbytes());
}

void DiffusionAccelPolicy::initialize(std::string request_id,
                                      const DiffusionAccelConfig& config,
                                      const std::vector<double>& t_video,
                                      const std::vector<double>& t_audio,
                                      int64_t condition_rows_video,
                                      int64_t condition_rows_audio,
                                      const DiffusionGridShape& target_spatial_grid,
                                      ProcessGroup* sp_group,
                                      ProcessGroup* cfg_group,
                                      ProcessGroup* tp_group,
                                      DiffusionDecisionSyncFn custom_sync_fn) {
  reset();
  request_id_ = std::move(request_id);
  config_ = config;
  t_video_ = t_video;
  t_audio_ = t_audio;
  condition_rows_video_ = condition_rows_video;
  condition_rows_audio_ = condition_rows_audio;
  target_spatial_grid_ = target_spatial_grid;
  sp_group_ = sp_group;
  cfg_group_ = cfg_group;
  tp_group_ = tp_group;
  custom_sync_fn_ = std::move(custom_sync_fn);

  CHECK_EQ(t_video_.size(), t_audio_.size())
      << "Video and audio solver grids must have identical length";
  CHECK_GE(t_video_.size(), static_cast<size_t>(2))
      << "Solver grid must contain at least num_steps + 1 >= 2 entries";
  CHECK_GE(condition_rows_video_, 0);
  CHECK_GE(condition_rows_audio_, 0);
  num_steps_ = static_cast<int64_t>(t_video_.size()) - 1;
  initialized_ = true;

  if (!config_.enabled) {
    // Strictly allocate no cache tensors or logs when acceleration is disabled.
    config_valid_ = true;
    return;
  }

  const bool grid_valid = target_spatial_grid_.t > 0 &&
                          target_spatial_grid_.h > 0 &&
                          target_spatial_grid_.w > 0;
  config_valid_ = is_valid_config(config_) && is_valid_schedule(t_video_) &&
                  is_valid_schedule(t_audio_) && grid_valid;
  if (!config_valid_) {
    LOG(WARNING) << "DiffusionAccelPolicy request_id=" << request_id_
                 << " received invalid config/schedule/grid; falling back to "
                    "full refresh.";
  }
  if (config_.log_steps) {
    step_logs_.reserve(static_cast<size_t>(num_steps_));
  }
}

void DiffusionAccelPolicy::ensure_freq_grid(const torch::Device& device) {
  if (freq_grid_ready_) {
    return;
  }
  const int64_t gt = target_spatial_grid_.t;
  const int64_t gh = target_spatial_grid_.h;
  const int64_t gw = target_spatial_grid_.w;
  const torch::TensorOptions fp32_options =
      torch::TensorOptions().dtype(torch::kFloat32).device(device);
  torch::Tensor ft = torch::fft::fftfreq(gt, /*d=*/1.0, fp32_options)
                         .view({gt, 1, 1});
  torch::Tensor fh = torch::fft::fftfreq(gh, /*d=*/1.0, fp32_options)
                         .view({1, gh, 1});
  torch::Tensor fw = torch::fft::rfftfreq(gw, /*d=*/1.0, fp32_options)
                         .view({1, 1, gw / 2 + 1});
  torch::Tensor radius_sq = ft.square() + fh.square() + fw.square();
  torch::Tensor radius = torch::sqrt(torch::clamp_min(radius_sq, 0.0));
  freq_radius_pow_ = torch::pow(radius, config_.power).unsqueeze(-1).contiguous();
  freq_grid_ready_ = true;
  update_peak_cache_bytes();
}

bool DiffusionAccelPolicy::compute_spectral_rel_l1(
    const torch::Tensor& curr_suffix,
    const torch::Tensor& audio_suffix,
    double t_value,
    double& out_rel_l1) {
  out_rel_l1 = 0.0;
  if (!gate_prev_video_.defined()) {
    return false;
  }
  if (curr_suffix.sizes() != gate_prev_video_.sizes()) {
    return false;
  }
  const int64_t gt = target_spatial_grid_.t;
  const int64_t gh = target_spatial_grid_.h;
  const int64_t gw = target_spatial_grid_.w;
  const int64_t expected_rows = gt * gh * gw;
  if (curr_suffix.size(0) != 1 || curr_suffix.size(1) != expected_rows) {
    return false;
  }
  const double a_k = t_value;
  const double b_k = 1.0 - t_value;
  if (!std::isfinite(a_k) || !std::isfinite(b_k) || a_k <= config_.eps ||
      b_k < 0.0) {
    return false;
  }

  ensure_freq_grid(curr_suffix.device());
  const double a_sq = a_k * a_k;
  const double b_sq = b_k * b_k;
  // Simplified Wiener / SEA filter: G_k(f) = a_k / (a_k^2 + b_k^2 * |f|^beta),
  // avoiding any 1 / |f|^beta singularity at DC (f = 0).
  torch::Tensor filter = a_k / (a_sq + b_sq * freq_radius_pow_);
  torch::Tensor filter_mean = filter.mean() + config_.eps;
  torch::Tensor filter_norm = filter / filter_mean;

  const int64_t channels = curr_suffix.size(2);
  torch::Tensor curr_grid =
      curr_suffix.to(torch::kFloat32).view({gt, gh, gw, channels});
  torch::Tensor prev_grid =
      gate_prev_video_.to(torch::kFloat32).view({gt, gh, gw, channels});

  double rel_l1 = 0.0;
  if (config_.use_3d_fft) {
    const std::vector<int64_t> fft_size = {gt, gh, gw};
    const std::vector<int64_t> fft_dims = {0, 1, 2};
    const std::optional<torch::IntArrayRef> s_opt = torch::IntArrayRef(fft_size);
    const std::optional<torch::IntArrayRef> d_opt = torch::IntArrayRef(fft_dims);
    torch::Tensor prev_filt = torch::fft::irfftn(
        torch::fft::rfftn(prev_grid, s_opt, d_opt) * filter_norm, s_opt, d_opt);
    torch::Tensor diff_filt = torch::fft::irfftn(
        torch::fft::rfftn(curr_grid - prev_grid, s_opt, d_opt) * filter_norm,
        s_opt,
        d_opt);
    const double num = diff_filt.abs().sum().item<double>();
    const double denom = prev_filt.abs().sum().item<double>() + config_.eps;
    rel_l1 = num / denom;
  } else {
    // Fallback spatial energy probe if 3D FFT is unavailable on target backend.
    const double num = (curr_grid - prev_grid).abs().sum().item<double>();
    const double denom = prev_grid.abs().sum().item<double>() + config_.eps;
    rel_l1 = num / denom;
  }
  if (!std::isfinite(rel_l1) || rel_l1 < 0.0) {
    return false;
  }
  if (config_.audio_gate_weight > 0.0 && gate_prev_audio_.defined()) {
    if (audio_suffix.sizes() != gate_prev_audio_.sizes()) {
      return false;
    }
    torch::Tensor curr_audio_f32 = audio_suffix.to(torch::kFloat32);
    torch::Tensor prev_audio_f32 = gate_prev_audio_.to(torch::kFloat32);
    const double num_a =
        (curr_audio_f32 - prev_audio_f32).abs().sum().item<double>();
    const double denom_a = prev_audio_f32.abs().sum().item<double>() + config_.eps;
    const double rel_l1_a = num_a / denom_a;
    if (!std::isfinite(rel_l1_a) || rel_l1_a < 0.0) {
      return false;
    }
    rel_l1 += config_.audio_gate_weight * rel_l1_a;
  }
  out_rel_l1 = rel_l1;
  return true;
}

bool DiffusionAccelPolicy::compute_sgve_alpha(
    const ModalityHistory& history,
    const torch::Tensor& curr_suffix,
    double curr_t,
    double& out_alpha,
    DiffusionRefreshReason& out_reason) const {
  out_alpha = 0.0;
  out_reason = DiffusionRefreshReason::NONE;
  if (!history.has_prev || !history.has_curr) {
    out_reason = DiffusionRefreshReason::CACHE_NOT_READY;
    return false;
  }
  const double dt_secant = history.curr_t - history.prev_t;
  const double dt_curr = curr_t - history.curr_t;
  if (!std::isfinite(dt_secant) || !std::isfinite(dt_curr) ||
      dt_secant <= config_.eps || dt_curr < 0.0) {
    out_reason = DiffusionRefreshReason::INVALID_TIMESTEP;
    return false;
  }
  if (curr_suffix.sizes() != history.curr_x.sizes() ||
      history.curr_x.sizes() != history.prev_x.sizes() ||
      history.curr_v.sizes() != history.prev_v.sizes()) {
    out_reason = DiffusionRefreshReason::INVALID_STATE;
    return false;
  }
  torch::Tensor dx_secant = history.curr_x - history.prev_x;
  torch::Tensor dx_curr = curr_suffix.to(torch::kFloat32) - history.curr_x;
  const double norm_sq = dx_secant.square().sum().item<double>();
  if (!std::isfinite(norm_sq) || norm_sq <= config_.min_secant_norm_sq) {
    out_reason = DiffusionRefreshReason::INVALID_ESTIMATE;
    return false;
  }
  const double dot_val = (dx_curr * dx_secant).sum().item<double>();
  const double alpha = dot_val / norm_sq;
  if (!std::isfinite(alpha)) {
    out_reason = DiffusionRefreshReason::INVALID_ESTIMATE;
    return false;
  }
  const double time_ratio = dt_curr / dt_secant;
  const double max_allowed =
      config_.alpha_max * std::max(1.0, std::abs(time_ratio));
  if (std::abs(alpha) > max_allowed) {
    out_reason = DiffusionRefreshReason::INVALID_ESTIMATE;
    return false;
  }
  out_alpha = alpha;
  return true;
}

bool DiffusionAccelPolicy::compute_sgve_velocity(
    const ModalityHistory& history,
    const torch::Tensor& curr_suffix,
    double curr_t,
    double alpha,
    double beta,
    torch::ScalarType target_dtype,
    const torch::Device& target_device,
    torch::Tensor& out_velocity) const {
  if (config_.use_denoised_x0_extrap) {
    const double sigma_curr = 1.0 - curr_t;
    const double sigma_prev_a = 1.0 - history.prev_t;
    const double sigma_curr_a = 1.0 - history.curr_t;
    if (!std::isfinite(sigma_curr) || !std::isfinite(sigma_prev_a) ||
        !std::isfinite(sigma_curr_a) || sigma_curr <= config_.eps) {
      return false;
    }
    torch::Tensor x1_curr = history.curr_x + sigma_curr_a * history.curr_v;
    torch::Tensor x1_est = x1_curr;
    if (beta != 0.0) {
      torch::Tensor x1_prev = history.prev_x + sigma_prev_a * history.prev_v;
      x1_est = x1_curr + (beta * alpha) * (x1_curr - x1_prev);
    }
    torch::Tensor est =
        (x1_est - curr_suffix.to(torch::kFloat32)) / sigma_curr;
    if (!is_tensor_finite(est)) {
      return false;
    }
    out_velocity = est.to(target_device, target_dtype);
    return true;
  }
  torch::Tensor est = history.curr_v;
  if (beta != 0.0) {
    torch::Tensor dv = history.curr_v - history.prev_v;
    est = history.curr_v + (beta * alpha) * dv;
  }
  if (!is_tensor_finite(est)) {
    return false;
  }
  out_velocity = est.to(target_device, target_dtype);
  return true;
}

std::array<int32_t, 2> DiffusionAccelPolicy::sync_decision(
    int32_t local_force_refresh,
    int32_t local_want_refresh,
    const torch::Device& fallback_device) {
  if (custom_sync_fn_) {
    return custom_sync_fn_(local_force_refresh, local_want_refresh);
  }
  std::vector<ProcessGroup*> groups;
  groups.reserve(3);
  add_unique_group(groups, sp_group_);
  add_unique_group(groups, cfg_group_);
  add_unique_group(groups, tp_group_);
  if (groups.empty()) {
    return {local_force_refresh > 0 ? 1 : 0, local_want_refresh > 0 ? 1 : 0};
  }
  int32_t force_flag = local_force_refresh > 0 ? 1 : 0;
  int32_t want_flag = local_want_refresh > 0 ? 1 : 0;
  for (ProcessGroup* group : groups) {
    const torch::Device group_device =
        group->device().type() == torch::kCPU ? fallback_device
                                              : group->device();
    torch::Tensor flags = torch::tensor(
        {force_flag, want_flag},
        torch::TensorOptions().dtype(torch::kInt32).device(group_device));
    group->allreduce(flags);
    torch::Tensor cpu_flags = flags.to(torch::kCPU);
    force_flag = cpu_flags[0].item<int32_t>() > 0 ? 1 : 0;
    want_flag = cpu_flags[1].item<int32_t>() > 0 ? 1 : 0;
  }
  return {force_flag, want_flag};
}

DiffusionBeforeStepResult DiffusionAccelPolicy::before_step(
    int64_t step,
    const torch::Tensor& video_rows,
    const torch::Tensor& audio_rows,
    const DiffusionDitForwardFn& dit_forward_fn) {
  CHECK(initialized_) << "DiffusionAccelPolicy::initialize must be called first";
  CHECK(phase_ == DiffusionStepPhase::IDLE)
      << "before_step called out of order; expected IDLE phase";
  CHECK_GE(step, 0);
  CHECK_LT(step, num_steps_);
  CHECK(static_cast<bool>(dit_forward_fn)) << "dit_forward_fn must be callable";

  active_step_ = step;
  active_gate_score_ = 0.0;
  clear_modality_temp(video_history_);
  clear_modality_temp(audio_history_);
  current_log_ = DiffusionStepLogEntry{};
  current_log_.step = step;
  current_log_.video_t = t_video_[static_cast<size_t>(step)];
  current_log_.audio_t = t_audio_[static_cast<size_t>(step)];

  DiffusionBeforeStepResult result;
  if (!config_.enabled) {
    active_branch_ = DiffusionBranch::REFRESH;
    active_reason_ = DiffusionRefreshReason::DISABLED;
    const SteadyClock::time_point fwd_start = SteadyClock::now();
    DiffusionVelocityPair pred = dit_forward_fn();
    result.forward_ms = elapsed_ms(fwd_start, SteadyClock::now());
    result.branch = DiffusionBranch::REFRESH;
    result.reason = DiffusionRefreshReason::DISABLED;
    result.video_velocity = std::move(pred.video);
    result.audio_velocity = std::move(pred.audio);
    current_log_.branch = result.branch;
    current_log_.reason = result.reason;
    current_log_.forward_ms = result.forward_ms;
    phase_ = DiffusionStepPhase::BEFORE_DONE;
    return result;
  }

  torch::Tensor video_suffix = slice_suffix(video_rows, condition_rows_video_);
  torch::Tensor audio_suffix = slice_suffix(audio_rows, condition_rows_audio_);

  int32_t local_force_refresh = 0;
  int32_t local_want_refresh = 0;
  DiffusionRefreshReason local_reason = DiffusionRefreshReason::NONE;

  const SteadyClock::time_point gate_start = SteadyClock::now();
  const double dt_v = t_video_[static_cast<size_t>(step + 1)] -
                      t_video_[static_cast<size_t>(step)];
  const double dt_a = t_audio_[static_cast<size_t>(step + 1)] -
                      t_audio_[static_cast<size_t>(step)];

  if (!config_valid_) {
    local_force_refresh = 1;
    local_reason = DiffusionRefreshReason::INVALID_CONFIG;
  } else if (step < config_.warmup_full_steps) {
    local_force_refresh = 1;
    local_reason = DiffusionRefreshReason::WARMUP_INITIAL;
  } else if (config_.force_last_step_refresh &&
             step >= num_steps_ - std::max<int64_t>(1, config_.tail_full_steps)) {
    local_force_refresh = 1;
    local_reason = DiffusionRefreshReason::FORCE_LAST_STEP;
  } else if (!std::isfinite(dt_v) || !std::isfinite(dt_a) || dt_v <= 0.0 ||
             dt_a <= 0.0) {
    local_force_refresh = 1;
    local_reason = DiffusionRefreshReason::INVALID_TIMESTEP;
  } else if (!is_tensor_finite(video_suffix) ||
             !is_tensor_finite(audio_suffix)) {
    local_force_refresh = 1;
    local_reason = DiffusionRefreshReason::INVALID_STATE;
  } else if (!video_history_.has_prev || !video_history_.has_curr ||
             !audio_history_.has_prev || !audio_history_.has_curr) {
    local_force_refresh = 1;
    local_reason = DiffusionRefreshReason::CACHE_NOT_READY;
  } else if (config_.max_consecutive_reuse > 0 &&
             reuse_count_since_refresh_ >= config_.max_consecutive_reuse) {
    local_want_refresh = 1;
    local_reason = DiffusionRefreshReason::MAX_CONSECUTIVE_REUSE;
  } else {
    double rel_l1 = 0.0;
    const bool gate_ok = compute_spectral_rel_l1(
        video_suffix, audio_suffix, t_video_[static_cast<size_t>(step)], rel_l1);
    if (!gate_ok) {
      local_force_refresh = 1;
      local_reason = DiffusionRefreshReason::INVALID_STATE;
    } else {
      active_gate_score_ = rel_l1;
      if (accumulated_gate_score_ + rel_l1 >= config_.threshold) {
        local_want_refresh = 1;
        local_reason = DiffusionRefreshReason::SPECTRAL_GATE;
      } else {
        // Pre-validate SGVE on both modalities before any DiT skip decision so
        // numerical failures trigger a synchronized full refresh across ranks.
        double alpha_v = 0.0;
        double alpha_a = 0.0;
        DiffusionRefreshReason sgve_reason = DiffusionRefreshReason::NONE;
        const bool ok_v =
            compute_sgve_alpha(video_history_,
                               video_suffix,
                               t_video_[static_cast<size_t>(step)],
                               alpha_v,
                               sgve_reason);
        const bool ok_a =
            ok_v && compute_sgve_alpha(audio_history_,
                                       audio_suffix,
                                       t_audio_[static_cast<size_t>(step)],
                                       alpha_a,
                                       sgve_reason);
        if (!ok_v || !ok_a) {
          local_force_refresh = 1;
          local_reason = sgve_reason;
        } else {
          torch::Tensor est_v;
          torch::Tensor est_a;
          const bool vel_ok_v =
              compute_sgve_velocity(video_history_,
                                    video_suffix,
                                    t_video_[static_cast<size_t>(step)],
                                    alpha_v,
                                    config_.sgve_beta_video,
                                    torch::kFloat32,
                                    video_suffix.device(),
                                    est_v);
          const bool vel_ok_a =
              vel_ok_v &&
              compute_sgve_velocity(audio_history_,
                                    audio_suffix,
                                    t_audio_[static_cast<size_t>(step)],
                                    alpha_a,
                                    config_.sgve_beta_audio,
                                    torch::kFloat32,
                                    audio_suffix.device(),
                                    est_a);
          if (!vel_ok_v || !vel_ok_a) {
            local_force_refresh = 1;
            local_reason = DiffusionRefreshReason::INVALID_ESTIMATE;
          } else {
            video_history_.has_pending_alpha = true;
            video_history_.pending_alpha = alpha_v;
            video_history_.pending_extrap = std::move(est_v);
            video_history_.has_pending_extrap = true;
            audio_history_.has_pending_alpha = true;
            audio_history_.pending_alpha = alpha_a;
            audio_history_.pending_extrap = std::move(est_a);
            audio_history_.has_pending_extrap = true;
          }
        }
      }
    }
  }
  result.gate_ms = elapsed_ms(gate_start, SteadyClock::now());

  const SteadyClock::time_point sync_start = SteadyClock::now();
  const std::array<int32_t, 2> consensus =
      sync_decision(local_force_refresh, local_want_refresh, video_rows.device());
  result.sync_ms = elapsed_ms(sync_start, SteadyClock::now());

  const bool global_force_refresh = consensus[0] != 0;
  const bool global_want_refresh = consensus[1] != 0;
  if (global_force_refresh || global_want_refresh) {
    active_branch_ = DiffusionBranch::REFRESH;
    if (local_force_refresh || local_want_refresh) {
      active_reason_ = local_reason;
    } else {
      active_reason_ = DiffusionRefreshReason::PEER_FALLBACK;
      ++peer_fallback_count_;
    }
    clear_modality_temp(video_history_);
    clear_modality_temp(audio_history_);
    const SteadyClock::time_point fwd_start = SteadyClock::now();
    DiffusionVelocityPair pred = dit_forward_fn();
    result.forward_ms = elapsed_ms(fwd_start, SteadyClock::now());
    result.video_velocity = std::move(pred.video);
    result.audio_velocity = std::move(pred.audio);
  } else {
    active_branch_ = DiffusionBranch::REUSE;
    active_reason_ = DiffusionRefreshReason::NONE;
    accumulated_gate_score_ += active_gate_score_;
  }

  result.branch = active_branch_;
  result.reason = active_reason_;
  result.gate_score = active_gate_score_;
  result.accumulated_gate_score = accumulated_gate_score_;
  total_gate_ms_ += result.gate_ms;
  total_sync_ms_ += result.sync_ms;
  total_forward_ms_ += result.forward_ms;
  current_log_.branch = result.branch;
  current_log_.reason = result.reason;
  current_log_.gate_score = result.gate_score;
  current_log_.accumulated_gate_score = result.accumulated_gate_score;
  current_log_.gate_ms = result.gate_ms;
  current_log_.sync_ms = result.sync_ms;
  current_log_.forward_ms = result.forward_ms;
  phase_ = DiffusionStepPhase::BEFORE_DONE;
  update_peak_cache_bytes();
  return result;
}

DiffusionAfterStepResult DiffusionAccelPolicy::after_step(
    int64_t step,
    const torch::Tensor& video_rows,
    const torch::Tensor& audio_rows,
    const torch::Tensor& v_video_true,
    const torch::Tensor& v_audio_true) {
  CHECK(phase_ == DiffusionStepPhase::BEFORE_DONE)
      << "after_step called out of order; expected BEFORE_DONE phase";
  CHECK_EQ(step, active_step_);

  DiffusionAfterStepResult result;
  if (!config_.enabled) {
    result.video_velocity = v_video_true;
    result.audio_velocity = v_audio_true;
    phase_ = DiffusionStepPhase::AFTER_DONE;
    return result;
  }

  const SteadyClock::time_point est_start = SteadyClock::now();
  torch::Tensor video_suffix = slice_suffix(video_rows, condition_rows_video_);
  torch::Tensor audio_suffix = slice_suffix(audio_rows, condition_rows_audio_);
  const double t_v = t_video_[static_cast<size_t>(step)];
  const double t_a = t_audio_[static_cast<size_t>(step)];
  const double dt_v = t_video_[static_cast<size_t>(step + 1)] - t_v;
  const double dt_a = t_audio_[static_cast<size_t>(step + 1)] - t_a;

  if (active_branch_ == DiffusionBranch::REFRESH) {
    CHECK(v_video_true.defined() && v_audio_true.defined())
        << "REFRESH branch requires defined true DiT velocities";
    torch::Tensor vv_suffix =
        slice_suffix(v_video_true, condition_rows_video_).to(torch::kFloat32);
    torch::Tensor va_suffix =
        slice_suffix(v_audio_true, condition_rows_audio_).to(torch::kFloat32);
    const bool true_finite =
        is_tensor_finite(vv_suffix) && is_tensor_finite(va_suffix);
    CHECK(true_finite) << "True DiT velocities must be finite";

    // Compute RAIC correction BEFORE updating anchor history with the new
    // refresh point so v_extrap is evaluated strictly from the prior two true
    // anchors.
    auto prepare_raic = [this](ModalityHistory& history,
                               const torch::Tensor& curr_x_suffix,
                               const torch::Tensor& v_true_suffix,
                               double curr_t,
                               double sgve_beta,
                               double raic_gain,
                               bool& has_corr,
                               double& out_alpha) {
      has_corr = false;
      out_alpha = 0.0;
      history.pending_correction = torch::Tensor();
      if (raic_gain == 0.0 || history.reuse_count_since_refresh <= 0 ||
          !history.has_prev || !history.has_curr) {
        return;
      }
      const double dt_span = curr_t - history.last_anchor_t;
      if (!std::isfinite(dt_span) || dt_span <= config_.eps ||
          history.weighted_dt_sum <= 0.0) {
        return;
      }
      double alpha = 0.0;
      DiffusionRefreshReason unused_reason = DiffusionRefreshReason::NONE;
      if (!compute_sgve_alpha(
              history, curr_x_suffix, curr_t, alpha, unused_reason)) {
        return;
      }
      torch::Tensor v_extrap;
      if (!compute_sgve_velocity(history,
                                 curr_x_suffix,
                                 curr_t,
                                 alpha,
                                 sgve_beta,
                                 torch::kFloat32,
                                 curr_x_suffix.device(),
                                 v_extrap)) {
        return;
      }
      const double integral_weight = history.weighted_dt_sum / dt_span;
      // Drift is x_cached - x_true ~= integral_weight * (v_extrap - v_true).
      // Applying delta = -raic_gain * drift pulls x_{b+1} back to the anchor.
      torch::Tensor corr =
          (-raic_gain * integral_weight) * (v_extrap - v_true_suffix);
      if (is_tensor_finite(corr)) {
        history.pending_correction = corr.detach().contiguous();
        has_corr = true;
        out_alpha = alpha;
      }
    };

    const double effective_raic_gain_audio = config_.raic_gain_audio >= 0.0
                                                 ? config_.raic_gain_audio
                                                 : config_.raic_gain;
    prepare_raic(video_history_,
                 video_suffix,
                 vv_suffix,
                 t_v,
                 config_.sgve_beta_video,
                 config_.raic_gain,
                 result.has_video_correction,
                 result.video_alpha);
    prepare_raic(audio_history_,
                 audio_suffix,
                 va_suffix,
                 t_a,
                 config_.sgve_beta_audio,
                 effective_raic_gain_audio,
                 result.has_audio_correction,
                 result.audio_alpha);

    // Push true anchor into history and reset reuse interval accumulators.
    auto commit_anchor = [](ModalityHistory& history,
                            const torch::Tensor& curr_x_suffix,
                            const torch::Tensor& v_true_suffix,
                            double curr_t) {
      if (history.has_curr) {
        history.prev_x = std::move(history.curr_x);
        history.prev_v = std::move(history.curr_v);
        history.prev_t = history.curr_t;
        history.has_prev = true;
      }
      history.curr_x = curr_x_suffix.detach().to(torch::kFloat32).contiguous().clone();
      history.curr_v = v_true_suffix.detach().to(torch::kFloat32).contiguous().clone();
      history.curr_t = curr_t;
      history.has_curr = true;
      history.last_anchor_t = curr_t;
      history.weighted_dt_sum = 0.0;
      history.reuse_count_since_refresh = 0;
    };

    commit_anchor(video_history_, video_suffix, vv_suffix, t_v);
    commit_anchor(audio_history_, audio_suffix, va_suffix, t_a);

    accumulated_gate_score_ = 0.0;
    reuse_count_since_refresh_ = 0;
    ++full_dit_steps_;
    result.video_velocity = v_video_true;
    result.audio_velocity = v_audio_true;
  } else {
    CHECK(video_history_.has_pending_extrap &&
          audio_history_.has_pending_extrap)
        << "REUSE branch missing precomputed SGVE velocities";
    result.video_alpha = video_history_.pending_alpha;
    result.audio_alpha = audio_history_.pending_alpha;
    result.video_velocity = video_history_.pending_extrap.to(
        video_suffix.device(), video_suffix.scalar_type());
    result.audio_velocity = audio_history_.pending_extrap.to(
        audio_suffix.device(), audio_suffix.scalar_type());
    // Accumulate exact numerator for RAIC integral weight: sum dt_j * (t_j - t_a).
    video_history_.weighted_dt_sum +=
        dt_v * (t_v - video_history_.last_anchor_t);
    audio_history_.weighted_dt_sum +=
        dt_a * (t_a - audio_history_.last_anchor_t);
    ++video_history_.reuse_count_since_refresh;
    ++audio_history_.reuse_count_since_refresh;
    ++reuse_count_since_refresh_;
    ++reuse_steps_;
    video_history_.pending_extrap = torch::Tensor();
    video_history_.has_pending_extrap = false;
    video_history_.has_pending_alpha = false;
    audio_history_.pending_extrap = torch::Tensor();
    audio_history_.has_pending_extrap = false;
    audio_history_.has_pending_alpha = false;
  }

  // Update the spectral gate previous latent snapshot for the next step.
  gate_prev_video_ =
      video_suffix.detach().to(torch::kFloat32).contiguous().clone();
  if (config_.audio_gate_weight > 0.0) {
    gate_prev_audio_ =
        audio_suffix.detach().to(torch::kFloat32).contiguous().clone();
  }
  ++video_history_.trajectory_step;
  ++audio_history_.trajectory_step;
  ++total_steps_;

  result.estimate_ms = elapsed_ms(est_start, SteadyClock::now());
  total_estimate_ms_ += result.estimate_ms;
  current_log_.video_alpha = result.video_alpha;
  current_log_.audio_alpha = result.audio_alpha;
  current_log_.estimate_ms = result.estimate_ms;
  phase_ = DiffusionStepPhase::AFTER_DONE;
  update_peak_cache_bytes();
  return result;
}

void DiffusionAccelPolicy::scheduler_step(
    torch::Tensor& video_rows,
    torch::Tensor& audio_rows,
    const torch::Tensor& v_video,
    const torch::Tensor& v_audio,
    const torch::Tensor& video_timestep,
    const torch::Tensor& audio_timestep,
    const DiffusionSchedulerStepFn& video_scheduler_fn,
    const DiffusionSchedulerStepFn& audio_scheduler_fn) {
  CHECK(phase_ == DiffusionStepPhase::AFTER_DONE)
      << "scheduler_step called out of order; expected AFTER_DONE phase";
  CHECK(static_cast<bool>(video_scheduler_fn) &&
        static_cast<bool>(audio_scheduler_fn));

  const SteadyClock::time_point sched_start = SteadyClock::now();
  // On REUSE, v_video/v_audio are already suffix-sized; on REFRESH they may be
  // full [B, cond + gen, D] predictions, so slice only when needed.
  torch::Tensor video_suffix = slice_suffix(video_rows, condition_rows_video_);
  torch::Tensor audio_suffix = slice_suffix(audio_rows, condition_rows_audio_);
  torch::Tensor vv_gen =
      v_video.size(1) == video_suffix.size(1)
          ? v_video
          : slice_suffix(v_video, condition_rows_video_);
  torch::Tensor va_gen =
      v_audio.size(1) == audio_suffix.size(1)
          ? v_audio
          : slice_suffix(v_audio, condition_rows_audio_);

  torch::Tensor next_video =
      video_scheduler_fn(vv_gen, video_timestep, video_suffix);
  torch::Tensor next_audio =
      audio_scheduler_fn(va_gen, audio_timestep, audio_suffix);

  if (condition_rows_video_ > 0) {
    video_suffix.copy_(next_video);
  } else {
    video_rows = std::move(next_video);
  }
  if (condition_rows_audio_ > 0) {
    audio_suffix.copy_(next_audio);
  } else {
    audio_rows = std::move(next_audio);
  }

  const double sched_ms = elapsed_ms(sched_start, SteadyClock::now());
  total_scheduler_ms_ += sched_ms;
  current_log_.scheduler_ms = sched_ms;
  phase_ = DiffusionStepPhase::SCHEDULER_DONE;
}

DiffusionApplyCorrectionResult DiffusionAccelPolicy::apply_correction(
    torch::Tensor& video_rows,
    torch::Tensor& audio_rows) {
  CHECK(phase_ == DiffusionStepPhase::SCHEDULER_DONE)
      << "apply_correction called out of order; expected SCHEDULER_DONE phase";

  DiffusionApplyCorrectionResult result;
  if (!config_.enabled) {
    phase_ = DiffusionStepPhase::CORRECTION_DONE;
    return result;
  }

  const SteadyClock::time_point corr_start = SteadyClock::now();
  if (video_history_.pending_correction.defined()) {
    apply_suffix_delta(
        video_rows, condition_rows_video_, video_history_.pending_correction);
    video_history_.pending_correction = torch::Tensor();
    result.applied_video = true;
  }
  if (audio_history_.pending_correction.defined()) {
    apply_suffix_delta(
        audio_rows, condition_rows_audio_, audio_history_.pending_correction);
    audio_history_.pending_correction = torch::Tensor();
    result.applied_audio = true;
  }
  if (result.applied_video || result.applied_audio) {
    ++correction_count_;
  }
  result.correction_ms = elapsed_ms(corr_start, SteadyClock::now());
  total_correction_ms_ += result.correction_ms;
  current_log_.correction_applied_video = result.applied_video;
  current_log_.correction_applied_audio = result.applied_audio;
  current_log_.correction_ms = result.correction_ms;
  phase_ = DiffusionStepPhase::CORRECTION_DONE;
  return result;
}

void DiffusionAccelPolicy::verify_step(
    int64_t step,
    int64_t video_scheduler_step_index,
    int64_t audio_scheduler_step_index) {
  CHECK(phase_ == DiffusionStepPhase::CORRECTION_DONE)
      << "verify_step called out of order; expected CORRECTION_DONE phase";
  CHECK_EQ(step, active_step_);
  const int64_t expected_step = step + 1;
  CHECK_EQ(video_scheduler_step_index, expected_step)
      << "Video scheduler step mismatch at step=" << step;
  CHECK_EQ(audio_scheduler_step_index, expected_step)
      << "Audio scheduler step mismatch at step=" << step;
  if (config_.enabled) {
    CHECK_EQ(video_history_.trajectory_step, expected_step)
        << "Video policy trajectory step mismatch at step=" << step;
    CHECK_EQ(audio_history_.trajectory_step, expected_step)
        << "Audio policy trajectory step mismatch at step=" << step;
  }
  current_log_.active_cache_bytes = active_cache_bytes();
  if (config_.log_steps) {
    step_logs_.emplace_back(current_log_);
  }
  phase_ = DiffusionStepPhase::IDLE;
  active_step_ = -1;
}

void DiffusionAccelPolicy::reset() {
  initialized_ = false;
  config_valid_ = true;
  request_id_.clear();
  config_ = DiffusionAccelConfig{};
  t_video_.clear();
  t_audio_.clear();
  num_steps_ = 0;
  condition_rows_video_ = 0;
  condition_rows_audio_ = 0;
  target_spatial_grid_ = DiffusionGridShape{};
  sp_group_ = nullptr;
  cfg_group_ = nullptr;
  tp_group_ = nullptr;
  custom_sync_fn_ = nullptr;
  phase_ = DiffusionStepPhase::IDLE;
  active_step_ = -1;
  active_branch_ = DiffusionBranch::REFRESH;
  active_reason_ = DiffusionRefreshReason::NONE;
  active_gate_score_ = 0.0;
  accumulated_gate_score_ = 0.0;
  reuse_count_since_refresh_ = 0;
  gate_prev_video_ = torch::Tensor();
  gate_prev_audio_ = torch::Tensor();
  freq_radius_pow_ = torch::Tensor();
  freq_grid_ready_ = false;
  clear_modality(video_history_);
  clear_modality(audio_history_);
  total_steps_ = 0;
  full_dit_steps_ = 0;
  reuse_steps_ = 0;
  correction_count_ = 0;
  peer_fallback_count_ = 0;
  peak_cache_bytes_ = 0;
  total_gate_ms_ = 0.0;
  total_sync_ms_ = 0.0;
  total_forward_ms_ = 0.0;
  total_estimate_ms_ = 0.0;
  total_scheduler_ms_ = 0.0;
  total_correction_ms_ = 0.0;
  step_logs_.clear();
  current_log_ = DiffusionStepLogEntry{};
}

int64_t DiffusionAccelPolicy::active_cache_bytes() const {
  return tensor_bytes(gate_prev_video_) + tensor_bytes(gate_prev_audio_) +
         tensor_bytes(freq_radius_pow_) +
         tensor_bytes(video_history_.prev_x) +
         tensor_bytes(video_history_.prev_v) +
         tensor_bytes(video_history_.curr_x) +
         tensor_bytes(video_history_.curr_v) +
         tensor_bytes(video_history_.pending_correction) +
         tensor_bytes(video_history_.pending_extrap) +
         tensor_bytes(audio_history_.prev_x) +
         tensor_bytes(audio_history_.prev_v) +
         tensor_bytes(audio_history_.curr_x) +
         tensor_bytes(audio_history_.curr_v) +
         tensor_bytes(audio_history_.pending_correction) +
         tensor_bytes(audio_history_.pending_extrap);
}

void DiffusionAccelPolicy::update_peak_cache_bytes() {
  peak_cache_bytes_ = std::max(peak_cache_bytes_, active_cache_bytes());
}

DiffusionAccelRequestSummary DiffusionAccelPolicy::summary() const {
  DiffusionAccelRequestSummary out;
  out.request_id = request_id_;
  out.enabled = config_.enabled;
  out.total_steps = total_steps_;
  out.full_dit_steps = full_dit_steps_;
  out.reuse_steps = reuse_steps_;
  out.correction_count = correction_count_;
  out.peer_fallback_count = peer_fallback_count_;
  out.peak_cache_bytes = peak_cache_bytes_;
  out.active_cache_bytes = active_cache_bytes();
  out.gate_ms = total_gate_ms_;
  out.sync_ms = total_sync_ms_;
  out.forward_ms = total_forward_ms_;
  out.estimate_ms = total_estimate_ms_;
  out.scheduler_ms = total_scheduler_ms_;
  out.correction_ms = total_correction_ms_;
  return out;
}

}  // namespace xllm

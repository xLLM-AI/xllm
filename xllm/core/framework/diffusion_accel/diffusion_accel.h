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

#pragma once

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xllm {
namespace diffusion_accel {

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------
struct Config {
  bool enabled = false;
  double threshold = 0.3;
  double power = 3.0;
  // Internal safety defaults; keep fixed for acceptance runs.
  double raic_gain = 1.0;
  // Replace a reuse step at the final sampling step with a true forward so
  // no uncorrected reuse tail reaches the decoder.
  bool force_final_refresh = true;
  double max_extrapolation_ratio = 4.0;
  double time_epsilon = 1e-6;
  double estimate_relative_bound = 8.0;
  double eps = 1e-6;
  bool log_steps = false;

  void validate() const {
    if (threshold <= 0.0 || !std::isfinite(threshold)) {
      throw std::invalid_argument("diffusion_accel: threshold must be finite and > 0");
    }
    if (power <= 0.0 || !std::isfinite(power)) {
      throw std::invalid_argument("diffusion_accel: power must be finite and > 0");
    }
    if (!(raic_gain >= 0.0 && raic_gain <= 2.0) || !std::isfinite(raic_gain)) {
      throw std::invalid_argument("diffusion_accel: raic_gain must be in [0, 2]");
    }
    if (max_extrapolation_ratio < 1.0 || !std::isfinite(max_extrapolation_ratio)) {
      throw std::invalid_argument("diffusion_accel: max_extrapolation_ratio must be >= 1");
    }
    if (!(time_epsilon > 0.0) || !std::isfinite(time_epsilon) ||
        !(eps > 0.0) || !std::isfinite(eps)) {
      throw std::invalid_argument("diffusion_accel: eps/time_epsilon must be finite and > 0");
    }
    if (estimate_relative_bound <= 1.0 || !std::isfinite(estimate_relative_bound)) {
      throw std::invalid_argument("diffusion_accel: estimate_relative_bound must be > 1");
    }
  }

  uint64_t fingerprint() const {
    // FNV-1a over the normalized scalar fields; used only to detect config
    // divergence across ranks within one process group.
    uint64_t hash = 1469598103934665603ULL;
    auto mix = [&hash](uint64_t value) {
      for (int i = 0; i < 8; ++i) {
        hash ^= (value >> (8 * i)) & 0xFFULL;
        hash *= 1099511628211ULL;
      }
    };
    auto mix_double = [&mix](double value) {
      uint64_t bits = 0;
      std::memcpy(&bits, &value, sizeof(bits));
      mix(bits);
    };
    mix(enabled ? 1ULL : 0ULL);
    mix(force_final_refresh ? 1ULL : 0ULL);
    mix(log_steps ? 1ULL : 0ULL);
    mix_double(threshold);
    mix_double(power);
    mix_double(raic_gain);
    mix_double(max_extrapolation_ratio);
    mix_double(time_epsilon);
    mix_double(estimate_relative_bound);
    mix_double(eps);
    return hash;
  }
};

// A consensus group wrapper: returns the SUM of ``flag`` across all ranks in
// the group (one-element int64 reduction), mirroring ProcessGroup::allreduce.
struct ConsensusGroup {
  int64_t world_size = 1;
  std::function<int64_t(int64_t)> allreduce_sum;
};

// ---------------------------------------------------------------------------
// Result records
// ---------------------------------------------------------------------------
struct RequestContext {
  std::string request_id;
  bool enabled = false;
  int64_t num_steps = 0;
  std::pair<int64_t, int64_t> condition_rows{0, 0};
  std::array<int64_t, 3> target_spatial_grid{1, 1, 1};
  int64_t rank = 0;
  int64_t world_size = 1;
};

struct StepDecision {
  int64_t step = 0;
  bool refresh = true;
  std::string branch = "refresh";
  std::string reason;
  std::optional<torch::Tensor> video_velocity;  // full rows, refresh only
  std::optional<torch::Tensor> audio_velocity;  // full rows, refresh only
  double gate_score = std::numeric_limits<double>::quiet_NaN();
  double threshold = 0.0;
  std::string local_branch;
  std::string local_reason;
  int64_t reused_before = 0;
};

struct AfterStepResult {
  torch::Tensor video_velocity;  // full rows, dtype of latent
  torch::Tensor audio_velocity;  // full rows, dtype of latent
  std::optional<std::pair<torch::Tensor, torch::Tensor>> correction;
  bool raic_applied = false;
  int64_t segment_reuse_count = 0;
};

struct StepVerification {
  int64_t step = 0;
  std::string branch;
  std::string reason;
  int64_t video_scheduler_steps = 0;
  int64_t audio_scheduler_steps = 0;
  int64_t video_cursor = 0;
  int64_t audio_cursor = 0;
};

struct Summary {
  std::string request_id;
  bool enabled = false;
  int64_t num_steps = 0;
  int64_t refresh_total = 0;
  int64_t reuse_total = 0;
  int64_t raic_total = 0;
  int64_t cache_bytes = 0;
};

// ---------------------------------------------------------------------------
// Exceptions
// ---------------------------------------------------------------------------
class StrategyError : public std::runtime_error {
 public:
  explicit StrategyError(const std::string& message) : std::runtime_error(message) {}
};
class StepOrderError : public StrategyError {
 public:
  explicit StepOrderError(const std::string& message) : StrategyError(message) {}
};
class StepVerificationError : public StrategyError {
 public:
  explicit StepVerificationError(const std::string& message) : StrategyError(message) {}
};
class InvalidVelocityError : public StrategyError {
 public:
  explicit InvalidVelocityError(const std::string& message) : StrategyError(message) {}
};

// ---------------------------------------------------------------------------
// Strategy
// ---------------------------------------------------------------------------
class DiffusionAccelerationStrategy {
 public:
  DiffusionAccelerationStrategy() = default;
  ~DiffusionAccelerationStrategy() { reset(); }

  DiffusionAccelerationStrategy(const DiffusionAccelerationStrategy&) = delete;
  DiffusionAccelerationStrategy& operator=(const DiffusionAccelerationStrategy&) = delete;

  // ----------------------------------------------------------------- configure
  RequestContext initialize(
      const std::string& request_id,
      const Config& config,
      const torch::Tensor& t_video,
      const torch::Tensor& t_audio,
      std::pair<int64_t, int64_t> condition_rows,
      std::array<int64_t, 3> target_spatial_grid,
      std::vector<ConsensusGroup> consensus_groups = {},
      int64_t rank = 0,
      int64_t world_size = 1) {
    if (request_id.empty()) {
      throw std::invalid_argument("diffusion_accel: request_id must not be empty");
    }
    config.validate();
    if (rank < 0 || world_size < 1 || rank >= world_size) {
      throw std::invalid_argument("diffusion_accel: rank/world_size inconsistent");
    }
    cfg_ = config;
    for (const auto& group : consensus_groups) {
      if (group.world_size > 1 && !group.allreduce_sum) {
        throw std::invalid_argument(
            "diffusion_accel: consensus group with world_size > 1 needs allreduce_sum");
      }
    }
    if (config.enabled) {
      verify_config_consensus(consensus_groups, config.fingerprint());
    }
    consensus_groups_ = std::move(consensus_groups);
    rank_ = rank;
    world_size_ = world_size;
    request_id_ = request_id;
    t_video_ = to_host(t_video, "t_video");
    t_audio_ = to_host(t_audio, "t_audio");
    if (t_video_.size() != t_audio_.size()) {
      throw std::invalid_argument("diffusion_accel: t_video and t_audio must have equal length num_steps+1");
    }
    if (t_video_.size() < 2) {
      throw std::invalid_argument("diffusion_accel: time grid must have length >= 2");
    }
    num_steps_ = static_cast<int64_t>(t_video_.size()) - 1;
    if (condition_rows.first < 0 || condition_rows.second < 0) {
      throw std::invalid_argument("diffusion_accel: condition_rows must be >= 0");
    }
    if (target_spatial_grid[0] < 1 || target_spatial_grid[1] < 1 ||
        target_spatial_grid[2] < 1) {
      throw std::invalid_argument("diffusion_accel: target_spatial_grid must be positive (t,h,w)");
    }
    cond_video_ = condition_rows.first;
    cond_audio_ = condition_rows.second;
    grid_ = target_spatial_grid;

    initialized_ = true;
    reset_runtime_state();
    initialized_ = true;

    RequestContext context;
    context.request_id = request_id_;
    context.enabled = cfg_.enabled;
    context.num_steps = num_steps_;
    context.condition_rows = {cond_video_, cond_audio_};
    context.target_spatial_grid = grid_;
    context.rank = rank_;
    context.world_size = world_size_;
    return context;
  }

  void reset() {
    reset_runtime_state();
    initialized_ = false;
  }

  static void verify_config_consensus(const std::vector<ConsensusGroup>& groups,
                                      uint64_t fingerprint) {
    for (const auto& group : groups) {
      if (group.world_size <= 1) {
        continue;
      }
      for (int shift = 0; shift < 64; shift += 16) {
        const int64_t chunk = static_cast<int64_t>((fingerprint >> shift) & 0xFFFFULL);
        const int64_t sum = group.allreduce_sum(chunk);
        if (sum != chunk * group.world_size) {
          throw std::invalid_argument(
              "diffusion_accel: config fingerprint mismatch across ranks");
        }
      }
    }
  }

  bool initialized() const { return initialized_; }
  int64_t num_steps() const { return num_steps_; }
  const Config& config() const { return cfg_; }

  int64_t refresh_total() const { return refresh_total_; }
  int64_t reuse_total() const { return reuse_total_; }
  int64_t raic_total() const { return raic_total_; }

  // ------------------------------------------------------------- accounting
  int64_t cache_bytes() const {
    if (!initialized_ || !cfg_.enabled) {
      return 0;
    }
    int64_t total = 0;
    for (const auto& anchor : video_anchors_) total += anchor_bytes(anchor);
    for (const auto& anchor : audio_anchors_) total += anchor_bytes(anchor);
    total += tensor_bytes(ref_spectrum_);
    total += tensor_bytes(accum_video_.A);
    total += tensor_bytes(accum_audio_.A);
    if (pending_correction_.has_value()) {
      total += tensor_bytes(pending_correction_->first);
      total += tensor_bytes(pending_correction_->second);
    }
    if (pending_estimate_.has_value()) {
      total += tensor_bytes(pending_estimate_->first);
      total += tensor_bytes(pending_estimate_->second);
    }
    if (pending_probe_.has_value()) {
      total += tensor_bytes(*pending_probe_);
    }
    if (pending_anchor_state_.has_value()) {
      total += tensor_bytes(pending_anchor_state_->first);
      total += tensor_bytes(pending_anchor_state_->second);
    }
    return total;
  }

  // ---------------------------------------------------------------- consensus
  bool sync_refresh(bool local_refresh) const {
    if (!cfg_.enabled) {
      return true;
    }
    bool any_refresh = local_refresh;
    // One pass only propagates a refresh forward through the group order.  With
    // G groups an adverse ordering (SP={0,1} then CFG={1,2}, only rank 2
    // refreshing) needs a second pass to reach rank 0.  Every rank runs exactly
    // world_size-1 passes over its ordered group list: the pass count comes
    // from the shared world_size (local group count can differ between ranks),
    // so collectives stay in lockstep and a refresh crosses any path of at most
    // N-1 group edges in an N-rank graph.
    for (int64_t pass = 0; pass + 1 < world_size_; ++pass) {
      for (const auto& group : consensus_groups_) {
        if (group.world_size <= 1 || !group.allreduce_sum) {
          continue;
        }
        const int64_t sum = group.allreduce_sum(any_refresh ? 1 : 0);
        if (sum > 0) {
          any_refresh = true;
        }
      }
    }
    return any_refresh;
  }

  // -------------------------------------------------------------- before_step
  StepDecision before_step(
      int64_t step,
      const torch::Tensor& video_latent,
      const torch::Tensor& audio_latent,
      const void* /*model_condition*/,
      const std::function<std::pair<torch::Tensor, torch::Tensor>()>& dit_fn) {
    ensure_ready();
    if (step != next_step_) {
      throw StepOrderError("diffusion_accel: expected step " + std::to_string(next_step_) +
                           ", got " + std::to_string(step));
    }
    if (stage_ != Stage::kIdle) {
      throw StepOrderError("diffusion_accel: before_step called before previous step verified");
    }
    if (!dit_fn) {
      throw std::invalid_argument("diffusion_accel: before_step requires dit_fn");
    }
    if (video_latent.dim() != 3 || audio_latent.dim() != 3) {
      throw StrategyError("diffusion_accel: latents must be [B, rows, C]");
    }
    const auto t_start = steady_now();
    step_started_at_ = t_start;
    phase_ms_.clear();
    current_step_ = step;
    current_branch_.clear();
    current_reason_.clear();
    pending_decision_.reset();
    pending_probe_.reset();
    pending_estimate_.reset();
    pending_correction_.reset();
    pending_anchor_state_.reset();
    segment_closed_ = false;
    last_raic_applied_ = false;
    last_raic_valid_ = false;
    last_raic_skip_reason_.clear();
    apply_done_ = false;
    full_video_shape_ = video_latent.sizes().vec();
    full_audio_shape_ = audio_latent.sizes().vec();
    latent_video_dtype_ = video_latent.scalar_type();
    latent_audio_dtype_ = audio_latent.scalar_type();

    if (!cfg_.enabled) {
      auto velocities = run_dit(dit_fn, full_video_shape_, full_audio_shape_);
      StepDecision decision;
      decision.step = step;
      decision.refresh = true;
      decision.branch = "refresh";
      decision.reason = "disabled";
      decision.video_velocity = velocities.first;
      decision.audio_velocity = velocities.second;
      decision.local_branch = "refresh";
      decision.local_reason = "disabled";
      pending_decision_ = decision;
      current_branch_ = decision.branch;
      current_reason_ = decision.reason;
      phase_ms_["before"] = elapsed_ms(t_start);
      stage_ = Stage::kBeforeDone;
      return decision;
    }

    bool state_valid = true;
    bool shape_ok = true;
    const int64_t expected_generated_rows = grid_[0] * grid_[1] * grid_[2];
    if (video_latent.size(1) <= cond_video_ || audio_latent.size(1) <= cond_audio_) {
      shape_ok = false;
    } else if (video_latent.size(1) - cond_video_ != expected_generated_rows) {
      shape_ok = false;
    }
    bool local_refresh = true;
    std::string reason;
    double score = std::numeric_limits<double>::quiet_NaN();
    std::optional<torch::Tensor> probe;
    std::optional<std::pair<torch::Tensor, torch::Tensor>> estimate;

    if (!shape_ok) {
      state_valid = false;
      invalidate_cache();
      reason = "state_shape_invalid";
    } else if (!all_finite(video_latent) || !all_finite(audio_latent)) {
      state_valid = false;
      invalidate_cache();
      reason = "state_invalid";
    } else {
      decide(step, video_latent, audio_latent, &local_refresh, &reason, &score, &probe, &estimate);
    }
    if (cfg_.force_final_refresh && step == num_steps_ - 1 && !local_refresh) {
      local_refresh = true;
      reason = "final_refresh";
      estimate.reset();
    }
    const std::string local_branch = local_refresh ? "refresh" : "reuse";
    const std::string local_reason = reason;
    phase_ms_["gate_estimate"] = elapsed_ms(t_start);

    const auto t_consensus = steady_now();
    const bool agreed_refresh = sync_refresh(local_refresh);
    phase_ms_["consensus"] = elapsed_ms(t_consensus);
    if (agreed_refresh && !local_refresh) {
      local_refresh = true;
      reason = "rank_fallback";
      estimate.reset();
    }
    phase_ms_["gate"] = phase_ms_.count("gate_estimate") ? phase_ms_["gate_estimate"] : 0.0;

    if (local_refresh) {
      if (state_valid && !probe.has_value()) {
        try {
          auto candidate = compute_probe(video_latent.slice(1, cond_video_));
          if (candidate.defined() && all_finite(candidate)) {
            probe = candidate;
          }
        } catch (const std::exception&) {
          probe.reset();
        }
      }
      auto velocities = run_dit(dit_fn, full_video_shape_, full_audio_shape_);
      StepDecision decision;
      decision.step = step;
      decision.refresh = true;
      decision.branch = "refresh";
      decision.reason = reason;
      decision.video_velocity = velocities.first;
      decision.audio_velocity = velocities.second;
      decision.gate_score = score;
      decision.threshold = cfg_.threshold;
      decision.local_branch = local_branch;
      decision.local_reason = local_reason;
      decision.reused_before = accum_video_.count;
      pending_estimate_.reset();
      if (state_valid) {
        if (probe.has_value()) pending_probe_ = probe;
        pending_anchor_state_ = std::make_pair(
            slice_generated(video_latent, cond_video_).detach().to(torch::kFloat32).clone(),
            slice_generated(audio_latent, cond_audio_).detach().to(torch::kFloat32).clone());
      }
      pending_state_valid_ = state_valid;
      pending_decision_ = decision;
      current_branch_ = decision.branch;
      current_reason_ = decision.reason;
      phase_ms_["before"] = elapsed_ms(t_start);
      stage_ = Stage::kBeforeDone;
      return decision;
    }

    if (!estimate.has_value()) {
      throw StrategyError("diffusion_accel: reuse decision without SGVE estimate");
    }
    StepDecision decision;
    decision.step = step;
    decision.refresh = false;
    decision.branch = "reuse";
    decision.reason = reason;
    decision.gate_score = score;
    decision.threshold = cfg_.threshold;
    decision.local_branch = local_branch;
    decision.local_reason = local_reason;
    decision.reused_before = accum_video_.count;
    pending_estimate_ = estimate;
    pending_probe_ = probe;
    pending_state_valid_ = true;
    pending_decision_ = decision;
    current_branch_ = decision.branch;
    current_reason_ = decision.reason;
    phase_ms_["before"] = elapsed_ms(t_start);
    stage_ = Stage::kBeforeDone;
    return decision;
  }

  // --------------------------------------------------------------- after_step
  AfterStepResult after_step(int64_t step, const StepDecision& decision) {
    ensure_ready();
    if (decision.step != step) {
      throw StepOrderError("diffusion_accel: after_step decision step mismatch");
    }
    if (current_step_ != step || !pending_decision_.has_value() ||
        pending_decision_->branch != decision.branch) {
      throw StepOrderError("diffusion_accel: after_step called out of order");
    }
    if (stage_ != Stage::kBeforeDone) {
      throw StepOrderError("diffusion_accel: after_step called while previous stage incomplete");
    }
    const auto t_start = steady_now();

    if (!cfg_.enabled) {
      if (!decision.video_velocity.has_value() || !decision.audio_velocity.has_value()) {
        throw StepOrderError("diffusion_accel: disabled after_step requires true velocities");
      }
      AfterStepResult result;
      result.video_velocity = *decision.video_velocity;
      result.audio_velocity = *decision.audio_velocity;
      phase_ms_["after"] = elapsed_ms(t_start);
      stage_ = Stage::kAfterDone;
      return result;
    }

    if (decision.refresh) {
      if (!decision.video_velocity.has_value() || !decision.audio_velocity.has_value()) {
        throw StepOrderError("diffusion_accel: refresh decision lacks true velocities");
      }
      const torch::Tensor& vv = *decision.video_velocity;
      const torch::Tensor& av = *decision.audio_velocity;
      if (!same_shape(vv, full_video_shape_) || !same_shape(av, full_audio_shape_)) {
        invalidate_cache();
        throw InvalidVelocityError("diffusion_accel: refresh velocity shape mismatch");
      }
      if (!all_finite(vv) || !all_finite(av)) {
        invalidate_cache();
        throw InvalidVelocityError("diffusion_accel: refresh velocity is non-finite");
      }
      torch::Tensor gen_vv = slice_generated(vv, cond_video_).to(torch::kFloat32);
      torch::Tensor gen_av = slice_generated(av, cond_audio_).to(torch::kFloat32);

      const int64_t segment_len = accum_video_.count;
      std::optional<std::pair<torch::Tensor, torch::Tensor>> correction;
      if (pending_state_valid_ && segment_len > 0) {
        std::string skip_reason;
        auto corr = compute_raic(step, gen_vv, gen_av, &skip_reason);
        if (corr.has_value()) {
          correction = corr;
          pending_correction_ = corr;
          last_raic_applied_ = true;
          last_raic_valid_ = true;
          last_raic_skip_reason_.clear();
        } else {
          last_raic_applied_ = false;
          last_raic_valid_ = false;
          last_raic_skip_reason_ = skip_reason;
        }
      } else if (segment_len == 0) {
        last_raic_skip_reason_ = "no_reuse_segment";
      } else {
        last_raic_skip_reason_ = "state_invalid";
      }
      last_segment_reuse_count_ = segment_len;

      if (pending_state_valid_ && pending_anchor_state_.has_value()) {
        torch::Tensor anchor_state_v = pending_anchor_state_->first;
        torch::Tensor anchor_state_a = pending_anchor_state_->second;
        if (!same_shape(anchor_state_v, gen_vv.sizes()) ||
            !same_shape(anchor_state_a, gen_av.sizes())) {
          invalidate_cache();
          throw InvalidVelocityError("diffusion_accel: refresh state snapshot shape mismatch");
        }
        if (!all_finite(anchor_state_v) || !all_finite(anchor_state_a)) {
          invalidate_cache();
          throw InvalidVelocityError("diffusion_accel: refresh state snapshot non-finite");
        }
        push_anchor(video_anchors_, Anchor{t_video_[step], anchor_state_v, gen_vv.clone()});
        push_anchor(audio_anchors_, Anchor{t_audio_[step], anchor_state_a, gen_av.clone()});
        if (pending_probe_.has_value()) {
          ref_spectrum_ = *pending_probe_;
        } else {
          ref_spectrum_.reset();
        }
        pending_probe_.reset();
        pending_anchor_state_.reset();
      } else {
        invalidate_cache();
      }
      segment_closed_ = true;
      pending_estimate_.reset();
      AfterStepResult result;
      result.video_velocity = vv;
      result.audio_velocity = av;
      result.correction = correction;
      result.raic_applied = last_raic_applied_;
      result.segment_reuse_count = segment_len;
      phase_ms_["after"] = elapsed_ms(t_start);
      stage_ = Stage::kAfterDone;
      return result;
    }

    if (decision.branch != "reuse") {
      throw StrategyError("diffusion_accel: unknown branch " + decision.branch);
    }
    if (decision.video_velocity.has_value() || decision.audio_velocity.has_value()) {
      throw StepOrderError("diffusion_accel: reuse decision must carry null velocities");
    }
    if (!pending_estimate_.has_value()) {
      throw StrategyError("diffusion_accel: reuse without SGVE estimate");
    }
    torch::Tensor vhat_v = pending_estimate_->first;
    torch::Tensor vhat_a = pending_estimate_->second;
    update_reuse_accumulator(&accum_video_, vhat_v, video_anchors_, t_video_, step);
    update_reuse_accumulator(&accum_audio_, vhat_a, audio_anchors_, t_audio_, step);
    segment_closed_ = false;
    last_segment_reuse_count_ = 0;
    last_raic_applied_ = false;
    last_raic_skip_reason_.clear();

    AfterStepResult result;
    result.video_velocity =
        pad_reused_velocity(vhat_v, cond_video_, full_video_shape_).to(latent_video_dtype_);
    result.audio_velocity =
        pad_reused_velocity(vhat_a, cond_audio_, full_audio_shape_).to(latent_audio_dtype_);
    result.raic_applied = false;
    result.segment_reuse_count = accum_video_.count;
    phase_ms_["after"] = elapsed_ms(t_start);
    stage_ = Stage::kAfterDone;
    return result;
  }

  // ------------------------------------------------------------ scheduler_step
  template <typename VideoScheduler, typename AudioScheduler>
  std::pair<torch::Tensor, torch::Tensor> scheduler_step(
      int64_t step,
      const torch::Tensor& video_latent,
      const torch::Tensor& audio_latent,
      const torch::Tensor& video_velocity,
      const torch::Tensor& audio_velocity,
      const torch::Tensor& video_timestep,
      const torch::Tensor& audio_timestep,
      VideoScheduler& video_scheduler,
      AudioScheduler& audio_scheduler) {
    ensure_ready();
    if (current_step_ != step) {
      throw StepOrderError("diffusion_accel: scheduler_step before before_step/after_step");
    }
    if (stage_ != Stage::kAfterDone) {
      throw StepOrderError("diffusion_accel: scheduler_step called before after_step");
    }
    const auto t_start = steady_now();
    if (!cfg_.enabled && !pending_decision_.has_value()) {
      throw StepOrderError("diffusion_accel: scheduler_step without a pending decision");
    }
    torch::Tensor next_video =
        step_rows(video_latent, video_velocity, cond_video_, video_scheduler, video_timestep);
    torch::Tensor next_audio =
        step_rows(audio_latent, audio_velocity, cond_audio_, audio_scheduler, audio_timestep);
    verify_scheduler_cursors(step, video_scheduler, audio_scheduler);
    scheduler_steps_video_ = step + 1;
    scheduler_steps_audio_ = step + 1;
    cursor_video_ = step + 1;
    cursor_audio_ = step + 1;
    phase_ms_["scheduler"] = elapsed_ms(t_start);
    stage_ = Stage::kSchedulerDone;
    return {next_video, next_audio};
  }

  // ---------------------------------------------------------- apply_correction
  std::pair<torch::Tensor, torch::Tensor> apply_correction(
      const torch::Tensor& video_latent, const torch::Tensor& audio_latent) {
    ensure_ready();
    if (stage_ != Stage::kSchedulerDone) {
      throw StepOrderError("diffusion_accel: apply_correction called before scheduler_step");
    }
    const auto t_start = steady_now();
    if (!cfg_.enabled) {
      apply_done_ = true;
      stage_ = Stage::kApplyDone;
      phase_ms_["apply"] = elapsed_ms(t_start);
      return {video_latent, audio_latent};
    }
    torch::Tensor v = video_latent;
    torch::Tensor a = audio_latent;
    if (pending_correction_.has_value()) {
      v = add_correction(v, cond_video_, pending_correction_->first);
      a = add_correction(a, cond_audio_, pending_correction_->second);
      pending_correction_.reset();
    }
    if (segment_closed_) {
      clear_segment();
      segment_closed_ = false;
    }
    apply_done_ = true;
    stage_ = Stage::kApplyDone;
    phase_ms_["apply"] = elapsed_ms(t_start);
    return {v, a};
  }

  // --------------------------------------------------------------- verify_step
  template <typename VideoScheduler, typename AudioScheduler>
  StepVerification verify_step(int64_t step,
                               const VideoScheduler& video_scheduler,
                               const AudioScheduler& audio_scheduler) {
    ensure_ready();
    std::vector<std::string> errors;
    if (video_scheduler.step_index() != step + 1) {
      errors.push_back("video scheduler step_index " +
                       std::to_string(video_scheduler.step_index()) + " != " +
                       std::to_string(step + 1));
    }
    if (audio_scheduler.step_index() != step + 1) {
      errors.push_back("audio scheduler step_index " +
                       std::to_string(audio_scheduler.step_index()) + " != " +
                       std::to_string(step + 1));
    }
    if (step != next_step_) {
      errors.push_back("step " + std::to_string(step) + " != expected " + std::to_string(next_step_));
    }
    if (current_step_ != step) {
      errors.push_back("current_step mismatch");
    }
    if (scheduler_steps_video_ != step + 1 || scheduler_steps_audio_ != step + 1) {
      errors.push_back("scheduler step counters disagree");
    }
    if (cursor_video_ != cursor_audio_) {
      errors.push_back("video/audio trajectory cursors diverge");
    }
    if (cursor_video_ != step + 1 || cursor_audio_ != step + 1) {
      errors.push_back("trajectory cursor mismatch");
    }
    if (!pending_decision_.has_value() || pending_decision_->step != step) {
      errors.push_back("missing pending decision");
    }
    if (stage_ != Stage::kApplyDone || (cfg_.enabled && !apply_done_)) {
      errors.push_back("apply_correction has not run for this step");
    }
    if (!errors.empty()) {
      std::string joined;
      for (const auto& error : errors) {
        if (!joined.empty()) joined += "; ";
        joined += error;
      }
      throw StepVerificationError("diffusion_accel verify_step: " + joined);
    }
    const StepDecision& decision = *pending_decision_;
    if (cfg_.enabled) {
      if (decision.refresh) {
        ++refresh_total_;
      } else {
        ++reuse_total_;
      }
      if (last_raic_applied_) {
        ++raic_total_;
      }
    }
    const double total_ms = elapsed_ms(step_started_at_);
    if (cfg_.enabled && cfg_.log_steps) {
      std::ostringstream out;
      out << "{"
          << "\"request_id\":\"" << json_escape(request_id_) << "\""
          << ",\"rank\":" << rank_
          << ",\"step\":" << step
          << ",\"branch\":\"" << decision.branch << "\""
          << ",\"reason\":\"" << decision.reason << "\""
          << ",\"local_branch\":\"" << decision.local_branch << "\""
          << ",\"local_reason\":\"" << json_escape(decision.local_reason) << "\""
          << ",\"gate_score\":" << json_number(decision.gate_score)
          << ",\"threshold\":" << json_number(decision.threshold)
          << ",\"raic_applied\":" << (last_raic_applied_ ? "true" : "false")
          << ",\"raic_valid\":" << (last_raic_valid_ ? "true" : "false")
          << ",\"raic_skip_reason\":\"" << json_escape(last_raic_skip_reason_) << "\""
          << ",\"segment_reuse_count\":" << last_segment_reuse_count_
          << ",\"video_time\":" << json_number(t_video_[step])
          << ",\"audio_time\":" << json_number(t_audio_[step])
          << ",\"video_span\":" << json_number(t_video_[step + 1] - t_video_[step])
          << ",\"audio_span\":" << json_number(t_audio_[step + 1] - t_audio_[step])
          << ",\"refresh_total\":" << refresh_total_
          << ",\"reuse_total\":" << reuse_total_
          << ",\"raic_total\":" << raic_total_
          << ",\"step_ms\":" << json_number(total_ms)
          << ",\"phase_ms\":" << phase_json()
          << "}";
      LOG(INFO) << "[diffusion_accel] " << out.str();
    }
    StepVerification verification;
    verification.step = step;
    verification.branch = decision.branch;
    verification.reason = decision.reason;
    verification.video_scheduler_steps = scheduler_steps_video_;
    verification.audio_scheduler_steps = scheduler_steps_audio_;
    verification.video_cursor = cursor_video_;
    verification.audio_cursor = cursor_audio_;
    ++next_step_;
    stage_ = Stage::kIdle;
    pending_decision_.reset();
    pending_probe_.reset();
    pending_estimate_.reset();
    pending_anchor_state_.reset();
    return verification;
  }

  template <typename VideoScheduler, typename AudioScheduler>
  void verify_scheduler_cursors(int64_t step,
                                const VideoScheduler& video_scheduler,
                                const AudioScheduler& audio_scheduler) {
    std::vector<std::string> errors;
    if (video_scheduler.step_index() != step + 1) {
      errors.push_back("video scheduler step_index " +
                       std::to_string(video_scheduler.step_index()) + " != " +
                       std::to_string(step + 1));
    }
    if (audio_scheduler.step_index() != step + 1) {
      errors.push_back("audio scheduler step_index " +
                       std::to_string(audio_scheduler.step_index()) + " != " +
                       std::to_string(step + 1));
    }
    if (!errors.empty()) {
      std::string joined;
      for (const auto& error : errors) {
        if (!joined.empty()) joined += "; ";
        joined += error;
      }
      throw StepVerificationError("diffusion_accel scheduler_step: " + joined);
    }
  }

  void log_summary() const {
    if (!cfg_.enabled || !cfg_.log_steps) {
      return;
    }
    LOG(INFO) << "[diffusion_accel_summary] request_id=" << request_id_
              << " rank=" << rank_ << " steps=" << num_steps_
              << " refresh=" << refresh_total_ << " reuse=" << reuse_total_
              << " raic=" << raic_total_ << " cache_bytes=" << cache_bytes();
  }

  Summary summary() const {
    Summary s;
    s.request_id = request_id_;
    s.enabled = cfg_.enabled;
    s.num_steps = num_steps_;
    s.refresh_total = refresh_total_;
    s.reuse_total = reuse_total_;
    s.raic_total = raic_total_;
    s.cache_bytes = cache_bytes();
    return s;
  }

 private:
  struct Anchor {
    double time = 0.0;
    torch::Tensor state;
    torch::Tensor velocity;
  };

  struct Accumulator {
    bool has = false;
    torch::Tensor A;
    double B = 0.0;
    double S = 0.0;
    int64_t count = 0;
  };

  using Clock = std::chrono::steady_clock;

  // ------------------------------------------------------------- time helpers
  static Clock::time_point steady_now() { return Clock::now(); }
  static double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }

  static std::string json_escape(const std::string& value) {
    std::string out;
    out.reserve(value.size());
    for (char c : value) {
      if (c == '"' || c == '\\') out.push_back('\\');
      if (c == '\n' || c == '\r') {
        out.push_back(' ');
      } else {
        out.push_back(c);
      }
    }
    return out;
  }
  static std::string json_number(double value) {
    if (!std::isfinite(value)) return "null";
    std::ostringstream out;
    out.precision(6);
    out << value;
    return out.str();
  }
  std::string phase_json() const {
    std::ostringstream out;
    out << "{";
    bool first = true;
    for (const auto& entry : phase_ms_) {
      if (!first) out << ",";
      first = false;
      out << "\"" << entry.first << "\":" << json_number(entry.second);
    }
    out << "}";
    return out.str();
  }

  // ------------------------------------------------------------- validation
  static std::vector<double> to_host(const torch::Tensor& tensor, const char* name) {
    if (!tensor.defined() || tensor.numel() < 2) {
      throw std::invalid_argument(std::string("diffusion_accel: ") + name +
                                  " must be a 1-D sequence with length >= 2");
    }
    torch::Tensor flat = tensor.detach().to(torch::Device(torch::kCPU), torch::kFloat64).contiguous().reshape({-1});
    std::vector<double> values(flat.numel());
    const double* ptr = flat.data_ptr<double>();
    for (int64_t i = 0; i < flat.numel(); ++i) {
      if (!std::isfinite(ptr[i])) {
        throw std::invalid_argument(std::string("diffusion_accel: ") + name +
                                    " contains non-finite values");
      }
      values[i] = ptr[i];
    }
    bool any_up = false;
    bool any_down = false;
    for (size_t i = 0; i + 1 < values.size(); ++i) {
      const double d = values[i + 1] - values[i];
      if (d > 1e-12) any_up = true;
      if (d < -1e-12) any_down = true;
    }
    if (any_up && any_down) {
      throw std::invalid_argument(std::string("diffusion_accel: ") + name +
                                  " must be monotonic");
    }
    return values;
  }

  static bool tensor_defined(const torch::Tensor& t) { return t.defined() && t.numel() > 0; }
  static bool all_finite(const torch::Tensor& t) {
    return t.defined() && torch::isfinite(t).all().item<bool>();
  }
  static bool same_shape(const torch::Tensor& t, const std::vector<int64_t>& shape) {
    return t.defined() && t.sizes().vec() == shape;
  }
  static bool same_shape(const torch::Tensor& t, c10::IntArrayRef shape) {
    return t.defined() && t.sizes().vec() == std::vector<int64_t>(shape.begin(), shape.end());
  }
  static int64_t tensor_bytes(const torch::Tensor& t) {
    if (!t.defined()) return 0;
    return static_cast<int64_t>(t.numel() * t.element_size());
  }
  static int64_t anchor_bytes(const Anchor& a) {
    return tensor_bytes(a.state) + tensor_bytes(a.velocity);
  }
  static torch::Tensor slice_generated(const torch::Tensor& rows, int64_t cond) {
    return cond > 0 ? rows.slice(1, cond) : rows;
  }

  static torch::Tensor pad_reused_velocity(const torch::Tensor& vhat,
                                           int64_t cond,
                                           const std::vector<int64_t>& full_shape) {
    if (cond <= 0) {
      return vhat;
    }
    if (full_shape.size() != 3) {
      throw StrategyError("diffusion_accel: full latent shape must be [B, rows, C]");
    }
    torch::Tensor prefix =
        torch::zeros({full_shape[0], cond, full_shape[2]}, vhat.options());
    return torch::cat({prefix, vhat}, /*dim=*/1);
  }

  void ensure_ready() const {
    if (!initialized_) {
      throw StrategyError("diffusion_accel: strategy is not initialized (or was reset)");
    }
  }

  void reset_runtime_state() {
    video_anchors_.clear();
    audio_anchors_.clear();
    ref_spectrum_.reset();
    accum_video_ = Accumulator();
    accum_audio_ = Accumulator();
    pending_decision_.reset();
    pending_probe_.reset();
    pending_estimate_.reset();
    pending_correction_.reset();
    pending_anchor_state_.reset();
    pending_state_valid_ = false;
    segment_closed_ = false;
    last_raic_applied_ = false;
    last_raic_valid_ = false;
    apply_done_ = false;
    stage_ = Stage::kIdle;
    last_segment_reuse_count_ = 0;
    next_step_ = 0;
    current_step_ = -1;
    current_branch_.clear();
    current_reason_.clear();
    scheduler_steps_video_ = 0;
    scheduler_steps_audio_ = 0;
    cursor_video_ = 0;
    cursor_audio_ = 0;
    phase_ms_.clear();
    refresh_total_ = 0;
    reuse_total_ = 0;
    raic_total_ = 0;
    full_video_shape_.clear();
    full_audio_shape_.clear();
  }

  void invalidate_cache() {
    video_anchors_.clear();
    audio_anchors_.clear();
    ref_spectrum_.reset();
    accum_video_ = Accumulator();
    accum_audio_ = Accumulator();
    pending_correction_.reset();
    pending_estimate_.reset();
    pending_probe_.reset();
    pending_anchor_state_.reset();
    segment_closed_ = true;
    last_segment_reuse_count_ = 0;
  }

  void clear_segment() {
    accum_video_ = Accumulator();
    accum_audio_ = Accumulator();
    pending_correction_.reset();
  }

  static void push_anchor(std::deque<Anchor>& anchors, Anchor anchor) {
    anchors.push_back(std::move(anchor));
    while (anchors.size() > 2) {
      anchors.pop_front();
    }
  }

  // ------------------------------------------------------------------- DiT
  std::pair<torch::Tensor, torch::Tensor> run_dit(
      const std::function<std::pair<torch::Tensor, torch::Tensor>()>& dit_fn,
      const std::vector<int64_t>& video_shape,
      const std::vector<int64_t>& audio_shape) {
    auto result = dit_fn();
    torch::Tensor& vv = result.first;
    torch::Tensor& av = result.second;
    if (!same_shape(vv, video_shape) || !same_shape(av, audio_shape)) {
      invalidate_cache();
      throw InvalidVelocityError("diffusion_accel: DiT velocity shape mismatch");
    }
    if (!all_finite(vv) || !all_finite(av)) {
      invalidate_cache();
      throw InvalidVelocityError("diffusion_accel: DiT velocity is non-finite");
    }
    return {vv.detach(), av.detach()};
  }

  // ---------------------------------------------------------------- spectral
  static torch::Tensor dct_matrix(int64_t n) {
    constexpr double kPi = 3.14159265358979323846;
    auto k = torch::arange(n, torch::TensorOptions().dtype(torch::kFloat64)).unsqueeze(1);
    auto i = torch::arange(n, torch::TensorOptions().dtype(torch::kFloat64)).unsqueeze(0);
    auto basis = torch::cos(kPi * (2.0 * i + 1.0) * k / (2.0 * static_cast<double>(n)));
    auto scale = torch::full({n, 1}, std::sqrt(2.0 / static_cast<double>(n)),
                             torch::TensorOptions().dtype(torch::kFloat64));
    scale.index_put_({0, 0}, std::sqrt(1.0 / static_cast<double>(n)));
    return (basis * scale).to(torch::kFloat32).contiguous();
  }

  static torch::Tensor dct_along(const torch::Tensor& x, const torch::Tensor& basis, int64_t dim) {
    torch::Tensor moved = x.movedim(dim, 1);
    auto shape = moved.sizes().vec();
    torch::Tensor flat = moved.reshape({shape[0], shape[1], -1});
    torch::Tensor out = torch::matmul(basis, flat);
    out = out.reshape(shape);
    return out.movedim(1, dim);
  }

  torch::Tensor compute_probe(const torch::Tensor& generated_video_rows) const {
    // generated_video_rows: [B, T*H*W, D]
    const int64_t batch = generated_video_rows.size(0);
    const int64_t rows = generated_video_rows.size(1);
    const int64_t channels = generated_video_rows.size(2);
    const int64_t t = grid_[0];
    const int64_t h = grid_[1];
    const int64_t w = grid_[2];
    if (rows != t * h * w || channels < 1) {
      throw std::invalid_argument("diffusion_accel: generated rows do not match target_spatial_grid");
    }
    torch::Tensor x = generated_video_rows.reshape({batch, t, h, w, channels}).to(torch::kFloat32);
    const auto device = x.device();
    if (!dct_bt_.defined() || dct_bt_.device() != device || dct_t_ != t ||
        dct_h_ != h || dct_w_ != w) {
      dct_bt_ = dct_matrix(t).to(device);
      dct_bh_ = dct_matrix(h).to(device);
      dct_bw_ = dct_matrix(w).to(device);
      dct_t_ = t;
      dct_h_ = h;
      dct_w_ = w;
    }
    torch::Tensor f = dct_along(x, dct_bt_, 1);
    f = dct_along(f, dct_bh_, 2);
    f = dct_along(f, dct_bw_, 3);
    torch::Tensor spec = torch::log1p(f.abs()).mean(/*dim=*/-1);
    torch::Tensor mean = spec.mean({1, 2, 3}, /*keepdim=*/true);
    torch::Tensor mean_sq = (spec * spec).mean({1, 2, 3}, /*keepdim=*/true);
    torch::Tensor var = (mean_sq - mean * mean).clamp_min(0.0);
    torch::Tensor std = torch::sqrt(var);
    return (spec - mean) / (std + cfg_.eps);
  }

  double spectral_score(const torch::Tensor& current, const torch::Tensor& reference) const {
    if (!current.defined() || !reference.defined() || current.sizes() != reference.sizes()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    torch::Tensor diff = (current.to(torch::kFloat32) - reference.to(torch::kFloat32)).abs();
    if (diff.numel() == 0) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    torch::Tensor value = diff.pow(cfg_.power).mean().pow(1.0 / cfg_.power);
    return value.item<double>();
  }

  // ---------------------------------------------------------------- decision
  void decide(int64_t step,
              const torch::Tensor& video_latent,
              const torch::Tensor& audio_latent,
              bool* refresh,
              std::string* reason,
              double* score,
              std::optional<torch::Tensor>* probe,
              std::optional<std::pair<torch::Tensor, torch::Tensor>>* estimate) {
    *refresh = true;
    torch::Tensor gen_video = slice_generated(video_latent, cond_video_);
    if (video_anchors_.empty() || !ref_spectrum_.defined()) {
      *reason = "cache_not_ready";
      return;
    }
    torch::Tensor current_probe;
    try {
      current_probe = compute_probe(gen_video);
    } catch (const std::exception&) {
      *reason = "gate_shape";
      return;
    }
    if (!all_finite(current_probe)) {
      ref_spectrum_.reset();
      *reason = "gate_invalid";
      return;
    }
    const double gate = spectral_score(current_probe, ref_spectrum_);
    if (!std::isfinite(gate)) {
      ref_spectrum_.reset();
      *reason = "gate_invalid";
      return;
    }
    *score = gate;
    *probe = current_probe;
    if (gate >= cfg_.threshold) {
      *reason = "spectral_change";
      return;
    }
    auto est = estimate_both(step);
    if (!est.has_value()) {
      *reason = last_estimate_error_;
      return;
    }
    *refresh = false;
    *reason = "spectral_stable";
    *estimate = est;
  }

  std::optional<torch::Tensor> estimate_stream(const std::string& modality,
                                               int64_t step,
                                               std::string* error) {
    const auto& anchors = modality == "video" ? video_anchors_ : audio_anchors_;
    if (anchors.size() < 2) {
      *error = "sgve_no_history";
      return std::nullopt;
    }
    const Anchor& a0 = anchors[anchors.size() - 2];
    const Anchor& a1 = anchors[anchors.size() - 1];
    if (!a0.state.defined() || !a1.state.defined() || !a0.velocity.defined() ||
        !a1.velocity.defined()) {
      *error = "sgve_invalid";
      return std::nullopt;
    }
    const double dt = a1.time - a0.time;
    if (!std::isfinite(dt) || std::abs(dt) <= cfg_.time_epsilon) {
      *error = "sgve_time_gap";
      return std::nullopt;
    }
    const double t = modality == "video" ? t_video_[step] : t_audio_[step];
    const double ratio = (t - a1.time) / dt;
    if (!std::isfinite(ratio) || ratio < 0.0 || ratio > cfg_.max_extrapolation_ratio) {
      *error = "sgve_time_gap";
      return std::nullopt;
    }
    torch::Tensor vhat = a1.velocity + (a1.velocity - a0.velocity) * ratio;
    if (!all_finite(vhat)) {
      *error = "sgve_invalid";
      return std::nullopt;
    }
    const double scale = std::max(
        {a1.velocity.abs().max().item<double>(),
         a0.velocity.abs().max().item<double>(), cfg_.eps});
    const double peak = vhat.abs().max().item<double>();
    if (!std::isfinite(peak) || peak > cfg_.estimate_relative_bound * scale) {
      *error = "sgve_invalid";
      return std::nullopt;
    }
    return vhat;
  }

  std::optional<std::pair<torch::Tensor, torch::Tensor>> estimate_both(int64_t step) {
    std::string err;
    auto vhat_v = estimate_stream("video", step, &err);
    if (!vhat_v.has_value()) {
      last_estimate_error_ = err;
      return std::nullopt;
    }
    auto vhat_a = estimate_stream("audio", step, &err);
    if (!vhat_a.has_value()) {
      last_estimate_error_ = err;
      return std::nullopt;
    }
    return std::make_pair(*vhat_v, *vhat_a);
  }

  // ------------------------------------------------------------------- RAIC
  std::optional<std::pair<torch::Tensor, torch::Tensor>> compute_raic(
      int64_t step,
      const torch::Tensor& gen_vv,
      const torch::Tensor& gen_av,
      std::string* skip_reason) {
    std::vector<torch::Tensor> corrections;
    for (int modality = 0; modality < 2; ++modality) {
      const auto& anchors = modality == 0 ? video_anchors_ : audio_anchors_;
      const auto& times = modality == 0 ? t_video_ : t_audio_;
      const auto& acc = modality == 0 ? accum_video_ : accum_audio_;
      torch::Tensor vk = modality == 0 ? gen_vv : gen_av;
      if (anchors.empty()) {
        *skip_reason = "no_anchor";
        return std::nullopt;
      }
      if (!acc.has || acc.count == 0) {
        *skip_reason = "no_accumulated_reuse";
        return std::nullopt;
      }
      const Anchor& prev = anchors.back();
      const double gap = times[step] - prev.time;
      if (!std::isfinite(gap) || std::abs(gap) <= cfg_.time_epsilon) {
        *skip_reason = "gap_too_small";
        return std::nullopt;
      }
      if (!same_shape(vk, acc.A.sizes())) {
        *skip_reason = "shape_mismatch";
        return std::nullopt;
      }
      torch::Tensor err = acc.A - acc.B * prev.velocity -
                          (acc.S / gap) * (vk - prev.velocity);
      torch::Tensor corr = -cfg_.raic_gain * err;
      if (!all_finite(corr)) {
        *skip_reason = "non_finite";
        return std::nullopt;
      }
      const double peak = std::max(prev.velocity.abs().max().item<double>(),
                                   vk.abs().max().item<double>());
      const double bound =
          (std::abs(acc.B) + std::abs(acc.S / gap) * 2.0) * std::max(peak, cfg_.eps);
      if (corr.abs().max().item<double>() > 4.0 * bound + cfg_.eps) {
        *skip_reason = "bound_exceeded";
        return std::nullopt;
      }
      corrections.push_back(corr.detach());
    }
    return std::make_pair(corrections[0], corrections[1]);
  }

  void update_reuse_accumulator(Accumulator* acc,
                                const torch::Tensor& vhat,
                                const std::deque<Anchor>& anchors,
                                const std::vector<double>& times,
                                int64_t step) {
    if (anchors.empty()) {
      throw StrategyError("diffusion_accel: reuse without refresh anchor");
    }
    if (!acc->has) {
      acc->A = torch::zeros_like(vhat, torch::TensorOptions().dtype(torch::kFloat32));
      acc->has = true;
    }
    const double t_prev = anchors.back().time;
    const double t_cur = times[step];
    const double t_next = times[step + 1];
    const double h = t_next - t_cur;
    if (!all_finite(vhat)) {
      throw InvalidVelocityError("diffusion_accel: SGVE estimate non-finite");
    }
    if (h != 0.0) {
      acc->A.add_(vhat, h);
      acc->B += h;
      acc->S += h * (t_cur - t_prev);
    }
    ++acc->count;
  }

  // ------------------------------------------------------------- scheduler ops
  template <typename Scheduler>
  static torch::Tensor step_rows(const torch::Tensor& rows,
                                 const torch::Tensor& velocity,
                                 int64_t cond,
                                 Scheduler& scheduler,
                                 const torch::Tensor& timestep) {
    if (!velocity.defined() || velocity.sizes().vec() != rows.sizes().vec()) {
      throw StepVerificationError("diffusion_accel: velocity shape != latent shape");
    }
    if (cond > 0) {
      torch::Tensor gen = rows.slice(1, cond);
      torch::Tensor pred = velocity.slice(1, cond);
      torch::Tensor next_gen = scheduler.step(pred, timestep, gen);
      return torch::cat({rows.slice(1, 0, cond), next_gen}, /*dim=*/1);
    }
    return scheduler.step(velocity, timestep, rows);
  }

  static torch::Tensor add_correction(const torch::Tensor& rows,
                                      int64_t cond,
                                      const torch::Tensor& correction) {
    torch::Tensor gen = rows.slice(1, cond);
    if (!correction.defined() || correction.sizes() != gen.sizes()) {
      throw StepVerificationError("diffusion_accel: correction shape != generated suffix shape");
    }
    if (!all_finite(correction)) {
      throw InvalidVelocityError("diffusion_accel: correction non-finite");
    }
    torch::Tensor corrected =
        (gen.to(torch::kFloat32) + correction).to(gen.scalar_type());
    if (cond > 0) {
      return torch::cat({rows.slice(1, 0, cond), corrected}, /*dim=*/1);
    }
    return corrected;
  }

  // ------------------------------------------------------------------- data
  bool initialized_ = false;
  Config cfg_;
  std::string request_id_;
  int64_t num_steps_ = 0;
  int64_t cond_video_ = 0;
  int64_t cond_audio_ = 0;
  std::array<int64_t, 3> grid_{1, 1, 1};
  std::vector<double> t_video_;
  std::vector<double> t_audio_;
  std::vector<ConsensusGroup> consensus_groups_;
  int64_t rank_ = 0;
  int64_t world_size_ = 1;

  std::deque<Anchor> video_anchors_;
  std::deque<Anchor> audio_anchors_;
  torch::Tensor ref_spectrum_;
  Accumulator accum_video_;
  Accumulator accum_audio_;

  int64_t next_step_ = 0;
  int64_t current_step_ = -1;
  std::string current_branch_;
  std::string current_reason_;
  int64_t scheduler_steps_video_ = 0;
  int64_t scheduler_steps_audio_ = 0;
  int64_t cursor_video_ = 0;
  int64_t cursor_audio_ = 0;

  std::optional<StepDecision> pending_decision_;
  std::optional<torch::Tensor> pending_probe_;
  std::optional<std::pair<torch::Tensor, torch::Tensor>> pending_estimate_;
  std::optional<std::pair<torch::Tensor, torch::Tensor>> pending_correction_;
  std::vector<int64_t> full_video_shape_;
  std::vector<int64_t> full_audio_shape_;
  bool pending_state_valid_ = false;
  std::optional<std::pair<torch::Tensor, torch::Tensor>> pending_anchor_state_;
  bool segment_closed_ = false;
  int64_t last_segment_reuse_count_ = 0;
  enum class Stage { kIdle, kBeforeDone, kAfterDone, kSchedulerDone, kApplyDone };
  Stage stage_ = Stage::kIdle;
  bool last_raic_applied_ = false;
  bool last_raic_valid_ = false;
  std::string last_raic_skip_reason_;
  bool apply_done_ = false;
  std::string last_estimate_error_;
  torch::ScalarType latent_video_dtype_ = torch::kFloat32;
  torch::ScalarType latent_audio_dtype_ = torch::kFloat32;

  Clock::time_point step_started_at_{};
  std::map<std::string, double> phase_ms_;

  int64_t refresh_total_ = 0;
  int64_t reuse_total_ = 0;
  int64_t raic_total_ = 0;

  // DCT bases are built once per (t, h, w, device) and reused across probes.
  mutable torch::Tensor dct_bt_;
  mutable torch::Tensor dct_bh_;
  mutable torch::Tensor dct_bw_;
  mutable int64_t dct_t_ = 0;
  mutable int64_t dct_h_ = 0;
  mutable int64_t dct_w_ = 0;
};

}  // namespace diffusion_accel
}  // namespace xllm

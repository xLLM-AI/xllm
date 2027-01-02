/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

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
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/parallel_state/process_group.h"

namespace xllm {

// Configuration of the Diffusion Acceleration strategy for MiniMax-H3.
// Threshold / power must be finite numbers (threshold >= 0, power > 0).
struct DiffusionAccelerationConfig {
  bool enabled = false;
  double threshold = 0.3;
  double power = 3.0;
  bool debug_log = false;
};

struct DiffusionAccelerationDecision {
  bool refresh = true;
  std::string reason;
  double gate_score = 0.0;
  double spectral_change = 0.0;
};

struct DiffusionAccelerationStepLog {
  int64_t step = 0;
  bool refresh = true;
  std::string reason;
  double gate_score = 0.0;
  double spectral_change = 0.0;
  bool correction_applied = false;
  double video_t = 0.0;
  double audio_t = 0.0;
  // Stage timings recorded by the pipeline (milliseconds).
  double gate_ms = 0.0;
  double forward_ms = 0.0;
  double step_ms = 0.0;
};

// Per-request Diffusion Acceleration strategy for the MiniMax-H3 audio/video
// joint denoising loop.
//
// The strategy is created and released per request (one instance per forward
// call), never touches model weights, the native schedulers' schedule or the
// external output format, and allocates *no* algorithm cache when disabled.
//
// Component formulas:
//  * Spectral probe: the generated video suffix latent rows are reshaped to
//    the patch grid (t, h, w), averaged over the channel dimension and
//    transformed per frame by an orthonormal 8x8 spatial DCT, keeping signed
//    coefficients. All spectra below are compared with the weighted relative
//    L2 spectral change
//        sc(A, B) = sqrt(sum W (A - B)^2 / (sum W B^2 + eps)),
//    where W weights frequency bins by (1 + u + v).
//  * Spectral gate: at step k let P_k be the current state probe, P_ref the
//    probe at the last refresh and R_k = sc(P_k, P_ref) the accumulated
//    spectral drift. Let S_k = sc(P_k, P_{k-1}) be the one-step spectral
//    change and let
//        C_k = sc(V_b, V_a) / max(1, step_b - step_a)
//    be the per-step change between the last two refresh velocity spectra
//    (velocity fields are probed with the same DCT probe). The gate score is
//        score = max( C_k / 0.205,
//                     (R_k / S_k) * exp(-0.03 * k) / 1.6,
//                     S_k / 0.17 )
//    and the spectral change metric is spectral_change = 0.66943295 * score.
//    The gate value is spectral_change ** power; the step is reused iff the
//    gate value is finite and <= threshold. With the default threshold 0.3
//    and power 3.0 this is equivalent to score <= 1. Cache not ready, invalid
//    probes, insufficient history, invalid time progression or non-finite
//    values always fall back to a full forward.
//  * SGVE: zero-order hold of the last valid refresh velocity for both video
//    and audio (diagnosed as the best causal predictor for H3's rapidly
//    varying timestep-conditioned velocity field). Estimated velocities are
//    never written into the refresh history.
//  * RAIC: when a reuse segment ends at a refresh step, the accumulated
//    trapezoidal integration error is corrected once after the scheduler
//    steps:
//        correction = 0.5 * (0.5 * (v_true(end) + v_start) * dt_total
//                            - sum(dt_k * v_est_k))
//    applied to the generated suffix rows only, then cleared. Consecutive
//    refreshes carry no pending correction.
//
// Execution order is fixed by the pipeline:
//    initialize -> (before_step -> after_step -> scheduler_step ->
//                  apply_correction -> verify_step)* -> reset
class DiffusionAccelerationStrategy final {
 public:
  static constexpr int64_t kSpectralGrid = 8;
  static constexpr double kEps = 1e-8;
  static constexpr size_t kMinRefreshHistory = 3;
  static constexpr size_t kMaxRefreshHistory = 4;
  // Calibrated spectral gate units (see formula above).
  static constexpr double kSpectralCurvatureCutoff = 0.205;
  // Early phase (t = 1 - sigma below this threshold, i.e. the first ~16 of
  // the 50 H3 steps) amplifies perturbations strongly; require a much smaller
  // velocity-spectrum curvature before allowing cache reuse there.
  static constexpr double kEarlySolverTime = 0.036;
  static constexpr double kEarlySpectralCurvatureCutoff = 0.02;
  static constexpr double kSpectralDriftCutoff = 1.6;
  static constexpr double kSpectralDriftDecay = 0.03;
  static constexpr double kSpectralStepCutoff = 0.17;
  static constexpr double kGateCalibration = 0.6694329500821695;
  static constexpr double kRaicGain = 0.5;

  explicit DiffusionAccelerationStrategy(DiffusionAccelerationConfig config)
      : config_(config) {
    CHECK(std::isfinite(config_.threshold) && config_.threshold >= 0.0)
        << "Diffusion Acceleration threshold must be a finite non-negative "
           "number, got "
        << config_.threshold;
    CHECK(std::isfinite(config_.power) && config_.power > 0.0)
        << "Diffusion Acceleration power must be a finite positive number, got "
        << config_.power;
  }

  ~DiffusionAccelerationStrategy() { reset(); }

  DiffusionAccelerationStrategy(const DiffusionAccelerationStrategy&) = delete;
  DiffusionAccelerationStrategy& operator=(
      const DiffusionAccelerationStrategy&) = delete;

  // initialize: establishes independent per-request state. When disabled no
  // cache tensors or probes are allocated.
  void initialize(const std::string& request_id,
                  std::vector<double> t_video,
                  std::vector<double> t_audio,
                  int64_t condition_video_rows,
                  int64_t condition_audio_rows,
                  const std::array<int64_t, 3>& target_spatial_grid,
                  ProcessGroup* sp_group,
                  ProcessGroup* cfg_group,
                  ProcessGroup* tp_group,
                  const torch::TensorOptions& options) {
    CHECK(!initialized_) << "Diffusion Acceleration already initialized";
    request_id_ = request_id;
    t_video_ = std::move(t_video);
    t_audio_ = std::move(t_audio);
    CHECK_EQ(t_video_.size(), t_audio_.size())
        << "t_video and t_audio must have the same length (num_steps + 1)";
    CHECK_GE(t_video_.size(), 2u)
        << "time grids must contain num_steps + 1 >= 2 points";
    condition_video_rows_ = condition_video_rows;
    condition_audio_rows_ = condition_audio_rows;
    spatial_grid_ = target_spatial_grid;
    CHECK_GT(spatial_grid_[0], 0);
    CHECK_GT(spatial_grid_[1], 0);
    CHECK_GT(spatial_grid_[2], 0);
    options_ = options;
    sync_groups_.clear();
    const auto add_group = [this](ProcessGroup* group) {
      if (group == nullptr || group->world_size() <= 1) {
        return;
      }
      if (std::find(sync_groups_.begin(), sync_groups_.end(), group) ==
          sync_groups_.end()) {
        sync_groups_.push_back(group);
      }
    };
    add_group(sp_group);
    add_group(cfg_group);
    add_group(tp_group);

    if (config_.enabled) {
      history_.clear();
      ref_spectrum_ = std::nullopt;
      cur_spectrum_ = std::nullopt;
      prev_probe_ = std::nullopt;
      pending_correction_video_ = std::nullopt;
      pending_correction_audio_ = std::nullopt;
      reuse_integral_video_ = std::nullopt;
      reuse_integral_audio_ = std::nullopt;
      reuse_start_velocity_video_ = std::nullopt;
      reuse_start_velocity_audio_ = std::nullopt;
      reuse_steps_ = 0;
      reuse_dt_video_ = 0.0;
      reuse_dt_audio_ = 0.0;
      peak_cache_bytes_ = 0;
      basis_h_ = build_probe_basis(spatial_grid_[1]).to(options_.device());
      basis_w_ = build_probe_basis(spatial_grid_[2]).to(options_.device());
      spectral_weights_ = build_spectral_weights().to(options_.device());
    }
    initialized_ = true;
  }

  // before_step: runs the spectral gate (and, when enabled, the cross-rank
  // branch synchronization). Only refresh requires the caller to invoke the
  // native DiT.
  DiffusionAccelerationDecision before_step(int64_t step,
                                            const torch::Tensor& video_rows_gen,
                                            double t_video_k,
                                            double t_audio_k) {
    DiffusionAccelerationDecision decision;
    if (!config_.enabled) {
      decision.refresh = true;
      decision.reason = "disabled";
      return decision;
    }
    std::optional<torch::Tensor> probe = build_video_probe(video_rows_gen);
    if (probe.has_value()) {
      cur_spectrum_ = probe->clone();
    } else {
      cur_spectrum_ = std::nullopt;
    }

    double step_change = std::numeric_limits<double>::quiet_NaN();
    if (cur_spectrum_.has_value() && prev_probe_.has_value() &&
        prev_probe_->sizes() == cur_spectrum_->sizes()) {
      const double sc = spectral_change(*cur_spectrum_, *prev_probe_);
      if (std::isfinite(sc)) {
        step_change = sc;
      }
    }
    // Keep the previous step probe for the next step's S_k computation.
    if (cur_spectrum_.has_value()) {
      prev_probe_ = cur_spectrum_->clone();
    } else {
      prev_probe_ = std::nullopt;
    }

    // Local gate evaluation. Any local anomaly (cache not ready, invalid
    // probe, insufficient history, non-finite values) only records a
    // force-refresh vote; it must NOT return before the cross-rank
    // synchronization below. Every enabled rank executes the same collective
    // sequence in the same order on every step, otherwise a single unhealthy
    // rank would enter the DiT collectives while its peers are still waiting
    // in the gate allreduce, deadlocking or reordering HCCL.
    bool force_refresh = false;
    double gate = std::numeric_limits<double>::quiet_NaN();
    if (!ref_spectrum_.has_value()) {
      force_refresh = true;
      decision.reason = "cache_not_ready";
    } else if (!cur_spectrum_.has_value()) {
      force_refresh = true;
      decision.reason = "invalid_probe";
    } else if (!history_ready(t_video_k, t_audio_k)) {
      force_refresh = true;
      decision.reason = "history_not_ready";
    } else {
      const double drift = spectral_change(*cur_spectrum_, *ref_spectrum_);
      if (!std::isfinite(drift) || !std::isfinite(step_change)) {
        force_refresh = true;
        decision.reason = "invalid_gate";
      } else {
        // Normalized spectral drift (reuse horizon measured in local spectral
        // displacement units) and per-step velocity-spectrum curvature.
        double norm_drift = 0.0;
        if (step_change > kEps) {
          norm_drift = drift / step_change;
        } else if (drift > kEps) {
          norm_drift = 1e8;
        }
        double curvature_change = 0.0;
        const RefreshRecord& vb = history_.back();
        const RefreshRecord& va = history_[history_.size() - 2];
        if (vb.v_probe_video.defined() && va.v_probe_video.defined() &&
            vb.v_probe_video.sizes() == va.v_probe_video.sizes()) {
          const double raw =
              spectral_change(vb.v_probe_video, va.v_probe_video);
          const int64_t gap = std::max<int64_t>(1, vb.step - va.step);
          if (std::isfinite(raw)) {
            curvature_change = raw / static_cast<double>(gap);
          } else {
            force_refresh = true;
            decision.reason = "invalid_gate";
          }
        } else {
          force_refresh = true;
          decision.reason = "invalid_gate";
        }
        if (!force_refresh) {
          const double curvature_cutoff = (t_video_k < kEarlySolverTime)
                                              ? kEarlySpectralCurvatureCutoff
                                              : kSpectralCurvatureCutoff;
          const double curvature_term = curvature_change / curvature_cutoff;
          const double drift_term =
              norm_drift *
              std::exp(-kSpectralDriftDecay * static_cast<double>(step)) /
              kSpectralDriftCutoff;
          const double step_term = step_change / kSpectralStepCutoff;
          const double score =
              std::max({curvature_term, drift_term, step_term});
          const double gate_metric = kGateCalibration * score;
          gate = std::pow(gate_metric, config_.power);
          decision.gate_score = gate;
          decision.spectral_change = gate_metric;
          if (config_.debug_log) {
            LOG(INFO) << "[DA-GATE] step=" << step << " drift=" << drift
                      << " curv=" << curvature_change
                      << " norm_drift=" << norm_drift
                      << " step_change=" << step_change << " score=" << score
                      << " metric=" << gate_metric << " gate=" << gate;
          }
          if (!std::isfinite(gate) || !std::isfinite(gate_metric)) {
            force_refresh = true;
            decision.reason = "invalid_gate";
          }
        }
      }
    }

    // Unified cross-rank synchronization exit: every enabled rank votes on
    // every step (anomalous ranks vote force-refresh), so the allreduce order
    // stays identical across ranks under any local condition.
    const bool local_reuse = !force_refresh && gate <= config_.threshold;
    bool global_refresh = force_refresh || !local_reuse;
    if (!sync_groups_.empty()) {
      // Any rank requesting refresh forces every rank to refresh, keeping the
      // DiT collective order identical across ranks.
      int32_t flag = global_refresh ? 1 : 0;
      for (ProcessGroup* group : sync_groups_) {
        torch::Tensor tensor = torch::tensor({static_cast<float>(flag)},
                                             options_.dtype(torch::kFloat32));
        group->allreduce(tensor);
        flag = (flag > 0 || tensor.item<float>() > 0.5f) ? 1 : 0;
      }
      global_refresh = flag > 0;
    }
    if (global_refresh) {
      decision.refresh = true;
      if (!force_refresh) {
        decision.reason = local_reuse ? "rank_sync" : "spectral_gate";
      }
      // force_refresh keeps its anomaly reason for diagnostics.
    } else {
      decision.refresh = false;
      decision.reason = "spectral_gate";
    }
    update_peak_cache();
    return decision;
  }

  // after_step: advances the velocity history (refresh only) or runs SGVE
  // (reuse), and computes the RAIC pending correction when a reuse segment
  // ends at a refresh step. All velocity tensors are generated suffix rows.
  struct AfterStepResult {
    torch::Tensor video_velocity;
    torch::Tensor audio_velocity;
    bool correction_ready = false;
  };

  AfterStepResult after_step(int64_t step,
                             bool refresh,
                             const std::optional<torch::Tensor>& true_video,
                             const std::optional<torch::Tensor>& true_audio,
                             const std::optional<torch::Tensor>& state_video,
                             const std::optional<torch::Tensor>& state_audio,
                             double t_video_k,
                             double t_audio_k) {
    AfterStepResult result;
    if (!config_.enabled) {
      CHECK(true_video.has_value() && true_audio.has_value())
          << "native path requires true velocities";
      result.video_velocity = *true_video;
      result.audio_velocity = *true_audio;
      return result;
    }
    if (refresh) {
      CHECK(true_video.has_value() && true_audio.has_value())
          << "refresh branch requires true velocities";
      if (reuse_steps_ > 0) {
        CHECK(reuse_integral_video_.has_value() &&
              reuse_integral_audio_.has_value());
        torch::Tensor correction_v =
            ((*true_video + *reuse_start_velocity_video_) *
                 (0.5 * reuse_dt_video_) -
             *reuse_integral_video_) *
            kRaicGain;
        torch::Tensor correction_a =
            ((*true_audio + *reuse_start_velocity_audio_) *
                 (0.5 * reuse_dt_audio_) -
             *reuse_integral_audio_) *
            kRaicGain;
        if (tensor_all_finite(correction_v)) {
          pending_correction_video_ = correction_v;
          result.correction_ready = true;
        } else {
          error_ = true;
          pending_correction_video_ = std::nullopt;
          LOG(ERROR) << "Diffusion Acceleration RAIC video correction is not "
                        "finite, dropping it";
        }
        if (tensor_all_finite(correction_a)) {
          pending_correction_audio_ = correction_a;
        } else {
          error_ = true;
          pending_correction_audio_ = std::nullopt;
          LOG(ERROR) << "Diffusion Acceleration RAIC audio correction is not "
                        "finite, dropping it";
        }
      } else {
        pending_correction_video_ = std::nullopt;
        pending_correction_audio_ = std::nullopt;
      }
      // Only true forward velocities enter the history.
      push_history(step,
                   t_video_k,
                   t_audio_k,
                   *true_video,
                   *true_audio,
                   state_video,
                   state_audio);
      if (cur_spectrum_.has_value()) {
        ref_spectrum_ = cur_spectrum_->clone();
      } else {
        ref_spectrum_ = std::nullopt;
      }
      reuse_steps_ = 0;
      reuse_dt_video_ = 0.0;
      reuse_dt_audio_ = 0.0;
      reuse_integral_video_ = std::nullopt;
      reuse_integral_audio_ = std::nullopt;
      reuse_start_velocity_video_ = std::nullopt;
      reuse_start_velocity_audio_ = std::nullopt;
      cur_spectrum_ = std::nullopt;
      ++refresh_count_;
      update_peak_cache();
      result.video_velocity = *true_video;
      result.audio_velocity = *true_audio;
      return result;
    }

    // Reuse branch: zero-order hold of the latest refresh velocity.
    std::optional<torch::Tensor> v_video =
        estimate_velocity(t_video_k, /*audio=*/false);
    std::optional<torch::Tensor> v_audio =
        estimate_velocity(t_audio_k, /*audio=*/true);
    // Reuse is only entered after the gate confirmed a ready history, so this
    // is an invariant violation rather than a fallback condition: fail fast
    // instead of continuing with fabricated (zero) velocities.
    CHECK(v_video.has_value() && v_audio.has_value())
        << "Diffusion Acceleration SGVE failed after readiness check at step "
        << step;
    const double dt_video = t_video_[step + 1] - t_video_[step];
    const double dt_audio = t_audio_[step + 1] - t_audio_[step];
    if (!reuse_integral_video_.has_value()) {
      reuse_integral_video_ =
          torch::zeros_like(*v_video, options_.dtype(torch::kFloat32));
      reuse_start_velocity_video_ = v_video->clone();
    }
    if (!reuse_integral_audio_.has_value()) {
      reuse_integral_audio_ =
          torch::zeros_like(*v_audio, options_.dtype(torch::kFloat32));
      reuse_start_velocity_audio_ = v_audio->clone();
    }
    *reuse_integral_video_ = *reuse_integral_video_ + *v_video * dt_video;
    *reuse_integral_audio_ = *reuse_integral_audio_ + *v_audio * dt_audio;
    reuse_dt_video_ += dt_video;
    reuse_dt_audio_ += dt_audio;
    ++reuse_steps_;
    ++reuse_count_;
    update_peak_cache();
    result.video_velocity = *v_video;
    result.audio_velocity = *v_audio;
    return result;
  }

  // scheduler_step: advances the generated suffix rows with the native
  // scheduler. Condition rows are preserved untouched. The reuse branch must
  // still advance the schedule for both modalities.
  template <typename Scheduler>
  torch::Tensor scheduler_step(int64_t step,
                               torch::Tensor rows,
                               const torch::Tensor& velocity,
                               const torch::Tensor& timestep,
                               int64_t condition_rows,
                               Scheduler& scheduler) {
    (void)step;
    if (condition_rows > 0) {
      torch::Tensor generated = rows.slice(1, condition_rows);
      torch::Tensor stepped = scheduler.step(velocity, timestep, generated);
      generated.copy_(stepped);
      return rows;
    }
    return scheduler.step(velocity, timestep, rows);
  }

  // apply_correction: adds the pending RAIC correction to the generated
  // suffix rows after both schedulers have run, then clears segment state.
  void apply_correction(int64_t step,
                        torch::Tensor& video_rows,
                        torch::Tensor& audio_rows) {
    (void)step;
    if (!config_.enabled) {
      return;
    }
    const bool had_correction = pending_correction_video_.has_value() ||
                                pending_correction_audio_.has_value();
    if (pending_correction_video_.has_value()) {
      torch::Tensor generated =
          generated_slice(video_rows, condition_video_rows_);
      generated.add_(*pending_correction_video_);
    }
    if (pending_correction_audio_.has_value()) {
      torch::Tensor generated =
          generated_slice(audio_rows, condition_audio_rows_);
      generated.add_(*pending_correction_audio_);
    }
    pending_correction_video_ = std::nullopt;
    pending_correction_audio_ = std::nullopt;
    if (had_correction) {
      reuse_integral_video_ = std::nullopt;
      reuse_integral_audio_ = std::nullopt;
      reuse_dt_video_ = 0.0;
      reuse_dt_audio_ = 0.0;
    }
  }

  // verify_step: checks both schedulers advanced in lock-step with the
  // trajectory step index.
  bool verify_step(int64_t step,
                   int64_t video_scheduler_index,
                   int64_t audio_scheduler_index) {
    if (!config_.enabled) {
      return true;
    }
    const int64_t expected = step + 1;
    if (video_scheduler_index != expected ||
        audio_scheduler_index != expected) {
      error_ = true;
      LOG(ERROR) << "Diffusion Acceleration scheduler step mismatch at step "
                 << step << ": expected " << expected
                 << ", video=" << video_scheduler_index
                 << ", audio=" << audio_scheduler_index;
      return false;
    }
    return true;
  }

  void record_log(int64_t step,
                  bool refresh,
                  const std::string& reason,
                  double gate_score,
                  double spectral_change,
                  bool correction_applied,
                  double video_t,
                  double audio_t,
                  double gate_ms = 0.0,
                  double forward_ms = 0.0,
                  double step_ms = 0.0) {
    if (!config_.enabled) {
      return;
    }
    DiffusionAccelerationStepLog entry;
    entry.step = step;
    entry.refresh = refresh;
    entry.reason = reason;
    entry.gate_score = gate_score;
    entry.spectral_change = spectral_change;
    entry.correction_applied = correction_applied;
    entry.video_t = video_t;
    entry.audio_t = audio_t;
    entry.gate_ms = gate_ms;
    entry.forward_ms = forward_ms;
    entry.step_ms = step_ms;
    if (config_.debug_log) {
      LOG(INFO) << "[DA] step=" << step
                << " branch=" << (refresh ? "refresh" : "reuse")
                << " reason=" << reason << " gate=" << gate_score
                << " spectral=" << spectral_change
                << " corr=" << correction_applied << " t_v=" << video_t
                << " t_a=" << audio_t << " gate_ms=" << gate_ms
                << " fwd_ms=" << forward_ms << " step_ms=" << step_ms;
    }
    logs_.push_back(std::move(entry));
  }

  // reset: releases cache and temporary tensors. Idempotent; never touches
  // another request's state because every instance is per-request.
  void reset() {
    if (!initialized_) {
      return;
    }
    if (config_.enabled && !logs_.empty()) {
      double total_step_ms = 0.0;
      double total_forward_ms = 0.0;
      for (const auto& entry : logs_) {
        total_step_ms += entry.step_ms;
        total_forward_ms += entry.forward_ms;
      }
      update_peak_cache();
      LOG(INFO) << "[DA] request=" << request_id_ << " steps=" << logs_.size()
                << " refresh=" << refresh_count_ << " reuse=" << reuse_count_
                << " error=" << error_ << " total_step_ms=" << total_step_ms
                << " total_forward_ms=" << total_forward_ms
                << " cache_bytes_peak=" << peak_cache_bytes_;
    }
    history_.clear();
    ref_spectrum_ = std::nullopt;
    cur_spectrum_ = std::nullopt;
    prev_probe_ = std::nullopt;
    pending_correction_video_ = std::nullopt;
    pending_correction_audio_ = std::nullopt;
    reuse_integral_video_ = std::nullopt;
    reuse_integral_audio_ = std::nullopt;
    reuse_start_velocity_video_ = std::nullopt;
    reuse_start_velocity_audio_ = std::nullopt;
    reuse_steps_ = 0;
    reuse_dt_video_ = 0.0;
    reuse_dt_audio_ = 0.0;
    peak_cache_bytes_ = 0;
    logs_.clear();
    sync_groups_.clear();
    initialized_ = false;
  }

  const std::vector<DiffusionAccelerationStepLog>& step_log() const {
    return logs_;
  }
  int64_t refresh_count() const { return refresh_count_; }
  int64_t reuse_count() const { return reuse_count_; }
  bool error() const { return error_; }
  bool has_cache() const {
    return ref_spectrum_.has_value() || !history_.empty();
  }

 private:
  struct RefreshRecord {
    int64_t step = 0;
    double t_video = 0.0;
    double t_audio = 0.0;
    torch::Tensor v_video;
    torch::Tensor v_audio;
    torch::Tensor x_video;
    torch::Tensor x_audio;
    torch::Tensor v_probe_video;
  };

  static torch::Tensor build_probe_basis(int64_t src_size);
  static torch::Tensor build_spectral_weights();

  static bool tensor_all_finite(const torch::Tensor& tensor) {
    return torch::isfinite(tensor).all().item<bool>();
  }

  static torch::Tensor generated_slice(const torch::Tensor& rows,
                                       int64_t condition_rows) {
    if (condition_rows <= 0) {
      return rows;
    }
    return rows.slice(1, condition_rows);
  }

  std::optional<torch::Tensor> build_video_probe(
      const torch::Tensor& video_rows_gen) const {
    if (!video_rows_gen.defined() ||
        (video_rows_gen.dim() != 2 && video_rows_gen.dim() != 3)) {
      return std::nullopt;
    }
    torch::Tensor rows = video_rows_gen;
    if (rows.dim() == 3) {
      CHECK_EQ(rows.size(0), 1) << "MiniMax-H3 probe expects batch=1";
      rows = rows.select(0, 0);
    }
    const int64_t frames = spatial_grid_[0];
    const int64_t grid_h = spatial_grid_[1];
    const int64_t grid_w = spatial_grid_[2];
    const int64_t tokens = rows.size(0);
    const int64_t dim = rows.size(1);
    if (tokens != frames * grid_h * grid_w || dim <= 0) {
      return std::nullopt;
    }
    torch::Tensor x = rows.to(torch::kFloat32)
                          .reshape({frames, grid_h, grid_w, dim})
                          .mean({-1});
    if (!tensor_all_finite(x)) {
      return std::nullopt;
    }
    // [F, gh, gw] -> [F, grid, gw] -> [F, grid, grid] (per-frame signed DCT)
    torch::Tensor tmp = torch::matmul(basis_h_, x);
    torch::Tensor spec = torch::matmul(tmp, basis_w_.transpose(0, 1));
    if (!tensor_all_finite(spec)) {
      return std::nullopt;
    }
    return spec;
  }

  double spectral_change(const torch::Tensor& probe,
                         const torch::Tensor& reference) const {
    if (probe.sizes() != reference.sizes()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    torch::Tensor weights = spectral_weights_;
    while (weights.dim() < probe.dim()) {
      weights = weights.unsqueeze(0);
    }
    torch::Tensor diff = probe - reference;
    double numerator = (weights * diff * diff).sum().item<double>();
    double denominator = (weights * reference * reference).sum().item<double>();
    if (!std::isfinite(numerator) || !std::isfinite(denominator)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return std::sqrt(numerator / (denominator + kEps));
  }

  bool history_ready(double t_video_k, double t_audio_k) const {
    if (history_.size() < kMinRefreshHistory) {
      return false;
    }
    const RefreshRecord& a = history_[history_.size() - 2];
    const RefreshRecord& b = history_.back();
    if (!(std::abs(b.t_video - a.t_video) > kEps) ||
        !(std::abs(b.t_audio - a.t_audio) > kEps)) {
      return false;
    }
    if (t_video_k < b.t_video - kEps || t_audio_k < b.t_audio - kEps) {
      return false;
    }
    if (!std::isfinite(t_video_k) || !std::isfinite(t_audio_k)) {
      return false;
    }
    if (!tensor_all_finite(b.v_video) || !tensor_all_finite(b.v_audio) ||
        !tensor_all_finite(a.v_video) || !tensor_all_finite(a.v_audio) ||
        !b.v_probe_video.defined() || !a.v_probe_video.defined()) {
      return false;
    }
    return true;
  }

  std::optional<torch::Tensor> estimate_velocity(double t_cur,
                                                 bool audio) const {
    if (history_.size() < 2) {
      return std::nullopt;
    }
    const RefreshRecord& b = history_.back();
    const double t_b = audio ? b.t_audio : b.t_video;
    if (!std::isfinite(t_cur) || t_cur < t_b - kEps) {
      return std::nullopt;
    }
    const torch::Tensor& vb = audio ? b.v_audio : b.v_video;
    if (!vb.defined() || !tensor_all_finite(vb)) {
      return std::nullopt;
    }
    return vb;
  }

  void push_history(int64_t step,
                    double t_video_k,
                    double t_audio_k,
                    const torch::Tensor& v_video,
                    const torch::Tensor& v_audio,
                    const std::optional<torch::Tensor>& x_video,
                    const std::optional<torch::Tensor>& x_audio) {
    if (!std::isfinite(t_video_k) || !std::isfinite(t_audio_k)) {
      return;
    }
    if (!tensor_all_finite(v_video) || !tensor_all_finite(v_audio)) {
      return;
    }
    RefreshRecord record;
    record.step = step;
    record.t_video = t_video_k;
    record.t_audio = t_audio_k;
    record.v_video = v_video.detach().clone();
    record.v_audio = v_audio.detach().clone();
    if (auto vp = build_video_probe(v_video); vp.has_value()) {
      record.v_probe_video = vp->clone();
    }
    if (x_video.has_value() && x_video->defined()) {
      record.x_video = x_video->detach().clone();
    }
    if (x_audio.has_value() && x_audio->defined()) {
      record.x_audio = x_audio->detach().clone();
    }
    history_.push_back(std::move(record));
    while (history_.size() > kMaxRefreshHistory) {
      history_.erase(history_.begin());
    }
  }

  static int64_t tensor_bytes(const std::optional<torch::Tensor>& tensor) {
    return tensor.has_value() && tensor->defined()
               ? tensor->numel() * tensor->element_size()
               : 0;
  }

  int64_t cache_bytes_now() const {
    int64_t bytes = 0;
    for (const auto& rec : history_) {
      bytes += rec.v_video.defined()
                   ? rec.v_video.numel() * rec.v_video.element_size()
                   : 0;
      bytes += rec.v_audio.defined()
                   ? rec.v_audio.numel() * rec.v_audio.element_size()
                   : 0;
      bytes += rec.x_video.defined()
                   ? rec.x_video.numel() * rec.x_video.element_size()
                   : 0;
      bytes += rec.x_audio.defined()
                   ? rec.x_audio.numel() * rec.x_audio.element_size()
                   : 0;
      bytes +=
          rec.v_probe_video.defined()
              ? rec.v_probe_video.numel() * rec.v_probe_video.element_size()
              : 0;
    }
    bytes += tensor_bytes(ref_spectrum_) + tensor_bytes(cur_spectrum_) +
             tensor_bytes(prev_probe_) +
             tensor_bytes(pending_correction_video_) +
             tensor_bytes(pending_correction_audio_) +
             tensor_bytes(reuse_integral_video_) +
             tensor_bytes(reuse_integral_audio_) +
             tensor_bytes(reuse_start_velocity_video_) +
             tensor_bytes(reuse_start_velocity_audio_);
    return bytes;
  }

  void update_peak_cache() {
    const int64_t bytes = cache_bytes_now();
    if (bytes > peak_cache_bytes_) {
      peak_cache_bytes_ = bytes;
    }
  }

  DiffusionAccelerationConfig config_;
  std::string request_id_;
  std::vector<double> t_video_;
  std::vector<double> t_audio_;
  int64_t condition_video_rows_ = 0;
  int64_t condition_audio_rows_ = 0;
  std::array<int64_t, 3> spatial_grid_{0, 0, 0};
  torch::TensorOptions options_;
  std::vector<ProcessGroup*> sync_groups_;

  // Algorithm cache (allocated only when enabled).
  std::vector<RefreshRecord> history_;
  std::optional<torch::Tensor> ref_spectrum_;
  std::optional<torch::Tensor> cur_spectrum_;
  std::optional<torch::Tensor> prev_probe_;
  std::optional<torch::Tensor> pending_correction_video_;
  std::optional<torch::Tensor> pending_correction_audio_;
  std::optional<torch::Tensor> reuse_integral_video_;
  std::optional<torch::Tensor> reuse_integral_audio_;
  std::optional<torch::Tensor> reuse_start_velocity_video_;
  std::optional<torch::Tensor> reuse_start_velocity_audio_;
  int64_t reuse_steps_ = 0;
  double reuse_dt_video_ = 0.0;
  double reuse_dt_audio_ = 0.0;
  int64_t peak_cache_bytes_ = 0;
  torch::Tensor basis_h_;
  torch::Tensor basis_w_;
  torch::Tensor spectral_weights_;
  std::vector<DiffusionAccelerationStepLog> logs_;
  int64_t refresh_count_ = 0;
  int64_t reuse_count_ = 0;
  bool error_ = false;
  bool initialized_ = false;
};

// Orthonormal DCT-II matrix multiplied by the average pooling matrix:
// [grid, src]. Built on CPU once per request then moved to the device.
inline torch::Tensor DiffusionAccelerationStrategy::build_probe_basis(
    int64_t src_size) {
  const int64_t grid = kSpectralGrid;
  const torch::TensorOptions fp64_options =
      torch::TensorOptions().dtype(torch::kFloat64);
  torch::Tensor pool = torch::zeros({grid, src_size}, fp64_options);
  for (int64_t d = 0; d < grid; ++d) {
    int64_t start = (d * src_size) / grid;
    int64_t end = ((d + 1) * src_size) / grid;
    if (end <= start) {
      end = std::min(src_size, start + 1);
    }
    pool[d].slice(0, start, end).fill_(1.0 / static_cast<double>(end - start));
  }
  torch::Tensor dct = torch::zeros({grid, grid}, fp64_options);
  auto dct_accessor = dct.accessor<double, 2>();
  const double pi = 3.14159265358979323846;
  for (int64_t k = 0; k < grid; ++k) {
    const double scale =
        std::sqrt((k == 0 ? 1.0 : 2.0) / static_cast<double>(grid));
    for (int64_t i = 0; i < grid; ++i) {
      dct_accessor[k][i] =
          std::cos(pi * (i + 0.5) * k / static_cast<double>(grid)) * scale;
    }
  }
  return torch::matmul(dct, pool).to(torch::kFloat32);
}

inline torch::Tensor DiffusionAccelerationStrategy::build_spectral_weights() {
  torch::Tensor weights =
      torch::zeros({kSpectralGrid, kSpectralGrid},
                   torch::TensorOptions().dtype(torch::kFloat32));
  auto accessor = weights.accessor<float, 2>();
  for (int64_t u = 0; u < kSpectralGrid; ++u) {
    for (int64_t v = 0; v < kSpectralGrid; ++v) {
      accessor[u][v] = static_cast<float>(1 + u + v);
    }
  }
  return weights;
}

}  // namespace xllm

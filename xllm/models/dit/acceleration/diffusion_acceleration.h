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

#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace xllm {

// Tuning constants of the spectral-gated diffusion acceleration strategy.
// Spectral gate: relative weighted high-frequency spectral change between the
// current generated video state and the last refreshed reference state.
inline constexpr double kDiTAccelerationDefaultSpectralThreshold = 0.3;
inline constexpr double kDiTAccelerationDefaultSpectralPower = 3.0;
// Maximum number of consecutive DiT reuses between two refreshes.
inline constexpr int64_t kDiTAccelerationDefaultMaxReuseSteps = 4;
// Damping factor applied to the secant velocity extrapolation (SGVE).
inline constexpr double kDiTAccelerationSecantDamping = 0.5;
// Upper bound of the extrapolation ratio (t - t_b) / (t_b - t_a).
inline constexpr double kDiTAccelerationMaxTimeStepRatio = 8.0;
// Minimum absolute time delta treated as a valid integration interval.
inline constexpr double kDiTAccelerationMinTimeDelta = 1e-9;
// Guard for the normalized spectral energy denominator.
inline constexpr double kDiTAccelerationEnergyEps = 1e-12;
// Upper bound of accepted max_reuse_steps to reject absurd configurations.
inline constexpr int64_t kDiTAccelerationMaxReuseStepsLimit = 1024;

enum class DiTAccelerationBranch : int8_t {
  kRefresh = 0,
  kReuse = 1,
};

enum class DiTAccelerationTrigger : int8_t {
  kDisabled = 0,
  kCacheNotReady,
  kInsufficientHistory,
  kSpectralChanged,
  kGateInvalid,
  kStateInvalid,
  kTimeIntervalInvalid,
  kEstimateInvalid,
  kMaxReuseReached,
  kParallelFallback,
  kReuseAccepted,
};

const char* toString(DiTAccelerationBranch branch);
const char* toString(DiTAccelerationTrigger trigger);

// User facing configuration of the acceleration strategy. The defaults match
// the recommended production settings.
struct DiTAccelerationConfig {
  bool enabled = false;
  double spectral_threshold = kDiTAccelerationDefaultSpectralThreshold;
  double spectral_power = kDiTAccelerationDefaultSpectralPower;
  int64_t max_reuse_steps = kDiTAccelerationDefaultMaxReuseSteps;
  // Optional JSONL path receiving the per-request step log when the request
  // finishes. Empty disables file output; the in-memory log stays available.
  std::string step_log_path;
};

struct DiTAccelerationValidationResult {
  bool ok = true;
  std::string error;
};

// Spatial layout (frames, height, width in patchified latent units) of the
// generated video rows used by the spectral gate. Condition rows, text rows
// and audio rows are excluded from the gate.
struct DiTAccelerationSpatialGrid {
  int64_t frames = 0;
  int64_t height = 0;
  int64_t width = 0;
};

struct DiTAccelerationRequestConfig {
  std::string request_id;
  DiTAccelerationConfig config;
  // Sampling positions t = 1 - sigma of both directions. Length must equal
  // num_steps + 1 so that t_{k} and t_{k+1} are both available for every step.
  torch::Tensor video_times;
  torch::Tensor audio_times;
  int64_t num_condition_video_rows = 0;
  int64_t num_condition_audio_rows = 0;
  DiTAccelerationSpatialGrid video_spatial_grid;
};

// Collective decision abstraction. The pipeline injects an implementation
// backed by sp_group / cfg_group / tp_group; tests may inject a fake.
class DiTAccelerationDecisionSync {
 public:
  virtual ~DiTAccelerationDecisionSync() = default;
  // Must be called on every participating rank at every step. Returns true if
  // any rank requires a refresh, so all ranks run the DiT forward together.
  virtual bool any_refresh(bool local_refresh) = 0;
};

// Forward callback executing the DiT transformer for the current step and
// returning the full (condition + generated) video/audio velocity rows.
using DiTAccelerationForwardFn =
    std::function<std::pair<torch::Tensor, torch::Tensor>()>;

// Advances the generated rows of one modality with the native scheduler.
using DiTAccelerationModalityStepFn =
    std::function<void(torch::Tensor& rows, const torch::Tensor& velocity)>;

struct DiTAccelerationBeforeStepResult {
  bool ok = true;
  std::string error;
  DiTAccelerationBranch branch = DiTAccelerationBranch::kRefresh;
  DiTAccelerationTrigger trigger = DiTAccelerationTrigger::kDisabled;
  bool parallel_fallback = false;
  bool gate_computed = false;
  bool gate_valid = false;
  double gate_value = 0.0;
  double video_time = 0.0;
  double audio_time = 0.0;
  int64_t consecutive_reuse = 0;
  bool video_state_sanitized = false;
  bool audio_state_sanitized = false;
  // Generated-suffix velocities: true DiT velocity on refresh, SGVE estimate
  // on reuse.
  torch::Tensor video_velocity;
  torch::Tensor audio_velocity;
  double gate_ms = 0.0;
  double sync_ms = 0.0;
  double dit_ms = 0.0;
  double before_step_ms = 0.0;
};

struct DiTAccelerationAfterStepResult {
  bool ok = true;
  std::string error;
  DiTAccelerationBranch branch = DiTAccelerationBranch::kRefresh;
  DiTAccelerationTrigger trigger = DiTAccelerationTrigger::kDisabled;
  bool video_velocity_valid = true;
  bool audio_velocity_valid = true;
  bool video_correction_pending = false;
  bool audio_correction_pending = false;
  bool state_invalid = false;
  // Sanitized velocities handed to the native scheduler. Never contain NaN or
  // Inf even when the DiT output did.
  torch::Tensor video_velocity;
  torch::Tensor audio_velocity;
  double after_step_ms = 0.0;
};

struct DiTAccelerationSchedulerStepResult {
  bool ok = true;
  std::string error;
  int64_t step = 0;
  int64_t video_cursor = 0;
  int64_t audio_cursor = 0;
  double video_dt = 0.0;
  double audio_dt = 0.0;
  bool time_valid = true;
  double scheduler_ms = 0.0;
};

struct DiTAccelerationCorrectionResult {
  bool ok = true;
  std::string error;
  bool video_correction_applied = false;
  bool audio_correction_applied = false;
  double video_correction_norm = 0.0;
  double audio_correction_norm = 0.0;
  double correction_ms = 0.0;
};

struct DiTAccelerationVerifyResult {
  bool ok = true;
  std::string error;
  int64_t expected_step = 0;
  int64_t video_cursor = 0;
  int64_t audio_cursor = 0;
  double verify_ms = 0.0;
};

struct DiTAccelerationStepLog {
  int64_t step = 0;
  std::string request_id;
  int32_t rank = 0;
  DiTAccelerationBranch branch = DiTAccelerationBranch::kRefresh;
  DiTAccelerationTrigger trigger = DiTAccelerationTrigger::kDisabled;
  bool parallel_fallback = false;
  bool gate_computed = false;
  bool gate_valid = false;
  double gate_value = 0.0;
  double video_sampling_time = 0.0;
  double audio_sampling_time = 0.0;
  int64_t reuse_run_length = 0;
  bool video_state_sanitized = false;
  bool audio_state_sanitized = false;
  bool video_velocity_valid = true;
  bool audio_velocity_valid = true;
  bool video_correction_applied = false;
  bool audio_correction_applied = false;
  double video_correction_norm = 0.0;
  double audio_correction_norm = 0.0;
  double before_step_ms = 0.0;
  double gate_ms = 0.0;
  double sync_ms = 0.0;
  double dit_ms = 0.0;
  double after_step_ms = 0.0;
  double scheduler_ms = 0.0;
  double correction_ms = 0.0;
  double verify_ms = 0.0;
};

class DiffusionAccelerationStrategy;

// Per-request acceleration state. Holds all request scoped caches: spectral
// gate reference/weights, true refresh history for both directions, pending
// RAIC corrections, integration state and the inspectable step log.
class DiTAccelerationRequestContext final {
 public:
  const std::string& request_id() const { return request_id_; }
  const DiTAccelerationConfig& config() const { return config_; }
  bool enabled() const { return config_.enabled; }
  int64_t num_steps() const { return num_steps_; }
  int64_t refresh_count() const { return refresh_count_; }
  int64_t reuse_count() const { return reuse_count_; }
  int64_t correction_count() const { return correction_count_; }
  int64_t reset_count() const { return reset_count_; }
  bool has_cached_state() const;
  const std::vector<double>& video_times() const { return video_times_; }
  const std::vector<double>& audio_times() const { return audio_times_; }
  const std::vector<DiTAccelerationStepLog>& step_log() const {
    return step_log_;
  }

 private:
  friend class DiffusionAccelerationStrategy;

  struct HistoryEntry {
    bool valid = false;
    double time = 0.0;
    torch::Tensor state;
    torch::Tensor velocity;
  };

  explicit DiTAccelerationRequestContext(DiTAccelerationRequestConfig request);

  void clear_request_cache();
  void push_history(HistoryEntry history[2],
                    int64_t& history_count,
                    double time,
                    const torch::Tensor& state,
                    const torch::Tensor& velocity);

  std::string request_id_;
  DiTAccelerationConfig config_;
  std::vector<double> video_times_;
  std::vector<double> audio_times_;
  int64_t num_steps_ = 0;
  int64_t num_condition_video_rows_ = 0;
  int64_t num_condition_audio_rows_ = 0;
  DiTAccelerationSpatialGrid video_spatial_grid_;

  // Latent shapes observed on the first step of the request.
  int64_t video_gen_rows_ = 0;
  int64_t video_feature_dim_ = 0;
  int64_t audio_gen_rows_ = 0;
  int64_t audio_feature_dim_ = 0;

  // Spectral gate cache.
  bool gate_weights_ready_ = false;
  torch::Tensor gate_weights_;
  bool gate_reference_ready_ = false;
  torch::Tensor gate_reference_;
  double gate_reference_energy_ = 0.0;

  // True refresh history for each direction (slot 0 older, slot 1 newer).
  HistoryEntry video_history_[2];
  int64_t video_history_count_ = 0;
  HistoryEntry audio_history_[2];
  int64_t audio_history_count_ = 0;

  // Last finite true velocities used to sanitize invalid DiT outputs.
  bool has_last_valid_video_velocity_ = false;
  torch::Tensor last_valid_video_velocity_;
  bool has_last_valid_audio_velocity_ = false;
  torch::Tensor last_valid_audio_velocity_;

  // Pending RAIC corrections for both directions.
  torch::Tensor pending_video_correction_;
  torch::Tensor pending_audio_correction_;

  // Integration state of the current reuse segment.
  int64_t segment_start_step_ = 0;
  bool segment_time_valid_ = true;
  double segment_video_dt_integral_ = 0.0;
  double segment_audio_dt_integral_ = 0.0;
  torch::Tensor segment_video_dv_integral_;
  torch::Tensor segment_audio_dv_integral_;

  bool needs_refresh_ = false;
  int64_t reuse_in_segment_ = 0;
  int64_t video_cursor_ = 0;
  int64_t audio_cursor_ = 0;

  int64_t refresh_count_ = 0;
  int64_t reuse_count_ = 0;
  int64_t correction_count_ = 0;
  int64_t reset_count_ = 0;

  bool staging_active_ = false;
  DiTAccelerationStepLog staging_log_;
  int64_t staging_consecutive_reuse_ = 0;
  bool staging_video_state_sanitized_ = false;
  bool staging_audio_state_sanitized_ = false;
  bool staging_video_velocity_valid_ = true;
  bool staging_audio_velocity_valid_ = true;
  bool staging_video_correction_applied_ = false;
  bool staging_audio_correction_applied_ = false;
  double staging_video_correction_norm_ = 0.0;
  double staging_audio_correction_norm_ = 0.0;

  std::vector<DiTAccelerationStepLog> step_log_;
};

// Toggleable inference acceleration strategy for the MiniMax-H3 joint
// denoising loop. Implements the fixed stage order
//   before_step -> after_step -> scheduler_step -> apply_correction ->
//   verify_step
// with spectral-gated DiT refresh, damped secant velocity extrapolation (SGVE)
// on reuse steps and trapezoidal refresh-anchored integration correction
// (RAIC) on refresh after a reuse segment.
class DiffusionAccelerationStrategy final {
 public:
  explicit DiffusionAccelerationStrategy(
      std::shared_ptr<DiTAccelerationDecisionSync> sync = nullptr,
      int32_t rank = 0);

  DiTAccelerationValidationResult validate_config(
      const DiTAccelerationConfig& config) const;

  DiTAccelerationValidationResult initialize(
      const DiTAccelerationRequestConfig& request,
      std::unique_ptr<DiTAccelerationRequestContext>* context) const;

  DiTAccelerationBeforeStepResult before_step(
      DiTAccelerationRequestContext& context,
      const torch::Tensor& video_rows,
      const torch::Tensor& audio_rows,
      int64_t step,
      const DiTAccelerationForwardFn& forward_fn);

  DiTAccelerationAfterStepResult after_step(
      DiTAccelerationRequestContext& context,
      const torch::Tensor& video_rows,
      const torch::Tensor& audio_rows,
      const torch::Tensor& video_velocity,
      const torch::Tensor& audio_velocity,
      const DiTAccelerationBeforeStepResult& before,
      int64_t step);

  DiTAccelerationSchedulerStepResult scheduler_step(
      DiTAccelerationRequestContext& context,
      torch::Tensor& video_rows,
      torch::Tensor& audio_rows,
      const torch::Tensor& video_velocity,
      const torch::Tensor& audio_velocity,
      int64_t step,
      const DiTAccelerationModalityStepFn& video_step_fn,
      const DiTAccelerationModalityStepFn& audio_step_fn);

  DiTAccelerationCorrectionResult apply_correction(
      DiTAccelerationRequestContext& context,
      torch::Tensor& video_rows,
      torch::Tensor& audio_rows,
      int64_t step);

  DiTAccelerationVerifyResult verify_step(
      DiTAccelerationRequestContext& context,
      int64_t expected_step);

  void reset(DiTAccelerationRequestContext& context) const;

 private:
  std::shared_ptr<DiTAccelerationDecisionSync> sync_;
  int32_t rank_ = 0;
};

std::string serialize_step_log_json(
    const DiTAccelerationRequestContext& context);

bool append_step_log_jsonl(const DiTAccelerationRequestContext& context,
                           const std::string& path,
                           std::string* error);

}  // namespace xllm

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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace xllm {
namespace {

double now_seconds() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

double elapsed_ms(double start_seconds) {
  return (now_seconds() - start_seconds) * 1000.0;
}

bool all_finite(const torch::Tensor& tensor) {
  return tensor.defined() && tensor.numel() > 0 &&
         torch::isfinite(tensor).all().item<bool>();
}

torch::Tensor generated_slice(const torch::Tensor& rows,
                              int64_t num_condition_rows) {
  if (num_condition_rows > 0) {
    return rows.slice(/*dim=*/1, num_condition_rows);
  }
  return rows;
}

// Replaces non-finite entries of the generated rows with zeros in place. The
// condition rows are never modified. Returns true when a sanitization occurred.
bool sanitize_generated_rows(const torch::Tensor& rows,
                             int64_t num_condition_rows) {
  torch::Tensor generated = generated_slice(rows, num_condition_rows);
  if (all_finite(generated)) {
    return false;
  }
  torch::Tensor mask = torch::isfinite(generated);
  torch::Tensor sanitized =
      torch::where(mask, generated, torch::zeros_like(generated));
  generated.copy_(sanitized);
  return true;
}

bool parse_times(const torch::Tensor& times,
                 std::vector<double>* values,
                 std::string* error) {
  values->clear();
  if (!times.defined()) {
    if (error != nullptr) {
      *error = "sampling time tensor is not defined";
    }
    return false;
  }
  if (times.dim() != 1) {
    if (error != nullptr) {
      *error = "sampling time tensor must be one-dimensional";
    }
    return false;
  }
  if (times.numel() < 2) {
    if (error != nullptr) {
      *error = "sampling time tensor must contain num_steps + 1 values";
    }
    return false;
  }
  if (!times.is_floating_point()) {
    if (error != nullptr) {
      *error = "sampling time tensor must be floating point";
    }
    return false;
  }
  torch::Tensor cpu_times =
      times.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const int64_t count = cpu_times.numel();
  const double* data = cpu_times.data_ptr<double>();
  values->reserve(static_cast<size_t>(count));
  for (int64_t index = 0; index < count; ++index) {
    const double value = data[index];
    if (!std::isfinite(value)) {
      if (error != nullptr) {
        *error = "sampling time tensor contains NaN or Inf";
      }
      values->clear();
      return false;
    }
    values->push_back(value);
  }
  return true;
}

torch::Tensor make_gate_weights(const DiTAccelerationSpatialGrid& grid,
                                double power) {
  const torch::TensorOptions options =
      torch::TensorOptions().dtype(torch::kFloat64);
  torch::Tensor frames_freq = torch::fft::fftfreq(grid.frames, options);
  torch::Tensor height_freq = torch::fft::fftfreq(grid.height, options);
  torch::Tensor width_freq = torch::fft::rfftfreq(grid.width, options);
  torch::Tensor radial_sq =
      frames_freq.reshape({grid.frames, 1, 1}).square() +
      height_freq.reshape({1, grid.height, 1}).square() +
      width_freq.reshape({1, 1, width_freq.numel()}).square();
  torch::Tensor radial = torch::sqrt(radial_sq);
  // The Nyquist corner of a 3D normalized frequency cube has radius
  // sqrt(3 * 0.5^2); normalizing by it keeps the weights in [0, 1].
  const double max_radius = std::sqrt(0.75);
  torch::Tensor weights = torch::pow(radial / max_radius, power);
  return weights.to(torch::kFloat32).contiguous();
}

double weighted_spectral_energy(const torch::Tensor& abs_squared,
                                const torch::Tensor& weights) {
  // abs_squared: [T, H, Wr, D], weights: [T, H, Wr].
  torch::Tensor energy_per_bin = abs_squared.sum(/*dim=*/-1);
  torch::Tensor weighted = energy_per_bin * weights;
  return weighted.to(torch::kFloat64).sum().item<double>();
}

struct SpectralGateResult {
  bool valid = false;
  double value = 0.0;
};

SpectralGateResult compute_spectral_gate(const torch::Tensor& generated_rows,
                                         const torch::Tensor& weights,
                                         const torch::Tensor& reference,
                                         double reference_energy,
                                         const DiTAccelerationSpatialGrid& grid,
                                         int64_t feature_dim) {
  SpectralGateResult result;
  torch::Tensor current =
      generated_rows.detach()
          .to(torch::kCPU, torch::kFloat32)
          .contiguous()
          .reshape({grid.frames, grid.height, grid.width, feature_dim});
  torch::Tensor diff = current - reference;
  if (!all_finite(diff)) {
    return result;
  }
  const std::vector<int64_t> fft_dims = {0, 1, 2};
  torch::Tensor diff_fft = torch::fft::rfftn(diff, std::nullopt, fft_dims);
  torch::Tensor diff_abs_sq = diff_fft.abs().square();
  const double numerator = weighted_spectral_energy(diff_abs_sq, weights);
  const double denominator = reference_energy + kDiTAccelerationEnergyEps;
  if (!std::isfinite(numerator) || !std::isfinite(denominator) ||
      denominator <= 0.0 || numerator < 0.0) {
    return result;
  }
  const double value = std::sqrt(numerator / denominator);
  if (!std::isfinite(value)) {
    return result;
  }
  result.valid = true;
  result.value = value;
  return result;
}

double compute_reference_energy(const torch::Tensor& reference,
                                const torch::Tensor& weights) {
  const std::vector<int64_t> fft_dims = {0, 1, 2};
  torch::Tensor reference_fft =
      torch::fft::rfftn(reference, std::nullopt, fft_dims);
  return weighted_spectral_energy(reference_fft.abs().square(), weights);
}

// Damped secant velocity extrapolation (SGVE):
//   tau = (t - t_b) / (t_b - t_a)
//   v(t) = v_b + gamma * tau * (v_b - v_a), gamma = 0.5.
// Returns false on invalid time intervals or non-finite estimates.
bool compute_sgve_estimate(const torch::Tensor& state_a,
                           const torch::Tensor& velocity_a,
                           double time_a,
                           const torch::Tensor& state_b,
                           const torch::Tensor& velocity_b,
                           double time_b,
                           double time,
                           torch::Tensor* estimate,
                           bool* time_invalid,
                           bool* estimate_invalid) {
  *time_invalid = false;
  *estimate_invalid = false;
  if (!state_a.defined() || !velocity_a.defined() || !state_b.defined() ||
      !velocity_b.defined()) {
    *estimate_invalid = true;
    return false;
  }
  const double denominator = time_b - time_a;
  if (!std::isfinite(denominator) ||
      std::abs(denominator) <= kDiTAccelerationMinTimeDelta ||
      !std::isfinite(time) || !std::isfinite(time_b) ||
      !std::isfinite(time_a)) {
    *time_invalid = true;
    return false;
  }
  const double tau = (time - time_b) / denominator;
  if (!std::isfinite(tau) || tau < 0.0 ||
      tau > kDiTAccelerationMaxTimeStepRatio) {
    *time_invalid = true;
    return false;
  }
  const double weight = kDiTAccelerationSecantDamping * tau;
  torch::Tensor velocity_a_fp32 = velocity_a.to(torch::kFloat32);
  torch::Tensor velocity_b_fp32 = velocity_b.to(torch::kFloat32);
  torch::Tensor difference = velocity_b_fp32 - velocity_a_fp32;
  torch::Tensor candidate = velocity_b_fp32 + difference * weight;
  if (!all_finite(difference) || !all_finite(candidate)) {
    *estimate_invalid = true;
    return false;
  }
  *estimate = candidate.contiguous();
  return true;
}

enum class SgveFeasibility {
  kOk,
  kTimeInvalid,
  kEstimateInvalid,
};

// Scalar feasibility check used by before_step to decide whether a reuse step
// can be accepted and synchronized across ranks without materializing the
// SGVE estimate. The estimate itself is produced by after_step.
SgveFeasibility check_sgve_feasible(const torch::Tensor& velocity_a,
                                    double time_a,
                                    const torch::Tensor& velocity_b,
                                    double time_b,
                                    double time) {
  if (!velocity_a.defined() || !velocity_b.defined()) {
    return SgveFeasibility::kEstimateInvalid;
  }
  const double denominator = time_b - time_a;
  if (!std::isfinite(denominator) ||
      std::abs(denominator) <= kDiTAccelerationMinTimeDelta ||
      !std::isfinite(time) || !std::isfinite(time_b) ||
      !std::isfinite(time_a)) {
    return SgveFeasibility::kTimeInvalid;
  }
  const double tau = (time - time_b) / denominator;
  if (!std::isfinite(tau) || tau < 0.0 ||
      tau > kDiTAccelerationMaxTimeStepRatio) {
    return SgveFeasibility::kTimeInvalid;
  }
  const double max_a =
      velocity_a.to(torch::kCPU, torch::kFloat32).abs().max().item<double>();
  const double max_b =
      velocity_b.to(torch::kCPU, torch::kFloat32).abs().max().item<double>();
  if (!std::isfinite(max_a) || !std::isfinite(max_b)) {
    return SgveFeasibility::kEstimateInvalid;
  }
  const double max_float =
      static_cast<double>(std::numeric_limits<float>::max());
  // Reject both an overflowing secant difference (velocity_b - velocity_a) and
  // an overflowing final estimate before the reuse decision is synchronized.
  if (!std::isfinite(max_a + max_b) || max_a + max_b > max_float) {
    return SgveFeasibility::kEstimateInvalid;
  }
  const double bound =
      max_b + kDiTAccelerationSecantDamping * tau * (max_a + max_b);
  if (!std::isfinite(bound) || bound > max_float) {
    return SgveFeasibility::kEstimateInvalid;
  }
  return SgveFeasibility::kOk;
}

bool matches_rows(const torch::Tensor& velocity,
                  const torch::Tensor& rows,
                  int64_t condition_rows) {
  if (!velocity.defined() || rows.dim() != 3 || velocity.dim() != 3) {
    return false;
  }
  if (velocity.size(0) != rows.size(0) || velocity.size(2) != rows.size(2)) {
    return false;
  }
  const int64_t expected_rows = rows.size(1) - condition_rows;
  return expected_rows > 0 && velocity.size(1) == expected_rows;
}

bool matches_full_rows(const torch::Tensor& prediction,
                       const torch::Tensor& rows) {
  return prediction.defined() && rows.dim() == 3 && prediction.dim() == 3 &&
         prediction.sizes() == rows.sizes();
}

std::string json_escape(const std::string& input) {
  std::string output;
  output.reserve(input.size() + 8);
  for (const char character : input) {
    switch (character) {
      case '"':
        output += "\\\"";
        break;
      case '\\':
        output += "\\\\";
        break;
      case '\n':
        output += "\\n";
        break;
      case '\r':
        output += "\\r";
        break;
      case '\t':
        output += "\\t";
        break;
      default:
        output += character;
        break;
    }
  }
  return output;
}

void serialize_step_log_entry(const DiTAccelerationStepLog& entry,
                              std::ostringstream* stream) {
  *stream << "{"
          << "\"step\":" << entry.step << ",\"request_id\":\""
          << json_escape(entry.request_id) << "\""
          << ",\"rank\":" << entry.rank << ",\"branch\":\""
          << toString(entry.branch) << "\""
          << ",\"trigger_reason\":\"" << toString(entry.trigger) << "\""
          << ",\"parallel_fallback\":"
          << (entry.parallel_fallback ? "true" : "false")
          << ",\"gate_computed\":" << (entry.gate_computed ? "true" : "false")
          << ",\"gate_valid\":" << (entry.gate_valid ? "true" : "false")
          << ",\"gate_value\":" << entry.gate_value
          << ",\"video_sampling_time\":" << entry.video_sampling_time
          << ",\"audio_sampling_time\":" << entry.audio_sampling_time
          << ",\"reuse_run_length\":" << entry.reuse_run_length
          << ",\"video_state_sanitized\":"
          << (entry.video_state_sanitized ? "true" : "false")
          << ",\"audio_state_sanitized\":"
          << (entry.audio_state_sanitized ? "true" : "false")
          << ",\"video_velocity_valid\":"
          << (entry.video_velocity_valid ? "true" : "false")
          << ",\"audio_velocity_valid\":"
          << (entry.audio_velocity_valid ? "true" : "false")
          << ",\"video_correction_applied\":"
          << (entry.video_correction_applied ? "true" : "false")
          << ",\"audio_correction_applied\":"
          << (entry.audio_correction_applied ? "true" : "false")
          << ",\"video_correction_norm\":" << entry.video_correction_norm
          << ",\"audio_correction_norm\":" << entry.audio_correction_norm
          << ",\"timings_ms\":{"
          << "\"before_step\":" << entry.before_step_ms
          << ",\"gate\":" << entry.gate_ms << ",\"sync\":" << entry.sync_ms
          << ",\"dit\":" << entry.dit_ms
          << ",\"after_step\":" << entry.after_step_ms
          << ",\"scheduler\":" << entry.scheduler_ms
          << ",\"correction\":" << entry.correction_ms
          << ",\"verify\":" << entry.verify_ms << "}"
          << "}";
}

}  // namespace

const char* toString(DiTAccelerationBranch branch) {
  switch (branch) {
    case DiTAccelerationBranch::kRefresh:
      return "refresh";
    case DiTAccelerationBranch::kReuse:
      return "reuse";
  }
  return "unknown";
}

const char* toString(DiTAccelerationTrigger trigger) {
  switch (trigger) {
    case DiTAccelerationTrigger::kDisabled:
      return "disabled";
    case DiTAccelerationTrigger::kCacheNotReady:
      return "cache_not_ready";
    case DiTAccelerationTrigger::kInsufficientHistory:
      return "insufficient_history";
    case DiTAccelerationTrigger::kSpectralChanged:
      return "spectral_changed";
    case DiTAccelerationTrigger::kGateInvalid:
      return "gate_invalid";
    case DiTAccelerationTrigger::kStateInvalid:
      return "state_invalid";
    case DiTAccelerationTrigger::kTimeIntervalInvalid:
      return "time_interval_invalid";
    case DiTAccelerationTrigger::kEstimateInvalid:
      return "estimate_invalid";
    case DiTAccelerationTrigger::kMaxReuseReached:
      return "max_reuse_reached";
    case DiTAccelerationTrigger::kParallelFallback:
      return "parallel_fallback";
    case DiTAccelerationTrigger::kReuseAccepted:
      return "reuse_accepted";
  }
  return "unknown";
}

DiTAccelerationRequestContext::DiTAccelerationRequestContext(
    DiTAccelerationRequestConfig request)
    : request_id_(std::move(request.request_id)),
      config_(std::move(request.config)),
      num_condition_video_rows_(request.num_condition_video_rows),
      num_condition_audio_rows_(request.num_condition_audio_rows),
      video_spatial_grid_(request.video_spatial_grid) {
  std::string ignored_error;
  parse_times(request.video_times, &video_times_, &ignored_error);
  parse_times(request.audio_times, &audio_times_, &ignored_error);
  num_steps_ =
      video_times_.empty() ? 0 : static_cast<int64_t>(video_times_.size()) - 1;
}

void DiTAccelerationRequestContext::clear_request_cache() {
  video_gen_rows_ = 0;
  video_feature_dim_ = 0;
  audio_gen_rows_ = 0;
  audio_feature_dim_ = 0;

  gate_weights_ready_ = false;
  gate_weights_ = torch::Tensor();
  gate_reference_ready_ = false;
  gate_reference_ = torch::Tensor();
  gate_reference_energy_ = 0.0;

  for (int64_t index = 0; index < 2; ++index) {
    video_history_[index] = HistoryEntry();
    audio_history_[index] = HistoryEntry();
  }
  video_history_count_ = 0;
  audio_history_count_ = 0;

  has_last_valid_video_velocity_ = false;
  last_valid_video_velocity_ = torch::Tensor();
  has_last_valid_audio_velocity_ = false;
  last_valid_audio_velocity_ = torch::Tensor();

  pending_video_correction_ = torch::Tensor();
  pending_audio_correction_ = torch::Tensor();

  segment_start_step_ = 0;
  segment_time_valid_ = true;
  segment_video_dt_integral_ = 0.0;
  segment_audio_dt_integral_ = 0.0;

  needs_refresh_ = false;
  reuse_in_segment_ = 0;
  video_cursor_ = 0;
  audio_cursor_ = 0;
}

void DiTAccelerationRequestContext::push_history(
    HistoryEntry history[2],
    int64_t& history_count,
    double time,
    const torch::Tensor& state,
    const torch::Tensor& velocity) {
  history[0] = history[1];
  HistoryEntry entry;
  entry.valid = true;
  entry.time = time;
  entry.state = state;
  entry.velocity = velocity;
  history[1] = entry;
  history_count = std::min<int64_t>(2, history_count + 1);
}

bool DiTAccelerationRequestContext::has_cached_state() const {
  return gate_weights_.defined() || gate_reference_.defined() ||
         video_history_[0].state.defined() ||
         video_history_[1].state.defined() ||
         audio_history_[0].state.defined() ||
         audio_history_[1].state.defined() ||
         last_valid_video_velocity_.defined() ||
         last_valid_audio_velocity_.defined() ||
         pending_video_correction_.defined() ||
         pending_audio_correction_.defined();
}

DiffusionAccelerationStrategy::DiffusionAccelerationStrategy(
    std::shared_ptr<DiTAccelerationDecisionSync> sync,
    int32_t rank)
    : sync_(std::move(sync)), rank_(rank) {}

DiTAccelerationValidationResult DiffusionAccelerationStrategy::validate_config(
    const DiTAccelerationConfig& config) const {
  DiTAccelerationValidationResult result;
  if (!std::isfinite(config.spectral_threshold) ||
      config.spectral_threshold <= 0.0) {
    result.ok = false;
    result.error =
        "dit_acceleration_spectral_threshold must be a finite positive number";
    return result;
  }
  if (!std::isfinite(config.spectral_power) || config.spectral_power <= 0.0) {
    result.ok = false;
    result.error =
        "dit_acceleration_spectral_power must be a finite positive number";
    return result;
  }
  if (config.max_reuse_steps < 0 ||
      config.max_reuse_steps > kDiTAccelerationMaxReuseStepsLimit) {
    result.ok = false;
    result.error = "dit_acceleration_max_reuse_steps must be in [0, " +
                   std::to_string(kDiTAccelerationMaxReuseStepsLimit) + "]";
    return result;
  }
  return result;
}

DiTAccelerationValidationResult DiffusionAccelerationStrategy::initialize(
    const DiTAccelerationRequestConfig& request,
    std::unique_ptr<DiTAccelerationRequestContext>* context) const {
  DiTAccelerationValidationResult result = validate_config(request.config);
  if (!result.ok) {
    return result;
  }
  if (request.num_condition_video_rows < 0 ||
      request.num_condition_audio_rows < 0) {
    result.ok = false;
    result.error = "condition row counts must be non-negative";
    return result;
  }
  if (request.config.enabled) {
    std::vector<double> video_times;
    std::vector<double> audio_times;
    std::string error;
    if (!parse_times(request.video_times, &video_times, &error)) {
      result.ok = false;
      result.error = "invalid video sampling times: " + error;
      return result;
    }
    if (!parse_times(request.audio_times, &audio_times, &error)) {
      result.ok = false;
      result.error = "invalid audio sampling times: " + error;
      return result;
    }
    if (video_times.size() != audio_times.size()) {
      result.ok = false;
      result.error =
          "video and audio sampling time schedules must have the same length";
      return result;
    }
    const DiTAccelerationSpatialGrid& grid = request.video_spatial_grid;
    if (grid.frames <= 0 || grid.height <= 0 || grid.width <= 0) {
      result.ok = false;
      result.error =
          "target_spatial_grid for the spectral gate must be positive";
      return result;
    }
    const int64_t max_grid_product =
        static_cast<int64_t>(std::numeric_limits<int64_t>::max() / 16);
    if (grid.frames > max_grid_product / grid.height ||
        grid.frames * grid.height > max_grid_product / grid.width) {
      result.ok = false;
      result.error = "target_spatial_grid product overflows";
      return result;
    }
  }
  *context = std::unique_ptr<DiTAccelerationRequestContext>(
      new DiTAccelerationRequestContext(request));
  return result;
}

DiTAccelerationBeforeStepResult DiffusionAccelerationStrategy::before_step(
    DiTAccelerationRequestContext& context,
    const torch::Tensor& video_rows,
    const torch::Tensor& audio_rows,
    int64_t step,
    const DiTAccelerationForwardFn& forward_fn) {
  const double start_time = now_seconds();
  DiTAccelerationBeforeStepResult result;

  if (!context.enabled()) {
    if (!forward_fn) {
      result.ok = false;
      result.error = "disabled acceleration requires a forward callback";
      return result;
    }
    const double dit_start = now_seconds();
    std::pair<torch::Tensor, torch::Tensor> prediction = forward_fn();
    result.dit_ms = elapsed_ms(dit_start);
    if (!matches_full_rows(prediction.first, video_rows) ||
        !matches_full_rows(prediction.second, audio_rows)) {
      result.ok = false;
      result.error = "DiT prediction shape does not match latent rows";
      return result;
    }
    result.branch = DiTAccelerationBranch::kRefresh;
    result.trigger = DiTAccelerationTrigger::kDisabled;
    result.video_velocity =
        generated_slice(prediction.first, context.num_condition_video_rows_);
    result.audio_velocity =
        generated_slice(prediction.second, context.num_condition_audio_rows_);
    result.before_step_ms = elapsed_ms(start_time);
    context.staging_active_ = true;
    context.staging_log_ = DiTAccelerationStepLog();
    context.staging_log_.step = step;
    context.staging_log_.request_id = context.request_id_;
    context.staging_log_.rank = rank_;
    context.staging_log_.branch = result.branch;
    context.staging_log_.trigger = result.trigger;
    if (step >= 0 &&
        step + 1 < static_cast<int64_t>(context.video_times_.size())) {
      context.staging_log_.video_sampling_time = context.video_times_[step];
    }
    if (step >= 0 &&
        step + 1 < static_cast<int64_t>(context.audio_times_.size())) {
      context.staging_log_.audio_sampling_time = context.audio_times_[step];
    }
    context.staging_log_.dit_ms = result.dit_ms;
    context.staging_log_.before_step_ms = result.before_step_ms;
    context.staging_video_state_sanitized_ = false;
    context.staging_audio_state_sanitized_ = false;
    context.staging_video_velocity_valid_ = true;
    context.staging_audio_velocity_valid_ = true;
    context.staging_video_correction_applied_ = false;
    context.staging_audio_correction_applied_ = false;
    context.staging_video_correction_norm_ = 0.0;
    context.staging_audio_correction_norm_ = 0.0;
    context.staging_consecutive_reuse_ = 0;
    return result;
  }

  if (step < 0 || step >= context.num_steps_) {
    result.ok = false;
    result.error = "step index out of range of the sampling schedule";
    return result;
  }
  if (step != context.video_cursor_ || step != context.audio_cursor_) {
    result.ok = false;
    result.error = "before_step called out of order";
    return result;
  }

  const double video_time = context.video_times_[step];
  const double video_next_time = context.video_times_[step + 1];
  const double audio_time = context.audio_times_[step];
  const double audio_next_time = context.audio_times_[step + 1];
  const double video_dt = video_next_time - video_time;
  const double audio_dt = audio_next_time - audio_time;
  const bool time_valid = std::isfinite(video_dt) &&
                          std::abs(video_dt) > kDiTAccelerationMinTimeDelta &&
                          std::isfinite(audio_dt) &&
                          std::abs(audio_dt) > kDiTAccelerationMinTimeDelta;
  result.video_time = video_time;
  result.audio_time = audio_time;

  if (video_rows.dim() != 3 || audio_rows.dim() != 3) {
    result.ok = false;
    result.error = "latent rows must have shape [B, S, D]";
    return result;
  }
  const int64_t condition_video_rows = context.num_condition_video_rows_;
  const int64_t condition_audio_rows = context.num_condition_audio_rows_;
  if (condition_video_rows >= video_rows.size(1) ||
      condition_audio_rows >= audio_rows.size(1)) {
    result.ok = false;
    result.error = "condition rows leave no generated rows";
    return result;
  }
  torch::Tensor video_generated =
      generated_slice(video_rows, condition_video_rows);
  torch::Tensor audio_generated =
      generated_slice(audio_rows, condition_audio_rows);
  const DiTAccelerationSpatialGrid& grid = context.video_spatial_grid_;
  const int64_t expected_video_rows = grid.frames * grid.height * grid.width;
  if (video_generated.size(0) != 1 ||
      video_generated.size(1) != expected_video_rows ||
      video_generated.size(2) <= 0) {
    result.ok = false;
    result.error = "generated video rows do not match the target spatial grid";
    return result;
  }
  if (audio_generated.size(0) != 1 || audio_generated.size(1) <= 0 ||
      audio_generated.size(2) <= 0) {
    result.ok = false;
    result.error = "generated audio rows must have shape [1, S, D]";
    return result;
  }
  if (context.video_gen_rows_ == 0) {
    context.video_gen_rows_ = video_generated.size(1);
    context.video_feature_dim_ = video_generated.size(2);
    context.audio_gen_rows_ = audio_generated.size(1);
    context.audio_feature_dim_ = audio_generated.size(2);
  } else if (context.video_gen_rows_ != video_generated.size(1) ||
             context.video_feature_dim_ != video_generated.size(2) ||
             context.audio_gen_rows_ != audio_generated.size(1) ||
             context.audio_feature_dim_ != audio_generated.size(2)) {
    result.ok = false;
    result.error = "latent row shapes changed within a single request";
    return result;
  }

  // Sanitize invalid state values before they reach the transformer or the
  // filter. Condition rows are never touched.
  result.video_state_sanitized =
      sanitize_generated_rows(video_rows, condition_video_rows);
  result.audio_state_sanitized =
      sanitize_generated_rows(audio_rows, condition_audio_rows);
  if (result.video_state_sanitized || result.audio_state_sanitized) {
    context.needs_refresh_ = true;
  }

  if (!context.gate_weights_ready_) {
    context.gate_weights_ =
        make_gate_weights(grid, context.config_.spectral_power);
    context.gate_weights_ready_ = true;
  }

  const double gate_start = now_seconds();
  if (context.gate_reference_ready_ && !result.video_state_sanitized) {
    SpectralGateResult gate =
        compute_spectral_gate(generated_slice(video_rows, condition_video_rows),
                              context.gate_weights_,
                              context.gate_reference_,
                              context.gate_reference_energy_,
                              grid,
                              context.video_feature_dim_);
    result.gate_computed = true;
    result.gate_valid = gate.valid;
    result.gate_value = gate.valid ? gate.value : 0.0;
  }
  result.gate_ms = elapsed_ms(gate_start);

  bool local_refresh = true;
  DiTAccelerationTrigger trigger = DiTAccelerationTrigger::kCacheNotReady;

  if (context.needs_refresh_) {
    trigger = DiTAccelerationTrigger::kStateInvalid;
  } else if (!context.gate_reference_ready_) {
    trigger = DiTAccelerationTrigger::kCacheNotReady;
  } else if (context.video_history_count_ < 2 ||
             context.audio_history_count_ < 2) {
    trigger = DiTAccelerationTrigger::kInsufficientHistory;
  } else if (!time_valid) {
    trigger = DiTAccelerationTrigger::kTimeIntervalInvalid;
  } else if (!result.gate_computed || !result.gate_valid) {
    trigger = DiTAccelerationTrigger::kGateInvalid;
  } else if (result.gate_value > context.config_.spectral_threshold) {
    trigger = DiTAccelerationTrigger::kSpectralChanged;
  } else if (context.reuse_in_segment_ >= context.config_.max_reuse_steps) {
    trigger = DiTAccelerationTrigger::kMaxReuseReached;
  } else {
    const auto& video_a = context.video_history_[0];
    const auto& video_b = context.video_history_[1];
    const auto& audio_a = context.audio_history_[0];
    const auto& audio_b = context.audio_history_[1];
    const bool video_shape_ok =
        video_a.state.defined() && video_a.velocity.defined() &&
        video_b.state.defined() && video_b.velocity.defined() &&
        video_a.velocity.sizes() == video_generated.sizes() &&
        video_b.velocity.sizes() == video_generated.sizes() &&
        video_a.state.sizes() == video_generated.sizes() &&
        video_b.state.sizes() == video_generated.sizes();
    const bool audio_shape_ok =
        audio_a.state.defined() && audio_a.velocity.defined() &&
        audio_b.state.defined() && audio_b.velocity.defined() &&
        audio_a.velocity.sizes() == audio_generated.sizes() &&
        audio_b.velocity.sizes() == audio_generated.sizes() &&
        audio_a.state.sizes() == audio_generated.sizes() &&
        audio_b.state.sizes() == audio_generated.sizes();
    const SgveFeasibility video_feasible =
        video_shape_ok ? check_sgve_feasible(video_a.velocity,
                                             video_a.time,
                                             video_b.velocity,
                                             video_b.time,
                                             video_time)
                       : SgveFeasibility::kEstimateInvalid;
    const SgveFeasibility audio_feasible =
        audio_shape_ok ? check_sgve_feasible(audio_a.velocity,
                                             audio_a.time,
                                             audio_b.velocity,
                                             audio_b.time,
                                             audio_time)
                       : SgveFeasibility::kEstimateInvalid;
    if (video_feasible == SgveFeasibility::kTimeInvalid ||
        audio_feasible == SgveFeasibility::kTimeInvalid) {
      trigger = DiTAccelerationTrigger::kTimeIntervalInvalid;
    } else if (video_feasible == SgveFeasibility::kEstimateInvalid ||
               audio_feasible == SgveFeasibility::kEstimateInvalid) {
      trigger = DiTAccelerationTrigger::kEstimateInvalid;
    } else {
      local_refresh = false;
      trigger = DiTAccelerationTrigger::kReuseAccepted;
    }
  }

  const double sync_start = now_seconds();
  bool global_refresh = local_refresh;
  if (sync_ != nullptr) {
    // Every participating rank executes this collective on every step so that
    // the refresh decision stays consistent before any DiT forward.
    global_refresh = sync_->any_refresh(local_refresh);
  }
  result.sync_ms = elapsed_ms(sync_start);

  if (!local_refresh && global_refresh) {
    result.parallel_fallback = true;
    trigger = DiTAccelerationTrigger::kParallelFallback;
    local_refresh = true;
  }
  result.trigger = trigger;
  result.branch = local_refresh ? DiTAccelerationBranch::kRefresh
                                : DiTAccelerationBranch::kReuse;

  if (local_refresh) {
    if (!forward_fn) {
      result.ok = false;
      result.error = "refresh requires a forward callback";
      return result;
    }
    const double dit_start = now_seconds();
    std::pair<torch::Tensor, torch::Tensor> prediction = forward_fn();
    result.dit_ms = elapsed_ms(dit_start);
    if (!matches_full_rows(prediction.first, video_rows) ||
        !matches_full_rows(prediction.second, audio_rows)) {
      result.ok = false;
      result.error = "DiT prediction shape does not match latent rows";
      return result;
    }
    result.video_velocity =
        generated_slice(prediction.first, condition_video_rows);
    result.audio_velocity =
        generated_slice(prediction.second, condition_audio_rows);
    result.consecutive_reuse = 0;
  } else {
    // SGVE estimation is performed by after_step; before_step only returns the
    // reuse decision and leaves the velocity outputs undefined.
    context.reuse_in_segment_ += 1;
    result.consecutive_reuse = context.reuse_in_segment_;
  }

  result.before_step_ms = elapsed_ms(start_time);

  context.staging_active_ = true;
  context.staging_log_ = DiTAccelerationStepLog();
  context.staging_log_.step = step;
  context.staging_log_.request_id = context.request_id_;
  context.staging_log_.rank = rank_;
  context.staging_log_.branch = result.branch;
  context.staging_log_.trigger = result.trigger;
  context.staging_log_.parallel_fallback = result.parallel_fallback;
  context.staging_log_.gate_computed = result.gate_computed;
  context.staging_log_.gate_valid = result.gate_valid;
  context.staging_log_.gate_value = result.gate_value;
  context.staging_log_.video_sampling_time = video_time;
  context.staging_log_.audio_sampling_time = audio_time;
  context.staging_log_.reuse_run_length = result.consecutive_reuse;
  context.staging_log_.video_state_sanitized = result.video_state_sanitized;
  context.staging_log_.audio_state_sanitized = result.audio_state_sanitized;
  context.staging_log_.before_step_ms = result.before_step_ms;
  context.staging_log_.gate_ms = result.gate_ms;
  context.staging_log_.sync_ms = result.sync_ms;
  context.staging_log_.dit_ms = result.dit_ms;
  context.staging_video_state_sanitized_ = result.video_state_sanitized;
  context.staging_audio_state_sanitized_ = result.audio_state_sanitized;
  context.staging_consecutive_reuse_ = result.consecutive_reuse;
  return result;
}

DiTAccelerationAfterStepResult DiffusionAccelerationStrategy::after_step(
    DiTAccelerationRequestContext& context,
    const torch::Tensor& video_rows,
    const torch::Tensor& audio_rows,
    const torch::Tensor& video_velocity,
    const torch::Tensor& audio_velocity,
    const DiTAccelerationBeforeStepResult& before,
    int64_t step) {
  const double start_time = now_seconds();
  DiTAccelerationAfterStepResult result;
  result.branch = before.branch;
  result.trigger = before.trigger;

  if (!context.enabled()) {
    result.video_velocity = video_velocity;
    result.audio_velocity = audio_velocity;
    result.after_step_ms = elapsed_ms(start_time);
    return result;
  }

  if (step != context.video_cursor_ || step != context.audio_cursor_ ||
      step < 0 || step >= context.num_steps_) {
    result.ok = false;
    result.error = "after_step called out of order";
    return result;
  }
  const int64_t condition_video_rows = context.num_condition_video_rows_;
  const int64_t condition_audio_rows = context.num_condition_audio_rows_;
  const bool reuse_branch = before.branch == DiTAccelerationBranch::kReuse;
  if (!reuse_branch &&
      (!matches_rows(video_velocity, video_rows, condition_video_rows) ||
       !matches_rows(audio_velocity, audio_rows, condition_audio_rows))) {
    result.ok = false;
    result.error = "velocity rows do not match latent rows";
    return result;
  }

  if (reuse_branch) {
    // SGVE: damped secant velocity estimation from the true refresh history.
    // The estimate is produced here (not in before_step) and is never written
    // into the true refresh history.
    const auto& video_a = context.video_history_[0];
    const auto& video_b = context.video_history_[1];
    const auto& audio_a = context.audio_history_[0];
    const auto& audio_b = context.audio_history_[1];
    const double video_time = context.video_times_[step];
    const double audio_time = context.audio_times_[step];
    torch::Tensor video_estimate;
    torch::Tensor audio_estimate;
    bool video_time_invalid = false;
    bool video_estimate_invalid = false;
    bool audio_time_invalid = false;
    bool audio_estimate_invalid = false;
    const bool video_ok = compute_sgve_estimate(video_a.state,
                                                video_a.velocity,
                                                video_a.time,
                                                video_b.state,
                                                video_b.velocity,
                                                video_b.time,
                                                video_time,
                                                &video_estimate,
                                                &video_time_invalid,
                                                &video_estimate_invalid);
    const bool audio_ok = compute_sgve_estimate(audio_a.state,
                                                audio_a.velocity,
                                                audio_a.time,
                                                audio_b.state,
                                                audio_b.velocity,
                                                audio_b.time,
                                                audio_time,
                                                &audio_estimate,
                                                &audio_time_invalid,
                                                &audio_estimate_invalid);
    const bool video_estimate_valid =
        video_ok && !video_time_invalid && !video_estimate_invalid;
    const bool audio_estimate_valid =
        audio_ok && !audio_time_invalid && !audio_estimate_invalid;
    torch::Tensor video_converted;
    if (video_estimate_valid) {
      video_converted =
          video_estimate.to(video_rows.scalar_type()).contiguous();
    }
    torch::Tensor audio_converted;
    if (audio_estimate_valid) {
      audio_converted =
          audio_estimate.to(audio_rows.scalar_type()).contiguous();
    }
    const bool video_valid =
        video_estimate_valid && all_finite(video_converted);
    const bool audio_valid =
        audio_estimate_valid && all_finite(audio_converted);
    if (video_valid) {
      result.video_velocity = video_converted;
    } else {
      torch::Tensor generated =
          generated_slice(video_rows, condition_video_rows);
      torch::Tensor fallback =
          context.has_last_valid_video_velocity_
              ? context.last_valid_video_velocity_
              : torch::zeros_like(generated.to(torch::kFloat32));
      result.video_velocity =
          fallback.to(video_rows.scalar_type()).contiguous();
    }
    if (audio_valid) {
      result.audio_velocity = audio_converted;
    } else {
      torch::Tensor generated =
          generated_slice(audio_rows, condition_audio_rows);
      torch::Tensor fallback =
          context.has_last_valid_audio_velocity_
              ? context.last_valid_audio_velocity_
              : torch::zeros_like(generated.to(torch::kFloat32));
      result.audio_velocity =
          fallback.to(audio_rows.scalar_type()).contiguous();
    }
    result.video_velocity_valid = video_valid;
    result.audio_velocity_valid = audio_valid;
    const bool invalid_this_step = !video_valid || !audio_valid;
    if (invalid_this_step) {
      result.trigger = (video_time_invalid || audio_time_invalid)
                           ? DiTAccelerationTrigger::kTimeIntervalInvalid
                           : DiTAccelerationTrigger::kEstimateInvalid;
      result.state_invalid = true;
      context.needs_refresh_ = true;
      context.staging_log_.trigger = result.trigger;
    }
    context.staging_log_.video_velocity_valid = result.video_velocity_valid;
    context.staging_log_.audio_velocity_valid = result.audio_velocity_valid;
    context.staging_video_velocity_valid_ = result.video_velocity_valid;
    context.staging_audio_velocity_valid_ = result.audio_velocity_valid;
    result.after_step_ms = elapsed_ms(start_time);
    context.staging_log_.after_step_ms = result.after_step_ms;
    return result;
  }

  torch::Tensor video_generated =
      generated_slice(video_rows, condition_video_rows);
  torch::Tensor audio_generated =
      generated_slice(audio_rows, condition_audio_rows);

  torch::Tensor video_state = video_generated.to(torch::kFloat32).clone();
  torch::Tensor audio_state = audio_generated.to(torch::kFloat32).clone();
  torch::Tensor video_velocity_fp32 =
      video_velocity.to(torch::kFloat32).contiguous().clone();
  torch::Tensor audio_velocity_fp32 =
      audio_velocity.to(torch::kFloat32).contiguous().clone();

  const double video_time = context.video_times_[step];
  const double audio_time = context.audio_times_[step];
  const double video_dt = context.video_times_[step + 1] - video_time;
  const double audio_dt = context.audio_times_[step + 1] - audio_time;
  const bool video_dt_valid = std::isfinite(video_dt) &&
                              std::abs(video_dt) > kDiTAccelerationMinTimeDelta;
  const bool audio_dt_valid = std::isfinite(audio_dt) &&
                              std::abs(audio_dt) > kDiTAccelerationMinTimeDelta;

  bool invalid_this_step = false;
  result.video_velocity_valid = all_finite(video_velocity_fp32);
  result.audio_velocity_valid = all_finite(audio_velocity_fp32);
  if (!result.video_velocity_valid) {
    invalid_this_step = true;
    torch::Tensor fallback = context.has_last_valid_video_velocity_
                                 ? context.last_valid_video_velocity_
                                 : torch::zeros_like(video_velocity_fp32);
    torch::Tensor sanitized = torch::where(
        torch::isfinite(video_velocity_fp32), video_velocity_fp32, fallback);
    result.video_velocity =
        sanitized.to(video_velocity.scalar_type()).contiguous();
    video_velocity_fp32 = sanitized;
  } else {
    result.video_velocity = video_velocity;
    context.last_valid_video_velocity_ = video_velocity_fp32.clone();
    context.has_last_valid_video_velocity_ = true;
  }
  if (!result.audio_velocity_valid) {
    invalid_this_step = true;
    torch::Tensor fallback = context.has_last_valid_audio_velocity_
                                 ? context.last_valid_audio_velocity_
                                 : torch::zeros_like(audio_velocity_fp32);
    torch::Tensor sanitized = torch::where(
        torch::isfinite(audio_velocity_fp32), audio_velocity_fp32, fallback);
    result.audio_velocity =
        sanitized.to(audio_velocity.scalar_type()).contiguous();
    audio_velocity_fp32 = sanitized;
  } else {
    result.audio_velocity = audio_velocity;
    context.last_valid_audio_velocity_ = audio_velocity_fp32.clone();
    context.has_last_valid_audio_velocity_ = true;
  }

  // RAIC: trapezoidal refresh-anchored integration correction over the reuse
  // segment that just ended. It is only computed when at least one reuse step
  // happened since the previous refresh. The true history stores the actual
  // pre-correction DiT latent state and velocity; corrections are never
  // written back into history.
  const bool video_valid_for_history = result.video_velocity_valid &&
                                       !before.video_state_sanitized &&
                                       video_dt_valid;
  if (!video_valid_for_history) {
    // The state, velocity or interval of this refresh is untrustworthy: do not
    // pollute the true history and force the next step to refresh.
    invalid_this_step = true;
    if (before.video_state_sanitized || !result.video_velocity_valid) {
      context.video_history_[0] = DiTAccelerationRequestContext::HistoryEntry();
      context.video_history_[1] = DiTAccelerationRequestContext::HistoryEntry();
      context.video_history_count_ = 0;
      context.gate_reference_ready_ = false;
      context.gate_reference_ = torch::Tensor();
      context.gate_reference_energy_ = 0.0;
      context.pending_video_correction_ = torch::Tensor();
      result.video_correction_pending = false;
    }
  } else {
    const bool anchor_valid =
        context.video_history_count_ >= 1 && context.video_history_[1].valid &&
        context.reuse_in_segment_ > 0 &&
        context.video_history_[1].state.sizes() == video_state.sizes() &&
        context.video_history_[1].velocity.sizes() == video_state.sizes();
    if (anchor_valid) {
      const double anchor_time = context.video_history_[1].time;
      const double half_span = 0.5 * (video_time - anchor_time);
      torch::Tensor corrected =
          context.video_history_[1].state +
          (context.video_history_[1].velocity + video_velocity_fp32) *
              half_span;
      if (all_finite(corrected)) {
        torch::Tensor error = corrected - video_state;
        if (all_finite(error)) {
          context.pending_video_correction_ = error.clone();
          result.video_correction_pending = true;
        } else {
          invalid_this_step = true;
        }
      } else {
        invalid_this_step = true;
      }
    }
    context.push_history(context.video_history_,
                         context.video_history_count_,
                         video_time,
                         video_state.clone(),
                         video_velocity_fp32.clone());
    // Update the spectral gate reference from the true refreshed latent state.
    torch::Tensor reference = video_state.detach()
                                  .to(torch::kCPU, torch::kFloat32)
                                  .contiguous()
                                  .reshape({context.video_spatial_grid_.frames,
                                            context.video_spatial_grid_.height,
                                            context.video_spatial_grid_.width,
                                            context.video_feature_dim_});
    if (all_finite(reference)) {
      const double energy =
          compute_reference_energy(reference, context.gate_weights_);
      if (std::isfinite(energy) && energy >= 0.0) {
        context.gate_reference_ = reference;
        context.gate_reference_energy_ = energy;
        context.gate_reference_ready_ = true;
      } else {
        context.gate_reference_ready_ = false;
        invalid_this_step = true;
      }
    } else {
      context.gate_reference_ready_ = false;
      invalid_this_step = true;
    }
  }

  if (!result.audio_velocity_valid || before.audio_state_sanitized ||
      !audio_dt_valid) {
    invalid_this_step = true;
    if (before.audio_state_sanitized || !result.audio_velocity_valid) {
      context.audio_history_[0] = DiTAccelerationRequestContext::HistoryEntry();
      context.audio_history_[1] = DiTAccelerationRequestContext::HistoryEntry();
      context.audio_history_count_ = 0;
    }
  } else {
    const bool anchor_valid =
        context.audio_history_count_ >= 1 && context.audio_history_[1].valid &&
        context.reuse_in_segment_ > 0 &&
        context.audio_history_[1].state.sizes() == audio_state.sizes() &&
        context.audio_history_[1].velocity.sizes() == audio_state.sizes();
    if (anchor_valid) {
      const double anchor_time = context.audio_history_[1].time;
      const double half_span = 0.5 * (audio_time - anchor_time);
      torch::Tensor corrected =
          context.audio_history_[1].state +
          (context.audio_history_[1].velocity + audio_velocity_fp32) *
              half_span;
      if (all_finite(corrected)) {
        torch::Tensor error = corrected - audio_state;
        if (all_finite(error)) {
          context.pending_audio_correction_ = error.clone();
          result.audio_correction_pending = true;
        } else {
          invalid_this_step = true;
        }
      } else {
        invalid_this_step = true;
      }
    }
    context.push_history(context.audio_history_,
                         context.audio_history_count_,
                         audio_time,
                         audio_state.clone(),
                         audio_velocity_fp32.clone());
  }

  context.reuse_in_segment_ = 0;
  context.segment_start_step_ = step;
  context.segment_time_valid_ = true;
  context.segment_video_dt_integral_ = 0.0;
  context.segment_audio_dt_integral_ = 0.0;

  if (invalid_this_step &&
      result.trigger != DiTAccelerationTrigger::kStateInvalid &&
      result.trigger != DiTAccelerationTrigger::kTimeIntervalInvalid) {
    result.trigger = DiTAccelerationTrigger::kStateInvalid;
  }
  context.needs_refresh_ = invalid_this_step;
  result.state_invalid = invalid_this_step;
  result.after_step_ms = elapsed_ms(start_time);

  context.staging_log_.trigger = result.trigger;
  context.staging_log_.video_velocity_valid = result.video_velocity_valid;
  context.staging_log_.audio_velocity_valid = result.audio_velocity_valid;
  context.staging_video_velocity_valid_ = result.video_velocity_valid;
  context.staging_audio_velocity_valid_ = result.audio_velocity_valid;
  context.staging_log_.after_step_ms = result.after_step_ms;
  return result;
}

DiTAccelerationSchedulerStepResult
DiffusionAccelerationStrategy::scheduler_step(
    DiTAccelerationRequestContext& context,
    torch::Tensor& video_rows,
    torch::Tensor& audio_rows,
    const torch::Tensor& video_velocity,
    const torch::Tensor& audio_velocity,
    int64_t step,
    const DiTAccelerationModalityStepFn& video_step_fn,
    const DiTAccelerationModalityStepFn& audio_step_fn) {
  const double start_time = now_seconds();
  DiTAccelerationSchedulerStepResult result;
  result.step = step;

  if (step < 0 || step != context.video_cursor_ ||
      step != context.audio_cursor_) {
    result.ok = false;
    result.error = "scheduler_step called out of order";
    return result;
  }
  if (!video_step_fn || !audio_step_fn) {
    result.ok = false;
    result.error = "scheduler callbacks must be provided";
    return result;
  }
  if (!context.staging_active_) {
    result.ok = false;
    result.error = "scheduler_step must follow before_step";
    return result;
  }
  if (!matches_rows(
          video_velocity, video_rows, context.num_condition_video_rows_) ||
      !matches_rows(
          audio_velocity, audio_rows, context.num_condition_audio_rows_)) {
    result.ok = false;
    result.error = "scheduler velocity rows do not match latent rows";
    return result;
  }

  video_step_fn(video_rows, video_velocity);
  audio_step_fn(audio_rows, audio_velocity);
  context.video_cursor_ += 1;
  context.audio_cursor_ += 1;
  result.video_cursor = context.video_cursor_;
  result.audio_cursor = context.audio_cursor_;

  if (context.enabled()) {
    if (step >= context.num_steps_) {
      result.ok = false;
      result.error = "scheduler_step beyond the sampling schedule";
      return result;
    }
    const double video_dt =
        context.video_times_[step + 1] - context.video_times_[step];
    const double audio_dt =
        context.audio_times_[step + 1] - context.audio_times_[step];
    result.video_dt = video_dt;
    result.audio_dt = audio_dt;
    const bool video_dt_valid =
        std::isfinite(video_dt) &&
        std::abs(video_dt) > kDiTAccelerationMinTimeDelta;
    const bool audio_dt_valid =
        std::isfinite(audio_dt) &&
        std::abs(audio_dt) > kDiTAccelerationMinTimeDelta;
    result.time_valid = video_dt_valid && audio_dt_valid;
    if (!result.time_valid) {
      context.segment_time_valid_ = false;
    }
    if (video_dt_valid) {
      context.segment_video_dt_integral_ += video_dt;
    }
    if (audio_dt_valid) {
      context.segment_audio_dt_integral_ += audio_dt;
    }
  }

  result.scheduler_ms = elapsed_ms(start_time);
  if (context.staging_active_) {
    context.staging_log_.scheduler_ms = result.scheduler_ms;
  }
  return result;
}

DiTAccelerationCorrectionResult DiffusionAccelerationStrategy::apply_correction(
    DiTAccelerationRequestContext& context,
    torch::Tensor& video_rows,
    torch::Tensor& audio_rows,
    int64_t step) {
  const double start_time = now_seconds();
  DiTAccelerationCorrectionResult result;
  if (!context.enabled()) {
    result.correction_ms = elapsed_ms(start_time);
    return result;
  }
  if (step < 0 || context.video_cursor_ != step + 1 ||
      context.audio_cursor_ != step + 1) {
    result.ok = false;
    result.error = "apply_correction called out of order";
    return result;
  }

  const auto apply_pending = [&](torch::Tensor& rows,
                                 int64_t condition_rows,
                                 torch::Tensor& pending,
                                 bool* applied,
                                 double* norm) -> bool {
    if (!pending.defined()) {
      *applied = false;
      *norm = 0.0;
      return true;
    }
    torch::Tensor generated = generated_slice(rows, condition_rows);
    if (!generated.defined() || pending.sizes() != generated.sizes()) {
      pending = torch::Tensor();
      return false;
    }
    torch::Tensor corrected = generated.to(torch::kFloat32) +
                              pending.to(generated.device(), torch::kFloat32);
    torch::Tensor converted;
    if (all_finite(corrected)) {
      converted = corrected.to(generated.scalar_type());
    }
    if (!all_finite(converted)) {
      // A non-finite corrected latent (including a target-dtype overflow)
      // would corrupt the final output: skip the correction instead, force a
      // refresh and report no correction applied.
      pending = torch::Tensor();
      context.needs_refresh_ = true;
      *applied = false;
      *norm = 0.0;
      return true;
    }
    generated.copy_(converted);
    const double norm_value = pending.to(torch::kFloat32).norm().item<double>();
    *norm = std::isfinite(norm_value) ? norm_value : 0.0;
    *applied = true;
    pending = torch::Tensor();
    return true;
  };

  bool video_ok = apply_pending(video_rows,
                                context.num_condition_video_rows_,
                                context.pending_video_correction_,
                                &result.video_correction_applied,
                                &result.video_correction_norm);
  bool audio_ok = apply_pending(audio_rows,
                                context.num_condition_audio_rows_,
                                context.pending_audio_correction_,
                                &result.audio_correction_applied,
                                &result.audio_correction_norm);
  if (!video_ok || !audio_ok) {
    result.ok = false;
    result.error = "pending RAIC correction shape does not match rows";
  }
  if (result.video_correction_applied || result.audio_correction_applied) {
    context.correction_count_ += 1;
  }
  result.correction_ms = elapsed_ms(start_time);
  if (context.staging_active_) {
    context.staging_video_correction_applied_ = result.video_correction_applied;
    context.staging_audio_correction_applied_ = result.audio_correction_applied;
    context.staging_video_correction_norm_ = result.video_correction_norm;
    context.staging_audio_correction_norm_ = result.audio_correction_norm;
    context.staging_log_.video_correction_applied =
        result.video_correction_applied;
    context.staging_log_.audio_correction_applied =
        result.audio_correction_applied;
    context.staging_log_.video_correction_norm = result.video_correction_norm;
    context.staging_log_.audio_correction_norm = result.audio_correction_norm;
    context.staging_log_.correction_ms = result.correction_ms;
  }
  return result;
}

DiTAccelerationVerifyResult DiffusionAccelerationStrategy::verify_step(
    DiTAccelerationRequestContext& context,
    int64_t expected_step) {
  const double start_time = now_seconds();
  DiTAccelerationVerifyResult result;
  result.expected_step = expected_step;
  result.video_cursor = context.video_cursor_;
  result.audio_cursor = context.audio_cursor_;

  if (!context.staging_active_) {
    result.ok = false;
    result.error = "verify_step called without an active step";
    return result;
  }
  if (expected_step < 0 || context.video_cursor_ != expected_step + 1 ||
      context.audio_cursor_ != expected_step + 1) {
    result.ok = false;
    result.error = "video and audio cursors must advance together by one step";
  }
  if (result.ok && context.enabled()) {
    if (context.pending_video_correction_.defined() ||
        context.pending_audio_correction_.defined()) {
      result.ok = false;
      result.error = "pending RAIC correction was not applied";
    }
  }
  if (result.ok && context.enabled() && context.segment_time_valid_ &&
      expected_step + 1 < static_cast<int64_t>(context.video_times_.size())) {
    const double video_expected =
        context.video_times_[expected_step + 1] -
        context.video_times_[context.segment_start_step_];
    const double audio_expected =
        context.audio_times_[expected_step + 1] -
        context.audio_times_[context.segment_start_step_];
    const double video_tolerance =
        1e-6 * (1.0 + std::abs(video_expected)) + 1e-9;
    const double audio_tolerance =
        1e-6 * (1.0 + std::abs(audio_expected)) + 1e-9;
    if (std::abs(video_expected - context.segment_video_dt_integral_) >
        video_tolerance) {
      result.ok = false;
      result.error = "video integration state drifted from the schedule";
    } else if (std::abs(audio_expected - context.segment_audio_dt_integral_) >
               audio_tolerance) {
      result.ok = false;
      result.error = "audio integration state drifted from the schedule";
    }
  }

  result.verify_ms = elapsed_ms(start_time);
  if (context.enabled()) {
    if (context.staging_log_.branch == DiTAccelerationBranch::kRefresh) {
      context.refresh_count_ += 1;
    } else {
      context.reuse_count_ += 1;
    }
  }
  if (context.staging_active_) {
    DiTAccelerationStepLog entry = context.staging_log_;
    entry.step = expected_step;
    entry.branch = context.staging_log_.branch;
    entry.trigger = context.staging_log_.trigger;
    entry.video_state_sanitized = context.staging_video_state_sanitized_;
    entry.audio_state_sanitized = context.staging_audio_state_sanitized_;
    entry.video_velocity_valid = context.staging_video_velocity_valid_;
    entry.audio_velocity_valid = context.staging_audio_velocity_valid_;
    entry.video_correction_applied = context.staging_video_correction_applied_;
    entry.audio_correction_applied = context.staging_audio_correction_applied_;
    entry.video_correction_norm = context.staging_video_correction_norm_;
    entry.audio_correction_norm = context.staging_audio_correction_norm_;
    entry.verify_ms = result.verify_ms;
    entry.reuse_run_length = context.staging_consecutive_reuse_;
    context.step_log_.push_back(entry);
    context.staging_active_ = false;
  }
  return result;
}

void DiffusionAccelerationStrategy::reset(
    DiTAccelerationRequestContext& context) const {
  context.clear_request_cache();
  context.staging_active_ = false;
  context.staging_log_ = DiTAccelerationStepLog();
  context.staging_consecutive_reuse_ = 0;
  context.staging_video_state_sanitized_ = false;
  context.staging_audio_state_sanitized_ = false;
  context.staging_video_velocity_valid_ = true;
  context.staging_audio_velocity_valid_ = true;
  context.staging_video_correction_applied_ = false;
  context.staging_audio_correction_applied_ = false;
  context.staging_video_correction_norm_ = 0.0;
  context.staging_audio_correction_norm_ = 0.0;
  context.reset_count_ += 1;
}

std::string serialize_step_log_json(
    const DiTAccelerationRequestContext& context) {
  std::ostringstream stream;
  stream << std::setprecision(12);
  stream << "[";
  const std::vector<DiTAccelerationStepLog>& log = context.step_log();
  for (size_t index = 0; index < log.size(); ++index) {
    if (index > 0) {
      stream << ",";
    }
    serialize_step_log_entry(log[index], &stream);
  }
  stream << "]";
  return stream.str();
}

bool append_step_log_jsonl(const DiTAccelerationRequestContext& context,
                           const std::string& path,
                           std::string* error) {
  if (path.empty()) {
    return true;
  }
  std::ofstream output(path, std::ios::out | std::ios::app);
  if (!output.is_open()) {
    if (error != nullptr) {
      *error = "failed to open step log path: " + path;
    }
    return false;
  }
  std::ostringstream stream;
  stream << std::setprecision(12);
  for (const DiTAccelerationStepLog& entry : context.step_log()) {
    stream.str("");
    stream.clear();
    serialize_step_log_entry(entry, &stream);
    output << stream.str() << "\n";
  }
  output.flush();
  if (!output.good()) {
    if (error != nullptr) {
      *error = "failed to write step log path: " + path;
    }
    return false;
  }
  return true;
}

}  // namespace xllm

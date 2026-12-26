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
#include <string>
#include <vector>

#include "core/framework/dit_cache/diffusion_accel_config.h"

namespace xllm {

class ProcessGroup;

// Per-request diffusion acceleration policy combining:
//   1. SeaCache spectral-evolution-aware gating on target video suffix latents
//   2. SGVE (State-Guided Velocity Extrapolation) per modality
//   3. RAIC (Refresh-Anchored Integral Correction) per modality
//
// Enforced per-step order:
//   before_step -> after_step -> scheduler_step -> apply_correction ->
//   verify_step
//
// No global mutable state or singleton is used. Instances own isolated request
// state and allocate zero cache tensors when config.enabled is false.
class DiffusionAccelPolicy final {
 public:
  DiffusionAccelPolicy() = default;
  ~DiffusionAccelPolicy();

  DiffusionAccelPolicy(const DiffusionAccelPolicy&) = delete;
  DiffusionAccelPolicy& operator=(const DiffusionAccelPolicy&) = delete;
  DiffusionAccelPolicy(DiffusionAccelPolicy&&) = default;
  DiffusionAccelPolicy& operator=(DiffusionAccelPolicy&&) = default;

  // Initializes isolated per-request state. `t_video` and `t_audio` are the
  // solver time grids (t = 1 - sigma) of length num_steps + 1.
  void initialize(std::string request_id,
                  const DiffusionAccelConfig& config,
                  const std::vector<double>& t_video,
                  const std::vector<double>& t_audio,
                  int64_t condition_rows_video,
                  int64_t condition_rows_audio,
                  const DiffusionGridShape& target_spatial_grid,
                  ProcessGroup* sp_group = nullptr,
                  ProcessGroup* cfg_group = nullptr,
                  ProcessGroup* tp_group = nullptr,
                  DiffusionDecisionSyncFn custom_sync_fn = nullptr);

  // Executes spectral gating and cross-rank decision consensus. Invokes
  // `dit_forward_fn` only on the REFRESH branch.
  DiffusionBeforeStepResult before_step(
      int64_t step,
      const torch::Tensor& video_rows,
      const torch::Tensor& audio_rows,
      const DiffusionDitForwardFn& dit_forward_fn);

  // Advances per-modality trajectories. Writes only true DiT predictions to
  // anchor history, estimates velocities on REUSE, and prepares RAIC pending
  // corrections when refreshing after one or more reuse steps.
  DiffusionAfterStepResult after_step(int64_t step,
                                      const torch::Tensor& video_rows,
                                      const torch::Tensor& audio_rows,
                                      const torch::Tensor& v_video_true,
                                      const torch::Tensor& v_audio_true);

  // Calls native video and audio schedulers on the generated suffix rows only.
  // Condition rows remain untouched.
  void scheduler_step(torch::Tensor& video_rows,
                      torch::Tensor& audio_rows,
                      const torch::Tensor& v_video,
                      const torch::Tensor& v_audio,
                      const torch::Tensor& video_timestep,
                      const torch::Tensor& audio_timestep,
                      const DiffusionSchedulerStepFn& video_scheduler_fn,
                      const DiffusionSchedulerStepFn& audio_scheduler_fn);

  // Applies pending RAIC correction to generated suffix rows and immediately
  // releases the interval error / pending correction buffers.
  DiffusionApplyCorrectionResult apply_correction(torch::Tensor& video_rows,
                                                  torch::Tensor& audio_rows);

  // Verifies that both schedulers and policy trajectories match step + 1,
  // records the step log entry (when enabled), and resets phase to IDLE.
  void verify_step(int64_t step,
                   int64_t video_scheduler_step_index,
                   int64_t audio_scheduler_step_index);

  // Releases all cached tensors and temporary buffers. Idempotent.
  void reset();

  bool is_initialized() const { return initialized_; }
  bool is_enabled() const { return config_.enabled; }
  const std::string& request_id() const { return request_id_; }
  int64_t num_steps() const { return num_steps_; }
  int64_t active_cache_bytes() const;
  int64_t peak_cache_bytes() const { return peak_cache_bytes_; }
  const std::vector<DiffusionStepLogEntry>& step_logs() const {
    return step_logs_;
  }
  DiffusionAccelRequestSummary summary() const;

 private:
  struct ModalityHistory final {
    bool has_prev = false;
    bool has_curr = false;
    double prev_t = 0.0;
    double curr_t = 0.0;
    torch::Tensor prev_x;
    torch::Tensor prev_v;
    torch::Tensor curr_x;
    torch::Tensor curr_v;
    int64_t trajectory_step = 0;
    int64_t reuse_count_since_refresh = 0;
    double last_anchor_t = 0.0;
    double weighted_dt_sum = 0.0;
    torch::Tensor pending_correction;
    bool has_pending_alpha = false;
    double pending_alpha = 0.0;
    bool has_pending_extrap = false;
    torch::Tensor pending_extrap;
  };

  static bool is_valid_config(const DiffusionAccelConfig& config);
  static bool is_valid_schedule(const std::vector<double>& schedule);
  static bool is_tensor_finite(const torch::Tensor& tensor);
  static torch::Tensor slice_suffix(const torch::Tensor& rows,
                                    int64_t condition_rows);
  static void clear_modality_temp(ModalityHistory& history);
  static void clear_modality(ModalityHistory& history);
  static int64_t tensor_bytes(const torch::Tensor& tensor);

  void ensure_freq_grid(const torch::Device& device);
  bool compute_spectral_rel_l1(const torch::Tensor& curr_suffix,
                               const torch::Tensor& audio_suffix,
                               double t_value,
                               double& out_rel_l1);
  bool compute_sgve_alpha(const ModalityHistory& history,
                          const torch::Tensor& curr_suffix,
                          double curr_t,
                          double& out_alpha,
                          DiffusionRefreshReason& out_reason) const;
  bool compute_sgve_velocity(const ModalityHistory& history,
                             const torch::Tensor& curr_suffix,
                             double curr_t,
                             double alpha,
                             double beta,
                             torch::ScalarType target_dtype,
                             const torch::Device& target_device,
                             torch::Tensor& out_velocity) const;
  std::array<int32_t, 2> sync_decision(int32_t local_force_refresh,
                                       int32_t local_want_refresh,
                                       const torch::Device& fallback_device);
  void update_peak_cache_bytes();

  bool initialized_ = false;
  bool config_valid_ = true;
  std::string request_id_;
  DiffusionAccelConfig config_;
  std::vector<double> t_video_;
  std::vector<double> t_audio_;
  int64_t num_steps_ = 0;
  int64_t condition_rows_video_ = 0;
  int64_t condition_rows_audio_ = 0;
  DiffusionGridShape target_spatial_grid_;

  ProcessGroup* sp_group_ = nullptr;
  ProcessGroup* cfg_group_ = nullptr;
  ProcessGroup* tp_group_ = nullptr;
  DiffusionDecisionSyncFn custom_sync_fn_;

  DiffusionStepPhase phase_ = DiffusionStepPhase::IDLE;
  int64_t active_step_ = -1;
  DiffusionBranch active_branch_ = DiffusionBranch::REFRESH;
  DiffusionRefreshReason active_reason_ = DiffusionRefreshReason::NONE;
  double active_gate_score_ = 0.0;
  double accumulated_gate_score_ = 0.0;
  int64_t reuse_count_since_refresh_ = 0;

  torch::Tensor gate_prev_video_;
  torch::Tensor gate_prev_audio_;
  torch::Tensor freq_radius_pow_;
  bool freq_grid_ready_ = false;

  ModalityHistory video_history_;
  ModalityHistory audio_history_;

  int64_t total_steps_ = 0;
  int64_t full_dit_steps_ = 0;
  int64_t reuse_steps_ = 0;
  int64_t correction_count_ = 0;
  int64_t peer_fallback_count_ = 0;
  int64_t peak_cache_bytes_ = 0;
  double total_gate_ms_ = 0.0;
  double total_sync_ms_ = 0.0;
  double total_forward_ms_ = 0.0;
  double total_estimate_ms_ = 0.0;
  double total_scheduler_ms_ = 0.0;
  double total_correction_ms_ = 0.0;
  std::vector<DiffusionStepLogEntry> step_logs_;
  DiffusionStepLogEntry current_log_;
};

// RAII guard guaranteeing policy.reset() runs on normal return, early exit,
// cancellation, or exception unwinding.
class DiffusionAccelSessionGuard final {
 public:
  explicit DiffusionAccelSessionGuard(DiffusionAccelPolicy& policy)
      : policy_(policy) {}
  ~DiffusionAccelSessionGuard() { policy_.reset(); }

  DiffusionAccelSessionGuard(const DiffusionAccelSessionGuard&) = delete;
  DiffusionAccelSessionGuard& operator=(const DiffusionAccelSessionGuard&) =
      delete;
  DiffusionAccelSessionGuard(DiffusionAccelSessionGuard&&) = delete;
  DiffusionAccelSessionGuard& operator=(DiffusionAccelSessionGuard&&) = delete;

 private:
  DiffusionAccelPolicy& policy_;
};

}  // namespace xllm

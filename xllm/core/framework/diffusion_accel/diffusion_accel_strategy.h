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

#include "core/framework/diffusion_accel/diffusion_accel_options.h"

namespace xllm {

class ProcessGroup;

// Per-request diffusion acceleration strategy for a joint video/audio
// denoising loop. The strategy owns its cache and does not allocate cache
// tensors when options.enabled is false.
//
// Every step must follow this order:
//   before_step -> after_step -> scheduler_step -> apply_correction ->
//   verify_step
// The strategy enforces the order with an explicit stage state machine.
class DiffusionAccelStrategy final {
 public:
  DiffusionAccelStrategy() = default;
  ~DiffusionAccelStrategy();

  DiffusionAccelStrategy(const DiffusionAccelStrategy&) = delete;
  DiffusionAccelStrategy& operator=(const DiffusionAccelStrategy&) = delete;
  DiffusionAccelStrategy(DiffusionAccelStrategy&&) = default;
  DiffusionAccelStrategy& operator=(DiffusionAccelStrategy&&) = default;

  // Builds isolated request state. `video_t` and `audio_t` are solver time
  // grids (one solver time per schedule point, length num_steps + 1).
  void initialize(const std::string& request_id,
                  const DiffusionAccelOptions& options,
                  const std::vector<double>& video_t,
                  const std::vector<double>& audio_t,
                  int64_t video_condition_rows,
                  int64_t audio_condition_rows,
                  DiffusionGridShape grid,
                  ProcessGroup* sp_group = nullptr,
                  ProcessGroup* cfg_group = nullptr,
                  ProcessGroup* tp_group = nullptr,
                  AccelDecisionSyncFn sync_override = nullptr);

  // Applies the spectral gate and cross-rank decision, then invokes the full
  // denoiser only for REFRESH. REUSE leaves velocity outputs undefined until
  // after_step.
  AccelBeforeResult before_step(int64_t step,
                                const torch::Tensor& video_rows,
                                const torch::Tensor& audio_rows,
                                const AccelForwardFn& full_forward);

  // Advances both modality trajectories. True denoiser outputs are committed
  // to anchor history only on REFRESH. On REUSE this estimates velocities with
  // state-guided velocity extrapolation. On a refresh after reuse it prepares
  // the integral correction for the completed reuse interval.
  AccelAfterResult after_step(int64_t step,
                              const torch::Tensor& video_rows,
                              const torch::Tensor& audio_rows,
                              const torch::Tensor& video_true_velocity,
                              const torch::Tensor& audio_true_velocity);

  // Runs the native video and audio schedulers on the generated suffix only.
  void scheduler_step(torch::Tensor& video_rows,
                      torch::Tensor& audio_rows,
                      const torch::Tensor& video_velocity,
                      const torch::Tensor& audio_velocity,
                      const torch::Tensor& video_timestep,
                      const torch::Tensor& audio_timestep,
                      const AccelSchedulerStepFn& video_scheduler,
                      const AccelSchedulerStepFn& audio_scheduler);

  // Adds any pending correction to the generated suffix and clears it.
  AccelApplyResult apply_correction(torch::Tensor& video_rows,
                                    torch::Tensor& audio_rows);

  // Checks that both native schedulers and both trajectory counters advanced
  // to step + 1, records the step log, and returns the stage to IDLE.
  void verify_step(int64_t step,
                   int64_t video_scheduler_step_index,
                   int64_t audio_scheduler_step_index);

  // Releases every cached tensor and temporary state. Idempotent.
  void reset();

  bool is_initialized() const { return initialized_; }
  bool is_enabled() const { return options_.enabled; }
  const std::string& request_id() const { return request_id_; }
  int64_t num_steps() const { return num_steps_; }
  int64_t active_cache_bytes() const;
  int64_t peak_cache_bytes() const { return peak_cache_bytes_; }
  const std::vector<AccelStepLog>& step_logs() const { return step_logs_; }
  AccelSummary summary() const;

 private:
  enum class Stage : int8_t {
    IDLE = 0,
    BEFORE_DONE = 1,
    AFTER_DONE = 2,
    SCHEDULER_DONE = 3,
    CORRECTION_DONE = 4,
  };

  struct ModalityTrack {
    bool has_previous = false;
    bool has_latest = false;
    double previous_t = 0.0;
    double latest_t = 0.0;
    torch::Tensor previous_x;
    torch::Tensor previous_v;
    torch::Tensor latest_x;
    torch::Tensor latest_v;
    int64_t reuse_in_segment = 0;
    double reuse_time_sum = 0.0;
    bool has_pending_delta = false;
    torch::Tensor pending_delta;
    int64_t trajectory_step = 0;
  };

  static bool options_are_valid(const DiffusionAccelOptions& options);
  static bool schedule_is_valid(const std::vector<double>& times);
  static bool tensor_is_finite(const torch::Tensor& tensor);
  static int64_t tensor_bytes(const torch::Tensor& tensor);
  static void clear_pending(ModalityTrack& track);
  static void clear_track(ModalityTrack& track);
  static torch::Tensor slice_generated(const torch::Tensor& rows,
                                       int64_t condition_rows);

  void build_spectral_weight(const torch::Device& device);
  bool spectral_change(const torch::Tensor& video_suffix,
                       double solver_t,
                       double& score);

  bool compute_secant_scale(const ModalityTrack& track,
                            const torch::Tensor& current_suffix,
                            double current_t,
                            double& scale,
                            AccelReason& reason) const;

  bool extrapolate_velocity(const ModalityTrack& track,
                            const torch::Tensor& current_suffix,
                            double current_t,
                            double scale,
                            torch::ScalarType dtype,
                            const torch::Device& device,
                            torch::Tensor& velocity) const;

  bool compute_residual(const ModalityTrack& track,
                        const torch::Tensor& current_suffix,
                        const torch::Tensor& true_velocity_suffix,
                        double current_t,
                        double& residual) const;

  bool prepare_correction(ModalityTrack& track,
                          const torch::Tensor& current_suffix,
                          const torch::Tensor& true_velocity_suffix,
                          double current_t,
                          bool& has_correction);

  std::array<int32_t, 2> synchronize_decision(
      int32_t local_force,
      int32_t local_want,
      const torch::Device& fallback_device) const;

  void refresh_cache_peak();
  torch::TensorOptions fp32_on(const torch::Device& device) const;

  bool initialized_ = false;
  bool options_valid_ = true;
  std::string request_id_;
  DiffusionAccelOptions options_;
  std::vector<double> video_t_;
  std::vector<double> audio_t_;
  int64_t num_steps_ = 0;
  int64_t video_condition_rows_ = 0;
  int64_t audio_condition_rows_ = 0;
  DiffusionGridShape grid_;

  ProcessGroup* sp_group_ = nullptr;
  ProcessGroup* cfg_group_ = nullptr;
  ProcessGroup* tp_group_ = nullptr;
  AccelDecisionSyncFn sync_override_;

  Stage stage_ = Stage::IDLE;
  int64_t active_step_ = -1;
  AccelBranch active_branch_ = AccelBranch::REFRESH;
  AccelReason active_reason_ = AccelReason::NONE;
  double active_spectral_score_ = 0.0;
  double accumulated_score_ = 0.0;
  int64_t consecutive_reuse_ = 0;
  double residual_ema_ = 0.0;
  bool has_residual_ema_ = false;

  torch::Tensor gate_reference_video_;
  torch::Tensor spectral_weight_;
  bool spectral_weight_ready_ = false;

  ModalityTrack video_track_;
  ModalityTrack audio_track_;

  int64_t total_steps_ = 0;
  int64_t full_steps_ = 0;
  int64_t reuse_steps_ = 0;
  int64_t correction_steps_ = 0;
  int64_t peer_refresh_steps_ = 0;
  int64_t peak_cache_bytes_ = 0;
  std::vector<AccelStepLog> step_logs_;
  AccelStepLog current_log_;
};

}  // namespace xllm

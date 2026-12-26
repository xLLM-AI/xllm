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

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace xllm {

enum class DiffusionBranch : int8_t {
  REFRESH = 0,
  REUSE = 1,
};

enum class DiffusionRefreshReason : int8_t {
  NONE = 0,
  DISABLED = 1,
  WARMUP_INITIAL = 2,
  FORCE_LAST_STEP = 3,
  SPECTRAL_GATE = 4,
  MAX_CONSECUTIVE_REUSE = 5,
  CACHE_NOT_READY = 6,
  INVALID_CONFIG = 7,
  INVALID_STATE = 8,
  INVALID_TIMESTEP = 9,
  INVALID_ESTIMATE = 10,
  PEER_FALLBACK = 11,
};

enum class DiffusionStepPhase : int8_t {
  IDLE = 0,
  BEFORE_DONE = 1,
  AFTER_DONE = 2,
  SCHEDULER_DONE = 3,
  CORRECTION_DONE = 4,
};

struct DiffusionAccelConfig {
  bool enabled = false;
  double threshold = 0.3;
  double power = 3.0;
  double raic_gain = 1.0;
  double raic_gain_audio = -1.0;
  int64_t max_consecutive_reuse = 0;
  bool force_last_step_refresh = true;
  int64_t warmup_full_steps = 1;
  int64_t tail_full_steps = 1;
  double sgve_beta_video = 1.0;
  double sgve_beta_audio = 1.0;
  bool use_denoised_x0_extrap = false;
  double audio_gate_weight = 0.0;
  double alpha_max = 4.0;
  double min_secant_norm_sq = 1e-12;
  double eps = 1e-6;
  bool log_steps = false;
  bool use_3d_fft = true;
};

struct DiffusionGridShape {
  int64_t t = 0;
  int64_t h = 0;
  int64_t w = 0;
};

struct DiffusionVelocityPair {
  torch::Tensor video;
  torch::Tensor audio;
};

struct DiffusionBeforeStepResult {
  DiffusionBranch branch = DiffusionBranch::REFRESH;
  DiffusionRefreshReason reason = DiffusionRefreshReason::NONE;
  torch::Tensor video_velocity;
  torch::Tensor audio_velocity;
  double gate_score = 0.0;
  double accumulated_gate_score = 0.0;
  double gate_ms = 0.0;
  double sync_ms = 0.0;
  double forward_ms = 0.0;
};

struct DiffusionAfterStepResult {
  torch::Tensor video_velocity;
  torch::Tensor audio_velocity;
  bool has_video_correction = false;
  bool has_audio_correction = false;
  double estimate_ms = 0.0;
  double video_alpha = 0.0;
  double audio_alpha = 0.0;
};

struct DiffusionApplyCorrectionResult {
  bool applied_video = false;
  bool applied_audio = false;
  double correction_ms = 0.0;
};

struct DiffusionStepLogEntry {
  int64_t step = 0;
  DiffusionBranch branch = DiffusionBranch::REFRESH;
  DiffusionRefreshReason reason = DiffusionRefreshReason::NONE;
  double video_t = 0.0;
  double audio_t = 0.0;
  double gate_score = 0.0;
  double accumulated_gate_score = 0.0;
  double video_alpha = 0.0;
  double audio_alpha = 0.0;
  bool correction_applied_video = false;
  bool correction_applied_audio = false;
  double gate_ms = 0.0;
  double sync_ms = 0.0;
  double forward_ms = 0.0;
  double estimate_ms = 0.0;
  double scheduler_ms = 0.0;
  double correction_ms = 0.0;
  int64_t active_cache_bytes = 0;
};

struct DiffusionAccelRequestSummary {
  std::string request_id;
  bool enabled = false;
  int64_t total_steps = 0;
  int64_t full_dit_steps = 0;
  int64_t reuse_steps = 0;
  int64_t correction_count = 0;
  int64_t peer_fallback_count = 0;
  int64_t peak_cache_bytes = 0;
  int64_t active_cache_bytes = 0;
  double gate_ms = 0.0;
  double sync_ms = 0.0;
  double forward_ms = 0.0;
  double estimate_ms = 0.0;
  double scheduler_ms = 0.0;
  double correction_ms = 0.0;
};

using DiffusionDitForwardFn = std::function<DiffusionVelocityPair()>;
using DiffusionSchedulerStepFn =
    std::function<torch::Tensor(const torch::Tensor& velocity,
                                const torch::Tensor& timestep,
                                const torch::Tensor& suffix_rows)>;
// Synchronizes {force_refresh_flag, local_refresh_flag} across all ranks and
// returns {global_any_force_refresh, global_any_want_refresh}.
using DiffusionDecisionSyncFn =
    std::function<std::array<int32_t, 2>(int32_t local_force_refresh,
                                         int32_t local_want_refresh)>;

const char* diffusion_branch_name(DiffusionBranch branch);
const char* diffusion_refresh_reason_name(DiffusionRefreshReason reason);

}  // namespace xllm

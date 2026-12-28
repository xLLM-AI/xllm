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

// Runtime branch selected for one joint denoising step.
enum class AccelBranch : int8_t {
  REFRESH = 0,
  REUSE = 1,
};

// Why a step ran the full denoiser or reused an estimated velocity.
enum class AccelReason : int8_t {
  NONE = 0,
  DISABLED = 1,
  WARMUP = 2,
  TAIL = 3,
  SPECTRAL_GATE = 4,
  MAX_REUSE = 5,
  CACHE_NOT_READY = 6,
  INVALID_OPTIONS = 7,
  INVALID_TIMESTEP = 8,
  INVALID_STATE = 9,
  INVALID_ESTIMATE = 10,
  PEER_REFRESH = 11,
  ERROR_BUDGET = 12,
};

// Per-request options copied from DiTConfig when acceleration is enabled.
struct DiffusionAccelOptions {
  bool enabled = false;
  double threshold = 0.3;
  double power = 3.0;
  double raic_gain = 1.0;
  double velocity_gain = 0.5;
  double error_budget = 0.0;
  int64_t warmup_steps = 1;
  int64_t tail_steps = 1;
  int64_t max_reuse_steps = 0;
  bool log_steps = false;
  double eps = 1e-6;
};

// Video patch grid (frames, height patches, width patches).
struct DiffusionGridShape {
  int64_t frames = 0;
  int64_t height = 0;
  int64_t width = 0;
};

struct AccelVelocityPair {
  torch::Tensor video;
  torch::Tensor audio;
};

struct AccelBeforeResult {
  AccelBranch branch = AccelBranch::REFRESH;
  AccelReason reason = AccelReason::NONE;
  torch::Tensor video_velocity;
  torch::Tensor audio_velocity;
  double spectral_score = 0.0;
  double accumulated_score = 0.0;
};

struct AccelAfterResult {
  torch::Tensor video_velocity;
  torch::Tensor audio_velocity;
  bool has_video_correction = false;
  bool has_audio_correction = false;
  double video_scale = 0.0;
  double audio_scale = 0.0;
};

struct AccelApplyResult {
  bool applied_video = false;
  bool applied_audio = false;
};

struct AccelStepLog {
  int64_t step = 0;
  AccelBranch branch = AccelBranch::REFRESH;
  AccelReason reason = AccelReason::NONE;
  double video_t = 0.0;
  double audio_t = 0.0;
  double spectral_score = 0.0;
  double accumulated_score = 0.0;
  bool corrected_video = false;
  bool corrected_audio = false;
  double gate_ms = 0.0;
  double sync_ms = 0.0;
  double forward_ms = 0.0;
  double estimate_ms = 0.0;
  double scheduler_ms = 0.0;
  double correction_ms = 0.0;
  int64_t cache_bytes = 0;
};

struct AccelSummary {
  int64_t total_steps = 0;
  int64_t full_steps = 0;
  int64_t reuse_steps = 0;
  int64_t corrections = 0;
  int64_t peer_refresh = 0;
  int64_t peak_cache_bytes = 0;
  int64_t active_cache_bytes = 0;
};

using AccelForwardFn = std::function<AccelVelocityPair()>;
using AccelSchedulerStepFn =
    std::function<torch::Tensor(const torch::Tensor& velocity,
                                const torch::Tensor& timestep,
                                const torch::Tensor& sample)>;
// The callback reduces (local_force, local_want) across all participating
// ranks and returns (global_any_force, global_any_want).
using AccelDecisionSyncFn =
    std::function<std::array<int32_t, 2>(int32_t local_force,
                                         int32_t local_want)>;

const char* accel_branch_name(AccelBranch branch);
const char* accel_reason_name(AccelReason reason);

}  // namespace xllm

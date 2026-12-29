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
#include <torch/types.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "models/dit/acceleration/h3_spectral.h"
#include "models/dit/acceleration/h3_trajectory.h"

namespace xllm::h3 {

struct Config {
  bool enabled = false;
  double threshold = 0.3;
  double power = 3.0;
};

inline Config read_config() {
  Config config;
  const char* enabled = std::getenv("XLLM_H3_ACCEL_ENABLED");
  if (enabled == nullptr || std::string_view(enabled) == "0") {
    return config;
  }
  CHECK(std::string_view(enabled) == "1")
      << "XLLM_H3_ACCEL_ENABLED must be 0 or 1";
  config.enabled = true;
  const auto read_number = [](const char* name, double fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr) {
      return fallback;
    }
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    CHECK(end != value && *end == '\0' && std::isfinite(parsed))
        << "Invalid " << name;
    return parsed;
  };
  config.threshold = read_number("XLLM_H3_ACCEL_THRESHOLD", config.threshold);
  config.power = read_number("XLLM_H3_ACCEL_POWER", config.power);
  CHECK_GE(config.threshold, 0.0);
  CHECK_GT(config.power, 0.0);
  return config;
}

struct Request {
  int64_t id;
  Grid grid;
  int64_t video_prefix;
  int64_t audio_prefix;
};

struct Pair {
  torch::Tensor video;
  torch::Tensor audio;
};

struct Decision {
  bool refresh;
  bool discard_history;
  const char* reason;
  Pair raw;
  Pair coefficients;
};

using Reduce = std::function<void(torch::Tensor&)>;

class Strategy final {
 public:
  static std::unique_ptr<Strategy> initialize(Request request,
                                              Config config,
                                              std::vector<double> video_grid,
                                              std::vector<double> audio_grid,
                                              Reduce reduce) {
    if (!config.enabled) {
      return nullptr;
    }
    CHECK_GE(video_grid.size(), 2u);
    CHECK_EQ(video_grid.size(), audio_grid.size());
    CHECK(std::isfinite(config.threshold) && config.threshold >= 0.0);
    CHECK(std::isfinite(config.power) && config.power > 0.0);
    return std::unique_ptr<Strategy>(new Strategy(request,
                                                  config,
                                                  std::move(video_grid),
                                                  std::move(audio_grid),
                                                  std::move(reduce)));
  }

  Strategy(const Strategy&) = delete;
  Strategy& operator=(const Strategy&) = delete;

  Pair suffix(const Pair& rows) const {
    return {rows.video.slice(1, request_.video_prefix),
            rows.audio.slice(1, request_.audio_prefix)};
  }

  // All ranks run the probe (which includes a TP projection) in the same
  // order, even on a local cache miss. Only the voted branch may call DiT.
  template <typename Probe, typename OnGate, typename Forward>
  Decision before_step(int64_t step,
                       const Pair& rows,
                       Probe probe,
                       OnGate on_gate,
                       Forward forward) {
    CHECK_EQ(step, video_.position()) << "H3 request " << request_.id;
    CHECK_EQ(step, audio_.position());
    CHECK_LT(step, steps_);
    const Pair states = suffix(rows);
    const bool endpoint = step == 0 || step + 1 == steps_;
    double change = 0.0;
    if (!endpoint && config_.threshold > 0.0) {
      change = gate_.observe(probe(states.video), video_.time());
    }
    const bool ready = video_.ready() && audio_.ready();
    const bool interval = video_.valid_interval() && audio_.valid_interval();
    Pair coefficients;
    if (ready && interval) {
      coefficients = {video_.project(states.video),
                      audio_.project(states.audio)};
    }
    const bool invalid_estimate = ready && (!coefficients.video.defined() ||
                                            !coefficients.audio.defined());
    torch::Tensor votes =
        torch::tensor(
            {static_cast<int32_t>(!ready),
             static_cast<int32_t>(ready),
             static_cast<int32_t>(!interval),
             static_cast<int32_t>(!std::isfinite(change)),
             static_cast<int32_t>(invalid_estimate),
             static_cast<int32_t>(change >= config_.threshold)},
            torch::TensorOptions().dtype(torch::kInt32).device(
                rows.video.device()));
    reduce_(votes);
    const torch::Tensor host = votes.cpu();
    const int32_t* flags = host.data_ptr<int32_t>();
    const bool discard =
        (flags[0] && flags[1]) || flags[2] || flags[3] || flags[4];
    const char* reason = "reuse";
    if (flags[2]) {
      reason = "invalid_interval";
    } else if (flags[3]) {
      reason = "invalid_spectrum";
    } else if (flags[4]) {
      reason = "invalid_estimate";
    } else if (flags[0]) {
      reason = "cache_not_ready";
    } else if (endpoint) {
      reason = "endpoint";
    } else if (flags[5]) {
      reason = "spectrum";
    }
    const bool refresh = discard || flags[0] || endpoint || flags[5];
    if (refresh) {
      gate_.refreshed();
    }
    if (discard) {
      gate_.reset();
    }
    on_gate();
    Pair raw;
    if (refresh) {
      raw = suffix(forward());
    }
    return {refresh, discard, reason, std::move(raw), std::move(coefficients)};
  }

  Pair after_step(const Pair& rows, const Decision& decision) {
    if (!decision.refresh) {
      Pair velocity{video_.estimate(decision.coefficients.video),
                    audio_.estimate(decision.coefficients.audio)};
      video_.reuse();
      audio_.reuse();
      return velocity;
    }
    const Pair states = suffix(rows);
    const Pair& raw = decision.raw;
    CHECK(raw.video.sizes() == states.video.sizes() &&
          raw.audio.sizes() == states.audio.sizes());
    CHECK(!any_invalid(!finite_tensor(raw.video) || !finite_tensor(raw.audio),
                       rows.video.device()))
        << "Nonfinite native H3 velocity";
    video_.observe(states.video,
                   raw.video,
                   decision.coefficients.video,
                   decision.discard_history);
    audio_.observe(states.audio,
                   raw.audio,
                   decision.coefficients.audio,
                   decision.discard_history);
    return raw;
  }

  template <typename Scheduler>
  void scheduler_step(Pair& rows,
                      const Pair& velocity,
                      Scheduler& video_scheduler,
                      Scheduler& audio_scheduler) {
    advance(rows.video,
            request_.video_prefix,
            velocity.video,
            video_scheduler,
            video_cursor_);
    advance(rows.audio,
            request_.audio_prefix,
            velocity.audio,
            audio_scheduler,
            audio_cursor_);
  }

  bool apply_correction(const Pair& rows) {
    if (!video_.pending().defined() && !audio_.pending().defined()) {
      return false;
    }
    const Pair states = suffix(rows);
    torch::Tensor next_video = states.video + video_.pending();
    torch::Tensor next_audio = states.audio + audio_.pending();
    const bool valid =
        !any_invalid(!finite_tensor(next_video) || !finite_tensor(next_audio),
                     states.video.device());
    if (valid) {
      states.video.copy_(next_video);
      states.audio.copy_(next_audio);
    }
    video_.finish_interval();
    audio_.finish_interval();
    return valid;
  }

  bool verify_step(int64_t step) const {
    return video_cursor_ == step + 1 && audio_cursor_ == step + 1 &&
           video_.position() == video_cursor_ &&
           audio_.position() == audio_cursor_ && !video_.pending().defined() &&
           !audio_.pending().defined();
  }

  int64_t bytes() const {
    return gate_.bytes() + video_.bytes() + audio_.bytes();
  }

  void reset() {
    gate_.reset();
    video_.reset();
    audio_.reset();
    video_cursor_ = 0;
    audio_cursor_ = 0;
  }

 private:
  Strategy(Request request,
           Config config,
           std::vector<double> video_grid,
           std::vector<double> audio_grid,
           Reduce reduce)
      : request_(request),
        config_(config),
        steps_(static_cast<int64_t>(video_grid.size()) - 1),
        gate_(request.grid, config.threshold, config.power),
        video_(std::move(video_grid)),
        audio_(std::move(audio_grid)),
        reduce_(std::move(reduce)) {}

  bool any_invalid(bool invalid, torch::Device device) const {
    torch::Tensor vote =
        torch::full({1},
                    static_cast<int32_t>(invalid),
                    torch::dtype(torch::kInt32).device(device));
    reduce_(vote);
    return vote.item<int32_t>() != 0;
  }

  // v0.12.0 keeps the native cursor private. Count only successful calls
  // and select the native timestep directly from that modality's cursor.
  template <typename Scheduler>
  static void advance(torch::Tensor& rows,
                      int64_t prefix,
                      const torch::Tensor& velocity,
                      Scheduler& scheduler,
                      int64_t& cursor) {
    torch::Tensor generated = rows.slice(1, prefix);
    torch::Tensor next =
        scheduler.step(velocity, scheduler.timesteps()[cursor], generated);
    ++cursor;
    if (prefix > 0) {
      generated.copy_(next);
    } else {
      rows = std::move(next);
    }
  }

  Request request_;
  Config config_;
  int64_t steps_;
  SpectralGate gate_;
  Trajectory video_;
  Trajectory audio_;
  Reduce reduce_;
  int64_t video_cursor_ = 0;
  int64_t audio_cursor_ = 0;
};

}  // namespace xllm::h3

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
#if defined(USE_NPU)
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUEvent.h>
#include <torch_npu/torch_npu.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "core/util/hash_util.h"

namespace xllm::h3 {

// Opt-in for serial evaluation requests. Retain no device tensors. All I/O,
// input fingerprints and report construction stay outside the denoising clock.
class Evaluation final {
 public:
  explicit Evaluation(int64_t id,
                      int64_t rank,
                      int64_t seed,
                      int64_t sampling_rate,
                      bool enabled,
                      double threshold,
                      double power,
                      torch::Device device)
      : rank_(rank),
        enabled_(enabled),
        device_(device),
        report_({{"id", id},
                 {"rank", rank},
                 {"seed", seed},
                 {"sampling_rate", sampling_rate},
                 {"enabled", enabled},
                 {"threshold", threshold},
                 {"power", power}}) {
    const char* root = std::getenv("XLLM_H3_EVAL_DIR");
    CHECK(root != nullptr && *root != '\0');
    directory_ = std::filesystem::path(root) / std::to_string(id);
    std::filesystem::create_directories(directory_);
    steps_.reserve(/*new_cap=*/49);
    synchronize();
    record_memory(/*before=*/true);
  }

  void begin(const torch::Tensor& video,
             const torch::Tensor& audio,
             const torch::Tensor& prompt,
             const torch::Tensor& tags) {
    report_["noise_hash"] = fingerprint(video) + fingerprint(audio);
    report_["embedding_hash"] = fingerprint(prompt) + fingerprint(tags);
    synchronize();
    begin_ = Clock::now();
  }

  void start_step(int64_t step, double t_video, double t_audio) {
    Step& entry = steps_.emplace_back();
    entry.step = step;
    entry.t_video = t_video;
    entry.t_audio = t_audio;
    mark(Stage::START);
  }

  void mark_gate() { mark(Stage::GATE); }
  void mark_dit() { mark(Stage::DIT); }
  void mark_estimate() { mark(Stage::ESTIMATE); }
  void mark_scheduler() { mark(Stage::SCHEDULER); }
  void mark_correction() { mark(Stage::CORRECTION); }

  void mark_verify(bool refresh,
                   const char* reason,
                   bool corrected,
                   int64_t cache_bytes) {
    mark(Stage::VERIFY);
    Step& entry = steps_.back();
    entry.refresh = refresh;
    entry.reason = reason;
    entry.corrected = corrected;
    entry.cache_bytes = cache_bytes;
    cache_peak_bytes_ = std::max(cache_peak_bytes_, cache_bytes);
  }

  void end() {
    synchronize();
    denoise_ms_ =
        std::chrono::duration<double, std::milli>(Clock::now() - begin_)
            .count();
  }

  void write(int64_t cache_after_bytes) {
    synchronize();
    record_memory(/*before=*/false);
    report_["cache_peak_bytes"] = cache_peak_bytes_;
    report_["cache_after_bytes"] = cache_after_bytes;
    report_["denoise_ms"] = denoise_ms_;
    report_["device"] = device_.str();
    auto& steps = report_["steps"];
    steps = nlohmann::json::array();
    for (const Step& s : steps_) {
      steps.push_back(
          {{"step", s.step},
           {"branch", s.refresh ? "refresh" : "reuse"},
           {"reason", s.reason},
           {"corrected", s.corrected},
           {"video_position", s.step + 1},
           {"audio_position", s.step + 1},
           {"t_video", s.t_video},
           {"t_audio", s.t_audio},
           {"cache_bytes", s.cache_bytes},
           {"gate_ms",
            enabled_ ? duration_ms(s, Stage::START, Stage::GATE) : 0.0},
           {"dit_ms",
            s.refresh ? duration_ms(s, Stage::GATE, Stage::DIT) : 0.0},
           {"estimate_ms",
            enabled_ ? duration_ms(s, Stage::DIT, Stage::ESTIMATE) : 0.0},
           {"scheduler_ms", duration_ms(s, Stage::ESTIMATE, Stage::SCHEDULER)},
           {"correction_ms",
            enabled_ ? duration_ms(s, Stage::SCHEDULER, Stage::CORRECTION)
                     : 0.0},
           {"verify_ms",
            enabled_ ? duration_ms(s, Stage::CORRECTION, Stage::VERIFY)
                     : 0.0}});
    }
    const auto file = directory_ / ("rank_" + std::to_string(rank_) + ".json");
    std::ofstream out(file);
    out << report_.dump(2) << '\n';
    out.close();
    CHECK(out) << "Failed writing " << file;
  }

  void write_media(const torch::Tensor& video,
                   const torch::Tensor& audio) const {
    if (rank_ != 0) {
      return;
    }
    // Match mm_codec's FP32 clamp and uint8 truncation before RGB-to-YUV.
    const torch::Tensor pixels = video.squeeze(0).permute({0, 2, 3, 1}).cpu();
    CHECK(torch::isfinite(pixels).all().item<bool>());
    const torch::Tensor rgb =
        pixels.mul(255.0).clamp_(0, 255).to(torch::kUInt8).contiguous();
    write_tensor("video.rgb", rgb);
    // H3 decodes one mono waveform per channel, laid out as [2, 1, S].
    const torch::Tensor waveform =
        audio.to(torch::kCPU, torch::kFloat32).contiguous();
    write_tensor("audio.f32", waveform);
  }

 private:
  using Clock = std::chrono::steady_clock;

  static std::string fingerprint(const torch::Tensor& tensor) {
    const XXH3Key key = xllm::hash_tensor(tensor.cpu());
    constexpr char kHex[] = "0123456789abcdef";
    std::string result;
    result.reserve(2 * sizeof(key.data));
    for (uint8_t byte : key.data) {
      result += kHex[byte >> 4];
      result += kHex[byte & 15];
    }
    return result;
  }

  void write_tensor(const char* name, const torch::Tensor& tensor) const {
    std::ofstream out(directory_ / name, std::ios::binary);
    out.write(static_cast<const char*>(tensor.data_ptr()),
              static_cast<std::streamsize>(tensor.nbytes()));
    out.close();
    CHECK(out) << "Failed writing " << directory_ / name;
  }

  enum class Stage : uint8_t {
    START,
    GATE,
    DIT,
    ESTIMATE,
    SCHEDULER,
    CORRECTION,
    VERIFY,
    COUNT
  };

  struct Timestamp {
#if defined(USE_NPU)
    c10_npu::NPUEvent event{ACL_EVENT_TIME_LINE | ACL_EVENT_SYNC};
#else
    Clock::time_point time;
#endif
  };

  struct Step {
    int64_t step;
    double t_video;
    double t_audio;
    std::array<Timestamp, static_cast<size_t>(Stage::COUNT)> marks;
    bool refresh;
    std::string reason;
    bool corrected;
    int64_t cache_bytes;
  };

  void mark(Stage stage) {
    Timestamp& point = steps_.back().marks[static_cast<size_t>(stage)];
#if defined(USE_NPU)
    point.event.record();
#else
    point.time = Clock::now();
#endif
  }

  static double duration_ms(const Step& step, Stage from, Stage to) {
    const Timestamp& start = step.marks[static_cast<size_t>(from)];
    const Timestamp& stop = step.marks[static_cast<size_t>(to)];
#if defined(USE_NPU)
    return start.event.elapsed_time(stop.event);
#else
    return std::chrono::duration<double, std::milli>(stop.time - start.time)
        .count();
#endif
  }

  static void synchronize() {
#if defined(USE_NPU)
    c10_npu::device_synchronize();
#endif
  }

  void record_memory(bool before) {
#if defined(USE_NPU)
    auto* allocator = c10_npu::NPUCachingAllocator::get();
    CHECK(allocator && allocator->initialized() &&
          allocator->name() == "native")
        << "H3 evaluation requires the native NPU allocator";
    if (before) {
      report_["stage_clock"] = "npu_current_stream_events";
      allocator->resetPeakStats(device_.index());
    }
    const auto stats = allocator->getDeviceStats(device_.index());
    constexpr size_t kAggregate =
        static_cast<size_t>(c10_npu::NPUCachingAllocator::StatType::AGGREGATE);
    const auto& allocated = stats.allocated_bytes[kAggregate];
    const auto& reserved = stats.reserved_bytes[kAggregate];
    const auto& active = stats.active_bytes[kAggregate];
    if (before) {
      report_["allocated_before_bytes"] = allocated.current;
      report_["active_before_bytes"] = active.current;
      report_["reserved_before_bytes"] = reserved.current;
    } else {
      report_["peak_allocated_bytes"] = allocated.peak;
      report_["peak_reserved_bytes"] = reserved.peak;
      report_["allocated_after_bytes"] = allocated.current;
      report_["active_after_bytes"] = active.current;
      report_["reserved_after_bytes"] = reserved.current;
    }
#else
    // CPU smoke tests can validate serialization, never NPU memory or speed.
    CHECK(device_.is_cpu()) << "H3 evaluation requires an Ascend NPU build";
    if (before) {
      report_["stage_clock"] = "cpu_steady_clock";
      report_["allocated_before_bytes"] = nullptr;
    } else {
      report_["peak_allocated_bytes"] = nullptr;
      report_["peak_reserved_bytes"] = nullptr;
      report_["allocated_after_bytes"] = nullptr;
      report_["reserved_after_bytes"] = nullptr;
    }
#endif
  }

  int64_t rank_;
  bool enabled_;
  torch::Device device_;
  nlohmann::json report_;
  std::filesystem::path directory_;
  std::vector<Step> steps_;
  Clock::time_point begin_;
  int64_t cache_peak_bytes_ = 0;
  double denoise_ms_ = 0.0;
};

}  // namespace xllm::h3

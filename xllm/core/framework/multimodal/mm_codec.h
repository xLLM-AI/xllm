/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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
#include <torch/types.h>

#include <functional>
#include <opencv2/opencv.hpp>
#include <string>
#include <string_view>

#include "core/framework/multimodal/mm_type.h"

namespace xllm {

// Charge decoded output bytes incrementally across concurrent media sources.
using ReserveMediaBytes = std::function<bool(size_t)>;

class OpenCVImageDecoder {
 public:
  OpenCVImageDecoder() = default;
  ~OpenCVImageDecoder() = default;

  bool decode(std::string_view raw_data,
              torch::Tensor& t,
              const ReserveMediaBytes& reserve = {});
};

class OpenCVImageEncoder {
 public:
  OpenCVImageEncoder() = default;
  ~OpenCVImageEncoder() = default;

  bool encode(const torch::Tensor& t, std::string& raw_data);

 private:
  bool valid(const torch::Tensor& t);
};

class FFmpegVideoDecoder {
 public:
  explicit FFmpegVideoDecoder(const VideoFrameSampler* sampler = nullptr)
      : sampler_(sampler) {}
  ~FFmpegVideoDecoder() = default;

  bool decode(std::string_view raw_data,
              torch::Tensor& t,
              VideoMetadata& meta,
              const ReserveMediaBytes& reserve = {});

 private:
  const VideoFrameSampler* sampler_;
};

class FFmpegAudioDecoder {
 public:
  // A positive budget bounds decode and flush. On failure, meta.duration
  // reports the attempted duration; zero leaves decoding unrestricted.
  explicit FFmpegAudioDecoder(double max_duration_s = 0.0)
      : max_duration_s_(max_duration_s) {}
  ~FFmpegAudioDecoder() = default;

  bool decode(std::string_view raw_data,
              torch::Tensor& t,
              AudioMetadata& meta,
              int64_t target_sr = 16000,
              int32_t target_channels = 1,
              const ReserveMediaBytes& reserve = {});

 private:
  double max_duration_s_ = 0.0;
};

class FFmpegVideoEncoder final {
 public:
  FFmpegVideoEncoder() = default;
  ~FFmpegVideoEncoder() = default;

  // Preserve planar interpretation when both channel axes have size three.
  static bool is_packed_rgb24(const torch::Tensor& video) {
    return video.scalar_type() == torch::kUInt8 && video.dim() == 4 &&
           video.size(1) != 3 && video.size(3) == 3;
  }

  // Encode CPU RGB frames as planar [T,3,H,W] float32 in [0,1] or uint8,
  // or as contiguous packed [T,H,W,3] uint8.
  bool encode(const torch::Tensor& video,
              double fps,
              const std::string& format,
              std::string& raw_data);

  bool encode(const torch::Tensor& video,
              const torch::Tensor& audio,
              double fps,
              int32_t sample_rate,
              const std::string& format,
              std::string& raw_data);
};
}  // namespace xllm

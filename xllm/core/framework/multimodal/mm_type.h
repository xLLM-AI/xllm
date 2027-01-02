/* Copyright 2025-2026 The xLLM Authors.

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

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace xllm {

class MMType {
 public:
  enum Value : uint32_t {
    NONE = 0,
    IMAGE = 1 << 0,
    VIDEO = 1 << 1,
    AUDIO = 1 << 2,
    EMBEDDING = 1 << 3
  };

  MMType() = default;
  constexpr MMType(Value v) : value_(v) {}
  constexpr operator Value() const { return value_; }
  explicit operator bool() const = delete;

  constexpr bool operator==(MMType rhs) const { return value_ == rhs.value_; }
  constexpr bool operator!=(MMType rhs) const { return value_ != rhs.value_; }

  constexpr bool operator==(Value v) const { return value_ == v; }
  constexpr bool operator!=(Value v) const { return value_ != v; }

  std::optional<std::string> to_string() const;

 private:
  Value value_ = Value::NONE;
};

// Only valid for IMAGE / VIDEO / AUDIO multimodal items.
struct EncoderModality {
  const MMType::Value type_;
  const char* const mask_key_;
};

inline constexpr std::array kEncoderModalities{
    EncoderModality{MMType::IMAGE, "image|mask"},
    EncoderModality{MMType::VIDEO, "video|mask"},
    EncoderModality{MMType::AUDIO, "audio|mask"},
};

std::string get_embedding_key(MMType type);

struct ImageMetadata {
  int32_t height = 0;
  int32_t width = 0;
};

struct VideoMetadata {
  double fps = 0.0;              // original fps
  int32_t total_num_frames = 0;  // original frames
  double duration = 0.0;
  double sampled_fps = 0.0;
  // When defined, the video has already been sampled at these source indices.
  // total_num_frames and fps still describe the original stream.
  torch::Tensor frame_indices;
  std::vector<double> timestamps;
};

class VideoFrameSampler {
 public:
  virtual ~VideoFrameSampler() = default;

  // Return contiguous, nondecreasing CPU int64 source indices. An undefined
  // or empty tensor leaves sampling to the processor after full decode.
  virtual torch::Tensor sample_frames(const VideoMetadata& metadata) const = 0;
};

struct AudioMetadata {
  int32_t sample_rate = 0;
  int32_t num_channels = 0;
  double duration = 0.0;
};

}  // namespace xllm

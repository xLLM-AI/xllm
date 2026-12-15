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
#include <fcntl.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string_view>
#include <vector>

#include "core/framework/multimodal/image_decode_limits.h"

namespace {
// Downstream multimodal preprocess expects a 3-channel RGB image. For BGRA
// input, blend alpha onto a white background instead of dropping alpha
// directly, so transparent regions keep visually stable colors.
void blend_bgra_to_rgb_with_white_background(const cv::Mat& image,
                                             cv::Mat& rgb_image) {
  rgb_image = cv::Mat(image.rows, image.cols, CV_8UC3);

  for (int32_t row = 0; row < image.rows; ++row) {
    const cv::Vec4b* src_row = image.ptr<cv::Vec4b>(row);
    cv::Vec3b* dst_row = rgb_image.ptr<cv::Vec3b>(row);

    for (int32_t col = 0; col < image.cols; ++col) {
      const float alpha = src_row[col][3] / 255.0f;
      const float blue = src_row[col][0];
      const float green = src_row[col][1];
      const float red = src_row[col][2];

      dst_row[col][0] = static_cast<uint8_t>(
          std::round(red * alpha + 255.0f * (1.0f - alpha)));
      dst_row[col][1] = static_cast<uint8_t>(
          std::round(green * alpha + 255.0f * (1.0f - alpha)));
      dst_row[col][2] = static_cast<uint8_t>(
          std::round(blue * alpha + 255.0f * (1.0f - alpha)));
    }
  }
}

// OpenCV decodes different image formats into different channel layouts:
// 1 channel -> GRAY, 3 channels -> BGR, 4 channels -> BGRA. Normalize them
// here so the decoder path always returns a 3-channel RGB image.
void convert_decoded_image_to_rgb(const cv::Mat& image, cv::Mat& rgb_image) {
  const int32_t channels = image.channels();

  if (channels == 4) {
    blend_bgra_to_rgb_with_white_background(image, rgb_image);
  } else if (channels == 3) {
    cv::cvtColor(image, rgb_image, cv::COLOR_BGR2RGB);
  } else if (channels == 1) {
    cv::cvtColor(image, rgb_image, cv::COLOR_GRAY2RGB);
  } else {
    return;
  }
}

bool parse_positive(std::string_view text, int32_t& value) {
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), value);
  return result.ec == std::errc{} && result.ptr == text.data() + text.size() &&
         value > 0;
}

bool transfer_bytes(int32_t fd, uint8_t* data, size_t size) {
  size_t offset = 0;
  while (offset < size) {
    const ssize_t n = fd == STDIN_FILENO
                          ? read(fd, data + offset, size - offset)
                          : write(fd, data + offset, size - offset);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n <= 0) {
      return false;
    }
    offset += n;
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  int32_t width = 0;
  int32_t height = 0;
  int32_t channels = 0;
  int32_t memory_mib = 0;
  if (argc != 5 || !parse_positive(argv[1], width) ||
      !parse_positive(argv[2], height) || !parse_positive(argv[3], channels) ||
      (channels != 3 && channels != 4) ||
      !parse_positive(argv[4], memory_mib)) {
    return 1;
  }
  const uint64_t bytes = static_cast<uint64_t>(width) * height * channels;
  const rlim_t memory = static_cast<rlim_t>(memory_mib) * 1024 * 1024;
  const rlimit address_space{memory, memory};
  const rlimit file_size{bytes, bytes};
  const rlimit no_core{0, 0};
  // Keep the file size cap while allowing incidental library writes to fail.
  if (setrlimit(RLIMIT_AS, &address_space) != 0 ||
      signal(SIGXFSZ, SIG_IGN) == SIG_ERR ||
      setrlimit(RLIMIT_FSIZE, &file_size) != 0 ||
      setrlimit(RLIMIT_CORE, &no_core) != 0 ||
      prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
    return 1;
  }
#if !(defined(__GLIBC__) && __GLIBC_PREREQ(2, 34))
  if (syscall(SYS_close_range, STDERR_FILENO + 1, ~0U, 0U) != 0) {
    return 1;
  }
#endif
  // Preserve the pixel stream and discard stdout diagnostics from libraries.
  const int32_t output_fd = dup(STDOUT_FILENO);
  if (output_fd < 0) {
    return 1;
  }
  const int32_t null_fd = open("/dev/null", O_WRONLY | O_CLOEXEC);
  if (null_fd < 0) {
    return 1;
  }
  if (dup2(null_fd, STDOUT_FILENO) < 0) {
    return 1;
  }
  close(null_fd);
  struct stat input;
  if (fstat(STDIN_FILENO, &input) != 0 || input.st_size <= 0 ||
      static_cast<uint64_t>(input.st_size) > xllm::kMaxEncodedImageBytes) {
    return 1;
  }
  try {
    cv::setNumThreads(1);
    std::vector<uint8_t> encoded(input.st_size);
    if (!transfer_bytes(STDIN_FILENO, encoded.data(), encoded.size())) {
      return 1;
    }
    const cv::Mat image = cv::imdecode(encoded, cv::IMREAD_UNCHANGED);
    if (image.empty() || image.cols != width || image.rows != height ||
        image.depth() != CV_8U ||
        (image.channels() != 1 && image.channels() != 3 &&
         image.channels() != 4)) {
      return 1;
    }
    cv::Mat result;
    if (channels == 3) {
      convert_decoded_image_to_rgb(image, result);
    } else {
      int32_t conversion = cv::COLOR_BGRA2RGBA;
      if (image.channels() == 1) {
        conversion = cv::COLOR_GRAY2RGBA;
      } else if (image.channels() == 3) {
        conversion = cv::COLOR_BGR2RGBA;
      }
      cv::cvtColor(image, result, conversion);
    }
    return result.isContinuous() &&
                   transfer_bytes(output_fd, result.data, bytes)
               ? 0
               : 1;
  } catch (const cv::Exception&) {
    return 1;
  } catch (const std::bad_alloc&) {
    return 1;
  }
}

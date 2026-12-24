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

#include <torch/torch.h>

#include <cstdint>

#include "models/dit/utils/lanczos_resample.h"

namespace xllm::dit {

// Reference images and video frames arrive as CPU uint8 pixels in BCHW order.
inline torch::Tensor resize_lanczos(const torch::Tensor& images,
                                    int64_t height,
                                    int64_t width) {
  const int64_t channels = images.size(1);
  torch::Tensor resized =
      torch::empty({images.size(0), channels, height, width}, torch::kUInt8);
  // Lanczos expects packed HWC pixels. Reuse one scratch buffer for all frames.
  torch::Tensor hwc_out =
      torch::empty({height, width, channels}, torch::kUInt8);
  for (int64_t i = 0; i < images.size(0); ++i) {
    const torch::Tensor hwc_image = images[i].permute({1, 2, 0}).contiguous();
    lanczos::resize_8bpc(hwc_image.data_ptr<uint8_t>(),
                         static_cast<int32_t>(images.size(3)),
                         static_cast<int32_t>(images.size(2)),
                         static_cast<int32_t>(channels),
                         static_cast<int32_t>(width),
                         static_cast<int32_t>(height),
                         hwc_out.data_ptr<uint8_t>());
    resized[i].copy_(hwc_out.permute({2, 0, 1}));
  }
  return resized;
}

}  // namespace xllm::dit

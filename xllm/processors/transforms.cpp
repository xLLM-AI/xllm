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

#include "processors/transforms.h"

#include <glog/logging.h>
#include <torch/torch.h>

namespace xllm::transforms {

torch::Tensor resize(const torch::Tensor& image,
                     const std::vector<int64_t>& size,
                     int32_t resample,
                     bool antialias) {
  if (image.dim() != 3 && image.dim() != 4) {
    LOG(FATAL) << "Input image must be a 3D or 4D tensor "
               << "((C x H x W) or (N x C x H x W)).";
  }
  auto options = torch::nn::functional::InterpolateFuncOptions()
                     .size(size)
                     .align_corners(false)
                     .antialias(antialias);
  switch (resample) {
    case 1:
      options.mode(torch::kNearest);
      break;
    case 2:
      options.mode(torch::kBilinear);
      break;
    case 3:
      options.mode(torch::kBicubic);
      break;
    default:
      LOG(FATAL) << "Invalid resample value. Must be one of 1, 2, or 3.";
  }
  auto input = image.dim() == 3 ? image.unsqueeze(0) : image;
  auto resized =
      torch::nn::functional::interpolate(input, options).clamp(0, 255);
  return image.dim() == 3 ? resized.squeeze(0) : resized;
}

torch::Tensor rescale(const torch::Tensor& image, double scale) {
  return image * scale;
}

torch::Tensor normalize(const torch::Tensor& image,
                        const torch::Tensor& mean,
                        const torch::Tensor& std) {
  if (image.dim() != 3 && image.dim() != 4) {
    LOG(FATAL) << "Input image must be a 3D or 4D tensor "
               << "((C, H, W) or (N, C, H, W)).";
  }

  int32_t num_channels = image.dim() == 3 ? image.size(0) : image.size(1);
  if (mean.dim() != 1 || std.dim() != 1 || mean.size(0) != num_channels ||
      std.size(0) != num_channels) {
    LOG(FATAL) << "Mean and std tensors must have the same number "
               << "of elements as the number of channels in the "
               << "image.";
  }

  auto result = image;
  if (!image.is_floating_point()) {
    result = image.to(torch::kFloat32);
  }

  auto device = image.device();
  auto options = torch::dtype(torch::kFloat32).device(device);

  auto mean_shape = image.dim() == 3 ? std::vector<int64_t>{-1, 1, 1}
                                     : std::vector<int64_t>{1, -1, 1, 1};
  auto mean_tensor = mean.to(options).reshape(mean_shape);
  auto std_tensor = std.to(options).reshape(mean_shape);

  result = result.sub(mean_tensor);
  return result.div_(std_tensor);
}

}  // namespace xllm::transforms

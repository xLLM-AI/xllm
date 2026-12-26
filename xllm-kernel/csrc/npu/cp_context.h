// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
#pragma once

#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace xllm_kernel {

inline torch::Tensor copy_indices(const std::vector<int64_t>& values,
                                  torch::Device device) {
  if (device.is_cpu()) {
    return torch::tensor(values, torch::dtype(torch::kInt64));
  }
  auto host = torch::empty(
      {static_cast<int64_t>(values.size())},
      torch::dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
  if (!values.empty()) {
    std::copy(values.begin(), values.end(), host.data_ptr<int64_t>());
  }
  return host.to(device, /*non_blocking=*/true);
}

}  // namespace xllm_kernel

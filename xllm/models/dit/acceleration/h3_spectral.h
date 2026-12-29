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

#include <torch/types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace xllm::h3 {

using Grid = std::array<int64_t, 3>;

// The SeaCache response is real, even and separable. On short H3 patch
// axes its inverse DFT is a small real circulant matrix. This avoids
// complex FFT support and device-to-host transfers of the video features.
inline torch::Tensor spectral_matrix(int64_t size, double time, double power) {
  const double t = std::clamp(time, 1e-6, 1.0 - 1e-6);
  const double sigma = 1.0 - t;
  std::vector<double> gains;
  gains.reserve(size);
  for (int64_t k = 0; k < size; ++k) {
    const double f = static_cast<double>(std::min(k, size - k)) / size;
    gains.emplace_back(t /
                       (t * t + sigma * sigma * (std::pow(f, power) + 1e-16)));
  }
  const double sum = std::accumulate(gains.begin(), gains.end(), 0.0);
  const double omega = 2.0 * std::acos(-1.0) / size;
  std::vector<float> kernel;
  kernel.reserve(size);
  for (int64_t i = 0; i < size; ++i) {
    double value = 0.0;
    for (int64_t k = 0; k < size; ++k) {
      value += gains[k] * std::cos(omega * k * i);
    }
    kernel.emplace_back(static_cast<float>(value / sum));
  }
  torch::Tensor matrix = torch::empty({size, size}, torch::kFloat32);
  float* data = matrix.data_ptr<float>();
  for (int64_t i = 0; i < size; ++i) {
    for (int64_t j = 0; j < size; ++j) {
      data[i * size + j] = kernel[(i - j + size) % size];
    }
  }
  return matrix;
}

// SpectralGate observes the same scheduler grid for every request.  Keep the
// small axis filters on the device after their first construction so that a
// 50-request evaluation does not rebuild and copy thousands of identical
// matrices.  The cache is thread-local because inference requests are already
// serialized per rank and this avoids a lock around device allocations.
struct SpectralMatrixCacheEntry {
  int64_t size;
  double time;
  double power;
  torch::Device device;
  torch::Tensor matrix;
};

inline torch::Tensor cached_spectral_matrix(int64_t size,
                                            double time,
                                            double power,
                                            torch::Device device) {
  static thread_local std::vector<SpectralMatrixCacheEntry> cache;
  for (const auto& entry : cache) {
    if (entry.size == size && entry.time == time && entry.power == power &&
        entry.device == device) {
      return entry.matrix;
    }
  }
  torch::Tensor matrix = spectral_matrix(size, time, power).to(device);
  cache.push_back({size, time, power, device, matrix});
  return matrix;
}

inline torch::Tensor filter_probe(const torch::Tensor& probe,
                                  const Grid& grid,
                                  double time,
                                  double power) {
  torch::Tensor filtered = probe.to(torch::kFloat32);
  int64_t outer = 1;
  for (int64_t size : grid) {
    torch::Tensor matrix =
        cached_spectral_matrix(size, time, power, probe.device());
    filtered = torch::matmul(matrix, filtered.reshape({outer, size, -1}));
    outer *= size;
  }
  return filtered.reshape_as(probe).to(probe.scalar_type());
}

class SpectralGate final {
 public:
  SpectralGate(Grid grid, double threshold, double power)
      : grid_(grid), threshold_(threshold), power_(power) {}

  // NaN means that this step cannot safely reuse the current history.
  double observe(const torch::Tensor& probe, double time) {
    if (!probe.defined() || probe.dim() != 3 || probe.size(0) != 1 ||
        grid_[0] <= 0 || grid_[1] <= 0 || grid_[2] <= 0 ||
        probe.size(1) != grid_[0] * grid_[1] * grid_[2] ||
        !std::isfinite(time)) {
      reset();
      return NAN;
    }
    torch::Tensor current = filter_probe(probe, grid_, time, power_);
    double distance = 0.0;
    if (previous_.defined() && previous_.sizes() == current.sizes() &&
        previous_.device() == current.device()) {
      torch::Tensor last = previous_.to(torch::kFloat32);
      distance = ((current.to(torch::kFloat32) - last).abs().mean() /
                  (last.abs().mean() + 1e-16))
                     .item<double>();
    } else if (!torch::isfinite(current).all().item<bool>()) {
      distance = NAN;
    } else {
      // A fresh probe cannot authorize reuse even with an existing secant.
      distance = threshold_;
    }
    if (!std::isfinite(distance)) {
      reset();
      return NAN;
    }
    previous_ = std::move(current);
    accumulated_ += distance;
    return accumulated_;
  }

  void refreshed() { accumulated_ = 0.0; }

  void reset() {
    previous_.reset();
    refreshed();
  }

  int64_t bytes() const {
    return previous_.defined() ? static_cast<int64_t>(previous_.nbytes()) : 0;
  }

 private:
  Grid grid_;
  double threshold_;
  double power_;
  double accumulated_ = 0.0;
  torch::Tensor previous_;
};

}  // namespace xllm::h3

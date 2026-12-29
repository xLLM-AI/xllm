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

#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace xllm::h3 {

inline int64_t tensor_bytes(const torch::Tensor& tensor) {
  return tensor.defined() ? static_cast<int64_t>(tensor.nbytes()) : 0;
}

inline bool finite_tensor(const torch::Tensor& tensor) {
  return tensor.defined() && torch::isfinite(tensor).all().item<bool>();
}

// H3 exposes the left endpoints t=1-sigma. The terminal sigma is zero.
inline std::vector<double> solver_grid(const torch::Tensor& times_cpu) {
  const float* points = times_cpu.data_ptr<float>();
  std::vector<double> times;
  times.reserve(times_cpu.numel() + 1);
  times.insert(times.end(), points, points + times_cpu.numel());
  times.emplace_back(1.0);
  return times;
}

// One request and one modality. Only observe() can change the two true
// anchors. In particular the refresh endpoint prediction uses the old pair.
class Trajectory final {
 public:
  explicit Trajectory(std::vector<double> grid) : grid_(std::move(grid)) {}

  int64_t position() const { return position_; }
  double time() const { return grid_.at(position_); }
  bool reused() const { return reuse_count_ != 0; }
  bool ready() const {
    return previous_.state.defined() && anchor_.state.defined();
  }

  bool valid_interval() const {
    const double h = step_size();
    return std::isfinite(h) && h != 0.0 &&
           (!anchor_.state.defined() || (time() - anchor_.time) * h > 0.0) &&
           (!ready() || (anchor_.time - previous_.time) * h > 0.0);
  }

  // SGVE, He et al., arXiv:2612.21869, eqs. (7)-(8). Vote on a
  // conservative FP32 magnitude bound before materializing either velocity.
  torch::Tensor project(const torch::Tensor& state) {
    if (!ready() || !valid_interval() || !matches(previous_, state) ||
        !matches(anchor_, state)) {
      return {};
    }
    if (!dx_.defined()) {
      dx_ = anchor_.state - previous_.state;
      dv_ = anchor_.velocity - previous_.velocity;
      gram_ = (dx_ * dx_).sum();
      bound_ = torch::stack({anchor_.velocity.abs().max(), dv_.abs().max()});
    }
    torch::Tensor rhs = (dx_ * (state - anchor_.state)).sum();
    torch::Tensor valid = torch::isfinite(gram_) & (gram_ > 1e-20);
    torch::Tensor coefficient = rhs / gram_.clamp_min(1e-20);
    torch::Tensor magnitude = bound_[0] + coefficient.abs() * bound_[1];
    if (!(valid & (magnitude < std::numeric_limits<float>::max()))
             .item<bool>()) {
      return {};
    }
    return coefficient;
  }

  torch::Tensor estimate(const torch::Tensor& coefficient) const {
    return anchor_.velocity + coefficient * dv_;
  }

  void reuse() {
    // The left endpoint at the last refresh contributes zero.
    moment_ += (time() - anchor_.time) * step_size();
    ++reuse_count_;
    ++position_;
  }

  void observe(const torch::Tensor& state,
               const torch::Tensor& velocity,
               const torch::Tensor& coefficient,
               bool discard_history) {
    if (discard_history) {
      clear_history();
    }
    if (reused() && coefficient.defined()) {
      const double span = time() - anchor_.time;
      // RAIC integrates endpoint residuals in solver time, not step index.
      pending_ = (velocity - estimate(coefficient)) * (moment_ / span);
    }
    previous_ = std::move(anchor_);
    // Native conditional sampling updates a view in place. A saved view
    // would silently advance the anchor along with the scheduler.
    anchor_ = {state.detach().clone(), velocity.detach().clone(), time()};
    clear_secant();
    ++position_;
  }

  const torch::Tensor& pending() const { return pending_; }

  void finish_interval() {
    pending_.reset();
    moment_ = 0.0;
    reuse_count_ = 0;
  }

  void reset() {
    clear_history();
    position_ = 0;
  }

  int64_t bytes() const {
    return tensor_bytes(previous_.state) + tensor_bytes(previous_.velocity) +
           tensor_bytes(anchor_.state) + tensor_bytes(anchor_.velocity) +
           tensor_bytes(dx_) + tensor_bytes(dv_) + tensor_bytes(gram_) +
           tensor_bytes(bound_) + tensor_bytes(pending_);
  }

 private:
  struct Observation {
    torch::Tensor state;
    torch::Tensor velocity;
    double time = 0.0;
  };

  static bool matches(const Observation& observation,
                      const torch::Tensor& state) {
    return observation.state.sizes() == state.sizes() &&
           observation.state.device() == state.device() &&
           observation.velocity.sizes() == state.sizes() &&
           observation.velocity.device() == state.device();
  }

  double step_size() const { return grid_.at(position_ + 1) - time(); }

  void clear_secant() {
    dx_.reset();
    dv_.reset();
    gram_.reset();
    bound_.reset();
  }

  void clear_history() {
    previous_ = {};
    anchor_ = {};
    clear_secant();
    finish_interval();
  }

  std::vector<double> grid_;
  int64_t position_ = 0;
  Observation previous_;
  Observation anchor_;
  torch::Tensor dx_;
  torch::Tensor dv_;
  torch::Tensor gram_;
  torch::Tensor bound_;
  double moment_ = 0.0;
  int64_t reuse_count_ = 0;
  torch::Tensor pending_;
};

}  // namespace xllm::h3

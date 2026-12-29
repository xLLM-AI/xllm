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

#include <torch/types.h>

#include <array>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "models/dit/acceleration/h3_acceleration.h"

#if defined(H3_TEST_NATIVE)
#include "models/dit/schedulers/minimax_h3_scheduler.h"
#endif

namespace {
using namespace xllm::h3;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void close_to(const torch::Tensor& x, double expected) {
  if (!torch::allclose(x, torch::full_like(x, expected), 1e-5, 1e-6)) {
    throw std::runtime_error("expected " + std::to_string(expected) + ", got " +
                             std::to_string(x.flatten()[0].item<double>()));
  }
}

void test_filter() {
  torch::manual_seed(42);
  for (Grid grid : {Grid{3, 4, 5}, Grid{1, 2, 7}, Grid{16, 17, 30}}) {
    torch::Tensor x = torch::randn({1, grid[0] * grid[1] * grid[2], 3});
    const torch::Tensor shaped = x.reshape({grid[0], grid[1], grid[2], 3});
    for (double t : {0.002, 0.2, 0.95}) {
      const double sigma = 1.0 - t;
      torch::Tensor gain = torch::ones({1}, torch::kFloat64);
      for (int64_t i = 0; i < 3; ++i) {
        torch::Tensor f =
            torch::fft_fftfreq(grid[i], 1.0, torch::dtype(torch::kFloat64));
        torch::Tensor prior = 1.0 / (f.abs().pow(3.0) + 1e-16);
        std::vector<int64_t> shape(4, 1);
        shape[i] = grid[i];
        gain =
            gain * (t * prior / (t * t * prior + sigma * sigma)).reshape(shape);
      }
      const std::vector<int64_t> dims{0, 1, 2};
      torch::Tensor fft =
          torch::fft_fftn(shaped.to(torch::kFloat64), std::nullopt, dims);
      torch::Tensor oracle =
          torch::real(
              torch::fft_ifftn(fft * (gain / gain.mean()), std::nullopt, dims))
              .reshape_as(x);
      torch::Tensor result = filter_probe(x, grid, t, 3.0);
      expect(torch::allclose(result, oracle.to(torch::kFloat32), 2e-5, 1e-5),
             "FFT mismatch");
    }
  }
}

// A controllable solver fixture integrates signed steps on nonuniform grids.
class Solver final {
 public:
  explicit Solver(const std::vector<double>& times)
      : times_(torch::tensor(times, torch::kFloat32)) {}
  const torch::Tensor& timesteps() const { return times_; }
  torch::Tensor step(const torch::Tensor& v,
                     const torch::Tensor& t,
                     const torch::Tensor& x) {
    expect(t.equal(times_[count_]), "wrong scheduler time");
    return x + (times_[++count_] - t) * v;
  }
  int64_t count() const { return count_; }

 private:
  torch::Tensor times_;
  int64_t count_ = 0;
};

const std::vector<double> kVideo{0, .125, .375, .5, .75, 1, 1.25};
const std::vector<double> kAudio{0, .25, .375, .625, .75, 1, 1.125};
const Request kRequest{100, {2, 3, 5}, 2, 1};
// Isolate the hand-computed interval from the changing DC gain of the
// spectral filter. A large probe jump still crosses this test threshold.
const Config kConfig{true, 4.0, 3.0};

void local(torch::Tensor& /*votes*/) {}

Pair initial() {
  Pair rows{torch::zeros({1, 32, 4}), torch::zeros({1, 6, 3})};
  rows.video.slice(1, 0, 2).fill_(99);
  rows.audio.slice(1, 0, 1).fill_(-99);
  return rows;
}

Pair raw_velocity(const Pair& rows, double v, double a) {
  return {torch::full_like(rows.video, v), torch::full_like(rows.audio, a)};
}

void test_joint() {
  expect(!Strategy::initialize(kRequest, {}, {}, {}, local),
         "disabled path allocated");
  auto policy = Strategy::initialize(kRequest, kConfig, kVideo, kAudio, local);
  Solver video(kVideo);
  Solver audio(kAudio);
  Pair rows = initial();
  int64_t calls = 0;
  for (int64_t i = 0; i < 6; ++i) {
    const auto decision = policy->before_step(
        i,
        rows,
        [i](const torch::Tensor& suffix) {
          expect(suffix.size(1) == 30, "condition included in gate");
          return torch::full_like(suffix, i >= 4 ? 100.0 : 1.0);
        },
        []() {},
        [&]() {
          ++calls;
          if (i == 0) {
            return raw_velocity(rows, 2, 4);
          }
          if (i == 1) {
            return raw_velocity(rows, 3, 2);
          }
          return raw_velocity(rows, 20, 2.5625);
        });
    expect(decision.refresh == (i < 2 || i >= 4), "wrong spectral decision");
    if (i == 4) {
      expect(std::string(decision.reason) == "spectrum",
             "runtime change ignored");
    }
    expect(decision.raw.video.defined() == decision.refresh, "estimated raw");
    const Pair v = policy->after_step(rows, decision);
    if (i == 2 || i == 3) {
      close_to(v.video, i == 2 ? 6.0 : 9.0);
      close_to(v.audio, i == 2 ? 1.5 : .75);
    }
    expect(!policy->verify_step(i), "scheduler lag missed");
    policy->scheduler_step(rows, v, video, audio);
    if (i == 4) {
      close_to(policy->suffix(rows).video, 9.0);
      close_to(policy->suffix(rows).audio, 2.359375);
      expect(!policy->verify_step(i), "forgotten correction missed");
    }
    expect(policy->apply_correction(rows) == (i == 4),
           "missing or repeated RAIC");
    expect(!policy->apply_correction(rows), "double correction");
    if (i == 4) {
      close_to(policy->suffix(rows).video, 9.4);
      close_to(policy->suffix(rows).audio, 2.671875);
    }
    expect(policy->verify_step(i), "lost step");
    close_to(rows.video.slice(1, 0, 2), 99);
    close_to(rows.audio.slice(1, 0, 1), -99);
  }
  expect(calls == 4 && video.count() == 6 && audio.count() == 6,
         "reuse skipped interval");
  expect(policy->bytes() > 0, "cache never created");
  policy->reset();
  policy->reset();
  expect(policy->bytes() == 0, "retained storage");
}

void test_rank_vote() {
  // Two real CPU threads rendezvous on every reduction. Only rank 1 has a
  // degenerate audio secant. A local-only branch would call DiT on one rank.
  std::array<torch::Tensor, 2> slots;
  std::barrier barrier(2, [&]() noexcept {
    torch::Tensor sum = slots[0] + slots[1];
    slots[0].copy_(sum);
    slots[1].copy_(sum);
  });
  std::array<std::vector<std::string>, 2> reasons;
  const auto run = [&](int64_t rank) {
    auto reduce = [&](torch::Tensor& votes) {
      slots[rank] = votes;
      barrier.arrive_and_wait();
    };
    auto policy =
        Strategy::initialize(kRequest, kConfig, kVideo, kAudio, reduce);
    Pair rows = initial();
    Solver video(kVideo);
    Solver audio(kAudio);
    for (int64_t i = 0; i < 6; ++i) {
      const auto decision = policy->before_step(
          i,
          rows,
          [](const torch::Tensor& x) { return torch::ones_like(x); },
          []() {},
          [&]() { return raw_velocity(rows, 1, rank == 1 && i == 0 ? 0 : 1); });
      reasons[rank].emplace_back(decision.reason);
      const Pair v = policy->after_step(rows, decision);
      policy->scheduler_step(rows, v, video, audio);
      policy->apply_correction(rows);
      expect(policy->verify_step(i), "rank lag");
    }
  };
  std::thread first(run, 0);
  std::thread second(run, 1);
  first.join();
  second.join();
  expect(reasons[0] == reasons[1] && reasons[0][2] == "invalid_estimate" &&
             reasons[0][4] == "reuse",
         "rank consensus or recovery failed");
}

void test_boundaries() {
  for (int64_t mode = 0; mode < 4; ++mode) {
    std::vector<double> grid = kAudio;
    if (mode == 0) {
      grid[3] = grid[2];
    }
    auto policy = Strategy::initialize(kRequest, kConfig, kVideo, grid, local);
    Pair rows = initial();
    Solver video(kVideo);
    Solver audio(grid);
    for (int64_t i = 0; i <= 2; ++i) {
      if (mode == 3 && i == 2) {
        rows.audio.slice(1, 1).fill_(1e30);
      }
      const auto decision = policy->before_step(
          i,
          rows,
          [&](const torch::Tensor& x) {
            if (mode == 2 && i == 2) {
              return x.slice(1, 1);
            }
            return torch::full_like(x, mode == 1 && i == 2 ? NAN : 1.0);
          },
          []() {},
          [&]() {
            return raw_velocity(rows, 1, mode == 3 && i == 1 ? 1e12 : 1);
          });
      expect(decision.refresh, "unsafe estimate reused");
      if (i == 2) {
        const std::array<std::string, 4> expected{"invalid_interval",
                                                  "invalid_spectrum",
                                                  "invalid_spectrum",
                                                  "invalid_estimate"};
        expect(decision.reason == expected[mode], "unexpected fallback");
      }
      const Pair velocity = policy->after_step(rows, decision);
      policy->scheduler_step(rows, velocity, video, audio);
      expect(!policy->apply_correction(rows), "invalid correction");
      expect(finite_tensor(rows.audio) && finite_tensor(rows.video),
             "invalid state propagated");
    }
  }
  Trajectory reverse({1, .875, .5, .25, 0});
  const torch::Tensor x = torch::ones({1, 2, 1});
  reverse.observe(4 * x, 2 * x, {}, false);
  reverse.observe(3 * x, 4 * x, {}, false);
  close_to(reverse.estimate(reverse.project(2 * x)), 6);
  reverse.reuse();
  reverse.observe(x, 10 * x, reverse.project(x), false);
  close_to(reverse.pending(), -.3);
}

void test_exit() {
  Pair rows = initial();
  auto live = Strategy::initialize(kRequest, kConfig, kVideo, kAudio, local);
  const auto probe = [](const torch::Tensor& x) { return torch::ones_like(x); };
  const auto forward = [&]() { return raw_velocity(rows, 2, 1); };
  const auto first = live->before_step(0, rows, probe, []() {}, forward);
  live->after_step(rows, first);
  const int64_t live_bytes = live->bytes();
  for (int64_t trial = 0; trial < 10; ++trial) {
    auto cancelled =
        Strategy::initialize(kRequest, kConfig, kVideo, kAudio, local);
    const auto decision =
        cancelled->before_step(0, rows, probe, []() {}, forward);
    cancelled->after_step(rows, decision);
    cancelled->reset();
    expect(cancelled->bytes() == 0 && live->bytes() == live_bytes,
           "request aliasing");
  }
  bool propagated = false;
  try {
    auto interrupted =
        Strategy::initialize(kRequest, kConfig, kVideo, kAudio, local);
    const auto decision =
        interrupted->before_step(0, rows, probe, []() {}, forward);
    interrupted->after_step(rows, decision);
    interrupted->before_step(
        1,
        rows,
        probe,
        []() {},
        []() -> Pair { throw std::runtime_error("cancelled during forward"); });
  } catch (const std::runtime_error& error) {
    propagated = std::string(error.what()) == "cancelled during forward";
  }
  expect(propagated && live->bytes() == live_bytes,
         "exception or cross-request leakage");
}

#if defined(H3_TEST_NATIVE)
void test_native() {
  xllm::MiniMaxH3Scheduler video(12.0), audio(3.0), ref_video(12.0),
      ref_audio(3.0);
  for (auto* scheduler : {&video, &audio, &ref_video, &ref_audio}) {
    scheduler->set_timesteps(49, torch::Device(torch::kCPU));
  }
  auto policy = Strategy::initialize({1, {2, 3, 5}, 0, 0},
                                     {true, 0.0, 3.0},
                                     solver_grid(video.timesteps()),
                                     solver_grid(audio.timesteps()),
                                     local);
  Pair rows{torch::randn({1, 30, 4}), torch::randn({1, 5, 3})};
  Pair ref{rows.video.clone(), rows.audio.clone()};
  for (int64_t i = 0; i < 49; ++i) {
    Pair raw{torch::randn_like(rows.video), torch::randn_like(rows.audio)};
    ref.video = ref_video.step(raw.video, ref_video.timesteps()[i], ref.video);
    ref.audio = ref_audio.step(raw.audio, ref_audio.timesteps()[i], ref.audio);
    const auto decision = policy->before_step(
        i,
        rows,
        [](const torch::Tensor& x) { return x; },
        []() {},
        [&]() { return raw; });
    const Pair v = policy->after_step(rows, decision);
    policy->scheduler_step(rows, v, video, audio);
    expect(!policy->apply_correction(rows) && policy->verify_step(i),
           "native step mismatch");
    expect(rows.video.equal(ref.video) && rows.audio.equal(ref.audio),
           "native value mismatch");
  }
  std::cout << "PASS native H3 schedulers, 49 intervals, bitwise equality\n";
}
#endif
}  // namespace

int main() try {
  test_filter();
  test_joint();
  test_rank_vote();
  test_boundaries();
  test_exit();
  std::cout << "PASS spectral FFT, SGVE, RAIC, prefixes, rank vote, recovery, "
               "signed grids, reset and exception\n";
#if defined(H3_TEST_NATIVE)
  test_native();
#endif
  return 0;
} catch (const std::exception& error) {
  std::cerr << "Test failed: " << error.what() << std::endl;
  return 1;
}

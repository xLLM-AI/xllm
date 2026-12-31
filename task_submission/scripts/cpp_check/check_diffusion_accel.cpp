#include "torch/torch.h"
#include "core/framework/diffusion_accel/diffusion_accel.h"

#include <iostream>

namespace {
struct FakeScheduler {
  double shift = 12.0;
  int64_t idx = 0;
  int64_t step_index() const { return idx; }
  torch::Tensor sigmas;
  void set_timesteps(int64_t n) {
    auto base = torch::linspace(1.0, 0.0, n + 1, torch::dtype(torch::kFloat32));
    sigmas = shift * base / (1.0 + (shift - 1.0) * base);
    idx = 0;
  }
  torch::Tensor step(const torch::Tensor& model_output, const torch::Tensor& timestep,
                     const torch::Tensor& sample) {
    auto t = timestep.to(sample.device(), sample.scalar_type());
    auto sigma_from_t = (1.0 - t).expand_as(sample);
    auto denoised = sample + sigma_from_t * model_output;
    auto sigma = sigmas[idx].to(sample.device(), sample.scalar_type());
    auto sigma_next = sigmas[idx + 1].to(sample.device(), sample.scalar_type());
    auto ratio = sigma_next / sigma;
    ++idx;
    return (ratio * sample + (1.0 - ratio) * denoised).to(sample.scalar_type());
  }
};
}  // namespace

int main() {
  using namespace xllm::diffusion_accel;
  const int64_t kSteps = 49;
  const int64_t T = 4, H = 8, W = 8, D = 8;
  const int64_t rows = T * H * W;
  torch::manual_seed(0);
  auto opts = torch::TensorOptions().dtype(torch::kFloat32);
  torch::Tensor target_v = torch::randn({1, rows, D}, opts) * 0.5;
  torch::Tensor target_a = torch::randn({1, 64, 8}, opts) * 0.5;

  auto make_sched = [&]() {
    FakeScheduler s;
    s.set_timesteps(kSteps);
    return s;
  };
  FakeScheduler sv = make_sched(), sa = make_sched();
  torch::Tensor tv_full = 1.0 - sv.sigmas;
  torch::Tensor ta_full = 1.0 - sa.sigmas;
  torch::Tensor tv = tv_full.slice(0, 0, kSteps);
  torch::Tensor ta = ta_full.slice(0, 0, kSteps);

  auto dit = [&](const torch::Tensor& vr, const torch::Tensor& ar) {
    return std::make_pair(0.8 * (target_v - vr), 0.8 * (target_a - ar));
  };

  // Native loop (reference values).
  {
    FakeScheduler nv = make_sched(), na = make_sched();
    auto vr = torch::randn({1, rows, D}, opts);
    auto ar = torch::randn({1, 64, 8}, opts);
    auto vr0 = vr.clone(), ar0 = ar.clone();
    for (int64_t step = 0; step < kSteps; ++step) {
      auto pred = dit(vr, ar);
      vr = nv.step(pred.first, tv[step], vr);
      ar = na.step(pred.second, ta[step], ar);
    }
    // Disabled strategy must reproduce the native loop bitwise.
    DiffusionAccelerationStrategy strategy;
    Config cfg;
    cfg.enabled = false;
    strategy.initialize("req-disabled", cfg, tv_full, ta_full, {0, 0}, {T, H, W});
    FakeScheduler dv = make_sched(), da = make_sched();
    auto dr = vr0.clone(), dar = ar0.clone();
    for (int64_t step = 0; step < kSteps; ++step) {
      auto decision = strategy.before_step(step, dr, dar, nullptr, [&]() { return dit(dr, dar); });
      auto after = strategy.after_step(step, decision);
      auto next = strategy.scheduler_step(step, dr, dar, after.video_velocity, after.audio_velocity,
                                          tv[step], ta[step], dv, da);
      dr = next.first;
      dar = next.second;
      auto corrected = strategy.apply_correction(dr, dar);
      dr = corrected.first;
      dar = corrected.second;
      strategy.verify_step(step, dv, da);
    }
    strategy.log_summary();
    auto diff_v = (dr - vr).abs().max().item<double>();
    auto diff_a = (dar - ar).abs().max().item<double>();
    if (diff_v != 0.0 || diff_a != 0.0) {
      std::cerr << "disabled mismatch " << diff_v << " " << diff_a << std::endl;
      return 1;
    }
    strategy.reset();
    if (strategy.cache_bytes() != 0) {
      std::cerr << "cache not released" << std::endl;
      return 2;
    }
  }

  // Enabled strategy with two simulated ranks sharing a SUM consensus.
  {
    const int64_t kWorld = 2;
    std::vector<int64_t> flags(kWorld, 0);
    auto consensus = [&](int64_t local_flag) {
      // Single-process two-rank simulation: SUM duplicates the local value
      // (flags[0] is kept at zero for the refresh-flag bookkeeping below).
      return local_flag * kWorld + flags[0];
    };
    DiffusionAccelerationStrategy strategy;
    Config cfg;
    cfg.enabled = true;
    cfg.log_steps = false;
    strategy.initialize("req-enabled", cfg, tv_full, ta_full, {0, 0}, {T, H, W},
                        {ConsensusGroup{kWorld, consensus}}, /*rank=*/0, kWorld);
    FakeScheduler ev = make_sched(), ea = make_sched();
    auto vr = torch::randn({1, rows, D}, opts);
    auto ar = torch::randn({1, 64, 8}, opts);
    int64_t dit_calls = 0;
    for (int64_t step = 0; step < kSteps; ++step) {
      auto decision = strategy.before_step(step, vr, ar, nullptr, [&]() {
        ++dit_calls;
        return dit(vr, ar);
      });
      flags[0] = 0;
      auto after = strategy.after_step(step, decision);
      auto next = strategy.scheduler_step(step, vr, ar, after.video_velocity, after.audio_velocity,
                                          tv[step], ta[step], ev, ea);
      vr = next.first;
      ar = next.second;
      auto corrected = strategy.apply_correction(vr, ar);
      vr = corrected.first;
      ar = corrected.second;
      strategy.verify_step(step, ev, ea);
    }
    strategy.log_summary();
    std::cout << "dit_calls=" << dit_calls << " refresh=" << strategy.refresh_total()
              << " reuse=" << strategy.reuse_total() << " raic=" << strategy.raic_total()
              << " cache_bytes=" << strategy.cache_bytes() << std::endl;
    strategy.reset();
    if (strategy.cache_bytes() != 0) {
      std::cerr << "enabled cache not released" << std::endl;
      return 3;
    }
  }

  // Config mismatch across a simulated group must be rejected at initialize.
  {
    const int64_t kWorld = 2;
    auto bad_consensus = [&](int64_t local_flag) {
      return local_flag * kWorld + 1;  // simulate another rank with a different config
    };
    DiffusionAccelerationStrategy strategy;
    Config cfg;
    cfg.enabled = true;
    cfg.log_steps = false;
    bool rejected = false;
    try {
      strategy.initialize("req-config-mismatch", cfg, tv_full, ta_full, {0, 0},
                          {T, H, W}, {ConsensusGroup{kWorld, bad_consensus}},
                          /*rank=*/0, kWorld);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    if (!rejected) {
      std::cerr << "config fingerprint mismatch was not rejected" << std::endl;
      return 4;
    }
  }
  // Final step must be forced to refresh even when the gate would reuse it.
  {
    const int64_t kShortSteps = 5;
    FakeScheduler fv, fa;
    fv.set_timesteps(kShortSteps);
    fa.set_timesteps(kShortSteps);
    auto ftv_full = 1.0 - fv.sigmas;
    auto fta_full = 1.0 - fa.sigmas;
    auto ftv = ftv_full.slice(0, 0, kShortSteps);
    auto fta = fta_full.slice(0, 0, kShortSteps);
    DiffusionAccelerationStrategy strategy;
    Config cfg;
    cfg.enabled = true;
    cfg.log_steps = false;
    cfg.threshold = 1e9;  // keep gate stable; only extrapolation guard and final force refresh
    strategy.initialize("req-final-refresh", cfg, ftv_full, fta_full, {0, 0}, {T, H, W});
    FakeScheduler ev, ea;
    ev.set_timesteps(kShortSteps);
    ea.set_timesteps(kShortSteps);
    auto vr = torch::randn({1, rows, D}, opts);
    auto ar = torch::randn({1, 64, 8}, opts);
    std::string last_reason;
    for (int64_t step = 0; step < kShortSteps; ++step) {
      auto decision = strategy.before_step(step, vr, ar, nullptr, [&]() { return dit(vr, ar); });
      last_reason = decision.reason;
      auto after = strategy.after_step(step, decision);
      auto next = strategy.scheduler_step(step, vr, ar, after.video_velocity, after.audio_velocity,
                                          ftv[step], fta[step], ev, ea);
      vr = next.first;
      ar = next.second;
      auto corrected = strategy.apply_correction(vr, ar);
      vr = corrected.first;
      ar = corrected.second;
      strategy.verify_step(step, ev, ea);
    }
    if (last_reason != "final_refresh") {
      std::cerr << "last step reason was " << last_reason << ", expected final_refresh" << std::endl;
      return 5;
    }
    if (strategy.reuse_total() <= 0) {
      std::cerr << "final_refresh test did not exercise any reuse" << std::endl;
      return 6;
    }
    strategy.reset();
  }

  std::cout << "CPP_SYNTAX_AND_BEHAVIOR_OK" << std::endl;
  return 0;
}

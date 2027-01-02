# PR: Independently toggleable MiniMax-H3 FL2VA Diffusion Acceleration

## Summary

Adds a per-request, independently toggleable Diffusion Acceleration strategy to the
MiniMax-H3 FL2VA audio/video joint denoising loop in xLLM v0.12.0.

- **Spectral gate**: per-frame signed 8x8 spatial DCT probe on the generated video
  suffix latent, combining velocity-spectrum curvature, normalized spectral drift
  and one-step spectral change; invalid cache/history/probe/time or non-finite
  values always fall back to full forward.
- **SGVE**: zero-order hold of the latest valid refresh velocity for video and audio
  time grids, with readiness checks; estimated velocities never enter refresh history.
- **RAIC**: trapezoidal integration-error correction at the first refresh after a
  reuse segment (`0.5 * (0.5 * (v_true(end) + v_start) * dt_total
  - sum(dt_k * v_est_k))`), applied only to generated suffix rows and cleared
  immediately; consecutive refreshes never double-correct.
- **Parallel consistency**: scalar allreduce of the refresh flag over sp/cfg/tp
  groups; any rank requiring refresh forces all ranks to refresh before DiT.
- **Lifecycle**: fixed `initialize → [before_step → after_step → scheduler_step →
  apply_correction → verify_step] × steps → reset`; per-request RAII reset releases
  cache on completion, cancellation and exceptions. Disabled path executes the
  native loop and allocates no cache tensors.

## Target hardware, model and configuration

- **Hardware**: Ascend 910C (16 die; paired OFF/ON services each on 8 die).
- **Model**: MiniMax-H3 FL2VA (`dit_h3_task_type=fl2va`, 960×544, 124 frames, 24 FPS,
  50 sigma points, stereo 32 kHz audio).
- **Environment**: CANN 9.1.0, Python 3.11.15, PyTorch 2.10.0, torch_npu
  2.10.0.post4 (26.1.0), xLLM GitHub v0.12.0.
- **Enable / rollback**:
  - Enable: `--dit_diffusion_acceleration_enabled=true`
    (defaults: `dit_diffusion_acceleration_threshold=0.3`,
    `dit_diffusion_acceleration_power=3.0`).
  - Disable: `--dit_diffusion_acceleration_enabled=false` (default; native loop,
    no algorithm cache).
- **Compatibility**: also applies the torch_npu 2.10 API adjustments used by the
  community PR #3285: `c10_npu::device_synchronize()`, `c10_npu::SetDevice()`,
  `at_npu::native::empty_with_format()` for the FRACTAL_NZ quantize path.

## Verification (full frozen VBench-50, same configuration for speed and accuracy)

Paired OFF/ON runs use identical prompt embeddings (Qwen3-VL layer-50 hidden states,
BF16, `prompt_token_tags=1`), identical initial noise and `seed = 42 + id`.
Raw RGB uint8 frames are compared before compression.

| Metric | Target | Measured | Result |
|---|---:|---:|---|
| Sample count | `== 50` | 50/50 OK | PASS |
| Joint denoising speedup | `> 2.1×` | **2.1527771×** | PASS |
| PSNR (FP32, [0,1]) | `> 25.4 dB` | **30.4247 dB** | PASS |
| SSIM (11×11, σ=1.5) | `> 0.84` | **0.92837** | PASS |
| LPIPS (AlexNet v0.1, [-1,1]) | `< 0.12` | **0.05665** | PASS |
| Audio integrity | all checked | 50/50 finite, stereo 32 kHz (ffprobe-verified), 5.166656 s | PASS |
| Denoise total time | — | Base 4,507,856.7 ms / Accel 2,093,972.8 ms | — |
| DiT forward count | — | 2,500 → 1,157 (1,343 reuse steps) | — |
| Error count / rank sync | 0 | 0 errors; all 8 ranks have identical branch sequences | PASS |
| Policy cache / leak | bounded, reset after request | peak `73,057,024 B` (69.7 MiB), reset to 0; no active accumulation | PASS |
| Memory (`alloc_peak` / `reserved_peak`) | — | 23.38 GB / 24.22 GB, identical to baseline | PASS |

Audio checks additionally report waveform correlation mean 0.845, SNR mean 6.14 dB,
log-magnitude spectrum cosine mean 0.9466 (min 0.884), duration/sample-rate/integrity
all OK.

Timing is measured inside the joint denoising loop after warmup: per request, take
the maximum `denoise_ms` over the 8 ranks, then sum over the same 50 requests; speedup
is baseline sum ÷ accelerated sum. The stage timing includes gate probes, DiT forward,
cache access, velocity estimation, RAIC, cross-rank sync and scheduler.

## Self-test materials

All self-test materials are under `task_submission/`:

- `01_design/Diffusion_Acceleration_算法设计文档.md` — formulas, interfaces,
  state update order, parallel sync and fallback strategy.
- `02_selftest/` — input/config/launch/timing/pairing README and scripts.
- `03_data_logs/` — per-sample metrics, full aggregate metrics, performance/memory
  JSON and CSV, audio report, raw timing logs, `logs_base_accel.tar.gz` and
  `自验结果与复核.md`, environment record and strict build log.
- `04_code/` — algorithm patch and integration README (install/enable/disable/
  self-test/rollback).
- `05_appendix/vbench50_seed42.json` — unmodified task appendix.

Large model weights, MP4s and raw RGB dumps are intentionally not committed.

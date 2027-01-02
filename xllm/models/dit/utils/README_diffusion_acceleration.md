# Diffusion Acceleration for MiniMax-H3 (FL2VA / Ref2VA)

Per-request inference acceleration for the MiniMax-H3 audio/video joint
denoising loop in xLLM v0.12.0 (spectral gate + SGVE + RAIC), disabled by
default and transparent when disabled.

## Components

- **Spectral probe**: per-frame signed 8x8 spatial DCT of the generated video
  suffix latent (channel-mean over the patch grid), weighted relative L2
  spectral change `sc(A,B) = sqrt(sum W(A-B)^2 / (sum W B^2 + 1e-8))`,
  `W[u,v] = 1+u+v`.
- **Spectral gate** (`before_step`): at step `k`, with current probe `P_k`,
  refresh reference probe `P_ref`, previous-step probe `P_{k-1}`, and the
  velocity-spectrum probes of the last two refresh records `V_a, V_b`:
  - `R_k = sc(P_k, P_ref)` (accumulated spectral drift)
  - `S_k = sc(P_k, P_{k-1})` (one-step spectral change)
  - `r_k = R_k / max(S_k, 1e-8)` (spectral drift in local step units)
  - `C_k = sc(V_b, V_a) / max(1, step_b - step_a)` (per-step velocity-spectrum
    change)
  - `score = max(C_k / c_cut(k), r_k * exp(-0.03*k) / 1.6, S_k / 0.17)`
    with `c_cut(k) = 0.02` for `t_video_k < 0.036` (early sensitivity phase,
    first ~16 of 50 H3 steps) and `0.205` afterwards;
  - `spectral_change = 0.66943295 * score`,
    `gate = spectral_change ** power`;
    reuse iff finite and `gate <= threshold`.
  With the default `threshold=0.3, power=3.0` this is `score <= 1`.
  Invalid cache/probe/history/time or non-finite values always refresh.
- **SGVE** (`after_step`, reuse): zero-order hold of the latest valid refresh
  velocity, separately for video and audio time grids. Readiness requires at
  least three refresh records, distinct monotonic refresh times and finite
  cached velocities; estimated velocities are never written into history.
- **RAIC** (`after_step` + `apply_correction`): when a reuse segment ends at a
  refresh step,
  `corr = 0.5 * (0.5 * (v_true(end) + v_start) * dt_total
                 - sum(dt_k * v_est_k))`
  is added once to the generated suffix rows after the scheduler step, then
  cleared. Consecutive refreshes apply no correction.
- **Parallel consistency**: `before_step` all-reduces a scalar refresh flag
  over `dit_sp_group_ / dit_cfg_group_ / dit_tp_group_`; any rank requesting
  refresh makes all ranks refresh together before the DiT call.

## Configuration (DiTConfig flags / JSON)

| Flag | Default | Meaning |
|---|---|---|
| `dit_diffusion_acceleration_enabled` | `false` | Enable the strategy. Disabled = native denoising loop, no cache allocated. |
| `dit_diffusion_acceleration_threshold` | `0.3` | Spectral gate threshold (finite, >= 0). |
| `dit_diffusion_acceleration_power` | `3.0` | Spectral gate exponent (finite, > 0). |

## Integration

`xllm/models/dit/pipelines/pipeline_minimax_h3.h`:

- disabled: original loop preserved unchanged;
- enabled: per-request `DiffusionAccelerationStrategy` created inside
  `forward()`, released by RAII on return (covers normal return, cancel and
  exception paths).

Fixed per-step order:

```
before_step -> after_step -> scheduler_step -> apply_correction -> verify_step
```

## Observability for self-tests

- Instrumentation (allocator peak-stat reset, `[DA-MEM]` logs, device-wide
  synchronization for stage timings) is active when acceleration is enabled or
  `--dit_debug_print=true`; with acceleration disabled and debug printing off,
  the native path has no device-wide side effects.
- `--dit_debug_print=true` logs per-step `[DA]`/`[DA-GATE]` lines and the
  per-request `[DA] request=... refresh=.. reuse=.. total_step_ms=..
  total_forward_ms=.. cache_bytes_peak=..` summary from `reset()`.
- `[DA-MEM]` logs per rank at `request_start` / `denoise_end` / `forward_end`:
  HBM free/total, allocator allocated/reserved/active (current and peak).
- Env `DA_RAW_DUMP_DIR=<dir>` (default off) dumps the pre-compression RGB
  uint8 frames (`<request_id>.rgb`, 124x544x960x3) and stereo float32 audio
  (`<request_id>_audio.f32`, [2,165333], 32 kHz) for paired self-test metrics.

## Files

- `xllm/models/dit/utils/diffusion_acceleration_strategy.h` - strategy module
- `xllm/models/dit/pipelines/pipeline_minimax_h3.h` - integration, timing/memory logs
- `xllm/models/dit/schedulers/minimax_h3_scheduler.h` - `sigmas()` / `step_index()`
- `xllm/core/framework/config/dit_config.{h,cpp}`, `xllm/core/common/global_flags.h`
- `xllm/core/framework/request/dit_request.cpp` - env-gated raw frame/audio dump
  for self-test (no effect when env unset)

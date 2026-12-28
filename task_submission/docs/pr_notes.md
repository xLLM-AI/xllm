# PR: feat(dit): add independent Diffusion Acceleration strategy for MiniMax-H3 FL2VA

## Summary

Adds a per-request, toggleable Diffusion Acceleration strategy to the MiniMax-H3 FL2VA joint audio-video denoising loop (`xLLM v0.12.0`). The implementation is independent: it introduces a new `xllm/core/framework/diffusion_accel/` module (`DiffusionAccelStrategy`, `DiffusionAccelOptions`) rather than reusing or copying any external patch or report.

- **Disabled path**: `--dit_h3_da_enabled=false` (default) runs the unmodified native joint denoising loop and allocates no acceleration cache tensors.
- **Enabled path**: spectral gate → per-modality state-guided velocity extrapolation (SGVE) → native scheduler advance → refresh-anchored integral correction (RAIC) → step verification, plus an optional residual-feedback error-budget guard inspired by DeepSeek open-source speculative-verification workflows.
- **Contract**: model weights, native scheduler update, sampling grid, output format, condition rows, and external call interface are unchanged.

## Algorithm

- **Spectral gate**: 3D low-pass `rfftn/irfftn` relative L1 change on the video generated suffix (`target_spatial_grid = (T,H,W)`), with Nyquist-normalized radial frequency weight `w(ρ)=1/(1+ρ^p)`. Cumulative score above `threshold` triggers a full refresh. Only generated video suffix rows are used; condition rows are never modified.
- **SGVE**: per modality, using two latest true refresh anchors `(x_a,v_a,t_a)`, `(x_b,v_b,t_b)` and current `(x_k,t_k)`, `α = <x_k-x_b, x_b-x_a> / ||x_b-x_a||²`, `v̂ = v_b + β α (v_b-v_a)`. Invalid dt/norm/α/estimate or insufficient history forces full refresh. Only true DiT outputs enter anchor history.
- **RAIC**: reuse steps accumulate `W += Δt_j (t_j - t_b)`; at the next refresh after reuse, `Δx = -γ (W/(t_s-t_b)) (v̂_s - v_s^true)` is applied to the generated suffix after the native scheduler step, then cleared. Consecutive refreshes skip correction.
- **Residual-feedback error budget (optional, default off)**: EMA of refresh-endpoint relative velocity residual; when predicted cumulative drift reaches `--dit_h3_da_error_budget`, refresh early (`error_budget`).
- **Parallel consistency**: before any DiT call, ranks allreduce `int32[2] {force, want}` over deduplicated `sp/cfg/tp` groups; any rank's invalidation forces all ranks to refresh.
- **Order**: `initialize → [before_step → after_step → scheduler_step → apply_correction → verify_step] × N → reset`, enforced by an explicit stage state machine.

## Configuration

- Disable / rollback: `--dit_h3_da_enabled=false` (default).
- Enable example: `--dit_h3_da_enabled=true --dit_h3_da_threshold=0.3 --dit_h3_da_power=3.0 --dit_h3_da_raic_gain=1.0 --dit_h3_da_velocity_gain=0.5 --dit_h3_da_error_budget=0.0 --dit_h3_da_warmup_steps=1 --dit_h3_da_tail_steps=1 --dit_h3_da_max_reuse_steps=0 --dit_h3_da_log_steps=true`
- New flags are registered in `DiTConfig::option_category()` and documented in both `docs/src/content/docs/en/cli_reference.md` and `zh/cli_reference.md`.

## Target environment

- Hardware: Ascend 910C (task evaluation: 8 dies, TP=4 x SP=2)
- CANN 9.1.0, Python 3.11.15, PyTorch 2.10.0, torch_npu 2.10.0, xLLM v0.12.0
- Model: MiniMax-H3 FL2VA (`--dit_h3_task_type=fl2va`)

## Verification status (honest)

- **Local offline**: `python -m pytest -v task_submission/tests` → 7 passed. C++ unit tests added under `tests/core/framework/diffusion_accel/` but not compiled locally (authoring host has no LibTorch/CANN/NPU).
- **Not yet performed**: Ascend 910C build, C++ GTest run, 50-sample VBench-50 paired evaluation, audio/memory acceptance. No acceptance metrics are claimed.
- **Self-test materials**: `task_submission/README.md`, `docs/design.md`, `docs/deepseek_inspiration.md`, `python/diffusion_accel_ref.py`, `tests/`, `configs/example_options.json`, `测试附录/vbench50_seed42.json`.

Before merging for task acceptance, the PR needs an Ascend 910C 8-die run producing the required PSNR/LPIPS/SSIM/speedup/audio/memory evidence and tuning the default options on that hardware.

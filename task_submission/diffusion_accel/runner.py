"""Joint denoising loops: native baseline and accelerated strategy path.

Both loops share the exact same DiT closure and scheduler objects, so a
disabled strategy is expected to be bitwise identical to the native loop.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Tuple

import torch

from .strategy import DiffusionAccelerationStrategy


def synchronize_device() -> None:
    try:
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass
    try:
        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_available():
            npu.synchronize()
    except Exception:
        pass


def _step_rows(rows: torch.Tensor, velocity: torch.Tensor, cond: int, scheduler: Any, timestep: torch.Tensor) -> torch.Tensor:
    if cond > 0:
        gen = rows[:, cond:, :]
        pred = velocity[:, cond:, :]
        next_gen = scheduler.step(pred, timestep, gen)
        return torch.cat([rows[:, :cond, :], next_gen], dim=1)
    return scheduler.step(velocity, timestep, rows)


def run_native_joint_denoise(
    video_rows: torch.Tensor,
    audio_rows: torch.Tensor,
    cond_video: int,
    cond_audio: int,
    video_scheduler: Any,
    audio_scheduler: Any,
    video_timesteps: torch.Tensor,
    audio_timesteps: torch.Tensor,
    dit_fn: Callable[[int, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Direct translation of the xLLM v0.12.0 MiniMax-H3 denoising loop."""

    num_steps = int(video_timesteps.numel())
    if int(audio_timesteps.numel()) != num_steps:
        raise ValueError("video/audio timestep counts differ")
    start = time.perf_counter()
    for step in range(num_steps):
        v_pred, a_pred = dit_fn(step, video_rows, audio_rows)
        video_rows = _step_rows(video_rows, v_pred, cond_video, video_scheduler, video_timesteps[step])
        audio_rows = _step_rows(audio_rows, a_pred, cond_audio, audio_scheduler, audio_timesteps[step])
    synchronize_device()
    elapsed = time.perf_counter() - start
    return video_rows, audio_rows, {"denoise_seconds": elapsed, "dit_calls": num_steps}


def run_strategy_joint_denoise(
    strategy: DiffusionAccelerationStrategy,
    video_rows: torch.Tensor,
    audio_rows: torch.Tensor,
    video_scheduler: Any,
    audio_scheduler: Any,
    video_timesteps: torch.Tensor,
    audio_timesteps: torch.Tensor,
    dit_fn: Callable[[int, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Fixed-order loop: before -> after -> scheduler -> apply -> verify."""

    num_steps = int(video_timesteps.numel())
    if int(audio_timesteps.numel()) != num_steps:
        raise ValueError("video_timesteps and audio_timesteps must have the same length")
    if strategy.context is None or strategy.context.num_steps != num_steps:
        raise ValueError("strategy initialized with a different step count")
    start = time.perf_counter()
    dit_calls = 0

    for step in range(num_steps):

        def _dit(step: int = step) -> Tuple[torch.Tensor, torch.Tensor]:
            nonlocal dit_calls
            dit_calls += 1
            return dit_fn(step, video_rows, audio_rows)

        decision = strategy.before_step(step, video_rows, audio_rows, conditioning=None, dit_fn=_dit)
        after = strategy.after_step(step, decision)
        video_rows, audio_rows = strategy.scheduler_step(
            step,
            video_rows,
            audio_rows,
            after.video_velocity,
            after.audio_velocity,
            video_timesteps[step],
            audio_timesteps[step],
            video_scheduler,
            audio_scheduler,
        )
        video_rows, audio_rows = strategy.apply_correction(video_rows, audio_rows)
        strategy.verify_step(step, video_scheduler=video_scheduler, audio_scheduler=audio_scheduler)
    synchronize_device()
    elapsed = time.perf_counter() - start
    return video_rows, audio_rows, {"denoise_seconds": elapsed, "dit_calls": dit_calls}

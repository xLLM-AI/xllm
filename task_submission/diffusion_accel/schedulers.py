"""Python mirror of xLLM v0.12.0 ``MiniMaxH3Scheduler``.

Kept bit-for-bit equivalent in formula/order to
``xllm/models/dit/schedulers/minimax_h3_scheduler.h`` so the reference runner
reproduces the native solver on CPU/MPS.
"""

from __future__ import annotations

from typing import Optional

import torch


class MiniMaxH3FlowScheduler:
    """Flow-match Euler scheduler with MiniMax-H3 shift schedule."""

    def __init__(self, shift: float = 12.0) -> None:
        if shift <= 0:
            raise ValueError("shift must be > 0")
        self.shift = float(shift)
        self.sigmas: Optional[torch.Tensor] = None
        self.timesteps: Optional[torch.Tensor] = None
        self._step_index: int = -1

    # ------------------------------------------------------------------ setup
    def set_timesteps(self, num_inference_steps: int, device: torch.device | str = "cpu") -> None:
        if num_inference_steps < 1:
            raise ValueError("MiniMax-H3 scheduler requires at least one inference step")
        base = torch.linspace(
            1.0, 0.0, num_inference_steps + 1, dtype=torch.float32
        )
        sigmas = self.shift * base / (1.0 + (self.shift - 1.0) * base)
        self.sigmas = sigmas.to(device)
        self.timesteps = (1.0 - sigmas[:-1]).to(device)
        self._step_index = -1

    # ------------------------------------------------------------------ state
    @property
    def step_index(self) -> int:
        return self._step_index

    def reset_cursor(self) -> None:
        self._step_index = -1

    def index_for_timestep(self, timestep: torch.Tensor) -> int:
        if self.timesteps is None:
            raise RuntimeError("MiniMax-H3 scheduler timesteps are not set")
        matches = (self.timesteps == timestep.to(self.timesteps.device, self.timesteps.dtype)).nonzero()
        if matches.numel() == 0:
            raise ValueError("MiniMax-H3 timestep is not in schedule")
        return int(matches[0].item())

    # ------------------------------------------------------------------- step
    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        """One scheduler step.  Mirrors scheduler.step in the C++ header."""

        if not timestep.is_floating_point():
            raise ValueError("MiniMax-H3 scheduler.step expects timestep value, not integer index")
        if self.sigmas is None or self.timesteps is None:
            raise RuntimeError("MiniMax-H3 scheduler timesteps are not set")
        if self._step_index < 0:
            self._step_index = self.index_for_timestep(timestep)
        if self._step_index + 1 >= self.sigmas.numel():
            raise IndexError("MiniMax-H3 scheduler step out of range")

        t = timestep.to(device=sample.device, dtype=sample.dtype)
        sigma_from_t = (1.0 - t).expand_as(sample) if t.numel() == 1 else (1.0 - t)
        denoised = sample + sigma_from_t * model_output

        compute_dtype = (
            torch.float32
            if sample.dtype in (torch.float16, torch.bfloat16)
            else sample.dtype
        )
        sigma = self.sigmas[self._step_index].to(device=sample.device, dtype=compute_dtype)
        sigma_next = self.sigmas[self._step_index + 1].to(device=sample.device, dtype=compute_dtype)
        ratio = sigma_next / sigma
        prev = ratio * sample.to(compute_dtype) + (1.0 - ratio) * denoised.to(compute_dtype)
        self._step_index += 1
        return prev.to(sample.dtype)

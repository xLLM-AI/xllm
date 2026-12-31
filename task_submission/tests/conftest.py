from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diffusion_accel import runner  # noqa: E402
from diffusion_accel.strategy import DiffusionAccelerationStrategy  # noqa: E402


class LinearScheduler:
    """Linear-time flow scheduler for unit tests (t goes 0 -> 1)."""

    def __init__(self, num_steps: int):
        self.num_steps = int(num_steps)
        self.t_full = torch.linspace(0.0, 1.0, self.num_steps + 1, dtype=torch.float32)
        self.timesteps = self.t_full[: self.num_steps].clone()
        self._step_index = -1

    @property
    def step_index(self) -> int:
        return self._step_index

    def reset_cursor(self) -> None:
        self._step_index = -1

    def step(self, model_output, timestep, sample):
        # Mirrors MiniMaxH3Scheduler: step_index == matched timestep index + 1.
        if self._step_index < 0:
            self._step_index = 0
        i = self._step_index
        dt = float(self.t_full[i + 1] - self.t_full[i])
        self._step_index += 1
        return sample + dt * model_output


class Setup:
    def __init__(
        self,
        num_steps: int = 8,
        shape=(2, 4, 4),
        channels: int = 4,
        audio_rows: int = 8,
        audio_channels: int = 4,
        cond=(1, 1),
        seed: int = 0,
    ):
        self.num_steps = num_steps
        self.T, self.H, self.W = shape
        self.channels = channels
        self.audio_rows = audio_rows
        self.audio_channels = audio_channels
        self.cond = tuple(cond)
        self.seed = seed
        gen = torch.Generator().manual_seed(seed)
        # Condition rows are PREPENDED to the generated latent grid rows,
        # mirroring xLLM's `cat([condition_rows, patchify(noise)])`.
        self.video_rows_total = self.cond[0] + self.T * self.H * self.W
        self.audio_rows_total = self.cond[1] + audio_rows
        self.v_init = torch.randn(1, self.video_rows_total, channels, generator=gen)
        self.a_init = torch.randn(1, self.audio_rows_total, audio_channels, generator=gen)
        self.t_video_full = torch.linspace(0.0, 1.0, num_steps + 1).tolist()
        self.t_audio_full = torch.linspace(0.0, 1.0, num_steps + 1).tolist()

    def make_state(self):
        return (
            self.v_init.clone(),
            self.a_init.clone(),
            LinearScheduler(self.num_steps),
            LinearScheduler(self.num_steps),
        )


def initialize(strategy, cfg, setup: Setup, request_id: str = "test-req", **kwargs):
    return strategy.initialize(
        request_id,
        cfg,
        setup.t_video_full,
        setup.t_audio_full,
        setup.cond,
        (setup.T, setup.H, setup.W),
        **kwargs,
    )


def run(setup: Setup, strategy, dit_fn):
    v, a, vs, as_ = setup.make_state()
    return runner.run_strategy_joint_denoise(
        strategy, v, a, vs, as_, vs.timesteps, as_.timesteps, dit_fn
    )


def run_native(setup: Setup, dit_fn):
    v, a, vs, as_ = setup.make_state()
    return runner.run_native_joint_denoise(
        v, a, setup.cond[0], setup.cond[1], vs, as_, vs.timesteps, as_.timesteps, dit_fn
    )


def smooth_dit(setup: Setup, rate: float = 0.05, scale: float = 1.0):
    gen = torch.Generator().manual_seed(setup.seed + 999)
    tv = torch.randn(setup.v_init.shape, generator=gen)
    ta = torch.randn(setup.a_init.shape, generator=gen)

    def dit(step, v, a):
        return rate * (tv * scale - v), rate * (ta * scale - a)

    return dit


def execute_step(strategy, step, video, audio, vs, as_, dit_fn):
    decision = strategy.before_step(
        step, video, audio, conditioning=None, dit_fn=lambda: dit_fn(step, video, audio)
    )
    after = strategy.after_step(step, decision)
    video, audio = strategy.scheduler_step(
        step,
        video,
        audio,
        after.video_velocity,
        after.audio_velocity,
        vs.timesteps[step],
        as_.timesteps[step],
        vs,
        as_,
    )
    video, audio = strategy.apply_correction(video, audio)
    strategy.verify_step(step, video_scheduler=vs, audio_scheduler=as_)
    return video, audio, decision, after


def manual_run(setup: Setup, strategy, dit_fn, hook=None):
    v, a, vs, as_ = setup.make_state()
    history = []
    for step in range(setup.num_steps):
        if hook is not None:
            v, a = hook(step, v, a)
        v, a, decision, after = execute_step(strategy, step, v, a, vs, as_, dit_fn)
        history.append((decision, after))
    return v, a, history

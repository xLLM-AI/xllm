"""CPU/MPS surrogate for the MiniMax-H3 joint audio-video denoising loop.

IMPORTANT: this is a proxy benchmark used to exercise the strategy module,
the scheduler math and the evidence pipeline on a machine without an Ascend
910C.  It is NOT the task-book acceptance run: it uses a tiny convolutional
velocity field and a synthetic latent decoder instead of MiniMax-H3 weights.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schedulers import MiniMaxH3FlowScheduler


@dataclass
class SurrogateConfig:
    num_steps: int = 49
    video_shift: float = 12.0
    audio_shift: float = 7.0
    latent_frames: int = 4
    latent_height: int = 24
    latent_width: int = 24
    latent_channels: int = 24
    hidden_channels: int = 384
    audio_rows: int = 64
    audio_channels: int = 8
    audio_hidden: int = 128
    frames: int = 124
    decoded_height: int = 64
    decoded_width: int = 64
    seed_base: int = 42
    device: str = "cpu"

    def grid(self) -> Tuple[int, int, int]:
        return (self.latent_frames, self.latent_height, self.latent_width)

    def video_rows(self) -> int:
        t, h, w = self.grid()
        return t * h * w

    def video_dim(self) -> int:
        return self.video_rows() * self.latent_channels

    def audio_flat(self) -> int:
        return self.audio_rows * self.audio_channels


def _prompt_seed(prompt: str) -> int:
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2 ** 31 - 1)


class SurrogateDiT(nn.Module):
    """Tiny conditional velocity field shared by the native and accelerated loops."""

    def __init__(self, cfg: SurrogateConfig, prompt: str) -> None:
        super().__init__()
        self.cfg = cfg
        pseed = _prompt_seed(prompt)
        gen = torch.Generator().manual_seed(pseed)
        t, h, w = cfg.grid()
        d = cfg.latent_channels
        hidden = cfg.hidden_channels
        self.conv1 = nn.Conv3d(d, hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(hidden, d, kernel_size=3, padding=1)
        with torch.no_grad():
            for conv in (self.conv1, self.conv2):
                fan_in = conv.in_channels * 27
                std = 0.5 / math.sqrt(fan_in)
                bound = std * math.sqrt(3.0)
                conv.weight.uniform_(-bound, bound, generator=gen)
                conv.bias.zero_()
        self.register_buffer(
            "x_star_video",
            torch.randn(1, d, t, h, w, generator=gen) * 0.8,
        )
        self.register_buffer(
            "x_star_audio",
            torch.randn(1, cfg.audio_rows, cfg.audio_channels, generator=gen) * 0.8,
        )
        aflat = cfg.audio_flat()
        self.audio_fc1 = nn.Linear(aflat, cfg.audio_hidden)
        self.audio_fc2 = nn.Linear(cfg.audio_hidden, aflat)
        self.cross = nn.Linear(d, aflat)
        with torch.no_grad():
            f1 = cfg.audio_hidden
            f2 = aflat
            self.audio_fc1.weight.uniform_(-math.sqrt(3 * 0.5 / aflat), math.sqrt(3 * 0.5 / aflat), generator=gen)
            self.audio_fc1.bias.zero_()
            self.audio_fc2.weight.uniform_(-math.sqrt(3 * 0.5 / f1), math.sqrt(3 * 0.5 / f1), generator=gen)
            self.audio_fc2.bias.zero_()
            self.cross.weight.uniform_(-math.sqrt(3 * 0.4 / d), math.sqrt(3 * 0.4 / d), generator=gen)
            self.cross.bias.zero_()

    # ------------------------------------------------------------------ fields
    def _video_velocity(self, rows: torch.Tensor, t_value: float) -> torch.Tensor:
        cfg = self.cfg
        t, h, w = cfg.grid()
        d = cfg.latent_channels
        batch = rows.shape[0]
        x = rows.reshape(batch, t, h, w, d).permute(0, 4, 1, 2, 3).contiguous()
        x = x.to(self.x_star_video.dtype)
        conv = self.conv2(F.silu(self.conv1(x)))
        a_t = 0.5 + 0.5 * float(t_value)
        gain = 1.2 + 1.0 * (1.0 - float(t_value))
        v = a_t * (self.x_star_video - x) + gain * conv
        return v.permute(0, 2, 3, 4, 1).reshape(batch, t * h * w, d)

    def _audio_velocity(self, rows: torch.Tensor, video_rows: torch.Tensor, t_value: float) -> torch.Tensor:
        cfg = self.cfg
        batch = rows.shape[0]
        flat = rows.reshape(batch, -1)
        hidden = F.silu(self.audio_fc1(flat))
        conv = self.audio_fc2(hidden).reshape(batch, cfg.audio_rows, cfg.audio_channels)
        a_t = 0.5 + 0.5 * float(t_value)
        v = a_t * (self.x_star_audio - rows) + 0.9 * conv
        t, h, w = cfg.grid()
        v_summary = video_rows.reshape(batch, t, h, w, cfg.latent_channels).mean(dim=(1, 2, 3))
        cross = self.cross(v_summary).reshape(batch, cfg.audio_rows, cfg.audio_channels)
        return v + 0.2 * cross

    def forward(
        self,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        t_video: float,
        t_audio: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v = self._video_velocity(video_rows, t_video)
        a = self._audio_velocity(audio_rows, video_rows, t_audio)
        return v, a


class SurrogateSample:
    """All deterministic inputs of one synthetic prompt."""

    def __init__(self, sample_id: int, prompt: str, cfg: SurrogateConfig) -> None:
        self.id = int(sample_id)
        self.prompt = prompt
        self.cfg = cfg
        device = torch.device(cfg.device)
        self.device = device
        gen = torch.Generator().manual_seed(cfg.seed_base + self.id)
        t, h, w = cfg.grid()
        self.video_init = torch.randn(
            1, cfg.video_rows(), cfg.latent_channels, generator=gen
        ).to(device)
        self.audio_init = torch.randn(
            1, cfg.audio_rows, cfg.audio_channels, generator=gen
        ).to(device)
        self.dit = SurrogateDiT(cfg, prompt).to(device).eval()
        self.video_scheduler = MiniMaxH3FlowScheduler(cfg.video_shift)
        self.audio_scheduler = MiniMaxH3FlowScheduler(cfg.audio_shift)
        self.video_scheduler.set_timesteps(cfg.num_steps, device=device)
        self.audio_scheduler.set_timesteps(cfg.num_steps, device=device)
        self.video_t_full = (1.0 - self.video_scheduler.sigmas).detach().clone()
        self.audio_t_full = (1.0 - self.audio_scheduler.sigmas).detach().clone()
        self.video_timesteps = self.video_scheduler.timesteps.detach().clone()
        self.audio_timesteps = self.audio_scheduler.timesteps.detach().clone()

    def reset_schedulers(self) -> None:
        self.video_scheduler.set_timesteps(self.cfg.num_steps, device=self.device)
        self.audio_scheduler.set_timesteps(self.cfg.num_steps, device=self.device)

    def dit_fn(self, step: int, video_rows: torch.Tensor, audio_rows: torch.Tensor):
        t_v = float(self.video_t_full[step].item())
        t_a = float(self.audio_t_full[step].item())
        return self.dit(video_rows, audio_rows, t_v, t_a)


# --------------------------------------------------------------------------- #
# Deterministic surrogate decoder (shared by reference and candidate)
# --------------------------------------------------------------------------- #
def _decoder_projection(cfg: SurrogateConfig, device: torch.device) -> torch.Tensor:
    gen = torch.Generator().manual_seed(20261231)
    proj = torch.randn(cfg.latent_channels, 3, generator=gen) / math.sqrt(cfg.latent_channels)
    return proj.to(device)


def decode_video_frames(
    rows: torch.Tensor,
    cfg: SurrogateConfig,
    projection: torch.Tensor,
) -> torch.Tensor:
    """Decode generated video rows -> [frames, Hd, Wd, 3] float in [0,1]."""

    t, h, w = cfg.grid()
    d = cfg.latent_channels
    x = rows.reshape(1, t, h, w, d).to(torch.float32)
    x = x.permute(0, 1, 4, 2, 3).reshape(t, d, h, w)
    rgb = torch.sigmoid(1.4 * torch.einsum("tdhw,dk->tkhw", x, projection))
    up = F.interpolate(
        rgb,
        size=(cfg.decoded_height, cfg.decoded_width),
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1)  # [T, Hd, Wd, 3]
    repeats = cfg.frames // t
    out = up.repeat_interleave(repeats, dim=0)
    if out.shape[0] < cfg.frames:
        pad = out[-1:].repeat(cfg.frames - out.shape[0], 1, 1, 1)
        out = torch.cat([out, pad], dim=0)
    return out[: cfg.frames].clamp(0.0, 1.0).contiguous()


def audio_latent_psnr_db(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    ref = reference.to(torch.float32)
    cand = candidate.to(torch.float32)
    mse = (ref - cand).pow(2).mean().item()
    if mse <= 1e-12:
        return 100.0
    data_range = max(float(ref.max().item() - ref.min().item()), 1e-6)
    return 10.0 * math.log10((data_range ** 2) / mse)


def surrogate_config_dict(cfg: SurrogateConfig) -> Dict[str, object]:
    return asdict(cfg)

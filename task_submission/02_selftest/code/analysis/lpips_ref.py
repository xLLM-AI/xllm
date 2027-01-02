#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Offline LPIPS (AlexNet, v0.1) reference matching richzhang/PerceptualSimilarity.

Task-book metric: LPIPS with AlexNet v0.1, input range [-1, 1], per-frame;
video score = mean over 124 frames, dataset score = equal-weight mean over 50
videos.

Implementation uses only torch (no torchvision): AlexNet features are rebuilt
from the official torchvision `alexnet-owt-4df8aa71.pth` state dict and the
v0.1 linear layers from `lpips/weights/v0.1/alex.pth` (both stored under
`third_party/lpips/weights/`). ScalingLayer, 5 feature slices, channel L2
normalization, 1x1 learned linear layers and spatial averaging mirror the
official `lpips.lpips.LPIPS(net='alex', version='0.1')` forward path.
"""

from __future__ import annotations

import os
from collections import namedtuple

import torch
import torch.nn as nn
import torch.nn.functional as F

AlexnetOutputs = namedtuple("AlexnetOutputs", ["relu1", "relu2", "relu3", "relu4", "relu5"])


def _build_alexnet_features(alexnet_weights_path: str) -> nn.Sequential:
    layers = [
        nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),  # 0
        nn.ReLU(inplace=True),  # 1
        nn.MaxPool2d(kernel_size=3, stride=2),  # 2
        nn.Conv2d(64, 192, kernel_size=5, padding=2),  # 3
        nn.ReLU(inplace=True),  # 4
        nn.MaxPool2d(kernel_size=3, stride=2),  # 5
        nn.Conv2d(192, 384, kernel_size=3, padding=1),  # 6
        nn.ReLU(inplace=True),  # 7
        nn.Conv2d(384, 256, kernel_size=3, padding=1),  # 8
        nn.ReLU(inplace=True),  # 9
        nn.Conv2d(256, 256, kernel_size=3, padding=1),  # 10
        nn.ReLU(inplace=True),  # 11
        nn.MaxPool2d(kernel_size=3, stride=2),  # 12
    ]
    features = nn.Sequential(*layers)
    state = torch.load(alexnet_weights_path, map_location="cpu", weights_only=False)
    features_state = {}
    for k, v in state.items():
        if k.startswith("features."):
            features_state[k[len("features.") :]] = v
    missing, unexpected = features.load_state_dict(features_state, strict=False)
    if missing:
        raise RuntimeError(f"AlexNet features missing weights: {missing[:5]}")
    for p in features.parameters():
        p.requires_grad = False
    return features


class AlexNetLPIPS(nn.Module):
    def __init__(self, alexnet_weights_path: str, lpips_weights_path: str):
        super().__init__()
        features = _build_alexnet_features(alexnet_weights_path)
        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        self.slice4 = nn.Sequential()
        self.slice5 = nn.Sequential()
        for x in range(2):
            self.slice1.add_module(str(x), features[x])
        for x in range(2, 5):
            self.slice2.add_module(str(x), features[x])
        for x in range(5, 8):
            self.slice3.add_module(str(x), features[x])
        for x in range(8, 10):
            self.slice4.add_module(str(x), features[x])
        for x in range(10, 12):
            self.slice5.add_module(str(x), features[x])
        self.register_buffer("shift", torch.tensor([-0.030, -0.088, -0.188]).view(1, 3, 1, 1))
        self.register_buffer("scale", torch.tensor([0.458, 0.448, 0.450]).view(1, 3, 1, 1))
        lpips_state = torch.load(lpips_weights_path, map_location="cpu", weights_only=False)
        self.chns = [64, 192, 384, 256, 256]
        for i in range(5):
            w = lpips_state[f"lin{i}.model.1.weight"].float()
            if tuple(w.shape[1:]) != (self.chns[i], 1, 1):
                raise RuntimeError(f"unexpected lin{i} weight shape {w.shape}")
            self.register_buffer(f"lin{i}_weight", w)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @staticmethod
    def _normalize(feat: torch.Tensor) -> torch.Tensor:
        # Official LPIPS normalizes by (L2 norm + eps); keeping eps outside
        # the square root matters for near-zero-norm feature maps.
        norm = torch.sqrt(torch.sum(feat**2, dim=1, keepdim=True))
        return feat / (norm + 1e-10)

    def _forward_features(self, x: torch.Tensor) -> AlexnetOutputs:
        h = self.slice1(x)
        r1 = h
        h = self.slice2(h)
        r2 = h
        h = self.slice3(h)
        r3 = h
        h = self.slice4(h)
        r4 = h
        h = self.slice5(h)
        r5 = h
        return AlexnetOutputs(r1, r2, r3, r4, r5)

    def forward(self, in0: torch.Tensor, in1: torch.Tensor) -> torch.Tensor:
        """in0/in1: [B,3,H,W] in [-1, 1]; returns per-image LPIPS [B]."""
        if in0.shape != in1.shape:
            raise ValueError(f"shape mismatch {in0.shape} vs {in1.shape}")
        in0 = (in0.float() - self.shift) / self.scale
        in1 = (in1.float() - self.shift) / self.scale
        outs0 = self._forward_features(in0)
        outs1 = self._forward_features(in1)
        val = 0
        for i in range(5):
            f0 = self._normalize(outs0[i])
            f1 = self._normalize(outs1[i])
            diff = (f0 - f1) ** 2
            weight = getattr(self, f"lin{i}_weight")
            res = F.conv2d(diff, weight.repeat(1, 1, 1, 1), bias=None)
            val = val + res.mean(dim=[2, 3], keepdim=True)
        return val.view(val.shape[0], -1)[:, 0]


def frames_to_lpips_input(frames: torch.Tensor) -> torch.Tensor:
    """[N,H,W,3] uint8/float [0,255] -> [N,3,H,W] float in [-1,1].

    Integer input is unconditionally scaled by 1/255 (a fully dark uint8
    batch has max=1 and must not be mistaken for normalized floats); float
    input must already be in [0, 1].
    """
    x = frames
    if x.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        x = x.float() / 255.0
    else:
        x = x.float()
        if x.numel() > 0 and (x.max() > 1.0 + 1e-6 or x.min() < -1e-6):
            raise ValueError("float frames must be in [0, 1]")
    x = x.clamp(0.0, 1.0)
    x = x.permute(0, 3, 1, 2).contiguous()
    return x * 2.0 - 1.0


def lpips_video(lpips_module: AlexNetLPIPS, ref_frames: torch.Tensor, pred_frames: torch.Tensor) -> float:
    """Frames [N,H,W,3] -> mean LPIPS over N frames."""
    n = min(int(ref_frames.shape[0]), int(pred_frames.shape[0]))
    if n == 0:
        return 0.0
    r = frames_to_lpips_input(ref_frames[:n])
    p = frames_to_lpips_input(pred_frames[:n])
    scores = []
    batch = 8
    with torch.no_grad():
        for i in range(0, n, batch):
            scores.append(lpips_module(r[i : i + batch], p[i : i + batch]))
        return float(torch.cat(scores).mean().item())


def default_weights_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "lpips", "weights")


if __name__ == "__main__":
    wdir = default_weights_dir()
    m = AlexNetLPIPS(os.path.join(wdir, "alexnet-owt-4df8aa71.pth"), os.path.join(wdir, "v0.1", "alex.pth"))
    torch.manual_seed(0)
    ref = torch.randint(0, 256, (2, 128, 128, 3), dtype=torch.uint8)
    noisy = (ref.float() + torch.randn_like(ref.float()) * 20).clamp(0, 255).to(torch.uint8)
    print("identical:", lpips_video(m, ref, ref))
    print("noisy:", lpips_video(m, ref, noisy))

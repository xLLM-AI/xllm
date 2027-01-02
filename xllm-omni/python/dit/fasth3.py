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

"""Checkpoint contracts for the two eight-forward FastH3 releases."""

import json
from enum import Enum
from pathlib import Path

DMD_RUNGS = (999, 874, 749, 624, 500, 375, 250, 125)
PDD_NODES = tuple(range(0, 33, 4))
PDD_MAX_T = 0.999


class FastH3(Enum):
    V2 = "fl2va"
    OMNI = "ref2va"

    @property
    def tile_size(self) -> int:
        return 64 if self is FastH3.V2 else 128

    @property
    def video_shift(self) -> float:
        return 10.0 if self is FastH3.V2 else 12.0

    def validate_request(self, steps: int, cache: bool, media: list[str]) -> None:
        if steps != 8 or cache:
            raise ValueError("FastH3 requires eight transformer forwards with Cache-DiT disabled")
        if self is FastH3.V2 and media:
            raise ValueError("FastH3 V2 supports text-only input")
        if self is FastH3.OMNI and not ("image" in media or "video" in media):
            raise ValueError("FastH3 Omni requires an image or video reference")


def load_fasth3(root: Path, task_type: str) -> FastH3 | None:
    path = root / "fastvideo_inference.json"
    if not path.is_file():
        return None
    config = json.loads(path.read_text())
    release = FastH3(task_type)
    expected = {
        "schema_version": "fasth3-inference-contract-v1",
        "attention_backend": "VIDEO_SPARSE_ATTN_H3",
        "vsa_tile_size": release.tile_size,
        "audio_scheduler_shift": 3.0,
        "video_scheduler_shift": release.video_shift,
        "guidance_scale": 1.0,
        "transformer_forwards": 8,
    }
    if release is FastH3.V2:
        expected.update(
            model_id="FastVideo/FastVideo-FastH3-8-Step-V2",
            task="t2av",
            num_inference_steps=9,  # The DMD grid includes terminal sigma zero.
            dmd_denoising_steps=list(DMD_RUNGS),
            vsa_sparsity=0.8,
        )
    else:
        expected.update(
            model_type="ref2va",
            transformer_component="transformer_ref",
            conditioning="fixed_ordered_references_target_only_flow",
            num_inference_steps=8,
            pdd_steps=PDD_NODES[-1],
            pdd_step_indices=list(PDD_NODES),
            grid_max_t=PDD_MAX_T,
            vsa_sparsity=0.9,
            vsa_ref_keep_rate=0.1,
            vsa_ref_policy="p2_multi_region",
        )
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Unsupported FastH3 {task_type} checkpoint: expected {key}={value}")
    return release

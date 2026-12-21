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

"""Shared video preprocessing and BF16 vision encoder for MiniMax-M3 and MiniMax-M3.1-Flash."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from xllm.python.models.base import vision_grid_dimensions

if TYPE_CHECKING:
    from xllm.python.model_loader import ScopedWeightLoader


@lru_cache(maxsize=1)
def _minimax_m3_video_processor() -> Any:
    from transformers.models.minimax_m3_vl.video_processing_minimax_m3_vl import MiniMaxM3VLVideoProcessor

    return MiniMaxM3VLVideoProcessor()


def preprocess_minimax_m3_video(video: torch.Tensor, fps: float) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    """Keep one xLLM media item per clip, with timestamps at temporal patch starts."""
    from transformers.video_utils import VideoMetadata

    processor = _minimax_m3_video_processor()
    data = processor(
        videos=[video],
        video_metadata=[VideoMetadata(total_num_frames=video.shape[0], fps=fps)],
        do_sample_frames=True,
        # MiniMaxM3Vision splits attention segments after the per-clip cache lookup.
        vision_segment_max_frames=None,
        return_metadata=True,
        return_tensors="pt",
    )
    indices = data["video_metadata"][0].frames_indices
    timestamps = [float(frame) / fps for frame in indices[:: processor.temporal_patch_size]]
    return data["pixel_values_videos"], data["video_grid_thw"], timestamps


class MiniMaxM3Vision(nn.Module):
    def __init__(self, config: dict[str, Any], device: torch.device) -> None:
        from transformers.initialization import no_init_weights
        from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
            MiniMaxM3VLConfig,
            MiniMaxM3VLMultiModalProjector,
            MiniMaxM3VLVisionModel,
        )

        super().__init__()
        model_config, _ = MiniMaxM3VLConfig.get_config_dict(config["model_path"], local_files_only=True)
        # ModelSlim nests these fields. Transformers derives the projector width during config construction.
        vision_config = model_config["vision_config"]
        compression = vision_config.get("img_token_compression_config", {})
        for key in ("spatial_merge_size", "temporal_patch_size"):
            if key in compression:
                vision_config[key] = compression[key]
        cfg = MiniMaxM3VLConfig.from_dict(model_config)
        vision = cfg.vision_config
        self.segment_size = vision.vision_segment_max_frames
        with no_init_weights():
            self.vision_tower = MiniMaxM3VLVisionModel(vision)
            self.multi_modal_projector = MiniMaxM3VLMultiModalProjector(cfg)
        # Keep the tower's rotary frequencies in FP32.
        self.vision_tower.embeddings.to(dtype=torch.bfloat16)
        self.vision_tower.pre_layrnorm.to(dtype=torch.bfloat16)
        self.vision_tower.layers.to(dtype=torch.bfloat16)
        self.multi_modal_projector.to(dtype=torch.bfloat16)
        self.to(device=device)

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        # ModelSlim keeps the original CLIP and patch-merge checkpoint names.
        for name, param in self.vision_tower.named_parameters():
            key = name.replace("embeddings.proj.", "embeddings.patch_embedding.").replace("layers.", "encoder.layers.")
            weights.load_tensor(param, "vision_tower.vision_model." + key)
        for name, param in self.multi_modal_projector.named_parameters():
            if name.startswith("merge_"):
                weights.load_tensor(param, "patch_merge_mlp." + name.removeprefix("merge_"))
            else:
                weights.load_tensor(param, "multi_modal_projector." + name)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        # xLLM caches one item per video. Reset 3D RoPE and attention at the
        # same segment boundaries as the MiniMax processor, never across items.
        features = []
        offset = 0
        for time, height, width in vision_grid_dimensions(grid_thw):
            for start in range(0, time, self.segment_size):
                length = min(self.segment_size, time - start)
                grid = pixel_values.new_tensor([[length, height, width]], dtype=torch.long)
                end = offset + length * height * width
                output = self.vision_tower(pixel_values[offset:end], grid_thw=grid)
                features.append(self.multi_modal_projector(output.last_hidden_state.squeeze(0)))
                offset = end
        if offset != pixel_values.shape[0]:
            raise ValueError("MiniMax-M3 patch count does not match the visual grid")
        return torch.cat(features, dim=0)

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

import pytest
import torch
from torch.nn import functional as F

from xllm_omni.python.dit.models.transformers.wan_i2v import WanI2VTransformer
from xllm_omni.python.dit.parallel import SequenceParallel


@pytest.mark.parametrize("use_clip", [True, False], ids=["wan21", "wan22"])
@pytest.mark.parametrize(
    ("frames", "height", "width", "frames_per_rank"),
    [
        (3, 4, 6, [3]),
        (4, 4, 6, [2, 2]),
        (5, 4, 6, [2, 2, 2, 1]),
        (1, 4, 6, [1, 1, 1, 1, 1, 1, 0, 0]),
        (5, 6, 6, [1, 2, 1, 1, 2, 1, 1, 1]),
    ],
)
@torch.inference_mode()
def test_patch_embedding_matches_full_projection(
    use_clip: bool, frames: int, height: int, width: int, frames_per_rank: list[int]
) -> None:
    torch.manual_seed(42)
    model = WanI2VTransformer(
        in_channels=36,
        out_channels=16,
        num_attention_heads=8,
        attention_head_dim=16,
        text_dim=32,
        freq_dim=16,
        ffn_dim=256,
        num_layers=1,
        image_dim=8 if use_clip else None,
        added_kv_proj_dim=128 if use_clip else None,
    ).eval()
    hidden = torch.randn(2, 36, frames, height, width)
    full = model.patch_embedding(hidden)
    tokens = full.flatten(2).transpose(1, 2)
    size = len(frames_per_rank)
    padded = F.pad(tokens, (0, 0, 0, -tokens.size(1) % size))
    observed = []

    def record_frames(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        assert inputs[0].is_contiguous()
        observed.append(inputs[0].size(2))

    model.patch_embedding.register_forward_pre_hook(record_frames)
    shards = []
    for rank, expected in enumerate(padded.chunk(size, dim=1)):
        model._sp = SequenceParallel(rank, size, lambda x: x, lambda x, scatter_heads: x)
        observed.clear()
        states, grid = model._embed_patches(hidden)
        count = frames_per_rank[rank]
        assert observed == ([count] if count else [])
        assert grid == full.shape[2:]
        assert states.is_contiguous()
        torch.testing.assert_close(states, expected, rtol=0, atol=0)
        shards.append(states)

    gathered = torch.cat(shards, dim=1)
    torch.testing.assert_close(gathered[:, : tokens.size(1)], tokens, rtol=0, atol=0)
    assert gathered[:, tokens.size(1) :].count_nonzero() == 0

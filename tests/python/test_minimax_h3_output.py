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

"""Run with four idle NPUs: torchrun --standalone --nproc_per_node=4 -m pytest -q -s tests/python/test_minimax_h3_output.py."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from diffusers import MiniMaxH3Transformer3DModel

from scripts.logger import logger
from xllm.python.dit.models.transformers.minimax_h3 import MiniMaxH3Denoiser, PackedConditioning, PackedLayout
from xllm.python.dit.parallel import SequenceParallel, TensorParallel

pytestmark = pytest.mark.skipif(
    os.environ.get("XLLM_TEST_NPU") != "1" or os.environ.get("WORLD_SIZE") != "4",
    reason="requires torchrun with four idle NPUs",
)


class _TensorShard:
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = tensors

    def keys(self) -> list[str]:
        return list(self._tensors)

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._tensors[name]


def _gather(tensor: torch.Tensor, group: dist.ProcessGroup, axis: int) -> torch.Tensor:
    parts = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, tensor, group=group)
    return torch.cat(parts, dim=axis)


@pytest.fixture(scope="module")
def parallel_groups() -> Iterator[tuple[dist.ProcessGroup, dist.ProcessGroup]]:
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    rank = dist.get_rank()
    for ranks in ([0, 1], [2, 3]):
        group = dist.new_group(ranks)
        if rank in ranks:
            tp_group = group
    for ranks in ([0, 2], [1, 3]):
        group = dist.new_group(ranks)
        if rank in ranks:
            sp_group = group
    yield tp_group, sp_group
    dist.destroy_process_group()


@pytest.mark.parametrize("dual_timestep", [False, True])
@pytest.mark.parametrize("media_layout", ["audio_first", "video_first", "interleaved"])
def test_output_heads_preserve_packed_rows(
    parallel_groups: tuple[dist.ProcessGroup, dist.ProcessGroup],
    tmp_path: Path,
    media_layout: str,
    dual_timestep: bool,
) -> None:
    tp_group, sp_group = parallel_groups
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    tp_inputs: list[tuple[int, ...]] = []
    sp_inputs: list[torch.Tensor] = []

    def tp_gather(tensor: torch.Tensor) -> torch.Tensor:
        tp_inputs.append(tuple(tensor.shape))
        return _gather(tensor, tp_group, -1)

    def sp_gather(tensor: torch.Tensor) -> torch.Tensor:
        sp_inputs.append(tensor)
        return _gather(tensor, sp_group, 1)

    def reduce(tensor: torch.Tensor) -> torch.Tensor:
        dist.all_reduce(tensor, group=tp_group)
        return tensor

    def unused_exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
        raise AssertionError("Output heads must not exchange attention heads")

    tp = TensorParallel(dist.get_rank(tp_group), 2, reduce, tp_gather)
    sp = SequenceParallel(dist.get_rank(sp_group), 2, sp_gather, unused_exchange)
    torch.manual_seed(37)
    reference = MiniMaxH3Transformer3DModel(
        num_attention_heads=4,
        attention_head_dim=32,
        hidden_size=128,
        num_layers=1,
        num_refiner_layers=0,
        ffn_dim=256,
        in_channels=4,
        audio_in_channels=8,
        patch_size=(1, 2, 2),
        freq_dim=32,
        time_embed_hidden_dim=128,
        time_embed_dim=64,
        rope_freq_dim=4,
    ).eval()
    reference.save_config(tmp_path)
    tensors = reference.state_dict()
    denoiser = MiniMaxH3Denoiser(str(tmp_path), [_TensorShard(tensors)], device, tp, sp)
    for name in ("proj_out", "audio_proj_out"):
        loaded = getattr(denoiser.model, name)
        for parameter in ("weight", "bias"):
            expected = tensors[f"{name}.{parameter}"].chunk(2)[tp.rank]
            torch.testing.assert_close(getattr(loaded, parameter).cpu(), expected, rtol=0, atol=0)
        assert loaded.weight.dtype == torch.float32
    reference.proj_out.to(device)
    reference.audio_proj_out.to(device)

    rows, padded_rows, local_rows = 113, 128, 64
    indices = torch.arange(rows, device=device)
    if media_layout == "audio_first":
        audio_indices, video_indices = indices[7:47], indices[47:]
    elif media_layout == "video_first":
        video_indices, audio_indices = indices[6:70], indices[70:]
    else:
        video_indices, audio_indices = indices[indices % 3 == 0], indices[indices % 3 == 1]
    tags = torch.ones(rows, dtype=torch.long, device=device)
    tags[video_indices], tags[audio_indices] = 0, 2
    timesteps = (indices // 7) % (2 if dual_timestep else 1)
    layout = PackedLayout(
        torch.zeros(rows, 3, device=device),
        tags,
        video_indices,
        audio_indices,
        indices[tags == 1],
        (timesteps, timesteps, timesteps),
    )
    hidden = torch.randn(1, padded_rows, 128, dtype=torch.bfloat16).to(device)
    temb = torch.randn(2 if dual_timestep else 1, 64).to(device)
    conditioning = PackedConditioning(
        hidden[:, :0], (hidden.new_empty(0), hidden.new_empty(0)), layout, sp.rank * local_rows, local_rows, padded_rows
    )
    with torch.no_grad():
        normalized = denoiser.model.norm_out(hidden[:, :rows], temb, timesteps).float()
        expected = (
            reference.proj_out(normalized.index_select(1, video_indices)),
            reference.audio_proj_out(normalized.index_select(1, audio_indices)),
        )
        tp_inputs.clear()
        actual = denoiser._project_output(
            hidden.narrow(1, conditioning.local_start, local_rows), temb, timesteps, conditioning
        )
    for modality, result, target in zip(("video", "audio"), actual, expected, strict=True):
        torch.testing.assert_close(result, target, rtol=1e-4, atol=1e-5)
        logger.info(
            f"rank={dist.get_rank()} layout={media_layout} dual={dual_timestep} {modality} max_abs={(result - target).abs().max().item():.8g}"
        )
        assert result.dtype == torch.float32
    assert len(sp_inputs) == 1
    assert sp_inputs[0].shape == (1, local_rows, 12)
    assert sp_inputs[0].dtype == torch.float32
    assert tp_inputs[-2:] == [(1, video_indices.numel(), 8), (1, audio_indices.numel(), 4)]

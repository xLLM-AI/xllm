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

"""Checkpoint tests plus four-NPU TP2/SP2 attention and block comparisons.

XLLM_TEST_NPU=1 torchrun --standalone --nproc_per_node=4 -m pytest -q -s tests/python/test_minimax_h3_qkv.py
"""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from diffusers import MiniMaxH3Transformer3DModel
from torch.nn import functional as F

from scripts.logger import logger
from xllm.python.dit.models.transformers.minimax_h3 import MiniMaxH3Denoiser, _forward_block
from xllm.python.dit.parallel import SequenceParallel, TensorParallel

_REQUIRES_FOUR_NPUS = pytest.mark.skipif(
    os.environ.get("XLLM_TEST_NPU") != "1" or os.environ.get("WORLD_SIZE") != "4",
    reason="requires four idle NPUs via torchrun",
)


class _TensorShard:
    def __init__(self, values: dict[str, torch.Tensor]) -> None:
        self._values = values

    def keys(self) -> list[str]:
        return list(reversed(self._values))

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._values[name]


def _unused_collective(*args: object) -> torch.Tensor:
    raise AssertionError("Checkpoint loading and local QKV projection must not communicate")


def _model(head_dim: int = 32) -> MiniMaxH3Transformer3DModel:
    torch.manual_seed(41)
    return MiniMaxH3Transformer3DModel(
        num_attention_heads=4,
        attention_head_dim=head_dim,
        hidden_size=64,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=128,
        in_channels=4,
        audio_in_channels=8,
        patch_size=(1, 2, 2),
        freq_dim=32,
        time_embed_hidden_dim=64,
        time_embed_dim=32,
        rope_freq_dim=4,
    ).eval()


def _shards(values: dict[str, torch.Tensor]) -> list[_TensorShard]:
    keys = list(values)
    return [_TensorShard({name: values[name] for name in keys[offset::2]}) for offset in range(2)]


@pytest.mark.parametrize("size,rank", [(1, 0), (2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3)])
def test_checkpoint_packs_each_tp_shard_in_qkv_order(tmp_path: Path, size: int, rank: int) -> None:
    reference = _model()
    reference.save_config(tmp_path)
    values = reference.state_dict()
    for name, value in values.items():
        for key, offset in (("q", 1), ("k", -4), ("v", 8)):
            if name.endswith(f".attn.to_{key}.weight"):
                # Exactly representable values distinguish Q/K/V, heads and TP ranks.
                rows = torch.arange(value.size(0))[:, None] // 32
                columns = torch.arange(value.size(1))[None, :] % 8
                value.copy_(offset + rows * 2 + columns / 16)
    tp = TensorParallel(rank, size, _unused_collective, _unused_collective)
    sp = SequenceParallel(0, 1, _unused_collective, _unused_collective)
    denoiser = MiniMaxH3Denoiser(str(tmp_path), _shards(values), torch.device("cpu"), tp, sp)
    inputs = ((torch.arange(17 * 64) % 7 - 3).reshape(1, 17, 64) / 4).to(torch.bfloat16)
    names = ["transformer_blocks.0", "transformer_blocks.1", "token_refiner.refiner_blocks.0"]
    for name in names:
        attn = denoiser.model.get_submodule(name).attn
        expected = [
            values[f"{name}.attn.to_{key}.weight"].chunk(size)[rank].to(torch.bfloat16) for key in ("q", "k", "v")
        ]
        torch.testing.assert_close(attn.to_qkv.weight, torch.cat(expected), rtol=0, atol=0)
        for output, weight in zip(attn.to_qkv(inputs).chunk(3, dim=-1), expected, strict=True):
            torch.testing.assert_close(output, F.linear(inputs, weight), rtol=0, atol=0)
        assert attn.to_qkv.weight.dtype == torch.bfloat16
        assert not attn.to_qkv.weight.requires_grad
        assert attn.to_q is attn.to_k is attn.to_v is None
    assert denoiser.model.proj_in.weight.dtype == torch.float32
    assert denoiser.model.proj_out.weight.dtype == torch.float32


@pytest.fixture(scope="module")
def parallel_groups() -> Iterator[tuple[TensorParallel, SequenceParallel]]:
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

    def reduce(value: torch.Tensor) -> torch.Tensor:
        dist.all_reduce(value, group=tp_group)
        return value

    def gather(value: torch.Tensor, group: dist.ProcessGroup, axis: int) -> torch.Tensor:
        parts = [torch.empty_like(value) for _ in range(2)]
        dist.all_gather(parts, value.contiguous(), group=group)
        return torch.cat(parts, dim=axis)

    def tp_gather(value: torch.Tensor) -> torch.Tensor:
        return gather(value, tp_group, -1)

    def sp_gather(value: torch.Tensor) -> torch.Tensor:
        return gather(value, sp_group, 1)

    def exchange(value: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
        scatter_dim, gather_dim = (2, 1) if scatter_heads else (1, 2)
        packed = torch.stack(value.chunk(2, dim=scatter_dim)).contiguous()
        received = torch.empty_like(packed)
        dist.all_to_all_single(received, packed, group=sp_group)
        return torch.cat(received.unbind(), dim=gather_dim)

    yield (
        TensorParallel(dist.get_rank(tp_group), 2, reduce, tp_gather),
        SequenceParallel(dist.get_rank(sp_group), 2, sp_gather, exchange),
    )
    dist.destroy_process_group()


@_REQUIRES_FOUR_NPUS
@pytest.mark.parametrize("dual_timestep", [False, True])
def test_tp_sp_block_matches_unsharded_diffusers(
    parallel_groups: tuple[TensorParallel, SequenceParallel], tmp_path: Path, dual_timestep: bool
) -> None:
    tp, sp = parallel_groups
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    reference = _model(head_dim=64)
    reference.save_config(tmp_path)
    denoiser = MiniMaxH3Denoiser(str(tmp_path), _shards(reference.state_dict()), device, tp, sp)
    reference.to(device=device, dtype=torch.bfloat16)
    torch.manual_seed(53)
    rows, padded_rows, local_rows = 113, 128, 64
    hidden = torch.randn(1, padded_rows, 64, dtype=torch.bfloat16).to(device)
    temb = torch.randn(2 if dual_timestep else 1, 32, dtype=torch.bfloat16).to(device)
    indices = torch.arange(rows, device=device) % (6 if dual_timestep else 3)
    padded_indices = F.pad(indices, (0, padded_rows - rows))
    positions = F.pad(torch.arange(rows * 3).reshape(rows, 3).float().to(device) / 13, (0, 0, 0, padded_rows - rows))
    rotary = tuple(value.to(torch.bfloat16) for value in denoiser.model.rope(positions))
    start = sp.rank * local_rows
    with torch.no_grad():
        expected = reference.transformer_blocks[0](
            hidden[:, :rows], temb, indices, tuple(value[:rows] for value in rotary)
        )
        actual = _forward_block(
            denoiser.model.transformer_blocks[0],
            hidden.narrow(1, start, local_rows),
            temb=temb,
            modulation_indices=padded_indices.narrow(0, start, local_rows),
            rotary=tuple(value.narrow(0, start, local_rows) for value in rotary),
            sp=sp,
            live_rows=rows,
            laser=None,
        )
    count = min(local_rows, rows - start)
    target = expected[:, start : start + count]
    torch.testing.assert_close(actual[:, :count], target, rtol=0.03, atol=0.03)
    logger.info(
        f"rank={dist.get_rank()} dual={dual_timestep} block max_abs={(actual[:, :count] - target).abs().max().item():.8g}"
    )


@_REQUIRES_FOUR_NPUS
def test_tp_refiner_matches_unsharded_diffusers(
    parallel_groups: tuple[TensorParallel, SequenceParallel], tmp_path: Path
) -> None:
    tp, sp = parallel_groups
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    reference = _model(head_dim=64)
    reference.save_config(tmp_path)
    denoiser = MiniMaxH3Denoiser(str(tmp_path), _shards(reference.state_dict()), device, tp, sp)
    reference.to(device=device, dtype=torch.bfloat16)
    torch.manual_seed(59)
    prompt = torch.randn(1, 19, 5120, dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        expected = reference.token_refiner(reference.context_embedder(prompt))
        actual = denoiser.model.token_refiner(denoiser.model.context_embedder(prompt))
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)
    logger.info(f"rank={dist.get_rank()} refiner max_abs={(actual - expected).abs().max().item():.8g}")

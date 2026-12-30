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

"""FastH3 CPU checks and distributed AdaLN checks (torchrun with XLLM_TEST_NPU=1)."""

import os
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from diffusers import MiniMaxH3Transformer3DModel

from scripts.logger import logger
from xllm_omni.python.dit.models.transformers import minimax_h3
from xllm_omni.python.dit.models.transformers.minimax_h3 import (
    MiniMaxH3Denoiser,
    PackedLayout,
    _forward_block,
)
from xllm_omni.python.dit.models.transformers.minimax_h3_vsa import FastH3VSA
from xllm_omni.python.dit.parallel import SequenceParallel, TensorParallel


class _TensorShard:
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = tensors

    def keys(self) -> list[str]:
        return list(self._tensors)

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._tensors[name]


@pytest.mark.parametrize("tile_size", [64, 128])
def test_fasth3_routing_and_compression(tile_size: int) -> None:
    # Two dense segments, an optional reference video, target audio and a
    # 2x3xW target. The last spatial tile has just one column per row.
    width = tile_size // 16
    refs = ((1, 1, 9),) if tile_size == 128 else ()
    segments = (2, 3, *refs, 1, (2, 3, width * 5 + 1))
    target_start = 15 if refs else 6
    grid = torch.arange(target_start, target_start + 6 * (width * 5 + 1)).view(6, -1)
    target = [columns.flatten() for columns in grid.split(width, 1)]
    prefix = [torch.arange(2), torch.arange(2, 5), torch.tensor([target_start - 1])]
    reference = [torch.arange(5, 13), torch.tensor([13])] if refs else []
    tiles = prefix + reference + target
    live = target_start + grid.numel()
    generator = torch.Generator().manual_seed(72)
    q, k, v, gate = torch.randn(4, 1, live + 7, 2, 4, generator=generator).unbind()
    q.fill_(1)
    # The heads rank keys oppositely. Even a low-scoring reference region
    # must contribute its own best tile, independent of the target budget.
    for index, rows in enumerate(tiles):
        k[:, rows, 0] = index / 10
        k[:, rows, 1] = -index / 10
    actual = FastH3VSA(segments, tile_size, q.device).attention(q, k, v, gate)
    expected = torch.zeros_like(actual)
    for head in range(2):
        keep = 1 if refs else 2
        chosen = reference[-1:] + target[-keep:] if head == 0 else reference[:1] + target[:keep]
        pooled_keys = torch.stack([k[0, rows, head].mean(0) for rows in tiles])
        pooled_values = torch.stack([v[0, rows, head].mean(0) for rows in tiles])
        coarse = torch.nn.functional.scaled_dot_product_attention(q[0, :1, head], pooled_keys, pooled_values)
        for queries, keys in ((prefix, tiles), (reference + target, prefix + chosen)):
            qr, kr = torch.cat(queries), torch.cat(keys)
            fine = torch.nn.functional.scaled_dot_product_attention(q[0, qr, head], k[0, kr, head], v[0, kr, head])
            expected[0, qr, head] = fine + gate[0, qr, head] * coarse
    torch.testing.assert_close(actual, expected)


def test_fasth3_rejects_gates_without_inference_contract(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    shards = [_TensorShard({}), _TensorShard({"transformer_blocks.1.attn.to_gate_compress.weight": torch.empty(1)})]
    tp = TensorParallel(0, 1, torch.clone, torch.clone)
    sp = SequenceParallel(0, 1, torch.clone, lambda x, _: x)
    with pytest.raises(ValueError, match="fastvideo_inference"):
        MiniMaxH3Denoiser(str(tmp_path), shards, torch.device("cpu"), tp, sp)


def test_fasth3_omni_shards_gates_and_fuses_pdd_heads(tmp_path: Path) -> None:
    model = MiniMaxH3Transformer3DModel(
        num_attention_heads=4,
        attention_head_dim=32,
        hidden_size=128,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=256,
        in_channels=4,
        audio_in_channels=8,
        patch_size=(1, 2, 2),
        freq_dim=32,
        time_embed_hidden_dim=128,
        time_embed_dim=64,
        rope_freq_dim=4,
    )
    model.register_to_config(pdd_steps=32)
    model.save_config(tmp_path)
    tensors = model.state_dict()
    generator = torch.Generator().manual_seed(72)
    gate = torch.randn(model.transformer_blocks[0].attn.to_q.weight.shape, generator=generator)
    tensors["transformer_blocks.0.attn.to_gate_compress.weight"] = gate
    for name in ("proj_out", "audio_proj_out"):
        for field in ("weight", "bias"):
            key = f"{name}.{field}"
            tensors[key] = torch.randn(32, *tensors[key].shape, generator=generator).flatten(0, 1)
    tp = TensorParallel(1, 2, torch.clone, torch.clone)
    sp = SequenceParallel(0, 1, torch.clone, lambda x, _: x)
    denoiser = MiniMaxH3Denoiser(str(tmp_path), [_TensorShard(tensors)], torch.device("cpu"), tp, sp, vsa_tile_size=128)
    attn = denoiser.model.transformer_blocks[0].attn
    torch.testing.assert_close(attn.to_gate_compress.weight, gate.chunk(2)[1].bfloat16())
    hidden = torch.randn(1, 3, 128, generator=generator)
    for name in ("proj_out", "audio_proj_out"):
        all_heads = torch.nn.functional.linear(hidden, tensors[f"{name}.weight"], tensors[f"{name}.bias"])
        local = all_heads.unflatten(-1, (32, -1)).chunk(2, dim=-1)[1]
        expected = local[..., 5, :] * 0.25 + local[..., 6, :] * 0.75
        actual = getattr(denoiser.model, name)(hidden, 5, torch.tensor([0.25, 0.75]))
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    del tensors["transformer_blocks.0.attn.to_gate_compress.weight"]
    with pytest.raises(ValueError, match="to_gate_compress"):
        MiniMaxH3Denoiser(str(tmp_path), [_TensorShard(tensors)], torch.device("cpu"), tp, sp, vsa_tile_size=128)


def _gather(tensor: torch.Tensor, group: dist.ProcessGroup, axis: int) -> torch.Tensor:
    parts = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, tensor.contiguous(), group=group)
    return torch.cat(parts, dim=axis)


@pytest.fixture(scope="module")
def parallel_groups(distributed_world: None) -> tuple[dist.ProcessGroup, dist.ProcessGroup]:
    rank, world = dist.get_rank(), dist.get_world_size()
    for start in range(0, world, 2):
        ranks = [start, start + 1]
        group = dist.new_group(ranks)
        if rank in ranks:
            tp_group = group
    for offset in range(2):
        ranks = list(range(offset, world, 2))
        group = dist.new_group(ranks)
        if rank in ranks:
            sp_group = group
    return tp_group, sp_group


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("dual_timestep", [False, True])
def test_batched_adaln_preserves_modulation_blocks_and_predictions(
    parallel_groups: tuple[dist.ProcessGroup, dist.ProcessGroup],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dual_timestep: bool,
    asynchronous: bool,
) -> None:
    # The tiny model cannot enter the 5376-wide fused block. Keep the shared
    # test kernel policy while exercising real projections and collectives.
    monkeypatch.setattr(minimax_h3, "_supports_fused_block", lambda _device: False)
    tp_group, sp_group = parallel_groups
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    gathers: list[tuple[int, ...]] = []

    def tp_gather(tensor: torch.Tensor) -> torch.Tensor:
        gathers.append(tuple(tensor.shape))
        return _gather(tensor, tp_group, -1)

    def reduce(tensor: torch.Tensor) -> torch.Tensor:
        dist.all_reduce(tensor, group=tp_group)
        return tensor

    def sp_gather(tensor: torch.Tensor) -> torch.Tensor:
        return _gather(tensor, sp_group, 1)

    def exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
        scatter_axis, gather_axis = (2, 1) if scatter_heads else (1, 2)
        size = dist.get_world_size(sp_group)
        packed = torch.stack([part.contiguous() for part in tensor.chunk(size, dim=scatter_axis)])
        received = torch.empty_like(packed)
        dist.all_to_all_single(received, packed, group=sp_group)
        return torch.cat(list(received.unbind(0)), dim=gather_axis).contiguous()

    async_calls: list[bool] = []

    def async_exchange(tensor: torch.Tensor, scatter_heads: bool) -> Callable[[], torch.Tensor]:
        async_calls.append(scatter_heads)
        scatter_axis, gather_axis = (2, 1) if scatter_heads else (1, 2)
        size = dist.get_world_size(sp_group)
        packed = torch.stack([part.contiguous() for part in tensor.chunk(size, dim=scatter_axis)])
        received = torch.empty_like(packed)
        work = dist.all_to_all_single(received, packed, group=sp_group, async_op=True)

        def finish() -> torch.Tensor:
            work.wait()
            return torch.cat(list(received.unbind(0)), dim=gather_axis).contiguous()

        return finish

    tp = TensorParallel(dist.get_rank(tp_group), 2, reduce, tp_gather)
    sp = SequenceParallel(
        dist.get_rank(sp_group),
        dist.get_world_size(sp_group),
        sp_gather,
        exchange,
        async_exchange=async_exchange if asynchronous else None,
    )
    torch.manual_seed(41)
    reference = MiniMaxH3Transformer3DModel(
        num_attention_heads=8,
        attention_head_dim=32,
        hidden_size=256,
        num_layers=4,
        num_refiner_layers=0,
        ffn_dim=512,
        in_channels=4,
        audio_in_channels=8,
        patch_size=(1, 2, 2),
        freq_dim=32,
        time_embed_hidden_dim=128,
        time_embed_dim=64,
        rope_freq_dim=4,
    ).eval()
    reference.save_config(tmp_path)
    denoiser = MiniMaxH3Denoiser(str(tmp_path), [_TensorShard(reference.state_dict())], device, tp, sp).eval()
    del reference
    rows = 113
    indices = torch.arange(rows, device=device)
    tags = indices % 3
    timesteps = indices // 7 % (2 if dual_timestep else 1)
    layout = PackedLayout(
        torch.stack((indices, indices % 7, indices % 11), dim=-1).float(),
        tags,
        indices[tags == 0],
        indices[tags == 2],
        indices[tags == 1],
        (timesteps, timesteps, timesteps),
    )
    prompt = torch.randn(1, layout.text_indices.numel(), 5120, device=device)
    video = torch.randn(1, layout.video_indices.numel(), 16, device=device)
    audio = torch.randn(1, layout.audio_indices.numel(), 8, device=device)
    times = torch.tensor([0.7319, 0.1827] if dual_timestep else [0.7319], device=device)
    with torch.no_grad():
        conditioning = denoiser.prepare_conditioning(prompt, layout)
        temb = denoiser.model.time_embedder(denoiser.model.time_proj(times))
        assert temb.dtype == torch.float32
        expected = tuple(block.adaln_proj(temb) for block in denoiser.model.transformer_blocks)
        gathers.clear()
        actual = denoiser._batch_block_adaln(temb)
        assert gathers == [(4, times.numel(), 2304)]
        for layer, (params, target) in enumerate(zip(actual, expected)):
            for component, (value, expected_value) in enumerate(zip(params, target)):
                torch.testing.assert_close(value, expected_value, rtol=0, atol=0)
                assert value.dtype == torch.bfloat16
                logger.info(f"rank={dist.get_rank()} layer={layer} modulation={component} max_abs=0")

        hidden = torch.randn(1, conditioning.local_rows, 256, device=device, dtype=torch.bfloat16)
        modulation_indices = torch.nn.functional.pad(timesteps * 3 + tags, (0, conditioning.padded_rows - rows))
        kwargs = dict(
            temb=temb,
            modulation_indices=modulation_indices.narrow(0, conditioning.local_start, conditioning.local_rows),
            rotary=conditioning.rotary,
            sp=sp,
            live_rows=rows,
            laser=None,
        )
        eager, batched = hidden, hidden
        for layer, block in enumerate(denoiser.model.transformer_blocks):
            eager = _forward_block(block, eager, **kwargs)
            batched = _forward_block(block, batched, adaln_params=actual[layer], **kwargs)
            torch.testing.assert_close(batched, eager, rtol=0, atol=0)

        # Select the original block path while keeping all actual projections,
        # attention, communication and output heads in the comparison.
        with monkeypatch.context() as patch:
            patch.setattr(denoiser, "_batch_block_adaln", lambda temb: None)
            gathers.clear()
            eager_predictions = denoiser(video, audio, times, timesteps, conditioning)
            assert gathers.count((times.numel(), 2304)) == 4
        gathers.clear()
        predictions = denoiser(video, audio, times, timesteps, conditioning)
        assert gathers.count((4, times.numel(), 2304)) == 1
        assert (times.numel(), 2304) not in gathers
        for value, target in zip(predictions, eager_predictions):
            torch.testing.assert_close(value, target, rtol=0, atol=0)

        assert bool(async_calls) == asynchronous
        if asynchronous:
            denoiser._sp = SequenceParallel(sp.rank, sp.size, sp_gather, exchange)
            synchronous_predictions = denoiser(video, audio, times, timesteps, conditioning)
            denoiser._sp = sp
            for value, target in zip(predictions, synchronous_predictions, strict=True):
                torch.testing.assert_close(value, target, rtol=0, atol=0)

        from xllm_omni.python.dit.cache_dit.adapters.minimax_h3 import MiniMaxH3CacheStack
        from xllm_omni.python.dit.cache_dit.runtime import CacheDiTRuntime

        def reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
            dist.all_reduce(tensor)
            return tensor / dist.get_world_size()

        stack = MiniMaxH3CacheStack(denoiser.model.transformer_blocks, sp, None)
        runtime = CacheDiTRuntime(reduce_mean, dist.get_rank(), dist.get_world_size())
        config = dict(
            Fn_compute_blocks=1,
            Bn_compute_blocks=1,
            max_warmup_steps=0,
            residual_diff_threshold=10.0,
            max_continuous_cached_steps=-1,
            enable_taylorseer=False,
            taylorseer_order=1,
        )
        runtime.begin_request(stack, config, 5)
        denoiser.cache_stack = stack
        gathers.clear()
        for _ in range(5):
            denoiser(video, audio, times, timesteps, conditioning)
        stats = runtime.end_request()
        assert stats["cached_steps"]
        assert stats["block_calls"][1] < stats["block_calls"][0]
        assert gathers.count((times.numel(), 2304)) == sum(stats["block_calls"])
        assert (4, times.numel(), 2304) not in gathers
        runtime.disable()
        denoiser.cache_stack = None
        resumed = denoiser(video, audio, times, timesteps, conditioning)
        for value, target in zip(resumed, predictions):
            torch.testing.assert_close(value, target, rtol=0, atol=0)

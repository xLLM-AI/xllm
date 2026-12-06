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

"""Run with four or eight idle NPUs using torchrun and XLLM_TEST_NPU=1."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from diffusers import MiniMaxH3Transformer3DModel
from torch.nn import functional as F

from scripts.logger import logger
from xllm.python.dit.models.transformers import minimax_h3
from xllm.python.dit.models.transformers.minimax_h3 import MiniMaxH3Denoiser, PackedConditioning, PackedLayout
from xllm.python.dit.parallel import SequenceParallel, TensorParallel

pytestmark = pytest.mark.skipif(
    os.environ.get("XLLM_TEST_NPU") != "1" or os.environ.get("WORLD_SIZE") not in {"4", "8"},
    reason="requires torchrun with four or eight idle NPUs",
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
def distributed_world() -> Iterator[None]:
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    yield
    dist.destroy_process_group()


@pytest.fixture(scope="module", params=(1, 2, 4, 8))
def parallel_groups(
    request: pytest.FixtureRequest, distributed_world: None
) -> tuple[dist.ProcessGroup, dist.ProcessGroup]:
    tp_size = int(request.param)
    world = dist.get_world_size()
    if world % tp_size:
        pytest.skip("TP size must divide the available NPU count")
    rank = dist.get_rank()
    for start in range(0, world, tp_size):
        ranks = list(range(start, start + tp_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            tp_group = group
    for offset in range(tp_size):
        ranks = list(range(offset, world, tp_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            sp_group = group
    return tp_group, sp_group


@pytest.mark.parametrize("reduce_scatter", [False, True], ids=["all_reduce", "reduce_scatter"])
@pytest.mark.parametrize("exact", [False, True], ids=["random", "exact"])
def test_fused_tp_matmul_preserves_distributed_projection(
    distributed_world: None,
    monkeypatch: pytest.MonkeyPatch,
    reduce_scatter: bool,
    exact: bool,
) -> None:
    import torch_npu
    from xllm_kernel.ops import collectives

    # A2 fused collectives must share one communicator for the process lifetime.
    # Launch four and eight ranks separately instead of switching TP subgroups.
    tp_group = dist.group.WORLD
    tp_size = dist.get_world_size(tp_group)
    if not collectives.has_matmul_all_reduce() or not collectives.has_matmul_reduce_scatter():
        pytest.skip("TorchNPU does not provide the fused matmul collectives")
    # The shared test policy omits opt-in MMAR. Use its real TorchNPU binding,
    # while service measurements exercise the model's explicit kernel policy.
    monkeypatch.setattr(collectives, "matmul_all_reduce", torch_npu.npu_mm_all_reduce_base)
    monkeypatch.setattr(torch.npu.matmul, "allow_hf32", False)
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(43 + dist.get_rank())
    width = (14336 if reduce_scatter else 7168) // tp_size
    states = torch.randn(1, 8192, width, dtype=torch.bfloat16, device=device) * 0.1
    weight = torch.randn(5376, width, dtype=states.dtype, device=device) * 0.1
    if exact:
        states.zero_()
        states[0, :, 0] = torch.arange(8192, device=device) % 7 + dist.get_rank()
        weight.zero_()
        weight[:, 0] = torch.arange(5376, device=device) % 3 - 1
    with torch.no_grad():
        # Compare both rank counts against FP32 instead of a BF16 reduction
        # whose intermediate rounding changes with the collective algorithm.
        expected = F.linear(states.float(), weight.float())
        partial_magnitudes = expected.abs()
        dist.all_reduce(partial_magnitudes, group=tp_group)
        dist.all_reduce(expected, group=tp_group)
        hcom = tp_group._get_backend(device).get_hccl_comm_name(device.index)

        def gather_tokens(tensor: torch.Tensor) -> torch.Tensor:
            return _gather(tensor, tp_group, 0)

        actual = minimax_h3._fused_tp_matmul(
            states,
            weight,
            get_comm_name=lambda: hcom,
            tp_size=tp_size,
            gather_tokens=gather_tokens if reduce_scatter else None,
        )
        assert actual is not None
        assert actual.dtype == states.dtype
        assert actual.shape == expected.shape
        if exact:
            torch.testing.assert_close(actual.float(), expected, rtol=0, atol=0)
            return
        # Cancellation makes per-element relative error misleading for BF16.
        # Bound random-input error by the FP32 signal; exact inputs above also
        # verify every rank, token and output column without a tolerance.
        error = actual.float() - expected
        signal_rms = expected.square().mean().sqrt()
        relative_rmse = error.square().mean().sqrt() / signal_rms
        relative_max = error.abs().max() / signal_rms
        logger.info(
            "TP%s reduce_scatter=%s relative_rmse=%s relative_max=%s",
            tp_size,
            reduce_scatter,
            relative_rmse.item(),
            relative_max.item(),
        )
        assert relative_rmse.item() < 0.01
        # A local partial, TP reduction and final cast may round in BF16.
        # Scale the summation bound by sum(abs(partials)), so cancellation
        # does not turn valid rounding into an unbounded relative error.
        unit_roundoff = torch.finfo(states.dtype).eps / 2
        rounds = tp_size + 1
        gamma = rounds * unit_roundoff / (1 - rounds * unit_roundoff)
        assert (error.abs() <= gamma * partial_magnitudes).all().item()


@pytest.mark.parametrize("dual_timestep", [False, True])
@pytest.mark.parametrize("media_layout", ["audio_first", "video_first", "interleaved"])
def test_output_heads_preserve_packed_rows(
    parallel_groups: tuple[dist.ProcessGroup, dist.ProcessGroup],
    tmp_path: Path,
    media_layout: str,
    dual_timestep: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The shared test runtime owns kernel policy. Compare topology with real
    # Torch NPU operators; service tests cover the fused H3 execution path.
    monkeypatch.setattr(minimax_h3, "_supports_fused_block", lambda _device: False)
    tp_group, sp_group = parallel_groups
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    tp_inputs: list[tuple[int, ...]] = []
    sp_inputs: list[torch.Tensor] = []
    sp_exchanges: list[bool] = []

    def tp_gather(tensor: torch.Tensor) -> torch.Tensor:
        tp_inputs.append(tuple(tensor.shape))
        return _gather(tensor, tp_group, -1)

    def sp_gather(tensor: torch.Tensor) -> torch.Tensor:
        sp_inputs.append(tensor)
        return _gather(tensor, sp_group, 1)

    def reduce(tensor: torch.Tensor) -> torch.Tensor:
        dist.all_reduce(tensor, group=tp_group)
        return tensor

    def exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
        sp_exchanges.append(scatter_heads)
        scatter_axis, gather_axis = (2, 1) if scatter_heads else (1, 2)
        size = dist.get_world_size(sp_group)
        packed = torch.stack([part.contiguous() for part in tensor.chunk(size, dim=scatter_axis)])
        received = torch.empty_like(packed)
        dist.all_to_all_single(received, packed, group=sp_group)
        return torch.cat(list(received.unbind(0)), dim=gather_axis).contiguous()

    tp = TensorParallel(dist.get_rank(tp_group), dist.get_world_size(tp_group), reduce, tp_gather)
    sp = SequenceParallel(dist.get_rank(sp_group), dist.get_world_size(sp_group), sp_gather, exchange)
    torch.manual_seed(37)
    reference = MiniMaxH3Transformer3DModel(
        num_attention_heads=8,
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
            expected = tensors[f"{name}.{parameter}"].chunk(tp.size)[tp.rank]
            torch.testing.assert_close(getattr(loaded, parameter).cpu(), expected, rtol=0, atol=0)
        assert loaded.weight.dtype == torch.float32
    reference.proj_out.to(device)
    reference.audio_proj_out.to(device)

    rows, padded_rows = 113, 128
    local_rows = padded_rows // sp.size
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
    video_channels = expected[0].size(-1) // tp.size
    audio_channels = expected[1].size(-1) // tp.size
    assert sp_inputs[0].shape == (1, local_rows, video_channels + audio_channels)
    assert sp_inputs[0].dtype == torch.float32
    assert tp_inputs[-2:] == [(1, video_indices.numel(), video_channels), (1, audio_indices.numel(), audio_channels)]
    assert not sp_exchanges

    unsharded = MiniMaxH3Denoiser(
        str(tmp_path),
        [_TensorShard(tensors)],
        device,
        TensorParallel(0, 1, lambda value: value, lambda value: value),
        SequenceParallel(0, 1, lambda value: value, lambda value, scatter_heads: value),
    )
    prompt = torch.randn(1, layout.text_indices.numel(), 5120, device=device)
    video = torch.randn(1, video_indices.numel(), reference.proj_out.out_features, device=device)
    audio = torch.randn(1, audio_indices.numel(), reference.audio_proj_out.out_features, device=device)
    times = torch.tensor([0.73, 0.18] if dual_timestep else [0.73], device=device)
    with torch.no_grad():
        conditioning = denoiser.prepare_conditioning(prompt, layout)
        local_conditioning = unsharded.prepare_conditioning(prompt, layout)
        predictions = denoiser(video, audio, times, timesteps, conditioning)
        local_predictions = unsharded(video, audio, times, timesteps, local_conditioning)
    for modality, prediction, target in zip(("video", "audio"), predictions, local_predictions, strict=True):
        # BF16 matmuls can use different reduction orders across TP layouts.
        torch.testing.assert_close(prediction, target, rtol=2e-2, atol=1e-2)
        logger.info(
            f"rank={dist.get_rank()} TP{tp.size}/SP{sp.size} {modality} prediction max_abs={(prediction - target).abs().max().item():.8g}"
        )

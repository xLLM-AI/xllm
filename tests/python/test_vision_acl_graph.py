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

"""Vision encoder graph admission, layout keying and output ownership."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from xllm.python.model_executor.runners.vision_acl_graph import VisionAclGraphRunner
from xllm.python.model_loader import ParallelLoadContext
from xllm.python.models.qwen3_vision import Qwen3VLVisionConfig, Qwen3VLVisionTransformer

_PIXEL_COLUMNS = 8


def _pixels(patches: int, fill: float = 1.0) -> torch.Tensor:
    return torch.full((patches, _PIXEL_COLUMNS), fill)


@pytest.fixture
def vision_model() -> SimpleNamespace:
    """A stand-in encoder: one output row per spatial-merge group of patches."""

    def forward(pixel_values: torch.Tensor, grid_rows: list[list[int]]) -> torch.Tensor:
        rows = sum(t * h * w for t, h, w in grid_rows) // 4
        return pixel_values[:rows, :2] * 2.0

    return SimpleNamespace(side_effect=Mock(side_effect=forward))


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch, vision_model: SimpleNamespace) -> VisionAclGraphRunner:
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            current_stream=Mock(return_value=Mock()),
            Stream=Mock(return_value=Mock()),
            stream=Mock(side_effect=lambda *args: nullcontext()),
            NPUGraph=Mock(side_effect=Mock),
            graph=Mock(side_effect=lambda *args, **kwargs: nullcontext()),
            graph_pool_handle=Mock(return_value=(0, 0)),
            mem_get_info=Mock(return_value=(1 << 40, 1 << 40)),
        ),
        raising=False,
    )
    # The runner only calls the encoder, so a plain callable stands in for it.
    model = vision_model.side_effect
    return VisionAclGraphRunner(model, torch.device("cpu"), max_graphs=2)


def test_layout_is_captured_once_and_replayed(runner: VisionAclGraphRunner) -> None:
    grid = [[1, 2, 2]]
    first = runner.execute(_pixels(4), grid)
    second = runner.execute(_pixels(4, fill=3.0), grid)

    assert torch.npu.graph.call_count == 1
    assert first.shape == second.shape


def test_distinct_layouts_get_distinct_graphs(runner: VisionAclGraphRunner) -> None:
    runner.execute(_pixels(4), [[1, 2, 2]])
    runner.execute(_pixels(16), [[1, 4, 4]])
    assert torch.npu.graph.call_count == 2

    runner.execute(_pixels(8), [[1, 2, 2], [1, 2, 2]])
    assert torch.npu.graph.call_count == 2
    assert runner.eager_encodes == 1


def test_budget_exhaustion_keeps_a_layout_eager(runner: VisionAclGraphRunner, vision_model: SimpleNamespace) -> None:
    runner.execute(_pixels(4), [[1, 2, 2]])
    runner.execute(_pixels(16), [[1, 4, 4]])
    captures = torch.npu.graph.call_count
    calls = vision_model.side_effect.call_count

    rejected = runner.execute(_pixels(36), [[1, 6, 6]])
    assert torch.npu.graph.call_count == captures
    assert vision_model.side_effect.call_count == calls + 1, "the over-budget layout must run the encoder eagerly"
    assert rejected.shape[0] == 9
    assert runner.eager_encodes == 1

    # An over-budget layout is not retried, and nothing is remembered per
    # layout: the budget never frees up, so such state would grow with the
    # variety of the traffic rather than with the deployment's geometry count.
    runner.execute(_pixels(36), [[1, 6, 6]])
    runner.execute(_pixels(64), [[1, 8, 8]])
    assert torch.npu.graph.call_count == captures
    assert runner.eager_encodes == 3


def test_replay_output_is_not_the_captured_buffer(runner: VisionAclGraphRunner) -> None:
    grid = [[1, 2, 2]]
    runner.execute(_pixels(4), grid)
    kept = runner.execute(_pixels(4, fill=2.0), grid)
    captured = next(iter(runner._graphs.values())).static_output
    # The framework keeps the encoder output across prefill chunks and in its
    # encoder cache, while the next replay overwrites the captured buffer, so
    # the two must not be the same storage.
    assert kept.data_ptr() != captured.data_ptr()
    assert torch.equal(kept, captured)


def test_pixel_rows_must_match_the_grid(runner: VisionAclGraphRunner) -> None:
    # A grid that does not describe these pixels would slice the wrong rows.
    with pytest.raises(ValueError, match="pixel rows"):
        runner.execute(_pixels(5), [[1, 2, 2]])


def test_vision_forward_passes_frame_boundaries_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Qwen3VLVisionConfig(
        deepstack_visual_indexes=[],
        depth=1,
        hidden_size=16,
        num_heads=2,
        patch_size=2,
        temporal_patch_size=1,
        intermediate_size=32,
        out_hidden_size=4,
        num_position_embeddings=16,
        dtype=torch.float32,
    )
    vision = Qwen3VLVisionTransformer(config, torch.device("cpu"), ParallelLoadContext(0, 1))
    block = Mock(side_effect=lambda hidden, *_: hidden)
    monkeypatch.setattr(vision.blocks[0], "forward", block)
    output = vision(torch.ones(24, 12), torch.tensor([[2, 2, 2], [1, 4, 4]]))
    # Packed attention offsets start at zero. The NPU binding strips it for CANN.
    assert block.call_args.args[1] == [0, 4, 8, 24]
    assert output.shape == (6, 4)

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

"""Run with torchrun --standalone --nproc-per-node=2 -m pytest <this file>."""

import os
from collections.abc import Iterator
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from xllm_kernel.ops import moe

torch_npu = pytest.importorskip("torch_npu")
cann_ops_transformer = pytest.importorskip("cann_ops_transformer")

pytestmark = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 2,
    reason="Requires a two-rank NPU torchrun job",
)


@pytest.fixture(scope="module")
def _hccl_group() -> Iterator[None]:
    """Avoid HCCL communicator reinitialization within one torchrun worker."""
    torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=90))
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.usefixtures("_hccl_group")
@pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "w8a8"])
def test_mega_moe_routes_to_the_other_rank(quantized: bool) -> None:
    from xllm.python.kernels_npu.moe import encode_mega_moe_scale

    rank = int(os.environ["LOCAL_RANK"])
    previous_format = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    buffer = None
    try:
        dist.all_reduce(torch.ones(1, device="npu"))
        buffer = cann_ops_transformer.get_symm_buffer_for_mega_moe(
            dist.group.WORLD,
            2,
            8,
            1,
            1024,
            512,
            dispatch_quant_mode=2 if quantized else 0,
            dispatch_quant_out_dtype=torch.int8 if quantized else None,
        )
        scales1: list[torch.Tensor] = []
        scales2: list[torch.Tensor] = []
        if quantized:
            torch.npu.config.allow_internal_format = True
            weight1 = torch_npu.npu_format_cast(torch.ones((1, 1024, 1024), dtype=torch.int8, device="npu"), 29)
            weight2 = torch_npu.npu_format_cast(torch.ones((1, 512, 1024), dtype=torch.int8, device="npu"), 29)
            assert torch_npu.get_npu_format(weight1) == torch_npu.get_npu_format(weight2) == 29
            scale1 = torch.full((1, 1024), 1 / 1024, dtype=torch.float32, device="npu")
            scale2 = torch.full((1, 1024), (rank + 1) / 512, dtype=torch.float32, device="npu")
            scales1 = [encode_mega_moe_scale(scale1, torch.zeros_like(scale1))]
            scales2 = [encode_mega_moe_scale(scale2, torch.zeros_like(scale2))]
        else:
            weight1 = torch.full((1024, 1024), 1 / 1024, dtype=torch.bfloat16, device="npu")
            weight2 = torch.full((512, 1024), (rank + 1) / 512, dtype=torch.bfloat16, device="npu")

        output, counts = moe.mega_moe(
            buffer.context,
            torch.ones((1, 1024), dtype=torch.bfloat16, device="npu"),
            torch.tensor([[1 - rank]], dtype=torch.int32, device="npu"),
            torch.ones((1, 1), dtype=torch.float32, device="npu"),
            [weight1],
            [weight2],
            scales1,
            scales2,
            2,
            2,
            buffer.ccl_buffer_size,
            8,
        )
        # Each expert scales its output by rank + 1, so local execution cannot
        # satisfy the reference for a token routed to the other rank.
        value = torch.nn.functional.silu(torch.tensor(1.0)).item() * (2 - rank)
        reference = torch.full((1, 1024), value, dtype=torch.bfloat16)
        torch.testing.assert_close(output.cpu(), reference, rtol=0.02, atol=0.02)
        torch.testing.assert_close(counts.cpu(), torch.tensor([1], dtype=torch.int32))
        dist.barrier()
    finally:
        if buffer is not None:
            buffer.destroy()
        torch.npu.config.allow_internal_format = previous_format in ("enable", b"enable")

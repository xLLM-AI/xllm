# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Run with torchrun --standalone --nproc-per-node=2 -m pytest <this file>."""

import os

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
from xllm_kernel.ops.moe import mega


@pytest.mark.skipif(int(os.environ.get("WORLD_SIZE", "1")) != 2, reason="Requires a two-rank torchrun job")
def test_mega_moe_routes_tokens_between_ranks(hccl_group: dist.ProcessGroup) -> None:
    rank = hccl_group.rank()
    dist.all_reduce(torch.ones(1, device="npu"), group=hccl_group)
    buffer = mega.get_symm_buffer_for_mega_moe(hccl_group, 2, 8, 1, 1024, 512)
    try:
        output, counts = mega.mega_moe(
            buffer.context,
            torch.ones((1, 1024), dtype=torch.bfloat16, device="npu"),
            torch.tensor([[1 - rank]], dtype=torch.int32, device="npu"),
            torch.ones((1, 1), dtype=torch.float32, device="npu"),
            [torch.full((1024, 1024), 1 / 1024, dtype=torch.bfloat16, device="npu")],
            [torch.full((512, 1024), (rank + 1) / 512, dtype=torch.bfloat16, device="npu")],
            2,
            2,
            buffer.ccl_buffer_size,
            num_max_tokens_per_rank=8,
        )
        # Each token uses the other rank's expert, whose down projection is rank dependent.
        expected = torch.nn.functional.silu(torch.ones((1, 1024))) * (2 - rank)
        torch.testing.assert_close(output.cpu().float(), expected, atol=0.02, rtol=0.02)
        torch.testing.assert_close(counts.cpu(), torch.tensor([1], dtype=torch.int32))
    finally:
        buffer.destroy()

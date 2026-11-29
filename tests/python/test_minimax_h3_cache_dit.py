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

import os

import pytest
import torch
from torch import nn

from xllm.python.dit.parallel import SequenceParallel

pytestmark = pytest.mark.skipif(os.environ.get("XLLM_TEST_NPU") != "1", reason="requires an idle NPU")


def _identity(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


def _exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
    return tensor


@pytest.mark.parametrize("dual_timestep", [False, True])
def test_real_h3_blocks_preserve_uncached_output_and_input(dual_timestep: bool) -> None:
    pytest.importorskip("cache_dit")
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock

    from xllm.python.dit.cache_dit.adapters.minimax_h3 import MiniMaxH3CacheStack
    from xllm.python.dit.cache_dit.runtime import CacheDiTRuntime

    torch.manual_seed(31)
    device = torch.device("npu:0")
    blocks = (
        nn.ModuleList(
            MiniMaxH3TransformerBlock(
                hidden_size=64,
                num_attention_heads=1,
                attention_head_dim=64,
                ffn_dim=128,
                time_embed_dim=64,
                norm_eps=1e-6,
                qk_norm_eps=1e-6,
            )
            for _ in range(4)
        )
        .to(device=device, dtype=torch.bfloat16)
        .eval()
    )
    sp = SequenceParallel(0, 1, _identity, _exchange)
    stack = MiniMaxH3CacheStack(blocks, sp, None)
    hidden = torch.randn(1, 64, 64, device=device, dtype=torch.bfloat16)
    saved = hidden.clone()
    temb = torch.randn(2 if dual_timestep else 1, 64, device=device, dtype=torch.bfloat16)
    indices = torch.arange(64, device=device) % (6 if dual_timestep else 3)
    rotary = (
        torch.ones(64, 64, device=device, dtype=torch.bfloat16),
        torch.zeros(64, 64, device=device, dtype=torch.bfloat16),
    )
    kwargs = dict(temb=temb, modulation_indices=indices, rotary=rotary, live_rows=64)
    config = dict(
        Fn_compute_blocks=1,
        Bn_compute_blocks=1,
        max_warmup_steps=0,
        residual_diff_threshold=0,
        max_continuous_cached_steps=-1,
        enable_taylorseer=True,
        taylorseer_order=2,
    )
    runtime = CacheDiTRuntime(_identity, 0, 1)
    with torch.no_grad():
        reference = hidden
        for block in blocks:
            reference = block(reference, temb, indices, rotary)
        eager = stack(hidden, **kwargs)
        torch.testing.assert_close(eager, reference, rtol=0.03, atol=0.03)
        runtime.begin_request(stack, config, 5)
        for _ in range(5):
            torch.testing.assert_close(stack(hidden, **kwargs), eager, rtol=0, atol=0)
        stats = runtime.end_request()
        assert stats["stack_calls"] == 5
        assert stats["cached_steps"] == []
        assert stats["block_calls"] == [5] * 4
        torch.testing.assert_close(hidden, saved, rtol=0, atol=0)
        runtime.disable()
        torch.testing.assert_close(stack(hidden, **kwargs), eager, rtol=0, atol=0)

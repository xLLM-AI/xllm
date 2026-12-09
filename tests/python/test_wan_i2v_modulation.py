# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Exercise Wan's mixed-precision kernels and shared first block on NPU."""

import os
import runpy
import subprocess
import sys
from collections.abc import Callable

import pytest
import torch
from diffusers.models.transformers.transformer_wan import WanTransformerBlock

from xllm.python import _load_kernel_package
from xllm.python.dit.cache_dit.adapters.wan_i2v import WanI2VCacheBlock
from xllm.python.dit.models.transformers.wan_i2v import WanI2VBlock, _WanAttentionProcessor
from xllm.python.dit.parallel import SequenceParallel

pytestmark = pytest.mark.skipif(os.environ.get("XLLM_TEST_NPU") != "1", reason="requires an idle NPU")


def _prepare_wan_kernels() -> dict[str, Callable]:
    prepared = _load_kernel_package().initialize(
        device="npu", execution_mode="eager", operations=("wan_layer_norm_modulation", "wan_gated_residual")
    )
    return {name: kernel.function for name, kernel in prepared.items()}


def _check_layer_norm_modulation_preserves_fp32_parameters(
    wan_kernels: dict[str, Callable], batch: int, tokens: int, width: int, magnitude: float
) -> None:
    torch.manual_seed(31)
    # Slice tokens and chunk modulation exactly as the model does; neither
    # layout is contiguous when batch > 1.
    hidden = (torch.randn(batch, tokens * 2, width, device="npu", dtype=torch.bfloat16) * magnitude)[:, ::2]
    if tokens > 1:
        hidden[:, -1].zero_()
    modulation = torch.randn(batch, 6, width, device="npu", dtype=torch.float32)
    shift, scale = modulation.chunk(6, dim=1)[:2]
    saved = hidden.clone()
    with torch.no_grad():
        normalized = torch.nn.functional.layer_norm(hidden.float(), (width,), eps=1e-6)
        expected = (normalized * (1 + scale) + shift).bfloat16()
        actual = wan_kernels["wan_layer_norm_modulation"](hidden, scale, shift, 1e-6)
    delta = actual.float() - expected.float()
    relative_l2 = (delta.norm() / expected.float().norm()).item()
    assert relative_l2 == 0, (batch, tokens, width, magnitude, relative_l2, delta.abs().max().item())
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(hidden, saved, atol=0, rtol=0)
    assert actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    assert actual.data_ptr() != hidden.data_ptr()


def _check_gated_residual_keeps_separate_fp32_multiply_and_add(wan_kernels: dict[str, Callable]) -> None:
    torch.manual_seed(31)
    hidden = torch.randn(2, 34, 5120, device="npu", dtype=torch.bfloat16)[:, ::2]
    branch = torch.randn_like(hidden)
    gates = torch.randn(2, 6, 5120, device="npu", dtype=torch.float32)
    gate = gates[:, 2:3]
    # FMA would produce 3 * 2**-24 here; a BF16 product would produce zero.
    hidden[:, :, 0] = -1.5
    branch[:, :, 0] = 1.5
    gate[:, :, 0] = 1 + 2**-23
    with torch.no_grad():
        expected = (hidden.float() + branch.float() * gate).bfloat16()
        actual = wan_kernels["wan_gated_residual"](hidden, branch, gate)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.all(actual[:, :, 0] == 2**-22)
    assert actual.data_ptr() not in (hidden.data_ptr(), branch.data_ptr())


def _check_modulation_rejects_reduced_precision_parameters(wan_kernels: dict[str, Callable]) -> None:
    hidden = torch.zeros(1, 4, 128, device="npu", dtype=torch.bfloat16)
    scale = torch.zeros(1, 1, 128, device="npu", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="FP32"):
        wan_kernels["wan_layer_norm_modulation"](hidden, scale, scale, 1e-6)


def _identity(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


def _exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
    return tensor


def _check_block_shared_cfg_and_cache_first_block(
    wan_kernels: dict[str, Callable], width: int, ffn_dim: int, cross_attn_norm: bool
) -> None:
    torch.manual_seed(31)
    original = WanTransformerBlock(
        width, ffn_dim, width // 128, cross_attn_norm=cross_attn_norm, added_kv_proj_dim=width
    ).to(device="npu", dtype=torch.bfloat16)
    sp = SequenceParallel(0, 1, _identity, _exchange)
    original.attn1.set_processor(_WanAttentionProcessor(sp))
    original.attn2.set_processor(_WanAttentionProcessor(sp))
    original.attn1.processor.live_rows = 17
    block = WanI2VBlock(original, wan_kernels["wan_layer_norm_modulation"], wan_kernels["wan_gated_residual"])
    assert block.state_dict().keys() == original.state_dict().keys()
    for name, parameter in block.named_parameters():
        assert parameter is original.get_parameter(name)
    hidden = torch.randn(1, 17, width, device="npu", dtype=torch.bfloat16)
    contexts = [torch.randn(1, 769, width, device="npu", dtype=torch.bfloat16) for _ in range(2)]
    timestep = torch.randn(1, 6, width, device="npu", dtype=torch.bfloat16)
    rotary = (
        torch.ones(1, 17, 1, 128, device="npu", dtype=torch.float32),
        torch.zeros(1, 17, 1, 128, device="npu", dtype=torch.float32),
    )
    with torch.no_grad():
        references = [original(hidden, context, timestep, rotary) for context in contexts]
        for context, expected in zip(contexts, references, strict=True):
            torch.testing.assert_close(block(hidden, context, timestep, rotary), expected, atol=0, rtol=0)
        calls = []
        handle = block.attn1.register_forward_pre_hook(lambda module, args: calls.append(1))
        shared = block.prepare_self_attention(hidden, timestep, rotary)
        shared_copy = shared[0].clone()
        cache_block = WanI2VCacheBlock(block, first=True)
        outputs = [
            cache_block(hidden, context, timestep_proj=timestep, rotary=rotary, live_rows=17, shared_first_block=shared)
            for context in contexts
        ]
        handle.remove()
        assert len(calls) == 1
        torch.testing.assert_close(shared[0], shared_copy, atol=0, rtol=0)
        assert outputs[0].data_ptr() != outputs[1].data_ptr()
        for actual, expected in zip(outputs, references, strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_wan_kernels_and_shared_cfg_in_isolated_worker() -> None:
    # The suite has already frozen the LLM kernel policy. DiT prepares its
    # opt-in eager operations in a separate worker at startup.
    script = f"import runpy; runpy.run_path({__file__!r}, run_name='__main__')"
    subprocess.run([sys.executable, "-c", script], check=True)


if __name__ == "__main__":
    bindings = _prepare_wan_kernels()
    for shape in ((1, 1, 128, 0.0001), (2, 17, 5120, 32.0), (1, 8190, 5120, 1.0)):
        _check_layer_norm_modulation_preserves_fp32_parameters(bindings, *shape)
    _check_gated_residual_keeps_separate_fp32_multiply_and_add(bindings)
    _check_modulation_rejects_reduced_precision_parameters(bindings)
    for width, ffn_dim, cross_norm in ((128, 256, False), (128, 256, True), (5120, 13824, True)):
        _check_block_shared_cfg_and_cache_first_block(bindings, width, ffn_dim, cross_norm)
    cache_test = runpy.run_path(str(__file__).replace("test_wan_i2v_modulation.py", "test_wan_i2v_cache_dit.py"))
    for cfg in (False, True):
        cache_test["test_wan_cache_lifecycle_and_cfg_isolation"](cfg, "npu:0", use_fused=True)

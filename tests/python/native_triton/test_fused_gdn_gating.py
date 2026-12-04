# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from fused_gdn_gating import fused_gdn_gating_decode_kernel

NUM_HEADS_TEST_CASES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)


def torch_fused_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    softplus_nn = torch.nn.Softplus(beta=beta, threshold=threshold)
    g = -A_log.float().exp() * softplus_nn(a.float() + dt_bias)
    beta_output = b.sigmoid()
    return (g, beta_output)


def fused_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused computation of g and beta for Gated Delta Net.
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    beta_output = b.sigmoid()
    TODO maybe use torch.compile to replace this triton kernel
    """
    batch, num_heads = a.shape
    seq_len = 1
    grid = (batch, seq_len, triton.cdiv(num_heads, 8))
    g = torch.empty(1, batch, num_heads, dtype=torch.float32, device=a.device)
    beta_output = torch.empty(1, batch, num_heads, dtype=b.dtype, device=b.device)
    fused_gdn_gating_decode_kernel[grid](
        g,
        beta_output,
        A_log,
        a,
        b,
        dt_bias,
        seq_len,
        num_heads,
        beta,
        threshold,
        8,
        num_warps=1,
    )
    return g, beta_output


# default params is for qwen3-next tp4
@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("itype", [torch.bfloat16])
@pytest.mark.parametrize("num_v_heads", NUM_HEADS_TEST_CASES)
def test_gdn_gating(num_tokens, itype, num_v_heads):
    A_log = torch.randn((num_v_heads), dtype=torch.float32)
    a = torch.randn((num_tokens, num_v_heads), dtype=itype)
    b = torch.randn((num_tokens, num_v_heads), dtype=itype)
    dt_bias = torch.ones((num_v_heads), dtype=torch.float32)
    golden_g, golden_beta = torch_fused_gdn_gating(A_log, a, b, dt_bias, dtype=itype)
    npu_g, npu_beta = fused_gdn_gating(A_log.npu(), a.npu(), b.npu(), dt_bias.npu())
    assert torch.allclose(golden_g, npu_g.cpu(), atol=0.001, rtol=0.001)
    assert torch.allclose(golden_beta, npu_beta.cpu(), atol=0.001, rtol=0.001)
    print(f"test pass for num_tokens={num_tokens}")


if __name__ == "__main__":
    pass

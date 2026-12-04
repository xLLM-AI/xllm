# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
import pytest
import torch
import triton
import triton.language as tl
from rope_inplace import rope_inplace_kernel

# triton 3.2.1 change the location of extract_slice and insert_slice, so we need to try both location for compatibility
try:
    from triton.language import extract_slice, insert_slice
except ImportError:
    from triton.language.extra.cann.extension import extract_slice, insert_slice

    tl.extract_slice = extract_slice
    tl.insert_slice = insert_slice


def triton_apply_rope_partial_inplace(x, sin, cos):
    rope_dim = sin.shape[-1]
    org_shape = x.shape
    if x.dim() == 2:
        bsz, hidden_size = x.shape
        head_num = 1
    elif x.dim() == 3:
        bsz, head_num, hidden_size = x.shape
        x = x.view(-1, hidden_size)
    else:
        raise NotImplementedError(f"Unsupported dimension: {x.dim()}")
    cores = bsz * head_num
    assert cores < 65535
    rope_inplace_kernel[(cores,)](x, sin, cos, head_num, x.stride(0), cos.stride(0), hidden_size, rope_dim)
    return x.view(org_shape)


def rope_ref(x, sin, cos, rope_dim):
    total_dim = x.shape[-1]
    orig_dtype = x.dtype
    pre = x[..., :-rope_dim] if rope_dim < total_dim else None
    x_rope = x[..., -rope_dim:]
    if sin.dim() == 2:
        sin = sin.unsqueeze(1)
        cos = cos.unsqueeze(1)
    sin = sin.to(torch.float32)
    cos = cos.to(torch.float32)

    x_even = x_rope[..., ::2]
    x_odd = x_rope[..., 1::2]

    x_rotate = torch.empty_like(x_rope)
    x_rotate[..., ::2] = -x_odd
    x_rotate[..., 1::2] = x_even

    out_rope = x_rope * cos + x_rotate * sin
    out_rope = out_rope.to(orig_dtype)

    if pre is not None:
        out = torch.cat([pre, out_rope], dim=-1)
    else:
        out = out_rope
    return out


@pytest.mark.parametrize("batch, head", [(1, 8), (4, 8), (8, 8), (1, 1), (4, 1), (8, 1)])
def test_rope_inplace(batch, head, hidden_size=512, rope_dim=64, itype=torch.bfloat16):
    assert rope_dim % 2 == 0
    assert hidden_size >= rope_dim
    x = torch.randn(batch, head, hidden_size, dtype=itype)
    sin = torch.randn(batch, rope_dim, dtype=itype)
    cos = torch.randn(batch, rope_dim, dtype=itype)
    out_ref = rope_ref(x, sin, cos, rope_dim)
    x_npu = x.npu()
    sin_npu = sin.npu()
    cos_npu = cos.npu()
    out_npu = triton_apply_rope_partial_inplace(x_npu, sin_npu, cos_npu)
    assert torch.allclose(out_ref, out_npu.cpu(), atol=5e-3, rtol=1e-2)
    print(
        f"test passed for rope_inplace, batch = {batch}, head = {head}, hidden_size = {hidden_size}, rope_dim = {rope_dim}"
    )


if __name__ == "__main__":
    pass

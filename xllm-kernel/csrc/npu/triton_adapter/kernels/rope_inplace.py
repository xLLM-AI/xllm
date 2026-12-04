# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

import triton
import triton.language as tl

try:
    from triton.language import extract_slice, insert_slice
except ImportError:
    from triton.language.extra.cann.extension import extract_slice, insert_slice

    tl.extract_slice = extract_slice
    tl.insert_slice = insert_slice


@triton.jit(do_not_specialize=["head_num"])
def rope_inplace_kernel(
    x_ptr,  # [bs, qhead, 512]
    sin_ptr,
    cos_ptr,
    head_num,  # head_num  q_rope and k_rope use different head_num, so it need to be virant
    x_stride,
    cos_stride,
    hidden_size: tl.constexpr,
    rope_dim: tl.constexpr,
):
    cur_b = tl.program_id(0)
    dim_start = hidden_size - rope_dim
    # load x
    offset_x = cur_b * x_stride + dim_start + tl.arange(0, rope_dim)
    x = tl.load(x_ptr + offset_x).to(tl.float32)
    # load sin cos
    offset_sin_cos = cur_b // head_num * cos_stride + tl.arange(0, rope_dim)
    sin = tl.load(sin_ptr + offset_sin_cos).to(tl.float32)
    cos = tl.load(cos_ptr + offset_sin_cos).to(tl.float32)

    even = tl.extract_slice(x, [0], [rope_dim // 2], [2])
    odd = tl.extract_slice(x, [1], [rope_dim // 2], [2])
    odd = -odd

    x_rotate = tl.zeros([rope_dim], dtype=tl.float32)
    x_rotate = tl.insert_slice(x_rotate, odd, [0], [rope_dim // 2], [2])
    x_rotate = tl.insert_slice(x_rotate, even, [1], [rope_dim // 2], [2])

    out = x * cos + x_rotate * sin
    tl.store(x_ptr + offset_x, out.to(tl.bfloat16))

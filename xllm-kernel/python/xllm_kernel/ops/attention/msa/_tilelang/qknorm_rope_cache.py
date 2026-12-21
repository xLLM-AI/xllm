# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MiniMax-M3 Gemma Q/K normalization, partial NeoX RoPE and paged KV/index writes on A3."""

from functools import lru_cache
from typing import TYPE_CHECKING

import tilelang
import torch
from tilelang import language as T
from torch import Tensor

from .gbsa_decode import _EXPERT
from .index_score_layout import page_matrix

if TYPE_CHECKING:
    from tilelang.jit import JITKernel
    from tvm.tir import PrimFunc


# This TileLang release emits a mixed task annotation even for V-only scopes.
# Set the CANN task type for this kernel at compile time, without process-wide hooks.
# threads=1 is essential: cid must be the direct vector block ID, never divided by 2.
@tilelang.jit(
    out_idx=[13, 14],
    target="ascendc",
    pass_configs=_EXPERT,
    compile_flags=[
        "-D__PLUGIN__KERNEL_TASK_TYPE_DEFAULT_DEFINED__",
        "-DKERNEL_TASK_TYPE_DEFAULT(mode)=ASCENDC_KERNEL_TASK_TYPE_DEFAULT_IMPL(KERNEL_TYPE_AIV_ONLY)",
    ],
)
def _kernel(
    h: int,
    stride: int,
    istride: int,
    pos_type: str,
    slot_type: str,
    weight_type: str,
    kp: int,
    vp: int,
    ip: int,
    cores: int,
    single: bool,
) -> "PrimFunc":
    n = T.symbolic("ntokens")
    trig_len = T.symbolic("trig_len")
    x_rows = T.symbolic("x_rows")
    i_rows = T.symbolic("i_rows")
    k_rows = T.symbolic("k_rows")
    v_rows = T.symbolic("v_rows")
    ik_rows = T.symbolic("ik_rows")
    s_len = T.symbolic("s_len")
    si_len = T.symbolic("si_len")
    bf, fp = "bfloat16", "float32"
    rows = h + 3
    size = rows * 128
    workers = cores
    # The AscendC fragments below use the name of the generated dynamic loop.
    # A constant one-iteration loop is folded away for the short specialization.
    rotary_base = "0" if single else f"(it % 4) * {size}"
    # The Ascend backend flattens T.tile.mul slices. Use Expert repeat strides
    # (32-byte blocks) to read a 32-float half per row and reuse the same trig.
    # scratch is dead after RMS scaling and fits exactly four [rows,32] products.
    half = rows * 32
    # Keep the nonrotary 64 BF16 values in x unchanged after Gemma rounding.
    widen_rotary = f"""AscendC::Cast<float, bfloat16_t>(norm[0], x[{rotary_base}], AscendC::RoundMode::CAST_NONE,
         64, {rows}, AscendC::UnaryRepeatParams(1, 1, 16, 8));"""
    narrow_rotary = f"""AscendC::Cast<bfloat16_t, float>(x[{rotary_base}], norm[0], AscendC::RoundMode::CAST_RINT,
         64, {rows}, AscendC::UnaryRepeatParams(1, 1, 8, 16));"""
    # One 32-byte gain per head, reused by the SIMD lanes for each 64-wide half.
    rounded = ((rows + 7) // 8) * 8
    expand_gain = f"AscendC::Brcb<float>(scratch[0], rms[0], {rounded // 8}, AscendC::BrcbRepeatParams(1, 8));"
    multiply_gain = f"""
AscendC::Mul<float>(norm[0], norm[0], scratch[0], 64, {rows}, AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
AscendC::Mul<float>(norm[64], norm[64], scratch[0], 64, {rows}, AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
"""
    apply_weights = f"""
AscendC::Mul<float>(norm[0], norm[0], gains[0], 64, {h}, AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
AscendC::Mul<float>(norm[64], norm[64], gains[64], 64, {h}, AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
AscendC::Mul(norm[{h * 128}], norm[{h * 128}], gains[128], 384);
"""
    products = f"""
AscendC::Mul<float>(scratch[0], norm[0], cs[0], 32, {rows}, AscendC::BinaryRepeatParams(1, 1, 1, 4, 16, 0));
AscendC::Mul<float>(scratch[{half}], norm[32], cs[32], 32, {rows}, AscendC::BinaryRepeatParams(1, 1, 1, 4, 16, 0));
AscendC::Mul<float>(scratch[{half * 2}], norm[32], cs[0], 32, {rows}, AscendC::BinaryRepeatParams(1, 1, 1, 4, 16, 0));
AscendC::Mul<float>(scratch[{half * 3}], norm[0], cs[32], 32, {rows}, AscendC::BinaryRepeatParams(1, 1, 1, 4, 16, 0));
"""
    rotate = f"""
AscendC::Sub<float>(norm[0], scratch[0], scratch[{half}], 32, {rows}, AscendC::BinaryRepeatParams(1, 1, 1, 16, 4, 4));
AscendC::Add<float>(norm[32], scratch[{half * 2}], scratch[{half * 3}], 32, {rows}, AscendC::BinaryRepeatParams(1, 1, 1, 16, 4, 4));
"""

    @T.prim_func
    def main(
        X: T.Tensor((x_rows, 128), bf),
        IX: T.Tensor((i_rows, 128), bf),
        Table: T.Tensor((trig_len, 64), bf),
        Pos: T.Tensor((n,), pos_type),
        Wq: T.Tensor((128,), weight_type),
        Wk: T.Tensor((128,), weight_type),
        Wiq: T.Tensor((128,), weight_type),
        Wik: T.Tensor((128,), weight_type),
        K: T.Tensor((k_rows, 128), bf),
        V: T.Tensor((v_rows, 128), bf),
        IK: T.Tensor((ik_rows, 128), bf),
        Slots: T.Tensor((s_len,), slot_type),
        ISlots: T.Tensor((si_len,), slot_type),
        Q: T.Tensor((n, h, 128), bf),
        IQ: T.Tensor((n, 128), bf),
        actual: T.int32,
        eps: T.float32,
    ) -> None:
        # Up to 48 tokens need a single wave. Preserve the 48-lane stride for long inputs.
        with T.Kernel(n if single else T.min(n, cores), threads=1, is_npu=True) as cid:  # noqa: SIM117
            with T.Scope("V"):
                # Address ranges are in bytes. Keep the raw V payload out of FP32 math.
                weights = T.alloc_ub((4, 128), weight_type)
                gains = T.alloc_ub((4, 128), fp)
                scale = T.alloc_ub((rows, 128), fp)
                rotary_products = T.alloc_ub((rows, 128), bf)
                x = T.alloc_ub((rows * 4, 128), bf)
                val = T.alloc_ub((4, 128), bf)
                raw_cs = T.alloc_ub((4, 64), bf)
                cs = T.alloc_ub((64,), fp)
                norm = T.alloc_ub((rows, 128), fp)
                scratch = T.alloc_ub((rows, 128), fp)
                rms = T.alloc_ub((rounded, 1), fp)
                ones = T.alloc_ub((rounded, 1), fp)
                T.annotate_address(
                    {
                        weights: 0,
                        gains: 2048,
                        scale: 4096,
                        rotary_products: 14336,
                        x: 41472,
                        val: 62464,
                        raw_cs: 63488,
                        cs: 19840,
                        norm: 20480,
                        scratch: 30720,
                        rms: 40960,
                        ones: 41216,
                    }
                )
                lane = cid
                if lane < n:
                    T.copy(Wq, weights[0, :])
                    T.copy(Wk, weights[1, :])
                    T.copy(Wiq, weights[2, :])
                    T.copy(Wik, weights[3, :])
                    T.set_flag("MTE2", "V", 0)
                    for it in T.serial(1 if single else T.ceildiv(n - lane, workers)):
                        t = lane + it * workers
                        bank = it % 4
                        off = bank * rows
                        if it >= 4:
                            T.wait_flag("MTE3", "MTE2", bank)
                        T.copy(X[t * stride : t * stride + h + 1, :], x[off : off + h + 1, :])
                        T.copy(X[t * stride + h + 1, :], val[bank, :])
                        T.copy(IX[t * istride : t * istride + 2, :], x[off + h + 1 : off + rows, :])
                        p = T.cast(Pos[t], "int32")
                        T.copy(Table[p, :], raw_cs[bank, :])
                        T.set_flag("MTE2", "V", bank + 1)
                        if it == 0:
                            T.wait_flag("MTE2", "V", 0)
                            if weight_type == "bfloat16":
                                T.tile.cast(gains, weights, "CAST_NONE", 512)
                                T.pipe_barrier("V")
                                T.tile.add(gains, gains, 1.0)
                            else:
                                T.tile.add(gains, weights, 1.0)
                            T.tile.fill(ones, 1.0)
                            T.tile.fill(rms, 0.0)
                            T.pipe_barrier("V")
                            if not single:
                                T.tile.broadcast(scale[0:h, :], gains[0:1, :], axis=0)
                                T.copy(gains[1:4, :], scale[h:rows, :])
                                T.pipe_barrier("V")
                        T.wait_flag("MTE2", "V", bank + 1)
                        T.tile.cast(norm, x[off : off + rows, :], "CAST_NONE", size)
                        T.tile.cast(cs, raw_cs[bank, :], "CAST_NONE", 64)
                        T.pipe_barrier("V")
                        T.tile.mul(scratch, norm, norm)
                        T.pipe_barrier("V")
                        T.reduce_sum(scratch, rms[0:rows, :], dim=-1)
                        T.pipe_barrier("V")
                        T.tile.mul(rms, rms, 0.0078125)
                        T.pipe_barrier("V")
                        T.tile.add(rms, rms, eps)
                        T.pipe_barrier("V")
                        # Use full-precision square root before division on A3.
                        T.tile.sqrt(rms, rms)
                        T.pipe_barrier("V")
                        T.tile.div(rms, ones, rms)
                        T.pipe_barrier("V")
                        T._src_code(expand_gain, rms.access_ptr("r"), scratch.access_ptr("w"))
                        T.pipe_barrier("V")
                        T._src_code(multiply_gain, norm.access_ptr("rw"), scratch.access_ptr("r"))
                        T.pipe_barrier("V")
                        if single:
                            T._src_code(apply_weights, norm.access_ptr("rw"), gains.access_ptr("r"))
                        else:
                            T.tile.mul(norm, norm, scale)
                        T.pipe_barrier("V")
                        # Preserve the BF16 boundary between Gemma RMSNorm and RoPE.
                        T.tile.cast(x[off : off + rows, :], norm, "CAST_RINT", size)
                        T.pipe_barrier("V")
                        T._src_code(widen_rotary, x.access_ptr("r"), norm.access_ptr("w"))
                        T.pipe_barrier("V")
                        T._src_code(products, norm.access_ptr("r"), cs.access_ptr("r"), scratch.access_ptr("w"))
                        T.pipe_barrier("V")
                        # partial_rotary_embedding rounds each BF16 product before the sum.
                        T.tile.cast(rotary_products, scratch, "CAST_RINT", size)
                        T.pipe_barrier("V")
                        T.tile.cast(scratch, rotary_products, "CAST_NONE", size)
                        T.pipe_barrier("V")
                        T._src_code(rotate, scratch.access_ptr("r"), norm.access_ptr("w"))
                        T.pipe_barrier("V")
                        T._src_code(narrow_rotary, norm.access_ptr("r"), x.access_ptr("rw"))
                        T.set_flag("V", "MTE3", bank)
                        T.wait_flag("V", "MTE3", bank)
                        T.copy(x[off : off + h, :], Q[t, :, :])
                        T.copy(x[off + h + 1, :], IQ[t, :])
                        if t < actual:
                            # Mask in the original width so e.g. int64 -2**32 cannot wrap to slot 0.
                            raw = Slots[t]
                            iraw = ISlots[t]
                            if raw >= 0:
                                s = T.cast(raw, "int32")
                                kr = (s // 128) * kp + s % 128
                                vr = (s // 128) * vp + s % 128
                                T.copy(x[off + h, :], K[kr, :])
                                T.copy(val[bank, :], V[vr, :])
                            if iraw >= 0:
                                si = T.cast(iraw, "int32")
                                ir = (si // 128) * ip + si % 128
                                T.copy(x[off + h + 2, :], IK[ir, :])
                        # Only token t+4*workers reuses this bank. Signal exactly once per reuse.
                        if not single:
                            if t + 4 * workers < n:
                                T.set_flag("MTE3", "MTE2", bank)

    return main


@lru_cache(maxsize=96)
def compile_qknorm_rope_cache(
    num_q_heads: int,
    qkv_stride: int,
    index_stride: int,
    position_dtype: torch.dtype,
    slot_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    k_pitch: int,
    v_pitch: int,
    index_pitch: int,
    single: bool,
) -> "JITKernel":
    # Live token counts, page counts and RoPE table lengths are symbolic.
    if num_q_heads not in (4, 8, 16):
        raise ValueError("MiniMax-M3 requires four, eight or sixteen local query heads")
    if position_dtype not in (torch.int32, torch.int64) or slot_dtype not in (torch.int32, torch.int64):
        raise TypeError("MiniMax-M3 requires int32 or int64 positions and slots")
    if weight_dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("MiniMax-M3 requires FP32 or BF16 norm weights")
    return _kernel(
        num_q_heads,
        qkv_stride,
        index_stride,
        str(position_dtype).removeprefix("torch."),
        str(slot_dtype).removeprefix("torch."),
        str(weight_dtype).removeprefix("torch."),
        k_pitch,
        v_pitch,
        index_pitch,
        48,
        single,
    )


def projection_matrix(x: Tensor, width: int) -> tuple[Tensor, int]:
    if x.ndim != 2 or x.shape[1] != width * 128 or x.stride(1) != 1:
        raise ValueError("projection must have consecutive complete heads")
    pitch, rem = divmod(x.stride(0), 128)
    if rem or pitch < width:
        raise ValueError("projection row stride must span whole heads")
    # The last row has no right-hand padding in the physical view.
    return x.as_strided(((len(x) - 1) * pitch + width, 128), (128, 1)), pitch


def cache_matrix(cache: Tensor) -> tuple[Tensor, int]:
    if cache.ndim == 3:
        cache = cache.unsqueeze(2)
    if cache.ndim != 4 or cache.shape[1:] != (128, 1, 128) or not cache.size(0):
        raise ValueError("MiniMax-M3 requires nonempty [P,128,1,128] or [P,128,128] caches")
    return page_matrix(cache)

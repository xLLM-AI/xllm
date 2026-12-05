# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Pack matmul weights into the NPU fractal-NZ format without TransData."""

import ctypes

import torch

_FRACTAL_NZ = 29
_MEMCPY_DEVICE_TO_DEVICE = 3
# Columns per fractal block: 32 bytes of each dtype.
_COLUMN_BLOCK = {torch.int8: 32, torch.float16: 16, torch.bfloat16: 16}
_acl: ctypes.CDLL | None = None


def _copy_bytes(dst: torch.Tensor, src: torch.Tensor) -> None:
    global _acl
    if _acl is None:
        _acl = ctypes.CDLL("libascendcl.so")
        _acl.aclrtMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        _acl.aclrtMemcpyAsync.restype = ctypes.c_int32
    nbytes = src.numel() * src.element_size()
    stream = ctypes.c_void_p(int(torch.npu.current_stream(src.device).npu_stream))
    ret = _acl.aclrtMemcpyAsync(dst.data_ptr(), nbytes, src.data_ptr(), nbytes, _MEMCPY_DEVICE_TO_DEVICE, stream)
    if ret != 0:
        raise RuntimeError(f"aclrtMemcpyAsync failed with {ret}")


def pack_fractal_nz(weight: torch.Tensor) -> torch.Tensor:
    """Return ``weight`` in fractal-NZ with the bytes ``torch_npu.npu_format_cast`` produces.

    ``npu_format_cast`` runs TransData through aclops. The first aclops call
    imports TBE, which resolves ``tvm`` to the copy TileLang has already loaded
    and fails, so a process serving TileLang kernels cannot cast that way.
    """
    import torch_npu

    if torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"enable":
        # npu_format_cast keeps the base format in this case.
        return weight
    *batch, rows, cols = weight.shape
    col_block = _COLUMN_BLOCK[weight.dtype]
    row_pad, col_pad = -rows % 16, -cols % col_block
    if row_pad or col_pad:
        weight = torch.nn.functional.pad(weight, (0, col_pad, 0, row_pad))
    rank = len(batch)
    blocks = weight.reshape(*batch, (rows + row_pad) // 16, 16, (cols + col_pad) // col_block, col_block)
    packed = blocks.permute(*range(rank), rank + 2, rank, rank + 1, rank + 3).contiguous()
    output = torch_npu.empty_with_format(
        (*batch, rows, cols), dtype=weight.dtype, device=weight.device, acl_format=_FRACTAL_NZ
    )
    # The copy runs on the stream `packed` was allocated on, so freeing it here is ordered after the copy.
    _copy_bytes(output, packed)
    return output


__all__ = ["pack_fractal_nz"]

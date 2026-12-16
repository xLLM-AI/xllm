# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
import ctypes
from collections.abc import Callable
from functools import lru_cache
from importlib.resources import files

import torch


@lru_cache(maxsize=1)
def _launcher() -> Callable[..., None]:
    library = files("xllm_kernel") / "ascendc_opp/xllm_kernel/lib/libsitu_quant.so"
    launch = ctypes.CDLL(str(library)).launch
    launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 3 + [ctypes.c_float] * 2
    launch.restype = None
    return launch


def situ_quant(x: torch.Tensor, beta: float, linear_beta: float | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Consume packed [gate, up] BF16 activations from expert grouped matmul."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.device.type != "npu" or x.stride(1) != 1:
        raise ValueError("SiTU quantization requires channel-contiguous BF16 NPU rows")
    token_count, packed = x.shape
    if (
        packed % 128
        or token_count * x.stride(0) >= 2**32
        or not 0 < packed <= 8192
        or beta <= 0
        or (linear_beta is not None and linear_beta <= 0)
    ):
        raise ValueError("Invalid SiTU activation width or clipping parameters")
    intermediate_size = packed // 2
    output = x.new_empty((token_count, intermediate_size), dtype=torch.int8)
    scales = x.new_empty((token_count,), dtype=torch.float32)
    if token_count:
        with torch.npu.device(x.device):
            _launcher()(
                torch.npu.current_stream().npu_stream,
                x.data_ptr(),
                output.data_ptr(),
                scales.data_ptr(),
                token_count,
                intermediate_size,
                x.stride(0),
                beta,
                linear_beta or 0.0,
            )
    return output, scales

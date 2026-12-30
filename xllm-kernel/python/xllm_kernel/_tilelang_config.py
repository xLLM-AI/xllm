# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Shared pass settings and build-time device geometry for Ascend TileLang."""

DEFAULT_ASCEND_PASS_CONFIGS = {
    # Use raw pass-config strings to avoid hard dependency on
    # tilelang.PassConfigKey export timing/version.
    "tl.ascend_auto_sync": True,
    "tl.ascend_memory_planning": True,
    "tl.ascend_auto_cross_core_sync": True,
    "tl.ascend_auto_cv_combine": True,
}

ASCEND_VEC_CORE_NUM_PROPERTY_KEYS = (
    "vector_core_num",
    "aiv_core_num",
    "vec_core_num",
)

SUPPORTED_PACKED_DECODE_WIDTHS = (4, 5, 6)


def detect_vec_core_num(default_vec_core_num: int = 48) -> int:
    try:
        import torch

        if hasattr(torch, "npu") and torch.npu.is_available():
            props = torch.npu.get_device_properties(torch.npu.current_device())
            for key in ASCEND_VEC_CORE_NUM_PROPERTY_KEYS:
                value = getattr(props, key, None)
                if isinstance(value, int) and value > 0:
                    return value
    except (ImportError, RuntimeError):
        return default_vec_core_num

    return default_vec_core_num

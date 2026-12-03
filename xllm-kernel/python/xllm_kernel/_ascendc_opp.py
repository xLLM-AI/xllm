# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Register the package vendor before preparing an AscendC binding."""

import os
from pathlib import Path

from xllm_kernel import _npu_binding  # noqa: F401

_opp = Path(__file__).resolve().parent / "ascendc_opp"
_vendors = [str(_opp / "xllm_kernel")]
_aicpu_vendor = _opp / "xllm_kernel_math"
if _aicpu_vendor.is_dir():
    _vendors.append(str(_aicpu_vendor))
_previous_vendors = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(dict.fromkeys([*_vendors, *filter(None, _previous_vendors)]))

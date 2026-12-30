# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Attention operator families."""

import os
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType


def configure_mindiesd_ops() -> None:
    """Register MindIE-SD vendor paths before the NPU runtime initializes."""
    mindiesd_import = find_spec("mindiesd")
    if mindiesd_import is None or mindiesd_import.origin is None:
        raise ModuleNotFoundError("The selected DiT attention implementation requires mindiesd")

    vendors = Path(mindiesd_import.origin).resolve().parent / "ops" / "vendors"
    paths = [str(vendors / name) for name in ("customize_transformer", "aie_ascendc", "customize")]
    paths.extend(filter(None, os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)))
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(dict.fromkeys(paths))


def _load_mindiesd() -> ModuleType:
    """Import MindIE-SD without changing the worker's tensor layout policy."""
    import torch_npu

    # MindIE-SD's MoE import enables internal formats process-wide. That
    # redirects unrelated VAE convolutions to the legacy ACL compiler.
    enabled = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        return import_module("mindiesd")
    finally:
        torch_npu.npu.config.allow_internal_format = enabled

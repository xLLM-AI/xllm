# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Attention operator families."""

import os
from importlib.util import find_spec
from pathlib import Path


def configure_mindiesd_ops(*, required: bool) -> None:
    """Register MindIE-SD vendor paths before the NPU runtime initializes."""
    mindiesd_import = find_spec("mindiesd")
    if mindiesd_import is None or mindiesd_import.origin is None:
        if required:
            raise ModuleNotFoundError("The selected DiT attention implementation requires mindiesd")
        return

    vendors = Path(mindiesd_import.origin).resolve().parent / "ops" / "vendors"
    paths = [str(vendors / name) for name in ("customize_transformer", "aie_ascendc", "customize")]
    paths.extend(filter(None, os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)))
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(dict.fromkeys(paths))

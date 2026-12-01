# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Build the operator package's TileLang descriptors outside the serving runtime."""

import importlib
import json
import pkgutil
import sys
from pathlib import Path

import aot
from compiler.tilelang.common.toolchain import prepare_tilelang_import
from compiler.tilelang.targets.ascend.build import build_kernel_family
from compiler.tilelang.targets.ascend.kernel_registry import kernel_family_from_module

if __name__ == "__main__":
    output, device = sys.argv[1:]
    prepare_tilelang_import()
    manifests = []
    for descriptor in pkgutil.iter_modules(aot.__path__):
        family = kernel_family_from_module(importlib.import_module(f"aot.{descriptor.name}"))
        manifests.append(str(build_kernel_family(family, output, device=device).manifest_path))
    (Path(output) / "manifests.json").write_text(json.dumps(manifests))

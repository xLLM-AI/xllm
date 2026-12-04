# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Make the native adapter DSL available to its independent Python tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "xllm-kernel/csrc/npu/triton_adapter/kernels"))

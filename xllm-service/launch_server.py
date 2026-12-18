# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

import os
import sys
from pathlib import Path


def main() -> None:
    binary = Path(__file__).parent / "bin" / "xllm_master_serving"
    os.execv(binary, [str(binary), *sys.argv[1:]])

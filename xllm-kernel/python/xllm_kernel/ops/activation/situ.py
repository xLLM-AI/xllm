# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
from importlib.resources import files

import torch

torch.ops.load_library(str(files("xllm_kernel") / "ascendc_opp/xllm_kernel/lib/libsitu_quant.so"))
situ_quant = torch.ops.xllm_kernel.situ_quant

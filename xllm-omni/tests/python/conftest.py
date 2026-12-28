# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Initialize the real native operators and Python kernels before collection."""

import os
from collections.abc import Iterator
from importlib.util import find_spec

import pytest
import torch
import torch.distributed as dist

from xllm import xllm_export  # noqa: F401
from xllm.python import initialize_runtime
from xllm.python.platform import current_platform
from xllm_omni.python.dit import configure_mindiesd_ops

if current_platform.is_npu() and torch.npu.is_available():
    # Wan tests need the MindIE-SD tiling functions registered before CANN starts.
    if os.environ.get("XLLM_TEST_NPU") == "1" and find_spec("mindiesd") is not None:
        configure_mindiesd_ops()
    # Initialize CANN before kernel registration loads TileLang's TVM.
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.npu.init()

initialize_runtime()


@pytest.fixture(scope="session")
def distributed_world() -> Iterator[None]:
    if os.environ.get("XLLM_TEST_NPU") != "1" or os.environ.get("WORLD_SIZE") not in {"4", "8"}:
        pytest.skip("requires torchrun with four or eight idle NPUs")
    # Reinitializing HCCL between test modules can leave ranks waiting for
    # the previous rendezvous. Use one world per torchrun session.
    dist.init_process_group("hccl")
    yield
    dist.destroy_process_group()

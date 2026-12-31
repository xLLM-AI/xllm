# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Prepare the migrated NPU operators directly from the kernel package."""

import gc
import os
from collections.abc import Iterator
from datetime import timedelta
from importlib.util import find_spec

import pytest

torch_npu = pytest.importorskip("torch_npu", reason="NPU integration tests require torch_npu")

import torch
import torch.distributed as dist

# Register the packaged Ascend-C vendor before CANN initializes.
from xllm_kernel import (
    _ascendc_opp,  # noqa: F401
    initialize,
)
from xllm_kernel.ops.attention import configure_mindiesd_ops
from xllm_kernel.ops.moe import has_fused_moe_gmm1

if find_spec("mindiesd") is not None:
    configure_mindiesd_ops()


@pytest.fixture(scope="module", autouse=True)
def _release_module_graphs() -> Iterator[None]:
    yield
    # A live NPUGraph retains the generator's capture tensors. Release cycles
    # before the next module captures outside the previous inference mode.
    gc.collect()


@pytest.fixture(scope="session")
def hccl_group() -> Iterator[dist.ProcessGroup]:
    # HCCL can block reconnecting the same ranks after a module-level teardown.
    device = torch.device("npu", torch.npu.current_device())
    dist.init_process_group("hccl", device_id=device, timeout=timedelta(seconds=90))
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


@pytest.fixture
def require_fused_moe_gmm1() -> None:
    if not has_fused_moe_gmm1():
        pytest.skip("Routing V3 and fused GMM1 are unavailable")


@pytest.fixture(scope="session", autouse=True)
def _prepare_kernels() -> None:
    if "LOCAL_RANK" in os.environ:
        torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
    # Initialize CANN before kernel registration loads TileLang's TVM.
    torch_npu.npu.init()
    initialize(device="npu")

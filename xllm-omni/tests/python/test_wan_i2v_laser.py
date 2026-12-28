# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Check Wan LASER startup bindings without allocating model weights or using a device."""

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from xllm_kernel.ops.attention import laser

from xllm_omni.python.dit.models.transformers import wan_i2v as wan
from xllm_omni.python.dit.parallel import SequenceParallel, TensorParallel


@pytest.mark.parametrize("version", ["3.3.1", "3.3.4", "3.3.5"])
def test_wan_laser_sdk_dispatch(version: str) -> None:
    device = torch.device("cpu")
    with (
        patch.object(laser.OPERATION, "prepared") as kernel,
        patch.object(torch, "npu", create=True) as npu,
        patch.object(torch.ops, "mindiesd", SimpleNamespace(la=object())),
        patch.object(laser, "distributions") as distributions,
    ):
        kernel.spec.name = "npu.mindiesd.laser_attention"
        npu.get_device_name.return_value = "Ascend910B2"
        sdk = SimpleNamespace(version=version)
        distributions.side_effect = [iter([sdk]), iter([object()])]
        assert laser.supports_wan_laser_packing(device) == (version == "3.3.4")
        distributions.side_effect = [iter([sdk]), iter(())]
        assert laser.wan_laser_attention(device) is kernel.function


def test_wan_laser_missing_base_operator() -> None:
    with (
        patch.object(laser.OPERATION, "prepared") as kernel,
        patch.object(torch, "npu", create=True) as npu,
        patch.object(torch.ops, "mindiesd", object()),
    ):
        kernel.spec.name = "npu.mindiesd.laser_attention"
        npu.get_device_name.return_value = "Ascend910B2"
        with pytest.raises(RuntimeError, match=r"torch\.ops\.mindiesd\.la"):
            laser.wan_laser_attention(torch.device("cpu"))
        npu.get_device_name.return_value = "Ascend910B3"
        assert laser.wan_laser_attention(torch.device("cpu")) is kernel.function


def test_wan_laser_preserves_other_backend() -> None:
    with (
        patch.object(laser.OPERATION, "prepared") as kernel,
        patch.object(laser, "distributions", side_effect=AssertionError),
    ):
        kernel.spec.name = "other.laser_attention"
        assert laser.wan_laser_attention(torch.device("cpu")) is kernel.function


@pytest.mark.parametrize(
    ("tp", "sp", "use_clip", "enabled", "quantization", "packed"),
    [
        (1, 4, True, True, None, True),
        (1, 8, True, True, None, True),
        (1, 8, False, True, None, False),
        (1, 2, True, True, None, False),
        (2, 4, True, True, None, False),
        (1, 8, True, True, "online", False),
        (1, 8, True, True, "serialized", False),
        (1, 8, True, False, None, False),
    ],
)
def test_wan_laser_loader(
    tp: int, sp: int, use_clip: bool, enabled: bool, quantization: str | None, packed: bool
) -> None:
    config = dict(
        in_channels=36,
        out_channels=16,
        image_dim=1280 if use_clip else None,
        added_kv_proj_dim=5120 if use_clip else None,
        num_attention_heads=40,
        attention_head_dim=128,
        num_layers=40,
        text_dim=4096,
        ffn_dim=13824,
        patch_size=(1, 2, 2),
    )
    serialized = frozenset({"blocks.0.attn1.to_q.weight"}) if quantization == "serialized" else frozenset()
    prepared = defaultdict(Mock)
    with (
        patch.object(wan.WanI2VTransformer, "load_config", return_value=config),
        patch.object(wan, "load_component_weights"),
        patch.object(wan._load_kernel_package(), "initialize", return_value=prepared) as initialize,
        patch.object(laser, "wan_laser_attention") as bind,
    ):
        model = wan.load_transformer(
            "wan",
            [],
            torch.device("cpu"),
            TensorParallel(0, tp, torch.clone, torch.clone),
            SequenceParallel(0, sp, torch.clone, lambda tensor, scatter: tensor),
            use_clip=use_clip,
            laser_attention_enabled=enabled,
            w8a8_enabled=quantization == "online",
            serialized_w8a8_tensors=serialized,
        )
    assert ("laser_attention" in initialize.call_args.kwargs["operations"]) == enabled
    assert bind.call_count == int(packed)
    expected = prepared["laser_attention"].function if enabled else None
    if packed:
        expected = bind.return_value
    assert all(block.attn1.processor._laser is expected for block in model.blocks)

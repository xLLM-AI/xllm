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

import subprocess
import sys
from importlib.util import find_spec
from unittest.mock import Mock

import pytest

from xllm.python import registry


def test_unsupported_model_fails_before_import(monkeypatch: pytest.MonkeyPatch) -> None:
    import_model = Mock()
    monkeypatch.setattr(registry.current_platform, "device_type", lambda: "cuda")
    monkeypatch.setattr(registry, "import_module", import_model)

    with pytest.raises(NotImplementedError, match="qwen3_vl.*cuda"):
        registry.get_model_class("qwen3_vl")

    import_model.assert_not_called()


def test_glm_mtp_checkpoint_names_are_registered() -> None:
    expected = ("xllm.python.models.glm5_2_mtp", "Glm52MtpForCausalLM")

    assert registry._REGISTRY["GlmMoeDsaMtpForCausalLM"] == expected
    assert registry._REGISTRY["glm_moe_dsa_mtp"] == expected


def test_glm5_next_text_and_vl_registry_entries_are_distinct(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry.current_platform, "device_type", lambda: "npu")

    text_cls = registry.get_model_class("glm5_next")
    assert registry.get_model_class("glm5_next_text") is text_cls
    vl_cls = registry.get_model_class("glm5_next_vl")

    assert text_cls.__name__ == "Glm5NextForCausalLM"
    assert vl_cls.__name__ == "Glm5NextVLModel"


@pytest.mark.skipif(
    not registry.current_platform.is_npu() or find_spec("tilelang") is None, reason="requires NPU and TileLang"
)
def test_runtime_registration_leaves_cann_available_for_nz_weights() -> None:
    # Start a fresh worker because both compilers keep a process-wide TVM registry.
    script = """
import sys
import torch
import torch_npu
from xllm import xllm_export
from xllm.python import initialize_runtime
from xllm_kernel.ops.attention.dsa import has_sfa_dcp_remap_out
from xllm_kernel.ops.attention.dsv41 import ASCENDC_OPERATIONS

initialize_runtime()
assert has_sfa_dcp_remap_out()
if torch.npu.get_device_name().startswith("Ascend910_93"):
    for operation in ASCENDC_OPERATIONS:
        assert operation.get_prepared().function is getattr(torch.ops.xllm_kernel, operation.contract.operation).default
assert "tilelang" not in sys.modules
weight = torch.arange(32 * 64, dtype=torch.int32).to(torch.int8).reshape(1, 32, 64)
packed = torch_npu.npu_format_cast(weight.npu(), 29)
torch.testing.assert_close(packed.cpu(), weight)
"""
    subprocess.run([sys.executable, "-c", script], check=True)

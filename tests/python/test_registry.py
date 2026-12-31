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
import torch

from xllm.python import registry


@pytest.mark.parametrize("name", ["qwen3_vl", "qwen3_5", "Qwen3_5MoeForConditionalGeneration"])
def test_unsupported_model_fails_before_import(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    import_model = Mock()
    monkeypatch.setattr(registry.current_platform, "device_type", lambda: "cuda")
    monkeypatch.setattr(registry, "import_module", import_model)

    with pytest.raises(NotImplementedError, match=f"{name}.*cuda"):
        registry.get_model_class(name)

    import_model.assert_not_called()


def test_glm_mtp_checkpoint_names_are_registered() -> None:
    expected = registry._ModelPath("xllm.python.models.glm5_2_mtp", "Glm52MtpForCausalLM", "glm5_2_mtp")

    assert registry._REGISTRY["GlmMoeDsaMtpForCausalLM"] == expected
    assert registry._REGISTRY["glm_moe_dsa_mtp"] == expected


def test_glm5_next_text_and_vl_share_one_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry.current_platform, "device_type", lambda: "npu")

    text_cls = registry.get_model_class("glm5_next")
    assert registry.get_model_class("glm5_next_text") is text_cls
    assert registry.get_model_class("glm5_next_vl") is text_cls
    assert registry.get_model_class("glm5_3_flash") is text_cls
    assert text_cls.__name__ == "Glm5NextForCausalLM"


@pytest.mark.skipif(
    not registry.current_platform.is_npu()
    or not torch.npu.is_available()
    or not torch.npu.get_device_name().startswith("Ascend910_93")
    or find_spec("cann_ops_transformer") is None,
    reason="requires the CANN operator package on Ascend A3",
)
def test_runtime_initializes_without_optional_v41_cann_operators() -> None:
    # Runtime bindings are process-wide. Probe the missing operators in a fresh worker.
    script = """
import cann_ops_transformer
import torch
from xllm import xllm_export
from xllm.python import initialize_runtime
from xllm_kernel.ops.attention.mla import has_prepared_sparse_flash_mla

torch.npu.init()
cann_ops_transformer.sparse_flash_mla = None
cann_ops_transformer.npu_mega_moe = None
initialize_runtime()
from xllm.python.attention.sfa_dcp_backend import SfaDcpAttentionBackend

assert not has_prepared_sparse_flash_mla()
"""
    subprocess.run([sys.executable, "-c", script], check=True)

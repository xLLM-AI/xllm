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

"""Python DiT components and pipelines called by the native worker."""

from pathlib import Path
from typing import NamedTuple

# The wheel installs entrypoints beside the DiT modules. In a checkout the
# Python and C++ launchers share xllm-omni/entrypoints instead.
_source_root = Path(__file__).resolve().parents[2]
if _source_root.name == "xllm-omni":
    __path__.append(str(_source_root))


class ComponentLoad(NamedTuple):
    name: str
    required: bool = True
    load_weights: bool = True


def configure_mindiesd_ops() -> None:
    """Register MindIE-SD paths before NPU startup for Laser and RainFusion."""
    from xllm.python import _load_kernel_package

    _load_kernel_package()
    from xllm_kernel.ops import attention

    attention.configure_mindiesd_ops()

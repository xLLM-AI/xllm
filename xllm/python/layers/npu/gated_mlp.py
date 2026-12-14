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

"""NPU-owned gated MLP: NZ weight packing for the dense projections."""

from __future__ import annotations

from xllm.python.kernels_npu.weight_layout import prepare_bf16_weight_nz
from xllm.python.layers.gated_mlp import GatedMLP


class NpuGatedMLP(GatedMLP):
    """Gated MLP that owns its NPU NZ weight preparation.

    The target-model load path gates on NPU device and BF16 dtype before
    calling :meth:`prepare_weights_nz`; the packing itself is unconditional.
    """

    def prepare_weights_nz(self, *, pack_down: bool = True) -> None:
        """Pack both dense projections in their existing logical layouts."""
        self.gate_up_proj.weight.data = prepare_bf16_weight_nz(self.gate_up_proj.weight.data)
        if pack_down:
            self.down_proj.weight.data = prepare_bf16_weight_nz(self.down_proj.weight.data)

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

import torch

from xllm.python.layers.parallel_linear import ParallelLinear


class W8A8ParallelLinear(ParallelLinear):
    """Ascend linear with per-channel weights and dynamic per-token activations."""

    weight_scale: torch.Tensor

    def prepare_weight(self, weight: torch.Tensor) -> torch.Tensor:
        from xllm.python.kernels_npu.linear import prepare_quant_weight
        from xllm.python.kernels_npu.quantization import dynamic_quant

        quantized, scale = dynamic_quant(weight)
        packed_weight = prepare_quant_weight(quantized)
        self.register_buffer("weight_scale", scale, persistent=False)
        return packed_weight

    def _project_local(self, hidden_states: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        from xllm.python.kernels_npu.quantization import dynamic_quant, quant_matmul

        shape = hidden_states.shape
        quantized, scale = dynamic_quant(hidden_states.reshape(-1, shape[-1]).contiguous())
        result = quant_matmul(
            quantized,
            self.weight,
            transpose2=False,
            scale=self.weight_scale,
            offset=None,
            pertoken_scale=scale,
            bias=None,
            output_dtype=hidden_states.dtype,
        ).reshape(*shape[:-1], -1)
        return result if bias is None else result + bias

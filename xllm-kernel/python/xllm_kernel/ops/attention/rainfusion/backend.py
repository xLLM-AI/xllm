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

"""Python TileLang MiniMax-H3 Ref2VA RainFusion interface for the DiT path.

The frozen TileLang DSL kernels own geometry, capacity checks and the two-launch
selector/attention hot path. This module only adapts Ulysses-local Q/K/V to the
packed TND storage extent, holds the per-request workspace and returns the
original sequence view. The model owns the step/layer policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from xllm_kernel.ops.attention.rainfusion import RAINFUSION_ATTENTION_OPERATION, RAINFUSION_SELECTOR_OPERATION, plan

if TYPE_CHECKING:
    from xllm_kernel.ops.attention.rainfusion.tilelang import RainfusionKernels, RainfusionWorkspace
    from xllm_kernel.registry import PreparedKernel

_HEADS = plan.HEADS
_HEAD_DIM = plan.HEAD_DIM
_ROW_WIDTH = plan.ROW_WIDTH
_SUPPORTED_LOCAL_HEADS = (_HEADS, 7, 14)


def _has_linear_storage(tensor: torch.Tensor) -> bool:
    import torch_npu

    # Raw pointers do not resolve lazy negation or unpack blocked NPU formats.
    return not tensor.is_neg() and torch_npu.get_npu_format(tensor) in (
        torch_npu.Format.ND,
        torch_npu.Format.NCHW,
        torch_npu.Format.NCDHW,
    )


@dataclass(frozen=True)
class MinimaxH3RainfusionPolicy:
    """Native rf_v2 step/layer window; the model owns where it is applied."""

    name: str
    step_begin: int
    step_end: int
    layer_begin: int
    layer_end: int

    def includes_step(self, step: int) -> bool:
        return self.step_begin <= step < self.step_end

    def includes_layer(self, layer: int) -> bool:
        return self.layer_begin <= layer < self.layer_end


SPARSE_MIDDLE_STEPS = MinimaxH3RainfusionPolicy("sparse-middle-steps", 8, 36, 0, 50)


@dataclass
class MinimaxH3RainfusionRequest:
    """One prepared capacity workspace, reused by every active block."""

    geometry: plan.MinimaxH3RainfusionGeometry
    workspace: RainfusionWorkspace
    kernels: RainfusionKernels
    selector: PreparedKernel
    attention_kernel: PreparedKernel
    device: torch.device
    output: torch.Tensor
    policy: MinimaxH3RainfusionPolicy

    def attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        live_rows: int,
    ) -> torch.Tensor:
        """Run the JIT selector and attention on local Q/K/V in four-head groups."""
        if (
            query.ndim != 4
            or query.shape != key.shape
            or query.shape != value.shape
            or query.size(0) != 1
            or query.size(2) not in _SUPPORTED_LOCAL_HEADS
            or query.size(3) != _HEAD_DIM
        ):
            raise ValueError("MiniMax-H3 RainFusion requires [1, rows, heads, 128] Q/K/V with 4, 7 or 14 heads")
        sp_rows = query.size(1)
        if live_rows != self.geometry.valid_rows:
            raise ValueError("MiniMax-H3 RainFusion live rows differ from the prepared geometry")
        if sp_rows < live_rows or sp_rows > self.geometry.total_rows:
            raise ValueError("MiniMax-H3 RainFusion sequence extent is outside the prepared storage")
        if query.device != key.device or query.device != value.device:
            raise ValueError("MiniMax-H3 RainFusion requires Q/K/V on one device")
        if query.device != self.device:
            raise ValueError("MiniMax-H3 RainFusion request workspace is on a different device")
        if query.dtype is not torch.bfloat16 or key.dtype is not torch.bfloat16 or value.dtype is not torch.bfloat16:
            raise ValueError("MiniMax-H3 RainFusion requires BF16 Q/K/V")

        with torch.npu.device(query.device):
            if query.size(2) == _HEADS:
                return self._attention_four_heads(query, key, value, live_rows)
            return self._attention_grouped(query, key, value, live_rows)

    def _attention_four_heads(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, live_rows: int
    ) -> torch.Tensor:
        sp_rows = query.size(1)

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            if sp_rows == self.geometry.total_rows and tensor.is_contiguous() and _has_linear_storage(tensor):
                return tensor.view(sp_rows, _ROW_WIDTH)
            storage = torch.empty(
                (self.geometry.total_rows, _HEADS, _HEAD_DIM),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            storage.narrow(0, 0, live_rows).copy_(tensor.squeeze(0).narrow(0, 0, live_rows))
            storage[live_rows:].zero_()
            return storage.view(self.geometry.total_rows, _ROW_WIDTH)

        self._run_group(pack(query), pack(key), pack(value), self.output)
        return self.output.narrow(0, 0, sp_rows).view(query.shape)

    def _attention_grouped(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, live_rows: int
    ) -> torch.Tensor:
        rows, heads = query.shape[1:3]

        inputs = []
        for tensor in (query, key, value):
            if (
                tensor.stride()[2:] == (_HEAD_DIM, 1)
                and tensor.stride(1) >= heads * _HEAD_DIM
                and _has_linear_storage(tensor)
            ):
                inputs.append((tensor.view(rows, heads * _HEAD_DIM), None))
            else:
                packed = torch.empty((live_rows * _HEADS, _HEAD_DIM), dtype=tensor.dtype, device=tensor.device)
                inputs.append((packed, tensor[0, :live_rows]))

        output = torch.empty((rows, heads * _HEAD_DIM), dtype=query.dtype, device=query.device)
        if rows > live_rows:
            output[live_rows:].zero_()
        for start in range(0, heads, _HEADS):
            stop = min(start + _HEADS, heads)
            group = slice(start * _HEAD_DIM, stop * _HEAD_DIM)
            qkv = []
            for storage, source in inputs:
                if source is None:
                    qkv.append(storage[:, group])
                else:
                    count = stop - start
                    packed = storage[: live_rows * count].view(live_rows, count, _HEAD_DIM)
                    packed.copy_(source[:, start:stop])
                    qkv.append(packed.flatten(1))
            self._run_group(*qkv, output[:, group])
        return output.view(query.shape)

    def _run_group(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, output: torch.Tensor) -> None:
        self.selector.function(self.kernels.selector, self.geometry, query, key, value, self.workspace)
        self.attention_kernel.function(self.kernels.attention, self.geometry, self.workspace, output)


def _geometry(
    valid_rows: int, video_start: int, grid_t: int, grid_h: int, grid_w: int
) -> plan.MinimaxH3RainfusionGeometry:
    """Build the native request geometry, including the derived Top-R budget."""
    return plan.MinimaxH3RainfusionGeometry(
        total_rows=plan.align_up(valid_rows, plan.KV_PACK_ROWS),
        valid_rows=valid_rows,
        video_start=video_start,
        grid_t=grid_t,
        grid_h=grid_h,
        grid_w=grid_w,
        topk_r=plan.derive_topk_r(plan.ceildiv(valid_rows, plan.BLOCK)),
    )


class MinimaxH3RainfusionBackend:
    """Prepare and expose the optional JIT RainFusion path."""

    def prepare_specialization(self, device: torch.device) -> None:
        """Compile both production specializations before the model runs."""
        from xllm_kernel.ops.attention.rainfusion.tilelang import prepare_for_device

        prepare_for_device(device)

    def prepare(
        self,
        valid_rows: int,
        video_start: int,
        grid_t: int,
        grid_h: int,
        grid_w: int,
        policy: MinimaxH3RainfusionPolicy,
        device: torch.device,
    ) -> tuple[MinimaxH3RainfusionRequest | None, str]:
        """Prepare a request workspace or return the dense fallback reason."""
        geometry = _geometry(valid_rows, video_start, grid_t, grid_h, grid_w)
        reason = plan.unavailability_reason(geometry)
        if reason:
            return None, reason
        if device.type not in ("npu", "privateuseone"):
            raise ValueError("MiniMax-H3 RainFusion requires an NPU device")

        from xllm_kernel.ops.attention.rainfusion.tilelang import allocate_workspace, prepare_for_device

        selector = RAINFUSION_SELECTOR_OPERATION.get_prepared()
        attention_kernel = RAINFUSION_ATTENTION_OPERATION.get_prepared()
        kernels = prepare_for_device(device)
        workspace = allocate_workspace(geometry, device)
        output = torch.zeros(
            (geometry.total_rows, _ROW_WIDTH),
            dtype=torch.bfloat16,
            device=device,
        )
        request = MinimaxH3RainfusionRequest(
            geometry=geometry,
            workspace=workspace,
            kernels=kernels,
            selector=selector,
            attention_kernel=attention_kernel,
            device=device,
            output=output,
            policy=policy,
        )
        return request, ""


__all__ = [
    "MinimaxH3RainfusionBackend",
    "MinimaxH3RainfusionPolicy",
    "MinimaxH3RainfusionRequest",
    "SPARSE_MIDDLE_STEPS",
]

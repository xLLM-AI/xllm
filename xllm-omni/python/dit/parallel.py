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

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn
from torch.nn import functional as F

_WEIGHT_TRANSFER_BATCH_BYTES = 256 * 1024**2


AsyncExchange = Callable[[torch.Tensor, bool], Callable[[], torch.Tensor]]


class StateDictShard(Protocol):
    def get_tensor(self, name: str) -> torch.Tensor: ...
    def keys(self) -> list[str]: ...


@dataclass(frozen=True)
class TensorParallel:
    rank: int
    size: int
    reduce: Callable[[torch.Tensor], torch.Tensor]
    gather: Callable[[torch.Tensor], torch.Tensor]
    broadcast: Callable[[torch.Tensor, int], torch.Tensor] | None = None


@dataclass(frozen=True)
class SequenceParallel:
    rank: int
    size: int
    gather: Callable[[torch.Tensor], torch.Tensor]
    exchange: Callable[[torch.Tensor, bool], torch.Tensor]
    async_exchange: AsyncExchange | None = None


class ParallelLinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        group: TensorParallel,
        *,
        row: bool = False,
        gather: bool = False,
        packed: bool = False,
        row_matmul: Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None] | None = None,
    ) -> None:
        super().__init__()
        self._group = group
        self._row = row
        self._gather = gather
        self._packed = packed
        self._row_matmul = row_matmul
        axis = 1 if row else 0
        parts = 2 if packed else 1
        shape = list(base.weight.shape)
        if shape[axis] % (group.size * parts):
            raise ValueError(f"Cannot shard DiT projection {shape} across {group.size} ranks")
        shape[axis] //= group.size
        self.weight = nn.Parameter(torch.empty(shape, device="meta"), requires_grad=False)
        bias_size = base.out_features if row else shape[0]
        bias = nn.Parameter(torch.empty(bias_size, device="meta"), requires_grad=False)
        self.register_parameter("bias", bias if base.bias is not None else None)

    def shard(self, value: torch.Tensor, parameter: str) -> torch.Tensor:
        if self._row:
            return value if parameter == "bias" else value.chunk(self._group.size, dim=1)[self._group.rank]
        if self._packed:
            # The converted SwiGLU projection stores up and gate contiguously.
            return torch.cat([part.chunk(self._group.size)[self._group.rank] for part in value.chunk(2)])
        return value.chunk(self._group.size)[self._group.rank]

    def prepare_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """Prepare a validated local shard on its execution device."""
        return weight

    def _project_local(self, hidden_states: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        return F.linear(hidden_states, self.weight, bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._row:
            result = self._row_matmul(hidden_states, self.weight) if self._row_matmul is not None else None
            if result is None:
                result = self._group.reduce(self._project_local(hidden_states, None))
            return result if self.bias is None else result + self.bias
        result = self._project_local(hidden_states, self.bias)
        return self._group.gather(result) if self._gather else result


def w8a8_tensor_names(quant_method: str, descriptions: Mapping[str, str], model: str) -> frozenset[str]:
    if quant_method and quant_method != "ascend_int8":
        raise ValueError(f"Unsupported {model} checkpoint quantization: {quant_method}")
    weights: set[str] = set()
    companions: set[str] = set()
    for name, description in descriptions.items():
        method = description.lower()
        if method == "float":
            continue
        if method != "w8a8_dynamic":
            raise ValueError(f"Unsupported {model} quantization for {name}: {description}")
        if name.endswith(".weight"):
            weights.add(name)
        elif name.endswith((".weight_scale", ".weight_offset")):
            companions.add(name)
        else:
            raise ValueError(f"Unsupported {model} W8A8 tensor: {name}")
    if quant_method and not weights:
        raise ValueError(f"No W8A8_DYNAMIC weights declared for {model} transformer")
    for name in sorted(companions):
        weight, _, _ = name.rpartition("_")
        if weight not in weights:
            raise ValueError(f"{model} W8A8 tensor {name} requires a W8A8_DYNAMIC declaration for {weight}")
    # A declared offset is required on disk even if its tensor dtype is floating point.
    offsets = {f"{name}_offset" for name in weights if f"{name}_offset" in descriptions}
    return frozenset(weights | offsets)


class W8A8ParallelLinear(ParallelLinear):
    """Ascend linear with per-channel weights and dynamic per-token activations."""

    weight_scale: torch.Tensor

    def __init__(
        self,
        base: nn.Linear,
        group: TensorParallel,
        *,
        row: bool = False,
        gather: bool = False,
        packed: bool = False,
        serialized: bool = False,
        requires_weight_offset: bool = False,
        use_transposed_weight: bool = False,
    ) -> None:
        super().__init__(base, group, row=row, gather=gather, packed=packed)
        self.serialized = serialized
        self._use_transposed_weight = use_transposed_weight
        self.requires_weight_offset = requires_weight_offset
        self._checkpoint_shape = base.weight.shape
        if serialized:
            self.weight = nn.Parameter(torch.empty_like(self.weight, dtype=torch.int8), requires_grad=False)
            self.register_buffer("weight_scale", torch.empty(self.weight.size(0), device="meta", dtype=torch.float32))

    def _channel_vector(self, name: str, value: torch.Tensor) -> torch.Tensor:
        channels = self._checkpoint_shape[0]
        if value.shape not in ((channels,), (channels, 1)):
            raise ValueError(f"DiT tensor {name} must have shape [{channels}] or [{channels}, 1]")
        return value.reshape(channels)

    def validate_weight_offset(self, name: str, value: torch.Tensor) -> None:
        if torch.count_nonzero(self._channel_vector(name, value)).item() != 0:
            raise ValueError(f"DiT tensor {name} must be zero for symmetric W8A8")

    def shard_serialized_parameter(self, name: str, key: str, value: torch.Tensor) -> torch.Tensor:
        if key == "weight":
            if value.dtype != torch.int8 or value.shape != self._checkpoint_shape:
                raise ValueError(f"DiT weight {name} must be INT8 with shape {tuple(self._checkpoint_shape)}")
            return self.shard(value, key)
        scale = self._channel_vector(name, value)
        if scale.dtype != torch.float32 or not (scale.isfinite() & (scale > 0)).all().item():
            raise ValueError(f"DiT scale {name} must contain finite, positive FP32 values")
        # Row-parallel shards contain different columns of the same output channels.
        return scale if self._row else self.shard(scale, key)

    def prepare_weight(self, weight: torch.Tensor) -> torch.Tensor:
        from xllm.python.kernels_npu.linear import prepare_quant_weight

        if not self.serialized:
            from xllm.python.kernels_npu.quantization import dynamic_quant

            weight, scale = dynamic_quant(weight)
            self.register_buffer("weight_scale", scale, persistent=False)
        # Keep the contiguous [out, in] shard for kernels that consume a transposed ND view.
        return weight.t() if self._use_transposed_weight else prepare_quant_weight(weight)

    def _project_local(self, hidden_states: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        from xllm.python.kernels_npu.quantization import dynamic_quant

        shape = hidden_states.shape
        quantized, scale = dynamic_quant(hidden_states.reshape(-1, shape[-1]).contiguous())
        return self.project_quantized(quantized, scale, hidden_states.dtype, bias).reshape(*shape[:-1], -1)

    def project_quantized(
        self, quantized: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype, bias: torch.Tensor | None
    ) -> torch.Tensor:
        from xllm.python.kernels_npu.quantization import quant_matmul

        result = quant_matmul(
            quantized,
            self.weight,
            transpose2=False,
            scale=self.weight_scale,
            offset=None,
            pertoken_scale=scale,
            bias=None,
            output_dtype=dtype,
        )
        return result if bias is None else result + bias


class ParallelRMSNorm(nn.Module):
    """Normalize across the full hidden dimension of a TP-sharded projection."""

    def __init__(
        self,
        base: nn.RMSNorm,
        group: TensorParallel,
        *,
        rms_norm: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        if rms_norm is not None and group.size != 1:
            raise ValueError("A local RMSNorm kernel requires TP=1")
        self._group = group
        self._eps = base.eps
        self._rms_norm = rms_norm
        self.weight = nn.Parameter(torch.empty(base.weight.numel() // group.size, device="meta"), requires_grad=False)

    def shard(self, value: torch.Tensor, parameter: str) -> torch.Tensor:
        return value.chunk(self._group.size)[self._group.rank]

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        if self._rms_norm is not None:
            return self._rms_norm(states, self.weight, self._eps)
        values = states.float()
        variance = self._group.reduce(values.square().mean(dim=-1, keepdim=True)) / self._group.size
        normalized = values * torch.rsqrt(variance + self._eps)
        return (normalized * self.weight.float()).to(states.dtype)


def load_component_weights(
    model: nn.Module,
    shards: Sequence[StateDictShard],
    device: torch.device,
    dtype_for: Callable[[str], torch.dtype],
    *,
    cpu_weight_prefixes: tuple[str, ...] = (),
) -> None:
    missing = set(model.state_dict())
    # Transformers may store a tied embedding only once in safetensors.
    aliases: dict[int, list[str]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
    tied_names = {name: names for names in aliases.values() for name in names}
    serialized_layers = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, W8A8ParallelLinear) and module.serialized
    }
    missing.update(f"{name}.weight_offset" for name, layer in serialized_layers.items() if layer.requires_weight_offset)
    pending_transfers: list[torch.Tensor] = []
    pending_bytes = 0
    for shard in shards:
        for name in shard.keys():
            parent, _, key = name.rpartition(".")
            serialized = serialized_layers.get(parent)
            if serialized is not None and key == "weight_offset":
                serialized.validate_weight_offset(name, shard.get_tensor(name))
                missing.discard(name)
                continue
            if name not in missing:
                if serialized is not None and key in ("weight", "weight_scale"):
                    raise ValueError(f"Duplicate DiT tensor {name}")
                continue
            module = model.get_submodule(parent)
            target = getattr(module, key)
            value = shard.get_tensor(name)
            if serialized is not None and key in ("weight", "weight_scale"):
                value = serialized.shard_serialized_parameter(name, key, value)
                dtype = target.dtype
            else:
                if isinstance(module, (ParallelLinear, ParallelRMSNorm)):
                    value = module.shard(value, key)
                if target.shape != value.shape:
                    raise ValueError(
                        f"DiT weight {name} has shape {tuple(value.shape)}, expected {tuple(target.shape)}"
                    )
                if not value.is_floating_point() and target.is_floating_point():
                    raise ValueError(f"DiT weight {name} must be a dense floating point tensor")
                dtype = dtype_for(name) if value.is_floating_point() else target.dtype
            if name.startswith(cpu_weight_prefixes):
                # A C++ StateDict can borrow its mmap for the duration of this call.
                value = value.to(device="cpu", dtype=dtype, memory_format=torch.contiguous_format, copy=True)
            elif device.type == "npu" and value.device.type == "cpu":
                # Pack the local shard on the host and enqueue the transfer.
                # Keep the pinned staging buffer alive until its batch completes.
                staging = torch.empty(value.shape, dtype=dtype, device="cpu", pin_memory=True)
                staging.copy_(value)
                value = staging.to(device=device, non_blocking=True)
                pending_transfers.append(staging)
                pending_bytes += staging.nbytes
                if pending_bytes >= _WEIGHT_TRANSFER_BATCH_BYTES:
                    torch.npu.current_stream(device).synchronize()
                    pending_transfers.clear()
                    pending_bytes = 0
            else:
                value = value.to(device=device, dtype=dtype, memory_format=torch.contiguous_format)
            if key == "weight" and isinstance(module, ParallelLinear):
                value = module.prepare_weight(value)
            if isinstance(target, nn.Parameter):
                value = nn.Parameter(value, requires_grad=False)
            for alias in tied_names.get(name, [name]):
                parent, _, key = alias.rpartition(".")
                setattr(model.get_submodule(parent), key, value)
                missing.discard(alias)
    if pending_transfers:
        torch.npu.current_stream(device).synchronize()
    if missing:
        raise ValueError(f"Missing DiT weights in {type(model).__name__}: {', '.join(sorted(missing)[:8])}")
    model.eval()

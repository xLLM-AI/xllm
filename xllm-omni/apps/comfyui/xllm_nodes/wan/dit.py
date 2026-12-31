# Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0
"""Run one Wan I2V DiT prediction inside ComfyUI's sampler."""

import json
import math
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
from comfy import model_management, supported_models
from comfy.model_patcher import ModelPatcher
from safetensors import safe_open

from ..integrated.base import IntegratedDiT, bind_model, single_device_parallel
from ..integrated.checkpoint import Checkpoint

if TYPE_CHECKING:
    from xllm_omni.python.dit.models.transformers.wan_i2v import WanI2VTransformer


@dataclass
class _Session:
    # Keep the external weights outside the module tree traversed by ModelPatcher.
    transformer: "WanI2VTransformer"
    grid: torch.Size | None = None
    rotary: tuple[torch.Tensor, torch.Tensor] | None = None


class _WanDiT(IntegratedDiT):
    dtype = torch.bfloat16
    patch_size = (1, 2, 2)

    def __init__(self, checkpoint: Checkpoint, device: torch.device, use_clip: bool, laser_attention: bool) -> None:
        super().__init__()
        self._checkpoint = checkpoint
        self._device = device
        self._use_clip = use_clip
        self._laser_attention = laser_attention
        self._session: _Session | None = None
        with checkpoint.open(self.check_interrupt) as shards:
            self.weight_bytes = _resident_weight_bytes(checkpoint.directory, shards)
        # WAN21.concat_cond reads the input channel count before the first forward.
        self.patch_embedding = SimpleNamespace(weight=torch.empty(5120, 36, *self.patch_size, device="meta"))

    @property
    def pending_weight_bytes(self) -> int:
        return self.weight_bytes if self._session is None else 0

    def load(self) -> None:
        # ComfyUI can reuse this MODEL after cleanup, even if its files have changed.
        path = self._checkpoint.directory
        _validate_config(path, self._use_clip)
        with self._checkpoint.open(self.check_interrupt) as shards:
            if _resident_weight_bytes(path, shards) != self.weight_bytes:
                raise ValueError(f"Wan weight size changed after placement, reload the model from {path}")
            from xllm_omni.python.dit.models.transformers.wan_i2v import load_transformer

            transformer = load_transformer(
                str(path),
                shards,
                self._device,
                *single_device_parallel(),
                use_clip=self._use_clip,
                comfyui_bf16=True,
                laser_attention_enabled=self._laser_attention,
                prepare_laser_attention=find_spec("mindiesd") is not None,
            )
        self._session = _Session(transformer)

    def unload(self) -> None:
        self._session = None

    def validate_inputs(self, x: torch.Tensor, timestep: torch.Tensor, **conditions: Any) -> None:
        options = conditions.get("transformer_options", {})
        if (
            any(
                conditions.get(key) is not None
                for key in ("control", "reference_latent", "context_latents", "time_dim_concat")
            )
            or options.get("patches")
            or options.get("patches_replace")
            or options.get("rope_options")
        ):
            raise ValueError("Integrated Wan I2V does not support controls, references or transformer patches")
        if x.ndim != 5 or x.shape[1] != 36 or x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError("Wan I2V requires 36-channel conditioned latents with even height and width")
        if timestep.shape != (x.shape[0],):
            raise ValueError("Wan I2V requires one timestep per sample")
        context = conditions.get("context")
        if context is None or context.ndim != 3 or context.shape[0] != x.shape[0] or context.shape[2] != 4096:
            raise ValueError("Wan I2V requires UMT5 XXL text conditioning for each sample")
        image = conditions.get("clip_fea")
        if self._use_clip:
            # The backend splits the last 512 tokens from the concatenated CLIP and text sequence.
            if context.shape[1] != 512:
                raise ValueError("Wan2.1 I2V requires exactly 512 padded UMT5 tokens")
            if image is None or image.shape != (x.shape[0], 257, 1280):
                raise ValueError("Wan2.1 I2V requires CLIP Vision H output for the first frame")
        elif image is not None:
            raise ValueError("Disconnect CLIP Vision for Wan2.2 I2V A14B")

    def forward_step(self, x: torch.Tensor, timestep: torch.Tensor, **conditions: Any) -> torch.Tensor:
        session = self._session
        assert session is not None
        if session.grid != x.shape[2:]:
            session.rotary = session.transformer.prepare_rotary(x)
            session.grid = x.shape[2:]

        # Splitting a CFG batch changes BF16 rounding on Ascend. ComfyUI owns
        # both the batch order and the guidance calculation.
        self.check_interrupt()
        return session.transformer(
            hidden_states=x,
            timestep=timestep,
            encoder_hidden_states=conditions["context"],
            encoder_hidden_states_image=conditions.get("clip_fea"),
            rotary_emb=session.rotary,
            return_dict=False,
        )[0]


class _WanModelPatcher(ModelPatcher):
    def loaded_size(self) -> int:
        # ComfyUI can keep the empty shell marked as loaded across sampling runs.
        return self.model_size() - self.model.diffusion_model.pending_weight_bytes

    def get_free_memory(self, device: torch.device) -> int:
        # ComfyUI chooses the CFG batch before the first DiT call materializes the weights.
        free = super().get_free_memory(device)
        if device == self.load_device:
            return max(0, free - self.model.diffusion_model.pending_weight_bytes)
        return free


def _resident_weight_bytes(path: Path, shards: list[safe_open]) -> int:
    """Validate the open shard headers and count the parameters kept on the NPU."""
    size = 0
    for shard in shards:
        metadata = shard.metadata() or {}
        if "_quantization_metadata" in metadata or "quantization_config" in metadata:
            raise ValueError(f"Expected unquantized Wan weights in {path}")
        for name in shard.keys():
            tensor = shard.get_slice(name)
            dtype = tensor.get_dtype()
            # Dense Wan parameters never include scale or offset side tensors.
            parameter = name.rpartition(".")[2]
            if dtype not in ("F32", "F16", "BF16") or parameter not in ("weight", "bias", "scale_shift_table"):
                raise ValueError(f"Expected unquantized Wan weights, got {name} ({dtype}) in {path}")
            # Older Wan2.1 exports include an unused image query norm.
            if name.endswith(".attn2.norm_added_q.weight"):
                continue
            resident_dtype = torch.float32 if name.startswith("patch_embedding.") else _WanDiT.dtype
            size += math.prod(tensor.get_shape()) * resident_dtype.itemsize
    return size


def _validate_config(path: Path, use_clip: bool) -> None:
    metadata = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if (
        metadata.get("_class_name") != "WanTransformer3DModel"
        or metadata.get("in_channels") != 36
        or metadata.get("image_dim") != (1280 if use_clip else None)
        or metadata.get("quantization_config")
        or any(path.glob("*quant*.json"))
    ):
        variant = "Wan2.1 I2V 14B" if use_clip else "Wan2.2 I2V A14B"
        raise ValueError(f"Expected an unquantized {variant} Diffusers transformer in {path}")


def load_model(path: Path, *, use_clip: bool, laser_attention: bool) -> ModelPatcher:
    _validate_config(path, use_clip)
    device = model_management.get_torch_device()
    if device.type != "npu":
        raise ValueError("Integrated Wan I2V requires an Ascend NPU")
    adapter = _WanDiT(Checkpoint(path), device, use_clip, laser_attention)
    # Both 14B variants use Wan2.1 latent normalization and 16 + 4 + 16 input channels.
    config = supported_models.WAN21_I2V({"disable_unet_model_creation": True, "dim": 5120, "in_dim": 36})
    model = config.get_model({}, device=device)
    patcher = _WanModelPatcher(
        model, load_device=device, offload_device=model_management.unet_offload_device(), size=adapter.weight_bytes
    )
    return bind_model(patcher, adapter)

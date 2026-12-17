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
# ==============================================================================

"""Raw MiniMax-H3 prompts for the native DiT request path."""

from __future__ import annotations

import base64
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Media(BaseModel):
    model_config = ConfigDict(extra="forbid")
    modality: Literal["image", "video", "audio"]
    name: Literal["last_image"] | None = None
    use_audio: bool = False
    data: bytes = Field(alias="base64", min_length=1)

    @field_validator("data", mode="before")
    @classmethod
    def _decode(cls, value: str | bytes) -> bytes:
        # Multipart uploads already contain the original bytes.
        return base64.b64decode(value, validate=True) if isinstance(value, str) else value


class CacheDiTParams(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    fn_compute_blocks: int | None = Field(default=None, alias="Fn_compute_blocks", ge=1)
    bn_compute_blocks: int | None = Field(default=None, alias="Bn_compute_blocks", ge=0)
    max_warmup_steps: int | None = Field(default=None, ge=0)
    residual_diff_threshold: float | None = None
    max_continuous_cached_steps: int | None = Field(default=None, ge=-1)
    enable_taylorseer: bool | None = None
    taylorseer_order: int | None = Field(default=None, ge=1)
    static_step_mask: str | None = Field(default=None, pattern=r"^(1[01]*)?$")


class VideoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str | None = None
    prompt: str = Field(min_length=1)
    task: Literal["t2va", "fl2va", "ref2va"] = "t2va"
    size: str = Field(default="1344x768", pattern=r"^[1-9][0-9]{0,3}x[1-9][0-9]{0,3}$")
    seconds: int | None = Field(default=None, ge=4, le=15)
    num_frames: int | None = Field(default=None, ge=120, le=345)
    seed: int = Field(default=42, ge=0, le=2**63 - 1)
    num_inference_steps: int = Field(default=50, ge=1, le=2**31 - 1)
    num_outputs_per_prompt: int = Field(default=1, ge=1, le=10)
    enable_cache_dit: bool | None = None
    cache_dit_params: CacheDiTParams | None = None
    media_sources: list[Media] = Field(default_factory=list)

    @property
    def dimensions(self) -> tuple[int, int]:
        width, height = self.size.split("x")
        return int(width), int(height)

    @property
    def frames(self) -> int:
        return self.num_frames or (self.seconds * 24 if self.seconds else 124)

    @model_validator(mode="after")
    def _check_inputs(self) -> VideoRequest:
        if not self.prompt.strip():
            raise ValueError("Expected a nonempty prompt")
        if self.seconds is not None and self.num_frames is not None:
            raise ValueError("Specify either seconds or num_frames")
        if self.seed + self.num_outputs_per_prompt > 2**63:
            raise ValueError("Output seeds must fit in int64")
        if any(length % 32 for length in self.dimensions):
            raise ValueError("H3 dimensions must be multiples of 32")
        if self.cache_dit_params:
            mask = self.cache_dit_params.static_step_mask
            if mask and len(mask) != self.num_inference_steps:
                raise ValueError("Expected one static_step_mask bit per inference step")
        kinds = [item.modality for item in self.media_sources]
        for index, item in enumerate(self.media_sources):
            if item.name == "last_image" and (self.task != "fl2va" or index != len(kinds) - 1):
                raise ValueError("last_image must be the final FL2VA keyframe")
            if item.use_audio and item.modality != "video":
                raise ValueError("use_audio requires a video reference")
        if self.task == "t2va" and kinds:
            raise ValueError("Use fl2va or ref2va for media input")
        if self.task == "fl2va" and kinds not in (["image"], ["image", "image"]):
            raise ValueError("FL2VA requires one or two keyframes")
        if self.task == "ref2va":
            if not {"image", "video"}.intersection(kinds):
                raise ValueError("Ref2VA requires a visual reference")
            if kinds.count("image") > 9 or kinds.count("video") > 3 or kinds.count("audio") > 3 or len(kinds) > 12:
                raise ValueError("Ref2VA accepts up to 9 images, 3 videos, 3 audio clips and 12 references total")
        return self

    def conditioning_key(self) -> bytes:
        inputs: list[Any] = [self.task, self.prompt]
        if self.task == "ref2va":
            inputs.append(self.frames)
        if self.media_sources:
            inputs.append(self.size)
            for index, item in enumerate(self.media_sources):
                tail = self.task == "fl2va" and (index == 1 or item.name == "last_image")
                inputs.append((item.modality, tail, item.use_audio, hashlib.sha256(item.data).hexdigest()))
        return hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode()).digest()

    def generation_payload(self, embedding: bytes, tags: list[int]) -> tuple[str, bytes]:
        tensor: dict[str, Any] = {
            "name": "prompt_embed",
            "datatype": "BF16",
            "shape": [len(tags), 5120],
            "parameters": {
                "is_binary": {"bool_param": True},
                "offset": {"int64_param": 0},
                "len": {"int64_param": len(embedding)},
                "prompt_token_tags": {"int64_tensor_param": tags},
            },
        }
        offset = len(embedding)
        sources = []
        for item in self.media_sources:
            binary = {"offset": offset, "length": len(item.data)}
            source = {"type": "binary", "modality": item.modality, "binary": binary}
            if item.name:
                source["name"] = item.name
            sources.append(source)
            if item.use_audio:
                # FFmpeg demuxes the same attachment once per selected stream.
                sources.append(
                    {"type": "binary", "name": "prompt_audio_in_video", "modality": "audio", "binary": binary}
                )
            offset += len(item.data)
        parameters: dict[str, Any] = {
            "size": self.size.replace("x", "*"),
            "fps": 24,
            "sampling_rate": 32000,
            "num_inference_steps": self.num_inference_steps,
            "seed": self.seed,
            "output_type": "binary",
        }
        if self.seconds is not None:
            parameters["seconds"] = self.seconds
        else:
            parameters["num_frames"] = self.frames
        if self.enable_cache_dit is not None:
            parameters["enable_cache_dit"] = self.enable_cache_dit
        if self.cache_dit_params:
            parameters["cache_dit_params"] = self.cache_dit_params.model_dump(exclude_none=True, by_alias=True)
        request = {
            "model": self.model,
            "input": {"prompt": self.prompt, "prompt_embed": tensor, "media_sources": sources},
            "parameters": parameters,
        }
        return json.dumps(request, ensure_ascii=False), b"".join([embedding, *(m.data for m in self.media_sources)])


class VideoPromptEncoder:
    def __init__(self, path: str, model: str, device: str, task: str, max_area: int, cache_mib: int) -> None:
        from .minimax_h3_conditioning import MiniMaxH3Conditioner

        self._encoder = MiniMaxH3Conditioner(Path(path), device)
        self._model = model
        self._task = task
        self._max_area = max_area or 1344 * 768
        self._budget = cache_mib << 20
        self._used = 0
        self._cache: OrderedDict[bytes, tuple[bytes, bytes]] = OrderedDict()

    def parse(self, body: bytes | dict[str, Any], uploads: list[bytes]) -> VideoRequest:
        if isinstance(body, bytes):
            spec = VideoRequest.model_validate_json(body)
        else:
            if uploads:
                descriptors = body.pop("media_sources", None)
                if descriptors is None:
                    body.setdefault("task", "fl2va")
                    items = [{"modality": "image"} for _ in uploads]
                else:
                    items = json.loads(descriptors)
                if not isinstance(items, list) or len(items) != len(uploads):
                    raise ValueError("Expected one descriptor per uploaded file")
                body["media_sources"] = [dict(item, base64=data) for item, data in zip(items, uploads, strict=True)]
            for name in ("cache_dit_params", "media_sources"):
                if isinstance(body.get(name), str):
                    body[name] = json.loads(body[name])
            spec = VideoRequest.model_validate(body)
        if spec.model is not None and spec.model != self._model:
            raise ValueError("Unknown model")
        if (spec.task == "ref2va") != (self._task == "ref2va"):
            raise ValueError("Task does not match the loaded pipeline")
        width, height = spec.dimensions
        if width * height > self._max_area:
            raise ValueError("Video exceeds the configured image area")
        spec.model = self._model
        return spec

    def encode(self, spec: VideoRequest) -> tuple[str, bytes, bool]:
        # A single encoder thread owns this cache, including lookup and insertion.
        key = spec.conditioning_key() if self._budget else None
        if key is not None and key in self._cache:
            self._cache.move_to_end(key)
            embedding, roles = self._cache[key]
            return (*spec.generation_payload(embedding, list(roles)), True)
        embedding, tags = self._encoder.encode(
            spec.prompt, spec.task, spec.media_sources, *spec.dimensions, spec.frames
        )
        if key is not None:
            size = len(key) + len(embedding) + len(tags)
            if size <= self._budget:
                while self._used + size > self._budget:
                    old_key, (old_embedding, old_tags) = self._cache.popitem(last=False)
                    self._used -= len(old_key) + len(old_embedding) + len(old_tags)
                self._cache[key] = (embedding, bytes(tags))
                self._used += size
        return (*spec.generation_payload(embedding, tags), False)

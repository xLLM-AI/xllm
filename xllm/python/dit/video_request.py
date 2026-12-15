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

"""MiniMax-H3 video requests and the xLLM binary generation protocol."""

from __future__ import annotations

import base64
import hashlib
import json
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
    quality: Literal["full", "dynamic", "balanced"] | None = None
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
        if self.quality:
            if self.enable_cache_dit is not None or self.cache_dit_params is not None:
                raise ValueError("Use either quality or explicit Cache-DiT settings")
            self.enable_cache_dit = self.quality != "full"
            if self.enable_cache_dit:
                if self.quality == "balanced" and self.num_inference_steps != 50:
                    raise ValueError("Balanced quality requires 50 steps")
                self.cache_dit_params = CacheDiTParams(
                    Fn_compute_blocks=1,
                    Bn_compute_blocks=0,
                    max_warmup_steps=4,
                    residual_diff_threshold=0.4,
                    max_continuous_cached_steps=4,
                    enable_taylorseer=True,
                    taylorseer_order=2,
                    static_step_mask="11110000100001000001000001000000100000010000010000"
                    if self.quality == "balanced"
                    else "",
                )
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
        # Text-only encoding never consumes the target canvas or duration.
        inputs: list[Any] = [self.prompt, self.task]
        if self.media_sources:
            inputs.extend((self.size, self.frames))
            for item in self.media_sources:
                inputs.append((item.modality, item.name, item.use_audio, hashlib.sha256(item.data).hexdigest()))
        return hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode()).digest()

    def generation_payload(
        self, model_id: str, job_id: str, index: int, embedding: bytes, tags: list[int], control_id: str | None = None
    ) -> tuple[bytes, dict[str, str]]:
        # Infer-Content-Length counts JSON bytes. Every tensor/media offset is relative to the attachment.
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
        if control_id:
            tensor["parameters"]["video_job_id"] = {"string_param": control_id}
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
            "seed": self.seed + index,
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
            "request_id": f"{job_id}-{index}",
            "model": model_id,
            "input": {"prompt": self.prompt, "prompt_embed": tensor, "media_sources": sources},
            "parameters": parameters,
        }
        header = json.dumps(request, ensure_ascii=False).encode()
        body = b"".join([header, embedding, *(item.data for item in self.media_sources)])
        return body, {"Content-Type": "application/octet-stream", "Infer-Content-Length": str(len(header))}


def parse_video_header(header: bytes) -> tuple[dict[str, Any], int]:
    result = json.loads(header)["output"]["results"][0]
    video = result.pop("video")
    binary = video["binary"]
    size = int(binary["length"])
    if video["type"] != "binary" or int(binary.get("offset", 0)) != 0 or size <= 0:
        raise ValueError("Expected a single xLLM video attachment")
    return result, size

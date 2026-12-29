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

"""HTTP client for xLLM generation endpoints."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import aiohttp


@dataclass(frozen=True)
class XLLMServer:
    base_url: str
    model: str
    timeout_seconds: float = 3600

    def __post_init__(self) -> None:
        url = urlsplit(self.base_url)
        if url.scheme not in ("http", "https") or not url.netloc or url.query or url.fragment:
            raise ValueError("Server URL must be an http(s) base URL, without a query or fragment")
        if not self.model.strip():
            raise ValueError("The served model ID is required")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("Request timeout must be positive and finite")

    async def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        # A timeout or cancellation can leave the generation running on the server.
        # Never resubmit a generation automatically.
        timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.post(self.base_url.rstrip("/") + endpoint, json=payload) as response,
        ):
            text = await response.text()
            if response.status != 200:
                raise RuntimeError(f"xLLM HTTP {response.status}: {text[:4096]}")
        result = json.loads(text)
        if "error" in result:
            raise RuntimeError(f"xLLM generation failed: {result['error']}")
        return result

    async def generate_video(
        self,
        *,
        inputs: dict[str, Any],
        parameters: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        result = await self._post(
            "/v1/video/generation",
            {
                "model": self.model,
                "input": inputs,
                "parameters": {**parameters, "num_videos_per_prompt": 1, "output_type": "base64"},
            },
        )
        outputs = result["output"]["results"]
        if len(outputs) != 1:
            raise ValueError("Expected exactly one video from xLLM")
        output = outputs[0]
        metadata = {key: value for key, value in output.items() if key != "video"}
        metadata.update(request_id=result.get("id", ""), model=result.get("model", self.model))
        return output["video"]["base64"], metadata

    async def generate_image(
        self,
        *,
        inputs: dict[str, Any],
        parameters: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        result = await self._post(
            "/v1/image/generation",
            {
                "model": self.model,
                "input": inputs,
                "parameters": {**parameters, "num_images_per_prompt": 1, "output_type": "base64"},
            },
        )
        outputs = result["output"]["results"]
        if len(outputs) != 1:
            raise ValueError("Expected exactly one image from xLLM")
        output = outputs[0]
        metadata = {key: value for key, value in output.items() if key != "image"}
        metadata.update(request_id=result.get("id", ""), model=result.get("model", self.model))
        return output["image"], metadata

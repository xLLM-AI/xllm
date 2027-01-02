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

"""Run xLLM requests from ComfyUI's execution thread."""

import asyncio
import json
from collections.abc import Coroutine
from concurrent.futures import wait
from pathlib import Path
from typing import Any, TypeVar

import comfy.model_management
import folder_paths
from comfy_api.latest import InputImpl, io
from server import PromptServer

from .client import XLLMServer
from .media import decode_image, save_video

_T = TypeVar("_T")


def _run_request(request: Coroutine[Any, Any, _T]) -> _T:
    # ComfyUI delivers interrupts to the active workflow. An async node yields
    # its turn while waiting, so only the HTTP request runs on the server loop.
    future = asyncio.run_coroutine_threadsafe(request, PromptServer.instance.loop)
    try:
        while not future.done():
            wait([future], timeout=0.5)
            comfy.model_management.throw_exception_if_processing_interrupted()
        return future.result()
    finally:
        future.cancel()


def generate_video(server: XLLMServer, *, inputs: dict[str, Any], parameters: dict[str, Any]) -> io.NodeOutput:
    encoded, metadata = _run_request(server.generate_video(inputs=inputs, parameters=parameters))
    path = save_video(encoded, Path(folder_paths.get_temp_directory()))
    return io.NodeOutput(InputImpl.VideoFromFile(str(path)), json.dumps(metadata, ensure_ascii=False))


def generate_image(server: XLLMServer, *, inputs: dict[str, Any], parameters: dict[str, Any]) -> io.NodeOutput:
    encoded, metadata = _run_request(server.generate_image(inputs=inputs, parameters=parameters))
    return io.NodeOutput(decode_image(encoded), json.dumps(metadata, ensure_ascii=False))

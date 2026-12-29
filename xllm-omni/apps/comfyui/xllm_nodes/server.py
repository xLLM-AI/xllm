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

"""Shared ComfyUI server connection node and socket type."""

from comfy_api.latest import io

from .client import XLLMServer

SERVER = io.Custom("XLLM_SERVER")


class XLLMServerNode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="XLLMServer",
            display_name="xLLM Server",
            category="xLLM",
            inputs=[
                io.String.Input("base_url", default="http://127.0.0.1:8000"),
                io.String.Input("model", default="minimax-h3"),
                io.Float.Input("timeout_seconds", default=3600, min=1),
            ],
            outputs=[SERVER.Output()],
        )

    @classmethod
    def execute(cls, base_url: str, model: str, timeout_seconds: float) -> io.NodeOutput:
        return io.NodeOutput(XLLMServer(base_url, model, timeout_seconds))

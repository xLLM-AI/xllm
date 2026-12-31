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

"""Register the connection node and each model's ComfyUI nodes."""

from comfy_api.latest import ComfyExtension, io

from .flux.nodes import NODES as FLUX_NODES
from .minimax_h3.nodes import NODES as H3_NODES
from .server import XLLMServerNode
from .wan.nodes import NODES as WAN_NODES


class XLLMExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [XLLMServerNode, *H3_NODES, *WAN_NODES, *FLUX_NODES]

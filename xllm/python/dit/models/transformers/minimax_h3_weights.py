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

from typing import NamedTuple


class MiniMaxH3Projection(NamedTuple):
    path: str
    row: bool = False
    packed: bool = False


MINIMAX_H3_BLOCK_PROJECTIONS = (
    MiniMaxH3Projection("attn.to_q"),
    MiniMaxH3Projection("attn.to_k"),
    MiniMaxH3Projection("attn.to_v"),
    MiniMaxH3Projection("attn.to_out.0", row=True),
    MiniMaxH3Projection("ff.net.0.proj", packed=True),
    MiniMaxH3Projection("ff.net.2", row=True),
)


def minimax_h3_w8a8_weight_names(num_layers: int) -> frozenset[str]:
    return frozenset(
        f"transformer_blocks.{index}.{projection.path}.weight"
        for index in range(num_layers)
        for projection in MINIMAX_H3_BLOCK_PROJECTIONS
    )

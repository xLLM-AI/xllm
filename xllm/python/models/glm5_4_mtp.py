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

"""GLM-5.4 multi-token prediction on Ascend."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from xllm.python.layers.linear import ColumnParallelLinear
from xllm.python.model_executor.forward_context import (
    get_forward_context,
    record_layer_event,
    wait_for_kv_layer,
)
from xllm.python.model_loader import StateDictLike
from xllm.python.models.base import PyModelBase
from xllm.python.models.glm5_4 import Glm54DecoderLayer, Glm54WeightLoader, _loop_config, _prepare_rows


class Glm54MtpModel(nn.Module):
    uses_paged_indexer = True

    def __init__(self, cfg: dict, device: torch.device, rank: int, size: int) -> None:
        super().__init__()
        self.embed_tokens: nn.Module | None = None
        hidden = cfg["hidden_size"]
        norm = dict(eps=cfg["rms_norm_eps"], dtype=torch.bfloat16, device=device)
        self.enorm = nn.RMSNorm(hidden, **norm)
        self.hnorm = nn.RMSNorm(hidden, **norm)
        self.norm = nn.RMSNorm(hidden, **norm)
        self.eh_proj = ColumnParallelLinear(
            2 * hidden, hidden // size, size, gather_output=True, dtype=torch.bfloat16, device=device
        )
        self.index_topk = cfg["index_topk"]
        self.layer = Glm54DecoderLayer(cfg, 0, device, rank, size)
        rope = cfg["qk_rope_head_dim"]
        theta = cfg["rope_parameters"]["rope_theta"]
        self.register_buffer(
            "inv_freq", theta ** (-torch.arange(0, rope, 2, device=device, dtype=torch.float32) / rope)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
        mtp_topk_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None, torch.Tensor]:
        if self.embed_tokens is None or input_embedding is None:
            raise RuntimeError("GLM-5.x MTP requires the target embedding and carried hidden states")
        context = get_forward_context()
        positions = positions.flatten()
        tokens = self.embed_tokens(input_ids.flatten()).masked_fill(positions[:, None] == 0, 0)
        x = self.eh_proj(torch.cat((self.enorm(tokens), self.hnorm(input_embedding)), dim=-1))
        angles = positions[:, None].float() * self.inv_freq
        cos, sin = angles.cos().to(x.dtype).unsqueeze(1), angles.sin().to(x.dtype).unsqueeze(1)
        (cache,) = context.layer_caches
        if cache.key is None:
            raise ValueError("GLM-5.x MTP requires a paged MLA cache")
        requests, slots = _prepare_rows(context.metadata, cache.key.shape[1], 1, x, None)
        wait_for_kv_layer(0)
        x, topk = self.layer(x, cos, sin, slots, cache, None, requests, None, None, mtp_topk_indices)
        record_layer_event(0)
        seeds = [_complete_topk_seed(indices, self.index_topk) for indices in topk]
        return self.norm(x), None, torch.cat(seeds)


def _complete_topk_seed(indices: torch.Tensor, topk: int) -> torch.Tensor:
    # A short seed must remain sequential when the next draft crosses Top-K.
    if indices.shape[1] == topk:
        return indices
    suffix = torch.arange(indices.shape[1], topk, device=indices.device, dtype=indices.dtype)
    return torch.cat((indices, suffix.expand(indices.shape[0], -1)), dim=1)


class Glm54MtpForCausalLM(PyModelBase):
    def __init__(self, config: dict, parallel_config: dict, device: torch.device) -> None:
        super().__init__()
        cfg = _loop_config(config, parallel_config, device)
        self.rank, self.size = parallel_config["tp_rank"], parallel_config["tp_size"]
        self.model = Glm54MtpModel(cfg, device, self.rank, self.size)
        self.lm_head = None

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        ckpt = Glm54WeightLoader(state_dicts)
        root = next(
            (
                r
                for r in ("model.language_model.layers.78.", "model.layers.78.", "model.layers.0.")
                if ckpt.has(r + "eh_proj.weight")
            ),
            "model.",
        )
        layer = "model.layers.0." if root == "model." else root
        self.model.layer.load(ckpt, layer, self.rank, self.size)
        head = root if ckpt.has(root + "shared_head.norm.weight") else "model."
        self.model.norm.weight.copy_(ckpt.get_tensor(head + "shared_head.norm.weight"))
        self.model.enorm.weight.copy_(ckpt.get_tensor(root + "enorm.weight"))
        self.model.hnorm.weight.copy_(ckpt.get_tensor(root + "hnorm.weight"))
        self.model.eh_proj.weight.copy_(ckpt.get_tensor(root + "eh_proj.weight").chunk(self.size, 0)[self.rank])

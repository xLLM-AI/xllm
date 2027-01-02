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

from math import ceil, prod

import torch
from torch.nn import functional as F

VideoGrid = tuple[int, int, int]
_WORKSPACE_BYTES = 64 << 20


class FastH3VSA:
    """Request-local FastH3 tile order and per-video routing budgets."""

    def __init__(self, segments: tuple[int | VideoGrid, ...], tile_size: int, device: torch.device) -> None:
        # V2 uses 4x4x4, Omni uses 4x4x8 with the same 10% budget per video.
        width, sparsity = (4, 0.8) if tile_size == 64 else (8, 0.9)
        dense = []
        regions = []
        offset = 0
        for segment in segments:
            if isinstance(segment, int):
                if segment:
                    dense.extend(torch.arange(offset, offset + segment).split(tile_size))
                offset += segment
                continue
            # Partial tiles are at the end of each axis. Pack valid rows first.
            grid = torch.arange(offset, offset + prod(segment)).view(segment)
            regions.append([tile.flatten() for t in grid.split(4) for h in t.split(4, 1) for tile in h.split(width, 2)])
            offset += grid.numel()

        self._prefix = len(dense)
        self._budgets = [(len(region), ceil((1 - sparsity) * len(region))) for region in regions]
        tiles = dense + [tile for region in regions for tile in region]
        sizes = torch.tensor([tile.numel() for tile in tiles])
        valid = torch.arange(tile_size) < sizes[:, None]
        rows = torch.zeros_like(valid, dtype=torch.long)
        rows[valid] = torch.cat(tiles)
        inverse = torch.empty(offset, dtype=torch.long)
        inverse[rows[valid]] = torch.arange(rows.numel())[valid.flatten()]
        self._rows = rows.flatten().to(device)
        self._inverse = inverse.to(device)
        self._valid = valid.to(device)
        self._sizes = sizes.to(device=device, dtype=torch.float32)

    def _fine(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        # [batch * heads, tiles, rows, dim]. Prefix queries see every key;
        # video queries retain all prefix tiles and an independent top-k per region.
        heads, tiles, size, dim = q.shape
        prefix = self._prefix
        output = torch.empty_like(q)
        chunk = max(1, _WORKSPACE_BYTES // (heads * tiles * size * size * 4))
        for start in range(0, prefix, chunk):
            end = min(start + chunk, prefix)
            output[:, start:end] = F.scaled_dot_product_attention(
                q[:, start:end].flatten(1, 2)[None],
                k.flatten(1, 2)[None],
                v.flatten(1, 2)[None],
                self._valid.view(1, -1),
            ).view(heads, end - start, size, dim)

        choices = [torch.arange(prefix, device=q.device).expand(heads, tiles - prefix, -1)]
        start = prefix
        for length, keep in self._budgets:
            choices.append(scores[:, prefix:, start : start + length].topk(keep).indices + start)
            start += length
        selected = torch.cat(choices, dim=-1)
        # Bound temporary gathered K/V independently of the total query length.
        chunk = max(1, _WORKSPACE_BYTES // (heads * selected.size(-1) * size * dim * k.element_size()))
        # Replacing a gathered pair can keep three buffers live. On the V2
        # SDPA layout, trade three two-tile buffers for two three-tile ones.
        # Keep the original schedule when there is no second full group.
        if (
            chunk == 2
            and tiles - prefix >= 2 * chunk
            and (size, dim) == (64, 128)
            and q.device.type == "npu"
            and q.dtype == torch.bfloat16
            and heads * tiles <= torch.iinfo(torch.int32).max
        ):
            chunk = 3
            selected = selected.int()
        base = torch.arange(heads, device=q.device, dtype=selected.dtype)[:, None, None] * tiles
        for start in range(prefix, tiles, chunk):
            indices = selected[:, start - prefix : start - prefix + chunk]
            flat = (indices + base).flatten()
            count = indices.size(1)
            keys = k.flatten(0, 1).index_select(0, flat).view(heads, count, -1, dim)
            values = v.flatten(0, 1).index_select(0, flat).view(heads, count, -1, dim)
            valid = self._valid.index_select(0, indices.flatten()).view(heads, count, 1, -1)
            output[:, start : start + count] = F.scaled_dot_product_attention(
                q[:, start : start + count], keys, values, valid
            )
            del keys, values, valid
        return output

    def attention(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        batch, rows, heads, dim = query.shape
        tiles, size = self._valid.shape

        def tile(x: torch.Tensor) -> torch.Tensor:
            return x.transpose(1, 2).index_select(2, self._rows).reshape(-1, tiles, size, dim)

        def pool(x: torch.Tensor) -> torch.Tensor:
            return x.masked_fill(~self._valid[..., None], 0).sum(2, dtype=torch.float32) / self._sizes[:, None]

        q, k, v = tile(query), tile(key), tile(value)
        scores = pool(q) @ pool(k).transpose(-2, -1) / dim**0.5
        fine = self._fine(q, k, v, scores)
        coarse = (scores.softmax(-1) @ pool(v)).to(fine.dtype)
        fine.addcmul_(coarse.unsqueeze(2), tile(gate))
        live = fine.flatten(1, 2).index_select(1, self._inverse).view(batch, heads, -1, dim)
        return F.pad(live.transpose(1, 2), (0, 0, 0, 0, 0, rows - live.size(2)))

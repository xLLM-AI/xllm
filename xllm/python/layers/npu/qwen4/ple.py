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

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from xllm.python import distributed
from xllm.python.layers.npu.qwen3_5.gdn_metadata import (
    GdnDecodeMetadata,
    GdnDummyMetadata,
    GdnMetadata,
    GdnPrefillMetadata,
)
from xllm.python.layers.npu.qwen4.hyper_connection import StreamNorm
from xllm.python.model_executor.forward_context import get_execution_context
from xllm.python.model_loader import ScopedWeightLoader

if TYPE_CHECKING:
    from xllm.python.models.qwen4 import Qwen4Config


@dataclass(frozen=True, slots=True)
class PleBatch:
    windows: torch.Tensor
    read: torch.Tensor
    write: torch.Tensor
    empty: torch.Tensor
    prefill: tuple[torch.Tensor, torch.Tensor] | None


class PleHistory:
    def __init__(self, cfg: Qwen4Config, conv: torch.Tensor) -> None:
        self.cfg = cfg
        self.conv_steps = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
        self.lags = torch.arange(self.conv_steps, -1, -1, device=conv.device)
        self.token_cache = self.lags.new_full((conv.size(0), cfg.ngram_size - 1), cfg.eos_token_id)

    def prepare(self, tokens: torch.Tensor) -> PleBatch | None:
        meta = get_execution_context(GdnMetadata)
        if isinstance(meta, GdnDecodeMetadata):
            read = write = meta.state_indices.long().clamp_min(0)
        elif isinstance(meta, GdnPrefillMetadata):
            read = meta.conv_read_indices[0].long().clamp_min(0)
            write = meta.conv_write_indices[0].long().clamp_min(0)
        elif isinstance(meta, GdnDummyMetadata):
            return None
        else:
            raise TypeError("PLE requires prefill or decode state indices")
        empty = read == 0
        history = self.token_cache.index_select(0, read).masked_fill_(empty[:, None], self.cfg.eos_token_id)
        tokens = tokens.long()
        prefill = None
        if isinstance(meta, GdnDecodeMetadata):
            windows = torch.cat((history, tokens[:, None]), dim=1)
            next_tokens = windows[:, 1:]
        else:
            offsets = meta.cu_seqlens.long()
            token = torch.arange(tokens.numel(), device=tokens.device)
            request = torch.bucketize(token, offsets[1:], right=True)
            local = token - offsets[request]
            request_ordinal = request + 1
            history_len = history.size(1)
            lag = self.lags[-history_len - 1 :]
            indices = torch.where(
                local[:, None] >= lag,
                (token + history.numel())[:, None],
                (request_ordinal * history_len + local)[:, None],
            )
            windows = torch.cat((history.flatten(), tokens))[indices - lag]
            next_tokens = windows[offsets[1:] - 1, 1:]
            prefix_size = read.numel() * self.conv_steps
            lag = self.lags[: -1 : self.cfg.ngram_size, None]
            taps = torch.where(local >= lag, token + prefix_size, request_ordinal * self.conv_steps + local) - lag
            lag = self.lags[:-1]
            ends = offsets[1:, None]
            prefix = torch.arange(self.conv_steps, prefix_size + 1, self.conv_steps, device=tokens.device)[:, None]
            lengths = ends - offsets[:-1, None]
            history_indices = torch.where(lengths >= lag, ends + prefix_size, prefix + lengths) - lag
            prefill = taps, history_indices
        self.token_cache.index_copy_(0, write, next_tokens)
        for shift in range(2, self.cfg.ngram_size):
            windows[:, -1 - shift].masked_fill_(windows[:, -shift] == self.cfg.eos_token_id, self.cfg.eos_token_id)
        return PleBatch(windows, read, write, empty, prefill)


class Qwen4PLE(nn.Module):
    offsets: torch.Tensor
    sizes: torch.Tensor
    multipliers: torch.Tensor

    def __init__(self, cfg: Qwen4Config, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        stream_dim = cfg.hc_count * cfg.hidden_size
        self.proj = nn.Linear(
            cfg.ple_embed_dim, stream_dim + cfg.hidden_size, bias=False, dtype=cfg.dtype, device=device
        )
        self.norm_key = StreamNorm(cfg, device)
        self.norm_query = StreamNorm(cfg, device)
        self.norm_conv = StreamNorm(cfg, device)
        self.taps = nn.Parameter(
            torch.empty(cfg.ple_conv_kernel_size, stream_dim, device=device, dtype=torch.float32), requires_grad=False
        )
        self.register_buffer(
            "offsets", torch.empty((cfg.ngram_size - 1) * cfg.heads_per_ngram, device=device, dtype=torch.long)
        )
        self.register_buffer("sizes", torch.empty_like(self.offsets))
        self.register_buffer("multipliers", torch.empty(cfg.ngram_size, device=device, dtype=torch.long))
        self.table: nn.Parameter
        self.conv_cache: torch.Tensor

    def bind_cache(self, history: PleHistory) -> None:
        capacity = history.token_cache.size(0)
        if not hasattr(self, "conv_cache") or self.conv_cache.size(0) != capacity:
            self.conv_cache = self.proj.weight.new_zeros((capacity, history.conv_steps, self.taps.size(1)))

    def load_weights(self, state: ScopedWeightLoader) -> None:
        cfg = self.cfg
        state.load_fused(self.proj.weight, ["key_proj.weight", "value_proj.weight"], "proj.weight", 0, 1)
        self.norm_key.load_weights(state, "norm_key.weight")
        self.norm_query.load_weights(state, "norm_query.weight")
        self.norm_conv.load_weights(state, "norm_conv.weight")
        state.load_tensor(self.taps.T.unsqueeze(1), "conv1d.weight")
        source = state.with_prefix("ple_embedding.")
        source.copy(self.multipliers, source.get_tensor("layer_multipliers").flip(0), "layer_multipliers")
        source.load_tensor(self.sizes, "ngram_heads_vocab_sizes")
        source.load_tensor(self.offsets, "ngram_heads_offsets")
        parts = cfg.split_ngram_parts // cfg.tp_size
        for part in range(parts):
            name = f"ngram_embedding.shard_{cfg.tp_rank * parts + part}.weight"
            shard = source.get_tensor(name)
            if part == 0:
                dim = cfg.ple_embed_dim // self.offsets.numel()
                table = self.proj.weight.new_empty((parts, shard.size(0), dim))
            source.copy(table[part], shard, name)
        self.table = nn.Parameter(table.flatten(0, 1), requires_grad=False)
        self.offsets.sub_(cfg.tp_rank * self.table.size(0))

    def _lookup(self, windows: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        weighted = windows * self.multipliers
        hashes = [weighted[:, -1] ^ weighted[:, -2]]
        for shift in range(3, cfg.ngram_size + 1):
            hashes.append(hashes[-1] ^ weighted[:, -shift])
        indices = torch.stack(hashes, dim=1).unsqueeze(-1).remainder(self.sizes.view(-1, cfg.heads_per_ngram))
        indices = indices.flatten(1).add_(self.offsets).flatten()
        if cfg.tp_size == 1:
            return self.table.index_select(0, indices).view(-1, cfg.ple_embed_dim)
        local_indices = indices.clamp(0, self.table.size(0) - 1)
        values = self.table.index_select(0, local_indices)
        values.masked_fill_((local_indices != indices)[:, None], 0)
        distributed.tp_all_reduce(values)
        return values.view(-1, cfg.ple_embed_dim)

    def forward(self, streams: torch.Tensor, batch: PleBatch) -> torch.Tensor:
        past = self.conv_cache.index_select(0, batch.read).masked_fill_(batch.empty[:, None, None], 0)
        projection: torch.Tensor = self.proj(self._lookup(batch.windows))
        hidden_size = streams.size(-1)
        key, value = projection[:, :-hidden_size], projection[:, -hidden_size:]
        dot = (self.norm_key(key.view_as(streams)).float() * self.norm_query(streams).float()).sum(-1)
        score = dot.mul_(hidden_size**-0.5)
        gate = score.sign().mul_(score.abs_().clamp_min_(1e-6).sqrt_()).sigmoid_().to(streams.dtype)
        gated: torch.Tensor = value[:, None, :] * gate.unsqueeze(-1)
        current: torch.Tensor = self.norm_conv(gated).flatten(1)
        if batch.prefill is None:
            joined = torch.cat((past, current[:, None]), dim=1)
            output = (joined[:, :: self.cfg.ngram_size].float() * self.taps).sum(1)
            updated = joined[:, 1:]
        else:
            taps, history_indices = batch.prefill
            source = torch.cat((past.flatten(0, 1), current))
            output = current.float() * self.taps[-1]
            for index, weight in zip(taps, self.taps[:-1]):
                output.addcmul_(source.index_select(0, index).float(), weight)
            updated = source[history_indices]
        self.conv_cache.index_copy_(0, batch.write, updated)
        return streams + (gated + F.silu(output.to(streams.dtype)).view_as(streams))

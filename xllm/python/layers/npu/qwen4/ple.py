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


class Qwen4PLE(nn.Module):
    """Sharded n-gram lookup and dilated convolution indexed by GDN state slots."""

    offsets: torch.Tensor
    sizes: torch.Tensor
    multipliers: torch.Tensor

    def __init__(self, cfg: Qwen4Config, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        stream_dim = cfg.hc_count * cfg.hidden_size
        self.history = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
        self.proj = nn.Linear(
            cfg.ple_embed_dim, stream_dim + cfg.hidden_size, bias=False, dtype=cfg.dtype, device=device
        )
        self.norm_key = StreamNorm(cfg, device)
        self.norm_query = StreamNorm(cfg, device)
        self.norm_conv = StreamNorm(cfg, device)
        self.conv = nn.Parameter(torch.empty(stream_dim, 1, cfg.ple_conv_kernel_size, device=device, dtype=cfg.dtype))
        self.register_buffer(
            "offsets", torch.empty((cfg.ngram_size - 1) * cfg.heads_per_ngram, device=device, dtype=torch.long)
        )
        self.register_buffer("sizes", torch.empty_like(self.offsets))
        self.register_buffer("multipliers", torch.empty(cfg.ngram_size, device=device, dtype=torch.long))
        self.table: torch.Tensor
        self.token_cache: torch.Tensor
        self.conv_cache: torch.Tensor

    def bind_cache(self, capacity: int) -> None:
        if hasattr(self, "token_cache"):
            return
        self.token_cache = self.offsets.new_full((capacity, self.cfg.ngram_size - 1), self.cfg.eos_token_id)
        self.conv_cache = self.conv.new_zeros((capacity, self.history, self.conv.size(0)))

    def load_weights(self, state: ScopedWeightLoader) -> None:
        cfg = self.cfg
        state.load_fused(self.proj.weight, ["key_proj.weight", "value_proj.weight"], "proj.weight", 0, 1)
        self.norm_key.load_weights(state, "norm_key.weight")
        self.norm_query.load_weights(state, "norm_query.weight")
        self.norm_conv.load_weights(state, "norm_conv.weight")
        state.load_tensor(self.conv, "conv1d.weight")
        source = state.with_prefix("ple_embedding.")
        source.load_tensor(self.multipliers, "layer_multipliers")
        source.load_tensor(self.sizes, "ngram_heads_vocab_sizes")
        source.load_tensor(self.offsets, "ngram_heads_offsets")
        parts = cfg.split_ngram_parts // cfg.tp_size
        for part in range(parts):
            name = f"ngram_embedding.shard_{cfg.tp_rank * parts + part}.weight"
            shard = source.get_tensor(name)
            if part == 0:
                dim = cfg.ple_embed_dim // self.offsets.numel()
                self.table = self.proj.weight.new_empty((parts, shard.size(0), dim))
            source.copy(self.table[part], shard, name)
        self.table = self.table.flatten(0, 1)

    def _lookup(self, windows: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        mixed = windows[:, -1] * self.multipliers[0]
        hashes: list[torch.Tensor] = []
        eos = cfg.eos_token_id
        reset = torch.zeros_like(mixed, dtype=torch.bool)
        for shift in range(1, cfg.ngram_size):
            previous = windows[:, -1 - shift].masked_fill(reset, eos)
            reset = previous == eos
            mixed = mixed ^ (previous * self.multipliers[shift])
            hashes.append(mixed)
        indices: torch.Tensor = torch.stack(hashes, dim=1).repeat_interleave(cfg.heads_per_ngram, dim=1)
        indices = (indices.remainder(self.sizes) + self.offsets).flatten()
        local_vocab_size = self.table.size(0)
        local = indices - cfg.tp_rank * local_vocab_size
        values = self.table.index_select(0, local.clamp(0, local_vocab_size - 1))
        if cfg.tp_size > 1:
            values.masked_fill_(((local < 0) | (local >= local_vocab_size)).unsqueeze(-1), 0)
            distributed.tp_all_reduce(values)
        return values.view(-1, cfg.ple_embed_dim)

    def _windows(
        self, tokens: torch.Tensor, read: torch.Tensor, write: torch.Tensor, offsets: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        past = self.token_cache.index_select(0, read).masked_fill_((read == 0)[:, None], self.cfg.eos_token_id)
        if offsets is None:
            windows = torch.cat((past, tokens[:, None]), dim=1)
            self.token_cache.index_copy_(0, write, windows[:, 1:])
            return windows, None
        # Prefix each packed request with its own history, keeping all gathers on device.
        token = torch.arange(tokens.numel(), device=tokens.device)
        request = torch.bucketize(token, offsets[1:], right=True)
        local = token - offsets[request]
        history_size = past.size(1)
        lag = torch.arange(history_size, -1, -1, device=tokens.device)
        indices = torch.where(
            local[:, None] >= lag,
            token[:, None] - lag + past.numel(),
            (request[:, None] + 1) * history_size + local[:, None] - lag,
        )
        windows = torch.cat((past.flatten(), tokens))[indices]
        self.token_cache.index_copy_(0, write, windows[offsets[1:] - 1, 1:])
        return windows, local

    def forward(self, streams: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        meta = get_execution_context(GdnMetadata)
        if isinstance(meta, GdnDummyMetadata):
            return streams
        if isinstance(meta, GdnPrefillMetadata):
            read, write = meta.conv_read_indices[0], meta.conv_write_indices[0]
            offsets = meta.cu_seqlens.long()
        elif isinstance(meta, GdnDecodeMetadata):
            read = write = meta.state_indices
            offsets = None
        else:
            raise RuntimeError("PLE requires prefill or decode state indices")
        read, write = read.long().clamp_min(0), write.long().clamp_min(0)
        windows, local = self._windows(tokens.long(), read, write, offsets)
        projection: torch.Tensor = self.proj(self._lookup(windows))
        key, value = projection[:, : self.conv.size(0)], projection[:, self.conv.size(0) :]
        dot = (self.norm_key(key.view_as(streams)).float() * self.norm_query(streams).float()).sum(-1)
        score = dot * (streams.size(-1) ** -0.5)
        gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid().to(streams.dtype)
        gated: torch.Tensor = value[:, None, :] * gate.unsqueeze(-1)
        current: torch.Tensor = self.norm_conv(gated).flatten(1)
        past = self.conv_cache.index_select(0, read).masked_fill_((read == 0)[:, None, None], 0)
        taps = self.conv[:, 0].T.float()
        if local is None:
            joined = torch.cat((past, current[:, None]), dim=1)
            output = (joined[:, :: self.cfg.ngram_size].float() * taps).sum(1)
            updated = joined[:, 1:]
        else:
            assert offsets is not None
            token = torch.arange(tokens.numel(), device=tokens.device)
            request = torch.bucketize(token, offsets[1:], right=True)
            source = torch.cat((past.flatten(0, 1), current))
            start = (request + 1) * self.history + local
            output = current.float() * taps[-1]
            for i, weight in enumerate(taps[:-1]):
                tap_lag = self.history - i * self.cfg.ngram_size
                index = torch.where(local >= tap_lag, token + past.size(0) * self.history - tap_lag, start - tap_lag)
                output.addcmul_(source.index_select(0, index).float(), weight)
            lag = torch.arange(self.history, 0, -1, device=tokens.device)
            ends = offsets[1:, None]
            prefix = torch.arange(1, past.size(0) + 1, device=tokens.device)[:, None] * self.history
            lengths = ends - offsets[:-1, None]
            updated = source[
                torch.where(lengths >= lag, ends + past.size(0) * self.history - lag, prefix + lengths - lag)
            ]
        self.conv_cache.index_copy_(0, write, updated)
        return streams + (gated + F.silu(output.to(streams.dtype)).view_as(streams))

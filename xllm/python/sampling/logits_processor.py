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

import sys
from functools import lru_cache
from typing import Any

import torch
from xllm_kernel.ops.sampling import TOP_K_TOP_P, top_k_top_p


@lru_cache(maxsize=8)
def _bitmask_indices(vocab: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.arange(vocab, device=device)
    return tokens // 32, tokens % 32


def apply_penalties(logits: torch.Tensor, params: dict[str, Any], history: torch.Tensor | None = None) -> None:
    if "logits_bias" in params:
        logits.add_(params["logits_bias"][:, None])
    if "unique_token_ids" not in params:
        return
    ids = params["unique_token_ids"]
    counts = params.get("unique_token_counts")
    lengths = params.get("unique_token_ids_lens")
    repeated = None
    if lengths is not None:
        factor = params["repetition_penalties"][:, None, None]
        repeated = (torch.arange(ids.size(1), device=ids.device) < lengths[:, None]) & ids.ge(0)
    present = counts.gt(0) if counts is not None else None
    prefix = params.get("prefix_tokens")
    if prefix is not None or history is not None:
        start = ids.size(1)
        ids = torch.cat([part for part in (ids, prefix, history) if part is not None], 1)
        valid = ids[:, start:].ge(0)
        if repeated is not None:
            repeated = torch.cat((repeated, valid), 1)
        if present is not None:
            present = torch.cat((present, valid), 1)
            counts = torch.cat((counts, valid.to(counts.dtype)), 1)
        for i in range(start, ids.size(1)):
            matches = ids[:, :i] == ids[:, i : i + 1]
            if repeated is not None:
                repeated[:, i] &= ~(matches & repeated[:, :i]).any(-1)
            if present is not None:
                present[:, i] &= ~(matches & present[:, :i]).any(-1)

    indices = ids.clamp_min(0)
    if present is not None:
        penalty = counts * params["frequency_penalties"][:, None] + present * params["presence_penalties"][:, None]
        penalty = -penalty.to(logits.dtype)
    steps = history.size(1) + 1 if history is not None else 1
    for step in range(steps):
        end = ids.size(1) - steps + 1 + step
        step_logits = logits[:, step : step + 1] if history is not None else logits
        index = indices[:, None, :end].expand(-1, step_logits.size(1), -1)
        if repeated is not None:
            scores = step_logits.gather(-1, index)
            delta = torch.where(scores < 0, scores * factor, scores / factor) - scores
            delta.masked_fill_(~repeated[:, None, :end] | ~scores.isfinite(), 0)
            step_logits.scatter_add_(-1, index, delta.to(logits.dtype))
        if present is not None:
            step_logits.scatter_add_(-1, index, penalty[:, None, :end].expand_as(index))


def mask_stop_tokens(logits: torch.Tensor, params: dict[str, Any], offset: int = 0) -> None:
    ids = params["min_token_ids"] - offset if offset else params["min_token_ids"]
    vocab = logits.size(-1)
    columns = torch.arange(logits.size(1), device=logits.device)
    active = params["min_tokens_remaining"][:, None] > columns
    blocked = active[:, :, None] & ((ids >= 0) & (ids < vocab))[:, None]
    indices = ids.clamp(0, vocab - 1)[:, None].expand_as(blocked)
    logits.scatter_add_(-1, indices, logits.new_zeros(blocked.shape).masked_fill_(blocked, -torch.inf))


def apply_temperature(scores: torch.Tensor, params: dict[str, Any]) -> None:
    if "temperatures" in params:
        t = params["temperatures"]
        if "do_sample" in params:
            t = torch.where(params["do_sample"], t, 1)
        scores.div_(t.view(-1, *([1] * (scores.ndim - 1))))


def process_logits(logits: torch.Tensor, params: dict[str, Any], history: torch.Tensor | None = None) -> None:
    batch, num_positions, vocab = logits.shape
    apply_penalties(logits, params, history)
    if "bad_words" in params:
        words = params["bad_words"]
        ids = words[:, None, :, -1]
        matches = ids.ge(0)
        suffix = params["bad_word_suffix"]
        if width := suffix.size(1):
            windows = suffix[:, None] if history is None else torch.cat((suffix, history), 1).unfold(1, width, 1)
            prefix = words[:, None, :, :-1]
            matches = matches & (prefix == windows[:, :, None]).logical_or_(prefix < 0).all(-1)
        blocked = logits.new_zeros(matches.shape).masked_fill_(matches, -torch.inf)
        indices = ids.clamp_min(0).expand(-1, num_positions, -1)
        logits.scatter_add_(-1, indices, blocked.expand_as(indices))
    if "min_token_ids" in params:
        mask_stop_tokens(logits, params)
    if "filter_bitmask" in params:
        bits = params["filter_bitmask"].view(batch, -1, params["filter_bitmask"].size(-1))
        runtime = sys.modules.get("xllm_runtime")
        if runtime is not None and logits.is_contiguous():
            mask = bits.expand(-1, num_positions, -1).reshape(-1, bits.size(-1)).contiguous()
            runtime.apply_token_bitmask_inplace(logits.view(-1, vocab), mask)
        else:
            words, shifts = _bitmask_indices(vocab, logits.device)
            logits.masked_fill_(((bits.index_select(-1, words) >> shifts) & 1) == 0, -torch.inf)
    apply_temperature(logits, params)
    if "min_p" in params:
        cutoff = logits.amax(-1, keepdim=True) + params["min_p"].float().log()[:, None, None]
        logits.masked_fill_(logits < cutoff, -torch.inf)
    k, p = params.get("top_k"), params.get("top_p")
    if k is None and p is None:
        return
    if k is not None:
        k = k.masked_fill(k <= 0, vocab).clamp_max_(vocab)
        if p is not None and logits.device.type == "npu" and TOP_K_TOP_P.prepared is not None:
            k = k.int()
            if num_positions > 1:
                k, p = k.repeat_interleave(num_positions), p.repeat_interleave(num_positions)
            scores = logits.contiguous()
            top_k_top_p(scores.view(-1, vocab), k, p)
            if scores is not logits:
                logits.copy_(scores)
            return
    values, ids = logits.sort(-1)
    if k is not None:
        cutoff = values.gather(-1, (vocab - k.long())[:, None, None].expand(-1, num_positions, 1))
        if p is None:
            logits.masked_fill_(logits < cutoff, -torch.inf)
            return
        values.masked_fill_(values < cutoff, -torch.inf)
    remove = values.softmax(-1, dtype=torch.float32).cumsum(-1) <= 1 - params["top_p"].float()[:, None, None]
    remove[..., -1] = False
    values.masked_fill_(remove, -torch.inf)
    logits.scatter_(-1, ids, values)

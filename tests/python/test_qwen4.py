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

from types import SimpleNamespace
from typing import cast

import torch

from xllm.python.layers.npu.qwen4.attention import _select_tokens
from xllm.python.layers.npu.qwen4.ple import Qwen4PLE
from xllm.python.models.qwen4 import Qwen4Config


def test_sparse_groups_respect_causal_boundary_and_keep_partial_tail() -> None:
    scores = torch.tensor([[1.0, 3.0, 9.0]]).repeat(4, 1)
    indices, valid = _select_tokens(scores, torch.tensor([2, 7, 8, 11]), ratio=4, budget=4)
    token_lists = [sorted(tokens[mask].tolist()) for tokens, mask in zip(indices, valid, strict=True)]
    assert token_lists == [list(range(2)), list(range(7)), list(range(4, 8)), list(range(4, 11))]


def test_packed_ple_history_follows_state_slots_across_chunk_and_decode() -> None:
    cfg = SimpleNamespace(
        hc_count=2,
        hidden_size=4,
        ple_conv_kernel_size=4,
        ngram_size=3,
        ple_embed_dim=8,
        heads_per_ngram=2,
        rms_norm_eps=1e-6,
        eos_token_id=99,
        dtype=torch.float32,
    )
    ple = Qwen4PLE(cast("Qwen4Config", cfg), torch.device("cpu"))
    ple.bind_cache(4)
    ple._windows(torch.tensor([1, 2, 3, 4]), torch.tensor([0, 0]), torch.tensor([1, 2]), torch.tensor([0, 3, 4]))
    chunk, _ = ple._windows(
        torch.tensor([5, 6, 7]), torch.tensor([2, 1]), torch.tensor([3, 2]), torch.tensor([0, 1, 3])
    )
    assert chunk.tolist() == [[99, 4, 5], [2, 3, 6], [3, 6, 7]]
    slots = torch.tensor([2, 3, 0])
    ple._windows(torch.tensor([8, 9, 0]), slots, slots, None)
    windows, _ = ple._windows(torch.tensor([10, 11, 12]), slots, slots, None)
    assert windows.tolist() == [[7, 8, 10], [5, 9, 11], [99, 99, 12]]

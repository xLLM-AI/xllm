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


import pytest

from xllm.python.models.deepseek_v4 import (
    _find_checkpoint_key,
    _require_checkpoint_key,
)


class _KeySet:
    def __init__(self, *keys: str) -> None:
        self.keys = set(keys)

    def has(self, name: str) -> bool:
        return name in self.keys


def test_checkpoint_key_resolution_preserves_candidate_order() -> None:
    loader = _KeySet("model.head.weight", "head.weight")

    assert _find_checkpoint_key(loader, ("lm_head.weight", "model.head.weight", "head.weight")) == "model.head.weight"


def test_required_checkpoint_key_reports_all_supported_names() -> None:
    candidates = (
        "lm_head.weight",
        "model.head.weight",
        "head.weight",
    )
    with pytest.raises(KeyError, match=r"lm_head\.weight, model\.head\.weight, head\.weight"):
        _require_checkpoint_key(_KeySet(), candidates, "output head")

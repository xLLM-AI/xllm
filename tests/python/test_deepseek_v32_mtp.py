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

from unittest.mock import patch

import pytest
import torch

pytest.importorskip("torch_npu")

from xllm.python.models import deepseek_v32_mtp


@pytest.fixture
def draft() -> deepseek_v32_mtp.DeepseekV32MtpForCausalLM:
    return deepseek_v32_mtp.DeepseekV32MtpForCausalLM(
        {
            "hidden_size": 4,
            "n_heads": 1,
            "n_layers": 1,
            "vocab_size": 16,
            "intermediate_size": 8,
            "q_lora_rank": 4,
            "kv_lora_rank": 2,
            "qk_nope_head_dim": 2,
            "qk_rope_head_dim": 4,
            "v_head_dim": 2,
            "index_topk": 0,
            "max_position_embeddings": 8,
            "original_max_position_embeddings": 8,
            "dtype": torch.float32,
        },
        {},
        torch.device("cpu"),
    )


def test_mtp_constructor_defers_shared_target_modules(draft: deepseek_v32_mtp.DeepseekV32MtpForCausalLM) -> None:
    assert draft.lm_head is None
    assert draft.model.embed_tokens is None


def test_mtp_load_rejects_missing_required_weights(draft: deepseek_v32_mtp.DeepseekV32MtpForCausalLM) -> None:
    with (
        patch.object(draft, "load_decoder_weights"),
        pytest.raises(KeyError, match=r"eh_proj\.weight"),
    ):
        draft.load_weights([])

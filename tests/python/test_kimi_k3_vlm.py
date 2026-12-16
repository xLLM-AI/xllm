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

"""Kimi components using the mainline Python VLM executor contract."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from xllm.python.models.base import PyModelBase
from xllm.python.models.kimi_k3 import KimiK3ForConditionalGeneration


class _TextModel(PyModelBase):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 8)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)


@pytest.fixture
def vlm() -> KimiK3ForConditionalGeneration:
    config = {
        "device": "cpu",
        "dtype": "float32",
        "vision_config": {
            "patch_size": 2,
            "in_chans": 3,
            "vt_hidden_size": 4,
            "vt_intermediate_size": 8,
            "vt_num_attention_heads": 2,
            "vt_num_hidden_layers": 1,
            "qkv_hidden_size": 8,
            "init_pos_emb_height": 2,
            "init_pos_emb_width": 2,
            "init_pos_emb_time": 2,
            "merge_kernel_size": [2, 2],
            "mm_hidden_size": 4,
            "text_hidden_size": 8,
        },
    }
    model = KimiK3ForConditionalGeneration(config, {}, torch.device("cpu"), language_model=_TextModel())
    for parameter in model.parameters():
        nn.init.uniform_(parameter, -0.1, 0.1)
    return model


def test_vlm_encode_and_merge_preserves_text_rows(vlm: KimiK3ForConditionalGeneration) -> None:
    pixels = torch.randn(8, 3, 2, 2)
    encoded = vlm.encode(pixels, torch.tensor([[2, 2, 2]]))
    assert isinstance(encoded, torch.Tensor)
    assert encoded.shape == (1, 8)
    tokens = torch.tensor([1, 2, 3, 4])
    text = vlm.language_model.get_input_embeddings(tokens)
    mask = torch.tensor([False, True, False, False])
    merged = vlm.get_input_embeddings(tokens, encoded, image_mask=mask).input_embedding
    torch.testing.assert_close(merged[mask], encoded)
    torch.testing.assert_close(merged[~mask], text[~mask])


def test_chunk_mask_places_identical_media_pad_tokens_independently(
    vlm: KimiK3ForConditionalGeneration,
) -> None:
    # The C++ gather visitor owns positions: image/video use the same pad ID.
    # Replacing by token ID would also overwrite the unselected placeholder.
    tokens = torch.tensor([3, 3, 3])
    image = torch.randn(1, 8)
    mask = torch.tensor([False, True, False])
    text = vlm.language_model.get_input_embeddings(tokens)
    merged = vlm.get_input_embeddings(tokens, image, image_mask=mask).input_embedding
    torch.testing.assert_close(merged[1], image[0])
    torch.testing.assert_close(merged[[0, 2]], text[[0, 2]])


def test_encode_concatenates_temporal_chunks_and_media_in_order(vlm: KimiK3ForConditionalGeneration) -> None:
    grids = torch.tensor([[2, 2, 2], [1, 2, 2]])
    pixels = torch.randn(12, 3, 2, 2)
    expected = torch.cat(vlm.vision_model(pixels, grids), dim=0)
    torch.testing.assert_close(vlm.encode(pixels, grids), expected)


def test_item_masks_preserve_video_before_image_order(vlm: KimiK3ForConditionalGeneration) -> None:
    tokens = torch.tensor([3, 3, 3])
    image = torch.full((1, 8), 14.0)
    video = torch.full((1, 8), 27.0)
    text = vlm.language_model.get_input_embeddings(tokens)
    merged = vlm.get_input_embeddings(
        tokens,
        image,
        video,
        image_mask=torch.tensor([False, True, False]),
        video_mask=torch.tensor([True, False, False]),
    ).input_embedding
    torch.testing.assert_close(merged[0], video[0])
    torch.testing.assert_close(merged[1], image[0])
    torch.testing.assert_close(merged[2], text[2])


def test_empty_chunk_mask_needs_no_encoder_rows(vlm: KimiK3ForConditionalGeneration) -> None:
    tokens = torch.tensor([3, 3])
    expected = vlm.language_model.get_input_embeddings(tokens)
    actual = vlm.get_input_embeddings(tokens, image_mask=torch.zeros(2, dtype=torch.bool)).input_embedding
    torch.testing.assert_close(actual, expected)

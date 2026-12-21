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


"""Numerical coverage for the H3-Image worker against the unsharded Diffusers models."""

from pathlib import Path

import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3ImageTransformer2DModel
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import build_image_packed_sequence
from safetensors import safe_open
from torch.nn import functional as F

from xllm_omni.python.dit.models.transformers import minimax_h3
from xllm_omni.python.dit.models.transformers.minimax_h3 import MiniMaxH3ImageDenoiser, PackedLayout
from xllm_omni.python.dit.models.vaes.minimax_h3_image import MiniMaxH3ImageVAE
from xllm_omni.python.dit.models.vaes.minimax_h3_vae import TileParallel
from xllm_omni.python.dit.parallel import SequenceParallel, TensorParallel


def _cpu_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, live_rows: int | None, *_: object
) -> torch.Tensor:
    # Replace only the NPU attention primitive. The packed worker pads sequences
    # to 64 rows, and the live queries must not attend to that padding.
    qkv = (tensor[:, :live_rows].transpose(1, 2) for tensor in (query, key, value))
    output = F.scaled_dot_product_attention(*qkv)
    return F.pad(output, (0, 0, 0, query.size(1) - output.size(2))).transpose(1, 2)


@pytest.mark.parametrize("references", [[], [(4, 6), (6, 4)]])
@torch.no_grad()
def test_pdd_steps_match_diffusers(
    references: list[tuple[int, int]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(minimax_h3, "_apply_attention", _cpu_attention)
    torch.manual_seed(123)
    reference = MiniMaxH3ImageTransformer2DModel(
        num_attention_heads=4,
        attention_head_dim=32,
        hidden_size=64,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=128,
        freq_dim=32,
        time_embed_hidden_dim=64,
        time_embed_dim=32,
        rope_freq_dim=4,
    ).eval()
    for name, module in reference.named_children():
        if name not in reference._keep_in_fp32_modules:
            module.to(torch.bfloat16)
    reference.save_pretrained(tmp_path)
    identity = torch.nn.Identity()
    tp = TensorParallel(0, 1, identity, identity)
    sp = SequenceParallel(0, 1, identity, lambda tensor, _: tensor)
    with safe_open(next(tmp_path.glob("*.safetensors")), framework="pt") as shard:
        denoiser = MiniMaxH3ImageDenoiser(str(tmp_path), [shard], torch.device("cpu"), tp, sp)
    steps = torch.tensor([0.0, 0.032, 0.112, 0.25, 0.467, 0.768])
    denoiser.prepare_timesteps(steps, 0.999)
    text_tags = torch.ones(11, dtype=torch.long)
    if references:
        text_tags[2:7] = 0
    positions, tags, images, text, anchors = build_image_packed_sequence(text_tags, references, 8, 10, (1, 2, 2), 0)
    layout = PackedLayout(
        positions.float(),
        tags,
        images,
        images[:0],
        text,
        None,
        num_condition_video_rows=anchors,
        text_audio_video_order=True,
    )
    prompt = torch.randn(1, len(text), 5120, dtype=torch.bfloat16)
    conditioning = denoiser.prepare_conditioning(prompt, layout)
    latents = torch.randn(1, len(images), 96)
    for step, time in enumerate(steps):
        times = time.expand_as(tags).clone()
        times[images[:anchors]] = 0.999
        unique, indices = torch.unique(times, return_inverse=True)
        expected = reference(
            hidden_states=latents,
            encoder_hidden_states=prompt,
            timestep=unique,
            timestep_indices=indices,
            token_tags=tags,
            position_ids=layout.positions,
            image_indices=images,
            text_indices=text,
            pdd_step_index=step,
            return_dict=False,
        )[0]
        actual = denoiser(latents, step, conditioning)
        torch.testing.assert_close(actual, expected[:, anchors:], rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_batched_vae_preserves_overlapping_tiles() -> None:
    torch.manual_seed(456)
    reference = AutoencoderKLMiniMaxH3Image(
        block_out_channels=(8, 8, 8, 8, 8, 8),
        norm_num_groups=4,
        layers_per_block=1,
        decoder_num_layers=2,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=32,
    ).eval()
    vae = MiniMaxH3ImageVAE.from_config(reference.config).eval()
    vae.load_state_dict(reference.state_dict())
    vae._tiles = TileParallel(0, 1, torch.nn.Identity())
    pixels = torch.randn(1, 3, 352, 480)
    expected = reference.encode(pixels).latent_dist.mode()
    actual = vae.encode(pixels).latent_dist.mode()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(vae.decode(actual).sample, reference.decode(expected).sample, atol=1e-5, rtol=1e-4)

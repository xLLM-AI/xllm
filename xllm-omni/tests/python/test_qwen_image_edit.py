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

import os
from pathlib import Path

import pytest
import torch
from diffusers import (
    AutoencoderKLQwenImage,
    FlowMatchEulerDiscreteScheduler,
    QwenImageEditPipeline,
    QwenImageEditPlusPipeline,
    QwenImageTransformer2DModel,
)
from PIL import Image
from safetensors import safe_open

from xllm_omni.python.dit.registry import get_pipeline_class


def _unexpected_collective(*args: object) -> torch.Tensor:
    raise AssertionError("Single-rank Qwen Image Edit must not call collectives")


@pytest.mark.skipif(os.environ.get("XLLM_TEST_NPU") != "1", reason="requires an idle NPU")
@pytest.mark.parametrize("plus", [False, True])
@torch.no_grad()
def test_edit_matches_diffusers(tmp_path: Path, plus: bool) -> None:
    torch.manual_seed(42)
    device = torch.device("npu:0")
    dtype = torch.bfloat16
    pipeline_type = QwenImageEditPlusPipeline if plus else QwenImageEditPipeline
    transformer = QwenImageTransformer2DModel(
        num_layers=2, num_attention_heads=2, attention_head_dim=128, zero_cond_t=plus
    ).eval()
    vae = AutoencoderKLQwenImage(base_dim=8, num_res_blocks=1).eval()
    scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, shift_terminal=0.02)
    transformer.save_pretrained(tmp_path / "transformer")
    vae.save_pretrained(tmp_path / "vae")
    scheduler.save_pretrained(tmp_path / "scheduler")
    reference = pipeline_type(
        processor=None,
        tokenizer=None,
        text_encoder=None,
        transformer=transformer.to(device, dtype),
        vae=vae.to(device, dtype),
        scheduler=scheduler,
    )
    reference.set_progress_bar_config(disable=True)
    sizes = [(64, 96), (96, 64)] if plus else [(64, 96)]
    pixels = [torch.randint(256, (height, width, 3), dtype=torch.uint8) for height, width in sizes]
    images = [Image.fromarray(image.numpy()) for image in pixels]
    prompt = torch.randn(1, 17, 3584, device=device, dtype=dtype)
    negative = torch.randn(1, 9, 3584, device=device, dtype=dtype) if plus else None
    generation = dict(
        height=64, width=96, num_images_per_prompt=1, num_inference_steps=2, true_cfg_scale=4.0 if plus else 1.0
    )
    expected = reference(
        image=images if plus else images[0],
        prompt_embeds=prompt,
        negative_prompt_embeds=negative,
        generator=torch.Generator().manual_seed(0),
        output_type="pt",
        **generation,
    ).images

    pipeline = get_pipeline_class(pipeline_type.__name__)(
        str(device), True, 0, 1, 0, 1, 0, 1, *([_unexpected_collective] * 5)
    )
    # Precomputed embeddings let this test run without the 7B text encoder.
    pipeline._components.update(tokenizer=None, processor=None, text_encoder=None)
    for name in ("transformer", "vae"):
        path = tmp_path / name
        with safe_open(path / "diffusion_pytorch_model.safetensors", framework="pt") as shard:
            pipeline.load_component(name, str(path), [shard])
    pipeline.load_component("scheduler", str(tmp_path / "scheduler"), [])
    tensors = [("prompt_embed", prompt, {})]
    if negative is not None:
        tensors.append(("negative_prompt_embed", negative, {}))
    batch = dict(
        generation_params=dict(**generation, seed=0),
        prompts=[],
        negative_prompts=[],
        tensor_sources=tensors,
        media_sources=[("image", "image", image.permute(2, 0, 1).unsqueeze(0).to(device), {}) for image in pixels],
    )
    single_step, _ = pipeline.forward(
        dict(batch, generation_params=dict(batch["generation_params"], num_inference_steps=1))
    )
    assert torch.isfinite(single_step[0]).all()
    outputs, audio = pipeline.forward(batch)
    assert not audio
    assert len(outputs) == 1
    torch.testing.assert_close(outputs[0], expected, rtol=0, atol=0.01)

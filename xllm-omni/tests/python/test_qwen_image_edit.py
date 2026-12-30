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
import weakref
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from diffusers import (
    AutoencoderKLQwenImage,
    FlowMatchEulerDiscreteScheduler,
    QwenImageEditPipeline,
    QwenImageEditPlusPipeline,
    QwenImageTransformer2DModel,
)
from PIL import Image
from safetensors import safe_open

from xllm_omni.python.dit.models.transformers.qwen_image import QwenImageTransformer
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


@torch.no_grad()
def test_edit_plus_sp_overlap(distributed_world: None) -> None:
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    size = dist.get_world_size()
    events: list[str] = []

    def gather(tensor: torch.Tensor) -> torch.Tensor:
        parts = [torch.empty_like(tensor) for _ in range(size)]
        dist.all_gather(parts, tensor)
        return torch.cat(parts, dim=1)

    def start(tensor: torch.Tensor, scatter_heads: bool) -> Callable[[], torch.Tensor]:
        scatter, concat = (2, 1) if scatter_heads else (1, 2)
        send = torch.stack(tensor.chunk(size, dim=scatter))
        received = torch.empty_like(send)
        work = dist.all_to_all_single(received, send, async_op=True)

        def finish() -> torch.Tensor:
            nonlocal send
            work.wait()
            del send
            return torch.cat(received.unbind(), dim=concat)

        return finish

    def exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
        if scatter_heads:
            events.append("sync_qkv")
        return start(tensor, scatter_heads)()

    def async_exchange(tensor: torch.Tensor, scatter_heads: bool) -> Callable[[], torch.Tensor]:
        assert tensor.size(1) == (padded // size if scatter_heads else padded)
        finish = start(tensor, scatter_heads)
        phase = "qkv" if scatter_heads else "restore"
        events.append(f"start_{phase}")

        def wait() -> torch.Tensor:
            events.append(f"wait_{phase}")
            return finish()

        if scatter_heads:
            # The native wait callback retains the original packed receive buffer.
            weakref.finalize(wait, events.append, "release_qkv")
        return wait

    pipeline = get_pipeline_class("QwenImageEditPlusPipeline")(
        str(device),
        True,
        0,
        1,
        dist.get_rank(),
        size,
        0,
        1,
        _unexpected_collective,
        _unexpected_collective,
        gather,
        exchange,
        _unexpected_collective,
        sp_exchange_async=async_exchange,
    )
    torch.manual_seed(42)
    model = QwenImageTransformer(num_layers=2, num_attention_heads=size, attention_head_dim=128, zero_cond_t=True)
    model = model.eval().to(device=device, dtype=torch.bfloat16)
    # Both streams need independent padding. One shard spans the target/reference boundary.
    shapes = [(1, 3, 5), (1, 2, 5)]
    latent = torch.randn(1, 25, 64).to(device, torch.bfloat16)
    padded = latent.size(1) + (-latent.size(1) % size)
    prompt = torch.randn(1, 7, 3584).to(device, torch.bfloat16)
    timestep = torch.tensor([0.7], device=device, dtype=torch.bfloat16)
    model._sp = replace(pipeline._sp, async_exchange=None)
    condition = model.prepare_condition(prompt, shapes)
    expected = model(latent, timestep, condition)
    events.clear()
    model._sp = pipeline._sp
    for block in model.transformer_blocks:
        block.txt_mod.register_forward_hook(lambda *_: events.append("txt_mod"))
        block.attn.add_v_proj.register_forward_hook(lambda *_: events.append("add_v_proj"))
        block.attn.to_add_out.register_forward_hook(lambda *_: events.append("to_add_out"))
    actual = model(latent, timestep, condition)
    assert events == [
        "start_qkv",
        "txt_mod",
        "add_v_proj",
        "wait_qkv",
        "release_qkv",
        "sync_qkv",
        "start_restore",
        "to_add_out",
        "wait_restore",
    ] * len(model.transformer_blocks)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

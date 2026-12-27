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

"""Check Wan VAE precision, spatial parallelism and NPU upsampling."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from diffusers import AutoencoderKLWan
from safetensors import safe_open

from xllm_omni.python.dit.models.vaes.wan_vae import WanVAEParallel, load_vae
from xllm_omni.python.dit.pipelines.wan_i2v import WanI2VPipeline


def _make_pipeline(decode_dtype: str | None = None) -> WanI2VPipeline:
    def identity(x: torch.Tensor, _reverse: bool = False) -> torch.Tensor:
        return x

    options = {} if decode_dtype is None else {"vae_decode_dtype": decode_dtype}
    return WanI2VPipeline("cpu", True, 0, 1, 0, 1, 0, 1, identity, identity, identity, identity, identity, **options)


@pytest.mark.parametrize(
    ("decode_dtype", "expected"), [(None, torch.float32), ("fp32", torch.float32), ("bf16", torch.bfloat16)]
)
def test_pipeline_loads_vae_precision(tmp_path: Path, decode_dtype: str | None, expected: torch.dtype) -> None:
    with torch.random.fork_rng(devices=[]):
        model = AutoencoderKLWan(base_dim=4, z_dim=2, num_res_blocks=1)
        model.save_pretrained(tmp_path)
    pipeline = _make_pipeline(decode_dtype)
    with safe_open(tmp_path / "diffusion_pytorch_model.safetensors", framework="pt") as weights:
        pipeline.load_component("vae", str(tmp_path), [weights])

    vae = pipeline._components["vae"]
    for module in (vae.encoder, vae.quant_conv):
        assert {parameter.dtype for parameter in module.parameters()} == {torch.float32}
    for module in (vae.post_quant_conv, vae.decoder):
        assert {parameter.dtype for parameter in module.parameters()} == {expected}


def test_pipeline_rejects_invalid_vae_precision() -> None:
    with pytest.raises(ValueError, match="vae_decode_dtype.*fp16.*fp32 or bf16"):
        _make_pipeline("fp16")


@contextmanager
def _spatial_group(rank: int, path: Path) -> Iterator[WanVAEParallel]:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(path / "gloo").as_uri(), rank=rank, world_size=3, timeout=timedelta(seconds=45)
    )

    def gather(x: torch.Tensor) -> torch.Tensor:
        result = x.new_empty((dist.get_world_size(), *x.shape))
        dist.all_gather_into_tensor(result.flatten(0, 1), x)
        return result

    try:
        yield WanVAEParallel(rank, dist.get_world_size(), gather)
    finally:
        dist.destroy_process_group()


@torch.no_grad()
def _compare_image_condition(path: Path, reference: AutoencoderKLWan, group: WanVAEParallel | None) -> None:
    with safe_open(path / "diffusion_pytorch_model.safetensors", framework="pt") as weights:
        vae = load_vae(str(path), [weights], torch.device("cpu"), group)

    # Four latent rows split 2/1/1. Only the last rank owns the nonzero tail pixel.
    video = torch.zeros(1, 3, 125, 32, 24)
    video[:, :, 0].normal_(generator=torch.Generator().manual_seed(42))
    local_height = (16, 8, 8)[group.rank] if group is not None else 32
    tolerance = 1e-5 if group is not None else 0
    input_heights = []
    output_calls = []
    vae.encoder.conv_in.register_forward_pre_hook(lambda module, args: input_heights.append(args[0].size(-2)))
    vae.encoder.conv_out.register_forward_pre_hook(lambda module, args: output_calls.append(1))
    cases = ((117, 0, 30, 30), (121, 0, 7, 30), (125, 0, 7, 30), (121, 1, 31, 31), (125, 1, 32, 32))
    for frames, last_pixel, prefix_count, output_count in cases:
        input_heights.clear()
        output_calls.clear()
        sample = video[:, :, :frames].clone()
        sample[0, -1, -1, -1, -1] = last_pixel
        expected = reference.encode(sample).latent_dist.parameters
        actual = vae.encode(sample).latent_dist.parameters
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        assert input_heights == [local_height] * prefix_count
        assert len(output_calls) == output_count


def _compare_spatial_image_condition(rank: int, path: Path) -> None:
    with _spatial_group(rank, path) as group:
        _compare_image_condition(path, AutoencoderKLWan.from_pretrained(path), group)


@pytest.mark.parametrize("spatial", [False, True])
def test_image_condition_reuses_only_the_zero_tail(tmp_path: Path, spatial: bool) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        reference = AutoencoderKLWan(base_dim=4, z_dim=2).eval()
        reference.save_pretrained(tmp_path)
    if spatial:
        torch.multiprocessing.spawn(_compare_spatial_image_condition, args=(tmp_path,), nprocs=3)
    else:
        _compare_image_condition(tmp_path, reference, None)


@torch.no_grad()
def _compare_vae(rank: int, path: Path, decode_dtype: torch.dtype) -> None:
    with _spatial_group(rank, path) as group:
        with safe_open(path / "diffusion_pytorch_model.safetensors", framework="pt") as weights:
            serial = load_vae(str(path), [weights], torch.device("cpu"), decode_dtype=decode_dtype)
            spatial = load_vae(str(path), [weights], torch.device("cpu"), group, decode_dtype=decode_dtype)

        # Diffusers uses vae.dtype for the conditioning video.
        assert spatial.dtype == torch.float32
        assert spatial.post_quant_conv.weight.dtype == decode_dtype

        heights: set[int] = set()

        def record_height(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            heights.add(args[0].size(-2))

        # Matching outputs alone would also pass if each rank ran the full VAE.
        spatial.encoder.register_forward_pre_hook(record_height)
        spatial.decoder.up_blocks[0].register_forward_pre_hook(record_height)
        generator = torch.Generator().manual_seed(7)
        ratio = serial.spatial_compression_ratio
        # Cover both outer boundaries, an interior rank, and uneven heights.
        # The third chunk needs both cached frames from preceding chunks.
        for height, stripes in ((3, (1, 1, 1)), (6, (2, 2, 2)), (7, (3, 2, 2)), (8, (3, 3, 2))):
            local_height = stripes[rank]
            heights.clear()
            video = torch.randn(1, 3, 9, height * ratio, 40, generator=generator)
            expected = serial.encode(video).latent_dist.parameters
            actual = spatial.encode(video).latent_dist.parameters
            assert heights == {local_height * ratio}
            assert actual.dtype == torch.float32
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

            heights.clear()
            latent = torch.randn(1, 2, 3, height, 5, generator=generator)
            expected = serial.decode(latent).sample
            actual = spatial.decode(latent, return_dict=False)[0]
            assert heights == {local_height}
            assert actual.dtype == decode_dtype
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

        for height in (49, 54):
            with pytest.raises(ValueError, match="spatial compression ratio"):
                spatial.encode(torch.zeros(1, 3, 1, height, 40))
        with pytest.raises(ValueError, match="smaller than vae_size"):
            spatial.encode(torch.zeros(1, 3, 1, 16, 40))

        spatial.enable_tiling(tile_sample_min_height=32)
        with pytest.raises(ValueError, match="spatial encoding cannot be combined with Diffusers VAE tiling"):
            spatial.encode(torch.zeros(1, 3, 1, 48, 40))

        with pytest.raises(ValueError, match="global attention only in the middle blocks"):
            load_vae(str(path / "attention"), [], torch.device("cpu"), group)


@pytest.mark.parametrize("decode_dtype", [torch.float32, torch.bfloat16])
def test_spatial_vae_matches_serial(tmp_path: Path, decode_dtype: torch.dtype) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = AutoencoderKLWan(base_dim=4, z_dim=2, num_res_blocks=1)
        model.save_pretrained(tmp_path)
        model.register_to_config(attn_scales=[1.0])
        model.save_config(tmp_path / "attention")
    torch.multiprocessing.spawn(_compare_vae, args=(tmp_path, decode_dtype), nprocs=3)


@pytest.mark.skipif(os.environ.get("XLLM_TEST_NPU") != "1", reason="requires an idle NPU")
def test_bf16_decoder_upsampling_matches_diffusers(tmp_path: Path) -> None:
    with torch.random.fork_rng(devices=[]):
        model = AutoencoderKLWan(base_dim=4, z_dim=2, num_res_blocks=1)
        model.save_pretrained(tmp_path)
    device = torch.device("npu:0")
    with safe_open(tmp_path / "diffusion_pytorch_model.safetensors", framework="pt") as weights:
        vae = load_vae(str(tmp_path), [weights], device, decode_dtype=torch.bfloat16)

    # Exercise odd and even stripe heights, including the first temporal chunk.
    upsamplers = [(name, layer) for name, layer in vae.decoder.named_modules() if isinstance(layer, torch.nn.Upsample)]
    assert len(upsamplers) == 3
    for name, layer in upsamplers:
        assert layer.mode == "nearest"
        reference = model.decoder.get_submodule(name)
        for frames, height in ((1, 23), (4, 22)):
            pixels = torch.arange(frames * height * 160, device=device).reshape(frames, 1, height, 160).bfloat16()
            torch.testing.assert_close(layer(pixels), reference(pixels), rtol=0, atol=0)

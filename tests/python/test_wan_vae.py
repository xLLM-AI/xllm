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

"""Compare spatial Wan encoding and decoding against the same weights on one CPU rank."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from diffusers import AutoencoderKLWan
from safetensors import safe_open

from xllm.python.dit.models.vaes.wan_vae import WanVAEParallel, load_vae


@torch.no_grad()
def _compare_vae(rank: int, path: Path) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(path / "gloo").as_uri(), rank=rank, world_size=3, timeout=timedelta(seconds=45)
    )
    try:

        def gather(x: torch.Tensor) -> torch.Tensor:
            result = x.new_empty((dist.get_world_size(), *x.shape))
            dist.all_gather_into_tensor(result.flatten(0, 1), x)
            return result

        group = WanVAEParallel(rank, dist.get_world_size(), gather)
        with safe_open(path / "diffusion_pytorch_model.safetensors", framework="pt") as weights:
            serial = load_vae(str(path), [weights], torch.device("cpu"))
            spatial = load_vae(str(path), [weights], torch.device("cpu"), group)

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
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

            heights.clear()
            latent = torch.randn(1, 2, 3, height, 5, generator=generator)
            expected = serial.decode(latent).sample
            actual = spatial.decode(latent, return_dict=False)[0]
            assert heights == {local_height}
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
    finally:
        dist.destroy_process_group()


def test_spatial_vae_matches_serial(tmp_path: Path) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = AutoencoderKLWan(base_dim=4, z_dim=2, num_res_blocks=1)
        model.save_pretrained(tmp_path)
        model.register_to_config(attn_scales=[1.0])
        model.save_config(tmp_path / "attention")
    torch.multiprocessing.spawn(_compare_vae, args=(tmp_path,), nprocs=3)

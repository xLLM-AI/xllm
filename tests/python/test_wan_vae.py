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

"""Compare spatial Wan decoding against the same weights on one CPU rank."""

from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from diffusers import AutoencoderKLWan
from safetensors import safe_open

from xllm.python.dit.models.vaes.wan_vae import WanVAEParallel, load_vae


@torch.no_grad()
def _decode(rank: int, path: Path) -> None:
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

        heights: list[int] = []

        def record_height(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            heights.append(args[0].size(-2))

        spatial.decoder.up_blocks[0].register_forward_pre_hook(record_height)
        generator = torch.Generator().manual_seed(7)
        # Cover both outer boundaries, an interior rank, and uneven heights.
        # The third chunk needs both cached frames from preceding chunks.
        for height in (6, 7):
            heights.clear()
            latent = torch.randn(1, 2, 3, height, 5, generator=generator)
            expected = serial.decode(latent).sample
            actual = spatial.decode(latent, return_dict=False)[0]
            assert heights == [2 + int(height == 7 and rank == 0)] * 3
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    finally:
        dist.destroy_process_group()


def test_spatial_decode_matches_serial(tmp_path: Path) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        AutoencoderKLWan(base_dim=4, z_dim=2, num_res_blocks=1).save_pretrained(tmp_path)
    torch.multiprocessing.spawn(_decode, args=(tmp_path,), nprocs=3)

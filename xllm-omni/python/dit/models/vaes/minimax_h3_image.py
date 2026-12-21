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

from collections.abc import Sequence

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKLMiniMaxH3Image

from xllm_omni.python.dit.models.vaes.minimax_h3_vae import TileParallel
from xllm_omni.python.dit.parallel import StateDictShard, load_component_weights


class MiniMaxH3ImageVAE(AutoencoderKLMiniMaxH3Image):
    """Distribute the released overlapping tile grid over the VAE group."""

    _tiles: TileParallel

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        return self._run_tiles(x, decode=False)

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        return self._run_tiles(z, decode=True)

    def _run_tiles(self, values: torch.Tensor, *, decode: bool) -> torch.Tensor:
        ratio = self.spatial_compression_ratio
        scale = ratio if decode else 1
        y, heights, y_overlap = self._split_tiles(
            values.size(-2) * scale, self.tile_sample_min_height, self.tile_sample_min_overlap_height
        )
        x, widths, x_overlap = self._split_tiles(
            values.size(-1) * scale, self.tile_sample_min_width, self.tile_sample_min_overlap_width
        )
        tiles = [
            values[..., top // scale : (top + height) // scale, left // scale : (left + width) // scale]
            for top, height in zip(y, heights, strict=True)
            for left, width in zip(x, widths, strict=True)
        ]
        group = self._tiles
        distributed = len(tiles) >= group.size > 1
        local = tiles[group.rank :: group.size] if distributed else tiles
        outputs = []
        # The FP32 encoder retains the single-tile kernels. Decoder tiles are
        # independent batch elements, each with its own ViT register tokens.
        batch_size = 32 if decode else 1
        for start in range(0, len(local), batch_size):
            batch = torch.cat(local[start : start + batch_size])
            if decode:
                result = self.decoder(self.post_quant_conv(batch))
            else:
                result = self.quant_conv(self.encoder(batch[:, :, None]))[:, :, -1]
            outputs.extend(result.split(values.size(0)))
        if distributed:
            slots = (len(tiles) + group.size - 1) // group.size
            if len(outputs) < slots:
                outputs.append(torch.zeros_like(outputs[0]))
            gathered = group.gather(torch.stack(outputs))
            outputs = [gathered[i % group.size, i // group.size] for i in range(len(tiles))]
        if not decode:
            y_overlap = [length // ratio for length in y_overlap]
            x_overlap = [length // ratio for length in x_overlap]
        rows = [outputs[i : i + len(x)] for i in range(0, len(outputs), len(x))]
        return self._stitch_tiles(rows, y_overlap, x_overlap)


def load_image_vae(
    path: str, shards: Sequence[StateDictShard], device: torch.device, tiles: TileParallel
) -> MiniMaxH3ImageVAE:
    config = MiniMaxH3ImageVAE.load_config(path)
    with init_empty_weights(include_buffers=False):
        vae = MiniMaxH3ImageVAE.from_config(config)
    vae._tiles = tiles
    fp32_modules = set(vae._keep_in_fp32_modules)

    def weight_dtype(name: str) -> torch.dtype:
        return torch.float32 if fp32_modules.intersection(name.split(".")) else torch.bfloat16

    load_component_weights(vae, shards, device, weight_dtype)
    vae.decoder.rope.to(device)
    return vae

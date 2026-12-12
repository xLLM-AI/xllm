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
from diffusers import AutoencoderKLWan
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d, WanRMS_norm, patchify, unpatchify
from diffusers.models.autoencoders.vae import DecoderOutput
from torch.nn import functional as F

from xllm.python.dit.parallel import StateDictShard, load_component_weights


class _WanCausalConv3d(WanCausalConv3d):
    def __init__(self, convolution: WanCausalConv3d) -> None:
        width, _, height, _, temporal, _ = convolution._padding
        super().__init__(
            convolution.in_channels,
            convolution.out_channels,
            convolution.kernel_size,
            convolution.stride,
            padding=(temporal // 2, height, width),
        )
        self.padding = (0, height, width)
        self._temporal_padding = temporal

    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
        temporal_padding = self._temporal_padding
        if cache_x is not None and temporal_padding:
            x = torch.cat((cache_x.to(x.device), x), dim=2)
            temporal_padding -= cache_x.size(2)
        # PyTorch copies the full tensor when F.pad is called with all zeros.
        if temporal_padding:
            x = F.pad(x, (0, 0, 0, 0, temporal_padding, 0))
        return torch.nn.Conv3d.forward(self, x)


class _WanRMSNorm(WanRMS_norm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The Wan loader keeps VAE weights and activations in FP32. Retain the
        # two separate multiplications and their original rounding boundaries.
        normalized = F.normalize(x, dim=1 if self.channel_first else -1)
        output = normalized.mul_(self.scale).mul_(self.gamma)
        return output + self.bias if isinstance(self.bias, torch.Tensor) else output


class WanVAE(AutoencoderKLWan):
    """Keep causal chunks unchanged and materialize their output only once."""

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        _, _, frames, height, width = x.shape
        self.clear_cache()
        if self.config.patch_size is not None:
            x = patchify(x, patch_size=self.config.patch_size)
        if self.use_tiling and (width > self.tile_sample_min_width or height > self.tile_sample_min_height):
            return self.tiled_encode(x)

        chunks = []
        for index in range(1 + (frames - 1) // 4):
            self._enc_conv_idx = [0]
            begin = 0 if index == 0 else 1 + 4 * (index - 1)
            end = 1 + 4 * index
            chunks.append(self.encoder(x[:, :, begin:end], feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx))
        encoded = self.quant_conv(torch.cat(chunks, dim=2))
        self.clear_cache()
        return encoded

    def _decode(self, z: torch.Tensor, return_dict: bool = True) -> DecoderOutput | tuple[torch.Tensor]:
        _, _, frames, height, width = z.shape
        tile_height = self.tile_sample_min_height // self.spatial_compression_ratio
        tile_width = self.tile_sample_min_width // self.spatial_compression_ratio
        if self.use_tiling and (width > tile_width or height > tile_height):
            return self.tiled_decode(z, return_dict=return_dict)

        self.clear_cache()
        x = self.post_quant_conv(z)
        chunks = []
        for index in range(frames):
            self._conv_idx = [0]
            chunks.append(
                self.decoder(
                    x[:, :, index : index + 1],
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx,
                    first_chunk=index == 0,
                )
            )
        decoded = torch.cat(chunks, dim=2)
        if self.config.patch_size is not None:
            decoded = unpatchify(decoded, patch_size=self.config.patch_size)
        decoded = torch.clamp(decoded, min=-1.0, max=1.0)
        self.clear_cache()
        return DecoderOutput(sample=decoded) if return_dict else (decoded,)


def load_vae(path: str, shards: Sequence[StateDictShard], device: torch.device) -> WanVAE:
    config = WanVAE.load_config(path)
    with torch.device("meta"):
        model = WanVAE.from_config(config)
        for name, layer in model.named_modules():
            if isinstance(layer, WanCausalConv3d):
                model.set_submodule(name, _WanCausalConv3d(layer))
            elif isinstance(layer, WanRMS_norm):
                model.set_submodule(
                    name,
                    _WanRMSNorm(
                        layer.gamma.numel(),
                        channel_first=layer.channel_first,
                        images=layer.gamma.ndim == 3,
                        bias=isinstance(layer.bias, torch.Tensor),
                    ),
                )
    load_component_weights(model, shards, device, lambda _: torch.float32)
    return model

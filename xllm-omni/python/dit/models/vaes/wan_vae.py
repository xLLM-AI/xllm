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

from collections.abc import Callable, Sequence
from math import prod

import torch
from diffusers import AutoencoderKLWan
from diffusers.models.autoencoders.autoencoder_kl_wan import (
    WanCausalConv3d,
    WanRMS_norm,
    WanUpsample,
    patchify,
    unpatchify,
)
from diffusers.models.autoencoders.vae import DecoderOutput
from torch.nn import functional as F

from xllm_omni.python.dit.parallel import StateDictShard, load_component_weights

# CANN 9.3 on 910B changes channel reduction order on small planes.
# Wan's 96/192/384-channel reductions matched the full plane from 64K
# elements per channel onward, so keep the large activations sharded.
_MIN_LOCAL_NORM_ELEMENTS = 64 * 1024

# With a zero tail, the first stationary chunks of the standard I2V
# encoder end at frame 24 for the prefix and frame 116 for the output.
_I2V_PREFIX_CHUNKS = 7
_I2V_ENCODING_CHUNKS = 30


class WanVAEParallel:
    """Shard spatial convolutions along height around Wan's global attention."""

    def __init__(self, rank: int, size: int, gather: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self.rank = rank
        self.size = size
        self._gather = gather

    def set_height(self, height: int) -> None:
        if height < self.size:
            raise ValueError(f"Wan latent height {height} is smaller than vae_size {self.size}")
        self._height = height
        rows, self._remainder = divmod(height, self.size)
        self._start = self.rank * rows + min(self.rank, self._remainder)
        self._rows = rows + int(self.rank < self._remainder)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        # Align input stripes with latent rows through every stride-2 downsample.
        scale = x.size(-2) // self._height
        return x.narrow(-2, self._start * scale, self._rows * scale)

    def pad_to_full_height(self, x: torch.Tensor) -> tuple[torch.Tensor, slice]:
        # Norm and 1x1x1 projection do not mix rows. Restore their original
        # tiling and row offsets without communicating other ranks' features.
        scale = x.size(-2) // self._rows
        start = self._start * scale
        end = start + x.size(-2)
        return F.pad(x, (0, 0, start, self._height * scale - end)), slice(start, end)

    def add_halo(self, x: torch.Tensor) -> torch.Tensor:
        # A 3x3 spatial kernel needs one row on either side. Only the two
        # outer edges of the image see the convolution's original zero padding.
        rows = self._gather(torch.stack((x[..., :1, :], x[..., -1:, :])))
        top = rows[self.rank - 1, 1] if self.rank else torch.zeros_like(rows[0, 0])
        bottom = rows[self.rank + 1, 0] if self.rank + 1 < self.size else torch.zeros_like(rows[0, 0])
        return torch.cat((top, x, bottom), dim=-2)

    def fill_downsample_halo(
        self, _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], x: torch.Tensor
    ) -> None:
        # Wan pads only the right and bottom edges before stride-2 convolutions.
        # Replace the bottom padding at interior boundaries with the next stripe's first row.
        rows = self._gather(x[..., :1, :].contiguous())
        if self.rank + 1 < self.size:
            x[..., -1:, :].copy_(rows[self.rank + 1])

    def merge(self, x: torch.Tensor) -> torch.Tensor:
        # Ranks without an extra latent row need padding for the final
        # equal-size collective. Discard it before joining the stripes.
        if not self._remainder:
            return torch.cat(self._gather(x).unbind(), dim=-2)
        scale = x.size(-2) // self._rows
        if self.rank >= self._remainder:
            x = F.pad(x, (0, 0, 0, scale))
        parts = self._gather(x).unbind()
        return torch.cat([p if i < self._remainder else p[..., :-scale, :] for i, p in enumerate(parts)], dim=-2)


class _WanUpsampleConv2d(torch.nn.Conv2d):
    def __init__(self, convolution: torch.nn.Conv2d, parallel: WanVAEParallel) -> None:
        super().__init__(
            convolution.in_channels,
            convolution.out_channels,
            convolution.kernel_size,
            padding=(0, convolution.padding[1]),
        )
        self._parallel = parallel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(self._parallel.add_halo(x))


class _WanCausalConv3d(WanCausalConv3d):
    def __init__(self, convolution: WanCausalConv3d, parallel: WanVAEParallel | None = None) -> None:
        width, _, height, _, temporal, _ = convolution._padding
        super().__init__(
            convolution.in_channels,
            convolution.out_channels,
            convolution.kernel_size,
            convolution.stride,
            padding=(temporal // 2, height, width),
        )
        self._parallel = parallel
        self.padding = (0, 0 if parallel else height, width)
        self._temporal_padding = temporal

    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
        temporal_padding = self._temporal_padding
        if cache_x is not None and temporal_padding:
            x = torch.cat((cache_x.to(x.device), x), dim=2)
            temporal_padding -= cache_x.size(2)
        # PyTorch copies the full tensor when F.pad is called with all zeros.
        if temporal_padding:
            x = F.pad(x, (0, 0, 0, 0, temporal_padding, 0))
        if self._parallel is not None:
            if self.kernel_size == (1, 1, 1):
                # The residual projection changes accumulation order at 720p
                # when its height is reduced, even with FP32 activations.
                full, rows = self._parallel.pad_to_full_height(x)
                return torch.nn.Conv3d.forward(self, full)[..., rows, :].contiguous()
            if self.kernel_size[-2] > 1:
                # Include cached frames in the current chunk's halo exchange.
                x = self._parallel.add_halo(x)
        return torch.nn.Conv3d.forward(self, x)


class _WanRMSNorm(WanRMS_norm):
    def __init__(self, norm: WanRMS_norm, parallel: WanVAEParallel | None) -> None:
        super().__init__(
            norm.gamma.numel(),
            channel_first=norm.channel_first,
            images=norm.gamma.ndim == 3,
            bias=isinstance(norm.bias, torch.Tensor),
        )
        self._parallel = parallel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Match Diffusers' FP32 normalization and round back before scaling.
        dtype = x.dtype
        x = x.float()
        if self._parallel is not None and prod(x.shape[2:]) < _MIN_LOCAL_NORM_ELEMENTS:
            full, rows = self._parallel.pad_to_full_height(x)
            norm = full.norm(2, dim=1, keepdim=True)[..., rows, :].clamp_min_(1e-12)
            normalized = x / norm
        else:
            normalized = F.normalize(x, dim=1 if self.channel_first else -1)
        output = normalized.to(dtype).mul_(self.scale).mul_(self.gamma)
        return output + self.bias if isinstance(self.bias, torch.Tensor) else output


class WanVAE(AutoencoderKLWan):
    """Keep causal chunks unchanged and materialize their output only once."""

    parallel: WanVAEParallel | None = None

    def _can_reuse_zero_tail(self, x: torch.Tensor) -> bool:
        return (
            not self.training
            and not torch.is_grad_enabled()
            and self.config.patch_size is None
            and not self.config.is_residual
            and not self.config.attn_scales
            and self.config.num_res_blocks == 2
            and len(self.config.dim_mult) == 4
            and tuple(self.config.temperal_downsample) == (False, True, True)
            # Reduce contiguous planes before slicing to avoid copying the entire strided tail.
            and not x.flatten(3).any(dim=-1)[:, :, 1:].any().item()
        )

    def _encode_image_condition(self, x: torch.Tensor) -> list[torch.Tensor]:
        encoder = self.encoder
        # Two residual pairs and the first temporal downsample look back
        # 2 + 8 + 8 + 2 = 20 input frames. Chunk 6 ends at frames 22 and 24.
        prefix = encoder.down_blocks[:6]
        suffix = encoder.down_blocks[6:]
        chunks = []
        stationary = None
        output_history = None
        # Later stages add 16 + 4 + 32 + 32 + 8 frames for a total lookback of 112.
        for index in range(_I2V_ENCODING_CHUNKS):
            if stationary is None:
                end = 1 + 4 * index
                start = max(0, end - 4)
                history = x[:, :, max(0, start - 2) : start] if start else None
                states = encoder.conv_in(x[:, :, start:end], history)
                cursor = [0]
                for block in prefix:
                    states = block(states, feat_cache=self._enc_feat_map, feat_idx=cursor)
                suffix_start = cursor[0]
                if index + 1 == _I2V_PREFIX_CHUNKS:
                    stationary = states
                    # No later chunk reads the prefix history. Keep the suffix slot indices intact.
                    self._enc_feat_map[:suffix_start] = [None] * suffix_start
            else:
                states = stationary

            # Only the prefix is stationary. Advance the remaining causal caches
            # for every chunk, starting after the slots consumed by the prefix.
            cursor = [suffix_start]
            for block in suffix:
                states = block(states, feat_cache=self._enc_feat_map, feat_idx=cursor)
            states = encoder.mid_block(states, feat_cache=self._enc_feat_map, feat_idx=cursor)
            states = encoder.nonlinearity(encoder.norm_out(states))
            chunks.append(encoder.conv_out(states, output_history))
            output_history = states if output_history is None else torch.cat((output_history[:, :, -1:], states), dim=2)
        return chunks

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        _, _, frames, height, width = x.shape
        self.clear_cache()
        if self.config.patch_size is not None:
            x = patchify(x, patch_size=self.config.patch_size)
        if self.use_tiling and (width > self.tile_sample_min_width or height > self.tile_sample_min_height):
            if self.parallel is not None:
                raise ValueError("Wan spatial encoding cannot be combined with Diffusers VAE tiling")
            return self.tiled_encode(x)

        # Check the replicated input before splitting so all ranks run the same collectives.
        chunks_needed = 1 + (frames - 1) // 4
        reuse_tail = chunks_needed > _I2V_ENCODING_CHUNKS and self._can_reuse_zero_tail(x)
        if self.parallel is not None:
            latent_height, remainder = divmod(height, self.spatial_compression_ratio)
            if remainder:
                raise ValueError(
                    f"Wan spatial encoding requires input height {height} to be divisible by "
                    f"the spatial compression ratio {self.spatial_compression_ratio}"
                )
            self.parallel.set_height(latent_height)
            x = self.parallel.split(x)

        if reuse_tail:
            chunks = self._encode_image_condition(x)
            chunks.extend([chunks[-1]] * (chunks_needed - len(chunks)))
        else:
            chunks = []
            for index in range(chunks_needed):
                self._enc_conv_idx = [0]
                begin = 0 if index == 0 else 1 + 4 * (index - 1)
                end = 1 + 4 * index
                chunk = self.encoder(x[:, :, begin:end], feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx)
                chunks.append(chunk)
        encoded = self.quant_conv(torch.cat(chunks, dim=2))
        self.clear_cache()
        return encoded

    def _decode(self, z: torch.Tensor, return_dict: bool = True) -> DecoderOutput | tuple[torch.Tensor]:
        z = z.to(self.post_quant_conv.weight.dtype)
        _, _, frames, height, width = z.shape
        tile_height = self.tile_sample_min_height // self.spatial_compression_ratio
        tile_width = self.tile_sample_min_width // self.spatial_compression_ratio
        if self.use_tiling and (width > tile_width or height > tile_height):
            if self.parallel is not None:
                raise ValueError("Wan spatial decoding cannot be combined with Diffusers VAE tiling")
            return self.tiled_decode(z, return_dict=return_dict)

        if self.parallel is not None:
            self.parallel.set_height(height)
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
        if self.parallel is not None:
            decoded = self.parallel.merge(decoded)
        return DecoderOutput(sample=decoded) if return_dict else (decoded,)


def load_vae(
    path: str,
    shards: Sequence[StateDictShard],
    device: torch.device,
    parallel: WanVAEParallel | None = None,
    *,
    decode_dtype: torch.dtype = torch.float32,
) -> WanVAE:
    config = WanVAE.load_config(path)
    with torch.device("meta"):
        model = WanVAE.from_config(config)
        model.parallel = parallel
        if parallel is not None:
            if model.config.attn_scales:
                raise ValueError("Wan spatial parallelism requires global attention only in the middle blocks")
            model.encoder.mid_block.register_forward_pre_hook(lambda _, args: (parallel.merge(args[0]), *args[1:]))
            model.decoder.mid_block.register_forward_hook(lambda _module, _inputs, x: parallel.split(x).contiguous())
        for name, layer in model.named_modules():
            encoder = name.startswith(("encoder.conv_in", "encoder.down_blocks."))
            decoder = name.startswith(("decoder.up_blocks.", "decoder.norm_out", "decoder.conv_out"))
            spatial = parallel if encoder or decoder else None
            if isinstance(layer, WanCausalConv3d):
                model.set_submodule(name, _WanCausalConv3d(layer, spatial))
            elif (
                decoder
                and device.type == "npu"
                and decode_dtype == torch.bfloat16
                and isinstance(layer, WanUpsample)
                and layer.scale_factor == (2.0, 2.0)
                and layer.mode == "nearest-exact"
            ):
                # At exactly 2x both nearest modes select index i // 2. Avoid WanUpsample's FP32 round trip.
                model.set_submodule(name, torch.nn.Upsample(scale_factor=2.0, mode="nearest"))
            elif parallel and encoder and isinstance(layer, torch.nn.ZeroPad2d):
                layer.register_forward_hook(parallel.fill_downsample_halo)
            elif parallel and decoder and isinstance(layer, torch.nn.Conv2d):
                model.set_submodule(name, _WanUpsampleConv2d(layer, spatial))
            elif isinstance(layer, WanRMS_norm):
                model.set_submodule(name, _WanRMSNorm(layer, spatial))

    def _weight_dtype(name: str) -> torch.dtype:
        return decode_dtype if name.startswith(("post_quant_conv.", "decoder.")) else torch.float32

    load_component_weights(model, shards, device, _weight_dtype)
    return model

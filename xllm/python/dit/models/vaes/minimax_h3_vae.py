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

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from math import prod
from typing import Any

import torch
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoRotaryPosEmbed
from torch import nn

from xllm.python.dit.models.transformers.minimax_h3 import AUDIO_CHANNELS, ReferenceBlock
from xllm.python.dit.parallel import StateDictShard, TensorParallel, load_component_weights

_VIDEO_TILE_BATCH_SIZE = 2
_FP16_VIDEO_TILE_BATCH_SIZE = 4


@dataclass(frozen=True)
class TileParallel:
    rank: int
    size: int
    gather: Callable[[torch.Tensor], torch.Tensor]
    barrier: Callable[[], None] | None = None
    is_driver: bool = True


@contextmanager
def _tile_readiness(group: TileParallel, reference: torch.Tensor) -> Iterator[None]:
    """Have every VAE rank leave local tile work together, including on a TP2 failure."""
    error: BaseException | None = None
    try:
        yield
    except BaseException as exc:
        error = exc
    ready = reference.new_full((1,), int(error is None), dtype=torch.int32)
    if not group.gather(ready).all().item():
        if error is not None:
            raise error
        raise RuntimeError("MiniMax-H3 video VAE tile work failed on another rank")


def _fp32(_name: str) -> torch.dtype:
    return torch.float32


def _video_projection_dtype(name: str) -> torch.dtype:
    if name.startswith("decoder.transformer_blocks.") and (".attn.to_" in name or ".ff." in name):
        return torch.float16
    return torch.float32


class _StageReady:
    def __init__(self, stages: "_PartitionedBlocks", operation: str) -> None:
        self._stages = stages
        self._operation = operation

    def __call__(
        self, hidden_states: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        if not self._stages.vote(True, hidden_states):
            raise RuntimeError(f"MiniMax-H3 video VAE peer failed during {self._operation}")
        return hidden_states


class _StageBlocks:
    def __init__(
        self,
        stages: "_PartitionedBlocks",
        blocks: tuple[nn.Module, ...],
        run_local: bool,
        operation: str,
    ) -> None:
        self._stages = stages
        self._blocks = blocks
        self._run_local = run_local
        self._operation = operation

    def __call__(
        self, hidden_states: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        error: BaseException | None = None
        try:
            if self._run_local:
                for block in self._blocks:
                    hidden_states = block(hidden_states, rotary_emb)
            if not hidden_states.is_contiguous():
                raise RuntimeError("MiniMax-H3 video VAE decoder activations are not contiguous")
        except BaseException as exc:
            error = exc
        if self._stages.vote(error is None, hidden_states):
            return hidden_states
        if error is not None:
            raise error
        raise RuntimeError(f"MiniMax-H3 video VAE peer failed during {self._operation}")


class _StageBroadcast:
    def __init__(self, broadcast: Callable[[torch.Tensor, int], torch.Tensor], root: int) -> None:
        self._broadcast = broadcast
        self._root = root

    def __call__(
        self, hidden_states: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        return self._broadcast(hidden_states, self._root)


class _PartitionedBlocks(nn.ModuleDict):
    """Decoder block halves staged with the native peer handoff order."""

    def __init__(self, blocks: dict[str, nn.Module], group: TensorParallel) -> None:
        super().__init__(blocks)
        if group.size != 2 or group.broadcast is None:
            raise ValueError("MiniMax-H3 video VAE decoder partition requires a TP2 group")
        self._group = group
        self._stage_rank = group.rank
        self._local_blocks = tuple(self._modules.values())
        self._ready: torch.Tensor | None = None
        self._failed = False

    def set_ready(self, ready: torch.Tensor) -> None:
        self._ready = ready

    def reset_failure(self) -> None:
        self._failed = False

    @property
    def failed(self) -> bool:
        return self._failed

    def vote(self, succeeded: bool, hidden_states: torch.Tensor) -> bool:
        if self._ready is None:
            self._ready = hidden_states.new_empty((1,), dtype=torch.int32)
        self._ready.fill_(1 if succeeded else 0)
        self._ready = self._group.reduce(self._ready)
        all_succeeded = int(self._ready.item()) == self._group.size
        if not all_succeeded:
            self._failed = True
        return all_succeeded

    def run(self, operation: str, work: Callable[[], torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
        error: BaseException | None = None
        result: torch.Tensor | None = None
        try:
            result = work()
        except BaseException as exc:
            error = exc
        if not self.vote(error is None, reference):
            if error is not None:
                raise error
            raise RuntimeError(f"MiniMax-H3 video VAE peer failed during {operation}")
        return result

    def __iter__(self) -> Iterator[Callable[..., torch.Tensor]]:
        yield _StageReady(self, "decoder input preparation")
        for rank in range(2):
            yield _StageBlocks(self, self._local_blocks, self._stage_rank == rank, "decoder block partition")
            yield _StageBroadcast(self._group.broadcast, rank)


class _StagedDecoder(nn.Module):
    """Vote the decoder output stage without copying the Diffusers forward."""

    def __init__(self, decoder: nn.Module) -> None:
        super().__init__()
        self.decoder = decoder

    @property
    def _stages(self) -> "_PartitionedBlocks":
        return self.decoder.transformer_blocks

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        stages = self._stages
        stages.reset_failure()
        error: BaseException | None = None
        result: torch.Tensor | None = None
        try:
            result = self.decoder(hidden_states)
        except BaseException as exc:
            error = exc
        if not stages.failed:
            if not stages.vote(error is None, hidden_states):
                if error is not None:
                    raise error
                raise RuntimeError("MiniMax-H3 video VAE peer failed during decoder execution")
        if error is not None:
            raise error
        return result


def _unbatched_reference_media(tensor: torch.Tensor, dim: int, description: str) -> torch.Tensor:
    if tensor.dim() == dim:
        if tensor.size(0) != 1:
            raise ValueError(f"MiniMax-H3 {description} batch size must be 1")
        return tensor[0]
    if tensor.dim() == dim - 1:
        return tensor
    raise ValueError(f"MiniMax-H3 {description} must have {dim} dimensions")


def _unbatch_reference_image(tensor: torch.Tensor) -> torch.Tensor:
    image = _unbatched_reference_media(tensor, 4, "reference image")
    if image.dim() != 3 or image.size(0) != 3:
        raise ValueError("MiniMax-H3 reference image must be [3, H, W]")
    return image


def _unbatch_reference_video(tensor: torch.Tensor) -> torch.Tensor:
    video = _unbatched_reference_media(tensor, 5, "reference video")
    if video.dim() != 4 or video.size(1) != 3 or video.size(0) <= 0:
        raise ValueError("MiniMax-H3 reference video must be [T, 3, H, W] with T > 0")
    return video


def _unbatch_reference_audio(tensor: torch.Tensor, channels: int) -> torch.Tensor:
    audio = _unbatched_reference_media(tensor, 3, "reference audio")
    if audio.dim() != 2 or audio.size(0) != channels:
        raise ValueError(f"MiniMax-H3 reference audio must be [{channels}, S]")
    return audio


class MiniMaxH3VideoDecoder(AutoencoderKLMiniMaxH3):
    _tile_parallel: TileParallel
    _decode_fp16: bool
    _decoder_partition: TensorParallel | None

    @property
    def _decoder_stages(self) -> "_PartitionedBlocks | None":
        decoder = self.decoder.decoder if isinstance(self.decoder, _StagedDecoder) else self.decoder
        blocks = decoder.transformer_blocks
        return blocks if isinstance(blocks, _PartitionedBlocks) else None

    def _spatial_tiles(
        self, latent: torch.Tensor
    ) -> tuple[tuple[list[int], list[int], list[int]], tuple[list[int], list[int], list[int]]]:
        ratio = self.spatial_compression_ratio
        height, width = (size * ratio for size in latent.shape[-2:])
        return (
            self._split_tiles(height, self.tile_sample_min_height, self.tile_sample_min_overlap_height),
            self._split_tiles(width, self.tile_sample_min_width, self.tile_sample_min_overlap_width),
        )

    def _decode_clip(self, latent: torch.Tensor) -> torch.Tensor:
        ratio = self.spatial_compression_ratio
        (y_starts, y_lengths, y_overlaps), (x_starts, x_lengths, x_overlaps) = self._spatial_tiles(latent)
        cols = len(x_starts)
        count = len(y_starts) * cols

        def get_tile(index: int) -> torch.Tensor:
            row, col = divmod(index, cols)
            y, x = y_starts[row] // ratio, x_starts[col] // ratio
            return latent[..., y : y + y_lengths[row] // ratio, x : x + x_lengths[col] // ratio]

        def decode_tile(index: int) -> torch.Tensor:
            tile = get_tile(index)
            stages = self._decoder_stages
            if stages is None:
                post_quant = self.post_quant_conv(tile.contiguous())
            else:
                post_quant = stages.run("tile input preparation", lambda: self.post_quant_conv(tile.contiguous()), tile)
            return self.decoder(post_quant)

        group = self._tile_parallel
        partition = self._decoder_partition
        packed: torch.Tensor | None = None
        if partition is not None and group.barrier is not None:
            group.barrier()
        with _tile_readiness(group, latent) if partition is not None else nullcontext():
            if group.size == 1 or count < group.size:
                decoded = [decode_tile(index) for index in range(count)]
            else:
                if partition is None:
                    indices = tuple(range(group.rank, count, group.size))
                    local = []
                    # Tiles in one clip have the same spatial shape and decode independently.
                    batch_size = _FP16_VIDEO_TILE_BATCH_SIZE if self._decode_fp16 else _VIDEO_TILE_BATCH_SIZE
                    for start in range(0, len(indices), batch_size):
                        batch = indices[start : start + batch_size]
                        if len(batch) == 1:
                            local.append(decode_tile(batch[0]))
                            continue
                        tiles = torch.cat([get_tile(index) for index in batch], dim=0)
                        output = self.decoder(self.post_quant_conv(tiles))
                        local.extend(output.split(latent.size(0)))
                else:
                    # Both peers decode the pair's tiles in order and keep their own.
                    pair_begin = group.rank - partition.rank
                    local = []
                    for start in range(pair_begin, count, group.size):
                        for index in range(start, min(start + 2, count)):
                            tile = decode_tile(index)
                            if index % group.size == group.rank:
                                local.append(tile)
                slots = (count + group.size - 1) // group.size
                local.extend(torch.zeros_like(local[0]) for _ in range(slots - len(local)))
                packed = torch.stack(local)
        if packed is not None:
            gathered = group.gather(packed)
        with _tile_readiness(group, latent) if partition is not None else nullcontext():
            if not group.is_driver:
                # Diffusers still walks the temporal chunks on every rank.
                tile = packed[0] if packed is not None else decoded[0]
                return tile.new_empty((*tile.shape[:-2], 0, 0))
            if packed is not None:
                decoded = [gathered[index % group.size, index // group.size] for index in range(count)]
            rows = [decoded[index : index + cols] for index in range(0, count, cols)]
            return self._stitch_tiles(rows, y_overlaps, x_overlaps)

    def decode_pixels(self, latents: torch.Tensor, *, packed_rgb24: bool = False) -> torch.Tensor | None:
        group = self._tile_parallel
        if not group.is_driver and self._decoder_partition is None:
            (y_starts, _, _), (x_starts, _, _) = self._spatial_tiles(latents)
            if group.size == 1 or len(y_starts) * len(x_starts) < group.size:
                return None

        mean = latents.new_tensor(self.config.latents_mean).view(1, -1, 1, 1, 1)
        std = latents.new_tensor(self.config.latents_std).view(1, -1, 1, 1, 1)
        latents = latents * std + mean
        autocast = (
            torch.autocast(device_type=latents.device.type, dtype=torch.float16) if self._decode_fp16 else nullcontext()
        )
        with autocast:
            decoded = self.decode(latents, return_dict=False)[0]
        if not group.is_driver:
            return None
        pixel_mean = decoded.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
        pixel_std = decoded.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
        pixels = decoded.mul_(pixel_std).add_(pixel_mean).clamp_(0, 1)
        if packed_rgb24:
            # Quantize before interleaving so the transpose moves RGB bytes.
            return pixels.mul_(255.0).to(torch.uint8).permute(0, 2, 3, 4, 1).contiguous()
        return pixels.permute(0, 2, 1, 3, 4).contiguous()

    def encode_reference_condition(self, pixels: torch.Tensor, seed: int = 42) -> torch.Tensor:
        mean = pixels.new_tensor(self.config.latents_mean, dtype=torch.float32).view(1, -1, 1, 1, 1)
        std = pixels.new_tensor(self.config.latents_std, dtype=torch.float32).view(1, -1, 1, 1, 1)
        pixel_mean = pixels.new_tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1, 1)
        pixel_std = pixels.new_tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1, 1)
        normalized = (pixels.to(torch.float32).div(255.0) - pixel_mean) / pixel_std
        posterior = self.encode(normalized, return_dict=False)[0]
        generator = torch.Generator(device="cpu").manual_seed(seed)
        latent = posterior.sample(generator=generator).to(torch.float16).to(torch.float32)
        return (latent - mean) / std


def _partition_decoder_blocks(decoder: nn.Module, group: TensorParallel) -> None:
    blocks = decoder.transformer_blocks
    layers = len(blocks)
    split = layers // 2
    begin = split if group.rank == 1 else 0
    end = split if group.rank == 0 else layers
    decoder.transformer_blocks = _PartitionedBlocks({str(index): blocks[index] for index in range(begin, end)}, group)


def load_video_decoder(
    path: str,
    shards: Sequence[StateDictShard],
    device: torch.device,
    group: TileParallel,
    *,
    with_encoder: bool = False,
    encoder_on_cpu: bool = False,
    partition: TensorParallel | None = None,
    decode_fp16: bool = False,
) -> MiniMaxH3VideoDecoder:
    config = MiniMaxH3VideoDecoder.load_config(path)
    with torch.device("meta"):
        model = MiniMaxH3VideoDecoder.from_config(config)
    if not with_encoder:
        del model.encoder, model.quant_conv
    if partition is not None and partition.rank != group.rank % 2:
        raise ValueError("MiniMax-H3 video VAE decoder partition requires paired TP2 and VAE ranks")
    model._tile_parallel = group
    model._decode_fp16 = decode_fp16
    model._decoder_partition = partition
    stages: _PartitionedBlocks | None = None
    if partition is not None:
        _partition_decoder_blocks(model.decoder, partition)
        stages = model.decoder.transformer_blocks
    # These projections already use FP16 during autocast. Load them at compute precision.
    use_fp16_weights = decode_fp16 and device.type == "npu" and group.size == 4 and partition is None
    dtype_for = _video_projection_dtype if use_fp16_weights else _fp32
    cpu_weight_prefixes = ("encoder.", "quant_conv.") if encoder_on_cpu else ()
    load_component_weights(model, shards, device, dtype_for, cpu_weight_prefixes=cpu_weight_prefixes)
    if stages is not None:
        stages.set_ready(torch.ones((1,), dtype=torch.int32, device=device))
    head_dim = int(model.config.decoder_attention_head_dim * model.config.decoder_rope_dim_ratio)
    model.decoder.rope = MiniMaxH3VideoRotaryPosEmbed(head_dim, theta=model.config.decoder_rope_theta).to(device)
    model.set_attention_backend("_native_npu")
    if stages is not None:
        model.decoder = _StagedDecoder(model.decoder)
    return model


class MiniMaxH3AudioCodec(AutoencoderKLMiniMaxH3Audio):
    def encode_reference_rows(self, waveform: torch.Tensor) -> torch.Tensor:
        sample = waveform.to(torch.float32).unsqueeze(1)
        posterior = self.encode(sample, return_dict=False)[0]
        latent = posterior.mode().to(torch.float32)
        mean = latent.new_tensor(self.config.latents_mean, dtype=torch.float32).view(1, -1, 1)
        std = latent.new_tensor(self.config.latents_std, dtype=torch.float32).view(1, -1, 1)
        # Each DiT row contains all latent features at one stereo channel and time.
        return ((latent - mean) / std).transpose(1, 2).reshape(1, -1, latent.size(1)).contiguous()


@dataclass(frozen=True)
class AudioGeometry:
    sampling_rate: int
    hop_length: int
    latent_channels: int


@dataclass(frozen=True)
class _ReferenceData:
    blocks: tuple[ReferenceBlock, ...]
    video_latents: tuple[torch.Tensor, ...]
    audio_rows: tuple[torch.Tensor, ...]


def encode_reference_media(
    media_sources: Sequence[tuple[str, str, torch.Tensor, Mapping[str, Any]]],
    num_frames: int,
    fps: float,
    *,
    prepare_visual: Callable[[torch.Tensor, float | None, float, int], torch.Tensor],
    prepare_audio: Callable[[torch.Tensor, int, float], tuple[torch.Tensor, int]],
    video_encoder: MiniMaxH3VideoDecoder,
    audio_codec: MiniMaxH3AudioCodec | None,
    audio_geometry: AudioGeometry,
    tp: TensorParallel,
    device: torch.device,
) -> _ReferenceData:
    blocks: list[ReferenceBlock] = []
    video_latents: list[torch.Tensor] = []
    audio_inputs: list[tuple[torch.Tensor, int]] = []
    for index, (name, _modality, tensor, parameters) in enumerate(media_sources):
        if name == "prompt_audio_in_video":
            continue
        if name == "image":
            image = _unbatch_reference_image(tensor)
            pixels = prepare_visual(image, None, fps, num_frames)
            latent = video_encoder.encode_reference_condition(pixels.to(device, torch.uint8).unsqueeze(0).unsqueeze(2))
            blocks.append(ReferenceBlock("image", *latent.shape[2:]))
            video_latents.append(latent)
            continue
        if name == "prompt_video":
            video = _unbatch_reference_video(tensor)
            source_fps = float(parameters["prompt_video_fps"])
            has_audio = index + 1 < len(media_sources) and media_sources[index + 1][0] == "prompt_audio_in_video"
            audio_latents = 0
            soundtrack = None
            if has_audio:
                soundtrack = _unbatch_reference_audio(media_sources[index + 1][2], AUDIO_CHANNELS)
                soundtrack, audio_latents = prepare_audio(soundtrack, num_frames, fps)
            video_pixels = prepare_visual(video, source_fps, fps, num_frames)
            latent = video_encoder.encode_reference_condition(
                video_pixels.permute(1, 0, 2, 3).to(device, torch.uint8).unsqueeze(0)
            )
            blocks.append(ReferenceBlock("video", *latent.shape[2:], audio_latents=audio_latents))
            video_latents.append(latent)
            if soundtrack is not None:
                audio_inputs.append((soundtrack, AUDIO_CHANNELS * audio_latents))
            continue
        audio = _unbatch_reference_audio(tensor, AUDIO_CHANNELS)
        audio, audio_latents = prepare_audio(audio, num_frames, fps)
        blocks.append(ReferenceBlock("audio", audio_latents=audio_latents))
        audio_inputs.append((audio, AUDIO_CHANNELS * audio_latents))

    audio_rows = []
    for waveform, row_count in audio_inputs:
        if audio_codec is not None:
            rows = audio_codec.encode_reference_rows(waveform.to(device, torch.float32).contiguous())
        else:
            rows = torch.empty((1, row_count, audio_geometry.latent_channels), dtype=torch.float32, device=device)
        if tp.broadcast is not None:
            rows = tp.broadcast(rows, 0)
        elif tp.size > 1:
            raise RuntimeError("MiniMax-H3 Ref2VA requires a TP broadcast callback")
        audio_rows.append(rows)
    return _ReferenceData(tuple(blocks), tuple(video_latents), tuple(audio_rows))


def load_audio_geometry(path: str) -> AudioGeometry:
    config = AutoencoderKLMiniMaxH3Audio.load_config(path)
    hop_length = prod(config["encoder_rates"])
    if config["sampling_rate"] != 32000 or hop_length <= 0 or 32000 % hop_length:
        raise ValueError("MiniMax-H3 T2VA requires a 32 kHz audio VAE with an integral latent rate")
    return AudioGeometry(config["sampling_rate"], hop_length, config["latent_channels"])


def load_audio_decoder(
    path: str,
    shards: Sequence[StateDictShard],
    device: torch.device,
    *,
    with_encoder: bool = False,
    with_decoder: bool = True,
) -> MiniMaxH3AudioCodec:
    config = MiniMaxH3AudioCodec.load_config(path)
    with torch.device("meta"):
        model = MiniMaxH3AudioCodec.from_config(config)
    if not with_encoder:
        del model.encoder, model.pre_block, model.mean_proj, model.logs_proj
    if not with_decoder:
        del model.decoder, model.dec_in_proj
    load_component_weights(model, shards, device, _fp32)
    return model

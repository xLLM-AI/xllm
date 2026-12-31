# Copyright 2025-2026 The xLLM Authors.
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

"""Qwen3-VL multimodal model (Python model executor target).

Architecture: ViT with deepstack feature extraction + Qwen3 LLM with
deepstack residual injection at the first N decoder layers.

Deepstack flow:
  pixel_values → ViT blocks → [intermediate layers 8,16,24] → deepstack_merger_list
                → main merger → cat([main, ds_0, ds_1, ds_2])
  → split into main + multiscale
  → main: masked_scatter into text embeds at image_token positions
  → multiscale: scattered into zero tensors → injected as residual at LLM layers 0,1,2
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

import torch

from xllm.python.layers import ColumnParallelLinear
from xllm.python.model_executor.runners.vision_acl_graph import (
    VisionAclGraphRunner,
    build_vision_graph_runner,
)
from xllm.python.model_loader import (
    ParallelLoadContext,
    ScopedWeightLoader,
    StateDictLike,
    load_causal_lm_weights,
)
from xllm.python.models.base import MultimodalEmbeddings, PyModelBase, vision_grid_dimensions
from xllm.python.models.qwen3 import Qwen3Config, Qwen3DecoderBase
from xllm.python.models.qwen3_vision import Qwen3VLVisionConfig, Qwen3VLVisionTransformer

# ---------------------------------------------------------------------------
# mRoPE cos/sin cache (LLM)
# ---------------------------------------------------------------------------


def build_mrope_table(
    head_dim: int,
    max_position_embeddings: int,
    rope_theta: float,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Build the ``[max_pos, head_dim]`` = ``[cos_half | sin_half]`` cache.

    Consumed by ``torch_npu.npu_mrope`` (``cache_mode='default'``): the
    time/height/width section combination and the rotation are done by
    ``npu_mrope`` from ``positions [3, N]`` + ``mrope_section``, so — unlike a
    hand-rolled apply — no Python-side section slicing is needed. Mirrors
    Mirrors vllm-ascend's ``AscendMRotaryEmbedding`` usage. The caller passes
    ``rotary_mode='half'`` (NeoX ``rotate_half``) and ``cache_mode='interleave'``
    (interleaved cos/sin layout): ``mrope_interleaved`` governs how the T/H/W
    frequencies are arranged, which ``npu_mrope`` applies via ``mrope_section``
    + the interleaved cache; the Q/K rotation itself stays NeoX. Verified
    bit-identical to HF ``apply_rotary_pos_emb`` by
    ``tests/python/verify_qwen3_vl_mrope_vs_hf.py`` (maxdiff 0).
    """
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_position_embeddings, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)  # [max_pos, head_dim/2]
    cos_half = freqs.cos().to(dtype)
    sin_half = freqs.sin().to(dtype)
    return torch.cat([cos_half, sin_half], dim=-1).contiguous()


# ---------------------------------------------------------------------------
# LLM with deepstack injection
# ---------------------------------------------------------------------------


class Qwen3VLModel(Qwen3DecoderBase):
    """Qwen3 LLM extended with deepstack residual injection.

    After each of the first ``num_deepstacks`` decoder layers, the
    corresponding deepstack embedding is added to the hidden states.
    """

    def __init__(self, cfg: Qwen3Config, device: torch.device) -> None:
        # VL handles mRoPE below. Single-axis decode uses the unscaled cache.
        super().__init__(replace(cfg, rope_scaling={}), device)
        self.cfg = cfg
        self.head_dim = cfg.head_dim
        # mRoPE: build the concat [cos|sin] table when configured. Layout is
        # [max_pos, 2*head_dim] = [cos(freqs),cos(freqs) | sin(freqs),sin(freqs)],
        # matching C++ get_concat_rotary_embedding(head_dim, ...)
        # (rotary_embedding_util.cpp) so apply_sliced_mrope indexing is in-bounds.
        self.mrope_section = list(cfg.mrope_section)
        if self.mrope_section:
            self.register_buffer(
                "_mrope_cos_sin",
                build_mrope_table(
                    cfg.head_dim,
                    cfg.max_position_embeddings,
                    cfg.rope_theta,
                    cfg.dtype,
                    device,
                ),
                persistent=False,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
        *,
        deepstack_input_embeds: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        hidden = self.embed_input_ids(input_ids) if input_embedding is None else input_embedding

        positions = positions.to(torch.int64).contiguous()
        cos, sin = None, None
        mrope_sec: list[int] | None = None
        cos_sin_cache = self.rotary.cos_sin_cache
        # Prefill carries mRoPE positions [3, N] (time/height/width): the
        # attention applies torch_npu.npu_mrope with the [cos_half|sin_half]
        # table + mrope_section. Decode positions are collapsed to 1-D by
        # PyExecutorImpl (mRoPE == standard RoPE then) -> fused qk_norm+rope.
        if positions.dim() == 2 and self.mrope_section:
            cos_sin_cache = self._mrope_cos_sin
            mrope_sec = self.mrope_section
        else:
            cos, sin = self.rotary(positions)

        residual: torch.Tensor | None = None
        for i, layer in enumerate(self.layers):
            hidden, residual = layer(hidden, residual, positions, cos_sin_cache, cos, sin, mrope_sec)
            # Deepstack injection: add deepstack embeds after the first
            # N layers.
            if i < len(deepstack_input_embeds):
                hidden = hidden + deepstack_input_embeds[i]

        hidden, _ = self.norm(hidden, residual)
        return hidden


# ---------------------------------------------------------------------------
# Top-level conditional generation model
# ---------------------------------------------------------------------------


def _scatter_multimodal(
    inputs_embeds: torch.Tensor,
    deepstack_acc: torch.Tensor | None,
    embeds: torch.Tensor,
    mask: torch.Tensor,
    visual_dim: int,
    num_level: int,
) -> None:
    """Scatter one modality's embeddings into ``inputs_embeds`` + deepstack buffer.

    Splits ``embeds`` (last dim = ``visual_dim * (1 + num_level)``) into the main
    projection (``visual_dim``) and the multiscale / deepstack part
    (``num_level * visual_dim``). The main part overwrites the ``inputs_embeds``
    rows selected by ``mask``; the multiscale part is written into ``deepstack_acc``
    at the same rows. ``mask`` is a boolean over the flattened batch selecting one
    modality's placeholder-token positions; image and video masks are disjoint, so
    accumulation across modalities never collides.

    Assumes every multimodal token of the modality is in the current batch (i.e.
    enable_chunked_prefill=False). In-place: both tensors are mutated.
    """
    if num_level > 0:
        main, multiscale = torch.split(embeds, [visual_dim, visual_dim * num_level], dim=-1)
    else:
        main = embeds
        multiscale = None
    inputs_embeds[mask] = main.to(inputs_embeds.dtype)
    if multiscale is not None:
        assert deepstack_acc is not None
        deepstack_acc[mask] = multiscale.to(deepstack_acc.dtype)


class Qwen3VLForConditionalGeneration(PyModelBase):
    """Qwen3-VL top-level model: ViT + LLM + lm_head.

    The ``self.model`` attribute (required by ``PyModelBase``) is the
    :class:`Qwen3VLModel` LLM.  Vision encoding and embedding merge happen
    in :meth:`encode` and :meth:`get_input_embeddings`, which are called
    before the runner drives ``self.model``.
    """

    model: Qwen3VLModel
    lm_head: ColumnParallelLinear

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        super().__init__()

        text_cfg = Qwen3Config.from_dict(config, parallel_config)
        # Qwen3-VL uses multimodal RoPE (mRoPE): positions arrive as [3, N]
        # (time/height/width). Propagate mrope_section so the LLM can build the
        # mRoPE cos/sin table for prefill.
        rope_scaling = config.get("text_config", {}).get("rope_scaling", {}) or {}
        mrope_section = config.get("rope_scaling_mrope_section") or rope_scaling.get("mrope_section") or []
        text_cfg.mrope_section = list(mrope_section)

        self.text_cfg = text_cfg
        self.image_token_id = int(config.get("image_token_id", 151655))
        self.video_token_id = int(config.get("video_token_id", 151656))
        self.vision_start_token_id = int(config.get("vision_start_token_id", 151652))
        self.vision_end_token_id = int(config.get("vision_end_token_id", 151653))

        self.vision_model = None
        self.deepstack_num_level = 0
        self.visual_dim = text_cfg.hidden_size
        if config.get("enable_vision", True):
            vision_cfg = Qwen3VLVisionConfig.from_dict(config)
            self.deepstack_num_level = len(vision_cfg.deepstack_visual_indexes)
            self.visual_dim = vision_cfg.out_hidden_size
            self.vision_model = Qwen3VLVisionTransformer(
                vision_cfg, device, ParallelLoadContext(text_cfg.tp_rank, text_cfg.tp_size)
            )
        # Armed by configure_runtime when the worker runs graph execution.
        self._vision_graph_runner: VisionAclGraphRunner | None = None

        # LLM (self.model is required by PyModelBase / the executor runner)
        self.model = Qwen3VLModel(text_cfg, device)  # pyright: ignore[reportIncompatibleVariableOverride]

        # LM head
        tp = text_cfg.tp_size
        assert text_cfg.vocab_size % tp == 0
        self.lm_head = ColumnParallelLinear(  # pyright: ignore[reportIncompatibleVariableOverride]
            text_cfg.hidden_size,
            text_cfg.vocab_size // tp,
            tp,
            gather_output=True,
            dtype=text_cfg.dtype,
            device=device,
        )

    # ------------------------------------------------------------------
    # Connection logic: ViT → LLM
    # ------------------------------------------------------------------

    def configure_runtime(self, config: Mapping[str, object]) -> None:
        """Arm vision encoder graphs when the worker runs graph execution.

        The encoder is not part of the decode graph, so a deployment with
        ``enable_graph`` still dispatches every encoder operator from the Host
        on each image. Capture is per encode shape; see
        :class:`VisionAclGraphRunner`.
        """
        if self.vision_model is not None:
            self._vision_graph_runner = build_vision_graph_runner(self.vision_model, config)

    def encode(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Stage 1: vision encode → image_embeds.

        Args:
            pixel_values: ``(total_patches, C*t*p*p)`` flattened patches.
            grid_thw: ``(num_images, 3)`` T/H/W per image.

        Returns:
            ``image_embeds`` of shape
            ``(total_image_tokens, out_hidden_size * (1 + num_deepstacks))``.
        """
        if self.vision_model is None:
            raise RuntimeError("Vision is disabled for this model")
        if self._vision_graph_runner is not None:
            return self._vision_graph_runner.execute(
                pixel_values.to(self.vision_model.patch_embed.weight), vision_grid_dimensions(grid_thw)
            )
        return cast("torch.Tensor", self.vision_model(pixel_values, grid_thw))

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        image_embeds: torch.Tensor | None = None,
        video_embeds: torch.Tensor | None = None,
    ) -> MultimodalEmbeddings:
        """Stage 2: merge text + multimodal embeddings.

        Each present modality's embedding is scattered at its placeholder-token
        positions (``image_token_id`` for still images, ``video_token_id`` for
        video) into ``inputs_embeds``; the multiscale part is accumulated into a
        shared deepstack buffer. The two masks are disjoint, so image and video
        coexist in one batch.

        The C++ gather selects the current chunk's visual rows. Return both
        decoder inputs explicitly so a later request cannot overwrite them.
        """
        inputs_embeds = self.model.embed_input_ids(input_ids)

        modalities: list[tuple[torch.Tensor, int]] = []
        if image_embeds is not None:
            modalities.append((image_embeds, self.image_token_id))
        if video_embeds is not None:
            modalities.append((video_embeds, self.video_token_id))

        if not modalities:
            return MultimodalEmbeddings(inputs_embeds, deepstack_input_embeds=())

        visual_dim = self.visual_dim
        num_level = self.deepstack_num_level
        seq_len = input_ids.shape[0]

        deepstack_acc: torch.Tensor | None = None
        if num_level > 0:
            deepstack_acc = torch.zeros(
                seq_len,
                num_level * visual_dim,
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )

        for embeds, token_id in modalities:
            mask = input_ids == token_id
            if not mask.any():
                continue
            _scatter_multimodal(inputs_embeds, deepstack_acc, embeds, mask, visual_dim, num_level)

        deepstack_inputs: tuple[torch.Tensor, ...] = ()
        if deepstack_acc is not None:
            deepstack_acc = deepstack_acc.view(seq_len, num_level, visual_dim)
            deepstack_inputs = tuple(deepstack_acc[:, i, :].contiguous() for i in range(num_level))
        return MultimodalEmbeddings(inputs_embeds, deepstack_input_embeds=deepstack_inputs)

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        """Load ViT + LLM + lm_head weights from a HuggingFace Qwen3-VL checkpoint.

        Key layout: ``model.visual.*`` -> ``vision_model.*``,
        ``model.language_model.*`` -> ``model.*``, ``lm_head.*`` -> ``lm_head.*``.
        """
        if self.vision_model is not None:
            self.vision_model.load_weights(ScopedWeightLoader(state_dicts, src_prefixes=("model.visual.",)))
        all_weights = ScopedWeightLoader(state_dicts, src_prefixes=("model.language_model.", "model.", ""))
        load_causal_lm_weights(
            self.model,
            self.lm_head.weight,
            all_weights,
            ParallelLoadContext(self.text_cfg.tp_rank, self.text_cfg.tp_size),
            tie_word_embeddings=self.text_cfg.tie_word_embeddings,
        )

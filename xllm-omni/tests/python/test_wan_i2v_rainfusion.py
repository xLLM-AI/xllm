# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Check Wan RainFusion dispatch through the model loader and scheduler step."""

from collections import defaultdict
from unittest.mock import Mock, patch

import pytest
import torch

from xllm_omni.python.dit.models.transformers import wan_i2v as wan
from xllm_omni.python.dit.parallel import SequenceParallel, TensorParallel


@pytest.mark.parametrize(
    ("tp", "sp", "overlap", "use_clip", "quantization", "version", "sparsity", "start_step", "enabled"),
    [
        (1, 8, True, True, None, "rf_v3", 0.8, 12, True),
        (1, 4, True, True, None, "rf_v3", 0.8, 12, False),
        (2, 4, True, True, None, "rf_v3", 0.8, 12, False),
        (1, 8, False, True, None, "rf_v3", 0.8, 12, False),
        (1, 8, True, False, None, "rf_v3", 0.8, 12, False),
        (1, 8, True, True, "online", "rf_v3", 0.8, 12, False),
        (1, 8, True, True, "serialized", "rf_v3", 0.8, 12, False),
        (1, 8, True, True, None, "rf_v2", 0.8, 12, False),
        (1, 8, True, True, None, "rf_v3", 0.7, 12, False),
        (1, 8, True, True, None, "rf_v3", 0.8, 0, False),
        (1, 8, True, True, None, None, 0.0, 0, False),
    ],
)
def test_wan_rainfusion_head_swap(
    tp: int,
    sp: int,
    overlap: bool,
    use_clip: bool,
    quantization: str | None,
    version: str | None,
    sparsity: float,
    start_step: int,
    enabled: bool,
) -> None:
    config = dict(
        in_channels=36,
        out_channels=16,
        image_dim=1280 if use_clip else None,
        added_kv_proj_dim=5120 if use_clip else None,
        num_attention_heads=40,
        attention_head_dim=128,
        num_layers=40,
        text_dim=4096,
        ffn_dim=13824,
        patch_size=(1, 2, 2),
    )
    serialized = frozenset({"blocks.0.attn1.to_q.weight"}) if quantization == "serialized" else frozenset()
    with (
        patch.object(wan.WanI2VTransformer, "load_config", return_value=config),
        patch.object(wan, "load_component_weights"),
        patch.object(wan._load_kernel_package(), "initialize", return_value=defaultdict(Mock)),
    ):
        model = wan.load_transformer(
            "wan",
            [],
            torch.device("cpu"),
            TensorParallel(0, tp, torch.clone, torch.clone),
            SequenceParallel(0, sp, torch.clone, Mock(), Mock() if overlap else None),
            use_clip=use_clip,
            rainfusion=wan.WanRainFusionConfig(version, sparsity, start_step) if version else None,
            w8a8_enabled=quantization == "online",
            serialized_w8a8_tensors=serialized,
        )

    # Stop at the block boundary, as Cache-DiT can skip the target block entirely.
    states = torch.empty(1, 1, 1)
    conditions = (states, torch.empty(1, 6), states, None)
    landscape = (61, 45, 80)
    portrait = (61, 80, 45)
    with (
        patch.object(model, "_embed_patches") as embed,
        patch.object(model.condition_embedder, "forward", return_value=conditions),
        patch.object(model, "_run_blocks", return_value=states),
    ):
        for step, grid, active in (
            (12, landscape, enabled),
            (13, portrait, False),
            (18, landscape, enabled),
            (0, landscape, False),
        ):
            embed.return_value = (states, grid)
            model(states, states, states, rotary_emb=(states, states), step_idx=step, return_dict=False)
            swaps = {
                (index, kind): attention.processor.head_swap
                for index, block in enumerate(model.blocks)
                for kind, attention in (("self", block.attn1), ("cross", block.attn2))
                if attention.processor.head_swap is not None
            }
            assert swaps == ({(38, "self"): (14, 34)} if active else {})

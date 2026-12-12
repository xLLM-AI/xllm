# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Bind TorchNPU FIA operators at worker startup."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import TypeVar

import torch

from xllm_kernel.ops.attention.fia import FUSED_ATTENTION_CONTRACT, FusedAttention
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

_Result = TypeVar("_Result")
_SPLIT_ROPE_ARGUMENTS = {
    "actual_seq_lengths": "actual_seq_qlen",
    "actual_seq_lengths_kv": "actual_seq_kvlen",
    "num_heads": "num_query_heads",
    "scale": "softmax_scale",
    "softmax_lse_flag": "return_softmax_lse",
}


@cache
def _compressed_mask(device: torch.device) -> torch.Tensor:
    return torch.ones((2048, 2048), dtype=torch.int8).triu_(1).to(device)


def _fia_adapter(operator: Callable[..., _Result], *, separate_rope: bool = False) -> Callable[..., _Result]:
    def call(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        causal: bool = False,
        sliding_window: int = 0,
        **options: object,
    ) -> _Result:
        if "input_layout" not in options:
            options["input_layout"] = "TND" if query.ndim == 3 else "BNSD"
        layout = options["input_layout"]
        paged = options.get("block_table") is not None
        if layout == "TND" and not paged and "actual_seq_lengths" in options:
            options.setdefault("actual_seq_lengths_kv", options["actual_seq_lengths"])
        if paged and key.ndim > 3:
            key = key.flatten(2)
            value = value.flatten(2)
        key_rope = options.get("key_rope")
        if paged and isinstance(key_rope, torch.Tensor) and key_rope.ndim > 3:
            options["key_rope"] = key_rope.flatten(2)
        if sliding_window > 0:
            options["sparse_mode"] = 4
            options["pre_tokens"] = sliding_window - 1
            options["next_tokens"] = 0 if causal else 2_147_483_647
            options["atten_mask"] = _compressed_mask(query.device)
        elif causal:
            query_ends = options.get("actual_seq_lengths")
            if not (
                layout == "TND"
                and paged
                and isinstance(query_ends, (list, tuple))
                and 0 < len(query_ends) == query.shape[0]
                and all(end == expected for expected, end in enumerate(query_ends, 1))
            ):
                options["sparse_mode"] = 3
                options["atten_mask"] = _compressed_mask(query.device)
        if layout in ("TND", "BNSD"):
            options.setdefault("num_heads", query.shape[1])
            if paged and key.ndim == 3:
                options.setdefault("num_key_value_heads", key.shape[-1] // query.shape[-1])
                options.setdefault("block_size", key.shape[1])
            elif not paged:
                options.setdefault("num_key_value_heads", key.shape[1])
        if options.get("scale") is None and ("scale" in options or layout in ("TND", "BNSD")):
            options["scale"] = query.shape[-1] ** -0.5
        if separate_rope:
            options = {_SPLIT_ROPE_ARGUMENTS.get(name, name): value for name, value in options.items()}
        return operator(query, key, value, **options)

    return call


if current_platform.is_npu():
    import torch_npu

    _fia = torch.ops.npu.npu_fused_infer_attention_score
    _split_rope = None
    if hasattr(torch.ops.npu, "npu_fused_infer_attention_score_v2") and hasattr(
        torch_npu, "_npu_fused_infer_attention_score_v2_get_max_workspace"
    ):
        _fia_v2 = torch.ops.npu.npu_fused_infer_attention_score_v2
        _split_rope = FusedAttention(
            run=_fia_adapter(_fia_v2.default, separate_rope=True),
            out=_fia_adapter(_fia_v2.out, separate_rope=True),
            workspace=_fia_adapter(torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace, separate_rope=True),
        )

    register_kernel(
        name="npu.torch_npu.fused_attention",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Dense, paged and split-RoPE FIA with TND/BNSD tensors and optional caller-owned results.",
        solution="torch_npu",
        binding="torch_npu",
        contract=FUSED_ATTENTION_CONTRACT,
    )(
        FusedAttention(
            run=_fia_adapter(_fia.default),
            out=_fia_adapter(_fia.out),
            workspace=_fia_adapter(torch_npu._npu_fused_infer_attention_score_get_max_workspace),
            with_separate_rope=_split_rope,
        )
    )

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Bind TorchNPU FIA operators at worker startup."""

from __future__ import annotations

from functools import cache
from itertools import accumulate
from typing import TYPE_CHECKING, TypeVar

import torch

from xllm_kernel.ops.attention.fia import FUSED_ATTENTION_CONTRACT, FusedAttention, flat_pages
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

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


def _fia_adapter(operator: Callable[..., _Result], *, split_rope: bool = False) -> Callable[..., _Result]:
    def call(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        q_cu_seq_lens: Sequence[int] | torch.Tensor | None = None,
        kv_seq_lens: Sequence[int] | None = None,
        layer_shared_cache: dict[object, object] | None = None,
        causal: bool = False,
        sliding_window: int = 0,
        **options: object,
    ) -> _Result:
        if query.ndim in (3, 4):
            options.setdefault("input_layout", "TND" if query.ndim == 3 else "BNSD")
        layout = options.get("input_layout")
        paged = options.get("block_table") is not None
        if layout == "BNSD" and paged and kv_seq_lens is not None:
            options["actual_seq_lengths"] = [query.shape[2]] * query.shape[0]
        elif q_cu_seq_lens is not None:
            options["actual_seq_lengths"] = q_cu_seq_lens[1:]
            if layout == "TND" and not paged:
                if kv_seq_lens is None:
                    options["actual_seq_lengths_kv"] = options["actual_seq_lengths"]
                else:
                    cache = layer_shared_cache if layer_shared_cache is not None else {}
                    key_id = (call, id(kv_seq_lens))
                    if key_id not in cache:
                        cache[key_id] = list(accumulate(kv_seq_lens))
                    options["actual_seq_lengths_kv"] = cache[key_id]
        if kv_seq_lens is not None and paged:
            options["actual_seq_lengths_kv"] = kv_seq_lens
        if paged:
            if key.ndim == 4:
                options.setdefault("num_key_value_heads", key.shape[2])
            key, value = flat_pages(key, value)
            options.setdefault("block_size", key.shape[1])
        if layout in ("TND", "BNSD"):
            options.setdefault("num_heads", query.shape[1])
            if not paged:
                options.setdefault("num_key_value_heads", key.shape[1])
        if sliding_window > 0:
            options.update(sparse_mode=4, pre_tokens=sliding_window - 1, next_tokens=0 if causal else 2_147_483_647)
        elif causal:
            options["sparse_mode"] = 3
        if (causal or sliding_window > 0) and "atten_mask" not in options:
            options["atten_mask"] = _compressed_mask(query.device)
        options.setdefault("softmax_lse_flag", False)
        if split_rope:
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
            run=_fia_adapter(_fia_v2.default, split_rope=True),
            out=_fia_adapter(_fia_v2.out, split_rope=True),
            workspace=_fia_adapter(torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace, split_rope=True),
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

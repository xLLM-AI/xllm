# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Prepared fused attention and its graph execution contract."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, cast

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

FUSED_ATTENTION_CONTRACT = OpContract("fused_attention", 1, ("workspace", "out"), True, "fused_infer_attention")
FUSED_ATTENTION_OPERATION = Operation(
    FUSED_ATTENTION_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.attention.fia.npu",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.torch_npu.fused_attention",),
        ),
    ),
)
OPERATIONS = (FUSED_ATTENTION_OPERATION,)


@dataclass(frozen=True, slots=True)
class FusedAttention:
    """One fixed attention binding for eager execution and ACLGraph.

    Q uses packed TND or batched BNSD layout. Paged caches accept an
    int32 block table and flattened or head-major pages. Packed query
    offsets (q_cu_seq_lens) include the leading zero. Split-RoPE bindings
    accept separate query/key rotary tensors in TND layout.

    The functional form returns attention and optional softmax LSE. The out
    form writes the caller-owned output and LSE and may use mutable scratch.
    The workspace query allocates scratch for the supplied descriptors. Capture
    and task updates use the same out buffers, workspace and block table.
    """

    run: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    out: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    workspace: Callable[..., torch.Tensor]
    with_separate_rope: FusedAttention | None = None

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        causal: bool = False,
        sliding_window: int = 0,
        **options: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.run(query, key, value, causal=causal, sliding_window=sliding_window, **options)


def get_fused_attention() -> FusedAttention:
    """Get the startup binding and its optional split-RoPE capability."""
    return cast(FusedAttention, FUSED_ATTENTION_OPERATION.get_prepared().function)


def flat_pages(key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Head-major pages as the flat pages the operators read; the addresses are unchanged."""
    if key.ndim != 4:
        return key, value
    return key.view(*key.shape[:2], -1), value.view(*value.shape[:2], -1)


@cache
def has_decode_task_rebind() -> bool:
    """Return whether a captured decode task can be refreshed by rebinding addresses.

    The CANN operator this needs, and the executor-reuse calls around it, are
    present from CANN 9.3.
    """
    import torch

    from xllm_kernel import _npu_binding  # noqa: F401

    return bool(torch.ops.xllm_kernel.fused_infer_attention_decode_rebind_available())

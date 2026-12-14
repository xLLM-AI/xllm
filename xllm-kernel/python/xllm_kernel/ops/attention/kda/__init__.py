# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""SDK-free KDA contracts and startup-bound convolution/attention APIs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

CAUSAL_CONV1D_UPDATE_V2_CONTRACT = OpContract(
    "causal_conv1d_update_v2", 1, ("conv_state",), False, "fp16_history_fp32_accumulation_bf16_output"
)
CAUSAL_CONV1D_UPDATE_V2_OPERATION = Operation(
    CAUSAL_CONV1D_UPDATE_V2_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.attention.kda.triton",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "triton"),
            implementations=("npu.triton.causal_conv1d_update_v2",),
        ),
    ),
)
CAUSAL_CONV1D_CONTRACT = OpContract("causal_conv1d", 1, ("conv_state",), False, "depthwise_conv1d")
CAUSAL_CONV1D_OPERATION = Operation(
    CAUSAL_CONV1D_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.attention.gdn.ascendc",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.ascendc.causal_conv1d",),
        ),
    ),
)
CHUNK_KDA_FWD_CONTRACT = OpContract("chunk_kda_fwd", 1, (), False, "fp32_state_chunk_kda")
RECURRENT_KDA_CONTRACT = OpContract("recurrent_kda", 1, ("initial_state",), True, "fp32_state_recurrent_kda")
KDA_REPLAYSSM_VERIFY_RECORD_CONTRACT = OpContract(
    "kda_replayssm_verify_record",
    1,
    ("normalized_keys", "corrections", "decays"),
    False,
    "fp32_replayssm_verify_record",
)
KDA_REPLAYSSM_CORRECTION_FOLD_CONTRACT = OpContract(
    "kda_replayssm_correction_fold",
    1,
    ("states",),
    True,
    "fp32_replayssm_correction_fold",
)


def _ascendc_operation(contract: OpContract) -> Operation:
    return Operation(
        contract,
        (
            BackendModule(
                module="xllm_kernel.ops.attention.kda.ascendc",
                platform=PlatformEnum.NPU,
                requires=("torch_npu", "fla_npu"),
                implementations=(f"npu.ascendc.{contract.operation}",),
            ),
        ),
    )


CHUNK_KDA_FWD_OPERATION = _ascendc_operation(CHUNK_KDA_FWD_CONTRACT)
RECURRENT_KDA_OPERATION = _ascendc_operation(RECURRENT_KDA_CONTRACT)


def _replayssm_operation(contract: OpContract) -> Operation:
    return Operation(
        contract,
        (
            BackendModule(
                module="xllm_kernel.ops.attention.kda.replayssm",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.ascendc.{contract.operation}",),
            ),
        ),
    )


KDA_REPLAYSSM_VERIFY_RECORD_OPERATION = _replayssm_operation(KDA_REPLAYSSM_VERIFY_RECORD_CONTRACT)
KDA_REPLAYSSM_CORRECTION_FOLD_OPERATION = _replayssm_operation(KDA_REPLAYSSM_CORRECTION_FOLD_CONTRACT)
OPERATIONS = (
    CAUSAL_CONV1D_UPDATE_V2_OPERATION,
    CAUSAL_CONV1D_OPERATION,
    CHUNK_KDA_FWD_OPERATION,
    RECURRENT_KDA_OPERATION,
    KDA_REPLAYSSM_VERIFY_RECORD_OPERATION,
    KDA_REPLAYSSM_CORRECTION_FOLD_OPERATION,
)


def causal_conv1d(
    input: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    query_start_loc: list[int],
    activation_mode: int,
    run_mode: int,
) -> torch.Tensor:
    """Convolve channel-last tokens in FP16 or BF16 and update staged history.

    Dense input is [batch, tokens, channels] with an empty query-start list.
    Packed input is [tokens, channels] with host cumulative query lengths.
    The weight is [width, channels] and state is [batch, width - 1, channels].
    Activation 1 applies SiLU. Run mode 0 processes prefill and mode 1 updates
    decode history. The output has the input's shape and owns fresh storage.
    """
    return CAUSAL_CONV1D_OPERATION.get_prepared().function(
        input, weight, conv_state, query_start_loc, activation_mode, run_mode
    )


def causal_conv1d_update_v2(
    value: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int = 1,
    num_accepted_tokens: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    activation: bool = True,
    pad_slot_id: int = -1,
) -> torch.Tensor:
    """Convolve BF16 tokens and mutate framework [slot, state, dim] storage.

    ``weight`` is BF16 [dim, width], with width in [1, 6]; bias is optional
    BF16 [dim]. Arbitrary input strides and state views are supported. A
    contiguous state pool is written directly; a strided view is staged and
    copied back through that same view, preserving its backing allocation.

    Packed input is [tokens, dim] with int32/int64 cumulative lengths
    [sequences + 1] and a positive ``max_query_len`` bounding every sequence.
    Without lengths, dense input is [B, dim] or [B, dim, T]. As in the native
    V2 bridge, output is always fresh contiguous BF16 [total_tokens, dim],
    flattened in batch/token order. Output does not alias any input.

    Int32/int64 state indices [sequences] select distinct mutable rows;
    omitted indices select consecutive rows. A two-dimensional slot table
    [sequences, >=2] selects column zero, matching the bridge without APC
    metadata. The host owns valid lengths, slots and nonoverlapping rows.
    Empty sequences and ``pad_slot_id`` leave state intact; padded output
    tokens are unspecified. Slot zero remains valid with the default -1 pad.

    Ordinary convolution keeps width - 1 history rows. With accepted counts
    [sequences], read history starting at accepted - 1, then retain width - 1
    + sequence_length - 1 rows for speculative verification. Counts are in
    [1, max_query_len]; the pool needs width - 1 + max_query_len - 1 rows.
    This preserves the V2 checkpoint convention, including untouched rows.
    FP16 history/token intermediates, FP32 accumulation, BF16 rounding and
    optional SiLU match the legacy implementation. Eager and ACLGraph use
    one generic kernel compiled and loaded during startup preparation.
    """
    return CAUSAL_CONV1D_UPDATE_V2_OPERATION.get_prepared().function(
        value,
        weight,
        conv_state,
        state_indices,
        query_start_loc,
        max_query_len,
        num_accepted_tokens,
        bias,
        activation,
        pad_slot_id,
    )


def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    *,
    initial_state: torch.Tensor,
    cu_seqlens: list[int],
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_gate_in_kernel: bool = False,
    safe_gate: bool = False,
    lower_bound: float = -5.0,
    state_v_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run chunk-64 KDA prefill and return fresh output and FP32 final state.

    Q/K/V are BSND FP16/BF16 with equal key/value widths of 64 or 128;
    Q/K are already L2-normalized. Gate and beta are FP32, with shapes
    [B,S,H,K] and [B,S,H]. Host cumulative lengths partition the tokens;
    pass graph-stable lengths for ACLGraph. State is FP32 [sequences,H,V,K]
    when state_v_first is true, otherwise [sequences,H,K,V], and is read-only.
    Output is BSND with Q's dtype. Fused gating consumes raw g, a_log [H]
    and dt_bias [H*K]; otherwise g is the materialized log decay. The chunk
    implementation and all ACLNN symbols are prepared before execution.
    """
    return CHUNK_KDA_FWD_OPERATION.get_prepared().function(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        cu_seqlens,
        a_log,
        dt_bias,
        use_gate_in_kernel,
        safe_gate,
        lower_bound,
        state_v_first,
    )


def recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float | None = None,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    safe_gate: bool = False,
    lower_bound: float = -5.0,
    state_v_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run packed TND BF16 KDA decode or speculative verification.

    Gate [T,H,K] and beta [T,H] are FP32. State uses FP32 [slot,H,V,K]
    (or [slot,H,K,V] when state_v_first is false). With inplace_final_state,
    final state aliases and mutates the pool. Otherwise it is fresh and the
    input pool is unchanged. Output is fresh with V's shape and dtype.

    Int32 device cumulative lengths and optional int32 state slots select
    sequences. Verification uses a [sequences,checkpoint_capacity] slot
    table and accepted counts: read accepted-1, then write each token's
    state to the indexed checkpoints. The caller owns valid, disjoint slots
    and metadata lifetimes. Device metadata can change between graph replays.
    Gate fusion follows chunk_kda_fwd. Q/K normalization and beta sigmoid
    can be fused independently. Eager and ACLGraph use the same prepared op.
    """
    return RECURRENT_KDA_OPERATION.get_prepared().function(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        a_log,
        dt_bias,
        q.shape[-1] ** -0.5 if scale is None else scale,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel,
        use_gate_in_kernel,
        safe_gate,
        lower_bound,
        state_v_first,
    )


def build_kda_replayssm_state_indices(slots: Sequence[int | None]) -> torch.Tensor:
    """Pack nullable linear-state slot IDs into int32 indices with -1 sentinel.

    Live (non-negative) slots must be distinct so parallel ReplaySSM updates
    never race on the same state row.
    """
    import torch

    indices: list[int] = []
    seen: set[int] = set()
    for slot in slots:
        if slot is None:
            indices.append(-1)
            continue
        slot_id = int(slot)
        if slot_id >= 0:
            if slot_id in seen:
                raise ValueError(f"duplicate ReplaySSM slot {slot_id}")
            seen.add(slot_id)
        indices.append(slot_id)
    return torch.tensor(indices, dtype=torch.int32)


def kda_replayssm_verify_record(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    normalized_keys: torch.Tensor,
    corrections: torch.Tensor,
    decays: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Verify 8 draft tokens per sequence and record ReplaySSM correction vectors."""
    return KDA_REPLAYSSM_VERIFY_RECORD_OPERATION.get_prepared().function(
        query,
        key,
        value,
        gate,
        beta,
        state,
        a_log,
        dt_bias,
        state_indices,
        normalized_keys,
        corrections,
        decays,
        scale,
    )


def kda_replayssm_correction_fold(
    states: Sequence[torch.Tensor],
    normalized_keys: Sequence[torch.Tensor],
    corrections: Sequence[torch.Tensor],
    decays: Sequence[torch.Tensor],
    state_indices: torch.Tensor,
    accepted_lengths: torch.Tensor,
) -> None:
    """Fold accepted ReplaySSM corrections back into multi-layer SSM states in place."""
    KDA_REPLAYSSM_CORRECTION_FOLD_OPERATION.get_prepared().function(
        states,
        normalized_keys,
        corrections,
        decays,
        state_indices,
        accepted_lengths,
    )

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Prepare KDA prefill, decode and verification from the FLA NPU wheel."""

import torch
from fla_npu.ops import ascendc as fla_ascendc

from xllm_kernel.ops.attention.kda import CHUNK_KDA_FWD_CONTRACT, RECURRENT_KDA_CONTRACT
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

# The wheel's public wrappers resolve lazily. Resolve their Stable ABI bindings
# at startup so library loading and symbol resolution precede graph capture.
_chunk_kda = fla_ascendc._get_direct_op("npu_chunk_kda_fwd")
_recurrent_kda = fla_ascendc._get_direct_op("npu_recurrent_kda")


@register_kernel(
    name="npu.ascendc.chunk_kda_fwd",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="Chunk-64 BSND prefill with FP32 gates and state.",
    solution="ascendc",
    binding="aclnn",
    contract=CHUNK_KDA_FWD_CONTRACT,
)
def _chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    q_cu_seq_lens: list[int],
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    lower_bound: float,
    state_v_first: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    result = _chunk_kda(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state=initial_state,
        cu_seqlens=q_cu_seq_lens,
        A_log=a_log,
        dt_bias=dt_bias,
        output_final_state=True,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        state_v_first=state_v_first,
    )
    return result[0], result[1]


@register_kernel(
    name="npu.ascendc.recurrent_kda",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="TND recurrent KDA with FP32 gates and state.",
    solution="ascendc",
    binding="aclnn",
    contract=RECURRENT_KDA_CONTRACT,
)
def _recurrent_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    q_cu_seq_lens: torch.Tensor,
    ssm_state_indices: torch.Tensor | None,
    num_accepted_tokens: torch.Tensor | None,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    scale: float,
    inplace_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    lower_bound: float,
    state_v_first: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _recurrent_kda(
        q,
        k,
        v,
        g,
        beta,
        initial_state=initial_state,
        cu_seqlens=q_cu_seq_lens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        A_log=a_log,
        dt_bias=dt_bias,
        layout="TND",
        scale=scale,
        output_final_state=True,
        inplace_final_state=inplace_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        state_v_first=state_v_first,
    )

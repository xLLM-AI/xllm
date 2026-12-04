# Copyright © 2025 Huawei Technologies Co., Ltd.
# Copyright contributors to the vLLM project
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from einops import repeat
from fused_recurrent_gated_delta_rule import (
    fused_recurrent_gated_delta_rule_fwd_kernel,
    fused_recurrent_gated_delta_rule_spec_fwd_kernel,
)


def fused_recurrent_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    inplace_final_state: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 64)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"

    o = q.new_empty(NK, *v.shape)
    if inplace_final_state:
        final_state = initial_state
    else:
        final_state = q.new_empty(N, HV, K, V, dtype=initial_state.dtype)

    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    grid = (NK, NV, N * HV)
    fused_recurrent_gated_delta_rule_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        N=N,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        IS_BETA_HEADWISE=beta.ndim == v.ndim,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        INPLACE_FINAL_STATE=inplace_final_state,
        IS_KDA=False,
    )
    o = o.squeeze(0)
    return o, final_state


def fused_recurrent_gated_delta_rule_spec_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    cu_seqlens: torch.LongTensor,
    ssm_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = len(cu_seqlens) - 1
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 64)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"

    o = q.new_empty(NK, *v.shape)
    final_state = initial_state
    if ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    grid = (NK, NV, N * HV)
    fused_recurrent_gated_delta_rule_spec_fwd_kernel[grid](
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        g=g.contiguous(),
        beta=beta.contiguous(),
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        N=N,
        T=T,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_init_state_token=initial_state.stride(0),
        stride_final_state_token=final_state.stride(0),
        IS_BETA_HEADWISE=beta.ndim == v.ndim,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        IS_KDA=False,
        multibuffer=False,
    )
    return o.squeeze(0), final_state


class FusedRecurrentFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        inplace_final_state: bool = True,
        cu_seqlens: torch.LongTensor | None = None,
        ssm_state_indices: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = False,
    ):
        o, final_state = fused_recurrent_gated_delta_rule_fwd(
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            g=g.contiguous(),
            beta=beta.contiguous(),
            scale=scale,
            initial_state=initial_state,
            inplace_final_state=inplace_final_state,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

        return o, final_state


def fused_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, HV, V]`.
            GVA is applied if `HV > H`.
        g (torch.Tensor):
            g (decays) of shape `[B, T, HV]`.
        beta (torch.Tensor):
            betas of shape `[B, T, HV]`.
        scale (Optional[int]):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, HV, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        inplace_final_state: bool:
            Whether to store the final state in-place to save memory.
            Default: `True`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        ssm_state_indices (Optional[torch.Tensor]):
            Indices to map the input sequences to the initial/final states.
        num_accepted_tokens (Optional[torch.Tensor]):
            Number of accepted tokens for each sequence during decoding.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, HV, K, V]`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
        # inputs with equal lengths
        >>> B, T, H, HV, K, V = 4, 2048, 4, 8, 512, 512
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, HV, V, device='cuda')
        >>> g = F.logsigmoid(torch.rand(B, T, HV, device='cuda'))
        >>> beta = torch.rand(B, T, HV, device='cuda').sigmoid()
        >>> h0 = torch.randn(B, HV, K, V, device='cuda')
        >>> o, ht = fused_gated_recurrent_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, g, beta = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, g, beta))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, ht_var = fused_gated_recurrent_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            cu_seqlens=cu_seqlens
        )
    """
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
            f"Please flatten variable-length inputs before processing."
        )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    else:
        assert scale > 0, "scale must be positive"
    if beta is None:
        beta = torch.ones_like(q[..., 0])
    o, final_state = FusedRecurrentFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        inplace_final_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        use_qk_l2norm_in_kernel,
    )
    return o, final_state


def recurrent_gated_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
):
    q, k, v, beta, g = map(lambda x: x.transpose(1, 2).contiguous().to(torch.float32), [q, k, v, beta, g])
    B, H, T, K, V = *k.shape, v.shape[-1]
    o = torch.zeros(B, H, T, V).to(v)
    h = torch.zeros(B, H, K, V).to(v)
    if initial_state is not None:
        h = initial_state
    if scale is None:
        scale = 1 / (q.shape[-1] ** 0.5)
    q = q * scale
    for i in range(T):
        b_q = q[:, :, i]
        b_k = k[:, :, i]
        b_v = v[:, :, i].clone()
        h = h.clone() * g[:, :, i].exp()[..., None, None]
        b_beta = beta[:, :, i]
        b_v = b_v - (h.clone() * b_k[..., None]).sum(-2)
        b_v = b_v * b_beta[..., None]
        h = h.clone() + b_k.unsqueeze(-1) * b_v.unsqueeze(-2)
        o[:, :, i] = torch.einsum("bhd,bhdm->bhm", b_q, h)
    if not output_final_state:
        h = None
    o = o.transpose(1, 2).contiguous()
    return o, h


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "scale", "gate_logit_normalizer", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 1, 4, 8, 128, 0.5, 0.1, torch.bfloat16),
            (2, 1, 4, 8, 128, 0.5, 1, torch.bfloat16),
            (4, 1, 4, 8, 128, 0.2, 0.1, torch.bfloat16),
            (8, 1, 4, 8, 128, 0.3, 1, torch.bfloat16),
            (16, 1, 4, 8, 128, 0.2, 1, torch.bfloat16),
            (32, 1, 4, 8, 128, 0.2, 1, torch.bfloat16),
            # Qwen3.5/Qwen3.6 local GDN shapes for TP1/2/4/8.
            (2, 1, 16, 16, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 8, 8, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 4, 4, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 2, 2, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 16, 32, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 8, 16, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 2, 4, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 16, 48, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 8, 24, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 4, 12, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 2, 6, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 16, 64, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 8, 32, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 4, 16, 128, 0.2, 1, torch.bfloat16),
            (2, 1, 2, 8, 128, 0.2, 1, torch.bfloat16),
            # Regression for the previously observed TP4 spec-local shape.
            (2, 1, 1, 8, 128, 0.2, 1, torch.bfloat16),
        ]
    ],
)
def test_accuracy_fused_recurrent(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    device = "npu"
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, HV, D, dtype=dtype)
    beta = torch.rand(B, T, HV, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32))
    g = g / gate_logit_normalizer
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32)
    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, beta, g, h0))

    cu_seqlens = torch.arange(B + 1, dtype=torch.long, device=device) * T

    L = B * T
    q_d = q.reshape(1, L, H, D).to(device)
    k_d = k.reshape(1, L, H, D).to(device)
    v_d = v.reshape(1, L, HV, D).to(device)
    g_d = g.reshape(1, L, HV).to(device)
    beta_d = beta.reshape(1, L, HV).to(device)
    ssm_state_indices = torch.arange(B, dtype=torch.int32, device=device)

    ref_chunks = []
    ref_ht_chunks = []
    for i in range(B):
        start, end = cu_seqlens[i].item(), cu_seqlens[i + 1].item()
        q_i = q_d[:, start:end]
        k_i = k_d[:, start:end]
        v_i = v_d[:, start:end]
        g_i = g_d[:, start:end]
        beta_i = beta_d[:, start:end]
        h0_i = h0[i].unsqueeze(0)
        q_i_norm = F.normalize(repeat(q_i, "b t h d -> b t (h g) d", g=HV // H), p=2, dim=-1, eps=1e-6).to(dtype)
        k_i_norm = F.normalize(repeat(k_i, "b t h d -> b t (h g) d", g=HV // H), p=2, dim=-1, eps=1e-6).to(dtype)

        ref_i, ref_ht_i = recurrent_gated_delta_rule_ref(
            q=q_i_norm,
            k=k_i_norm,
            v=v_i,
            beta=beta_i,
            g=g_i,
            scale=scale,
            initial_state=h0_i,
            output_final_state=True,
        )
        ref_chunks.append(ref_i)
        ref_ht_chunks.append(ref_ht_i)

    ref = torch.cat(ref_chunks, dim=1).reshape(B, T, HV, D)
    ref_ht = torch.cat(ref_ht_chunks, dim=0)  # [B, HV, D, D]
    ssm_state_indices = torch.arange(B, dtype=torch.int32, device=device)
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q_d,
        k=k_d,
        v=v_d,
        beta=beta_d,
        g=g_d,
        scale=scale,
        initial_state=h0.clone(),
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        use_qk_l2norm_in_kernel=True,
    )
    tri = tri.reshape(B, T, HV, D)

    torch.testing.assert_close(
        ref.to(torch.float32), tri.to(torch.float32), rtol=0.005, atol=0.01, msg="Output mismatch"
    )

    torch.testing.assert_close(
        ref_ht.to(torch.float32), tri_ht.to(torch.float32), rtol=0.05, atol=0.01, msg="Final state mismatch"
    )


@pytest.mark.parametrize(
    "H, HV",
    [
        (16, 16),
        (8, 8),
        (4, 4),
        (2, 2),
        (16, 32),
        (8, 16),
        (4, 8),
        (2, 4),
        (16, 48),
        (8, 24),
        (4, 12),
        (2, 6),
        (16, 64),
        (8, 32),
        (4, 16),
        (2, 8),
        (1, 8),
    ],
)
def test_accuracy_fused_recurrent_spec_qwen35_shape(H: int, HV: int):
    device = "npu"
    torch.manual_seed(43)
    num_sequences, seq_len, D = 2, 3, 128
    scale = D**-0.5
    dtype = torch.bfloat16

    q = torch.randn(num_sequences, seq_len, H, D, dtype=dtype)
    k = torch.randn(num_sequences, seq_len, H, D, dtype=dtype)
    v = torch.randn(num_sequences, seq_len, HV, D, dtype=dtype)
    beta = torch.rand(num_sequences, seq_len, HV, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(num_sequences, seq_len, HV, dtype=torch.float32))
    state_slots = num_sequences * seq_len
    initial_state = torch.randn(state_slots, HV, D, D, dtype=torch.float32)
    state_indices = torch.arange(state_slots, dtype=torch.int32, device=device).reshape(num_sequences, seq_len)
    num_accepted_tokens = torch.ones(num_sequences, dtype=torch.int32, device=device)

    q, k, v, beta, g, initial_state = map(lambda x: x.to(device), (q, k, v, beta, g, initial_state))
    cu_seqlens = torch.arange(num_sequences + 1, dtype=torch.long, device=device) * seq_len

    q_d = q.reshape(1, num_sequences * seq_len, H, D)
    k_d = k.reshape(1, num_sequences * seq_len, H, D)
    v_d = v.reshape(1, num_sequences * seq_len, HV, D)
    g_d = g.reshape(1, num_sequences * seq_len, HV)
    beta_d = beta.reshape(1, num_sequences * seq_len, HV)

    ref_chunks = []
    ref_ht_chunks = []
    for i in range(num_sequences):
        start, end = cu_seqlens[i].item(), cu_seqlens[i + 1].item()
        q_i = q_d[:, start:end]
        k_i = k_d[:, start:end]
        v_i = v_d[:, start:end]
        g_i = g_d[:, start:end]
        beta_i = beta_d[:, start:end]
        h0_i = initial_state[state_indices[i, 0]].unsqueeze(0)
        q_i_norm = F.normalize(
            repeat(q_i, "b t h d -> b t (h g) d", g=HV // H),
            p=2,
            dim=-1,
            eps=1e-6,
        ).to(dtype)
        k_i_norm = F.normalize(
            repeat(k_i, "b t h d -> b t (h g) d", g=HV // H),
            p=2,
            dim=-1,
            eps=1e-6,
        ).to(dtype)
        ref_i, ref_ht_i = recurrent_gated_delta_rule_ref(
            q=q_i_norm,
            k=k_i_norm,
            v=v_i,
            beta=beta_i,
            g=g_i,
            scale=scale,
            initial_state=h0_i,
            output_final_state=True,
        )
        ref_chunks.append(ref_i)
        ref_ht_chunks.append(ref_ht_i)

    ref = torch.cat(ref_chunks, dim=1).reshape(num_sequences, seq_len, HV, D)
    ref_ht = torch.cat(ref_ht_chunks, dim=0)
    tri, tri_ht = fused_recurrent_gated_delta_rule_spec_fwd(
        q=q_d,
        k=k_d,
        v=v_d,
        beta=beta_d,
        g=g_d,
        scale=scale,
        initial_state=initial_state.clone(),
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=True,
    )
    tri = tri.reshape(num_sequences, seq_len, HV, D)
    tri_ht_last = tri_ht[state_indices[:, -1].to(torch.long)]

    torch.testing.assert_close(
        ref.to(torch.float32),
        tri.to(torch.float32),
        rtol=0.005,
        atol=0.01,
        msg="Spec output mismatch",
    )
    torch.testing.assert_close(
        ref_ht.to(torch.float32),
        tri_ht_last.to(torch.float32),
        rtol=0.05,
        atol=0.01,
        msg="Spec final state mismatch",
    )


def test_accuracy_fused_recurrent_spec_accepted_offsets():
    device = "npu"
    torch.manual_seed(44)
    num_sequences, seq_len, H, HV, D = 3, 4, 8, 16, 128
    scale = 0.5
    dtype = torch.bfloat16

    q = torch.randn(num_sequences, seq_len, H, D, dtype=dtype)
    k = torch.randn(num_sequences, seq_len, H, D, dtype=dtype)
    v = torch.randn(num_sequences, seq_len, HV, D, dtype=dtype)
    beta = torch.rand(num_sequences, seq_len, HV, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(num_sequences, seq_len, HV, dtype=torch.float32))
    state_slots = 32
    initial_state = torch.randn(state_slots, HV, D, D, dtype=torch.float32)

    state_indices_cpu = torch.tensor(
        [[2, 4, 6, 8], [11, 13, 15, 17], [20, 22, 24, 26]],
        dtype=torch.int32,
    )
    num_accepted_tokens_cpu = torch.tensor([1, 2, 3], dtype=torch.int32)

    q, k, v, beta, g, initial_state = map(lambda x: x.to(device), (q, k, v, beta, g, initial_state))
    state_indices = state_indices_cpu.to(device)
    num_accepted_tokens = num_accepted_tokens_cpu.to(device)
    cu_seqlens = torch.arange(num_sequences + 1, dtype=torch.long, device=device) * seq_len

    q_d = q.reshape(1, num_sequences * seq_len, H, D)
    k_d = k.reshape(1, num_sequences * seq_len, H, D)
    v_d = v.reshape(1, num_sequences * seq_len, HV, D)
    g_d = g.reshape(1, num_sequences * seq_len, HV)
    beta_d = beta.reshape(1, num_sequences * seq_len, HV)

    ref_chunks = []
    ref_state_chunks = []
    for seq_idx in range(num_sequences):
        q_i = q_d[:, seq_idx * seq_len : (seq_idx + 1) * seq_len]
        k_i = k_d[:, seq_idx * seq_len : (seq_idx + 1) * seq_len]
        v_i = v_d[:, seq_idx * seq_len : (seq_idx + 1) * seq_len]
        g_i = g_d[:, seq_idx * seq_len : (seq_idx + 1) * seq_len]
        beta_i = beta_d[:, seq_idx * seq_len : (seq_idx + 1) * seq_len]
        accepted_idx = int(num_accepted_tokens_cpu[seq_idx].item()) - 1
        h = initial_state[int(state_indices_cpu[seq_idx, accepted_idx].item())].unsqueeze(0)
        q_i = F.normalize(
            repeat(q_i, "b t h d -> b t (h g) d", g=HV // H),
            p=2,
            dim=-1,
            eps=1e-6,
        ).to(dtype)
        k_i = F.normalize(
            repeat(k_i, "b t h d -> b t (h g) d", g=HV // H),
            p=2,
            dim=-1,
            eps=1e-6,
        ).to(dtype)
        outputs = []
        states = []
        for token_idx in range(seq_len):
            ref_i, h = recurrent_gated_delta_rule_ref(
                q=q_i[:, token_idx : token_idx + 1],
                k=k_i[:, token_idx : token_idx + 1],
                v=v_i[:, token_idx : token_idx + 1],
                beta=beta_i[:, token_idx : token_idx + 1],
                g=g_i[:, token_idx : token_idx + 1],
                scale=scale,
                initial_state=h,
                output_final_state=True,
            )
            outputs.append(ref_i)
            states.append(h.squeeze(0))
        ref_chunks.append(torch.cat(outputs, dim=1))
        ref_state_chunks.append(torch.stack(states, dim=0))

    ref = torch.cat(ref_chunks, dim=1).reshape(num_sequences, seq_len, HV, D)
    ref_states = torch.cat(ref_state_chunks, dim=0)

    tri, tri_ht = fused_recurrent_gated_delta_rule_spec_fwd(
        q=q_d,
        k=k_d,
        v=v_d,
        beta=beta_d,
        g=g_d,
        scale=scale,
        initial_state=initial_state.clone(),
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=True,
    )
    tri = tri.reshape(num_sequences, seq_len, HV, D)
    tri_states = tri_ht[state_indices.reshape(-1).to(torch.long)]

    torch.testing.assert_close(
        ref.to(torch.float32),
        tri.to(torch.float32),
        rtol=0.005,
        atol=0.01,
        msg="Spec output mismatch with accepted offsets",
    )
    torch.testing.assert_close(
        ref_states.to(torch.float32),
        tri_states.to(torch.float32),
        rtol=0.05,
        atol=0.01,
        msg="Spec per-token state mismatch with accepted offsets",
    )

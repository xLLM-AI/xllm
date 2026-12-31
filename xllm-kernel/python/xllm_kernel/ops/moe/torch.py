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

"""NPU mixture-of-experts kernels."""

from __future__ import annotations

from xllm_kernel.platform import current_platform

if current_platform.is_npu():
    import torch
    import torch_npu
    from torch.distributed.distributed_c10d import _resolve_process_group

    from xllm_kernel.ops.activation import clipped_swiglu, silu_and_mul
    from xllm_kernel.ops.collectives import all_to_all_single_
    from xllm_kernel.ops.gemm import grouped_matmul, grouped_matmul_out, has_grouped_matmul_out, pack_fractal_nz
    from xllm_kernel.ops.moe import (
        dequant_swiglu_quant,
        has_fused_moe_gmm1,
        moe_distribute_combine_v2,
        moe_distribute_dispatch_v2,
        moe_gating_top_k,
        moe_gating_top_k_softmax,
        moe_grouped_matmul_swiglu_quant,
        moe_init_routing_v2,
        moe_init_routing_v3,
        moe_token_unpermute,
    )
    from xllm_kernel.ops.moe import mega_moe as _mega_moe
    from xllm_kernel.ops.quantization import dynamic_quant

    # The installed torch_npu runtime uses 1 for int8. Keep this named instead of
    # using a magic value at the call site.
    _TORCH_INT8_DTYPE = 1

    def _unpermute_probs(topk_weights: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """Native unpermute accepts FP32 probabilities for BF16 outputs."""
        if topk_weights.dtype == torch.float32 or topk_weights.dtype == output.dtype:
            return topk_weights
        return topk_weights.to(output.dtype)

    def supports_fused_moe_gmm1(device: torch.device) -> bool:
        """Return whether the fused W8A8 routed GMM1 path is available."""
        return device.type in ("npu", "privateuseone") and has_fused_moe_gmm1()

    def _enable_internal_format() -> None:
        """Enable private NPU formats before casting grouped-MoE weights."""
        torch.npu.config.allow_internal_format = True

    def encode_mega_moe_scale(scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        """Pack caller-prepared FP32 scale/offset into aclnnMegaMoe's int64 encoding."""
        if scale.shape != offset.shape:
            raise ValueError(
                f"MegaMoE weight scale and offset shapes must match: {tuple(scale.shape)} != {tuple(offset.shape)}"
            )
        original_shape = scale.shape
        encoded = torch_npu.npu_trans_quant_param(
            scale.contiguous().reshape(-1),
            offset.contiguous().reshape(-1),
            round_mode=0,
        )
        if encoded.dtype != torch.int64:
            raise RuntimeError(f"MegaMoE encoded weight scale must use int64 storage, got {encoded.dtype}")
        return encoded.reshape(original_shape).contiguous()

    def _grouped_matmul_swiglu_quant_v2(
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        x_scale: torch.Tensor,
        group_list: torch.Tensor,
        *,
        group_list_type: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch_npu.npu_grouped_matmul_swiglu_quant_v2(
            x=x,
            weight=[weight],
            weight_scale=[weight_scale],
            x_scale=x_scale,
            group_list=group_list,
            dequant_mode=0,
            dequant_dtype=0,
            quant_mode=0,
            quant_dtype=_TORCH_INT8_DTYPE,
            group_list_type=group_list_type,
        )

    def _grouped_matmul_gmm2(
        *,
        act_i8: torch.Tensor,
        act_pertoken_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        group_list: torch.Tensor,
        group_list_type: int = 0,
        use_out: bool,
    ) -> torch.Tensor:
        """Allocate a fresh BF16 output for each graph capture."""
        if weight_scale.dtype != torch.bfloat16:
            weight_scale = weight_scale.to(torch.bfloat16)
        output = None
        if use_out:
            output = torch.empty((act_i8.shape[0], weight.shape[-1]), dtype=torch.bfloat16, device=act_i8.device)

        if output is not None and has_grouped_matmul_out():
            return grouped_matmul_out(
                act_i8,
                weight,
                weight_scale,
                act_pertoken_scale,
                group_list,
                split_item=2,
                group_type=0,
                group_list_type=group_list_type,
                output=output,
            )

        result = grouped_matmul(
            x=[act_i8],
            weight=[weight],
            scale=[weight_scale],
            per_token_scale=[act_pertoken_scale],
            split_item=2,
            group_list_type=group_list_type,
            group_type=0,
            group_list=group_list,
            output_dtype=torch.bfloat16,
        )[0]
        if output is not None:
            output.copy_(result)
            return output
        return result

    def supports_cutlass_moe(device: torch.device) -> bool:
        """Return whether ``device`` has the native expert GEMMs.

        Args:
            device: Device the MoE layer will run on.

        Returns:
            Always ``False``; NPU routes grouped experts through
            :func:`grouped_moe` instead.
        """
        del device
        return False

    def prepare_grouped_moe_weights(
        w13: torch.Tensor,
        w2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Lay out grouped expert weights for the grouped-matmul kernels.

        Args:
            w13: Gate and up projections of every expert.
            w2: Down projection of every expert.

        Returns:
            The two weights in the fractal-NZ format the grouped kernels expect.
        """
        _enable_internal_format()
        return pack_fractal_nz(w13), pack_fractal_nz(w2)

    def format_cast_nz(weight: torch.Tensor) -> torch.Tensor:
        """Cast a single weight tensor to fractal-NZ format."""
        _enable_internal_format()
        return pack_fractal_nz(weight)

    def _grouped_moe_impl(
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        correction_bias: torch.Tensor | None,
        topk: int,
        topk_group: int,
        num_expert_groups: int,
        renormalize: bool,
        routed_scaling_factor: float,
        active_expert_range: list[int] | None = None,
        *,
        expert_tokens_num_type: int = 0,
        group_list_type: int = 0,
        use_out: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route and run grouped quantized experts as one fused operator.

        Args:
            hidden_states: Hidden states of shape ``[num_tokens, hidden_size]``.
            gating_output: Router logits of shape ``[num_tokens, num_experts]``.
            w13: Quantized gate and up projections of every expert.
            w2: Quantized down projection of every expert.
            w13_scale: FP32 dequantization scales of ``w13``, prepared by the caller.
            w2_scale: BF16 dequantization scales of ``w2``, prepared by the caller.
            correction_bias: Router bias added before group selection.
            topk: Experts selected per token.
            topk_group: Groups selected per token.
            num_expert_groups: Expert groups the router splits experts into.
            renormalize: Whether to rescale the selected weights to sum to one.
            routed_scaling_factor: Model-specific scale applied to selected routing
                weights before expert computation.
            active_expert_range: ``[start, end)`` of global expert indices handled
                by this rank.  Defaults to ``[0, num_experts]`` (all experts).

        Returns:
            The grouped expert output, routing probabilities and source row
            indices.  The first tensor is still in permuted expert-token order;
            callers choose either the legacy unpermute path or the fused finalize
            path.
        """
        if correction_bias is not None and correction_bias.dtype != gating_output.dtype:
            correction_bias = correction_bias.to(gating_output.dtype)
        topk_weights, topk_ids, _ = moe_gating_top_k(
            gating_output,
            k=topk,
            bias=correction_bias,
            k_group=topk_group,
            group_count=num_expert_groups,
            group_select_mode=1,
            renorm=1 if renormalize else 0,
            norm_type=1,
            routed_scaling_factor=routed_scaling_factor,
            eps=1e-20,
        )
        output, sorted_indices = _moe_expert_compute_impl(
            hidden_states,
            topk_ids,
            w13,
            w2,
            w13_scale,
            w2_scale,
            num_experts=gating_output.shape[1],
            active_expert_range=active_expert_range,
            expert_tokens_num_type=expert_tokens_num_type,
            group_list_type=group_list_type,
            use_out=use_out,
        )
        if active_expert_range is not None and active_expert_range != [0, gating_output.shape[1]]:
            local_mask = (topk_ids >= active_expert_range[0]) & (topk_ids < active_expert_range[1])
            topk_weights = topk_weights * local_mask
        return output, _unpermute_probs(topk_weights, output), sorted_indices

    @torch.library.custom_op("xllm_python::grouped_moe", mutates_args=())
    def grouped_moe(
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        correction_bias: torch.Tensor | None,
        topk: int,
        topk_group: int,
        num_expert_groups: int,
        renormalize: bool,
        routed_scaling_factor: float,
        active_expert_range: list[int] | None = None,
        *,
        expert_tokens_num_type: int = 0,
        group_list_type: int = 0,
        use_out: bool = False,
    ) -> torch.Tensor:
        """Run grouped experts and preserve the legacy unpermuted output API."""
        output, probs, sorted_indices = _grouped_moe_impl(
            hidden_states,
            gating_output,
            w13,
            w2,
            w13_scale,
            w2_scale,
            correction_bias,
            topk,
            topk_group,
            num_expert_groups,
            renormalize,
            routed_scaling_factor,
            active_expert_range,
            expert_tokens_num_type=expert_tokens_num_type,
            group_list_type=group_list_type,
            use_out=use_out,
        )
        return moe_token_unpermute(
            permuted_tokens=output,
            sorted_indices=sorted_indices,
            probs=probs,
        )

    @torch.library.custom_op("xllm_python::grouped_moe_with_routing", mutates_args=())
    def grouped_moe_with_routing(
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        correction_bias: torch.Tensor | None,
        topk: int,
        topk_group: int,
        num_expert_groups: int,
        renormalize: bool,
        routed_scaling_factor: float,
        active_expert_range: list[int] | None = None,
        *,
        expert_tokens_num_type: int = 0,
        group_list_type: int = 0,
        use_out: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return grouped output and routing metadata for fused finalization.

        This variant deliberately leaves the grouped output permuted.  It is used
        only by the EP=1 GLM Unified FinalizeRouting prototype; the legacy
        ``grouped_moe`` API above still performs token unpermutation internally.
        """
        return _grouped_moe_impl(
            hidden_states,
            gating_output,
            w13,
            w2,
            w13_scale,
            w2_scale,
            correction_bias,
            topk,
            topk_group,
            num_expert_groups,
            renormalize,
            routed_scaling_factor,
            active_expert_range,
            expert_tokens_num_type=expert_tokens_num_type,
            group_list_type=group_list_type,
            use_out=use_out,
        )

    def _group_gemm(
        *,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor | None,
        per_token_scale: torch.Tensor | None,
        group_list: torch.Tensor,
        split_item: int,
        group_type: int,
        group_list_type: int,
        output_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        outputs = grouped_matmul(
            x=[x],
            weight=[weight],
            scale=None if scale is None else [scale],
            per_token_scale=None if per_token_scale is None else [per_token_scale],
            group_list=group_list,
            split_item=split_item,
            group_type=group_type,
            group_list_type=group_list_type,
            output_dtype=output_dtype,
        )
        return outputs[0]

    @torch.library.custom_op("xllm_python::grouped_moe_bf16", mutates_args=())
    def grouped_moe_bf16(
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        num_total_experts: int,
        start_expert_id: int,
        swiglu_limit: float = 0.0,
        router_weight_before_down: bool = False,
    ) -> torch.Tensor:
        if router_weight_before_down and hidden_states.shape[0] == 0:
            return torch.empty_like(hidden_states, dtype=torch.float32)
        num_experts_per_rank = w13.shape[0]
        active_expert_range = [start_expert_id, start_expert_id + num_experts_per_rank]
        expanded_hidden, expanded_row_idx, group_list, _ = moe_init_routing_v2(
            hidden_states,
            topk_ids,
            scale=None,
            expert_num=num_total_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=active_expert_range,
            quant_mode=-1,
        )
        group_list = group_list[:num_experts_per_rank]
        gate_up = _group_gemm(
            x=expanded_hidden,
            weight=w13,
            scale=None,
            per_token_scale=None,
            group_list=group_list,
            split_item=2,
            group_type=0,
            group_list_type=1,
            output_dtype=hidden_states.dtype,
        )
        clamp_swiglu = 0.0 < swiglu_limit < 1_000_000.0
        if router_weight_before_down or clamp_swiglu:
            if clamp_swiglu:
                activated = clipped_swiglu(gate_up, swiglu_limit)
            else:
                gate, up = gate_up.chunk(2, dim=-1)
                activated = torch.nn.functional.silu(gate.float()) * up.float()
            if router_weight_before_down:
                local_expert_mask = (topk_ids >= active_expert_range[0]) & (topk_ids < active_expert_range[1])
                packed_weights = torch.zeros_like(topk_weights.reshape(-1))
                # Foreign routes may alias local rows; their zeros must not overwrite packed local tokens.
                packed_weights.scatter_add_(
                    0, expanded_row_idx.abs().long(), (topk_weights * local_expert_mask).reshape(-1)
                )
                activated = activated * packed_weights.unsqueeze(-1)
            activated = activated.to(hidden_states.dtype)
        else:
            activated = silu_and_mul(gate_up)
        expert_output = _group_gemm(
            x=activated,
            weight=w2,
            scale=None,
            per_token_scale=None,
            group_list=group_list,
            split_item=2,
            group_type=0,
            group_list_type=1,
            output_dtype=hidden_states.dtype,
        )
        if router_weight_before_down:
            # Grouped GEMM leaves padding uninitialized; clear it before unpermute to avoid NaNs.
            valid = torch.arange(expert_output.shape[0], device=expert_output.device) < group_list.sum()
            expert_output = torch.where(valid.unsqueeze(-1), expert_output, 0).float()
            probs = local_expert_mask.float()
            sorted_indices = expanded_row_idx.abs()
        elif start_expert_id == 0 and num_experts_per_rank == num_total_experts:
            # The rank owns every expert, so no route is foreign: the local mask is
            # all ones and routing marks no row with a negative index. Skipping the
            # mask and the abs that exist for the expert-parallel case removes five
            # elementwise kernels per layer, which the captured decode graph pays
            # for on every step.
            probs = _unpermute_probs(topk_weights, expert_output)
            sorted_indices = expanded_row_idx
        else:
            local_expert_mask = (topk_ids >= active_expert_range[0]) & (topk_ids < active_expert_range[1])
            probs = _unpermute_probs(topk_weights * local_expert_mask, expert_output)
            sorted_indices = expanded_row_idx.abs()
        return moe_token_unpermute(
            permuted_tokens=expert_output,
            sorted_indices=sorted_indices,
            probs=probs,
        )

    @torch.library.custom_op("xllm_python::grouped_moe_with_selected_experts", mutates_args=())
    def grouped_moe_with_selected_experts(
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        num_total_experts: int,
        start_expert_id: int,
        swiglu_limit: float = 0.0,
        fuse_input_quantization: bool = False,
    ) -> torch.Tensor:
        local_expert_count = w13.shape[0]
        active_range = [start_expert_id, start_expert_id + local_expert_count]
        if start_expert_id < 0 or active_range[1] > num_total_experts:
            raise ValueError(f"active expert range {active_range} is outside [0, {num_total_experts})")
        if w2.shape[0] != local_expert_count:
            raise ValueError("gate/up and down weights must have the same number of experts")
        expanded_input, expanded_row_idx, expert_tokens, pertoken_scale = moe_init_routing_v2(
            hidden_states,
            topk_ids,
            scale=None,
            expert_num=num_total_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=active_range,
            quant_mode=1 if fuse_input_quantization else -1,
        )

        if expert_tokens.numel() < local_expert_count:
            raise RuntimeError("npu_moe_init_routing_v2 returned fewer groups than local experts")
        if not fuse_input_quantization:
            expanded_input, pertoken_scale = dynamic_quant(expanded_input)
        output = _grouped_w8a8_experts(
            expanded_input,
            pertoken_scale,
            expert_tokens[:local_expert_count],
            w13,
            w2,
            w13_scale,
            w2_scale,
            hidden_states.dtype,
            swiglu_limit,
        )
        topk_weights = topk_weights * ((topk_ids >= active_range[0]) & (topk_ids < active_range[1]))
        return moe_token_unpermute(
            permuted_tokens=output,
            sorted_indices=expanded_row_idx.abs(),
            probs=_unpermute_probs(topk_weights, output),
        )

    def _grouped_w8a8_experts(
        quantized_expand_x: torch.Tensor,
        input_scale: torch.Tensor,
        group_list: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        output_dtype: torch.dtype,
        swiglu_limit: float,
        swiglu_alpha: float = 1.0,
        swiglu_beta: float = 0.0,
    ) -> torch.Tensor:
        if quantized_expand_x.dtype != torch.int8 or input_scale.dtype != torch.float32:
            raise TypeError("W8A8 dispatch must return INT8 activations and FP32 per-token scales")
        if input_scale.numel() != quantized_expand_x.shape[0]:
            raise ValueError("W8A8 dispatch scale rows must match expanded activations")
        if quantized_expand_x.shape[0] == 0:
            return torch.empty((0, w2.shape[-1]), dtype=output_dtype, device=quantized_expand_x.device)
        gemm1_out = _group_gemm(
            x=quantized_expand_x,
            weight=w13,
            scale=None,
            per_token_scale=None,
            group_list=group_list,
            split_item=2,
            group_type=0,
            group_list_type=1,
            output_dtype=torch.int32,
        )
        act_i8, act_scale = dequant_swiglu_quant(
            x=gemm1_out,
            weight_scale=w13_scale,
            activation_scale=input_scale,
            bias=None,
            quant_scale=None,
            quant_offset=None,
            group_index=group_list,
            activate_left=True,
            quant_mode=1,
            swiglu_mode=1,
            clamp_limit=swiglu_limit,
            glu_alpha=swiglu_alpha,
            glu_bias=swiglu_beta,
        )
        return _group_gemm(
            x=act_i8,
            weight=w2,
            scale=w2_scale,
            per_token_scale=act_scale,
            group_list=group_list,
            split_item=2,
            group_type=0,
            group_list_type=1,
            output_dtype=output_dtype,
        )

    @torch.library.custom_op("xllm_python::ep_moe_w8a8", mutates_args=())
    def ep_moe_w8a8(
        hidden: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        group_ep: str,
        ep_size: int,
        ep_rank: int,
        num_experts: int,
        x_active_mask: torch.Tensor | None = None,
        swiglu_limit: float = 10.0,
        use_all_to_all: bool = False,
        swiglu_alpha: float = 1.0,
        swiglu_beta: float = 0.0,
    ) -> torch.Tensor:
        """Run routed W8A8 experts with EP transport selected by ``use_all_to_all``.

        MC2 (default) uses uniform padded source rows and separate
        npu_moe_distribute_dispatch/combine. All-to-all uses a quantized
        variable-size exchange in eager execution. Pass the HCCL communicator
        name for MC2 or the c10d group name for all-to-all. Every rank must participate in
        either transport, including ranks whose source mask is all false or whose
        local experts receive zero tokens. The caller owns token sharding, the
        final routed scaling, shared experts, and restoration to the TP layout.
        """

        if hidden.ndim < 2:
            raise ValueError(f"EP MoE hidden must have at least 2 dimensions, got {hidden.ndim}")
        if hidden.shape[-1] == 0:
            raise ValueError("EP MoE hidden size must be greater than zero")
        if hidden.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(f"EP MoE hidden must use bfloat16 or float16, got {hidden.dtype}")
        if topk_ids.ndim < 2 or topk_ids.shape[-1] == 0:
            raise ValueError("EP MoE topk_ids must have at least 2 dimensions and a non-empty top-k dimension")
        if topk_weights.shape != topk_ids.shape:
            raise ValueError(
                "EP MoE topk_weights and topk_ids shapes must match: "
                f"{tuple(topk_weights.shape)} != {tuple(topk_ids.shape)}"
            )
        num_tokens = hidden.numel() // hidden.shape[-1]
        if topk_ids.numel() != num_tokens * topk_ids.shape[-1]:
            raise ValueError(
                "EP MoE routing token count must match hidden: "
                f"expected {num_tokens}, got {topk_ids.numel() // topk_ids.shape[-1]}"
            )
        if topk_ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError(f"EP MoE topk_ids must use an integer dtype, got {topk_ids.dtype}")
        if not torch.is_floating_point(topk_weights):
            raise TypeError(f"EP MoE topk_weights must use a floating-point dtype, got {topk_weights.dtype}")
        if not group_ep:
            raise ValueError("EP MoE group_ep must be non-empty")
        if ep_size <= 1:
            raise ValueError(f"EP MoE ep_size must be greater than one, got {ep_size}")
        if ep_rank < 0 or ep_rank >= ep_size:
            raise ValueError(f"EP MoE ep_rank {ep_rank} is outside [0, {ep_size})")
        if num_experts <= 0 or num_experts % ep_size != 0:
            raise ValueError(f"EP MoE num_experts must be positive and divisible by ep_size: {num_experts} / {ep_size}")

        local_experts = num_experts // ep_size
        if w13.ndim != 3 or w2.ndim != 3:
            raise ValueError("EP MoE weights must have expert, input, and output dimensions")
        if w13.shape[0] != local_experts or w2.shape[0] != local_experts:
            raise ValueError(
                f"EP MoE weights must contain {local_experts} local experts, got {w13.shape[0]} and {w2.shape[0]}"
            )
        if w13.dtype != torch.int8 or w2.dtype != torch.int8:
            raise TypeError(f"EP MoE W8A8 weights must use int8, got {w13.dtype} and {w2.dtype}")
        if w13.shape[1] != hidden.shape[-1] or w2.shape[2] != hidden.shape[-1] or w13.shape[2] != 2 * w2.shape[1]:
            raise ValueError("EP MoE weight dimensions must match hidden size and paired gate/up projections")
        if w13_scale.shape != (local_experts, w13.shape[2]) or w2_scale.shape != (local_experts, w2.shape[2]):
            raise ValueError("EP MoE scale shapes must match each local expert's output channels")
        if w13_scale.dtype != torch.float32:
            raise TypeError(f"EP MoE w13_scale must be FP32 for dequant_swiglu_quant, got {w13_scale.dtype}")
        # npu_grouped_matmul's per-token type table pairs BF16 activations with
        # BF16 w2 scales and FP16 activations with FP32 w2 scales.
        expected_w2_scale_dtype = torch.bfloat16 if hidden.dtype == torch.bfloat16 else torch.float32
        if w2_scale.dtype != expected_w2_scale_dtype:
            raise TypeError(
                f"EP MoE w2_scale must use {expected_w2_scale_dtype} for {hidden.dtype} activations, got {w2_scale.dtype}"
            )

        tensors = {
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "w13": w13,
            "w2": w2,
            "w13_scale": w13_scale,
            "w2_scale": w2_scale,
        }
        for name, tensor in tensors.items():
            if tensor.device != hidden.device:
                raise ValueError(f"EP MoE {name} must be on {hidden.device}, got {tensor.device}")

        if x_active_mask is not None:
            if x_active_mask.ndim != 1 or x_active_mask.numel() != num_tokens:
                raise ValueError(f"EP MoE x_active_mask must be 1D with {num_tokens} elements")
            if x_active_mask.dtype != torch.bool:
                raise TypeError(f"EP MoE x_active_mask must use bool, got {x_active_mask.dtype}")
            if x_active_mask.device != hidden.device:
                raise ValueError(f"EP MoE x_active_mask must be on {hidden.device}, got {x_active_mask.device}")
        if use_all_to_all:
            # The custom op accepts a string, so the caller passes the c10d group name.
            group = _resolve_process_group(group_ep)
            if group.size() != ep_size or group.rank() != ep_rank:
                raise ValueError("All-to-AllV process group does not match the configured EP layout")
            flat = hidden.reshape(-1, hidden.shape[-1])
            mask = x_active_mask
            if mask is None:
                mask = torch.ones(flat.shape[0], dtype=torch.bool, device=flat.device)
            active = flat[mask]
            ids = topk_ids.reshape(flat.shape[0], -1)[mask].to(torch.int32).contiguous()
            weights = topk_weights.reshape(flat.shape[0], -1)[mask].to(torch.float32).contiguous()
            local_experts = num_experts // ep_size
            width = flat.shape[-1]

            if active.shape[0]:
                # Use the same input quantizer as MC2/selected experts. Routing's
                # fused quantization is not a numerical substitute at half ties.
                expanded, row_map, counts, _ = moe_init_routing_v2(
                    active,
                    ids,
                    scale=None,
                    expert_num=num_experts,
                    expert_tokens_num_type=1,
                    expert_tokens_num_flag=True,
                    active_expert_range=[0, num_experts],
                    quant_mode=-1,
                )
                quantized, scales = dynamic_quant(expanded)
                if scales is None:
                    raise RuntimeError("dynamic_quant did not return a per-token scale")
                counts = counts[:num_experts].to(torch.int64).contiguous()
                packed = torch.cat((quantized, scales.contiguous().view(torch.int8).reshape(-1, 4)), dim=1)
            else:
                counts = torch.zeros(num_experts, dtype=torch.int64, device=flat.device)
                row_map = torch.empty(0, dtype=torch.int32, device=flat.device)
                packed = torch.empty((0, width + 4), dtype=torch.int8, device=flat.device)

            # Exchange only destination expert counts, not the full routing histogram.
            received_counts = torch.empty_like(counts)
            torch.distributed.all_to_all_single(received_counts, counts, group=group)
            # One host transfer is necessary for PyTorch's variable split-size ABI.
            host_counts = torch.stack((counts, received_counts)).cpu().reshape(2, ep_size, local_experts)
            send_splits = host_counts[0].sum(1).tolist()
            recv_splits = host_counts[1].sum(1).tolist()
            recv_rows = sum(recv_splits)
            received = packed.new_empty((recv_rows, *packed.shape[1:]))
            all_to_all_single_(received, packed, group, output_split_sizes=recv_splits, input_split_sizes=send_splits)

            # AllToAll emits source-major/expert-minor blocks. Group them by expert
            # for the same GEMMs used by MC2, then undo this permutation before
            # returning. Expert IDs are small exact integers in FP32. Integer
            # ArgSort falls back to AiCPU on this runtime; FP32 keeps this
            # permutation on AiCore.
            expert_ids = torch.arange(local_experts, dtype=torch.float32, device=flat.device).repeat(ep_size)
            recv_experts = torch.repeat_interleave(expert_ids, received_counts, output_size=recv_rows)
            order = torch.argsort(recv_experts, stable=True)
            received_i8 = received[:, :width].contiguous().index_select(0, order)
            received_scale = received[:, width:].contiguous().view(torch.float32).reshape(-1).index_select(0, order)
            group_list = received_counts.reshape(ep_size, local_experts).sum(0)
            expert_output = _grouped_w8a8_experts(
                received_i8,
                received_scale,
                group_list,
                w13,
                w2,
                w13_scale,
                w2_scale,
                hidden.dtype,
                swiglu_limit,
                swiglu_alpha,
                swiglu_beta,
            )
            unsorted = torch.empty_like(expert_output)
            unsorted.index_copy_(0, order, expert_output)
            returned = unsorted.new_empty((sum(send_splits), *unsorted.shape[1:]))
            all_to_all_single_(returned, unsorted, group, output_split_sizes=send_splits, input_split_sizes=recv_splits)
            output = torch.zeros_like(flat)
            if active.shape[0]:
                restored = moe_token_unpermute(
                    permuted_tokens=returned,
                    sorted_indices=row_map.abs().to(torch.int32),
                    probs=weights,
                )
                output[mask] = restored
            return output.reshape(hidden.shape)

        original_shape = hidden.shape
        topk = topk_ids.shape[-1]
        hidden_2d = hidden.reshape(-1, hidden.shape[-1]).contiguous()
        topk_ids_2d = topk_ids.reshape(-1, topk).to(torch.int32).contiguous()
        topk_weights_2d = topk_weights.reshape(-1, topk).to(torch.float32).contiguous()
        active_mask = x_active_mask.contiguous() if x_active_mask is not None else None

        if hidden_2d.shape[0] > 512:
            raise ValueError("A3 MC2 dispatch supports at most 512 source rows per rank")
        (
            expand_x,
            _dynamic_scale,
            assist_info_for_combine,
            expert_token_nums,
            ep_recv_counts,
            tp_recv_counts,
            _expand_scales,
        ) = moe_distribute_dispatch_v2(
            x=hidden_2d,
            expert_ids=topk_ids_2d,
            x_active_mask=active_mask,
            group_ep=group_ep,
            ep_world_size=ep_size,
            ep_rank_id=ep_rank,
            moe_expert_num=num_experts,
        )

        if expand_x.shape[0]:
            quantized_x, input_scale = dynamic_quant(expand_x)
            if input_scale is None:
                raise RuntimeError("dynamic_quant did not return a per-token scale")
        else:
            quantized_x = torch.empty_like(expand_x, dtype=torch.int8)
            input_scale = torch.empty(0, dtype=torch.float32, device=hidden.device)
        expert_output = _grouped_w8a8_experts(
            quantized_x,
            input_scale,
            expert_token_nums.to(torch.int64).contiguous(),
            w13,
            w2,
            w13_scale,
            w2_scale,
            hidden.dtype,
            swiglu_limit,
            swiglu_alpha,
            swiglu_beta,
        )
        routed_output = moe_distribute_combine_v2(
            expand_x=expert_output,
            expert_ids=topk_ids_2d,
            assist_info_for_combine=assist_info_for_combine,
            ep_send_counts=ep_recv_counts,
            expert_scales=topk_weights_2d,
            tp_send_counts=tp_recv_counts,
            x_active_mask=active_mask,
            group_ep=group_ep,
            ep_world_size=ep_size,
            ep_rank_id=ep_rank,
            moe_expert_num=num_experts,
        )
        return routed_output.reshape(original_shape)

    def moe_fused_topk(
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
        scoring_func: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select the routed experts of every token.

        Args:
            gating_output: Router logits of shape ``[num_tokens, num_experts]``.
            topk: Experts selected per token.
            renormalize: Whether to rescale the selected weights to sum to one.
            scoring_func: Router scoring function, ``"softmax"`` or ``"sigmoid"``.

        Returns:
            Routing weights and expert indices, both ``[num_tokens, topk]``.
        """
        if scoring_func != "softmax":
            raise NotImplementedError("NPU moe_fused_topk currently supports softmax routing only")
        return moe_gating_top_k_softmax(
            gating_output,
            topk,
            renormalize,
        )

    def cutlass_fused_moe(
        input: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        fc1_expert_weights: torch.Tensor,
        fc2_expert_weights: torch.Tensor,
        tp_size: int,
        tp_rank: int,
        ep_size: int,
        ep_rank: int,
    ) -> torch.Tensor:
        """Run the routed experts through the CUTLASS grouped GEMMs.

        Args:
            input: Hidden states of shape ``[num_tokens, hidden_size]``.
            token_selected_experts: Expert index per token and slot.
            token_final_scales: Routing weight per token and slot.
            fc1_expert_weights: Gate and up projections of every expert.
            fc2_expert_weights: Down projection of every expert.
            tp_size: Tensor-parallel world size.
            tp_rank: Tensor-parallel rank.
            ep_size: Expert-parallel world size.
            ep_rank: Expert-parallel rank.

        Returns:
            Hidden states of shape ``[num_tokens, hidden_size]``.
        """
        del (
            input,
            token_selected_experts,
            token_final_scales,
            fc1_expert_weights,
            fc2_expert_weights,
            tp_size,
            tp_rank,
            ep_size,
            ep_rank,
        )
        raise NotImplementedError("cutlass_fused_moe is a CUDA library kernel; the NPU equivalent is grouped_moe")

    def fused_moe(
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
    ) -> torch.Tensor:
        """Run unquantized experts over pre-computed routing.

        Args:
            hidden_states: Hidden states of shape ``[num_tokens, hidden_size]``.
            topk_ids: Expert index per token and slot.
            topk_weights: Routing weight per token and slot.
            w13: Gate and up projections of every expert.
            w2: Down projection of every expert.

        Returns:
            Hidden states of shape ``[num_tokens, hidden_size]``.
        """
        del hidden_states, topk_ids, topk_weights, w13, w2
        raise NotImplementedError("fused_moe has no NPU kernel")

    @torch.library.custom_op("xllm_python::moe_gate_routing", mutates_args=())
    def moe_gate_routing(
        gating_output: torch.Tensor,
        correction_bias: torch.Tensor | None,
        topk: int,
        topk_group: int,
        num_expert_groups: int,
        renormalize: bool,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gate routing: select top-k experts per token from logits."""
        if correction_bias is not None and correction_bias.dtype != gating_output.dtype:
            correction_bias = correction_bias.to(gating_output.dtype)
        topk_weights, topk_ids, _ = moe_gating_top_k(
            gating_output,
            k=topk,
            bias=correction_bias,
            k_group=topk_group,
            group_count=num_expert_groups,
            group_select_mode=1,
            renorm=1 if renormalize else 0,
            norm_type=1,
            routed_scaling_factor=routed_scaling_factor,
            eps=1e-20,
        )
        return topk_weights, topk_ids

    def mega_moe(
        context: torch.Tensor,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor | None,
        w2_scale: torch.Tensor | None,
        num_experts: int,
        ep_size: int,
        ccl_buffer_size: int,
        num_max_tokens_per_rank: int,
        x_active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse EP dispatch, SwiGLU experts, and combine for BF16 or W8A8."""
        if (w13_scale is None) != (w2_scale is None):
            raise ValueError("MegaMoe weight scales must be provided for both projections or neither")
        use_w8a8 = w13_scale is not None
        weight1 = [w13] if use_w8a8 else list(w13.unbind(dim=0))
        weight2 = [w2] if use_w8a8 else list(w2.unbind(dim=0))
        output, _ = _mega_moe(
            context,
            hidden_states,
            topk_ids,
            topk_weights,
            weight1,
            weight2,
            [w13_scale] if w13_scale is not None else [],
            [w2_scale] if w2_scale is not None else [],
            num_experts,
            ep_size,
            ccl_buffer_size,
            num_max_tokens_per_rank,
            x_active_mask,
        )
        return output

    def _moe_expert_compute_impl(
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        num_experts: int | None = None,
        active_expert_range: list[int] | None = None,
        expert_tokens_num_type: int = 0,
        group_list_type: int = 0,
        use_out: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run preselected experts and return their output and source row indices."""
        num_experts = w13.shape[0] if num_experts is None else num_experts
        expert_range = active_expert_range if active_expert_range is not None else [0, num_experts]
        use_fused_gmm1 = (
            expert_range[0] == 0
            and expert_range[1] == num_experts
            and expert_tokens_num_type == 0
            and group_list_type == 0
            and supports_fused_moe_gmm1(hidden_states.device)
        )
        if use_fused_gmm1:
            sorted_hidden_i8, expanded_row_idx, group_list, pertoken_scale = moe_init_routing_v3(
                hidden_states,
                topk_ids,
                active_num=0,
                expert_num=num_experts,
                active_expert_range=expert_range,
            )
        else:
            sorted_hidden_i8, expanded_row_idx, group_list, pertoken_scale = moe_init_routing_v2(
                hidden_states,
                topk_ids,
                scale=None,
                expert_num=num_experts,
                # Match the grouped matmul group-list format requested by the model.
                expert_tokens_num_type=expert_tokens_num_type,
                expert_tokens_num_flag=True,
                active_expert_range=expert_range,
                quant_mode=1,
            )
        num_local_experts = expert_range[1] - expert_range[0]
        if group_list.numel() > num_local_experts:
            group_list = group_list[:num_local_experts]
        if use_fused_gmm1:
            act_i8, act_pt = moe_grouped_matmul_swiglu_quant(
                sorted_hidden_i8,
                w13,
                w13_scale,
                pertoken_scale,
                group_list,
            )
            # Routing V3 produces [expert_id, token_count] pairs.  The fused
            # gate-up operator and the following down projection share this
            # metadata format; converting it to cumulative offsets changes the
            # group-list contract expected by the paired grouped matmul.
            gmm2_group_list = group_list
            gmm2_group_list_type = 2
        else:
            act_i8, act_pt = _grouped_matmul_swiglu_quant_v2(
                sorted_hidden_i8,
                w13,
                w13_scale,
                pertoken_scale,
                group_list,
                group_list_type=group_list_type,
            )
            gmm2_group_list = group_list
            gmm2_group_list_type = group_list_type
        # GMM1 has consumed these routed inputs on the same stream. Release their
        # large storage before allocating the expanded BF16 down-projection output.
        del sorted_hidden_i8, pertoken_scale
        output = _grouped_matmul_gmm2(
            act_i8=act_i8,
            act_pertoken_scale=act_pt,
            weight=w2,
            weight_scale=w2_scale,
            group_list=gmm2_group_list,
            group_list_type=gmm2_group_list_type,
            use_out=use_out,
        )
        # RoutingV3 is used only for the full-load, all-expert path here; with
        # row_idx_type=gather and no dropped experts its indices are non-negative.
        # EP/partial and V2 paths keep the sentinel-safe abs.
        sorted_indices = expanded_row_idx if use_fused_gmm1 else expanded_row_idx.abs()
        return output, sorted_indices

    @torch.library.custom_op("xllm_python::moe_expert_compute", mutates_args=())
    def moe_expert_compute(
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        use_out: bool = False,
    ) -> torch.Tensor:
        """Expert dispatch + grouped matmul + combine (gate-free)."""
        output, sorted_indices = _moe_expert_compute_impl(
            hidden_states,
            topk_ids,
            w13,
            w2,
            w13_scale,
            w2_scale,
            use_out=use_out,
        )
        return moe_token_unpermute(
            permuted_tokens=output,
            sorted_indices=sorted_indices,
            probs=_unpermute_probs(topk_weights, output),
        )

    def moe_expert_compute_with_routing(
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        use_out: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run preselected experts without unpermuting their output.

        Gate-overlap FinalizeRouting uses this variant so the native finalize op
        receives the expert-token permutation and its matching probabilities.
        """
        output, sorted_indices = _moe_expert_compute_permuted(
            hidden_states,
            topk_ids,
            w13,
            w2,
            w13_scale,
            w2_scale,
            use_out=use_out,
        )
        # Keep the unchanged probabilities outside the custom-op output boundary:
        # returning them from that op would require a clone to avoid input aliasing.
        return output, _unpermute_probs(topk_weights, output), sorted_indices

    @torch.library.custom_op("xllm_python::moe_expert_compute_permuted", mutates_args=())
    def _moe_expert_compute_permuted(
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        use_out: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expose only newly produced tensors across the custom-op boundary."""
        return _moe_expert_compute_impl(
            hidden_states,
            topk_ids,
            w13,
            w2,
            w13_scale,
            w2_scale,
            use_out=use_out,
        )

    @torch.library.custom_op("xllm_python::moe_token_dispatch", mutates_args=())
    def moe_token_dispatch(
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return moe_init_routing_v2(
            hidden_states,
            topk_ids,
            scale=None,
            expert_num=num_experts,
            expert_tokens_num_type=0,
            expert_tokens_num_flag=True,
            active_expert_range=[0, num_experts],
            quant_mode=1,
        )

    @torch.library.custom_op("xllm_python::moe_gmm1", mutates_args=())
    def moe_gmm1(
        sorted_hidden_i8: torch.Tensor,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        pertoken_scale: torch.Tensor,
        group_list: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _grouped_matmul_swiglu_quant_v2(sorted_hidden_i8, w13, w13_scale, pertoken_scale, group_list)

    @torch.library.custom_op("xllm_python::moe_gmm2_combine", mutates_args=())
    def moe_gmm2_combine(
        act_i8: torch.Tensor,
        act_pertoken_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        group_list: torch.Tensor,
        expanded_row_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        use_out: bool = False,
    ) -> torch.Tensor:
        output = _grouped_matmul_gmm2(
            act_i8=act_i8,
            act_pertoken_scale=act_pertoken_scale,
            weight=w2,
            weight_scale=w2_scale,
            group_list=group_list,
            use_out=use_out,
        )
        return moe_token_unpermute(
            permuted_tokens=output,
            sorted_indices=expanded_row_idx.abs(),
            probs=_unpermute_probs(topk_weights, output),
        )

    __all__ = [
        "cutlass_fused_moe",
        "encode_mega_moe_scale",
        "ep_moe_w8a8",
        "format_cast_nz",
        "fused_moe",
        "grouped_moe",
        "grouped_moe_bf16",
        "grouped_moe_with_routing",
        "grouped_moe_with_selected_experts",
        "mega_moe",
        "moe_expert_compute",
        "moe_expert_compute_with_routing",
        "moe_fused_topk",
        "moe_gate_routing",
        "moe_gmm1",
        "moe_gmm2_combine",
        "moe_token_dispatch",
        "prepare_grouped_moe_weights",
        "supports_cutlass_moe",
        "supports_fused_moe_gmm1",
    ]

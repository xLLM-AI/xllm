# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""MindIE-SD RainFusion for unpadded Wan video tokens after SP exchange."""

import math
from functools import lru_cache
from importlib.util import find_spec

from xllm_kernel.ops.attention import _load_mindiesd
from xllm_kernel.ops.attention.rainfusion import WAN_RAINFUSION_OPERATION
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch

    sparse_attention = _load_mindiesd().sparse_attention
    _HAS_RF_PLAN = find_spec("mindiesd.rf_attention") is not None

    @lru_cache(maxsize=4)
    def _row_indices(
        grid: tuple[int, int, int], heads: int, pitch: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from mindiesd.rf_attention import build_rf_attention_plan

        plan = build_rf_attention_plan([{"start": 0, "latent_shape": grid}], math.prod(grid))
        order = plan.permutation.to(device, torch.int32)
        inverse = plan.inverse.to(device, torch.int32)
        head = torch.arange(heads, device=device, dtype=torch.int32)
        # Read BSND in RF tile order directly into BNSD; Q/K can be head slices.
        value = (order * heads + head[:, None]).flatten()
        query = value if pitch == heads else (order * pitch + head[:, None]).flatten()
        restore = (inverse[:, None] + head * order.numel()).flatten()
        return query, value, restore

    def _pack_heads(tensor: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        _, tokens, heads, dim = tensor.shape
        # Keep the slice's own storage offset and stop at its last visible head.
        span = (tokens - 1) * (tensor.stride(1) // dim) + heads
        source = tensor.as_strided((span, dim), (dim, 1))
        return source.index_select(0, rows).view(1, heads, tokens, dim)

    @register_kernel(
        name=WAN_RAINFUSION_OPERATION.implementations[0],
        platform=PlatformEnum.NPU,
        execution_modes=("eager",),
        input_domain="Wan BF16 BSND video self-attention with head dimension 128.",
        priority=1,
        solution="mindiesd",
        binding="mindiesd.sparse_attention",
        contract=WAN_RAINFUSION_OPERATION.contract,
    )
    def wan_rainfusion_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        grid: tuple[int, int, int],
        sparse_type: str,
        sparsity: float,
    ) -> torch.Tensor:
        batch, tokens, heads, dim = query.shape
        if (
            sparse_type == "rf_v3"
            and _HAS_RF_PLAN
            and batch == 1
            and query.stride() == key.stride()
            and query.stride()[2:] == (dim, 1)
            and query.stride(1) % dim == 0
            and value.is_contiguous()
        ):
            from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v2 import avgpool, get_blockwise_mask
            from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v3 import rain_fusion_attention_v3

            # Only the SDK's spatial order is invariant. Recompute the mask for every layer.
            rows, value_rows, inverse = _row_indices(grid, heads, query.stride(1) // dim, query.device)
            q = _pack_heads(query, rows)
            k = _pack_heads(key, rows)
            v = _pack_heads(value, value_rows)
            scale = dim**-0.5
            # The SDK expects three pooled tensors but only scores Q against K.
            q_pool = avgpool(q, 128, "BNSD")
            k_pool = avgpool(k, 128, "BNSD")
            mask = get_blockwise_mask(
                torch.cat((q_pool, k_pool, k_pool)), 0, sparsity, scale, 128, grid, grid, "BNSD", return_binary=True
            )
            lengths = [tokens]
            output = rain_fusion_attention_v3(
                q,
                k,
                v,
                block_sparse_mask=mask,
                scale=scale,
                head_num=heads,
                input_layout="BNSD",
                actual_seq_lengths=lengths,
                actual_seq_lengths_kv=lengths,
                block_size_q=128,
                block_size_kv=128,
                inner_precise=0,
            )
            return output.view(-1, dim).index_select(0, inverse).view_as(query)

        latent_shape = list(grid)
        return sparse_attention(
            query,
            key,
            value,
            sparse_type=sparse_type,
            input_layout="BSND",
            head_num=query.shape[2],
            block_size=128,
            latent_shape_q=latent_shape,
            latent_shape_k=latent_shape,
            sparsity=sparsity,
            precision="bf16",
        )

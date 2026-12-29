# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""NPU APIs exposed to models after kernel preparation.

The worker imports this module only after initializing the NPU and binding
the requested operators. Build tooling imports the DSL modules directly.
"""

from xllm_kernel.ops.activation import (
    clipped_swiglu,
    fused_sigmoid_mul,
    silu_and_mul,
)
from xllm_kernel.ops.attention.dsa.indexer import (
    lightning_indexer,
    pool_key_indexer,
    quant_lightning_indexer,
    quant_lightning_indexer_metadata,
    scatter_nd_update,
)
from xllm_kernel.ops.attention.dsa.npu import (
    kv_quant_sparse_flash_attention,
    sparse_flash_attention,
    supports_pool_key_indexer,
    write_mla_c8_kv_cache,
)
from xllm_kernel.ops.attention.dsv4 import (
    compressor,
    sparse_flash_mla_swa,
    sparse_flash_mla_swa_metadata,
    supports_sparse_flash_mla_swa,
)
from xllm_kernel.ops.attention.fia.mask import (
    vision_fusion_attention,
)
from xllm_kernel.ops.attention.gdn import (
    causal_conv1d_decode,
    chunk_gated_delta_rule,
    fused_gdn_gating,
)
from xllm_kernel.ops.attention.gdn import (
    causal_conv1d_prefill_with_tensor_metadata as causal_conv1d_prefill,
)
from xllm_kernel.ops.attention.gdn import (
    causal_conv1d_qkv_prefill_with_tensor_metadata as causal_conv1d_qkv_prefill,
)
from xllm_kernel.ops.attention.gdn.mega import (
    mega_gdn_decode,
    mega_gdn_mtp_decode,
    mega_gdn_mtp_decode_varlen,
    mega_gdn_prefill,
)
from xllm_kernel.ops.attention.mla import (
    has_mla_preprocess_v2,
)
from xllm_kernel.ops.attention.mla.npu.weights import (
    prepare_mla_preprocess_v2_q_b,
    prepare_mla_preprocess_v2_qkv,
)
from xllm_kernel.ops.attention.mla.torch import (
    MLA_PREPROCESS_V2_MAX_TOKENS,
    deepseek_mla_preprocess_decode,
    deepseek_mla_preprocess_decode_dynamic,
    deepseek_mla_preprocess_decode_v2,
    supports_mla_kv_cache_slot_reuse,
    supports_mla_preprocess_v2,
)
from xllm_kernel.ops.gemm import (
    grouped_linear,
    prepare_quant_weight,
    prepare_row_parallel_weight,
    quant_matmul,
    quant_matmul_out,
)
from xllm_kernel.ops.hyper_connection import (
    hc_post,
    hc_pre,
)
from xllm_kernel.ops.kv_cache import (
    update_decode_graph_metadata,
)
from xllm_kernel.ops.moe import (
    dequant_swiglu_quant,
    moe_finalize_routing,
    moe_gating_top_k_hash,
)
from xllm_kernel.ops.moe.torch import (
    cutlass_fused_moe,
    encode_mega_moe_scale,
    ep_moe_w8a8,
    format_cast_nz,
    fused_moe,
    grouped_moe,
    grouped_moe_bf16,
    grouped_moe_with_routing,
    grouped_moe_with_selected_experts,
    mega_moe,
    moe_expert_compute,
    moe_expert_compute_with_routing,
    moe_fused_topk,
    moe_gate_routing,
    moe_gmm1,
    moe_gmm2_combine,
    moe_token_dispatch,
    prepare_grouped_moe_weights,
    supports_cutlass_moe,
    supports_fused_moe_gmm1,
)
from xllm_kernel.ops.normalization import (
    fused_add_gemma_rms_norm,
    fused_add_rms_norm,
    fused_add_rms_norm_dynamic_quant,
    fused_eh_norm,
    gemma_rms_norm,
    rms_norm,
    rms_norm_dynamic_quant,
    rms_norm_gated,
    rms_norm_sigmoid_gated,
)
from xllm_kernel.ops.positional_encoding import (
    apply_qk_rotary,
    apply_rotary_embedding,
    build_split_qkv_rmsnorm_mrope_gather_pattern,
    fused_qk_norm_rope,
    has_fused_qk_rotary,
    has_split_qkv_rmsnorm_mrope_specialization,
    interleaved_rotary_embedding,
    mrope,
    npu_inplace_partial_rotary_mul,
    split_qkv_rmsnorm_mrope,
    vision_rotary_mul,
)
from xllm_kernel.ops.quantization import (
    dynamic_quant,
    quantize_per_tensor,
)

__all__ = [
    "MLA_PREPROCESS_V2_MAX_TOKENS",
    "apply_qk_rotary",
    "apply_rotary_embedding",
    "build_split_qkv_rmsnorm_mrope_gather_pattern",
    "causal_conv1d_decode",
    "causal_conv1d_prefill",
    "causal_conv1d_qkv_prefill",
    "chunk_gated_delta_rule",
    "clipped_swiglu",
    "compressor",
    "cutlass_fused_moe",
    "deepseek_mla_preprocess_decode",
    "deepseek_mla_preprocess_decode_dynamic",
    "deepseek_mla_preprocess_decode_v2",
    "dequant_swiglu_quant",
    "dynamic_quant",
    "encode_mega_moe_scale",
    "ep_moe_w8a8",
    "format_cast_nz",
    "fused_add_gemma_rms_norm",
    "fused_add_rms_norm",
    "fused_add_rms_norm_dynamic_quant",
    "fused_eh_norm",
    "fused_gdn_gating",
    "fused_moe",
    "fused_qk_norm_rope",
    "fused_sigmoid_mul",
    "gemma_rms_norm",
    "grouped_linear",
    "grouped_moe",
    "grouped_moe_bf16",
    "grouped_moe_with_routing",
    "grouped_moe_with_selected_experts",
    "has_fused_qk_rotary",
    "has_mla_preprocess_v2",
    "has_split_qkv_rmsnorm_mrope_specialization",
    "hc_post",
    "hc_pre",
    "interleaved_rotary_embedding",
    "kv_quant_sparse_flash_attention",
    "lightning_indexer",
    "mega_gdn_decode",
    "mega_gdn_mtp_decode",
    "mega_gdn_mtp_decode_varlen",
    "mega_gdn_prefill",
    "mega_moe",
    "moe_expert_compute",
    "moe_expert_compute_with_routing",
    "moe_finalize_routing",
    "moe_fused_topk",
    "moe_gate_routing",
    "moe_gating_top_k_hash",
    "moe_gmm1",
    "moe_gmm2_combine",
    "moe_token_dispatch",
    "mrope",
    "npu_inplace_partial_rotary_mul",
    "pool_key_indexer",
    "prepare_grouped_moe_weights",
    "prepare_mla_preprocess_v2_q_b",
    "prepare_mla_preprocess_v2_qkv",
    "prepare_quant_weight",
    "prepare_row_parallel_weight",
    "quant_lightning_indexer",
    "quant_lightning_indexer_metadata",
    "quant_matmul",
    "quant_matmul_out",
    "quantize_per_tensor",
    "rms_norm",
    "rms_norm_dynamic_quant",
    "rms_norm_gated",
    "rms_norm_sigmoid_gated",
    "scatter_nd_update",
    "silu_and_mul",
    "sparse_flash_attention",
    "sparse_flash_mla_swa",
    "sparse_flash_mla_swa_metadata",
    "split_qkv_rmsnorm_mrope",
    "supports_cutlass_moe",
    "supports_fused_moe_gmm1",
    "supports_mla_kv_cache_slot_reuse",
    "supports_mla_preprocess_v2",
    "supports_pool_key_indexer",
    "supports_sparse_flash_mla_swa",
    "update_decode_graph_metadata",
    "vision_fusion_attention",
    "vision_rotary_mul",
    "write_mla_c8_kv_cache",
]

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Prepare the migrated NPU operators directly from the kernel package."""

import gc
import os
from collections.abc import Iterator
from datetime import timedelta
from importlib.util import find_spec

import pytest

torch_npu = pytest.importorskip("torch_npu", reason="NPU integration tests require torch_npu")

import torch
import torch.distributed as dist

# Register the packaged Ascend-C vendor before CANN initializes.
from xllm_kernel import (
    _ascendc_opp,  # noqa: F401
    initialize,
)
from xllm_kernel.ops.attention import configure_mindiesd_ops
from xllm_kernel.ops.attention.dsv4 import SWA_OPERATIONS, supports_sparse_flash_mla_swa
from xllm_kernel.ops.attention.dsv41 import ASCENDC_OPERATIONS as V41_ASCENDC_OPERATIONS
from xllm_kernel.ops.attention.dsv41 import TILELANG_OPERATIONS as V41_TILELANG_OPERATIONS
from xllm_kernel.ops.attention.dsv41 import TRITON_OPERATIONS as V41_TRITON_OPERATIONS
from xllm_kernel.ops.attention.gdn.mega import has_mega_gdn_mtp_decode_varlen
from xllm_kernel.ops.attention.mla import has_mla_preprocess_v2
from xllm_kernel.ops.collectives import HCCL_OPERATIONS, has_matmul_reduce_scatter
from xllm_kernel.ops.engram import OPERATIONS as ENGRAM_OPERATIONS
from xllm_kernel.ops.gemm import has_grouped_matmul_out
from xllm_kernel.ops.hyper_connection import has_hc_pre_delayed
from xllm_kernel.ops.moe import FUSED_MOE_GMM1_OPERATIONS, has_fused_moe_gmm1
from xllm_kernel.ops.normalization import has_rms_norm_cast
from xllm_kernel.ops.quantization import MXFP_OPERATIONS

_HAS_MINDIESD = find_spec("mindiesd") is not None
if _HAS_MINDIESD:
    configure_mindiesd_ops()


@pytest.fixture(scope="module", autouse=True)
def _release_module_graphs() -> Iterator[None]:
    yield
    # A live NPUGraph retains the generator's capture tensors. Release cycles
    # before the next module captures outside the previous inference mode.
    gc.collect()


@pytest.fixture(scope="session")
def hccl_group() -> Iterator[dist.ProcessGroup]:
    # HCCL can block reconnecting the same ranks after a module-level teardown.
    device = torch.device("npu", torch.npu.current_device())
    dist.init_process_group("hccl", device_id=device, timeout=timedelta(seconds=90))
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


@pytest.fixture
def require_fused_moe_gmm1() -> None:
    if not has_fused_moe_gmm1():
        pytest.skip("Routing V3 and fused GMM1 are unavailable")


@pytest.fixture(scope="session", autouse=True)
def _prepare_kernels() -> None:
    if "LOCAL_RANK" in os.environ:
        torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
    # Initialize CANN before kernel registration loads TileLang's TVM.
    torch_npu.npu.init()
    v41_ascendc = V41_ASCENDC_OPERATIONS if torch_npu.npu.get_device_name().startswith("Ascend910_93") else ()
    initialize(
        device="npu",
        operations=(
            *(("laser_attention",) if _HAS_MINDIESD else ()),
            "fusion_attention",
            "packed_attention",
            "l2_norm",
            "fused_add_gemma_rms_norm",
            "gemma_rms_norm",
            "rms_norm_gated",
            "clipped_swiglu",
            "clipped_swiglu_with_bias",
            "swiglu_w4a8",
            "fused_sigmoid_mul",
            "fused_add_rms_norm_dynamic_quant",
            "rms_norm_sigmoid_gated",
            "fused_eh_norm",
            "tp_add_rms_norm",
            "interleaved_rotary_embedding",
            "interleaved_rotary_mul",
            "pack_dcp_output_lse",
            "fused_dcp_lse_combine",
            "update_compact_kpool_fast",
            *((op.contract.operation for op in SWA_OPERATIONS) if supports_sparse_flash_mla_swa() else ()),
            *(
                (op.contract.operation for op in MXFP_OPERATIONS)
                if torch_npu.npu.get_device_name().startswith("Ascend950")
                else ()
            ),
            *(("rms_norm_cast",) if has_rms_norm_cast() else ()),
            "inplace_partial_rotary_mul",
            "apply_rotary_embedding",
            "apply_qk_rotary",
            "fused_qk_norm_rope",
            "mrope",
            "vision_rotary_mul",
            "wan_rotary_mul",
            "rms_norm_dynamic_quant",
            "hc_pre",
            "hc_post",
            *(op.contract.operation for op in (*v41_ascendc, *V41_TRITON_OPERATIONS, *ENGRAM_OPERATIONS)),
            *(("hc_pre_delayed",) if has_hc_pre_delayed() else ()),
            "fused_recurrent_gated_delta_rule",
            "fused_sigmoid_gating_delta_rule_update",
            "fused_qkvzba_split_reshape_cat",
            "mega_gdn_prefill",
            "mega_gdn_decode",
            "mega_gdn_mtp_decode",
            *(("mega_gdn_mtp_decode_varlen",) if has_mega_gdn_mtp_decode_varlen() else ()),
            "shared_linear_state_indices_out",
            "causal_conv1d",
            "causal_conv1d_prefill",
            "causal_conv1d_qkv_prefill",
            "chunk_gated_delta_rule",
            "causal_conv1d_update_v2",
            "chunk_kda_fwd",
            "recurrent_kda",
            "matmul_ein_sum",
            "matmul_ein_sum_out",
            "compressor",
            "sparse_attn_sharedkv",
            "sparse_attn_sharedkv_metadata",
            "sparse_flash_attention_lse",
            "sparse_flash_mla",
            "sparse_flash_mla_metadata",
            "mla_prolog_v3",
            "lightning_indexer",
            "quant_lightning_indexer",
            "quant_lightning_indexer_metadata",
            "scatter_nd_update",
            "pool_key_indexer",
            "reshape_paged_cache",
            "update_decode_graph_metadata",
            *(
                (
                    "shared_full_indices_out",
                    *(op.contract.operation for op in V41_TILELANG_OPERATIONS),
                    "sfa_dcp_remap_out",
                    "split_qkv_rmsnorm_mrope",
                    "fused_gdn_gating",
                    "causal_conv1d_decode",
                    "greedy_prefix_verify",
                )
                if find_spec("tilelang") is not None
                else ()
            ),
            "top_k_top_p",
            "quant_matmul",
            "quant_matmul_out",
            "quantize_per_tensor",
            "dynamic_quant",
            *HCCL_OPERATIONS,
            "all_to_all_single",
            *(("matmul_reduce_scatter",) if has_matmul_reduce_scatter() else ()),
            "grouped_matmul",
            *(("grouped_matmul_out",) if has_grouped_matmul_out() else ()),
            "pack_fractal_nz",
            "prepare_row_parallel_weight",
            *(("mla_preprocess_v2",) if has_mla_preprocess_v2() else ()),
            "dequant_swiglu_quant",
            "moe_gating_top_k_hash",
            "moe_gating_top_k_softmax",
            "moe_init_routing_v2",
            "moe_token_unpermute",
            "transformer_mega_moe",
            *(FUSED_MOE_GMM1_OPERATIONS if has_fused_moe_gmm1() else ()),
        ),
    )

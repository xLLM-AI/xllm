# Copyright 2025-2026 The xLLM Authors.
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

"""Python-defined model graphs executed by xLLM's C++ worker.

Importing this package is intentionally runtime-neutral. The embedded C++
bootstrap calls :func:`initialize_runtime` after registering native operators
and before importing a Python model module. That call selects the platform
kernel package and publishes it as :mod:`xllm.python.kernels`.

Keeping ordinary package import free of platform and native-operator side
effects lets build tools import leaf DSL modules such as
``xllm_kernel.ops.attention.gdn._tilelang`` before the xLLM binary exists.
"""

from __future__ import annotations

import importlib
import sys
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import Any

_runtime_kernels: ModuleType | None = None


def _load_kernel_package() -> ModuleType:
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "setup.py").is_file() and (source_root / "CMakeLists.txt").is_file():
        kernel_path = str(source_root / "xllm-kernel" / "python")
        if kernel_path not in sys.path:
            sys.path.insert(0, kernel_path)
    return importlib.import_module("xllm_kernel")


def initialize_runtime() -> None:
    """Initialize and publish the active platform's Python kernel package."""

    global _runtime_kernels
    if _runtime_kernels is not None:
        return

    from xllm.python.platform import current_platform

    if current_platform.is_cuda():
        operations = ("partial_rotary_embedding",)
        if find_spec("triton") is not None:
            operations += ("write_fp8_kv", "quantize_query_fp8", "convert_xqa_pages")
        _load_kernel_package().initialize(device="cuda", operations=operations)
        backend_name = "xllm.python.kernels_cuda"
    elif current_platform.is_npu():
        import torch

        xllm_kernel = _load_kernel_package()

        from xllm_kernel.ops.attention.dsv4 import SWA_OPERATIONS, supports_sparse_flash_mla_swa
        from xllm_kernel.ops.attention.dsv41 import ASCENDC_OPERATIONS as V41_ASCENDC_OPERATIONS
        from xllm_kernel.ops.attention.dsv41 import TILELANG_OPERATIONS as V41_TILELANG_OPERATIONS
        from xllm_kernel.ops.attention.dsv41 import TRITON_OPERATIONS as V41_TRITON_OPERATIONS
        from xllm_kernel.ops.attention.gdn.mega import has_mega_gdn_mtp_decode_varlen
        from xllm_kernel.ops.attention.mla import CANN_BINDINGS as MLA_CANN_BINDINGS
        from xllm_kernel.ops.attention.mla import has_mla_preprocess_v2
        from xllm_kernel.ops.attention.msa import OPERATIONS as MSA_OPERATIONS
        from xllm_kernel.ops.attention.msa import has_minimax_m3_sparse_attention
        from xllm_kernel.ops.collectives import HCCL_OPERATIONS, has_matmul_reduce_scatter
        from xllm_kernel.ops.engram import OPERATIONS as ENGRAM_OPERATIONS
        from xllm_kernel.ops.gemm import has_grouped_matmul_out
        from xllm_kernel.ops.hyper_connection import has_hc_pre_delayed
        from xllm_kernel.ops.moe import (
            FUSED_MOE_GMM1_OPERATIONS,
            MOE_DISTRIBUTE_OPERATIONS,
            has_dispatch_ffn_combine,
            has_fused_moe_gmm1,
            has_mega_moe,
            has_moe_distribute,
        )
        from xllm_kernel.ops.moe.mega import CANN_BINDINGS as MEGA_MOE_CANN_BINDINGS
        from xllm_kernel.ops.normalization import has_rms_norm_cast
        from xllm_kernel.ops.quantization import MXFP_OPERATIONS

        from scripts.logger import logger

        is_a3 = torch.npu.get_device_name().startswith("Ascend910_93")
        mega_moe_available = has_mega_moe()
        cann_mla_ops = ()
        cann_mega_moe_ops = ()
        if is_a3 and find_spec("cann_ops_transformer") is not None:
            cann = importlib.import_module("cann_ops_transformer")
            if all(callable(getattr(cann, name, None)) for _, name, _ in MLA_CANN_BINDINGS):
                cann_mla_ops = ("sparse_flash_mla", "sparse_flash_mla_metadata")
            if mega_moe_available and all(callable(getattr(cann, name, None)) for _, name, _ in MEGA_MOE_CANN_BINDINGS):
                cann_mega_moe_ops = ("transformer_mega_moe",)
        # A5 images with CANN 9.1 can lack pooled DSA and the KDA wheel.
        has_pooling = has_kda = True
        if current_platform.get_ascend_soc_generation() == "a5":
            import cann_ops_transformer

            has_pooling = hasattr(cann_ops_transformer, "pool_key_indexer")
            has_kda = find_spec("fla_npu") is not None
        prepared = xllm_kernel.initialize(
            device="npu",
            operations=(
                "rms_norm",
                "gemma_rms_norm",
                "fused_add_rms_norm",
                "silu_and_mul",
                "fused_add_gemma_rms_norm",
                "rms_norm_gated",
                "clipped_swiglu",
                "fused_sigmoid_mul",
                "fused_add_rms_norm_dynamic_quant",
                "rms_norm_sigmoid_gated",
                "fused_eh_norm",
                "tp_add_rms_norm",
                "interleaved_rotary_embedding",
                "pack_dcp_output_lse",
                "fused_dcp_lse_combine",
                "update_compact_kpool_fast",
                *((op.contract.operation for op in SWA_OPERATIONS) if supports_sparse_flash_mla_swa() else ()),
                *(
                    (op.contract.operation for op in MXFP_OPERATIONS)
                    if current_platform.get_ascend_soc_generation() == "a5"
                    else ()
                ),
                "rms_norm_dynamic_quant",
                *(("rms_norm_cast",) if has_rms_norm_cast() else ()),
                "hc_pre",
                "hc_post",
                *(op.contract.operation for op in (*V41_TRITON_OPERATIONS, *ENGRAM_OPERATIONS)),
                *cann_mla_ops,
                *(op.contract.operation for op in V41_ASCENDC_OPERATIONS if is_a3),
                *(("hc_pre_delayed",) if has_hc_pre_delayed() else ()),
                "l2_norm",
                "matmul_ein_sum",
                "matmul_ein_sum_out",
                "compressor",
                "sparse_attn_sharedkv",
                "sparse_attn_sharedkv_metadata",
                "sparse_flash_attention_lse",
                "lightning_indexer",
                "quant_lightning_indexer",
                "quant_lightning_indexer_metadata",
                "scatter_nd_update",
                *(("pool_key_indexer",) if has_pooling else ()),
                "quant_matmul",
                "quant_matmul_out",
                "quantize_per_tensor",
                "dynamic_quant",
                "grouped_matmul",
                *(("grouped_matmul_out",) if has_grouped_matmul_out() else ()),
                "pack_fractal_nz",
                *(("mla_preprocess_v2",) if has_mla_preprocess_v2() else ()),
                "dequant_swiglu_quant",
                *(("dispatch_ffn_combine",) if has_dispatch_ffn_combine() else ()),
                "moe_gating_top_k_hash",
                "moe_gating_top_k_softmax",
                "moe_gating_top_k",
                "moe_init_routing_v2",
                "moe_token_unpermute",
                "moe_finalize_routing",
                *(MOE_DISTRIBUTE_OPERATIONS if has_moe_distribute() else ()),
                *(("mega_moe",) if mega_moe_available else ()),
                *cann_mega_moe_ops,
                *HCCL_OPERATIONS,
                *(("matmul_reduce_scatter",) if has_matmul_reduce_scatter() else ()),
                *(FUSED_MOE_GMM1_OPERATIONS if has_fused_moe_gmm1() else ()),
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
                *(("chunk_kda_fwd", "recurrent_kda") if has_kda else ()),
                "partial_rotary_embedding",
                "inplace_partial_rotary_mul",
                "apply_rotary_embedding",
                "apply_qk_rotary",
                "fused_qk_norm_rope",
                "mrope",
                "vision_rotary_mul",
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
                    )
                    if find_spec("tilelang") is not None
                    else ()
                ),
                *((op.contract.operation for op in MSA_OPERATIONS) if has_minimax_m3_sparse_attention() else ()),
                "fused_attention",
            ),
        )
        for operation, kernel in prepared.items():
            logger.info("Python kernel %s: %s (generation=%s)", operation, kernel.spec.name, kernel.generation)
        backend_name = "xllm_kernel.npu"
    else:
        device_type = current_platform.device_type()
        raise ImportError(
            f"no Python kernel package for platform '{device_type}'; "
            "register the platform's model kernels in xllm_kernel and select them in initialize_runtime()"
        )

    backend = importlib.import_module(backend_name)
    backend_initializer = getattr(backend, "_initialize_runtime", None)
    if backend_initializer is not None:
        backend_initializer()

    globals()["kernels"] = backend
    sys.modules[f"{__name__}.kernels"] = backend
    _runtime_kernels = backend


def __getattr__(name: str) -> Any:
    if name == "kernels":
        raise RuntimeError(
            "xllm.python runtime is not initialized; call "
            "xllm.python.initialize_runtime() after registering native "
            "torch operators and before importing model or layer modules"
        )
    if name in {"get_model_class", "register_model"}:
        registry = importlib.import_module("xllm.python.registry")
        value = getattr(registry, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["get_model_class", "initialize_runtime", "kernels", "register_model"]

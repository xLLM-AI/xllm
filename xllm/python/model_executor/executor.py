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

from __future__ import annotations

from operator import attrgetter
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
import torch.nn as nn

from scripts.logger import logger
from xllm.python import distributed
from xllm.python.attention.backend import (
    AttentionBackend,
    AttentionMetadata,
    LayerCacheInput,
    normalize_layer_caches,
)
from xllm.python.layers.attention import Attention
from xllm.python.model_executor.forward_context import (
    EplbRuntimeState,
    KVLoadContext,
    KVLoadSynchronizer,
    LayerSynchronizer,
)
from xllm.python.model_executor.input_batch import InputBatch
from xllm.python.model_executor.runners.base import ModelExecutionOutput
from xllm.python.model_executor.runners.decode_cuda_graph import DecodeCudaGraphRunner
from xllm.python.model_executor.runners.eager import EagerRunner
from xllm.python.model_platform_support import is_deepseek_v4_model
from xllm.python.platform import PlatformEnum, current_platform
from xllm.python.sampling.sampler import SamplingBatch

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from xllm.python.model_executor.runners.decode_acl_graph import DecodeAclGraphRunner
    from xllm.python.models.deepseek_v41 import DeepseekV41Attention


ExecutionMode = Literal["auto", "no_graph", "context_parallel"]


def _create_attention_backend(
    first_attention: Attention,
    device: torch.device,
    dtype: torch.dtype,
    config: dict[str, Any],
    parallel_config: dict[str, Any],
) -> AttentionBackend:
    model_type = config.get("model_type", "")
    is_npu = current_platform.is_npu()
    is_v41 = model_type in ("deepseek_v41", "deepseek_v41_dspark")
    if is_v41 and not is_npu:
        raise NotImplementedError(
            f"DeepSeek-V4.1 runs on NPU only; no attention backend available for device type '{device.type}'"
        )
    if is_npu and is_deepseek_v4_model(model_type):
        n_layers = int(config.get("n_layers", config.get("num_hidden_layers", 0)))
        ratios = list(config.get("compress_ratios", []))
        private_swa_window = config.get("private_swa_window", False)
        lookahead = int(config.get("num_speculative_tokens", 0))
        dsa_kwargs: dict[str, Any] = dict(
            history_ratios=config.get("cache_history_ratios"),
            sliding_window=first_attention.sliding_window,
            n_layers=n_layers,
            num_heads=first_attention.num_heads,
            index_topk=int(config.get("index_topk", 512)),
            index_n_heads=int(config.get("index_n_heads", 32 if is_v41 else 64)),
            rope_head_dim=int(config.get("qk_rope_head_dim", 64)),
            device=device,
        )
        if is_v41:
            from xllm.python.attention.csa2_attention import Csa2AttentionBackend
            from xllm.python.attention.dsa_metadata import decoder_swa_start_layer

            serving_len = int(config.get("max_position_embeddings", 0) or 0)
            kv_sources = list(config.get("kv_source_layer_ids", []))
            return Csa2AttentionBackend(
                **dsa_kwargs,
                dtype=dtype,
                compress_ratios=ratios,
                kv_source_layer_ids=kv_sources,
                index_source_layer_ids=list(config.get("index_source_layer_ids", [])),
                candidate_source_layer_id=int(config.get("candidate_source_layer_id", -1)),
                candidate_topk_blocks=int(config.get("candidate_topk_blocks", 2048)),
                candidate_block_size=int(config.get("candidate_block_size", 8)),
                max_model_len=serving_len,
                quant_mode=cast("DeepseekV41Attention", first_attention).quant_mode,
                enable_graph=bool(config.get("enable_graph", False)),
                private_swa_window=private_swa_window and lookahead > 1,
                dp_rank=int(parallel_config.get("dp_rank", 0)),
                decoder_swa_start_layer=decoder_swa_start_layer(config, kv_sources),
            )
        from xllm.python.attention.dsa_attention import DsaAttentionBackend

        return DsaAttentionBackend(
            **dsa_kwargs,
            compress_ratios=ratios[:n_layers],
            block_size=int(config.get("block_size", 128)),
            max_swa_kv_len=first_attention.sliding_window + lookahead if private_swa_window else None,
        )
    if is_npu:
        dcp_group = distributed.dcp_group(device)
        if (
            dcp_group is not None
            and (dcp_size := dcp_group.size()) > 1
            and (int(parallel_config.get("cp_size", 1)) == 1 or model_type in ("glm_moe_dsa", "glm_moe_dsa_mtp"))
        ):
            if model_type in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"):
                if first_attention.sliding_window:
                    raise NotImplementedError("Dense DCP attention does not support sliding-window attention")
                if not first_attention.causal:
                    raise NotImplementedError("Dense DCP attention supports only causal attention")
                if current_platform.get_ascend_soc_generation() == "a5":
                    raise NotImplementedError(
                        "Qwen3.5 Python DCP is not supported on Ascend950 because "
                        "its TND attention fallback does not return softmax LSE"
                    )
                tp_size = int(parallel_config.get("tp_size", 1))
                if dcp_size > tp_size or tp_size % dcp_size:
                    raise ValueError(f"Qwen3.5 DCP size must divide TP size: dcp_size={dcp_size}, tp_size={tp_size}")
                num_kv_heads_value = config.get("n_kv_heads")
                if num_kv_heads_value is None:
                    num_kv_heads_value = config.get("num_key_value_heads")
                if num_kv_heads_value is None:
                    raise ValueError("Qwen3.5 DCP requires the global KV-head count")
                num_kv_heads = int(num_kv_heads_value)
                if num_kv_heads <= 0:
                    raise ValueError("Qwen3.5 DCP requires a positive global KV-head count")
                from xllm.python.model_loader.sharding import validate_gqa_kv_split

                validate_gqa_kv_split(num_kv_heads, tp_size)
                kv_head_replicas = 1 if num_kv_heads >= tp_size else tp_size // num_kv_heads
                if kv_head_replicas % dcp_size:
                    raise ValueError(
                        "Qwen3.5 DCP size must divide the replicated KV-head group: "
                        f"dcp_size={dcp_size}, kv_head_replicas={kv_head_replicas}"
                    )
                if bool(config.get("enable_disagg_pd", False)):
                    raise NotImplementedError("Qwen3.5 Python DCP does not yet support disaggregated P/D")
                from xllm.python.attention.dense_dcp_backend import (
                    DenseDcpAttentionBackend,
                )

                return DenseDcpAttentionBackend(
                    layer=first_attention,
                    device=device,
                    dtype=dtype,
                    dcp_group=dcp_group,
                )
            if not bool(config.get("enable_mla", False)):
                raise NotImplementedError(f"Dense DCP attention is not supported for model type '{model_type}'")
            from xllm.python.attention.sfa_dcp_backend import (
                SfaDcpAttentionBackend,
            )

            return SfaDcpAttentionBackend(
                layer=first_attention,
                device=device,
                dtype=dtype,
                dcp_group=dcp_group,
            )
        from xllm.python.attention.npu_paged_attention import (
            NpuPagedAttentionBackend,
        )

        return NpuPagedAttentionBackend(
            layer=first_attention,
            is_mla=bool(config.get("enable_mla", False)),
            device=device,
            dtype=dtype,
        )
    if current_platform.is_cuda():
        cache_dtype = config.get("kv_cache_dtype", "auto")
        if cache_dtype == "fp8_e4m3":
            from xllm.python.attention.flashinfer_fp8_kv import FlashInferFp8KVBackend
            from xllm.python.model_loader.quantized_weight_loader import load_kv_cache_scales

            return FlashInferFp8KVBackend(
                layer=first_attention,
                device=device,
                dtype=dtype,
                fixed_scales=load_kv_cache_scales(config["model_path"]),
                max_context_tokens=int(config["max_position_embeddings"]),
            )
        from xllm.python.attention.flashinfer import FlashInferBackend

        return FlashInferBackend(
            layer=first_attention,
            device=device,
            dtype=dtype,
        )
    raise NotImplementedError(f"No attention backend available for device type '{device.type}'")


class ModelExecutor:
    sampler: Callable[..., Any]

    def __init__(
        self,
        model: nn.Module,
        config: dict[str, Any],
        parallel_config: dict[str, Any],
    ) -> None:
        enable_graph = bool(config.get("enable_graph", False))
        enable_torch_compile = bool(config.get("enable_torch_compile", False))
        if enable_torch_compile:
            if enable_graph:
                raise ValueError("enable_graph and enable_torch_compile cannot be enabled together")
            if config.get("kv_cache_dtype") == "fp8_e4m3":
                raise ValueError("Native FP8 KV does not support torch.compile")
        self.model = model
        self.config = config
        configure_runtime = getattr(model, "configure_runtime", None)
        if configure_runtime is not None:
            configure_runtime(config)
        execution_model = cast("nn.Module", model.model)
        self.supports_layerwise_kv_load = bool(getattr(execution_model, "supports_layerwise_kv_load", False))
        cp_size = int(parallel_config.get("cp_size", 1))
        cp_rank = int(parallel_config.get("cp_rank", 0))
        dp_size = int(parallel_config.get("dp_size", 1))
        self._requires_kpool_tail_cache = bool(config.get("requires_kpool_tail_cache", False))

        attention_layers = [module for module in model.modules() if isinstance(module, Attention)]
        if not attention_layers:
            raise ValueError("Python model does not contain an Attention layer")

        # GLM-Next mixes DSA (MLA) and KDA (linear-attention) layers with
        # different head dimensions. Only DSA layers use the paged backend.
        first_attention = next((layer for layer in attention_layers if layer.uses_kpool), None)
        if first_attention is None:
            first_attention = attention_layers[0]
            config_key = attrgetter("num_heads", "num_kv_heads", "head_dim", "scale", "sliding_window", "causal")
            expected = config_key(first_attention)
            if any(config_key(layer) != expected for layer in attention_layers[1:]):
                raise ValueError("Attention backend requires identical attention configuration across all layers")

        max_seqs_per_batch = int(config["max_seqs_per_batch"])
        first_parameter = next(model.parameters())
        device = first_parameter.device
        self.attention_backend = _create_attention_backend(
            first_attention,
            device,
            first_parameter.dtype,
            config,
            parallel_config,
        )

        self.eager_runner = EagerRunner(execution_model, self.attention_backend, device)
        model.sampling_groups = tuple(name for name in ("tp", "cp") if int(parallel_config.get(f"{name}_size", 1)) > 1)
        self.eager_runner.cp_size = cp_size
        self.eager_runner.cp_rank = cp_rank
        self.decode_graph_runner: DecodeCudaGraphRunner | DecodeAclGraphRunner | None = None
        self._serving_acl_graph_logged = False
        self.inductor_runner = None

        dp_rank = int(parallel_config.get("dp_rank", 0))
        platform = current_platform.enum()
        lookahead = int(config.get("num_speculative_tokens", 0))
        query_width = int(config.get("query_width", lookahead + 1))
        if enable_torch_compile:
            from xllm.python.model_executor.runners.inductor import InductorRunner

            self.inductor_runner = InductorRunner(execution_model, self.attention_backend, device)
        elif enable_graph and platform == PlatformEnum.CUDA:
            self.decode_graph_runner = DecodeCudaGraphRunner(
                execution_model,
                self.attention_backend,
                device,
                max_seqs_per_batch,
                int(config["max_position_embeddings"]),
                dp_size,
                dp_rank,
                query_width=query_width,
            )
        elif enable_graph and platform == PlatformEnum.NPU:
            from xllm.python.model_executor.runners.decode_acl_graph import (
                DecodeAclGraphRunner,
            )

            max_local_seqs = (max_seqs_per_batch + dp_size - 1) // dp_size
            batch_size_limit = config.get("acl_graph_decode_batch_size_limit")
            if batch_size_limit is not None:
                max_local_seqs = min(max_local_seqs, max(1, int(batch_size_limit)))
            self.decode_graph_runner = DecodeAclGraphRunner(
                execution_model,
                self.attention_backend,
                device,
                max_local_seqs * (query_width if query_width > 1 else lookahead + 1),
                int(config["max_position_embeddings"]),
                dp_size,
                dp_rank,
                num_speculative_tokens=lookahead,
                enable_mega_moe_token_mask=bool(config.get("enable_mega_moe", False)),
                enable_graph_mode_decode_no_padding=bool(config.get("enable_graph_mode_decode_no_padding", False)),
                kv_capacity_mode=config.get("kv_capacity_mode"),
                enable_double_buffer=bool(config.get("enable_graph_double_buffer", False)),
                fixed_dp_graph_layout=dp_size > 1 and config.get("fixed_dp_graph_layout", False),
            )

    def bind_kv_caches(self, kv_caches: Sequence[LayerCacheInput]) -> None:
        if self.eager_runner.layer_caches:
            return
        cache_count = len(kv_caches)
        if any(layer.layer_id >= cache_count for layer in self.model.modules() if isinstance(layer, Attention)):
            raise ValueError("cache layer count does not match the model layer layout")
        layer_caches = normalize_layer_caches(kv_caches)
        if self._requires_kpool_tail_cache:
            indexed_caches = [cache for cache in layer_caches if cache.index is not None]
            if not indexed_caches or any(cache.kpool_tail is None for cache in indexed_caches):
                raise ValueError("model requires a framework-managed kPool tail for every indexer layer")
        self.attention_backend.bind_kv_caches(layer_caches)
        if self.decode_graph_runner is not None:
            self.decode_graph_runner.bind_layer_caches(layer_caches)
            if isinstance(self.decode_graph_runner, DecodeCudaGraphRunner):
                # Capture before prefill populates live KV state. CUDA decode
                # admission only accepts buckets captured during startup.
                self.decode_graph_runner.warmup()
        if self.inductor_runner is not None:
            self.inductor_runner.bind_layer_caches(layer_caches)
        self.eager_runner.bind_layer_caches(layer_caches)

    @property
    def prepares_graph_input(self) -> bool:
        return getattr(self.decode_graph_runner, "has_prepared_slots", False)

    @torch.inference_mode()
    def prepare_graph_input(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> None:
        """Fill the next decode graph slot from the worker's prepare thread."""
        cast("DecodeAclGraphRunner", self.decode_graph_runner).prepare_next_slot(input_ids, positions, metadata)

    @torch.inference_mode()
    def write_context_kv(
        self,
        context: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        layer_synchronizer: LayerSynchronizer | None = None,
        *,
        swa: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        tail: Sequence[int] = (),
    ) -> None:
        if swa is not None:
            blocks, offsets, lengths = swa
            page_size = self.attention_backend.page_size
            count = sum(tail) if tail else positions.numel()
            if tail and not count:
                return
            partial = count != positions.numel()
            sizes = torch.as_tensor(tail, device=positions.device, dtype=offsets.dtype) if partial else offsets.diff()
            blocks = blocks.to(positions.device, non_blocking=True)
            requests = torch.repeat_interleave(sizes, output_size=count)
            indices = torch.arange(count, device=positions.device)
            if partial:
                indices += (offsets[1:] - sizes.cumsum(0))[requests]
                context = context.index_select(0, indices)
                positions = positions.index_select(0, indices)
            logical = indices + (lengths - offsets[1:])[requests]
            pages = (logical // page_size) % blocks.size(1)
            block_ids = blocks[requests, pages]
            torch._assert_async((block_ids >= 0).all(), "Invalid context KV block")
            slots = (block_ids * page_size + logical % page_size).int()
        if layer_synchronizer is None:
            replay = getattr(self.decode_graph_runner, "replay_context_kv", None)
            if replay is not None and replay(context, positions, slots):
                return
        runner = self.eager_runner
        write = cast("Callable[..., torch.Tensor | None]", runner.model.write_context_kv)
        if write(context, positions, slots, runner.layer_caches, layer_synchronizer) is None:
            raise RuntimeError("Failed to record context KV completion")

    @torch.inference_mode()
    def sample(self, hidden: torch.Tensor, params: dict[str, Any], *args: Any) -> Any:
        return self.sampler(SamplingBatch(self.model, hidden, params), *args)

    @torch.inference_mode()
    def execute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
        input_embedding: torch.Tensor | None = None,
        layer_synchronizer: LayerSynchronizer | None = None,
        mtp_topk_indices: torch.Tensor | None = None,
        expert_load_data: torch.Tensor | None = None,
        eplb_decode_token_mask: torch.Tensor | None = None,
        is_graph_warmup: bool = False,
        *,
        execution_mode: ExecutionMode = "auto",
        kv_load_synchronizer: KVLoadSynchronizer | None = None,
        kv_load_layers_per_event: int = 1,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None = None,
    ) -> ModelExecutionOutput:
        if not self.eager_runner.layer_caches:
            raise RuntimeError("KV caches are not bound")
        if kv_load_synchronizer is not None and not self.supports_layerwise_kv_load:
            raise ValueError("Layerwise Host KV load requires a supported eager model")
        input_batch = None
        if self.eager_runner.execution_metadata_builders:
            input_batch = InputBatch.from_runtime(input_ids, positions, metadata.q_cu_seq_lens_host_values)
        eplb = None
        if expert_load_data is not None:
            eplb = EplbRuntimeState(expert_load_data, eplb_decode_token_mask, is_graph_warmup)
        # Transfer completion events belong to this step. Graph replay cannot
        # record them through Python, and compilation must not retain a prior
        # step's synchronizer. Decode steps without a transfer can use graphs.
        can_compile = layer_synchronizer is None and kv_load_synchronizer is None and deepstack_input_embeds is None
        graph_runner = self.decode_graph_runner
        if can_compile and graph_runner is not None and execution_mode == "auto":
            if isinstance(graph_runner, DecodeCudaGraphRunner):
                if input_embedding is None and eplb is None and mtp_topk_indices is None:
                    output = graph_runner.execute(input_ids, positions, metadata)
                    if output is not None:
                        return output
            else:
                output = graph_runner.execute(
                    input_ids,
                    positions,
                    metadata,
                    input_embedding,
                    mtp_topk_indices,
                    eplb=eplb,
                    is_graph_warmup=is_graph_warmup,
                    input_batch=input_batch,
                )
                if output is not None:
                    if not is_graph_warmup and not self._serving_acl_graph_logged:
                        logger.info(
                            "Python serving ACL graph replay: model=%s runner=%s rows=%d",
                            type(self.model).__name__,
                            type(graph_runner).__name__,
                            input_ids.numel(),
                        )
                        self._serving_acl_graph_logged = True
                    return output
        use_cp = execution_mode == "context_parallel"
        if can_compile and self.inductor_runner is not None and not use_cp and mtp_topk_indices is None:
            return self.inductor_runner.execute(
                input_ids,
                positions,
                metadata,
                input_embedding,
                eplb=eplb,
                input_batch=input_batch,
            )
        kv_load = None
        if kv_load_synchronizer is not None:
            layers = cast("nn.ModuleList", self.eager_runner.model.layers)
            kv_load = KVLoadContext(kv_load_synchronizer, kv_load_layers_per_event, len(layers))
        return self.eager_runner.execute(
            input_ids,
            positions,
            metadata,
            input_embedding,
            layer_synchronizer,
            mtp_topk_indices,
            eplb=eplb,
            input_batch=input_batch,
            use_cp=use_cp,
            kv_load=kv_load,
            deepstack_input_embeds=deepstack_input_embeds,
        )

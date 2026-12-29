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
# ==============================================================================

from typing import Any

from .llm import LLM


class VLM(LLM):
    """Compatibility entry point preserving the VLM argument order and loading mode."""

    def __init__(
        self,
        model: str,
        task: str = "generate",
        draft_model: str | None = "",
        limit_image_per_prompt: int = 8,
        block_size: int = 128,
        max_cache_size: int = 0,
        max_memory_utilization: float = 0.8,
        enable_prefix_cache: bool = True,
        max_encoder_cache_size: int = 0,
        max_processor_cache_items: int = 256,
        max_tokens_per_batch: int = 10240,
        max_seqs_per_batch: int = 1024,
        max_tokens_per_chunk_for_prefill: int = -1,
        num_speculative_tokens: int = 0,
        speculative_algorithm: str = "MTP",
        num_request_handling_threads: int = 4,
        communication_backend: str = "hccl",
        rank_tablefile: str = "",
        expert_parallel_degree: int = 0,
        enable_chunked_prefill: bool = True,
        instance_role: str = "DEFAULT",
        transfer_listen_port: int = 26000,
        nnodes: int = 1,
        node_rank: int = 0,
        dp_size: int = 1,
        cp_size: int = 1,
        ep_size: int = 1,
        instance_name: str = "",
        enable_disagg_pd: bool = False,
        enable_schedule_overlap: bool = False,
        kv_cache_transfer_mode: str = "PUSH",
        enable_graph: bool = False,
        enable_graph_mode_decode_no_padding: bool = False,
        enable_prefill_piecewise_graph: bool = False,
        max_tokens_for_graph_mode: int = 2048,
        enable_shm: bool = False,
        is_local: bool = True,
        input_shm_size: int = 1024,
        output_shm_size: int = 128,
        disable_log_stats: bool = True,
        extension_impl: str = "",
        model_impl: str = "",
        enable_graph_double_buffer: bool = True,
        acl_graph_decode_batch_size_limit: int = 16,
        disable_graph_warmup: bool = False,
        **kwargs: Any,
    ) -> None:
        if kwargs:
            unknown = ", ".join(sorted(kwargs.keys()))
            raise TypeError(f"Unexpected keyword arguments: {unknown}")

        super().__init__(
            backend="vlm",
            model=model,
            task=task,
            draft_model=draft_model,
            limit_image_per_prompt=limit_image_per_prompt,
            block_size=block_size,
            max_cache_size=max_cache_size,
            max_memory_utilization=max_memory_utilization,
            enable_prefix_cache=enable_prefix_cache,
            max_encoder_cache_size=max_encoder_cache_size,
            max_processor_cache_items=max_processor_cache_items,
            max_tokens_per_batch=max_tokens_per_batch,
            max_seqs_per_batch=max_seqs_per_batch,
            max_tokens_per_chunk_for_prefill=max_tokens_per_chunk_for_prefill,
            num_speculative_tokens=num_speculative_tokens,
            speculative_algorithm=speculative_algorithm,
            num_request_handling_threads=num_request_handling_threads,
            communication_backend=communication_backend,
            rank_tablefile=rank_tablefile,
            expert_parallel_degree=expert_parallel_degree,
            enable_chunked_prefill=enable_chunked_prefill,
            instance_role=instance_role,
            transfer_listen_port=transfer_listen_port,
            nnodes=nnodes,
            node_rank=node_rank,
            dp_size=dp_size,
            cp_size=cp_size,
            ep_size=ep_size,
            instance_name=instance_name,
            enable_disagg_pd=enable_disagg_pd,
            enable_schedule_overlap=enable_schedule_overlap,
            kv_cache_transfer_mode=kv_cache_transfer_mode,
            enable_graph=enable_graph,
            enable_graph_mode_decode_no_padding=enable_graph_mode_decode_no_padding,
            enable_prefill_piecewise_graph=enable_prefill_piecewise_graph,
            max_tokens_for_graph_mode=max_tokens_for_graph_mode,
            enable_shm=enable_shm,
            is_local=is_local,
            input_shm_size=input_shm_size,
            output_shm_size=output_shm_size,
            disable_log_stats=disable_log_stats,
            extension_impl=extension_impl,
            model_impl=model_impl,
            enable_graph_double_buffer=enable_graph_double_buffer,
            acl_graph_decode_batch_size_limit=acl_graph_decode_batch_size_limit,
            disable_graph_warmup=disable_graph_warmup,
        )

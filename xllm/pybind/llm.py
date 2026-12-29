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

import os
import time
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from xllm_export import LLMMaster, Options, RequestOutput, RequestParams, infer_model_backend

from . import utils
from .offline import GenerationModel
from .params import (
    PoolingParams,
    _RequestParamsProxy,
    to_request_params,
    to_request_params_list,
)


class EmbeddingOutputs:
    def __init__(self, output: RequestOutput) -> None:
        embedding = []
        if output.outputs and len(output.outputs) > 0:
            embedding = output.outputs[0].embeddings
        self.embedding = embedding
        self.embeddings = embedding


class EmbeddingOutput:
    def __init__(self, output: RequestOutput) -> None:
        self.prompt = output.prompt
        self.outputs = EmbeddingOutputs(output)
        self.status = output.status
        self.usage = output.usage
        self.request_output = output


class LLM(GenerationModel):
    """Run a text or multimodal checkpoint with the same generation API.

    The checkpoint and registry determine the loading mode. Set
    language_model_only=True to skip the multimodal components.
    """

    def __init__(
        self,
        model: str,
        task: str = "generate",
        runner: str | None = None,
        draft_model: str | None = "",
        limit_image_per_prompt: int = 8,
        block_size: int = 128,
        max_cache_size: int = 0,
        max_memory_utilization: float = 0.8,
        enable_prefix_cache: bool = True,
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
        master_node_addr: str = "",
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
        disable_ttft_profiling: bool = False,
        enable_graph: bool = False,
        enable_graph_mode_decode_no_padding: bool = False,
        enable_prefill_piecewise_graph: bool = False,
        max_tokens_for_graph_mode: int = 2048,
        enable_shm: bool = False,
        is_local: bool = True,
        input_shm_size: int = 1024,
        output_shm_size: int = 128,
        kv_cache_dtype: str = "auto",
        disable_log_stats: bool = True,
        extension_impl: str = "",
        enable_graph_double_buffer: bool = True,
        acl_graph_decode_batch_size_limit: int = 16,
        disable_graph_warmup: bool = False,
        *,
        language_model_only: bool = False,
        backend: str | None = None,
        model_impl: str = "",
        max_encoder_cache_size: int = 0,
        max_processor_cache_items: int = 256,
        **kwargs: Any,
    ) -> None:
        if kwargs:
            unknown = ", ".join(sorted(kwargs.keys()))
            raise TypeError(f"Unexpected keyword arguments: {unknown}")

        if runner is not None:
            if runner != "pooling":
                raise ValueError(f"unsupported runner: {runner}")
            task = "embed"

        if not os.path.exists(model):
            raise ValueError(f"model {model} not exists")

        self.model = model
        if backend is None:
            backend = infer_model_backend(os.fspath(model), language_model_only)
        elif backend not in ("llm", "vlm"):
            raise ValueError(f"unsupported backend: {backend}")
        elif language_model_only and backend == "vlm":
            raise ValueError("language_model_only cannot be combined with backend='vlm'")

        options = Options()
        options.model_path = model
        options.model_impl = model_impl
        options.extension_impl = extension_impl
        options.task_type = task
        options.draft_model_path = draft_model
        options.backend = backend
        options.limit_image_per_prompt = limit_image_per_prompt
        options.block_size = block_size
        options.max_cache_size = max_cache_size
        options.max_memory_utilization = max_memory_utilization
        options.enable_prefix_cache = enable_prefix_cache
        options.max_encoder_cache_size = max_encoder_cache_size
        options.max_processor_cache_items = max_processor_cache_items
        options.max_tokens_per_batch = max_tokens_per_batch
        options.max_seqs_per_batch = max_seqs_per_batch
        options.max_tokens_per_chunk_for_prefill = max_tokens_per_chunk_for_prefill
        options.num_speculative_tokens = num_speculative_tokens
        options.speculative_algorithm = speculative_algorithm
        options.num_request_handling_threads = num_request_handling_threads
        options.communication_backend = communication_backend
        options.rank_tablefile = rank_tablefile
        options.expert_parallel_degree = expert_parallel_degree
        options.enable_chunked_prefill = enable_chunked_prefill
        if master_node_addr:
            options.master_node_addr = master_node_addr
        else:
            free_port = utils.get_free_port()
            options.master_node_addr = "127.0.0.1:" + str(free_port)
        options.transfer_listen_port = transfer_listen_port
        options.nnodes = nnodes
        options.node_rank = node_rank
        options.dp_size = dp_size
        options.cp_size = cp_size
        options.ep_size = ep_size
        options.instance_name = instance_name
        options.enable_disagg_pd = enable_disagg_pd
        options.enable_schedule_overlap = enable_schedule_overlap
        options.kv_cache_transfer_mode = kv_cache_transfer_mode
        options.disable_ttft_profiling = disable_ttft_profiling
        options.enable_graph = enable_graph
        options.disable_graph_warmup = disable_graph_warmup
        options.enable_graph_double_buffer = enable_graph_double_buffer
        options.acl_graph_decode_batch_size_limit = acl_graph_decode_batch_size_limit
        options.enable_graph_mode_decode_no_padding = enable_graph_mode_decode_no_padding
        options.enable_prefill_piecewise_graph = enable_prefill_piecewise_graph
        options.max_tokens_for_graph_mode = max_tokens_for_graph_mode
        options.enable_offline_inference = True
        options.max_concurrent_requests = 0
        options.spawn_worker_path = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        options.enable_shm = enable_shm
        options.is_local = is_local
        options.input_shm_size = input_shm_size
        options.output_shm_size = output_shm_size
        options.kv_cache_dtype = kv_cache_dtype
        options.disable_log_stats = disable_log_stats
        super().__init__(LLMMaster(options), backend)

    def embed(
        self,
        prompts: str | list[str],
        pooling_params: RequestParams | PoolingParams | list[RequestParams | PoolingParams] | None = None,
        wait_for_schedule: bool = True,
        use_tqdm: bool | Callable[..., Any] = True,
    ) -> list[EmbeddingOutput]:
        request_params_list = to_request_params_list(pooling_params, default_cls=PoolingParams)
        for params in request_params_list:
            params.is_embeddings = True

        use_params: RequestParams | list[RequestParams]
        if len(request_params_list) == 1:
            use_params = request_params_list[0]
        else:
            use_params = request_params_list

        outputs = self.generate(
            prompts, request_params=use_params, wait_for_schedule=wait_for_schedule, use_tqdm=use_tqdm
        )
        return [EmbeddingOutput(output) for output in outputs]

    @staticmethod
    def _normalize_selector_values(
        prompts: Sequence[str],
        selector: str | dict | Sequence[str | dict],
    ) -> list[str]:
        def get_literal(value: str | dict) -> str:
            if isinstance(value, str):
                return value
            if isinstance(value, dict):
                selector_type = value.get("type", "literal")
                literal = value.get("value", "")
                if selector_type != "literal":
                    raise ValueError("selector.type must be literal")
                if not isinstance(literal, str) or not literal:
                    raise ValueError("selector.value is required")
                return literal
            raise ValueError("selector must be a string or dict")

        if isinstance(selector, (str, dict)):
            literal = get_literal(selector)
            return [literal for _ in prompts]

        selector_values = list(selector)
        if len(selector_values) != len(prompts):
            raise ValueError("selector count must match prompts count")
        return [get_literal(item) for item in selector_values]

    @staticmethod
    def _build_request_params_list(
        prompts: Sequence[str],
        request_params: RequestParams | Sequence[RequestParams] | None,
    ) -> list[RequestParams]:
        if request_params is None:
            return [RequestParams() for _ in prompts]
        if isinstance(request_params, RequestParams):
            if len(prompts) != 1:
                raise ValueError("request_params must be a list when prompts has multiple items")
            return [request_params]

        params_list = list(request_params)
        if len(params_list) != len(prompts):
            raise ValueError("request_params count must match prompts count")
        return params_list

    def sample(
        self,
        prompts: str | list[str],
        selector: str | dict | Sequence[str | dict],
        request_params: RequestParams | Sequence[RequestParams] | None = None,
        logprobs: int = 5,
        wait_schedule_done: bool = True,
    ) -> list[RequestOutput]:
        if isinstance(prompts, str):
            prompts = [prompts]
        if not prompts:
            return []

        selector_values = self._normalize_selector_values(prompts, selector)
        params_list = self._build_request_params_list(prompts, request_params)
        if len(params_list) > 1:
            # sample() 会原地修改每个 RequestParams（如 request_id/sample_slots）。
            # 若复用同一个对象，会在并发批处理时互相覆盖。
            unique_param_objects = {id(p) for p in params_list}
            if len(unique_param_objects) != len(params_list):
                raise ValueError(
                    "request_params contains duplicated RequestParams objects. "
                    "Please create one RequestParams instance per prompt."
                )

        for i, prompt in enumerate(prompts):
            params = params_list[i]
            if not params.request_id:
                params.request_id = "sample-" + uuid.uuid4().hex

            params.max_tokens = 1
            params.n = 1
            params.best_of = 1
            params.logprobs = True
            params.top_logprobs = logprobs
            params.add_special_tokens = True
            params.is_sample_request = True

            ok, sample_slots = self.master.build_sample_slots(
                params.request_id,
                prompt,
                selector_values[i],
            )
            if not ok:
                raise ValueError("Failed to build sample slots. selector.value must be a stable single special token.")
            params.sample_slots = sample_slots

        outputs = [None] * len(prompts)

        def callback(index: int, output: RequestOutput) -> bool:
            outputs[index] = output
            return True

        self.master.handle_batch_request(prompts, params_list, callback)

        if wait_schedule_done:
            pass

        self.master.generate()

        for i in range(len(outputs)):
            while outputs[i] is None:
                time.sleep(0.01)
            if outputs[i].status is not None and not outputs[i].status.ok:
                raise RuntimeError(f"sample request failed: {outputs[i].status.message}")
            outputs[i].prompt = prompts[i]

        return outputs

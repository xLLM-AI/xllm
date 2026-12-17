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

from itertools import pairwise

import torch

from xllm.python.attention.backend import AttentionMetadata
from xllm.python.model_executor.cp_utils import build_cp_context
from xllm.python.model_executor.forward_context import (
    EplbRuntimeState,
    ForwardContext,
    KVLoadContext,
    LayerSynchronizer,
    forward_context,
)
from xllm.python.model_executor.input_batch import InputBatch
from xllm.python.model_executor.runners.base import BaseRunner, ModelExecutionOutput
from xllm.python.model_executor.v4_cp_context import build_deepseek_v4_cp_context


class EagerRunner(BaseRunner):
    cp_size: int = 1
    cp_rank: int = 0

    def execute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
        input_embedding: torch.Tensor | None = None,
        layer_synchronizer: LayerSynchronizer | None = None,
        mtp_topk_indices: torch.Tensor | None = None,
        *,
        use_cp: bool = False,
        eplb: EplbRuntimeState | None = None,
        kv_load: KVLoadContext | None = None,
        input_batch: InputBatch | None = None,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None = None,
    ) -> ModelExecutionOutput:
        cp_context = v4_cp_context = None
        idle_cp_rank = use_cp and len(metadata.q_cu_seq_lens_host_values) == 1
        if use_cp and not idle_cp_rank:
            offsets = metadata.q_cu_seq_lens_host_values
            from xllm.python.attention.dsa_attention import DsaAttentionBackend

            packed_rows = offsets[-1]
            if input_ids.shape != (packed_rows,) or positions.shape != input_ids.shape:
                raise ValueError("CP requires one token and position per host query row")
            if input_embedding is not None and (input_embedding.ndim == 0 or input_embedding.shape[0] != packed_rows):
                raise ValueError("CP packed input_embedding must contain one embedding per host query row")
            kv_lens = metadata.kv_seq_lens_host_values or ()
            backend = self.attention_backend
            dsa = isinstance(backend, DsaAttentionBackend)
            if not kv_lens and (dsa or backend.is_mla):
                raise RuntimeError("Python Context-Parallel requires host KV sequence lengths")
            if dsa:
                v4_cp_context = build_deepseek_v4_cp_context(self.cp_size, self.cp_rank, offsets, kv_lens, self.device)
            elif (
                backend.is_mla
                or not kv_lens
                or all(end - start == kv for (start, end), kv in zip(pairwise(offsets), kv_lens, strict=True))
            ):
                cp_context = build_cp_context(offsets, kv_lens or None, self.cp_size, self.cp_rank, self.device)

        # Admission and context construction must finish before prepare(). A
        # sharded MLA backend enters CP collectives during prepare, so rejecting
        # unsupported batches afterwards could leave peer ranks deadlocked.
        execution_contexts = self._build_execution_contexts(metadata, input_batch)

        with forward_context(
            ForwardContext(
                self.attention_backend,
                self.device,
                metadata,
                self.layer_caches,
                layer_synchronizer=layer_synchronizer,
                layer_shared_cache=execution_contexts,
                cp_context=cp_context,
                idle_cp_rank=idle_cp_rank,
                v4_cp_context=v4_cp_context,
                eplb=eplb,
                kv_load=kv_load,
            )
        ):
            self.attention_backend.prepare(metadata)
            if deepstack_input_embeds is not None:
                output = self.model(
                    input_ids, positions, input_embedding, deepstack_input_embeds=deepstack_input_embeds
                )
            elif mtp_topk_indices is not None:
                output = self.model(input_ids, positions, input_embedding, mtp_topk_indices)
            # Draft-MTP steps carry the target's (or previous draft step's)
            # hidden state as input_embedding; the MTP body fuses it with the
            # token embedding. Regular steps take the 2-arg path.
            elif input_embedding is None:
                output = self.model(input_ids, positions)
            else:
                output = self.model(input_ids, positions, input_embedding)
            if kv_load is not None:
                kv_load.check_consumed()
            return output

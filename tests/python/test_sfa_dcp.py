# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

"""CPU tests for SFA DCP graph-prepare metadata."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from xllm.python.attention.backend import LayerCache, MlaIndexContext, normalize_attention_lse
from xllm.python.attention.kv_shard_layout import KVShardLayout
from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend
from xllm.python.attention.sfa_dcp_backend import SfaDcpAttentionBackend
from xllm.python.layers.sfa_dcp import (
    AscendSFADCPImpl,
    AscendSFADCPMetadataBuilder,
)
from xllm.python.model_executor.forward_context import (
    AclGraphExecutionState,
    ForwardContext,
    copy_into_execution_buffer,
    forward_context,
)
from xllm.python.models import deepseek_v32, glm5_2


def _cpu_context(execution_state: AclGraphExecutionState | None) -> ForwardContext:
    return ForwardContext(
        attention_backend=MagicMock(),
        device=torch.device("cpu"),
        metadata=MagicMock(),
        layer_caches=[],
        execution_state=execution_state,
    )


def test_copy_into_execution_buffer_reuses_graph_storage() -> None:
    state = AclGraphExecutionState({})
    with forward_context(_cpu_context(state)):
        first = torch.tensor([1, 2, 3], dtype=torch.int32)
        buffer = copy_into_execution_buffer(("DCP_LOCAL_SLOTS", (3,)), first)
        pointer = buffer.data_ptr()
        second = torch.tensor([4, 5, 6], dtype=torch.int32)
        reused = copy_into_execution_buffer(("DCP_LOCAL_SLOTS", (3,)), second)

        assert reused.data_ptr() == pointer
        assert torch.equal(reused, second)


def test_copy_into_execution_buffer_eager_returns_source() -> None:
    source = torch.tensor([1, 2], dtype=torch.int32)
    assert copy_into_execution_buffer(("DCP_LOCAL_SLOTS", (2,)), source) is source
    with forward_context(_cpu_context(None)):
        out = copy_into_execution_buffer(("DCP_LOCAL_SLOTS", (2,)), source)
        assert out is source


@pytest.mark.parametrize("with_scale", [False, True])
def test_mla_index_materialization_keeps_cache_scale_and_table_together(with_scale: bool) -> None:
    backend = object.__new__(NpuPagedAttentionBackend)
    backend._mla_cp_block_tables = {}
    backend._block_table_i32 = torch.tensor([[1]], dtype=torch.int32)
    backend._mla_actual_seq_q = backend._mla_actual_seq_kv = torch.tensor([1])
    backend._metadata = MagicMock(has_kv_shard=False, slot_mapping=torch.tensor([0]))
    scale = torch.empty(1) if with_scale else None
    backend._kv_caches = [LayerCache(key=None, value=None, index=torch.empty(1), indexer_scale=scale)]
    cache = torch.empty(2)
    materialized_scale = torch.empty(2) if with_scale else None
    table = torch.tensor([[0, 1]], dtype=torch.int32)
    cp = SimpleNamespace(
        segment_seq_indices=torch.tensor([0, 0]),
        q_cu_seqlens_tensor=torch.tensor([1, 2]),
        segment_kv_seq_lens_tensor=torch.tensor([1, 2]),
    )
    with (
        patch(
            "xllm.python.attention.npu_paged_attention.get_forward_context", return_value=SimpleNamespace(cp_context=cp)
        ),
        patch.object(backend, "_materialize_cp_cache", side_effect=[(cache, table), (materialized_scale, table)]),
    ):
        index = backend.mla_index_context(
            MagicMock(layer_id=0, supports_cp_nope_prefill=False, mla_index_context_builder=None)
        )
        actual, actual_scale, actual_table = index.materialize_index_cache()
    assert actual is cache
    assert actual_scale is materialized_scale
    torch.testing.assert_close(actual_table, table.repeat(2, 1))


def test_glm_quant_indexer_without_cp_uses_materialized_scale() -> None:
    indexer = glm5_2.Glm52Indexer.__new__(glm5_2.Glm52Indexer)
    nn.Module.__init__(indexer)
    indexer.n_head = 1
    indexer.head_dim = 2
    indexer.rope_dim = 0
    indexer.topk = 2
    indexer.indexer_rope_interleave = False
    indexer._q_stream = None
    indexer._weights_stream = None
    indexer._wk_weights_proj_ready = False
    indexer.wq_b = MagicMock(return_value=torch.ones(2, 2))
    indexer.wk = MagicMock(return_value=torch.ones(2, 2))
    indexer.k_norm = nn.Identity()
    indexer.weights_proj = MagicMock(return_value=torch.ones(2, 1))
    indexer.hadamard = torch.eye(2)

    persistent_cache = torch.empty(2, 2, 1, dtype=torch.int8)
    persistent_scale = torch.empty(2, 2, 1, dtype=torch.float16)
    materialized_cache = torch.empty(4, 2, 1, dtype=torch.int8)
    materialized_scale = torch.empty(4, 2, 1, dtype=torch.float16)
    materialized_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    topk = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    update_index_cache = MagicMock()
    materialize_index_cache = MagicMock(return_value=(materialized_cache, materialized_scale, materialized_table))
    context = MlaIndexContext(
        index_cache=persistent_cache,
        slot_mapping=torch.tensor([0, 1], dtype=torch.int32),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        actual_seq_q=torch.tensor([2], dtype=torch.int32),
        actual_seq_kv=torch.tensor([4], dtype=torch.int32),
        index_cache_scale=persistent_scale,
        get_quant_indexer_metadata=MagicMock(return_value=torch.empty(0)),
        update_index_cache=update_index_cache,
        materialize_index_cache=materialize_index_cache,
        cp_context=None,
    )

    def dynamic_quant(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        quantized = torch.ones_like(value, dtype=torch.int8)
        scale = torch.ones(value.shape[:-1], dtype=torch.float32)
        return quantized, scale

    with (
        patch.object(deepseek_v32, "apply_rotary_half", side_effect=lambda value, _cos, _sin: value),
        patch.object(
            glm5_2.kernels,
            "dynamic_quant",
            side_effect=dynamic_quant,
            create=True,
        ),
        patch.object(
            glm5_2.kernels,
            "quant_lightning_indexer",
            return_value=topk,
            create=True,
        ) as quant_lightning_indexer,
        forward_context(_cpu_context(None)),
    ):
        output = indexer.select_qli(
            torch.ones(2, 3),
            torch.ones(2, 3),
            context,
            (torch.empty(2, 0), torch.empty(2, 0)),
            (torch.empty(2, 0), torch.empty(2, 0)),
        )

    assert output is topk
    materialize_index_cache.assert_called_once_with()
    assert quant_lightning_indexer.call_args.args[1] is materialized_cache
    assert quant_lightning_indexer.call_args.args[4] is materialized_scale
    assert quant_lightning_indexer.call_args.args[8] is materialized_table


def test_graph_lse_preserves_single_head() -> None:
    lse = torch.arange(8).view(1, 8, 1)
    torch.testing.assert_close(normalize_attention_lse(lse, torch.empty(8, 1, 16)), lse[0])


def _dcp_impl() -> AscendSFADCPImpl:
    return AscendSFADCPImpl(
        None,
        scale=0.1,
        index_topk=8,
        layout=KVShardLayout(physical_block_size=4, dcp_size=2, dcp_rank=0),
    )


@pytest.mark.parametrize("rope_width", [0, 4])
def test_query_gather_unpacks_rope_before_sfa(rope_width: int) -> None:
    impl = _dcp_impl()
    rope = torch.randn(2, 4, rope_width) if rope_width else None
    ql_nope = torch.randn(2, 4, 8)
    sfa_out = torch.randn(2, 4, 8)
    merged = torch.randn(2, 2, 8)
    topk = torch.zeros(2, 1, 8, dtype=torch.int32)
    kv = torch.randn(4, 4, 1, 8)
    with (
        patch.object(impl, "_remap_sparse_indices", side_effect=lambda indices: indices),
        patch(
            "xllm.python.layers.sfa_dcp.sparse_flash_attention_lse", return_value=(sfa_out, torch.zeros(2, 4))
        ) as sparse_attn,
        patch(
            "xllm.python.kernels_npu.triton.dcp_packed_a2a.pack_dcp_output_lse", return_value=torch.empty(2, 2, 2, 9)
        ) as pack,
        patch(
            "xllm.python.kernels_npu.triton.dcp_packed_a2a.fused_dcp_lse_combine",
            return_value=merged,
        ) as combine,
        patch("xllm.python.layers.sfa_dcp.dist.all_to_all_single") as exchange,
    ):
        out = impl.execute(
            ql_nope,
            rope,
            (kv, torch.randn(4, 4, 1, rope_width) if rope_width else None),
            topk,
            torch.tensor([[1, 2]], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
            torch.tensor([8], dtype=torch.int32),
        )
    assert out is merged
    torch.testing.assert_close(sparse_attn.call_args.kwargs["query"], ql_nope)
    torch.testing.assert_close(sparse_attn.call_args.kwargs["query_rope"], rope)
    assert pack.call_args.args[0] is sfa_out
    exchange.assert_called_once()
    assert combine.call_args.args[0] is exchange.call_args.args[0]


@pytest.mark.parametrize("rope_width", [None, 4])
def test_kv_gather_unpacks_nonempty_rope(rope_width: int | None) -> None:
    impl = _dcp_impl()
    nope = torch.randn(4, 4, 1, 16)
    rope = torch.randn(4, 4, 1, rope_width) if rope_width is not None else None
    ids = torch.tensor([2, 1], dtype=torch.int32)
    gather = impl.start_kv_gather((nope, rope), ids)
    query = torch.randn(2, 4, 16)
    with patch("xllm.python.layers.sfa_dcp.sparse_flash_attention_lse", return_value=(query, None)) as kernel:
        impl.execute(
            query,
            torch.randn(2, 4, rope_width) if rope_width is not None else None,
            (nope, rope),
            torch.zeros(2, 1, 8, dtype=torch.int32),
            torch.tensor([[0, 1]]),
            torch.tensor([2]),
            torch.tensor([8]),
            gather,
        )
    torch.testing.assert_close(kernel.call_args.kwargs["key"], nope[ids])
    torch.testing.assert_close(kernel.call_args.kwargs["key_rope"], rope[ids] if rope is not None else None)


def test_prefill_gather_ignores_padded_and_stale_pages() -> None:
    builder = AscendSFADCPMetadataBuilder(layout=KVShardLayout(4, 2, 0), device=torch.device("cpu"))
    ids, table = builder._build_compact_kv_gather_metadata(
        torch.tensor([[3, -1, 999], [5, 3, 888]], dtype=torch.int32),
        torch.tensor([7, 9], dtype=torch.int32),
    )
    assert ids.tolist() == [3, 5]
    assert table[:, :2].tolist() == [[0, 2], [1, 3]]
    assert table[1, 2:4].tolist() == [0, 2]


def test_empty_cp_query_finishes_kv_collective_before_returning() -> None:
    impl = _dcp_impl()
    cache = torch.zeros(2, 4, 1, 4)
    gather = impl.start_kv_gather((cache, None), torch.tensor([1]))
    query = torch.empty(0, 2, 4)
    with (
        patch("xllm.python.layers.sfa_dcp.finish_all_gather", return_value=cache) as finish,
        patch("xllm.python.layers.sfa_dcp.sparse_flash_attention_lse") as kernel,
    ):
        output = impl.execute(
            query,
            None,
            (cache, None),
            torch.empty(0, 1, 4, dtype=torch.int32),
            torch.empty(0, 2, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            gather,
        )
    finish.assert_called_once()
    kernel.assert_not_called()
    assert output.shape == query.shape

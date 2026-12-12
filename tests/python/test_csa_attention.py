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

"""Call-contract tests for the DeepSeek-V4 CSA/HCA attention backend."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch

from xllm.python import kernels
from xllm.python.attention import csa_attention as csa_attention_module
from xllm.python.attention.backend import LayerCache
from xllm.python.attention.csa_attention import (
    DsaAttentionBackend,
    scatter_by_slot,
)
from xllm.python.model_executor.v4_cp_context import (
    build_deepseek_v4_cp_context,
)

if TYPE_CHECKING:
    from xllm.python.attention.backend import AttentionMetadata
    from xllm.python.attention.dsa_metadata import DsaMetadata


def _make_backend(**overrides: object) -> DsaAttentionBackend:
    compress_ratios = [0, 4, 128]
    kwargs = dict(
        compress_ratios=compress_ratios,
        sliding_window=128,
        n_layers=3,
        num_heads=8,
        index_topk=512,
        index_n_heads=64,
        index_head_dim=128,
        rope_head_dim=64,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    kwargs.update(overrides)
    return DsaAttentionBackend(**kwargs)


def test_cache_mappings_match_dsa_cache_order() -> None:
    c1, c4, c128 = _make_backend()._cache_mappings  # noqa: SLF001
    assert (c1[0], c1[1].ori_cache_idx) == (1, 0)
    assert (c4[0], vars(c4[1])) == (
        4,
        {
            "cmp_cache_idx": 0,
            "index_cache_idx": 1,
            "indexer_scale_cache_idx": 7,
            "ori_cache_idx": 2,
            "kv_state_cache_idx": 3,
            "score_state_cache_idx": 4,
            "index_kv_state_cache_idx": 5,
            "index_score_state_cache_idx": 6,
        },
    )
    m = c128[1]
    assert (c128[0], m.cmp_cache_idx, m.ori_cache_idx, m.kv_state_cache_idx, m.score_state_cache_idx) == (
        128,
        0,
        1,
        2,
        3,
    )


def test_scatter_by_slot_writes_rows() -> None:
    cache = torch.zeros(4, 3, dtype=torch.float32)
    slots = torch.tensor([0, -1, 2], dtype=torch.int32)
    value = torch.tensor([[1.0, 1.0, 1.0], [9.0, 9.0, 9.0], [2.0, 2.0, 2.0]])
    scatter_by_slot(cache, slots, value)
    torch.testing.assert_close(cache, torch.tensor([[1.0] * 3, [0.0] * 3, [2.0] * 3, [0.0] * 3]))


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend NPU")
def test_scatter_by_slot_npu_works_without_forward_context() -> None:
    initial_cache = torch.arange(12, dtype=torch.bfloat16).view(4, 3)
    cache = initial_cache.npu()
    slots = torch.tensor([1, -1, 2], dtype=torch.int32, device="npu")
    values = torch.tensor([[1, 1, 1], [9, 9, 9], [2, 2, 2]], dtype=cache.dtype, device="npu")

    scatter_by_slot(cache, slots, values)

    expected = initial_cache.clone()
    expected[1].fill_(1)
    expected[2].fill_(2)
    torch.testing.assert_close(cache.cpu(), expected)


def test_prepare_clamps_target_block_tables_to_draft_groups(monkeypatch) -> None:
    """An MTP draft backend consumes only its registered SWA manager table."""
    backend = DsaAttentionBackend(
        compress_ratios=[1],
        sliding_window=128,
        n_layers=1,
        num_heads=8,
        index_topk=512,
        index_n_heads=64,
        index_head_dim=128,
        rope_head_dim=64,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    monkeypatch.setattr(backend, "_move_metadata_to_device", lambda _metadata: None)
    monkeypatch.setattr(backend, "_build_precomputed_metadata", lambda *_args: None)
    metadata = SimpleNamespace(
        multi_block_tables=[
            torch.tensor([[10]], dtype=torch.int32),
            torch.tensor([[20]], dtype=torch.int32),
            torch.tensor([[30]], dtype=torch.int32),
        ],
        kv_seq_lens_host=torch.tensor([1], dtype=torch.int32),
        q_seq_lens_host=torch.tensor([1], dtype=torch.int32),
        new_cache_slots_host_values=[1280],
        is_prefill=True,
        is_chunked_prefill=False,
        is_dummy=False,
        dsa_positions=torch.tensor([0], dtype=torch.int64),
        dsa_cos_sin=None,
        dsa_graph_block_table_cols=0,
        dsa_graph_mode=False,
    )

    dsa = backend._build_dsa_metadata_for_forward(metadata)

    assert dsa.block_tables[0][0].tolist() == [[10]]
    assert dsa.slot_mappings[0][0].tolist() == [1280]


@pytest.mark.parametrize(
    ("index_topk", "expected_c4_columns", "expected_c128_slot"),
    [
        (512, 1, 3),
        (1024, 2, 7),
        (2048, 4, 15),
    ],
)
def test_empty_dp_metadata_uses_safe_lengths_and_cache_tables(
    monkeypatch,
    index_topk: int,
    expected_c4_columns: int,
    expected_c128_slot: int,
) -> None:
    backend = _make_backend()
    backend.index_topk = index_topk
    backend.bind_kv_caches(
        [
            LayerCache(key=None, value=None, swa=torch.empty((2, 128, 1, 1))),
            LayerCache(
                key=torch.empty((4, 128, 1, 1)),
                value=None,
                swa=torch.empty((2, 128, 1, 1)),
            ),
            LayerCache(
                key=torch.empty((1, 128, 1, 1)),
                value=None,
                swa=torch.empty((2, 128, 1, 1)),
            ),
        ]
    )
    monkeypatch.setattr(backend, "_move_metadata_to_device", lambda _metadata: None)
    monkeypatch.setattr(backend, "_build_precomputed_metadata", lambda *_args: None)
    metadata = SimpleNamespace(
        multi_block_tables=[],
        kv_seq_lens_host=torch.tensor([1], dtype=torch.int32),
        q_seq_lens_host=torch.tensor([1], dtype=torch.int32),
        is_prefill=True,
        is_chunked_prefill=False,
        is_dummy=True,
        dsa_metadata=None,
        dsa_positions=torch.tensor([0], dtype=torch.int64),
        dsa_cos_sin=None,
        dsa_c4_cos_sin=None,
        dsa_c128_cos_sin=None,
        dsa_graph_mode=False,
        dsa_graph_block_table_cols=0,
    )

    dsa = backend._build_dsa_metadata_for_forward(metadata)

    assert dsa.seq_lens.tolist() == [index_topk]
    assert dsa.seq_lens_q.tolist() == [1]
    assert dsa.max_seq_len == index_topk
    assert dsa.max_query_len == 1
    assert tuple(dsa.block_tables[1][0].shape) == (1, expected_c4_columns)
    assert dsa.slot_mappings[0][0].tolist() == [127]
    assert dsa.slot_mappings[1][0].tolist() == [127]
    assert dsa.slot_mappings[2][0].tolist() == [expected_c128_slot]


@pytest.mark.parametrize("index_topk", [512, 1024, 2048])
def test_empty_dp_graph_metadata_preserves_bucket_rows(monkeypatch, index_topk: int) -> None:
    backend = _make_backend()
    backend.index_topk = index_topk
    monkeypatch.setattr(backend, "_move_metadata_to_device", lambda _metadata: None)
    monkeypatch.setattr(backend, "_build_precomputed_metadata", lambda *_args: None)
    graph_block_table_cols = max(8, index_topk // 128)
    metadata = SimpleNamespace(
        multi_block_tables=[
            torch.full((4, graph_block_table_cols), -1, dtype=torch.int32),
            torch.full((4, graph_block_table_cols), -1, dtype=torch.int32),
            torch.full((4, graph_block_table_cols), -1, dtype=torch.int32),
        ],
        kv_seq_lens_host=None,
        kv_seq_lens_host_values=[1, 0, 0, 0],
        q_seq_lens_host=None,
        q_seq_lens=torch.ones(4, dtype=torch.int32),
        is_prefill=False,
        is_chunked_prefill=False,
        is_dummy=True,
        dsa_metadata=None,
        dsa_positions=torch.zeros(4, dtype=torch.int64),
        dsa_cos_sin=None,
        dsa_c4_cos_sin=None,
        dsa_c128_cos_sin=None,
        dsa_graph_mode=True,
        dsa_graph_block_table_cols=graph_block_table_cols,
    )
    dummy_tables = backend._build_empty_dp_block_tables(
        list(metadata.multi_block_tables),
        4,
        index_topk,
        torch.device("cpu"),
        graph_mode=True,
        graph_block_table_capacity_cols=graph_block_table_cols,
    )

    dsa = backend._build_dsa_metadata_for_forward(metadata)

    assert tuple(dummy_tables[0].shape) == (4, 1)
    assert dsa.seq_lens.tolist() == [index_topk] * 4
    assert dsa.seq_lens_q.tolist() == [1, 1, 1, 1]
    assert tuple(dsa.block_tables[0][0].shape) == (4, graph_block_table_cols)
    expected_swa_column = index_topk // 128 - 1
    assert dsa.block_tables[0][0][:, expected_swa_column].tolist() == [0, 0, 0, 0]
    assert tuple(dsa.block_tables[1][0].shape) == (4, graph_block_table_cols)
    assert dsa.block_tables[1][0][:, 0].tolist() == [0, 0, 0, 0]
    assert dsa.slot_mappings[0][0][:4].tolist() == [127, 127, 127, 127]
    assert dsa.slot_mappings[1][0][:4].tolist() == [127, 127, 127, 127]
    expected_c128_slot = index_topk // 128 - 1
    assert dsa.slot_mappings[2][0][:4].tolist() == [expected_c128_slot] * 4


def test_empty_dp_graph_rejects_insufficient_swa_capacity() -> None:
    backend = _make_backend()
    block_tables = [torch.full((4, 8), -1, dtype=torch.int32) for _ in range(3)]

    with pytest.raises(ValueError, match="SWA block table capacity is too small"):
        backend._build_empty_dp_block_tables(
            block_tables,
            4,
            2048,
            torch.device("cpu"),
            graph_mode=True,
            graph_block_table_capacity_cols=8,
        )


def test_decode_precomputed_metadata_matches_cpp_contract(monkeypatch) -> None:
    backend = _make_backend()
    sparse_calls: list[dict] = []
    qli_calls: list[dict] = []

    def fake_sparse_metadata(**kwargs):
        sparse_calls.append(kwargs)
        return torch.tensor([kwargs["cmp_ratio"]], dtype=torch.int32)

    def fake_qli_metadata(**kwargs):
        qli_calls.append(kwargs)
        return torch.tensor([4], dtype=torch.int32)

    monkeypatch.setattr(
        kernels,
        "sparse_attn_sharedkv_metadata",
        fake_sparse_metadata,
        raising=False,
    )
    monkeypatch.setattr(
        kernels,
        "quant_lightning_indexer_metadata",
        fake_qli_metadata,
        raising=False,
    )
    compressed_metadata = SimpleNamespace(
        actual_seq_lengths_query=torch.tensor([0, 1], dtype=torch.int32),
        actual_seq_lengths_kv=torch.tensor([85], dtype=torch.int32),
        seq_lens_q=torch.tensor([1], dtype=torch.int32),
        seq_lens=torch.tensor([85], dtype=torch.int32),
        max_query_len=1,
        max_seq_len=85,
    )

    backend.bind_kv_caches([LayerCache(key=None, value=None, swa=torch.empty((1, 128, 1, 512)))])
    backend._build_precomputed_metadata(compressed_metadata, SimpleNamespace(is_prefill=False))

    assert [call["cmp_ratio"] for call in sparse_calls] == [1, 4, 128]
    assert all(call["head_dim"] == 512 for call in sparse_calls)
    assert all(call["cu_seqlens_q"].tolist() == [0, 1] for call in sparse_calls)
    assert all(call["cu_seqlens_ori_kv"].numel() == 0 for call in sparse_calls)
    assert sparse_calls[1]["cmp_topk"] == 512
    assert qli_calls[0]["actual_seq_lengths_query"].tolist() == [1]
    assert qli_calls[0]["actual_seq_lengths_key"].tolist() == [85]
    assert qli_calls[0]["head_dim"] == 128
    assert compressed_metadata.precomputed_metadata_inputs[0] is compressed_metadata.actual_seq_lengths_query


def test_forward_rope_state_is_owned_by_each_metadata(monkeypatch) -> None:
    backend = _make_backend(rope_head_dim=8)
    monkeypatch.setattr(backend, "_move_metadata_to_device", lambda compressed_metadata: None)
    monkeypatch.setattr(
        backend,
        "_build_precomputed_metadata",
        lambda compressed_metadata, metadata=None: None,
    )

    rope_cache = torch.arange(256 * 8, dtype=torch.float32).view(256, 8)

    compressed_cache = rope_cache + 1

    def make_metadata(kv_len: int, q_len: int) -> SimpleNamespace:
        return SimpleNamespace(
            multi_block_tables=[],
            kv_seq_lens_host=torch.tensor([kv_len], dtype=torch.int32),
            q_seq_lens_host=torch.tensor([q_len], dtype=torch.int32),
            is_prefill=q_len > 1,
            is_chunked_prefill=False,
            dsa_metadata=None,
            dsa_positions=torch.arange(kv_len - q_len, kv_len),
            dsa_cos_sin=rope_cache,
            dsa_c4_cos_sin=compressed_cache,
            dsa_c128_cos_sin=compressed_cache,
            dsa_graph_block_table_cols=0,
            dsa_graph_mode=False,
        )

    prefill_tokens = 148
    prefill = make_metadata(prefill_tokens, prefill_tokens)
    backend.prepare(prefill)
    decode = make_metadata(85, 1)
    backend.prepare(decode)
    backend.prepare_dsa_metadata_for_forward(prefill)
    backend.prepare_dsa_metadata_for_forward(decode)
    assert decode.dsa_metadata is not prefill.dsa_metadata
    cos, sin = prefill.dsa_metadata.input_rope_by_ratio[1]
    torch.testing.assert_close(cos, rope_cache[:prefill_tokens, :4].repeat_interleave(2, dim=-1))
    torch.testing.assert_close(sin, rope_cache[:prefill_tokens, 4:].repeat_interleave(2, dim=-1))
    c4_cos, _ = prefill.dsa_metadata.input_rope_by_ratio[4]
    assert c4_cos is prefill.dsa_metadata.input_rope_by_ratio[128][0]
    torch.testing.assert_close(prefill.dsa_metadata.c4_cos[1], c4_cos[4])
    torch.testing.assert_close(prefill.dsa_metadata.c128_cos[0], c4_cos[0])


def test_cp_localization_keeps_runtime_metadata_read_only(monkeypatch) -> None:
    backend = _make_backend(rope_head_dim=8)
    backend.bind_kv_caches([LayerCache(key=None, value=None, swa=torch.empty((1, 128, 1, 512)))])

    class _ReadOnlyMetadata:
        is_prefill = True
        is_chunked_prefill = False

        def __init__(self) -> None:
            self.multi_block_tables: list[torch.Tensor] = []
            self.dsa_positions = torch.arange(4, dtype=torch.int64)
            self.dsa_metadata = None
            self.dp_execution_token_counts = (4,)
            self.dsa_cos_sin = torch.arange(64, dtype=torch.float32).view(8, 8)
            self.dsa_c4_cos_sin = self.dsa_c128_cos_sin = self.dsa_cos_sin + 32

        @property
        def q_seq_lens_host(self) -> torch.Tensor:
            return torch.tensor([4], dtype=torch.int32)

        @property
        def kv_seq_lens_host(self) -> torch.Tensor:
            return torch.tensor([8], dtype=torch.int32)

        @property
        def max_query_len(self) -> int:
            return 4

        @property
        def max_seq_len(self) -> int:
            return 8

    captured = []

    def capture_precomputed(**kwargs):
        captured.append(kwargs)
        return torch.empty(0, dtype=torch.int32)

    monkeypatch.setattr(kernels, "sparse_attn_sharedkv_metadata", capture_precomputed)
    monkeypatch.setattr(kernels, "quant_lightning_indexer_metadata", lambda **_kwargs: torch.empty(0))
    metadata = cast("AttentionMetadata", _ReadOnlyMetadata())
    backend.prepare_dsa_metadata_for_forward(metadata)
    dsa = cast("DsaMetadata", metadata.dsa_metadata)
    global_cos, _ = dsa.input_rope_by_ratio[4]
    compressor_cos = dsa.c4_cos
    captured.clear()
    cp_context = build_deepseek_v4_cp_context(2, 0, [4], [8])
    assert cp_context is not None

    backend.localize_dsa_metadata_for_cp(cp_context, metadata)

    local_cos, _ = dsa.input_rope_by_ratio[4]
    assert cp_context.global_rope_by_ratio[4][0] is global_cos
    assert dsa.c4_cos is compressor_cos
    torch.testing.assert_close(local_cos, global_cos[:2])
    assert dsa.seq_lens_q.tolist() == [2]
    assert dsa.seq_lens.tolist() == [6]
    assert len(captured) == 3
    for inputs in captured:
        assert inputs["max_seqlen_q"] == 2
        assert inputs["max_seqlen_kv"] == 6
        assert inputs["cu_seqlens_q"].tolist() == [0, 2]
        assert inputs["cu_seqlens_ori_kv"].tolist() == [0, 6]
    assert metadata.q_seq_lens_host.tolist() == [4]
    assert metadata.kv_seq_lens_host.tolist() == [8]


def test_graph_dsa_refresh_preserves_tensor_addresses() -> None:
    def make_metadata(value: int, seq_rows: int) -> SimpleNamespace:
        query_rope = (torch.full((2, 2), value, dtype=torch.float32),) * 2
        return SimpleNamespace(
            seq_lens=torch.full((seq_rows,), value, dtype=torch.int32),
            seq_lens_q_host=[value] * seq_rows,
            block_tables=[[torch.full((seq_rows, 2), value, dtype=torch.int32)]],
            slot_mappings=[[torch.full((seq_rows,), value, dtype=torch.int32)]],
            input_rope_by_ratio={1: query_rope, 4: query_rope, 128: query_rope},
            c4_cos=torch.full((seq_rows, 2), value, dtype=torch.float32),
            ori_sparse_indices=torch.full((seq_rows, 1, 128), value, dtype=torch.int32),
            ori_topk_length=torch.full((seq_rows, 1), value, dtype=torch.int32),
            max_query_len=value,
            max_seq_len=value,
            is_acl_graph=True,
            graph_token_capacity=seq_rows,
            precomputed_metadata_inputs=(),
        )

    persistent = make_metadata(1, 4)
    refreshed = make_metadata(7, 2)
    seq_lens_ptr = persistent.seq_lens.data_ptr()
    block_table_ptr = persistent.block_tables[0][0].data_ptr()
    rope_ptr = persistent.input_rope_by_ratio[4][0].data_ptr()
    c4_cos_ptr = persistent.c4_cos.data_ptr()
    topk_length_ptr = persistent.ori_topk_length.data_ptr()

    DsaAttentionBackend._copy_graph_dsa_metadata(persistent, refreshed)

    assert persistent.seq_lens.data_ptr() == seq_lens_ptr
    assert persistent.seq_lens.tolist() == [7, 7, 0, 0]
    assert persistent.block_tables[0][0].data_ptr() == block_table_ptr
    assert persistent.block_tables[0][0].tolist() == [[7, 7], [7, 7], [-1, -1], [-1, -1]]
    assert persistent.slot_mappings[0][0].tolist() == [7, 7, -1, -1]
    assert persistent.input_rope_by_ratio[4][0].data_ptr() == rope_ptr
    assert persistent.input_rope_by_ratio[128][0].tolist() == [[7.0, 7.0], [7.0, 7.0]]
    assert persistent.c4_cos.data_ptr() == c4_cos_ptr
    assert persistent.c4_cos.tolist() == [[7.0, 7.0], [7.0, 7.0], [0.0, 0.0], [0.0, 0.0]]
    assert persistent.ori_sparse_indices[:, 0, 0].tolist() == [7, 7, -1, -1]
    assert persistent.ori_topk_length.data_ptr() == topk_length_ptr
    assert persistent.ori_topk_length.flatten().tolist() == [7, 7, 0, 0]
    assert persistent.max_query_len == 7
    assert persistent.max_seq_len == 7


def test_graph_dsa_build_uses_stable_host_length_values(monkeypatch) -> None:
    backend = _make_backend()
    monkeypatch.setattr(backend, "_move_metadata_to_device", lambda _metadata: None)
    monkeypatch.setattr(backend, "_build_precomputed_metadata", lambda *_args: None)
    metadata = SimpleNamespace(
        multi_block_tables=[],
        kv_seq_lens_host=None,
        kv_seq_lens_host_values=[9, 1],
        q_seq_lens_host=None,
        q_seq_lens=None,
        is_prefill=False,
        is_chunked_prefill=False,
        dsa_positions=torch.tensor([8, 0], dtype=torch.int64),
        dsa_cos_sin=None,
        dsa_graph_mode=True,
        dsa_graph_block_table_cols=4,
    )

    dsa = backend._build_dsa_metadata_for_forward(metadata)

    assert dsa.seq_lens.tolist() == [9, 1]
    assert dsa.seq_lens_q.tolist() == [1, 1]
    assert dsa.start_pos.tolist() == [8, 0]


def test_prefill_and_dummy_decode_metadata_stay_in_sync_with_execute(
    monkeypatch,
) -> None:
    backend = _make_backend(compress_ratios=[1], n_layers=1)
    swa = torch.zeros(2, 128, 1, 512, dtype=torch.float32)
    backend.bind_kv_caches([LayerCache(key=None, value=None, swa=swa)])
    block_table = torch.tensor([[1]], dtype=torch.int32)
    layer = SimpleNamespace(
        layer_id=0,
        attn_sink=torch.tensor([1.0], dtype=torch.float32),
        attn_sink_loaded=False,
    )
    calls: list[dict] = []

    def fake_sparse_attn(**kwargs):
        calls.append(kwargs)
        return kwargs["q"].clone(), torch.empty(0)

    monkeypatch.setattr(kernels, "sparse_attn_sharedkv", fake_sparse_attn)
    monkeypatch.setattr(
        kernels,
        "sparse_attn_sharedkv_metadata",
        lambda **kwargs: torch.tensor([kwargs["cmp_ratio"]]),
        raising=False,
    )

    def prepare_step(
        kv_len: int,
        q_len: int,
        is_prefill: bool,
        *,
        is_chunked_prefill: bool = False,
        is_dummy: bool = False,
    ):
        compressed_metadata = backend._builder.build(
            multi_block_tables=[block_table],
            kv_seq_lens=[kv_len],
            q_seq_lens=[q_len],
            positions=torch.arange(kv_len - q_len, kv_len, dtype=torch.int64),
            is_prefill=is_prefill,
            is_chunked_prefill=is_chunked_prefill,
        )
        metadata = SimpleNamespace(
            dsa_metadata=compressed_metadata,
            is_prefill=is_prefill,
            is_chunked_prefill=is_chunked_prefill,
            is_dummy=is_dummy,
            max_query_len=q_len,
            max_seq_len=kv_len,
            q_seq_lens_host=torch.tensor([q_len], dtype=torch.int32),
            kv_seq_lens_host=torch.tensor([kv_len], dtype=torch.int32),
        )
        backend._build_precomputed_metadata(compressed_metadata, metadata)
        monkeypatch.setattr(csa_attention_module, "get_forward_context", lambda: SimpleNamespace(metadata=metadata))

    prepare_step(kv_len=2, q_len=2, is_prefill=True)
    prefill_kv = torch.arange(2 * 512, dtype=torch.float32).view(2, 1, 512)
    backend.execute(torch.zeros(2, 8, 512), prefill_kv, prefill_kv, layer)
    assert torch.equal(swa[1, :2], prefill_kv)
    assert calls[-1]["ori_sparse_indices"] is None

    prepare_step(kv_len=3, q_len=1, is_prefill=False)
    decode_kv = torch.full((1, 1, 512), 7.0)
    backend.execute(torch.zeros(1, 8, 512), decode_kv, decode_kv, layer)
    assert torch.equal(swa[1, 2], decode_kv[0])
    assert calls[-1]["cu_seqlens_ori_kv"] is None
    assert calls[-1]["ori_sparse_indices"] is None
    assert calls[-1]["sinks"] is None

    prepare_step(kv_len=3, q_len=1, is_prefill=True, is_dummy=True)
    backend.execute(torch.zeros(1, 8, 512), decode_kv, decode_kv, layer)
    assert calls[-1]["cu_seqlens_ori_kv"] is None
    assert calls[-1]["ori_sparse_indices"] is None

    prepare_step(
        kv_len=3,
        q_len=1,
        is_prefill=False,
        is_chunked_prefill=True,
        is_dummy=True,
    )
    backend.execute(torch.zeros(1, 8, 512), decode_kv, decode_kv, layer)
    assert calls[-1]["cu_seqlens_ori_kv"] is not None
    assert calls[-1]["ori_sparse_indices"] is None

    layer.attn_sink_loaded = True
    prepare_step(kv_len=3, q_len=1, is_prefill=False)
    backend.execute(torch.zeros(1, 8, 512), decode_kv, decode_kv, layer)
    assert torch.equal(calls[-1]["sinks"], layer.attn_sink)

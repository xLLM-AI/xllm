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

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from xllm.python.kernels_npu.mxfp import dynamic_mx_quant, format_cast_mxfp8_nz, quant_matmul_mx
from xllm.python.models import glm5_4 as loop
from xllm.python.models import glm5_4_mtp as draft
from xllm.python.platform import current_platform
from xllm.python.registry import get_model_class


def test_loop_rejects_a3_before_reading_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_platform, "get_ascend_soc_generation", lambda: "a3")
    axes = dict(
        tp_size=8, tp_rank=3, ep_size=8, ep_rank=3, dp_size=1, cp_size=1, kv_split_size=1, layerwise_split_size=1
    )
    with pytest.raises(ValueError, match="Ascend A5"):
        get_model_class("glm_loop")({}, axes, torch.device("npu"))


def test_attention_projection_keeps_bf16_activation_and_group_scales() -> None:
    layer = loop.Glm54MXFP8Linear(torch.device("cpu"))
    layer.weight = torch.ones(64, 2).to(torch.float8_e4m3fn)
    layer.scale = torch.tensor([[[127, 128], [128, 126]]], dtype=torch.uint8)
    x = torch.ones(1, 64, dtype=torch.bfloat16)
    x[0, 0] = 1.625
    expected = x @ torch.tensor([[1, 2]] * 32 + [[2, 0.5]] * 32, dtype=torch.bfloat16)
    torch.testing.assert_close(loop._attention_linear(layer, x), expected, rtol=0, atol=0)


def test_two_cycle_prefill_preserves_causality_across_pages() -> None:
    metadata = SimpleNamespace(
        block_table=torch.tensor([[2, 0], [1, 3]]),
        kv_seq_lens_host_values=[3, 4],
        q_cu_seq_lens_host_values=[0, 2, 3],
        is_prefill=False,
        is_chunked_prefill=True,
    )
    requests = loop._request_rows(metadata, 2, 2, torch.device("cpu"))
    assert requests[0].slots.tolist() == [4, 5, 0]
    assert requests[1].slots.tolist() == [2, 3, 6, 7]
    keys = torch.arange(8, dtype=torch.bfloat16)[:, None]
    rope = torch.zeros_like(keys)
    indices = [torch.tensor([[0, 1, 2], [0, 1, 2]]), torch.tensor([[0, 1, 2, 3]])]
    out = loop._attend(
        torch.zeros(3, 1, 2, dtype=torch.bfloat16), (keys + 10, rope), (keys, rope), requests, indices, True, 1, 1.0
    )
    expected = torch.tensor(
        [(4 + 5 + 14 + 15) / 4, (4 + 5 + 0 + 15 + 10) / 5, (2 + 3 + 6 + 7 + 16 + 17) / 6], dtype=torch.bfloat16
    )
    torch.testing.assert_close(out.flatten(), expected)


def test_router_uses_bias_only_for_selection() -> None:
    moe = loop.Glm54MoE(
        dict(n_routed_experts=4, ep_comm_name="", num_experts_per_tok=2, routed_scaling_factor=2),
        torch.device("cpu"),
        1,
        2,
    )
    moe.gate = torch.tensor([[-1.0], [0.0], [1.0], [2.0]])
    moe.correction = torch.tensor([2.0, 0, 0, 0])
    indices, weights = moe._route(torch.ones(1, 1, dtype=torch.bfloat16))
    assert set(indices.flatten().tolist()) == {0, 3}
    values = moe.gate.flatten().sigmoid()[indices]
    torch.testing.assert_close(weights, 2 * values / values.sum())


@pytest.mark.skipif(current_platform.get_ascend_soc_generation() != "a5", reason="requires A5")
def test_a5_mxfp8_matmul_and_tp_norm() -> None:
    import torch_npu

    from xllm.python.kernels_npu.triton.rms_norm import tp_add_rms_norm

    x = torch.ones(16, 128, device="npu", dtype=torch.bfloat16)
    q, scales = dynamic_mx_quant(x, scale_alg=1)
    weight = torch.ones(128, 128, device="npu", dtype=torch.bfloat16)
    w, ws = dynamic_mx_quant(weight)
    y = quant_matmul_mx(q, w.T.contiguous(), ws.transpose(0, 1).contiguous(), scales)
    torch.testing.assert_close(y, x * 128)
    assert torch_npu.get_npu_format(format_cast_mxfp8_nz(w)) == 29
    residual = torch.randn(3, 6144, device="npu", dtype=torch.bfloat16)
    partials = torch.randn(8, 3, 6144, device="npu", dtype=torch.bfloat16)
    gamma = torch.ones_like(residual[0])
    norm, updated = tp_add_rms_norm(partials.flatten(0, 1), residual, gamma, 1e-6)
    expected = residual + partials.float().sum(0).bfloat16()
    torch.testing.assert_close(updated, expected, rtol=0, atol=0)
    torch.testing.assert_close(norm, torch.nn.functional.rms_norm(expected.float(), (6144,), eps=1e-6).bfloat16())


@pytest.mark.skipif(current_platform.get_ascend_soc_generation() != "a5", reason="requires A5")
def test_tp_norm_prefill_matches_16_token_batches() -> None:
    from xllm.python.kernels_npu.triton.rms_norm import tp_add_rms_norm

    # Large prefill batches used to change the FP32 sum and flip BF16 rounding.
    generator = torch.Generator().manual_seed(3163)
    residual = torch.randn(513, 6144, generator=generator).bfloat16().npu()
    gamma = torch.randn(6144, generator=generator).bfloat16().npu()
    partials = torch.zeros(8, 513, 6144, dtype=residual.dtype, device=residual.device)
    actual, updated = tp_add_rms_norm(partials.flatten(0, 1), residual, gamma, 1e-5)
    torch.testing.assert_close(updated, residual, atol=0, rtol=0)
    for start in range(0, 512, 16):
        batch = slice(start, start + 16)
        expected, _ = tp_add_rms_norm(partials[:, batch].flatten(0, 1), residual[batch], gamma, 1e-5)
        torch.testing.assert_close(actual[batch], expected, atol=0, rtol=0)
    tail = torch.nn.functional.rms_norm(residual[-1].float(), (6144,), gamma.float(), 1e-5)
    torch.testing.assert_close(actual[-1], tail.bfloat16())


@pytest.mark.parametrize("rank", [0, 1])
def test_cp_segments_follow_packed_queries_and_absolute_prefixes(rank: int) -> None:
    from xllm.python.model_executor.cp_utils import build_cp_context

    ctx = build_cp_context([7, 1, 5], [10, 1, 13], 2, rank, torch.device("cpu"))
    metadata = SimpleNamespace(
        block_table=torch.arange(12).reshape(3, 4),
        kv_seq_lens_host_values=[10, 1, 13],
        q_cu_seq_lens_host_values=[0, 7, 8, 13],
    )
    full = loop._request_rows(metadata, 4, 4, torch.device("cpu"))
    segments = loop._pcp_request_rows(full, ctx)
    local = [i for segment in segments for i in range(segment.start, segment.stop)]
    assert local == ctx.query_index.tolist()
    assert [len(segment.slots) for segment in segments] == ctx.segment_kv_seq_lens
    global_rows = ctx.shard_index[local]
    expected = torch.cat([row.causal_ends for row in full])[global_rows]
    torch.testing.assert_close(torch.cat([segment.causal_ends for segment in segments]), expected)
    for segment in segments:
        torch.testing.assert_close(segment.window_indices[:, -1] + 1, segment.causal_ends.long())


def test_cp_global_expert_ownership() -> None:
    owned = []
    for rank in range(16):
        cfg = dict(
            n_routed_experts=256,
            ep_rank=rank,
            ep_size=16,
            ep_comm_name="",
            num_experts_per_tok=8,
            routed_scaling_factor=2,
        )
        moe = loop.Glm54MoE(cfg, torch.device("cpu"), rank % 8, 8)
        assert moe.primary == (rank < 8)
        assert moe.owner_count == 8
        owned.extend(range(moe.start, moe.start + moe.local))
    assert owned == list(range(256))


@pytest.mark.parametrize("override", [dict(ep_rank=0), dict(ep_size=8), dict(kv_split_size=2), dict(dp_size=2)])
def test_cp_rejects_invalid_topology_before_loading(override: dict) -> None:
    axes = dict(
        tp_size=8,
        tp_rank=0,
        ep_size=16,
        ep_rank=8,
        dp_size=1,
        cp_size=2,
        cp_rank=1,
        kv_split_size=1,
        layerwise_split_size=1,
    )
    with pytest.raises(ValueError, match="requires"):
        loop._loop_config({}, axes | override, torch.device("npu"))


def test_graph_rows_use_device_lengths_for_window_and_padding() -> None:
    metadata = SimpleNamespace(
        block_table=torch.tensor([[2, 3], [0, 0]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([5, 0], dtype=torch.int32),
        kv_seq_lens_host_values=[8, 8],
    )
    rows = loop._graph_rows(metadata, 4, 3)
    assert rows.query_ends.tolist() == [1, 2]
    assert rows.lengths.tolist() == [5, 1]
    assert rows.window.tolist() == [[[2, 3, 4]], [[0, -1, -1]]]
    metadata.kv_seq_lens.copy_(torch.tensor([2, 7]))
    metadata.block_table[1] = torch.tensor([4, 5])
    refreshed = loop._graph_rows(metadata, 4, 3)
    assert refreshed.window.tolist() == [[[0, 1, -1]], [[4, 5, 6]]]
    assert refreshed.table[1].tolist() == [4, 5]


def test_graph_indexer_selects_only_long_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    metadata = SimpleNamespace(
        block_table=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([1, 4], dtype=torch.int32),
    )
    rows = loop._graph_rows(metadata, 2, 2)
    indexer = loop.Glm54Indexer(
        dict(index_n_heads=1, index_head_dim=2, index_topk=2, hidden_size=2), torch.device("cpu"), 2
    )
    indexer.key = indexer.query = torch.nn.Identity()

    def select(q, cache, weights, ends, lengths, table, *args):
        assert ends.tolist() == [1, 2]
        assert lengths.tolist() == [1, 4]
        assert table is metadata.block_table
        return torch.tensor([[[1, 0]], [[3, 1]]], dtype=torch.int32)

    monkeypatch.setattr(loop, "lightning_indexer", select)
    x = torch.ones(2, 2)
    cos = torch.ones(2, 1, 1)
    cache = torch.zeros(5, 2, 1, 2)
    selected = indexer(x, x, cos, cos * 0, cache, torch.tensor([2, 9]), rows, None)
    assert selected[0].tolist() == [[0, 1], [3, 1]]
    monkeypatch.setattr(loop, "lightning_indexer", lambda *args: pytest.fail("unexpected index recomputation"))
    reused = torch.tensor([[3, 2], [2, 0]], dtype=torch.int32)
    result = indexer(x, x, cos, cos * 0, cache, torch.tensor([2, 9]), rows, None, reused)
    assert result[0].tolist() == [[0, 1], [2, 0]]


def test_graph_bank_merge_uses_lse_and_masks_empty_windows() -> None:
    prefix = torch.tensor([2.0, 4.0, float("nan")])
    window = torch.tensor([6.0, float("nan"), float("nan")])
    prefix_lse = torch.tensor([1.0, 1.0, 0.0]).log()
    window_lse = torch.tensor([3.0, 0.0, 0.0]).log()
    merged = loop._merge_banks(prefix, prefix_lse, window, window_lse)
    torch.testing.assert_close(merged, torch.tensor([5.0, 4.0, 0.0]))


def test_graph_paged_banks_pass_live_device_lengths_and_merge(monkeypatch: pytest.MonkeyPatch) -> None:
    metadata = SimpleNamespace(
        block_table=torch.tensor([[2, 1]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([3], dtype=torch.int32),
    )
    rows = loop._graph_rows(metadata, 2, 2)
    calls = []

    def attend(q, key, selection, table, ends, lengths, rope, key_rope, scale):
        assert key.shape == key_rope.shape == (3, 2, 1, 1)
        assert table is rows.table and ends is rows.query_ends and lengths is rows.lengths
        calls.append(selection.tolist())
        scores = torch.ones(1, 1, 1)
        return key[0, 0].unsqueeze(0), scores, scores * len(calls)

    monkeypatch.setattr(torch.ops.xllm_kernel, "paged_sparse_flash_attention_v2", attend, raising=False)
    keys = torch.ones(6, 1)
    query = torch.ones(1, 1, 2)
    indices = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    out = loop._decode_paged_banks(query, (keys * 4, keys), (keys, keys), rows, indices, True, 1, 1.0)
    assert calls == [[[[0, 1, 2, -1]]], [[[1, 2]]]]
    torch.testing.assert_close(out, torch.full((1, 1, 1), 3.0))


@pytest.mark.parametrize("width", [1, 2, 4])
def test_loop_verify_lanes_have_per_token_causal_lengths(width: int) -> None:
    metadata = SimpleNamespace(
        block_table=torch.tensor([[2, 3], [4, 5]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([7, 5], dtype=torch.int32),
    )
    rows = loop._graph_rows(metadata, 4, 2, width)
    assert rows.lengths.tolist() == [n for end in (7, 5) for n in range(end - width + 1, end + 1)]
    assert rows.table.tolist() == [[2, 3]] * width + [[4, 5]] * width
    assert rows.query_ends.tolist() == list(range(1, width * 2 + 1))
    assert rows.window[:, 0, -1].tolist() == (rows.lengths - 1).tolist()


def test_mtp_seed_extends_short_rows_without_changing_long_selections() -> None:
    short = torch.arange(2046, dtype=torch.int32).expand(2, -1)
    result = draft._complete_topk_seed(short, 2048)
    torch.testing.assert_close(result, torch.arange(2048, dtype=torch.int32).expand(2, -1))
    assert draft._complete_topk_seed(result, 2048) is result
    assert get_model_class("glm_loop_mtp") is draft.Glm54MtpForCausalLM


def test_glm54_registry_aliases_share_implementations() -> None:
    from xllm.python.models import glm_loop

    assert glm_loop.GlmLoopForCausalLM is loop.Glm54ForCausalLM
    assert glm_loop.GlmLoopMtpForCausalLM is draft.Glm54MtpForCausalLM
    for key in ("glm_loop", "glm_loop_text", "GlmLoopForCausalLM", "glm5_4", "Glm54ForCausalLM"):
        assert get_model_class(key) is loop.Glm54ForCausalLM
    for key in ("glm_loop_mtp", "GlmLoopMtpForCausalLM", "glm5_4_mtp", "Glm54MtpForCausalLM"):
        assert get_model_class(key) is draft.Glm54MtpForCausalLM

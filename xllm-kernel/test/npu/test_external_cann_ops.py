# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Exercise external CANN transformer operators through the kernel package."""

import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from xllm_kernel.ops.attention.dsa import indexer
from xllm_kernel.ops.moe import mega

_FAMILIES = (indexer, mega)


def test_bindings_use_external_cann_package() -> None:
    import cann_ops_transformer

    for family in _FAMILIES:
        for operation, (_, name, _) in zip(family.CANN_OPERATIONS, family.CANN_BINDINGS, strict=True):
            assert operation.get_prepared().spec.solution == "ops_transformer"
            assert operation.get_prepared().function is getattr(cann_ops_transformer, name)
    assert "xllm_export" not in sys.modules
    assert "xllm_kernel._transformer" not in sys.modules


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_key_pool_uniform_gates_and_cache_update(dtype: torch.dtype) -> None:
    torch.manual_seed(11)
    hidden = torch.randn((1, 9, 4096), dtype=dtype)
    projection = torch.zeros((128, 4096), dtype=dtype)
    projection[:, :128] = torch.eye(128, dtype=dtype)
    state = torch.zeros((4, 4, 256), dtype=torch.float32, device="npu")
    output = indexer.key_pool(
        hidden.npu(),
        projection.npu(),
        torch.zeros_like(projection).npu(),
        torch.zeros((4, 128), dtype=torch.float32, device="npu"),
        state,
        torch.tensor([[1, 2, 3]], dtype=torch.int32, device="npu"),
        torch.tensor([0], dtype=torch.int32, device="npu"),
        cmp_ratio=4,
    )
    expected = hidden[:, :8, :128].float().reshape(1, 2, 4, 128).mean(dim=2)
    torch.testing.assert_close(output[:, :2].cpu().float(), expected, atol=0.01, rtol=0.01)
    torch.testing.assert_close(state[3, 0, :128].cpu(), hidden[0, 8, :128].float())
    assert torch.count_nonzero(state[:3]).item() == 0
    assert torch.count_nonzero(state[:, :, 128:]).item() == 0
    assert torch.count_nonzero(state[0]).item() == 0


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("device_lengths", [False, True])
def test_pool_key_indexer_selects_pools_and_preserves_tail(compact: bool, device_lengths: bool) -> None:
    query = torch.ones((1, 1, 8, 128), dtype=torch.float16, device="npu")
    key = torch.arange(1, 5, dtype=torch.float16).view(1, 4, 1, 1).expand(1, 4, 1, 128).contiguous().npu()
    lengths_device = "npu" if device_lengths else "cpu"
    indices, values = indexer.pool_key_indexer(
        query,
        key,
        torch.ones((1, 1, 8), dtype=torch.float16, device="npu"),
        torch.tensor([2], dtype=torch.int64, device=lengths_device),
        topk=8,
        pool_size=4,
        return_value=True,
        sparse_indices_mode=int(compact),
    )
    valid = sorted(indices.cpu().flatten()[indices.cpu().flatten() >= 0].tolist())
    assert valid == list(range(8, 18))
    assert values.shape == (1, 1, 2)
    torch.testing.assert_close(
        values.cpu().flatten().sort().values, torch.tensor([3072.0, 4096.0]) / 128**0.5, atol=0.001, rtol=1e-5
    )


@torch.inference_mode()
def test_pool_key_indexer_aclgraph_replays_device_tail_lengths() -> None:
    query = torch.ones((1, 1, 8, 128), dtype=torch.float16, device="npu")
    key = torch.arange(1, 5, dtype=torch.float16).view(1, 4, 1, 1).expand(1, 4, 1, 128).contiguous().npu()
    weights = torch.ones((1, 1, 8), dtype=torch.float16, device="npu")
    tail = torch.tensor([1], dtype=torch.int64, device="npu")

    def select() -> tuple[torch.Tensor, torch.Tensor]:
        return indexer.pool_key_indexer(query, key, weights, tail, topk=8, pool_size=4)

    select()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        indices, _ = select()
    for length in (1, 2, 0):
        tail.fill_(length)
        graph.replay()
        selected = indices.cpu().flatten()
        assert sorted(selected[selected >= 0].tolist()) == list(range(8, 16 + length))

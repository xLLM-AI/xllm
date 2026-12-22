# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Exercise external CANN transformer operators through the kernel package."""

import sys

import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")

from xllm_kernel.ops.attention import mla
from xllm_kernel.ops.attention.dsa import indexer
from xllm_kernel.ops.moe import mega

_FAMILIES = (indexer, mla, mega)


def test_bindings_use_external_cann_package() -> None:
    import cann_ops_transformer

    for family in _FAMILIES:
        for operation, (_, name, _) in zip(family.CANN_OPERATIONS, family.CANN_BINDINGS, strict=True):
            assert operation.get_prepared().spec.solution == "ops_transformer"
            assert operation.get_prepared().function is getattr(cann_ops_transformer, name)
    assert "xllm_export" not in sys.modules
    assert "xllm_kernel._transformer" not in sys.modules


def test_sparse_flash_mla_metadata_and_dense_attention() -> None:
    torch.manual_seed(22)
    query = torch.randn((1, 1, 16, 512), dtype=torch.float16)
    key = torch.randn((1, 32, 1, 512), dtype=torch.float16)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    seqused_ori_kv = torch.tensor([32], dtype=torch.int32, device="npu")
    metadata = mla.sparse_flash_mla_metadata(
        16,
        1,
        512,
        batch_size=1,
        max_seqlen_q=1,
        max_seqlen_ori_kv=32,
        max_seqlen_cmp_kv=0,
        cu_seqlens_q=cu_seqlens_q,
        seqused_ori_kv=seqused_ori_kv,
        ori_topk=0,
        cmp_topk=0,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=False,
    )
    output, _ = mla.sparse_flash_mla(
        query.squeeze(0).npu(),
        ori_kv=key.npu(),
        ori_block_table=torch.tensor([[0]], dtype=torch.int32, device="npu"),
        cu_seqlens_q=cu_seqlens_q,
        seqused_ori_kv=seqused_ori_kv,
        sinks=torch.full((16,), -10000.0, dtype=torch.float32, device="npu"),
        metadata=metadata,
        softmax_scale=512**-0.5,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.permute(0, 2, 1, 3).float(),
        key.permute(0, 2, 1, 3).float(),
        key.permute(0, 2, 1, 3).float(),
    ).permute(0, 2, 1, 3)
    torch.testing.assert_close(output.cpu().float(), expected.squeeze(0), atol=0.003, rtol=0.02)


def test_mla_prolog_projects_and_updates_only_selected_cache_slot(request: pytest.FixtureRequest) -> None:
    # The TorchNPU config property only implements a setter.
    internal_format = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    request.addfinalizer(lambda: setattr(torch_npu.npu.config, "allow_internal_format", internal_format))
    torch_npu.npu.config.allow_internal_format = True

    def _nz_zeros(shape: tuple[int, int]) -> torch.Tensor:
        return torch_npu.npu_format_cast(torch.zeros(shape, dtype=torch.bfloat16, device="npu"), 29)

    kv_cache = torch.ones((1, 16, 1, 512), dtype=torch.bfloat16, device="npu")
    kr_cache = torch.ones((1, 16, 1, 64), dtype=torch.bfloat16, device="npu")
    output = mla.mla_prolog_v3(
        torch.ones((1, 1, 7168), dtype=torch.bfloat16, device="npu"),
        _nz_zeros((7168, 1536)),
        _nz_zeros((1536, 192)),
        torch.zeros((1, 128, 512), dtype=torch.bfloat16, device="npu"),
        _nz_zeros((7168, 576)),
        torch.ones(1536, dtype=torch.bfloat16, device="npu"),
        torch.ones(512, dtype=torch.bfloat16, device="npu"),
        kv_cache,
        kr_cache,
        rope_sin=torch.zeros((1, 1, 64), dtype=torch.bfloat16, device="npu"),
        rope_cos=torch.ones((1, 1, 64), dtype=torch.bfloat16, device="npu"),
        cache_index=torch.tensor([[1]], dtype=torch.int64, device="npu"),
    )
    assert output[0].shape == (1, 1, 1, 512)
    assert torch.count_nonzero(output[0]).item() == 0
    assert torch.count_nonzero(output[1]).item() == 0
    for cache in (kv_cache.cpu(), kr_cache.cpu()):
        assert torch.count_nonzero(cache[:, 1]).item() == 0
        torch.testing.assert_close(cache[:, 0], torch.ones_like(cache[:, 0]))
        torch.testing.assert_close(cache[:, 2:], torch.ones_like(cache[:, 2:]))

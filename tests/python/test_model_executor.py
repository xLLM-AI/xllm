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

"""Unit tests for xllm.python.model_executor.executor.

Tests backend dispatch, ModelExecutor construction validation, and execution
routing with test-specific mocks after real runtime initialization.
"""

from __future__ import annotations

import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, create_autospec, patch

import pytest
import torch
import torch.nn as nn

from tests.python.model_config_test_utils import split_parallel_config
from xllm.python.attention.backend import (  # noqa: E402
    AttentionBackend,
    AttentionMetadata,
    LayerCache,
    normalize_layer_caches,
)
from xllm.python.attention.csa_attention import DsaAttentionBackend  # noqa: E402
from xllm.python.layers.attention import Attention  # noqa: E402
from xllm.python.model_executor.executor import (  # noqa: E402
    ModelExecutor,
    _create_attention_backend,
)
from xllm.python.model_executor.forward_context import (  # noqa: E402
    ForwardContext,
    forward_context,
    get_forward_context,
    record_layer_event,
)
from xllm.python.model_executor.runners.acl_graph import AclGraphEntry
from xllm.python.model_executor.runners.decode_acl_graph import (  # noqa: E402
    DecodeAclGraphPreparation,
    DecodeAclGraphRunner,
)
from xllm.python.model_executor.runners.decode_cuda_graph import DecodeCudaGraphRunner  # noqa: E402
from xllm.python.model_executor.runners.eager import EagerRunner  # noqa: E402
from xllm.python.models.minimax_m3 import MiniMaxM3Attention, MiniMaxM3Config
from xllm.python.platform import PlatformEnum  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class StubAttentionBackend(AttentionBackend):
    """Minimal backend that records calls for assertion."""

    def __init__(self, **kwargs: object) -> None:
        self.init_kwargs = kwargs
        self._kv_caches: list[LayerCache] = []
        self._prepared = False

    def bind_kv_caches(self, kv_caches: list[LayerCache]) -> None:
        self._kv_caches = kv_caches

    def prepare(self, metadata: AttentionMetadata, *, graph_mode: bool = False) -> None:
        self._prepared = True

    def execute(self, q, k, v, layer) -> torch.Tensor:
        return q

    @property
    def page_size(self) -> int:
        return 1


class _PagedStubAttentionBackend(StubAttentionBackend):
    @property
    def page_size(self) -> int:
        return 4


class _MlaStubAttentionBackend(StubAttentionBackend):
    @property
    def is_mla(self) -> bool:
        return True


def test_minimax_m3_dense_attention_dispatches_to_its_layer_cache() -> None:
    class _LayerCacheBackend(StubAttentionBackend):
        def execute(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer: Attention) -> torch.Tensor:
            key = self._kv_caches[layer.layer_id].key
            assert key is not None
            return key

    device = torch.device("cpu")
    cfg = cast("MiniMaxM3Config", SimpleNamespace(hidden_size=16, rms_norm_eps=1e-6))
    attention = MiniMaxM3Attention(cfg, tp_size=1, layer_id=1, device=device, sparse_attention=None)
    caches = [LayerCache(key=torch.tensor([0.0]), value=None), LayerCache(key=torch.tensor([1.0]), value=None)]
    backend = _LayerCacheBackend()
    backend.bind_kv_caches(caches)
    query = torch.empty((1, attention.q_size))
    key_value = torch.empty((1, attention.kv_size))

    with forward_context(ForwardContext(backend, device, MagicMock(), caches)):
        result = attention.attn(query, key_value, key_value)

    assert result is caches[1].key


def _make_attention_layer(
    num_heads=8,
    num_kv_heads=2,
    head_dim=64,
    scale=0.125,
    layer_id=0,
) -> Attention:
    return Attention(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=scale,
        sliding_window=0,
        layer_id=layer_id,
    )


class _FakeModel(nn.Module):
    """Model with configurable number of uniform Attention layers."""

    def __init__(self, num_layers: int = 2, device: str = "cpu", **attn_kwargs):
        super().__init__()
        self.model = nn.Linear(1, 1)  # execution_model placeholder
        self.layers = nn.ModuleList([_make_attention_layer(layer_id=i, **attn_kwargs) for i in range(num_layers)])
        self._param = nn.Parameter(torch.zeros(1, device=device))

    def forward(self, input_ids, positions):
        return input_ids


class _FailingLayerSynchronizer:
    def record_event(self, layer_id: int) -> bool:
        return False


def test_record_layer_event_propagates_record_failure() -> None:
    context = ForwardContext(
        attention_backend=StubAttentionBackend(),
        device=torch.device("cpu"),
        metadata=MagicMock(),
        layer_caches=[],
        layer_synchronizer=_FailingLayerSynchronizer(),
    )

    with (
        forward_context(context),
        pytest.raises(RuntimeError, match="failed to record layer completion event for layer 3"),
    ):
        record_layer_event(3)


# ---------------------------------------------------------------------------
# Tests: _create_attention_backend dispatch
# ---------------------------------------------------------------------------


class TestCreateAttentionBackend:
    """Test platform dispatch without executing device-specific backends."""

    @pytest.mark.parametrize(
        ("model_type", "n_layers", "history_ratios"),
        [
            ("deepseek_v4", 2, [128]),
            ("deepseek_v4_mtp", 1, [4, 128]),
            ("deepseek_v4_mtp", 1, [128]),
        ],
    )
    @patch(
        "xllm.python.model_executor.executor.current_platform.is_npu",
        return_value=True,
    )
    def test_deepseek_v4_creates_dsa_backend(
        self, _mock_is_npu: MagicMock, model_type: str, n_layers: int, history_ratios: list[int]
    ) -> None:
        attn = _make_attention_layer(head_dim=512)
        device = torch.device("cpu")
        module = types.ModuleType("xllm.python.attention.dsa_attention")
        module.DsaAttentionBackend = StubAttentionBackend
        config = {
            "model_type": model_type,
            "compress_ratios": [128, 128, 4],
            "num_hidden_layers": n_layers,
            "cache_history_ratios": history_ratios,
            "block_size": 128,
            "sliding_window": 128,
            "index_topk": 512,
            "index_n_heads": 64,
            "index_head_dim": 128,
            "qk_rope_head_dim": 64,
        }
        with patch.dict(sys.modules, {module.__name__: module}):
            backend = _create_attention_backend(attn, device, torch.bfloat16, *split_parallel_config(config))

        assert isinstance(backend, StubAttentionBackend)
        assert backend.init_kwargs["device"] is device
        assert backend.init_kwargs["n_layers"] == n_layers
        assert backend.init_kwargs["compress_ratios"] == [128] * n_layers
        assert backend.init_kwargs["history_ratios"] == history_ratios
        assert backend.init_kwargs["block_size"] == 128

    @patch(
        "xllm.python.model_executor.executor.current_platform.is_npu",
        return_value=True,
    )
    @patch(
        "xllm.python.attention.npu_paged_attention.NpuPagedAttentionBackend",
        StubAttentionBackend,
    )
    def test_npu_platform_creates_npu_backend(self, _mock_is_npu: MagicMock) -> None:
        attn = _make_attention_layer(num_kv_heads=1, head_dim=256)
        device = torch.device("cpu")
        module = types.ModuleType("xllm.python.attention.npu_paged_attention")
        module.NpuPagedAttentionBackend = StubAttentionBackend
        with (
            patch("xllm.python.model_executor.executor.distributed.dcp_group", return_value=None),
            patch.dict(sys.modules, {module.__name__: module}),
        ):
            backend = _create_attention_backend(
                attn,
                device,
                torch.float16,
                *split_parallel_config({"enable_mla": False}),
            )
        assert isinstance(backend, StubAttentionBackend)
        assert backend.init_kwargs["device"] is device
        assert backend.init_kwargs["num_heads"] == 8
        assert backend.init_kwargs["num_kv_heads"] == 1
        assert backend.init_kwargs["head_dim"] == 256
        assert backend.init_kwargs["is_mla"] is False

    @patch(
        "xllm.python.model_executor.executor.current_platform.is_npu",
        return_value=True,
    )
    @pytest.mark.parametrize("model_type", ["glm_moe_dsa", "glm_moe_dsa_mtp", "qwen3"])
    def test_prefill_cp_selects_model_backend(self, _mock_is_npu: MagicMock, model_type: str) -> None:
        attn = _make_attention_layer(num_kv_heads=1, head_dim=256)
        device = torch.device("cpu")
        dcp_group = MagicMock()
        dcp_group.size.return_value = 2
        npu_module = types.ModuleType("xllm.python.attention.npu_paged_attention")
        npu_module.NpuPagedAttentionBackend = StubAttentionBackend
        sfa_module = types.ModuleType("xllm.python.attention.sfa_dcp_backend")
        sfa_module.SfaDcpAttentionBackend = MagicMock()
        sfa_module.dcp_layer_options = MagicMock(return_value=512)

        with (
            patch(
                "xllm.python.model_executor.executor.distributed.dcp_group",
                return_value=dcp_group,
            ),
            patch.dict(sys.modules, {sfa_module.__name__: sfa_module, npu_module.__name__: npu_module}),
        ):
            backend = _create_attention_backend(
                attn,
                device,
                torch.float16,
                *split_parallel_config({"cp_size": 4, "enable_mla": True, "model_type": model_type}),
            )

        if model_type == "qwen3":
            assert isinstance(backend, StubAttentionBackend)
            assert backend.init_kwargs["device"] is device
            sfa_module.SfaDcpAttentionBackend.assert_not_called()
        else:
            assert backend is sfa_module.SfaDcpAttentionBackend.return_value
            sfa_module.SfaDcpAttentionBackend.assert_called_once()
            assert sfa_module.SfaDcpAttentionBackend.call_args.kwargs["device"] is device

    @patch(
        "xllm.python.model_executor.executor.current_platform.is_npu",
        return_value=True,
    )
    def test_qwen35_uses_dense_dcp_backend(self, _mock_is_npu: MagicMock) -> None:
        attn = _make_attention_layer(num_kv_heads=1, head_dim=128)
        dcp_group = MagicMock()
        dcp_group.size.return_value = 2
        dense_module = types.ModuleType("xllm.python.attention.dense_dcp_backend")
        dense_module.DenseDcpAttentionBackend = StubAttentionBackend

        with (
            patch(
                "xllm.python.model_executor.executor.distributed.dcp_group",
                return_value=dcp_group,
            ),
            patch.dict(sys.modules, {dense_module.__name__: dense_module}),
        ):
            backend = _create_attention_backend(
                attn,
                torch.device("cpu"),
                torch.bfloat16,
                *split_parallel_config(
                    {
                        "model_type": "qwen3_5_moe_text",
                        "cp_size": 1,
                        "enable_mla": False,
                        "tp_size": 8,
                        "n_kv_heads": 2,
                    }
                ),
            )

        assert isinstance(backend, StubAttentionBackend)
        assert backend.init_kwargs["dcp_group"] is dcp_group
        assert backend.init_kwargs["num_heads"] == 8
        assert backend.init_kwargs["num_kv_heads"] == 1
        assert backend.init_kwargs["head_dim"] == 128

    @patch(
        "xllm.python.model_executor.executor.current_platform.is_npu",
        return_value=True,
    )
    def test_qwen35_rejects_dcp_outside_kv_replica_group(self, _mock_is_npu: MagicMock) -> None:
        attn = _make_attention_layer(num_kv_heads=1, head_dim=128)
        dcp_group = MagicMock()
        dcp_group.size.return_value = 4

        with (
            patch(
                "xllm.python.model_executor.executor.distributed.dcp_group",
                return_value=dcp_group,
            ),
            pytest.raises(ValueError, match="replicated KV-head group"),
        ):
            _create_attention_backend(
                attn,
                torch.device("cpu"),
                torch.bfloat16,
                *split_parallel_config(
                    {
                        "model_type": "qwen3_5_moe_text",
                        "cp_size": 1,
                        "enable_mla": False,
                        "tp_size": 8,
                        "n_kv_heads": 4,
                    }
                ),
            )

    @patch(
        "xllm.python.model_executor.executor.current_platform.is_npu",
        return_value=True,
    )
    def test_qwen35_dcp_rejects_disaggregated_pd(self, _mock_is_npu: MagicMock) -> None:
        attn = _make_attention_layer(num_kv_heads=1, head_dim=128)
        dcp_group = MagicMock()
        dcp_group.size.return_value = 2

        with (
            patch(
                "xllm.python.model_executor.executor.distributed.dcp_group",
                return_value=dcp_group,
            ),
            pytest.raises(NotImplementedError, match="disaggregated P/D"),
        ):
            _create_attention_backend(
                attn,
                torch.device("cpu"),
                torch.bfloat16,
                *split_parallel_config(
                    {
                        "model_type": "qwen3_5_moe_text",
                        "cp_size": 1,
                        "tp_size": 8,
                        "n_kv_heads": 2,
                        "enable_disagg_pd": True,
                    }
                ),
            )

    @patch(
        "xllm.python.model_executor.executor.current_platform.is_npu",
        return_value=True,
    )
    def test_decode_cp1_uses_sfa_dcp_backend(self, _mock_is_npu: MagicMock) -> None:
        attn = _make_attention_layer(num_kv_heads=1, head_dim=256)
        device = torch.device("cpu")
        dcp_group = MagicMock()
        dcp_group.size.return_value = 2
        sfa_module = types.ModuleType("xllm.python.attention.sfa_dcp_backend")
        sfa_module.SfaDcpAttentionBackend = StubAttentionBackend
        sfa_module.dcp_layer_options = MagicMock(return_value=512)

        with (
            patch(
                "xllm.python.model_executor.executor.distributed.dcp_group",
                return_value=dcp_group,
            ),
            patch.dict(sys.modules, {sfa_module.__name__: sfa_module}),
        ):
            backend = _create_attention_backend(
                attn,
                device,
                torch.float16,
                *split_parallel_config({"enable_mla": True, "max_seqs_per_batch": 3}),
            )

        assert isinstance(backend, StubAttentionBackend)
        assert backend.init_kwargs["device"] is device
        assert backend.init_kwargs["dcp_group"] is dcp_group
        assert backend.init_kwargs["index_topk"] == 512
        assert backend.init_kwargs["max_num_reqs"] == 3

    @patch(
        "xllm.python.model_executor.executor.current_platform.is_npu",
        return_value=False,
    )
    @patch(
        "xllm.python.model_executor.executor.current_platform.is_cuda",
        return_value=True,
    )
    def test_cuda_device_creates_flashinfer_backend(self, _mock_is_cuda, _mock_is_npu):
        attn = _make_attention_layer()
        module = types.ModuleType("xllm.python.attention.flashinfer")
        module.FlashInferBackend = StubAttentionBackend
        with patch.dict(sys.modules, {module.__name__: module}):
            backend = _create_attention_backend(attn, torch.device("cuda"), torch.float16, {}, {})
        assert isinstance(backend, StubAttentionBackend)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_flashinfer_rejects_mismatched_cache_heads() -> None:
    pytest.importorskip("flashinfer")
    from xllm.python.attention.flashinfer import FlashInferBackend

    device = torch.device("cuda")
    backend = FlashInferBackend(4, 4, 128, 128**-0.5, sliding_window=16, device=device, dtype=torch.bfloat16)
    cache = torch.empty(2, 16, 4, 128, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="KV cache head shape"):
        backend.bind_kv_caches([LayerCache(cache[:, :, :2], cache)])
    with pytest.raises(ValueError, match="KV cache head shape"):
        backend.bind_kv_caches([LayerCache(cache, cache[..., :64])])


@pytest.mark.parametrize("window", [16, 2048])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_window_boundary_excludes_an_attention_sink(window: int) -> None:
    """A dominant first key makes an off-by-one window observable exactly."""
    pytest.importorskip("flashinfer")
    from xllm.python.attention.flashinfer import FlashInferBackend

    device = torch.device("cuda", torch.cuda.current_device())
    max_length = window + 4
    block_size = 16
    num_blocks = (max_length + block_size - 1) // block_size
    head_dim = 128
    shape = (num_blocks, block_size, 4, head_dim)
    cache = LayerCache(
        torch.zeros(shape, device=device, dtype=torch.bfloat16),
        torch.zeros(shape, device=device, dtype=torch.bfloat16),
    )
    backend = FlashInferBackend(
        4, 4, head_dim, head_dim**-0.5, sliding_window=window, device=device, dtype=torch.bfloat16
    )
    backend.bind_kv_caches([cache])
    layer = SimpleNamespace(layer_id=0, num_heads=4, num_kv_heads=4, head_dim=head_dim)

    def _integer(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, device=device, dtype=torch.int32)

    total = window - 1
    q = torch.zeros(total, 4, head_dim, device=device, dtype=torch.bfloat16)
    q[..., 0] = 1
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    k[0, :, 0] = 1000
    v[0] = 1
    metadata = SimpleNamespace(
        is_prefill=True,
        is_chunked_prefill=False,
        slot_mapping=_integer(list(range(total))),
        q_cu_seq_lens=_integer([0, total]),
        kv_cu_seq_lens=_integer([0, total]),
    )
    backend.prepare(metadata)
    backend.execute(q.flatten(1), k.flatten(1), v.flatten(1), layer)
    for query_length in (1, 1, 2, 1):
        previous, total = total, total + query_length
        pages = (total + block_size - 1) // block_size
        metadata = SimpleNamespace(
            is_prefill=False,
            is_chunked_prefill=query_length > 1,
            slot_mapping=_integer(list(range(previous, total))),
            q_cu_seq_lens=_integer([0, query_length]),
            q_cu_seq_lens_host_values=[0, query_length],
            paged_kv_indptr=_integer([0, pages]),
            paged_kv_indices=_integer(list(range(pages))),
            paged_kv_last_page_len=_integer([(total - 1) % block_size + 1]),
        )
        q = torch.zeros(query_length, 4, head_dim, device=device, dtype=torch.bfloat16)
        q[..., 0] = 1
        backend.prepare(metadata)
        actual = backend.execute(q.flatten(1), torch.zeros_like(q).flatten(1), torch.zeros_like(q).flatten(1), layer)
        expected = actual.new_tensor([float(position < window) for position in range(previous, total)])
        torch.testing.assert_close(actual, expected[:, None].expand_as(actual), rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Tests: ModelExecutor construction
# ---------------------------------------------------------------------------


class TestModelExecutorConstruction:
    @patch(
        "xllm.python.model_executor.executor._create_attention_backend",
        return_value=StubAttentionBackend(),
    )
    def test_glm_next_mixed_layers_build_backend_from_dsa(self, mock_backend: MagicMock) -> None:
        class _DsaAttention(Attention):
            is_glm_next_mla = True

        class _FakeGlmNext(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Linear(1, 1)
                self.kda = _make_attention_layer(num_heads=16, num_kv_heads=16, head_dim=64, scale=0.125, layer_id=0)
                self.dsa = _DsaAttention(
                    num_heads=8,
                    num_kv_heads=1,
                    head_dim=512,
                    scale=0.044,
                    sliding_window=0,
                    layer_id=3,
                )
                self._param = nn.Parameter(torch.zeros(1))

        ModelExecutor(_FakeGlmNext(), {"max_seqs_per_batch": 4}, {})
        first_attention = mock_backend.call_args.args[0]
        assert first_attention.num_heads == 8
        assert first_attention.num_kv_heads == 1
        assert first_attention.head_dim == 512

    @patch("xllm.python.model_executor.executor.current_platform.enum", return_value=PlatformEnum.CUDA)
    @patch("xllm.python.model_executor.executor.DecodeCudaGraphRunner")
    @patch("xllm.python.model_executor.executor._create_attention_backend")
    def test_data_parallel_cuda_graph_is_supported(
        self, mock_create: MagicMock, mock_graph_runner: MagicMock, _mock_platform: MagicMock
    ) -> None:
        mock_create.return_value = StubAttentionBackend()
        model = _FakeModel(num_layers=1)

        ModelExecutor(
            model,
            *split_parallel_config(
                {
                    "max_seqs_per_batch": 4,
                    "dp_size": 2,
                    "dp_rank": 1,
                    "max_position_embeddings": 128,
                    "enable_graph": True,
                }
            ),
        )

        mock_graph_runner.assert_called_once_with(
            model.model,
            mock_create.return_value,
            torch.device("cpu"),
            4,
            128,
            2,
            1,
            num_decode_tokens_per_req=1,
        )


class TestDecodeCudaGraphDataParallelKeys:
    @staticmethod
    def _runner(dp_rank: int = 0) -> DecodeCudaGraphRunner:
        return DecodeCudaGraphRunner(nn.Identity(), StubAttentionBackend(), torch.device("cpu"), 16, 128, 2, dp_rank)

    @staticmethod
    def _metadata(token_counts: tuple[int, ...], num_requests: int, query_width: int = 1) -> SimpleNamespace:
        return SimpleNamespace(
            is_prefill=False,
            is_chunked_prefill=False,
            q_cu_seq_lens_host_values=list(range(0, (num_requests + 1) * query_width, query_width)),
            paged_kv_last_page_len=torch.ones(num_requests, dtype=torch.int32),
            dp_execution_token_counts=token_counts,
        )

    def test_graph_uses_global_bucket_and_requires_capture(self) -> None:
        runner = self._runner(dp_rank=1)
        input_ids = torch.zeros(4, dtype=torch.int32)
        metadata = self._metadata((12, 4), num_requests=1, query_width=4)

        assert not runner.can_execute(input_ids, metadata)
        runner._graphs[16, 4] = object()
        assert runner.can_execute(input_ids, metadata)
        metadata.paged_kv_last_page_len = torch.ones(2, dtype=torch.int32)
        assert not runner.can_execute(input_ids, metadata)

    def test_graph_accepts_dummy_request_and_rejects_oversize_bucket(self) -> None:
        runner = self._runner(dp_rank=1)
        input_ids = torch.zeros(1, dtype=torch.int32)
        runner._graphs[8, 8] = object()

        assert runner.can_execute(input_ids, self._metadata((5, 1), num_requests=1))
        assert not runner.can_execute(input_ids, self._metadata((9, 1), num_requests=1))

    @pytest.mark.parametrize("token_counts", ((3,), (3, -1), (3, 2)))
    def test_graph_rejects_invalid_data_parallel_metadata(self, token_counts: tuple[int, ...]) -> None:
        runner = self._runner(dp_rank=1)
        input_ids = torch.zeros(1, dtype=torch.int32)

        with pytest.raises(RuntimeError):
            runner.can_execute(input_ids, self._metadata(token_counts, num_requests=1))


# ---------------------------------------------------------------------------
# Tests: DecodeAclGraphRunner speculative metadata
# ---------------------------------------------------------------------------


class TestDecodeAclGraphSpeculativeMetadata:
    @staticmethod
    def _runner() -> DecodeAclGraphRunner:
        return DecodeAclGraphRunner(
            nn.Identity(),
            _PagedStubAttentionBackend(),
            torch.device("cpu"),
            max_batch=4,
            max_model_len=8,
        )

    @staticmethod
    def _metadata() -> SimpleNamespace:
        return SimpleNamespace(
            slot_mapping=torch.arange(4, dtype=torch.int32),
            paged_kv_indptr=torch.tensor([0, 1, 2, 4, 6], dtype=torch.int32),
            paged_kv_indices=torch.tensor([10, 10, 20, 21, 20, 21], dtype=torch.int32),
            paged_kv_last_page_len=torch.tensor([3, 4, 3, 4], dtype=torch.int32),
            q_cu_seq_lens=torch.tensor([0, 2, 4], dtype=torch.int32),
            kv_cu_seq_lens=torch.tensor([0, 4, 12], dtype=torch.int32),
            kv_seq_lens_host=torch.tensor([4, 8], dtype=torch.int32),
            kv_seq_lens_host_values=[4, 8],
            block_table=torch.tensor([[10, 11], [20, 21]], dtype=torch.int32),
            kv_seq_lens=torch.tensor([4, 8], dtype=torch.int32),
            q_cu_seq_lens_host_values=[0, 2, 4],
            num_requests=2,
            is_prefill=False,
            is_chunked_prefill=False,
        )

    @staticmethod
    def _decode_metadata(
        batch_size: int,
        *,
        dp_execution_token_counts: tuple[int, ...] = (),
    ) -> SimpleNamespace:
        return SimpleNamespace(
            slot_mapping=torch.arange(batch_size, dtype=torch.int32),
            paged_kv_indptr=torch.arange(batch_size + 1, dtype=torch.int32),
            paged_kv_indices=torch.arange(batch_size, dtype=torch.int32),
            paged_kv_last_page_len=torch.ones(batch_size, dtype=torch.int32),
            kv_cu_seq_lens=torch.arange(batch_size + 1, dtype=torch.int32),
            q_cu_seq_lens=torch.arange(batch_size + 1, dtype=torch.int32),
            q_cu_seq_lens_host_values=list(range(batch_size + 1)),
            kv_seq_lens_host_values=[1] * batch_size,
            block_table=torch.arange(batch_size, dtype=torch.int32).view(-1, 1),
            kv_seq_lens=torch.ones(batch_size, dtype=torch.int32),
            dp_execution_token_counts=dp_execution_token_counts,
            is_prefill=False,
            is_chunked_prefill=False,
        )

    def test_warmup_restores_live_state_indices_after_capture(self) -> None:
        runner = self._runner()
        input_ids = torch.zeros(1, dtype=torch.int32)
        conv = torch.arange(4, dtype=torch.float32)
        ssm = torch.arange(4, dtype=torch.float32) + 10
        runner.bind_layer_caches([LayerCache(None, None, conv=conv, ssm=ssm)])
        metadata = self._decode_metadata(1)
        metadata.linear_state_indices = torch.tensor([1], dtype=torch.int32)
        metadata.has_initial_state = torch.tensor([True])
        caller_stream = MagicMock()
        graph_stream = MagicMock()
        runner._stream = graph_stream

        def advance_state(entry: AclGraphEntry) -> None:
            indices = entry.static_metadata.linear_state_indices.long()
            assert not indices.any()
            conv[indices] += 10
            ssm[indices] += 20

        with (
            patch.object(torch, "npu", SimpleNamespace(current_stream=lambda: caller_stream), create=True),
            patch.object(runner, "_capture", side_effect=advance_state),
            patch.object(runner, "_prepare_attention"),
            patch("xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata"),
        ):
            runner.warmup(input_ids, input_ids, metadata)

        assert conv.tolist() == [10, 1, 2, 3]
        assert ssm.tolist() == [20, 11, 12, 13]
        entry = next(iter(runner._graphs.values()))
        assert entry.static_metadata.linear_state_indices.tolist() == [1]
        assert caller_stream.wait_stream.call_count == 2
        caller_stream.wait_stream.assert_called_with(graph_stream)

    @pytest.mark.parametrize("task_updates", [False, True])
    @pytest.mark.parametrize(
        ("num_decode_tokens_per_req", "with_embedding", "with_topk"),
        [(1, False, False), (4, False, False), (1, True, False), (1, False, True)],
        ids=["ordinary", "speculative", "repair", "shared-topk"],
    )
    def test_replay_output_ownership_and_stream_ordering(
        self,
        task_updates: bool,
        num_decode_tokens_per_req: int,
        with_embedding: bool,
        with_topk: bool,
    ) -> None:
        runner = self._runner()
        runner.num_decode_tokens_per_req = num_decode_tokens_per_req
        prepare_replay = MagicMock()
        runner.attention_backend.prepare_graph_replay = prepare_replay
        batch_size = 3
        padded_batch_size = 4
        static_output = torch.arange(12).reshape(padded_batch_size, 3)
        graph = MagicMock()
        entry = SimpleNamespace(
            batch_size=padded_batch_size,
            graph=graph,
            static_output=static_output,
            static_metadata=SimpleNamespace(max_query_len=1),
            eplb=None,
            graph_tasks=[object()] if task_updates else [],
            execution_state=SimpleNamespace(persistent_buffers={}, serial_buffers=runner._serial_buffers),
            layer_shared_cache={},
            replay_logged=False,
        )
        embedding = torch.zeros(batch_size, 3) if with_embedding else None
        topk = torch.zeros(batch_size, 1, 1, dtype=torch.int32) if with_topk else None
        metadata = self._decode_metadata(batch_size)
        tokens = torch.arange(batch_size, dtype=torch.int32)
        preparation = runner.prepare_execution(tokens, metadata, embedding, topk)
        assert preparation is not None
        graph_key = runner._resolve_graph_key(tokens, preparation, embedding, topk)
        runner._graphs[graph_key] = entry

        replay_stream = MagicMock()
        update_stream = MagicMock()
        replay_done_event = MagicMock()
        update_done_event = MagicMock()
        current_stream = MagicMock()
        runner._stream = replay_stream
        fake_npu = SimpleNamespace(
            current_stream=MagicMock(return_value=current_stream),
            stream=MagicMock(return_value=nullcontext()),
            Stream=MagicMock(return_value=update_stream),
            Event=MagicMock(side_effect=[replay_done_event, update_done_event]),
        )
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(runner, "_fill_entry"),
            patch.object(runner, "_update_graph_tasks") as update_graph_tasks,
        ):
            output = runner.execute(tokens, tokens, metadata, embedding, topk, preparation=preparation)

        assert output.shape == (batch_size, 3)
        detached = num_decode_tokens_per_req > 1 or with_embedding or with_topk
        assert (output.data_ptr() != static_output.data_ptr()) == detached
        expected = output.clone()
        static_output.add_(100)
        torch.testing.assert_close(output, expected if detached else expected + 100)
        if task_updates:
            replay_stream.wait_stream.assert_called_once_with(current_stream)
            current_stream.wait_stream.assert_called_once_with(replay_stream)
            update_stream.wait_event.assert_called_once_with(replay_done_event)
            update_graph_tasks.assert_called_once_with(update_stream, entry.graph_tasks)
            update_done_event.record.assert_called_once_with(update_stream)
            replay_done_event.record.assert_called_once_with(replay_stream)
            current_stream.wait_event.assert_called_once_with(update_done_event)
        else:
            replay_stream.wait_stream.assert_not_called()
            current_stream.wait_stream.assert_not_called()
            current_stream.wait_event.assert_not_called()
            update_graph_tasks.assert_not_called()
            fake_npu.Event.assert_not_called()
            assert runner._taskless_replay_stream is current_stream
        graph.replay.assert_called_once_with()
        prepare_replay.assert_called_once_with(entry.static_metadata)

    def test_graph_token_mask_updates_in_place_for_reused_bucket(self) -> None:
        runner = self._runner()
        runner._enable_mega_moe_token_mask = True
        metadata = self._decode_metadata(4)
        entry = runner._allocate_entry(
            torch.arange(4, dtype=torch.int32),
            DecodeAclGraphPreparation(
                metadata, 4, padded_num_requests=4, decode_metadata=runner._decode_metadata(metadata)
            ),
        )
        mask = entry.static_metadata.mega_moe_token_mask
        assert mask is not None
        data_ptr = mask.data_ptr()

        runner._fill_mega_moe_token_mask(entry, (4,))
        assert mask.tolist() == [1, 1, 1, 1]

        runner._fill_mega_moe_token_mask(entry, (3,))
        assert mask.data_ptr() == data_ptr
        assert mask.tolist() == [1, 1, 1, 0]

    def test_non_mega_moe_graph_does_not_allocate_token_mask(self) -> None:
        runner = self._runner()
        metadata = self._decode_metadata(4)
        entry = runner._allocate_entry(
            torch.arange(4, dtype=torch.int32),
            DecodeAclGraphPreparation(
                metadata, 4, padded_num_requests=4, decode_metadata=runner._decode_metadata(metadata)
            ),
        )

        assert entry.static_metadata.mega_moe_token_mask is None

    def test_mega_moe_dp_uses_ceil_divided_local_graph_capacity(self) -> None:
        runner = DecodeAclGraphRunner(
            nn.Identity(),
            _PagedStubAttentionBackend(),
            torch.device("cpu"),
            max_batch=68,
            max_model_len=8,
            dp_size=16,
            enable_mega_moe_token_mask=True,
        )

        assert runner.max_batch == 5

    def test_graph_token_mask_uses_real_data_parallel_counts(self) -> None:
        # Empty DP ranks contribute a worker-materialized dummy row.
        runner = DecodeAclGraphRunner(
            nn.Identity(),
            _PagedStubAttentionBackend(),
            torch.device("cpu"),
            max_batch=8,
            max_model_len=8,
            dp_size=2,
            enable_mega_moe_token_mask=True,
        )
        metadata = self._decode_metadata(3, dp_execution_token_counts=(3, 1))
        entry = runner._allocate_entry(
            torch.arange(3, dtype=torch.int32),
            DecodeAclGraphPreparation(
                metadata, 4, padded_num_requests=4, decode_metadata=runner._decode_metadata(metadata)
            ),
        )

        runner._fill_mega_moe_token_mask(entry, metadata.dp_execution_token_counts)

        mask = entry.static_metadata.mega_moe_token_mask
        assert mask is not None
        assert mask.tolist() == [1, 1, 1, 0, 1, 0, 0, 0]


# ---------------------------------------------------------------------------
# Tests: ModelExecutor.bind_kv_caches
# ---------------------------------------------------------------------------


class TestNormalizeLayerCaches:
    @pytest.mark.parametrize(
        "slot_count,empty",
        [(5, False), (11, False), (11, True)],
        ids=["legacy", "deepseek-v4", "empty-deepseek-v4"],
    )
    def test_normalize_layer_cache_slots(self: TestNormalizeLayerCaches, slot_count: int, empty: bool) -> None:
        tensors = tuple(
            torch.empty(0) if empty and index >= 2 else torch.full((1,), index + 1) for index in range(slot_count)
        )
        cache = normalize_layer_caches([tensors])[0]
        fields = (
            "key",
            "value",
            "index",
            "conv",
            "ssm",
            "swa",
            "compress_kv_state",
            "compress_score_state",
            "compress_index_kv_state",
            "compress_index_score_state",
            "indexer_scale",
        )
        for index, field in enumerate(fields):
            expected = tensors[index] if index < slot_count and not (empty and index >= 2) else None
            assert getattr(cache, field) is expected, field


@patch("xllm.python.model_executor.executor.current_platform.enum", return_value=PlatformEnum.NPU)
@patch("xllm.python.model_executor.executor._create_attention_backend")
def test_runners_share_bound_layer_caches(mock_create: MagicMock, _mock_platform: MagicMock) -> None:
    backend = StubAttentionBackend()
    mock_create.return_value = backend
    executor = ModelExecutor(
        _FakeModel(num_layers=2),
        *split_parallel_config({"max_seqs_per_batch": 4, "enable_graph": True, "max_position_embeddings": 128}),
    )
    caches = [LayerCache(torch.ones(1), torch.full((1,), 2.0)) for _ in range(2)]
    with pytest.raises(ValueError, match="layer count does not match"):
        executor.bind_kv_caches(caches[:1])
    executor.bind_kv_caches(caches)
    runner = executor.decode_graph_runner
    assert isinstance(runner, DecodeAclGraphRunner)
    bound = backend._kv_caches
    assert runner.layer_caches is executor.eager_runner.layer_caches is bound
    assert all(actual is expected for actual, expected in zip(bound, caches, strict=True))


# ---------------------------------------------------------------------------
# Tests: ModelExecutor.execute routing
# ---------------------------------------------------------------------------


def _mtp_graph_metadata(lengths: list[int], device: torch.device) -> SimpleNamespace:
    page_ids = [2, 5, 7, 9]
    width = len(lengths)
    return SimpleNamespace(
        kv_seq_lens=torch.tensor([lengths[-1]], dtype=torch.int32, device=device),
        block_table=torch.tensor([page_ids], dtype=torch.int32, device=device),
        slot_mapping=torch.tensor(
            [page_ids[(length - 1) // 4] * 4 + (length - 1) % 4 for length in lengths],
            dtype=torch.int32,
            device=device,
        ),
        q_cu_seq_lens=torch.tensor([0, width], dtype=torch.int32, device=device),
        q_cu_seq_lens_host_values=[0, width],
        kv_seq_lens_host_values=[lengths[-1]],
        is_prefill=False,
        is_chunked_prefill=False,
        num_requests=1,
        dp_execution_token_counts=(),
    )


@torch.inference_mode()
def test_cp_mtp_decode_acl_replays_persistent_rows_and_detaches_outputs() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")

    class _GraphBackend(_MlaStubAttentionBackend):
        @property
        def page_size(self) -> int:
            return 4

    class _GraphModel(nn.Module):
        def forward(
            self,
            tokens: torch.Tensor,
            positions: torch.Tensor,
            hidden: torch.Tensor | None = None,
            topk: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, None, torch.Tensor]:
            context = get_forward_context()
            assert context.cp_context is None
            metadata = context.metadata
            indices = positions.view(-1, 1, 1) + 1 if topk is None else topk + 1
            values = tokens + positions + metadata.slot_mapping
            request_values = metadata.kv_seq_lens + metadata.block_table[:, 0] * 10
            values = (values.view(request_values.numel(), -1) + request_values[:, None]).flatten()
            values = values + indices.sum(dim=(1, 2))
            if hidden is None:
                hidden = torch.zeros_like(tokens, dtype=torch.float32).view(-1, 1).expand(-1, 2)
            return hidden + values.to(hidden.dtype).view(-1, 1), None, indices

    device = torch.device("npu:0")
    runner = DecodeAclGraphRunner(
        _GraphModel(), _GraphBackend(), device, max_batch=4, max_model_len=16, num_decode_tokens_per_req=4
    )
    bindings: dict[tuple, tuple[int, ...]] = {}
    retained: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    # Verify K+1 rows, repair two rows, then draft one row; repeat after a page
    # boundary and a new request reuses the same graph buckets. No per-replay
    # CPU synchronization is inserted between these invocations.
    for cycle in range(3):
        for phase, rows in enumerate((4, 2, 1)):
            lengths = [cycle * 4 + 3 + row for row in range(rows)]
            metadata = _mtp_graph_metadata(lengths, device)
            tokens_cpu = torch.arange(rows, dtype=torch.int32) + cycle * 10 + phase + 1
            positions_cpu = torch.tensor(lengths, dtype=torch.int32) - 1
            hidden_cpu = torch.arange(rows * 2, dtype=torch.float32).view(rows, 2) + cycle * 100
            topk_cpu = torch.arange(rows * 2, dtype=torch.int32).view(rows, 1, 2) + cycle * 7
            tokens = tokens_cpu.to(device)
            positions = positions_cpu.to(device)
            hidden = None if phase == 0 else hidden_cpu.to(device)
            topk = topk_cpu.to(device) if phase == 2 else None
            preparation = runner.prepare_execution(tokens, metadata, hidden, topk)
            assert preparation is not None
            key = runner._resolve_graph_key(tokens, preparation, hidden, topk)
            with forward_context(ForwardContext(None, device, None, [], cp_context=object())):
                result = runner.execute(
                    tokens, positions, metadata, hidden, topk, graph_key=key, preparation=preparation
                )
            output, auxiliary, indices = cast("tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]", result)
            assert auxiliary is None
            entry = runner._graphs[key]
            buffers = (
                entry.static_input_ids,
                entry.static_positions,
                entry.static_input_embedding,
                entry.static_mtp_topk_indices,
                entry.static_metadata.slot_mapping,
                entry.static_metadata.kv_seq_lens,
                entry.static_metadata.block_table,
            )
            addresses = tuple(tensor.data_ptr() for tensor in buffers if tensor is not None)
            assert bindings.setdefault(key, addresses) == addresses
            assert output.data_ptr() != entry.static_output[0].data_ptr()
            assert indices.data_ptr() != entry.static_output[2].data_ptr()
            expected_indices = positions_cpu.view(-1, 1, 1) + 1 if phase != 2 else topk_cpu + 1
            slots_cpu = torch.tensor(
                [[2, 5, 7, 9][(length - 1) // 4] * 4 + (length - 1) % 4 for length in lengths],
                dtype=torch.int32,
            )
            values = tokens_cpu + positions_cpu + slots_cpu + lengths[-1] + 20
            values = values + expected_indices.sum(dim=(1, 2))
            expected = (torch.zeros_like(hidden_cpu) if phase == 0 else hidden_cpu) + values.view(-1, 1)
            retained.append((output, indices, expected, expected_indices))

    assert len(runner._graphs) == 3
    for output, indices, expected, expected_indices in retained:
        torch.testing.assert_close(output.cpu(), expected)
        torch.testing.assert_close(indices.cpu(), expected_indices)


def _make_eager_runner(*, is_mla: bool = True) -> EagerRunner:
    runner = object.__new__(EagerRunner)
    backend_type = _MlaStubAttentionBackend if is_mla else StubAttentionBackend
    runner.attention_backend = backend_type()
    runner.cp_size = 4
    runner.cp_rank = 2
    runner.device = torch.device("cpu")
    runner.layer_caches = []
    runner.execution_metadata_builders = ()
    runner.model = MagicMock(return_value=torch.ones(2))
    return runner


@pytest.mark.parametrize(
    "is_mla,model_owned_cp",
    [(False, False), (True, False), (False, True)],
    ids=["qwen-prefill", "mla-chunked-prefill", "model-owned-prefill"],
)
def test_eager_runner_installs_cp_context(is_mla: bool, model_owned_cp: bool) -> None:
    runner = _make_eager_runner(is_mla=is_mla)
    if model_owned_cp:
        runner.attention_backend = object.__new__(DsaAttentionBackend)
    kv_lengths = [11, 13] if is_mla else [3, 5]
    metadata = SimpleNamespace(
        is_prefill=not is_mla,
        is_chunked_prefill=is_mla,
        is_mixed=False,
        q_cu_seq_lens_host_values=[0, 3, 8],
        kv_seq_lens_host=torch.tensor(kv_lengths, dtype=torch.int32) if is_mla else None,
    )
    cp_context = object()

    def _read_context(input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        assert get_forward_context().cp_context is (None if model_owned_cp else cp_context)
        return input_ids

    runner.model.side_effect = _read_context
    with patch("xllm.python.model_executor.runners.eager.build_cp_context", return_value=cp_context) as build:
        runner.execute(torch.zeros(8), torch.arange(8), metadata)
    if model_owned_cp:
        build.assert_not_called()
    else:
        build.assert_called_once_with([3, 5], kv_lengths, 4, 2, torch.device("cpu"))
    runner.model.assert_called_once()


def test_eager_runner_rejects_mixed_cp_before_collective() -> None:
    runner = _make_eager_runner()
    metadata = SimpleNamespace(
        is_prefill=False,
        is_chunked_prefill=True,
        is_mixed=True,
        q_cu_seq_lens_host_values=[0, 1],
    )
    with (
        patch("xllm.python.model_executor.runners.eager.build_cp_context") as build,
        pytest.raises(NotImplementedError, match="mixed batches"),
    ):
        runner.execute(torch.zeros(1), torch.zeros(1), metadata)
    build.assert_not_called()
    assert not runner.attention_backend._prepared


def test_eager_runner_keeps_spec_verify_rows_replicated() -> None:
    runner = _make_eager_runner()
    input_ids = torch.tensor([11, 12, 13, 21, 22, 23], dtype=torch.int32)
    positions = torch.tensor([126, 127, 128, 7, 8, 9], dtype=torch.int32)
    embedding = torch.arange(12, dtype=torch.float32).view(6, 2)
    topk = torch.arange(12, dtype=torch.int32).view(6, 1, 2)
    metadata = SimpleNamespace(
        is_prefill=False,
        is_chunked_prefill=False,
        is_mixed=False,
        num_requests=2,
        q_cu_seq_lens_host_values=[0, 3, 6],
        kv_seq_lens_host=torch.tensor([129, 10], dtype=torch.int32),
        slot_mapping=torch.tensor([254, 255, 384, 519, 520, 521], dtype=torch.int32),
    )

    def execute_model(
        tokens: torch.Tensor,
        token_positions: torch.Tensor,
        hidden: torch.Tensor,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context = get_forward_context()
        assert context.cp_context is None
        assert context.metadata is metadata
        assert runner.attention_backend._prepared
        torch.testing.assert_close(tokens, input_ids)
        torch.testing.assert_close(token_positions, positions)
        torch.testing.assert_close(indices, topk)
        return hidden + (tokens + token_positions + context.metadata.slot_mapping).view(-1, 1), indices + 1

    runner.model.side_effect = execute_model
    with patch(
        "xllm.python.model_executor.runners.eager.build_cp_context",
        side_effect=AssertionError("verification must not create a prefill CP plan"),
    ):
        hidden, indices = runner.execute(input_ids, positions, metadata, embedding, mtp_topk_indices=topk)

    torch.testing.assert_close(hidden, embedding + (input_ids + positions + metadata.slot_mapping).view(-1, 1))
    torch.testing.assert_close(indices, topk + 1)


def test_eager_runner_rejects_missing_cp_kv_lengths() -> None:
    runner = _make_eager_runner()
    metadata = SimpleNamespace(
        is_prefill=True,
        is_chunked_prefill=False,
        is_mixed=False,
        q_cu_seq_lens_host_values=[0, 1],
        kv_seq_lens_host=None,
    )

    with pytest.raises(RuntimeError, match="requires host KV"):
        runner.execute(torch.zeros(1), torch.zeros(1), metadata)

    assert not runner.attention_backend._prepared


class TestExecuteRouting:
    @pytest.mark.parametrize("dp_size", [1, 2])
    @patch(
        "xllm.python.model_executor.executor._create_attention_backend",
    )
    def test_execute_routes_to_eager_runner(self, mock_create: MagicMock, dp_size: int) -> None:
        mock_create.return_value = StubAttentionBackend()
        model = _FakeModel(num_layers=1)
        executor = ModelExecutor(
            model,
            {"max_seqs_per_batch": 4},
            {"dp_size": dp_size},
        )
        assert executor.decode_graph_runner is None

        kv = (torch.zeros(1), torch.zeros(1))
        executor.bind_kv_caches([kv])

        metadata = MagicMock(spec=AttentionMetadata)
        executor.eager_runner = MagicMock()
        grad_enabled = None

        def execute(*_args: object, eplb: object = None, input_batch: object = None) -> torch.Tensor:
            nonlocal grad_enabled
            grad_enabled = torch.is_grad_enabled()
            return torch.ones(5)

        executor.eager_runner.execute.side_effect = execute

        result = executor.execute(torch.zeros(1), torch.zeros(1), metadata)
        executor.eager_runner.execute.assert_called_once()
        assert grad_enabled is False
        assert torch.equal(result, torch.ones(5))

    @patch("xllm.python.model_executor.executor._create_attention_backend", return_value=StubAttentionBackend())
    @patch("torch.compile")
    def test_compile_with_device_graph_disabled(self, compile_model: MagicMock, _attention_backend: MagicMock) -> None:
        model = _FakeModel(num_layers=1)
        executor = ModelExecutor(
            model, {"max_seqs_per_batch": 4, "enable_graph": False, "enable_torch_compile": True}, {}
        )
        executor.bind_kv_caches([(torch.zeros(1), torch.zeros(1))])
        compile_model.return_value.return_value = torch.ones(3)

        result = executor.execute(torch.zeros(1), torch.zeros(1), MagicMock(spec=AttentionMetadata))
        compile_model.assert_called_once_with(model.model, backend="inductor")
        torch.testing.assert_close(result, torch.ones(3))

    @patch(
        "xllm.python.model_executor.executor._create_attention_backend",
    )
    def test_mtp_topk_state_routes_to_eager(self, mock_create):
        mock_create.return_value = StubAttentionBackend()
        model = _FakeModel(num_layers=1)
        executor = ModelExecutor(model, {"max_seqs_per_batch": 4}, {})
        executor.bind_kv_caches([(torch.zeros(1), torch.zeros(1))])
        executor.inductor_runner = MagicMock()
        executor.eager_runner = MagicMock()
        executor.eager_runner.execute.return_value = torch.ones(2)
        metadata = MagicMock(spec=AttentionMetadata)
        mtp_topk = torch.zeros((1, 1, 2), dtype=torch.int32)
        input_ids = torch.zeros(1)
        positions = torch.zeros(1)

        result = executor.execute(
            input_ids,
            positions,
            metadata,
            mtp_topk_indices=mtp_topk,
        )

        executor.inductor_runner.execute.assert_not_called()
        args = executor.eager_runner.execute.call_args.args
        assert args == (input_ids, positions, metadata, None, None, mtp_topk)
        assert torch.equal(result, torch.ones(2))

    @patch(
        "xllm.python.model_executor.executor._create_attention_backend",
    )
    def test_acl_graph_warmup_uses_scheduler_inputs(self, mock_create):
        mock_create.return_value = StubAttentionBackend()
        model = _FakeModel(num_layers=1)
        executor = ModelExecutor(model, {"max_seqs_per_batch": 4}, {})

        kv = (torch.zeros(1), torch.zeros(1))
        executor.bind_kv_caches([kv])

        input_ids = torch.zeros(4, dtype=torch.int32)
        positions = torch.arange(4, dtype=torch.int32)
        metadata = MagicMock(spec=AttentionMetadata)
        graph_runner = create_autospec(DecodeAclGraphRunner, instance=True)
        graph_runner.execute.return_value = torch.ones(4)
        executor.decode_graph_runner = graph_runner

        result = executor.execute(input_ids, positions, metadata)

        graph_runner.warmup.assert_called_once_with(
            input_ids,
            positions,
            metadata,
            None,
            None,
            eplb=None,
            preparation=graph_runner.prepare_execution.return_value,
            is_graph_warmup=False,
            input_batch=None,
        )
        graph_runner.execute.assert_called_once_with(
            input_ids,
            positions,
            metadata,
            None,
            None,
            graph_key=graph_runner.warmup.return_value,
            eplb=None,
            preparation=graph_runner.prepare_execution.return_value,
            input_batch=None,
        )
        assert torch.equal(result, torch.ones(4))


def test_explicit_deepstack_inputs_reach_eager_decoder_without_stale_state() -> None:
    class VisualDecoder(nn.Module):
        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            input_embedding: torch.Tensor | None = None,
            *,
            deepstack_input_embeds: tuple[torch.Tensor, ...] = (),
        ) -> torch.Tensor:
            hidden = input_ids.float().unsqueeze(-1) if input_embedding is None else input_embedding
            for features in deepstack_input_embeds:
                hidden = hidden + features
            return hidden

    model = _FakeModel(num_layers=1)
    model.model = VisualDecoder()
    backend = StubAttentionBackend()
    with patch("xllm.python.model_executor.executor._create_attention_backend", return_value=backend):
        executor = ModelExecutor(model, {"max_seqs_per_batch": 4}, {})
    executor.bind_kv_caches([(torch.zeros(1), torch.zeros(1))])
    executor.decode_graph_runner = create_autospec(DecodeAclGraphRunner, instance=True)
    executor.inductor_runner = MagicMock()
    tokens = torch.tensor([1, 2])
    positions = torch.tensor([0, 1])
    metadata = SimpleNamespace(is_prefill=True, is_chunked_prefill=False)
    embeddings = torch.tensor([[10.0], [20.0]])
    features = (torch.tensor([[3.0], [5.0]]),)
    result = executor.execute(tokens, positions, metadata, embeddings, deepstack_input_embeds=features)
    torch.testing.assert_close(result, torch.tensor([[13.0], [25.0]]))
    executor.decode_graph_runner.execute.assert_not_called()
    executor.inductor_runner.execute.assert_not_called()
    executor.decode_graph_runner = None
    executor.inductor_runner = None
    torch.testing.assert_close(executor.execute(tokens, positions, metadata), tokens.float().unsqueeze(-1))


def test_executor_admits_startup_graphs_and_runs_larger_serving_batches_eagerly() -> None:
    backend = _PagedStubAttentionBackend()
    model = _FakeModel(num_layers=1)
    with patch("xllm.python.model_executor.executor._create_attention_backend", return_value=backend):
        executor = ModelExecutor(model, {"max_seqs_per_batch": 4}, {})
    executor.bind_kv_caches([(torch.zeros(1), torch.zeros(1))])
    executor.eager_runner = EagerRunner(model, backend, torch.device("cpu"))
    runner = DecodeAclGraphRunner(
        model,
        backend,
        torch.device("cpu"),
        max_batch=4,
        max_model_len=8,
        enable_graph_mode_decode_no_padding=True,
        kv_capacity_mode="device",
    )
    executor.decode_graph_runner = runner

    def _metadata(rows: int) -> SimpleNamespace:
        return SimpleNamespace(
            is_prefill=False,
            is_chunked_prefill=False,
            block_table=torch.arange(1, rows + 1, dtype=torch.int32).reshape(rows, 1),
            kv_seq_lens=torch.ones(rows, dtype=torch.int32),
            kv_seq_lens_host_values=[1] * rows,
            kv_cu_seq_lens=None,
            q_cu_seq_lens=torch.arange(rows + 1, dtype=torch.int32),
            q_cu_seq_lens_host_values=list(range(rows + 1)),
            paged_kv_indptr=torch.arange(rows + 1, dtype=torch.int32),
            paged_kv_indices=torch.arange(1, rows + 1, dtype=torch.int32),
            paged_kv_last_page_len=torch.ones(rows, dtype=torch.int32),
            slot_mapping=torch.arange(rows, dtype=torch.int32),
        )

    def _prepare_entry(*_args: object, graph_key: tuple[object, ...], **_kwargs: object) -> None:
        runner._graphs[graph_key] = AclGraphEntry()

    tokens = torch.arange(2, dtype=torch.int32)
    metadata = _metadata(2)
    graph_output = tokens + 10
    with (
        patch.object(runner, "_prepare_graph_entry", side_effect=_prepare_entry) as capture,
        patch.object(runner, "execute", return_value=graph_output) as replay,
    ):
        assert torch.equal(executor.execute(tokens, tokens, metadata, is_graph_warmup=True), graph_output)
        captured_graphs = capture.call_count
        assert captured_graphs > 0
        assert torch.equal(executor.execute(tokens, tokens, metadata), graph_output)
        assert not backend._prepared

        larger_tokens = torch.arange(3, dtype=torch.int32)
        assert torch.equal(executor.execute(larger_tokens, larger_tokens, _metadata(3)), larger_tokens)
        assert backend._prepared
        assert capture.call_count == captured_graphs
        assert replay.call_count == 2


@patch("xllm.python.model_executor.executor._create_attention_backend")
def test_mtp_topk_routes_to_acl_graph(mock_create):
    mock_create.return_value = StubAttentionBackend()
    executor = ModelExecutor(_FakeModel(num_layers=1), {"max_seqs_per_batch": 4}, {})
    executor.bind_kv_caches([(torch.zeros(1), torch.zeros(1))])
    graph_runner = create_autospec(DecodeAclGraphRunner, instance=True)
    executor.decode_graph_runner = graph_runner
    executor.eager_runner = MagicMock()
    input_ids = torch.arange(2, dtype=torch.int32)
    metadata = MagicMock(spec=AttentionMetadata)
    topk = torch.ones((2, 1, 8), dtype=torch.int32)

    result = executor.execute(input_ids, input_ids, metadata, mtp_topk_indices=topk)

    graph_runner.prepare_execution.assert_called_once_with(input_ids, metadata, None, topk, is_graph_warmup=False)
    graph_runner.execute.assert_called_once_with(
        input_ids,
        input_ids,
        metadata,
        None,
        topk,
        graph_key=graph_runner.warmup.return_value,
        eplb=None,
        preparation=graph_runner.prepare_execution.return_value,
        input_batch=None,
    )
    assert result is graph_runner.execute.return_value
    executor.eager_runner.execute.assert_not_called()


@pytest.mark.parametrize(("backend", "expected_tiers"), [("llm", (4, 32, 129)), ("vlm", (129,))])
@patch("xllm.python.model_executor.executor.current_platform.enum", return_value=PlatformEnum.NPU)
def test_qwen_mtp_capacity_buckets_keep_vlm_on_host_lengths(
    _mock_platform: MagicMock, backend: str, expected_tiers: tuple[int, ...]
) -> None:
    with patch(
        "xllm.python.model_executor.executor._create_attention_backend",
        return_value=_PagedStubAttentionBackend(),
    ):
        executor = ModelExecutor(
            _FakeModel(),
            *split_parallel_config(
                {
                    "max_seqs_per_batch": 2,
                    "model_type": "qwen3_5",
                    "kv_capacity_mode": "host" if backend == "vlm" else "device",
                    "num_decode_tokens_per_req": 4,
                    "enable_graph": True,
                    "max_position_embeddings": 512,
                }
            ),
        )
    runner = executor.decode_graph_runner
    assert isinstance(runner, DecodeAclGraphRunner)
    assert runner._capacity_tiers() == expected_tiers


@pytest.mark.parametrize("is_mtp", [False, True])
def test_kv_transfer_uses_eager_and_preserves_step_inputs(is_mtp: bool) -> None:
    config = {
        "model_type": "glm_moe_dsa_mtp" if is_mtp else "glm_moe_dsa",
    }
    backend = StubAttentionBackend()
    with patch("xllm.python.model_executor.executor._create_attention_backend", return_value=backend):
        executor = ModelExecutor(_FakeModel(), *split_parallel_config({**config, "max_seqs_per_batch": 2}))
    cache = torch.empty(2, 4, 1, 64)
    executor.bind_kv_caches([LayerCache(cache, cache), LayerCache(cache, cache)])
    metadata = SimpleNamespace(q_cu_seq_lens_host_values=[0, 1, 2])
    tokens = torch.tensor([13, 17], dtype=torch.int32)
    positions = torch.tensor([7, 19], dtype=torch.int32)
    hidden = torch.zeros(2, 4) if is_mtp else None
    topk = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32) if is_mtp else None
    executor.eager_runner = MagicMock()
    executor.decode_graph_runner = MagicMock(spec=DecodeAclGraphRunner)
    executor.inductor_runner = MagicMock()

    for _ in range(2):
        synchronizer = MagicMock()
        result = executor.execute(tokens, positions, metadata, hidden, synchronizer, topk)
        expected_args = (tokens, positions, metadata, hidden, synchronizer)
        expected_args += (topk,)
        executor.eager_runner.execute.assert_called_with(*expected_args, eplb=None, input_batch=None)
        assert result is executor.eager_runner.execute.return_value
    assert executor.eager_runner.execute.call_count == 2
    executor.decode_graph_runner.prepare_execution.assert_not_called()
    for runner in (executor.decode_graph_runner, executor.inductor_runner):
        runner.execute.assert_not_called()


@pytest.mark.parametrize("invalid", ["decode", "unsupported"])
def test_layerwise_load_rejects_incompatible_execution_before_running(invalid: str) -> None:
    model = _FakeModel()
    model.model.supports_layerwise_kv_load = invalid != "unsupported"
    model.model.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
    with patch("xllm.python.model_executor.executor._create_attention_backend", return_value=StubAttentionBackend()):
        executor = ModelExecutor(model, {"max_seqs_per_batch": 2}, {})
    executor.bind_kv_caches([LayerCache(None, None), LayerCache(None, None)])
    executor.eager_runner = MagicMock()
    metadata = SimpleNamespace(
        is_prefill=invalid != "decode",
        is_chunked_prefill=False,
    )
    with pytest.raises(ValueError, match="supported eager prefill"):
        executor.execute(
            torch.tensor([1]),
            torch.tensor([3]),
            metadata,
            kv_load_synchronizer=MagicMock(),
        )
    executor.eager_runner.execute.assert_not_called()


@pytest.mark.parametrize(("dp_size", "local_capacity"), [(1, 16), (2, 12)])
@patch("xllm.python.model_executor.executor.current_platform.enum", return_value=PlatformEnum.NPU)
def test_acl_graph_capacity_preserves_complete_decode_requests(
    _mock_platform: MagicMock, dp_size: int, local_capacity: int
) -> None:
    with patch("xllm.python.model_executor.executor._create_attention_backend", return_value=StubAttentionBackend()):
        executor = ModelExecutor(
            _FakeModel(),
            *split_parallel_config(
                {
                    "max_seqs_per_batch": 5,
                    "acl_graph_decode_batch_size_limit": 4,
                    "dp_size": dp_size,
                    "num_decode_tokens_per_req": 4,
                    "enable_graph": True,
                    "max_position_embeddings": 128,
                }
            ),
        )
    runner = executor.decode_graph_runner
    assert isinstance(runner, DecodeAclGraphRunner)
    assert runner.max_batch == local_capacity


@pytest.mark.parametrize("layer_synchronized", [False, True])
@patch("xllm.python.model_executor.executor.current_platform.enum", return_value=PlatformEnum.NPU)
def test_context_kv_eager_fallback_keeps_cache_and_synchronizer(
    _mock_platform: MagicMock, layer_synchronized: bool
) -> None:
    config = {
        "num_decode_tokens_per_req": 3,
        "enable_graph": True,
        "max_position_embeddings": 128,
    }
    model = _FakeModel()
    hidden = torch.zeros(1, 4)
    expected_success = not layer_synchronized
    model.model.context_projection_weight = hidden
    model.model.write_context_kv = MagicMock(return_value=hidden if expected_success else None)
    with patch("xllm.python.model_executor.executor._create_attention_backend", return_value=StubAttentionBackend()):
        executor = ModelExecutor(model, *split_parallel_config({**config, "max_seqs_per_batch": 2}))
    cache = torch.empty(2, 4, 2, 64)
    caches = [LayerCache(cache, cache), LayerCache(cache, cache)]
    executor.bind_kv_caches(caches)
    slots = torch.arange(1, dtype=torch.int32)
    synchronizer = MagicMock() if layer_synchronized else None
    runner = executor.decode_graph_runner
    assert isinstance(runner, DecodeAclGraphRunner)
    with patch.object(runner, "replay_context_kv", wraps=runner.replay_context_kv) as replay:
        assert executor.write_context_kv(hidden, slots, slots, synchronizer, is_decode=True) is expected_success
    if layer_synchronized:
        replay.assert_not_called()
    else:
        replay.assert_called_once()
    model.model.write_context_kv.assert_called_once_with(hidden, slots, slots, caches, synchronizer)


def test_eager_runner_skips_cp_for_empty_rank() -> None:
    runner = _make_eager_runner()
    metadata = SimpleNamespace(
        is_prefill=True,
        is_chunked_prefill=False,
        is_mixed=False,
        q_cu_seq_lens_host_values=[0],
        kv_seq_lens_host=torch.tensor([1], dtype=torch.int32),
    )

    with patch("xllm.python.model_executor.runners.eager.build_cp_context") as build_context:
        runner.execute(torch.ones(1), torch.zeros(1), metadata)

    build_context.assert_not_called()
    assert runner.attention_backend._prepared
    runner.model.assert_called_once()


@pytest.mark.parametrize("query_width", [2, 3])
def test_block_diffusion_draft_replays_acl_graph(query_width: int) -> None:
    config = {
        "num_decode_tokens_per_req": 3,
        "decode_batch_width": query_width,
        "max_position_embeddings": 128,
        "enable_graph": True,
    }
    with (
        patch("xllm.python.model_executor.executor.current_platform.enum", return_value=PlatformEnum.NPU),
        patch("xllm.python.model_executor.executor.distributed.dcp_group", return_value=None),
        patch(
            "xllm.python.model_executor.executor._create_attention_backend", return_value=_PagedStubAttentionBackend()
        ),
    ):
        executor = ModelExecutor(_FakeModel(), *split_parallel_config({**config, "max_seqs_per_batch": 2}))
    runner = executor.decode_graph_runner
    assert isinstance(runner, DecodeAclGraphRunner)
    cache = torch.empty(2, 4, 2, 64)
    executor.bind_kv_caches([LayerCache(cache, cache), LayerCache(cache, cache)])
    tokens = torch.arange(2 * query_width, dtype=torch.int32)
    metadata = SimpleNamespace(
        is_prefill=False,
        is_chunked_prefill=False,
        max_query_len=query_width,
        is_causal=False,
        q_cu_seq_lens_host_values=[0, query_width, 2 * query_width],
        kv_seq_lens=torch.full((2,), query_width + 1, dtype=torch.int32),
        kv_seq_lens_host_values=[query_width + 1] * 2,
        block_table=torch.ones((2, 2), dtype=torch.int32),
        slot_mapping=tokens,
    )
    expected = torch.ones(2 * query_width, 4)
    with (
        patch.object(runner, "warmup", return_value=("request",)) as warmup,
        patch.object(runner, "execute", return_value=expected) as replay,
        patch.object(executor.eager_runner, "execute") as eager,
    ):
        assert executor.execute(tokens, tokens, metadata) is expected
    preparation = warmup.call_args.kwargs["preparation"]
    assert preparation.page_capacity > 0
    assert replay.call_args.kwargs["preparation"] is preparation
    eager.assert_not_called()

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

"""Qwen3.8 target capture and block-verification state contracts."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from tests.python.model_config_test_utils import make_model_config
from tests.python.qwen3_5_test_utils import make_linear_config
from xllm.python import kernels
from xllm.python.attention.backend import LayerCache
from xllm.python.layers.flash_comm1 import FlashComm1Context
from xllm.python.layers.npu.qwen3_5.gated_delta_net import NpuQwen3_5GatedDeltaNet
from xllm.python.layers.npu.qwen3_5.gdn_metadata import GdnMetadata, GdnVerifyMetadata
from xllm.python.layers.npu.qwen3_5.gdn_metadata_builder import Qwen3_5GdnMetadataBuilder
from xllm.python.layers.rotary_embedding import RotaryEmbedding
from xllm.python.model_executor.forward_context import ForwardContext, forward_context
from xllm.python.model_executor.input_batch import InputBatch
from xllm.python.models import qwen3_5
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture
from xllm.python.models.dspark import validate_dspark_config
from xllm.python.models.qwen3 import qwen3_config
from xllm.python.models.qwen3_5 import Qwen3_5Model
from xllm.python.models.qwen3_dflash import validate_draft_config
from xllm.python.models.qwen3_dflash2 import dflash2_config
from xllm.python.models.qwen3_dspark import qwen3_dspark_config


def _require_mega_gdn_varlen_npu() -> None:
    import torch_npu

    # The varlen kernel registers only ascend910_93, whose SoC IDs are 250..255.
    soc_version = torch_npu._C._npu_get_soc_version()
    if not 250 <= soc_version <= 255:
        pytest.skip(f"MegaGdnMtpDecodeVarlen requires Ascend A3 (ascend910_93), got SoC version {soc_version}")


class _ResidualLayer(nn.Module):
    def __init__(self, delta: float) -> None:
        super().__init__()
        self.delta = delta

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        mrope_cos_sin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del positions
        residual = hidden if residual is None else hidden + residual
        return torch.full_like(hidden, self.delta), residual


class _FinalNorm(nn.Module):
    def forward(self, hidden: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (hidden + residual) * 0.5, residual


@pytest.mark.parametrize("capture_layers", [(), (2, 0)])
def test_target_captures_unnormalized_post_layer_streams(capture_layers: tuple[int, ...]) -> None:
    model = Qwen3_5Model.__new__(Qwen3_5Model)
    nn.Module.__init__(model)
    model._inputs_embeds = None
    model._use_fused_mrope = False
    model.embed_tokens = nn.Identity()
    model.layers = nn.ModuleList(_ResidualLayer(delta) for delta in (1.0, 2.0, 3.0))
    model.norm = _FinalNorm()
    model.aux_hidden_capture = AuxHiddenCapture(capture_layers)
    hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    actual = model(hidden, torch.arange(2))

    if not capture_layers:
        torch.testing.assert_close(actual, (hidden + 6.0) * 0.5)
    else:
        output, captured = actual
        torch.testing.assert_close(output, (hidden + 6.0) * 0.5)
        torch.testing.assert_close(captured, torch.cat((hidden + 6.0, hidden + 1.0), dim=-1))


@pytest.mark.parametrize("capture_layers", [(), (2, 0)])
def test_target_capture_gathers_flashcomm1_rows(
    monkeypatch: pytest.MonkeyPatch, capture_layers: tuple[int, ...]
) -> None:
    model = Qwen3_5Model.__new__(Qwen3_5Model)
    nn.Module.__init__(model)
    model._inputs_embeds = None
    model._use_fused_mrope = False
    model.embed_tokens = nn.Identity()
    model.layers = nn.ModuleList(_ResidualLayer(delta) for delta in (1.0, 2.0, 3.0))
    model.norm = _FinalNorm()
    model.aux_hidden_capture = AuxHiddenCapture(capture_layers)
    context = FlashComm1Context(num_tokens=2, local_num_tokens=1, tp_size=2, tp_rank=0)
    monkeypatch.setattr(qwen3_5, "get_flash_comm1_context", lambda: context)
    monkeypatch.setattr(
        "xllm.python.distributed.tp_all_gather",
        lambda hidden, dim, world_size: torch.cat([hidden] * world_size, dim=dim),
    )
    hidden = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    actual = model(hidden, torch.arange(2))
    if capture_layers:
        output, captured = actual
        torch.testing.assert_close(output, (hidden + 6.0) * 0.5)
        torch.testing.assert_close(captured, torch.cat((hidden + 6.0, hidden + 1.0), dim=-1))
    else:
        torch.testing.assert_close(actual, (hidden + 6.0) * 0.5)


def _draft_config() -> dict:
    return {
        "hidden_size": 5120,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 17408,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000},
    }


def test_incoai_qwen38_dflash2_geometry() -> None:
    config = _draft_config()
    config.update(
        num_speculative_tokens=7,
        sliding_window=2048,
        dflash_config={
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    )
    cfg, runtime = make_model_config(dflash2_config, config)
    validate_draft_config(cfg, runtime)
    assert cfg.rope_parameters["rope_theta"] == 10000000


def test_reflected_legacy_rope_scaling_is_not_an_hf_dictionary() -> None:
    assert qwen3_config({"rope_scaling": -1}).rope_parameters["rope_type"] == "default"


def test_radixark_qwen38_dspark_preserves_yarn_and_null_window() -> None:
    config = _draft_config()
    config.update(
        markov_rank=256,
        sliding_window=None,
        rope_scaling={"rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 8192},
    )
    cfg, runtime = make_model_config(qwen3_dspark_config, config)
    validate_dspark_config(cfg, runtime)
    assert not cfg.sliding_window
    assert cfg.rope_parameters["factor"] == 32.0


def test_reflected_dspark_rope_matches_hf_rope() -> None:
    config = _draft_config()
    config.update(
        markov_rank=256,
        rope_scaling_rope_type="yarn",
        rope_scaling_factor=32.0,
        rope_scaling_original_max_position_embeddings=8192,
        rope_scaling_beta_fast=32,
        rope_scaling_beta_slow=1,
        rope_scaling_attn_factor=0.0,
    )
    cfg = qwen3_dspark_config(config)
    cache = RotaryEmbedding(128, 32, cfg.rope_parameters["rope_theta"], rope_scaling=cfg.rope_parameters).cos_sin_cache
    expected = RotaryEmbedding(
        128,
        32,
        cfg.rope_parameters["rope_theta"],
        rope_scaling={"rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 8192},
    ).cos_sin_cache
    torch.testing.assert_close(cache, expected)
    torch.testing.assert_close(cache[0, :64], torch.full((64,), 1.0 + 0.1 * math.log(32.0)))
    assert not torch.equal(cache[31], RotaryEmbedding(128, 32, cfg.rope_parameters["rope_theta"]).cos_sin_cache[31])


def _verify_builder(checkpoint_stride: int = 8) -> Qwen3_5GdnMetadataBuilder:
    cfg, runtime = make_linear_config(
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    builder = Qwen3_5GdnMetadataBuilder(cfg, runtime)
    builder.bind_layer_caches(
        [
            LayerCache(
                key=None,
                value=None,
                conv=torch.zeros(3, checkpoint_stride + 2, 384, dtype=torch.bfloat16),
                ssm=torch.zeros(3 * checkpoint_stride, 1, 128, 128),
            )
        ]
    )
    return builder


def _gdn_input_batch(scheduled: tuple[int, ...]) -> InputBatch:
    total = sum(scheduled)
    boundaries = [0]
    for length in scheduled:
        boundaries.append(boundaries[-1] + length)
    return InputBatch(
        input_ids=torch.zeros(total, dtype=torch.long),
        positions=torch.zeros(total, dtype=torch.long),
        num_tokens=total,
        query_start_loc=tuple(boundaries),
        is_prefilling=(True,) * len(scheduled),
        is_padding=None,
    )


def test_verify_metadata_keeps_previous_accepted_checkpoint() -> None:
    states = torch.tensor([1, 2], dtype=torch.int32)
    counts = torch.tensor([1, 5], dtype=torch.int32)
    metadata = SimpleNamespace(
        q_cu_seq_lens=torch.tensor([0, 8, 16], dtype=torch.int32),
        q_cu_seq_lens_host_values=[0, 8, 16],
        linear_state_indices=states,
        num_accepted_tokens=counts,
        num_accepted_tokens_host_values=(1, 5),
        is_prefill=False,
        is_chunked_prefill=False,
    )
    actual = _verify_builder().build(_gdn_input_batch((8, 8)), metadata)
    assert isinstance(actual, GdnVerifyMetadata)
    assert actual.query_width == 8
    assert actual.state_indices is states
    assert actual.num_accepted_tokens is counts


def test_verify_rejects_query_width_exceeding_checkpoint_stride() -> None:
    metadata = SimpleNamespace(
        q_cu_seq_lens=torch.tensor([0, 9, 18], dtype=torch.int32),
        q_cu_seq_lens_host_values=[0, 9, 18],
        linear_state_indices=torch.tensor([1, 2], dtype=torch.int32),
        num_accepted_tokens=torch.ones(2, dtype=torch.int32),
        num_accepted_tokens_host_values=(1, 1),
        is_prefill=False,
        is_chunked_prefill=False,
    )
    with pytest.raises(ValueError, match="checkpoint stride"):
        _verify_builder().build(_gdn_input_batch((9, 9)), metadata)


@pytest.mark.parametrize("width", [2, 4, 6, 7, 8, 17])
def test_fixed_verify_routes_to_dense_kernel_without_host_lengths(monkeypatch: pytest.MonkeyPatch, width: int) -> None:
    cfg, runtime = make_linear_config(
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    layer = NpuQwen3_5GatedDeltaNet(cfg, runtime, 0, torch.bfloat16, torch.device("cpu"))
    layer.out_proj = nn.Identity()
    builder = _verify_builder(width)
    states = torch.tensor([1, 2], dtype=torch.int32)
    metadata = builder.build(
        _gdn_input_batch((width, width)),
        SimpleNamespace(
            q_cu_seq_lens=torch.tensor([0, width, 2 * width], dtype=torch.int32),
            q_cu_seq_lens_host_values=[0, width, 2 * width],
            linear_state_indices=states,
            num_accepted_tokens=torch.tensor([1, width], dtype=torch.int32),
            num_accepted_tokens_host_values=(),
            is_prefill=False,
            is_chunked_prefill=False,
        ),
    )
    verify = MagicMock(return_value=torch.ones(2, width, 1, 128, dtype=torch.bfloat16))
    monkeypatch.setattr(kernels, "mega_gdn_mtp_decode", verify, raising=False)
    context = ForwardContext(None, torch.device("cpu"), None, [])
    context.layer_shared_cache[GdnMetadata] = metadata
    with forward_context(context):
        output = layer(torch.zeros(2 * width, 8, dtype=torch.bfloat16))
    assert output.shape == (2 * width, 128)
    args = verify.call_args.args
    assert args[0].shape == (2, width, 384)
    torch.testing.assert_close(args[9], states)
    torch.testing.assert_close(args[11], torch.tensor([1, width], dtype=torch.int32))


@pytest.mark.parametrize(
    ("entrypoint", "error_type", "error_message"),
    [
        ("python", TypeError, "write_state_indices"),
        ("native", RuntimeError, r"expected at most 15 argument\(s\) but received 16 argument\(s\)"),
    ],
)
def test_varlen_gdn_accepts_only_one_state_index_mapping(
    entrypoint: str, error_type: type[Exception], error_message: str
) -> None:
    from xllm.python.kernels_npu.gated_delta_net import mega_gdn_mtp_decode_varlen

    operator = mega_gdn_mtp_decode_varlen if entrypoint == "python" else torch.ops.xllm_ops.mega_gdn_mtp_decode_varlen
    arguments = dict(
        qkv=torch.empty(4, 384, dtype=torch.bfloat16),
        z=torch.empty(4, 1, 128, dtype=torch.bfloat16),
        b=torch.empty(4, 1, dtype=torch.bfloat16),
        a=torch.empty(4, 1, dtype=torch.bfloat16),
        conv_weight=torch.empty(4, 384, dtype=torch.bfloat16),
        conv_state=torch.empty(2, 10, 384, dtype=torch.bfloat16),
        a_log=torch.empty(1),
        dt_bias=torch.empty(1),
        ssm_state=torch.empty(16, 1, 128, 128),
        state_indices=torch.tensor([1, 0], dtype=torch.int32),
        num_accepted_tokens=torch.ones(2, dtype=torch.int32),
        norm_weight=torch.empty(128, dtype=torch.bfloat16),
        cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32),
        out=torch.empty(4, 1, 128, dtype=torch.bfloat16),
        fla_ssm_state_layout=True,
    )
    with pytest.raises(error_type, match=error_message):
        operator(**arguments, write_state_indices=torch.tensor([0, 1], dtype=torch.int32))


@pytest.mark.parametrize("key_heads,value_heads", [(1, 1), (4, 12)], ids=["minimal", "qwen38_tp4"])
def test_npu_verify_rejection_matches_sequential_decode(key_heads: int, value_heads: int) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    from xllm.python.kernels_npu.gated_delta_net import mega_gdn_decode, mega_gdn_mtp_decode

    torch.manual_seed(23)
    device = torch.device("npu:0")
    batch, width, slots = 2, 8, 3
    conv_dim = (2 * key_heads + value_heads) * 128

    def random(shape: tuple[int, ...], scale: float = 0.1) -> torch.Tensor:
        return (torch.randn(shape) * scale).to(device=device, dtype=torch.bfloat16)

    conv_weight = random((4, conv_dim))
    a_log = torch.zeros(value_heads, device=device)
    dt_bias = torch.zeros(value_heads, device=device)
    norm_weight = torch.ones(128, device=device, dtype=torch.bfloat16)
    indices = torch.tensor([1, 2], device=device, dtype=torch.int32)
    conv = torch.zeros(slots, width + 2, conv_dim, device=device, dtype=torch.bfloat16)
    ssm = torch.zeros(slots * width, value_heads, 128, 128, device=device)
    reference_conv = torch.zeros(slots, 3, conv_dim, device=device, dtype=torch.bfloat16)
    reference_ssm = torch.zeros(slots, value_heads, 128, 128, device=device)
    counts = torch.ones(batch, device=device, dtype=torch.int32)
    checkpoints: list[tuple[torch.Tensor, torch.Tensor]] = []
    for iteration in range(2):
        if iteration:
            # Resume after different accepted prefixes of the preceding block.
            for row, accepted in enumerate((1, 5)):
                reference_conv[row + 1].copy_(checkpoints[accepted - 1][0][row + 1])
                reference_ssm[row + 1].copy_(checkpoints[accepted - 1][1][row + 1])
            counts.copy_(torch.tensor([1, 5], device=device, dtype=torch.int32))
        qkv = random((batch, width, conv_dim))
        z = random((batch, width, value_heads, 128))
        b = random((batch, width, value_heads))
        a = random((batch, width, value_heads))
        actual = mega_gdn_mtp_decode(
            qkv, z, b, a, conv_weight, conv, a_log, dt_bias, ssm, indices, indices, counts, norm_weight
        )
        checkpoints = []
        reference_outputs: list[torch.Tensor] = []
        for position in range(width):
            reference_outputs.append(
                mega_gdn_decode(
                    qkv[:, position].contiguous(),
                    z[:, position].contiguous(),
                    b[:, position].contiguous(),
                    a[:, position].contiguous(),
                    conv_weight,
                    reference_conv,
                    a_log,
                    dt_bias,
                    reference_ssm,
                    indices,
                    indices,
                    norm_weight,
                )
            )
            checkpoints.append((reference_conv.clone(), reference_ssm.clone()))
        expected = torch.stack(reference_outputs, dim=1)
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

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
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import torch
import torch.nn.functional as F

from tests.python.model_config_test_utils import StateDict
from xllm.python.attention.backend import AttentionBackend, LayerCache
from xllm.python.model_executor.forward_context import ForwardContext, forward_context
from xllm.python.model_executor.runners.acl_graph import (
    StaticGraphAttentionMetadata as _StaticAttentionMetadata,
)
from xllm.python.model_executor.runners.eager import EagerRunner
from xllm.python.models import kimi_k3_kda as kda_module
from xllm.python.models.kimi_k3 import (
    KimiK3ForConditionalGeneration,
    KimiK3MLAAttention,
)


def _delta_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    outputs: list[torch.Tensor] = []
    for token_index in range(q.shape[0]):
        query = F.normalize(q[token_index].float(), dim=-1, eps=1e-6) * q.shape[-1] ** -0.5
        key = F.normalize(k[token_index].float(), dim=-1, eps=1e-6)
        decay = (-a_log.exp().unsqueeze(-1) * F.softplus(gate[token_index].float() + dt_bias.view_as(key))).exp()
        state = state * decay.unsqueeze(-2)
        prediction = (state * key.unsqueeze(-2)).sum(-1)
        residual = (v[token_index].float() - prediction) * beta[token_index].unsqueeze(-1)
        state = state + residual.unsqueeze(-1) * key.unsqueeze(-2)
        outputs.append((state * query.unsqueeze(-2)).sum(-1))
    output = torch.stack(outputs) if outputs else v.new_empty(v.shape)
    return output, state


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> KimiK3ForConditionalGeneration:
    import xllm_kernel
    from xllm_kernel.ops.gemm import prepare_row_parallel_weight

    monkeypatch.setattr(xllm_kernel, "rms_norm", lambda x, w, eps: F.rms_norm(x, (x.shape[-1],), w, eps))
    monkeypatch.setattr(xllm_kernel, "prepare_row_parallel_weight", prepare_row_parallel_weight)

    def conv(
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        q_cu_seq_lens: list[int] | torch.Tensor,
        state_indices: list[int] | torch.Tensor,
        has_initial_state: list[int] | None = None,
    ) -> torch.Tensor:
        if isinstance(state_indices, torch.Tensor):
            weight = weight.t()
            state_indices = state_indices.tolist()
        output = torch.zeros_like(x)
        for index, slot in enumerate(state_indices):
            if slot == -1:
                continue
            cache = conv_state[slot]
            if has_initial_state is not None and not has_initial_state[index]:
                cache = torch.zeros_like(cache)
            for token_index in range(q_cu_seq_lens[index], q_cu_seq_lens[index + 1]):
                window = torch.cat((cache, x[token_index : token_index + 1]))
                output[token_index] = F.silu((window * weight).sum(0))
                cache = window[1:]
            conv_state[slot].copy_(cache)
        return output

    def recurrent(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        *,
        initial_state: torch.Tensor,
        q_cu_seq_lens: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = torch.zeros_like(v)
        for sequence, slot in enumerate(ssm_state_indices.tolist()):
            start, end = q_cu_seq_lens[sequence : sequence + 2].tolist()
            if start == end:
                continue
            assert slot >= 0
            result, state = _delta_reference(
                q[start:end],
                k[start:end],
                v[start:end],
                gate[start:end],
                beta[start:end],
                initial_state[slot],
                a_log,
                dt_bias,
            )
            output[start:end] = result
            initial_state[slot].copy_(state)
        return output, initial_state

    def chunk(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        *,
        initial_state: torch.Tensor,
        q_cu_seq_lens: list[int],
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs: list[torch.Tensor] = []
        states: list[torch.Tensor] = []
        for sequence, (start, end) in enumerate(pairwise(q_cu_seq_lens)):
            result, state = _delta_reference(
                q[0, start:end],
                k[0, start:end],
                v[0, start:end],
                gate[0, start:end],
                beta[0, start:end],
                initial_state[sequence],
                a_log,
                dt_bias,
            )
            outputs.append(result)
            states.append(state)
        return torch.cat(outputs).unsqueeze(0), torch.stack(states)

    monkeypatch.setattr(kda_module, "causal_conv1d_prefill", conv)
    monkeypatch.setattr(kda_module, "recurrent_kda", recurrent)
    monkeypatch.setattr(kda_module, "chunk_kda_fwd", chunk)
    monkeypatch.setattr(kda_module, "causal_conv1d_update_v2", conv)

    return KimiK3ForConditionalGeneration(_config(), {}, torch.device("cpu"))


def _config() -> dict:
    return {
        "dtype": "float32",
        "text_config": {
            "hidden_size": 12,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 16,
            "vocab_size": 32,
            "q_lora_rank": 4,
            "kv_lora_rank": 4,
            "qk_nope_head_dim": 4,
            "qk_rope_head_dim": 4,
            "v_head_dim": 4,
            "first_k_dense_replace": 2,
            "num_experts": 4,
            "num_experts_per_token": 2,
            "moe_intermediate_size": 8,
            "routed_expert_hidden_size": 8,
            "linear_attn_config": {
                "num_heads": 4,
                "head_dim": 4,
                "short_conv_kernel_size": 4,
                "use_full_rank_gate": True,
                "kda_layers": [1],
                "full_attn_layers": [2],
            },
        },
        "vision_config": {
            "patch_size": 2,
            "vt_hidden_size": 4,
            "vt_intermediate_size": 8,
            "vt_num_attention_heads": 2,
            "vt_num_hidden_layers": 1,
            "qkv_hidden_size": 8,
            "init_pos_emb_height": 2,
            "init_pos_emb_width": 2,
            "init_pos_emb_time": 2,
        },
    }


def _weights(model: KimiK3ForConditionalGeneration) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(421)
    values = {
        name.removeprefix("vision_model."): torch.randn(parameter.shape, generator=generator) * 0.1
        for name, parameter in model.named_parameters()
    }
    for layer_id, layer in enumerate(model.model.layers):
        prefix = f"model.layers.{layer_id}."
        attn = prefix + "self_attn."
        if layer_id + 1 in model.cfg.linear_attn_config["kda_layers"]:
            for name in ("A_log", "dt_bias", "f_b_proj.weight"):
                values[attn + name] = values.pop(attn + "forget_gate." + name)
            values[attn + "o_norm.weight"] = values.pop(attn + "o_norm_weight")
            values[attn + "A_log"] = F.pad(values[attn + "A_log"], (0, 4))
            kda = layer.self_attn
            for projection, part in zip("qkv", values.pop(attn + "qkv_proj.weight").chunk(3), strict=True):
                values[f"{attn}{projection}_proj.weight"] = part
                weight = torch.randn(kda.qkv_dim, kda.conv_size, generator=generator) * 0.15
                values[f"{attn}{projection}_conv1d.weight"] = weight if projection == "k" else weight.unsqueeze(1)
        else:
            fused = values.pop(attn + "qkv_a_proj.weight")
            values[attn + "q_a_proj.weight"] = fused[: model.cfg.q_lora_rank]
            values[attn + "kv_a_proj_with_mqa.weight"] = fused[model.cfg.q_lora_rank :]
        gate_up = values.pop(prefix + "mlp.gate_up_proj.weight")
        values[prefix + "mlp.gate_proj.weight"], values[prefix + "mlp.up_proj.weight"] = gate_up.chunk(2)
    return values


@pytest.fixture
def backend() -> AttentionBackend:
    kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def execute_mla_prefill(
        query: torch.Tensor,
        k_nope: torch.Tensor,
        value: torch.Tensor,
        k_latent: torch.Tensor,
        k_pe: torch.Tensor,
        layer: KimiK3MLAAttention,
    ) -> torch.Tensor:
        kv[layer.layer_id] = (k_latent, k_pe)
        key = torch.cat((k_nope, k_pe.expand(-1, layer.num_heads, -1)), dim=-1)
        return F.scaled_dot_product_attention(
            query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1), is_causal=True
        ).transpose(0, 1)

    def execute_mla(
        q: torch.Tensor,
        q_pe: torch.Tensor,
        k: torch.Tensor,
        k_pe: torch.Tensor,
        layer: KimiK3MLAAttention,
        topk: torch.Tensor | None,
    ) -> torch.Tensor:
        prefix, prefix_pe = kv[layer.layer_id]
        k, k_pe = torch.cat((prefix, k)), torch.cat((prefix_pe, k_pe))
        scores = (torch.einsum("thd,shd->hts", q, k) + torch.einsum("thd,shd->hts", q_pe, k_pe)) * layer.scale
        return torch.einsum("hts,shd->thd", scores.softmax(-1), k)

    backend = create_autospec(AttentionBackend, instance=True)
    backend.is_mla = True
    backend.execute_mla_prefill.side_effect = execute_mla_prefill
    backend.execute_mla.side_effect = execute_mla
    return backend


def _metadata(token_count: int, prefill: bool, initial: bool = False, write_slot: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        kv_seq_lens_host_values=[token_count + int(initial or not prefill)],
        q_cu_seq_lens=torch.tensor([0, token_count], dtype=torch.int32),
        q_cu_seq_lens_host_values=[0, token_count],
        linear_state_read_indices=torch.tensor([1]),
        linear_state_indices=torch.tensor([write_slot]),
        has_initial_state=torch.tensor([initial]) if prefill else None,
    )


def _caches(model: KimiK3ForConditionalGeneration) -> list[LayerCache]:
    kda = model.model.layers[0].self_attn
    return [
        LayerCache(
            key=None,
            value=None,
            conv=torch.zeros(3, kda.conv_size + 1, 3 * kda.qkv_dim),
            ssm=torch.zeros(6, kda.num_heads, kda.head_dim, kda.head_dim),
        ),
        LayerCache(None, None),
    ]


@torch.no_grad()
def test_hybrid_checkpoint_and_first_decode_match_full_prefill(
    model: KimiK3ForConditionalGeneration, backend: AttentionBackend
) -> None:
    values = _weights(model)
    shards = [
        StateDict(
            {
                ("language_model." + key if key.startswith(("model.", "lm_head.")) else key): value
                for index, (key, value) in enumerate(values.items())
                if index % 2 == part
            }
        )
        for part in range(2)
    ]
    model.load_weights(shards)
    tokens = torch.tensor([1, 7, 9, 3])
    caches = _caches(model)
    runner = EagerRunner(model.model, backend, tokens.device)
    runner.bind_layer_caches(caches)
    runner.execute(tokens[:3].flip(0), torch.arange(3), _metadata(3, True), model.model.embed_tokens(tokens[:3]))
    decoded = runner.execute(tokens[3:], torch.tensor([3]), _metadata(1, False, True))
    full_caches = _caches(model)
    runner.bind_layer_caches(full_caches)
    full = runner.execute(tokens, torch.arange(4), _metadata(4, True))
    torch.testing.assert_close(decoded, full[-1:], atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(caches[0].conv[1, :3], full_caches[0].conv[1, :3])
    torch.testing.assert_close(caches[0].ssm[2], full_caches[0].ssm[2], atol=2e-5, rtol=2e-4)
    assert torch.count_nonzero(caches[0].ssm[1]) == 0


@torch.no_grad()
def test_prefix_continuation_restores_framework_read_slot(
    model: KimiK3ForConditionalGeneration, backend: AttentionBackend
) -> None:
    model.load_weights([StateDict(_weights(model))])
    layer = model.model.layers[0].self_attn
    hidden = torch.randn(4, 12)
    caches = _caches(model)
    caches[0].ssm[2].fill_(float("nan"))
    with forward_context(ForwardContext(backend, hidden.device, _metadata(2, True), caches)):
        layer(hidden[:2])
    saved = caches[0].ssm[2].clone()
    with forward_context(ForwardContext(backend, hidden.device, _metadata(2, True, True, write_slot=2), caches)):
        continuation = layer(hidden[2:])
    full_caches = _caches(model)
    with forward_context(ForwardContext(backend, hidden.device, _metadata(4, True), full_caches)):
        full = layer(hidden)
    torch.testing.assert_close(continuation, full[2:])
    torch.testing.assert_close(caches[0].ssm[2], saved)
    torch.testing.assert_close(caches[0].ssm[4], full_caches[0].ssm[2])


@torch.no_grad()
@pytest.mark.parametrize("slots", [[0], [1, 0]])
def test_decode_preserves_padding_state(
    model: KimiK3ForConditionalGeneration, backend: AttentionBackend, slots: list[int]
) -> None:
    model.load_weights([StateDict(_weights(model))])
    layer = model.model.layers[0].self_attn
    caches = _caches(model)
    metadata = _StaticAttentionMetadata(
        slot_mapping=torch.zeros(len(slots), dtype=torch.int64),
        q_cu_seq_lens=torch.arange(len(slots) + 1, dtype=torch.int32),
        q_cu_seq_lens_host_values=range(len(slots) + 1),
        linear_state_indices=torch.tensor(slots),
    )
    with forward_context(ForwardContext(backend, torch.device("cpu"), metadata, caches)):
        layer(torch.randn(len(slots), 12))
    assert torch.count_nonzero(caches[0].conv[0]) == 0
    assert torch.count_nonzero(caches[0].ssm[0]) == 0


@torch.no_grad()
def test_item_masks_preserve_video_before_image_order(model: KimiK3ForConditionalGeneration) -> None:
    tokens = torch.tensor([3, 3, 3])
    text = model.model.get_parameter("embed_tokens.weight")[3:4].fill_(5)
    image = torch.full_like(text, 14.0)
    video = torch.full_like(text, 27.0)
    merged = model.get_input_embeddings(
        tokens,
        image,
        video,
        image_mask=torch.tensor([False, True, False]),
        video_mask=torch.tensor([True, False, False]),
    ).input_embedding
    torch.testing.assert_close(merged, torch.cat((video, image, text)))

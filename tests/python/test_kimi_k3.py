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

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from xllm.python.attention.backend import LayerCache
from xllm.python.model_executor.forward_context import AclGraphExecutionState, ForwardContext, forward_context
from xllm.python.model_executor.runners.acl_graph import StaticGraphAttentionMetadata as _StaticAttentionMetadata
from xllm.python.models import kimi_k3_kda as kda_module
from xllm.python.models.base import PyModelBase
from xllm.python.models.kimi_k3 import KimiK3ForCausalLM, KimiK3ForConditionalGeneration
from xllm.python.models.kimi_k3_moe import (
    GroupedTopKRouter,
    MoERouterConfig,
    MoETokenDispatchInput,
    NativeTokenDispatcher,
    SituAndMul,
)


def _checkpoint(quantized: bool) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(41)
    shapes = {
        "q_proj.weight": (16, 12),
        "k_proj.weight": (16, 12),
        "v_proj.weight": (16, 12),
        "g_proj.weight": (16, 12),
        "b_proj.weight": (4, 12),
        "f_a_proj.weight": (4, 12),
        "f_b_proj.weight": (16, 4),
        "o_proj.weight": (12, 16),
        "q_conv1d.weight": (16, 1, 4),
        "k_conv1d.weight": (16, 4),
        "v_conv1d.weight": (16, 1, 4),
        "A_log": (8,),
        "dt_bias": (16,),
        "o_norm.weight": (4,),
    }
    values = {name: torch.randn(shape, generator=generator) * 0.15 for name, shape in shapes.items()}
    if quantized:
        for name in ("q_proj", "k_proj", "v_proj"):
            values[f"{name}.weight"] = torch.randint(-50, 51, (16, 12), generator=generator, dtype=torch.int8)
            values[f"{name}.weight_scale"] = torch.rand(16, generator=generator) * 0.01 + 0.001
            values[f"{name}.weight_offset"] = torch.zeros(16, 1)
    return values


@pytest.fixture
def linear_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python import kernels
    from xllm.python.kernels_npu.linear import prepare_quant_weight, prepare_row_parallel_weight

    def dynamic_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = x.float().abs().amax(-1).clamp_min(1e-12) / 127
        return (x.float() / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8), scale

    def quant_matmul(
        x: torch.Tensor,
        weight: torch.Tensor,
        transpose: bool,
        scale: torch.Tensor,
        offset: object,
        pertoken: torch.Tensor,
        bias: object,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        matrix = weight.t() if transpose else weight
        return ((x.int() @ matrix.int()).float() * scale * pertoken.unsqueeze(-1)).to(dtype)

    monkeypatch.setattr(
        kernels, "rms_norm", lambda x, w, eps: torch.nn.functional.rms_norm(x, (x.shape[-1],), w, eps), raising=False
    )
    monkeypatch.setattr(
        kda_module,
        "l2_norm",
        lambda x, eps: (x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + eps)).to(x.dtype),
    )
    monkeypatch.setattr(kernels, "prepare_quant_weight", prepare_quant_weight, raising=False)
    monkeypatch.setattr(kernels, "prepare_row_parallel_weight", prepare_row_parallel_weight, raising=False)
    monkeypatch.setattr(kernels, "dynamic_quant", dynamic_quant, raising=False)
    monkeypatch.setattr(kernels, "quant_matmul", quant_matmul, raising=False)


def _delta_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    outputs: list[torch.Tensor] = []
    for row in range(q.shape[0]):
        query = F.normalize(q[row].float(), dim=-1, eps=1e-6) * scale
        key = F.normalize(k[row].float(), dim=-1, eps=1e-6)
        decay = (-a_log.exp().unsqueeze(-1) * F.softplus(gate[row].float() + dt_bias.view_as(key))).exp()
        state = state * decay.unsqueeze(-2)
        prediction = (state * key.unsqueeze(-2)).sum(-1)
        residual = (v[row].float() - prediction) * beta[row].unsqueeze(-1)
        state = state + residual.unsqueeze(-1) * key.unsqueeze(-2)
        outputs.append((state * query.unsqueeze(-2)).sum(-1))
    output = torch.stack(outputs) if outputs else v.new_empty(v.shape)
    return output, state


@pytest.fixture
def cpu_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install isolated numerical oracles with the production FLA signatures."""

    def conv(
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        conv_state: torch.Tensor,
        state_indices: list[int],
        has_initial_state: list[int],
        query_start_loc: list[int],
        **kwargs: object,
    ) -> torch.Tensor:
        output = torch.zeros_like(x)
        for index, slot in enumerate(state_indices):
            if slot < 0:
                continue
            cache = conv_state[slot].clone() if has_initial_state[index] else torch.zeros_like(conv_state[slot])
            for row in range(query_start_loc[index], query_start_loc[index + 1]):
                window = torch.cat((cache, x[row : row + 1]))
                output[row] = F.silu((window * weight).sum(0))
                cache = window[1:]
            conv_state[slot].copy_(cache)
        return output

    def conv_update(x, weight, conv_state, *, state_indices, query_start_loc, pad_slot_id):
        state = conv_state.transpose(1, 2)
        slots, pad_slot = state_indices, pad_slot_id
        output = torch.zeros_like(x)
        for row, slot in enumerate(slots.tolist()):
            if slot == pad_slot:
                continue
            window = torch.cat((state[slot].t(), x[row : row + 1]))
            output[row] = F.silu((window * weight.t()).sum(0))
            state[slot].copy_(window[1:].t())
        return output

    def recurrent(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        *,
        initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert q.ndim == 3 and kwargs["state_v_first"]
        output = torch.zeros_like(v)
        for sequence, slot in enumerate(ssm_state_indices.tolist()):
            start, end = cu_seqlens[sequence : sequence + 2].tolist()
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
                scale,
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
        scale: float,
        *,
        initial_state: torch.Tensor,
        cu_seqlens: list[int],
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert q.ndim == 4 and kwargs["state_v_first"]
        outputs: list[torch.Tensor] = []
        states: list[torch.Tensor] = []
        for sequence, (start, end) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
            result, state = _delta_reference(
                q[0, start:end],
                k[0, start:end],
                v[0, start:end],
                gate[0, start:end],
                beta[0, start:end],
                initial_state[sequence],
                a_log,
                dt_bias,
                scale,
            )
            outputs.append(result)
            states.append(state)
        return torch.cat(outputs).unsqueeze(0), torch.stack(states)

    monkeypatch.setattr(kda_module, "causal_conv1d_prefill", conv)
    monkeypatch.setattr(kda_module, "recurrent_kda", recurrent)
    monkeypatch.setattr(kda_module, "chunk_kda_fwd", chunk)
    monkeypatch.setattr(kda_module, "causal_conv1d_update_v2", conv_update)


def _config() -> dict:
    return {
        "device": "cpu",
        "dtype": "float32",
        "tp_size": 1,
        "text_config": {
            "hidden_size": 12,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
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
            "merge_kernel_size": [2, 2],
            "mm_hidden_size": 4,
            "text_hidden_size": 12,
        },
    }


class _StateDict:
    def __init__(self, values: dict[str, torch.Tensor]) -> None:
        self.values = values

    def has(self, name: str) -> bool:
        return name in self.values

    def get_tensor(self, name: str) -> torch.Tensor:
        return self.values[name]

    def keys(self) -> list[str]:
        return list(self.values)


def _weights(model: KimiK3ForCausalLM) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(421)
    values = {
        name: torch.randn(parameter.shape, generator=generator) * 0.1 for name, parameter in model.named_parameters()
    }
    for layer_id, layer in enumerate(model.model.layers):
        prefix = f"model.layers.{layer_id}."
        attn = prefix + "self_attn."
        if layer.is_kda:
            for name in list(values):
                if name.startswith(attn):
                    del values[name]
            values.update({attn + name: value for name, value in _checkpoint(False).items()})
        else:
            fused = values.pop(attn + "qkv_a_proj.weight")
            values[attn + "q_a_proj.weight"] = fused[:4]
            values[attn + "kv_a_proj_with_mqa.weight"] = fused[4:]
        gate_up = values.pop(prefix + "mlp.gate_up_proj.weight")
        values[prefix + "mlp.gate_proj.weight"], values[prefix + "mlp.up_proj.weight"] = gate_up.chunk(2)
    return values


class _AbsorbedMLAOracle:
    """Paged attention oracle; projection/loading stays in the real model."""

    def __init__(self) -> None:
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def execute_mla(
        self,
        q: torch.Tensor,
        q_pe: torch.Tensor,
        k: torch.Tensor,
        k_pe: torch.Tensor,
        layer: object,
        topk: object,
        unabsorbed_prefill: object = None,
    ) -> torch.Tensor:
        old = self.kv.get(layer.layer_id)
        history = 0 if old is None else old[0].shape[0]
        if old is not None:
            k, k_pe = torch.cat((old[0], k)), torch.cat((old[1], k_pe))
        self.kv[layer.layer_id] = (k.clone(), k_pe.clone())
        scores = (torch.einsum("thd,shd->hts", q, k) + torch.einsum("thd,shd->hts", q_pe, k_pe)) * layer.scale
        allowed = torch.arange(k.shape[0])[None, :] <= history + torch.arange(q.shape[0])[:, None]
        scores.masked_fill_(~allowed, float("-inf"))
        output = torch.einsum("hts,shd->thd", scores.softmax(-1), k)
        if unabsorbed_prefill is not None:
            return torch.einsum("hts,shd->thd", scores.softmax(-1), unabsorbed_prefill.value)
        return output


def _context(
    backend: _AbsorbedMLAOracle,
    caches: list[LayerCache],
    rows: int,
    prefill: bool,
    initial: bool = False,
    read_slot: int = 1,
    write_slot: int = 1,
) -> ForwardContext:
    metadata = SimpleNamespace(
        is_prefill=prefill,
        is_chunked_prefill=False,
        is_spec_verify=False,
        q_cu_seq_lens=torch.tensor([0, rows], dtype=torch.int32),
        q_cu_seq_lens_host_values=[0, rows],
        linear_state_indices=torch.tensor([write_slot]),
        linear_state_read_indices=torch.tensor([read_slot]),
        linear_state_write_indices=torch.tensor([write_slot]),
        has_initial_state=torch.tensor([initial]),
    )
    return ForwardContext(backend, torch.device("cpu"), metadata, caches)


def _caches(model: KimiK3ForCausalLM) -> list[LayerCache]:
    kda = model.model.layers[0].self_attn.kda
    # Larger conv/checkpoint capacity is the framework allocation contract.
    return [
        LayerCache(
            key=None,
            value=None,
            conv=torch.zeros(3, kda.conv_size + 1, 3 * kda.local_projection_size),
            ssm=torch.zeros(6, *kda.recurrent_state_shape()),
        ),
        LayerCache(None, None),
    ]


@pytest.mark.usefixtures("cpu_kernels", "linear_kernels")
def test_hybrid_checkpoint_and_first_decode_match_full_prefill() -> None:
    model = KimiK3ForCausalLM(_config())
    values = _weights(model)
    # Explicitly distribute names across two checkpoint shards.
    shards = [
        _StateDict(
            {"language_model." + key: value for index, (key, value) in enumerate(values.items()) if index % 2 == part}
        )
        for part in range(2)
    ]
    loaded = model.load_weights(shards, 0, 1)
    assert "model.layers.0.self_attn.q_conv1d.weight" in loaded
    assert "model.layers.1.self_attn.kv_b_proj.weight" in loaded
    tokens = torch.tensor([1, 7, 9, 3])
    caches = _caches(model)
    backend = _AbsorbedMLAOracle()
    with torch.no_grad(), forward_context(_context(backend, caches, 3, True)):
        model(tokens[:3], torch.arange(3))
    with torch.no_grad(), forward_context(_context(backend, caches, 1, False, True)):
        decoded = model(tokens[3:], torch.tensor([3]))
    full_caches = _caches(model)
    with torch.no_grad(), forward_context(_context(_AbsorbedMLAOracle(), full_caches, 4, True)):
        full = model(tokens, torch.arange(4))
    torch.testing.assert_close(decoded, full[-1:], atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(caches[0].conv[1, :3], full_caches[0].conv[1, :3])
    torch.testing.assert_close(caches[0].ssm[2], full_caches[0].ssm[2], atol=2e-5, rtol=2e-4)
    assert torch.count_nonzero(caches[0].ssm[1]) == 0


@pytest.mark.usefixtures("cpu_kernels", "linear_kernels")
def test_prefix_continuation_restores_framework_read_slot() -> None:
    model = KimiK3ForCausalLM(_config())
    model.load_weights([_StateDict(_weights(model))], 0, 1)
    layer = model.model.layers[0].self_attn
    hidden = torch.randn(4, 12)
    caches = _caches(model)
    with torch.no_grad(), forward_context(_context(_AbsorbedMLAOracle(), caches, 2, True)):
        layer(hidden[:2], torch.arange(2))
    saved = caches[0].ssm[2].clone()
    with torch.no_grad(), forward_context(_context(_AbsorbedMLAOracle(), caches, 2, True, True, 1, 2)):
        continuation = layer(hidden[2:], torch.arange(2, 4))
    full_caches = _caches(model)
    with torch.no_grad(), forward_context(_context(_AbsorbedMLAOracle(), full_caches, 4, True)):
        full = layer(hidden, torch.arange(4))
    torch.testing.assert_close(continuation, full[2:])
    torch.testing.assert_close(caches[0].ssm[2], saved)
    torch.testing.assert_close(caches[0].ssm[4], full_caches[0].ssm[2])


@pytest.mark.usefixtures("cpu_kernels", "linear_kernels")
def test_graph_decode_uses_framework_buckets_and_preserves_padding_state() -> None:
    model = KimiK3ForCausalLM(_config())
    model.load_weights([_StateDict(_weights(model))], 0, 1)
    layer = model.model.layers[0].self_attn
    caches = _caches(model)
    metadata = _StaticAttentionMetadata(
        slot_mapping=torch.zeros(2, dtype=torch.int64),
        q_cu_seq_lens=None,
        q_cu_seq_lens_host_values=(0, 1, 2),
        linear_state_indices=torch.tensor([1, 0]),
        has_initial_state=torch.tensor([True, False]),
    )
    assert metadata.q_cu_seq_lens is None
    context = ForwardContext(
        _AbsorbedMLAOracle(),
        torch.device("cpu"),
        metadata,
        caches,
        execution_state=AclGraphExecutionState(persistent_buffers={}),
    )
    with torch.no_grad(), forward_context(context):
        output = layer(torch.randn(2, 12), torch.zeros(2, dtype=torch.int64))
    assert output.shape == (2, 12)
    assert torch.count_nonzero(caches[0].conv[0]) == 0
    assert torch.count_nonzero(caches[0].ssm[0]) == 0
    assert ("KIMI_KDA_DECODE_CU_SEQLENS", 2) in context.execution_state.persistent_buffers


@pytest.mark.parametrize("ep_size", [1, 4, 64])
@pytest.mark.parametrize("tokens", [1, 7])
def test_partitioned_routing_and_situ_match_token_reference(ep_size: int, tokens: int) -> None:
    torch.manual_seed(20261009)
    num_experts, hidden_size, intermediate, top_k = 896, 8, 8, 4
    hidden = torch.randn(tokens, hidden_size)
    gate = torch.randn(num_experts, hidden_size)
    w13 = torch.randn(num_experts, 2 * intermediate, hidden_size) * 0.1
    w2 = torch.randn(num_experts, hidden_size, intermediate) * 0.1
    bias = torch.randn(num_experts) * 0.1
    config = MoERouterConfig(num_experts, top_k, "sigmoid", True, 2.5, True, 8, 2)
    router = GroupedTopKRouter(config)
    routing = router.select_experts(hidden, hidden @ gate.t(), bias)
    activation = SituAndMul(4.0, 25.0)

    # Independent token-major reference: bias affects selection only.
    scores = torch.sigmoid(hidden @ gate.t())
    torch.testing.assert_close(
        routing.topk_weights,
        scores.gather(1, routing.topk_ids.long())
        / scores.gather(1, routing.topk_ids.long()).sum(1, keepdim=True)
        * 2.5,
    )
    reference = torch.zeros_like(hidden)
    for token in range(tokens):
        for route in range(top_k):
            expert = int(routing.topk_ids[token, route])
            gate_up = hidden[token] @ w13[expert].t()
            g, u = gate_up.chunk(2)
            value = (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(u / 25.0))
            reference[token] += routing.topk_weights[token, route] * (value @ w2[expert].t())

    combined = torch.zeros_like(hidden)
    local_experts = num_experts // ep_size
    owners_without_tokens = 0
    routed_rows = 0
    for owner in range(ep_size):
        first = owner * local_experts
        dispatcher = NativeTokenDispatcher(num_experts, first, local_experts)
        dispatch = dispatcher.token_dispatch(MoETokenDispatchInput(hidden, routing))
        assert dispatch.group_list.shape == (local_experts,)
        assert int(dispatch.group_list.sum()) == dispatch.hidden_states.shape[0]
        owners_without_tokens += int(dispatch.hidden_states.shape[0] == 0)
        routed_rows += dispatch.hidden_states.shape[0]
        outputs = []
        start = 0
        for local, count in enumerate(dispatch.group_list.tolist()):
            expert = first + local
            rows = dispatch.hidden_states[start : start + count]
            if count:
                outputs.append(activation(rows @ w13[expert].t()) @ w2[expert].t())
            start += count
        partial = torch.cat(outputs) if outputs else hidden.new_empty((0, hidden_size))
        combined += dispatcher.token_combine(partial, dispatch.combine_metadata)
    assert routed_rows == tokens * top_k
    if ep_size == 64:
        assert owners_without_tokens >= ep_size - tokens * top_k
    torch.testing.assert_close(combined, reference, rtol=1e-5, atol=1e-6)


class _TextModel(PyModelBase):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 8)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)


@pytest.fixture
def vlm() -> KimiK3ForConditionalGeneration:
    config = {
        "device": "cpu",
        "dtype": "float32",
        "vision_config": {
            "patch_size": 2,
            "in_chans": 3,
            "vt_hidden_size": 4,
            "vt_intermediate_size": 8,
            "vt_num_attention_heads": 2,
            "vt_num_hidden_layers": 1,
            "qkv_hidden_size": 8,
            "init_pos_emb_height": 2,
            "init_pos_emb_width": 2,
            "init_pos_emb_time": 2,
            "merge_kernel_size": [2, 2],
            "mm_hidden_size": 4,
            "text_hidden_size": 8,
        },
    }
    model = KimiK3ForConditionalGeneration(config, {}, torch.device("cpu"), language_model=_TextModel())
    for parameter in model.parameters():
        nn.init.uniform_(parameter, -0.1, 0.1)
    return model


def test_item_masks_preserve_video_before_image_order(vlm: KimiK3ForConditionalGeneration) -> None:
    tokens = torch.tensor([3, 3, 3])
    image = torch.full((1, 8), 14.0)
    video = torch.full((1, 8), 27.0)
    text = vlm.language_model.get_input_embeddings(tokens)
    merged = vlm.get_input_embeddings(
        tokens,
        image,
        video,
        image_mask=torch.tensor([False, True, False]),
        video_mask=torch.tensor([True, False, False]),
    ).input_embedding
    torch.testing.assert_close(merged[0], video[0])
    torch.testing.assert_close(merged[1], image[0])
    torch.testing.assert_close(merged[2], text[2])

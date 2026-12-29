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

"""Prepare native ComfyUI T2VA components from a local MiniMax-H3 release."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file


def _text_encoder(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    # H3 uses unnormalized Qwen3-VL features after the first 50 decoder layers.
    result = {}
    for key, value in state.items():
        if key.startswith("model.visual."):
            result[key.removeprefix("model.")] = value
        elif key.startswith("model.language_model."):
            name = key.removeprefix("model.language_model.")
            if name == "embed_tokens.weight" or (name.startswith("layers.") and int(name.split(".")[1]) < 50):
                result[f"model.{name}"] = value
    return result


def _video_decoder(state: dict[str, torch.Tensor], config: dict[str, Any]) -> dict[str, torch.Tensor]:
    # T2VA needs only the decoder. ComfyUI interleaves q/k/v inside each head.
    result = {}
    head_dim = config["decoder_attention_head_dim"]
    for key, value in state.items():
        if not key.startswith(("decoder.", "post_quant_conv.")):
            continue
        if ".attn.to_k." in key or ".attn.to_v." in key:
            continue
        if ".attn.to_q." in key:
            projections = [state[key.replace(".to_q.", f".to_{part}.")].unflatten(0, (-1, head_dim)) for part in "qkv"]
            value = torch.stack(projections, dim=1).flatten(0, 2)
            key = key.replace(".to_q.", ".to_qkv.")
        elif ".ff.net.0.proj." in key:
            up, gate = value.chunk(2)
            value = torch.cat((gate, up))
            key = key.replace(".ff.net.0.proj.", ".ff.w1.")
        key = key.replace(".ff.net.2.", ".ff.w2.").replace(".attn.to_out.0.", ".attn.to_out.")
        result[key.replace("decoder.proj_in.", "decoder.x_embedder.")] = value
    # Native ComfyUI retains this unused training buffer in the decoder state.
    result["decoder.mask_token"] = state["decoder.register_tokens"].new_zeros(
        (1, 1, state["decoder.register_tokens"].shape[-1])
    )
    return result


def _audio_vae(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    result = {}
    for key, value in state.items():
        if key.endswith(".weight_g"):
            continue
        if key.endswith(".weight_v"):
            key = key.removesuffix("_v")
            norm = torch.linalg.vector_norm(value, dim=tuple(range(1, value.ndim)), keepdim=True)
            value = value * (state[f"{key}_g"] / norm)
        result[key] = value
    return result


def _native_dit(state: dict[str, torch.Tensor], config: dict[str, Any]) -> dict[str, torch.Tensor]:
    names = {
        "proj_in": "video_patch_proj",
        "audio_proj_in": "audio_patch_proj",
        "context_embedder": "condition_proj",
        "time_embedder.linear_1": "time_embedder.proj_in",
        "time_embedder.linear_2": "time_embedder.proj_out",
        "token_refiner.refiner_blocks": "token_refiner.blocks",
        "transformer_blocks": "blocks",
        "norm_out.norm": "final_layer.norm",
        "norm_out.linear": "final_layer.adaln_proj.linear",
        "proj_out": "final_layer.video_out",
        "audio_proj_out": "final_layer.audio_out",
    }
    n = config["rope_freq_dim"]
    result = {"rope.inv_freq": 1 / (config["rope_theta"] ** (torch.arange(n, dtype=torch.float32) / n))}
    for key, value in state.items():
        # Unlike the VAE, native DiT concatenates complete projections.
        if ".attn.to_k." in key or ".attn.to_v." in key:
            continue
        if ".attn.to_q." in key:
            value = torch.cat([state[key.replace(".to_q.", f".to_{part}.")] for part in "qkv"])
            key = key.replace(".to_q.", ".qkv_proj.")
        elif ".ff.net.0.proj." in key:
            up, gate = value.chunk(2)
            value = torch.cat((gate, up))
            key = key.replace(".ff.net.0.proj.", ".mlp.fc1.")
        for prefix, target in names.items():
            if key.startswith(prefix + "."):
                key = target + key[len(prefix) :]
                break
        key = key.replace(".attn.norm_q.", ".attn.q_norm.").replace(".attn.norm_k.", ".attn.k_norm.")
        result[key.replace(".attn.to_out.0.", ".attn.out_proj.").replace(".ff.net.2.", ".mlp.fc2.")] = value
    return result


def convert_component(
    component: str, state: dict[str, torch.Tensor], config: dict[str, Any]
) -> dict[str, torch.Tensor]:
    if component == "transformer":
        return _native_dit(state, config)
    if component == "text_encoder":
        return _text_encoder(state)
    result = _video_decoder(state, config) if component == "vae" else _audio_vae(state)
    for key in ("latents_mean", "latents_std"):
        result[key] = torch.tensor(config[key], dtype=torch.float32)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native-dit", action="store_true", help="Also export the baseline for ComfyUI UNETLoader")
    args = parser.parse_args()
    targets = {
        "text_encoder": "text_encoders/minimax_h3_text_encoder.safetensors",
        "vae": "vae/minimax_h3_video_vae.safetensors",
        "audio_vae": "vae/minimax_h3_audio_vae.safetensors",
    }
    if args.native_dit:
        targets["transformer"] = "diffusion_models/minimax_h3.safetensors"
    for filename in targets.values():
        if (args.output / filename).exists():
            raise FileExistsError(args.output / filename)
    for component, filename in targets.items():
        path = args.source / component
        target = args.output / filename
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        index = next(path.glob("*.safetensors.index.json"), None)
        if index is None:
            state = load_file(path / "diffusion_pytorch_model.safetensors")
        else:
            mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            state = {}
            for name in sorted(set(mapping.values())):
                state.update(load_file(path / name))
            if not mapping or state.keys() != mapping.keys():
                raise ValueError(f"Incomplete checkpoint: {index}")
        target.parent.mkdir(parents=True, exist_ok=True)
        save_file(convert_component(component, state, config), target)
        del state


if __name__ == "__main__":
    main()

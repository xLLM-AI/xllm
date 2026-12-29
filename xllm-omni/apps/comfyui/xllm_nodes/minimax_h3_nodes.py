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

"""ComfyUI nodes for MiniMax-H3 text-to-video generation with audio."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import MethodType
from typing import TYPE_CHECKING, Any

import folder_paths
from comfy_api.latest import io

from .client import XLLMServer
from .execution import generate_video
from .minimax_h3 import H3Conditioning, build_parameters
from .server import SERVER

if TYPE_CHECKING:
    import torch
    from comfy.sd import CLIP

_CONDITIONING = io.Custom("XLLM_H3_CONDITIONING")


class XLLMH3TextEncode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="XLLMH3TextEncode",
            display_name="xLLM MiniMax-H3 Text Encode",
            category="xLLM/conditioning",
            description="Use CLIPLoader with type minimax and matching H3 text-encoder weights.",
            inputs=[io.Clip.Input("clip"), io.String.Input("prompt", multiline=True)],
            outputs=[_CONDITIONING.Output()],
        )

    @classmethod
    def execute(cls, clip: CLIP, prompt: str) -> io.NodeOutput:
        tokens = clip.tokenize(prompt)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        return io.NodeOutput(H3Conditioning.from_comfy(prompt, conditioning))


class XLLMH3ConditioningLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        files = sorted(path.name for path in Path(folder_paths.get_input_directory()).glob("*.pt"))
        return io.Schema(
            node_id="XLLMH3ConditioningLoader",
            display_name="xLLM MiniMax-H3 Conditioning Loader",
            category="xLLM/conditioning",
            description="Load a trusted H3 conditioning.pt containing prompt, prompt_embed and prompt_token_tags.",
            inputs=[io.Combo.Input("filename", options=files)],
            outputs=[_CONDITIONING.Output()],
        )

    @classmethod
    def execute(cls, filename: str) -> io.NodeOutput:
        return io.NodeOutput(H3Conditioning.from_file(Path(folder_paths.get_input_directory()) / filename))

    @classmethod
    def fingerprint_inputs(cls, filename: str) -> str:
        path = Path(folder_paths.get_input_directory()) / filename
        return hashlib.sha256(path.read_bytes()).hexdigest()


class XLLMH3Generate(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="XLLMH3Generate",
            display_name="xLLM Generate MiniMax-H3",
            category="xLLM",
            description="Generate one video with audio on a running xLLM Python H3 server. Cancel stops waiting; "
            "the server may finish the running generation. Results use ComfyUI caching; change seed to regenerate.",
            inputs=[
                SERVER.Input("server"),
                _CONDITIONING.Input("conditioning"),
                io.Int.Input("width", default=1344, min=1),
                io.Int.Input("height", default=768, min=1),
                io.Int.Input("num_frames", default=124, min=1),
                io.Float.Input("fps", default=24.0, min=0.01),
                io.Int.Input("steps", default=50, min=1, max=1000),
                io.Int.Input("seed", default=42, min=0, max=2**63 - 1, control_after_generate=True),
            ],
            outputs=[io.Video.Output(), io.String.Output(display_name="metadata")],
        )

    @classmethod
    def execute(
        cls,
        server: XLLMServer,
        conditioning: H3Conditioning,
        width: int,
        height: int,
        num_frames: int,
        fps: float,
        steps: int,
        seed: int,
    ) -> io.NodeOutput:
        parameters = build_parameters(
            width=width, height=height, num_frames=num_frames, fps=fps, steps=steps, seed=seed
        )
        return generate_video(server, inputs=conditioning.to_input(), parameters=parameters)


class XLLMH3Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="XLLMH3Loader",
            display_name="xLLM MiniMax-H3 DiT Loader",
            category="xLLM/integrated",
            inputs=[
                io.String.Input("transformer_dir", tooltip="Local Diffusers MiniMax-H3 transformer directory"),
                io.Int.Input("cpu_offload_blocks", default=16, min=0, max=50, optional=True),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, transformer_dir: str, cpu_offload_blocks: int = 16) -> io.NodeOutput:
        from .h3_dit import load_model

        return io.NodeOutput(load_model(Path(transformer_dir), cpu_offload_blocks))


class XLLMH3VideoVAELoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="XLLMH3VideoVAELoader",
            display_name="xLLM MiniMax-H3 Video VAE Loader",
            category="xLLM/integrated",
            inputs=[io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae"))],
            outputs=[io.Vae.Output()],
        )

    @classmethod
    def execute(cls, vae_name: str) -> io.NodeOutput:
        import torch
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
        from comfy.ops import disable_weight_init
        from nodes import VAELoader

        vae = VAELoader().load_vae(vae_name)[0]
        if not isinstance(vae.first_stage_model, MiniMaxH3VideoVAE):
            raise ValueError("Expected a MiniMax-H3 video VAE")
        module_cast = getattr(torch.nn.Module, "cast_weight", None)
        if getattr(module_cast, "__module__", None) == "torch_npu.utils._module":
            # torch_npu's Module.to and Comfy's RMSNorm share a method name.
            # Keep tensor casting intact and restrict dispatch to this VAE.
            def cast_weight(self: torch.nn.Module, input: Any) -> Any:
                if input is None or isinstance(input, torch.device):
                    return module_cast(self, input)
                return type(self).cast_weight(self, input)

            for layer in vae.first_stage_model.modules():
                if isinstance(layer, disable_weight_init.RMSNorm):
                    layer.cast_weight = MethodType(cast_weight, layer)
        return io.NodeOutput(vae)

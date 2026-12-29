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

"""FLUX.1-dev generation on an xLLM server or with a local DiT."""

from __future__ import annotations

import math
from pathlib import Path

import folder_paths
from comfy_api.latest import io

from ..client import XLLMServer
from ..execution import generate_image
from ..server import SERVER


class XLLMFluxGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="XLLMFluxGenerate",
            display_name="xLLM FLUX.1-dev Generate",
            category="xLLM/FLUX",
            inputs=[
                SERVER.Input("server"),
                io.String.Input("prompt", multiline=True),
                io.Int.Input("width", default=1024, min=16, max=4096, step=16),
                io.Int.Input("height", default=1024, min=16, max=4096, step=16),
                io.Int.Input("steps", default=28, min=1, max=1000),
                io.Float.Input("guidance", default=3.5, min=0.0, max=100.0, step=0.1),
                io.Int.Input("max_sequence_length", default=512, min=1, max=512),
                io.Int.Input("seed", default=42, min=0, max=2**63 - 1, control_after_generate=True),
            ],
            outputs=[io.Image.Output(), io.String.Output(display_name="metadata")],
        )

    @classmethod
    def execute(
        cls,
        server: XLLMServer,
        prompt: str,
        width: int,
        height: int,
        steps: int,
        guidance: float,
        max_sequence_length: int,
        seed: int,
    ) -> io.NodeOutput:
        if not prompt.strip():
            raise ValueError("FLUX.1-dev requires a prompt")
        if width % 16 or height % 16:
            raise ValueError("FLUX.1-dev width and height must be multiples of 16")
        if not math.isfinite(guidance):
            raise ValueError("FLUX.1-dev guidance must be finite")
        return generate_image(
            server,
            inputs={"prompt": prompt},
            parameters={
                "size": f"{width}*{height}",
                "num_inference_steps": steps,
                "guidance_scale": guidance,
                "max_sequence_length": max_sequence_length,
                "seed": seed,
            },
        )


_WEIGHTS = "diffusion_pytorch_model.safetensors"


def transformer_names() -> list[str]:
    return sorted(
        {
            str(Path(name).parent)
            for name in folder_paths.get_filename_list("diffusion_models")
            if Path(name).name == _WEIGHTS or Path(name).match("diffusion_pytorch_model-00001-of-*.safetensors")
        }
    )


def transformer_path(name: str) -> Path:
    if name not in transformer_names():
        raise ValueError(f"Unknown diffusion_models transformer: {name}")
    config = folder_paths.get_full_path_or_raise("diffusion_models", str(Path(name) / "config.json"))
    return Path(config).parent


class XLLMFluxLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="XLLMFluxLoader",
            display_name="xLLM FLUX.1-dev DiT Loader",
            category="xLLM/FLUX",
            inputs=[io.Combo.Input("transformer", options=transformer_names())],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, transformer: str) -> io.NodeOutput:
        from .dit import load_model

        return io.NodeOutput(load_model(transformer_path(transformer)))


NODES = [XLLMFluxGenerate, XLLMFluxLoader]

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

"""ComfyUI nodes for Wan 2.1 and 2.2 image-to-video generation."""

from pathlib import Path

import torch
from comfy_api.latest import io

from ..client import XLLMServer
from ..execution import generate_video
from ..server import SERVER
from .request import build_input, build_parameters


class _WanI2V(io.ComfyNode):
    _version: str
    _width: int
    _height: int
    _flow_shift: float
    _guidance_scale: float

    @classmethod
    def define_schema(cls) -> io.Schema:
        inputs = [
            SERVER.Input("server"),
            io.Image.Input("image"),
            io.String.Input("prompt", multiline=True),
            io.String.Input("negative_prompt", default="", multiline=True, optional=True),
            io.Int.Input("width", default=cls._width, min=16, step=16),
            io.Int.Input("height", default=cls._height, min=16, step=16),
            io.Int.Input("num_frames", default=81, min=1, step=4, tooltip="Wan generates 4n + 1 frames."),
            io.Float.Input("fps", default=16.0, min=0.01),
            io.Int.Input("steps", default=50, min=1, max=1000),
            io.Int.Input("seed", default=42, min=0, max=2**63 - 1, control_after_generate=True),
            io.Float.Input("flow_shift", default=cls._flow_shift, min=0.01, step=0.1),
            io.Float.Input("guidance_scale", default=cls._guidance_scale, step=0.1),
        ]
        if cls._version == "2.2":
            inputs.extend(
                [
                    io.Float.Input(
                        "guidance_scale_2",
                        default=cls._guidance_scale,
                        step=0.1,
                        tooltip="Low-noise CFG. Negative values reuse the high-noise scale.",
                    ),
                    io.Float.Input(
                        "boundary_ratio",
                        default=0.9,
                        min=0.0,
                        max=1.0,
                        step=0.01,
                        tooltip="Switch experts below this fraction of the training timestep range.",
                    ),
                ]
            )
        return io.Schema(
            node_id=cls.__name__,
            display_name=f"xLLM Wan{cls._version} Image to Video",
            category="xLLM",
            inputs=inputs,
            outputs=[io.Video.Output(), io.String.Output(display_name="metadata")],
        )

    @classmethod
    def execute(
        cls,
        server: XLLMServer,
        image: torch.Tensor,
        prompt: str,
        negative_prompt: str = "",
        **settings: int | float,
    ) -> io.NodeOutput:
        parameters = build_parameters(**settings)
        inputs = build_input(image, prompt, negative_prompt)
        return generate_video(server, inputs=inputs, parameters=parameters)


class XLLMWan21I2V(_WanI2V):
    _version = "2.1"
    _width = 1280
    _height = 720
    _flow_shift = 5.0
    _guidance_scale = 5.0


class XLLMWan22I2V(_WanI2V):
    _version = "2.2"
    _width = 832
    _height = 480
    _flow_shift = 3.0
    _guidance_scale = 3.5


class _WanLoader(io.ComfyNode):
    _version: str
    _directory_hint: str

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id=cls.__name__,
            display_name=f"xLLM Wan{cls._version} I2V DiT Loader",
            category="xLLM/integrated",
            inputs=[
                io.String.Input("transformer_dir", tooltip=cls._directory_hint),
                io.Boolean.Input("laser_attention", default=False, optional=True),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def fingerprint_inputs(
        cls, transformer_dir: str | None, laser_attention: bool = False
    ) -> tuple[tuple[str, int, int, int], ...] | float:
        from ..integrated.checkpoint import Checkpoint

        # A directory supplied by an upstream node is unavailable during cache lookup.
        if transformer_dir is None:
            return float("nan")
        directory = Path(transformer_dir)
        checkpoint = Checkpoint(directory)
        files = (directory / "config.json", *sorted(directory.glob("*quant*.json")), *checkpoint.files)
        signature = []
        for path in files:
            stat = path.stat()
            signature.append((path.name, stat.st_ino, stat.st_size, stat.st_mtime_ns))
        return tuple(signature)

    @classmethod
    def execute(cls, transformer_dir: str, laser_attention: bool = False) -> io.NodeOutput:
        from .dit import load_model

        model = load_model(Path(transformer_dir), use_clip=cls._version == "2.1", laser_attention=laser_attention)
        return io.NodeOutput(model)


class XLLMWan21Loader(_WanLoader):
    _version = "2.1"
    _directory_hint = "Wan2.1 I2V 14B Diffusers transformer directory (480P or 720P)"


class XLLMWan22Loader(_WanLoader):
    _version = "2.2"
    _directory_hint = "Wan2.2 I2V A14B Diffusers transformer (high noise) or transformer_2 (low noise) directory"


NODES = [XLLMWan21I2V, XLLMWan22I2V, XLLMWan21Loader, XLLMWan22Loader]

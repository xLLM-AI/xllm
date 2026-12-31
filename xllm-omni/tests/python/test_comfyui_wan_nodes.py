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

"""Run the registered Wan nodes against a local video endpoint on CPU."""

import asyncio
import base64
import json
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

pytestmark = pytest.mark.skipif(
    find_spec("comfy") is None or find_spec("xllm_nodes") is None, reason="requires the standalone ComfyUI environment"
)


def _encoded_video() -> str:
    import av

    buffer = BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=16)
        stream.width, stream.height = 64, 48
        container.mux(stream.encode(av.VideoFrame.from_image(Image.new("RGB", (64, 48)))))
        container.mux(stream.encode())
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@pytest.mark.parametrize("version", ["21", "22"])
def test_wan_node(version: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from comfy.cli_args import args

    # ComfyUI selects the device when its server module is imported.
    monkeypatch.setattr(args, "cpu", True)
    asyncio.run(_run_node(version, tmp_path, monkeypatch))


async def _run_node(version: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import folder_paths
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from comfy_api.latest import InputImpl
    from server import PromptServer
    from xllm_nodes import comfy_entrypoint

    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path))
    monkeypatch.setattr(PromptServer, "instance", SimpleNamespace(loop=asyncio.get_running_loop()), raising=False)
    extension = await comfy_entrypoint()
    nodes = {node.define_schema().node_id: node for node in await extension.get_node_list()}
    workflow = Path(__file__).resolve().parents[2] / "apps/comfyui/workflows" / f"wan{version}_i2v_api.json"
    graph = json.loads(workflow.read_text())
    generation = graph["3"]
    node = nodes[generation["class_type"]]
    schema = node.define_schema()
    assert schema.node_id == f"XLLMWan{version}I2V"
    inputs = generation["inputs"]
    assert {field.id for field in schema.inputs} == set(inputs)
    assert [field.io_type for field in schema.outputs] == ["VIDEO", "STRING"]
    if version == "22":
        inputs.update(guidance_scale=5.0, guidance_scale_2=3.0, boundary_ratio=0.8)

    requests = []

    async def generate(request: web.Request) -> web.Response:
        requests.append(await request.json())
        result = {"video": {"base64": _encoded_video()}, "seed": 42, "num_frames": 1}
        return web.json_response({"id": "wan-test", "model": "test-model", "output": {"results": [result]}})

    app = web.Application()
    app.router.add_post("/v1/video/generation", generate)
    async with TestServer(app) as endpoint:
        connection = graph[inputs["server"][0]]
        connection["inputs"].update(base_url=str(endpoint.make_url("/")), model="test-model", timeout_seconds=10)
        (server,) = nodes[connection["class_type"]].execute(**connection["inputs"]).result
        inputs.update(server=server, image=torch.zeros(1, 48, 64, 3))
        output = await asyncio.to_thread(node.execute, **inputs)

    (payload,) = requests
    assert payload["model"] == "test-model"
    assert payload["input"]["prompt"] == inputs["prompt"]
    assert payload["input"]["negative_prompt"] == inputs["negative_prompt"]
    (source,) = payload["input"]["media_sources"]
    assert source["name"] == source["modality"] == "image"
    parameters = payload["parameters"]
    assert parameters["size"] == f"{inputs['width']}*{inputs['height']}"
    assert parameters["num_inference_steps"] == inputs["steps"]
    assert parameters["output_type"] == "base64" and parameters["num_videos_per_prompt"] == 1
    assert parameters["guidance_scale"] == 5.0
    if version == "22":
        assert parameters["guidance_scale_2"] == 3.0 and parameters["boundary_ratio"] == 0.8
    else:
        assert "guidance_scale_2" not in parameters and "boundary_ratio" not in parameters
    video, metadata = output.result
    assert isinstance(video, InputImpl.VideoFromFile)
    assert video.get_dimensions() == (64, 48) and video.get_frame_count() == 1
    assert json.loads(metadata) == {"request_id": "wan-test", "model": "test-model", "seed": 42, "num_frames": 1}

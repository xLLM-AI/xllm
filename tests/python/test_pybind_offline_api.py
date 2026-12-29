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
# ==============================================================================


import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from xllm_export import LLMMaster, RequestOutput, Status, StatusCode, VLMMaster

from xllm.pybind import llm, vlm
from xllm.pybind.errors import ValidationError
from xllm.pybind.offline import GenerationModel
from xllm.pybind.params import SamplingParams


def test_unified_offline_model_loading(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"model_type":"qwen2_vl"}', encoding="utf-8")
    master = Mock()
    monkeypatch.setattr(llm, "LLMMaster", master)
    model_path = str(tmp_path)
    llm.LLM(model_path, model_impl="python", max_encoder_cache_size=4096, max_processor_cache_items=12)
    automatic = master.call_args.args[0]
    assert automatic.backend == "vlm"
    assert automatic.model_impl == "python"
    assert (automatic.max_encoder_cache_size, automatic.max_processor_cache_items) == (4096, 12)

    llm.LLM(model_path, language_model_only=True)
    assert master.call_args.args[0].backend == "llm"

    llm.LLM(model_path, backend="llm")
    assert master.call_args.args[0].backend == "llm"

    # VLM historically accepts the draft path as its third positional argument.
    vlm.VLM(model_path, "generate", "draft", max_encoder_cache_size=8192)
    legacy = master.call_args.args[0]
    assert VLMMaster is LLMMaster
    assert legacy.backend == "vlm"
    assert legacy.draft_model_path == "draft"
    assert legacy.max_encoder_cache_size == 8192

    with pytest.raises(ValueError, match="unsupported backend"):
        llm.LLM(model_path, backend="unknown")
    with pytest.raises(ValueError, match="language_model_only"):
        llm.LLM(model_path, backend="vlm", language_model_only=True)


@pytest.mark.parametrize("backend", ["llm", "vlm"])
def test_offline_text_preserves_rendered_prompts_and_batch_order(backend: str) -> None:
    master = Mock(spec=LLMMaster)
    model = GenerationModel(master, backend)
    prompts = ["<|im_start|>user\n你好<|im_end|>", "second prompt"]

    def complete() -> None:
        submitted, params, callback = master.handle_batch_request.call_args.args
        assert submitted == prompts
        assert [param.max_tokens for param in params] == [2, 5]
        for index in (1, 0):
            output = RequestOutput()
            output.request_id = str(index)
            callback(index, output)

    master.generate.side_effect = complete
    params = [SamplingParams(max_tokens=n) for n in (2, 5)]
    for inputs in (prompts, [{"prompt": text} for text in prompts]):
        results = model.generate(inputs, params, use_tqdm=False)
        assert [(out.request_id, out.prompt) for out in results] == list(zip(["0", "1"], prompts, strict=True))


def test_offline_mixed_batch_preserves_image_positions() -> None:
    master = Mock(spec=LLMMaster)
    model = GenerationModel(master, "vlm")
    requests = [
        {"prompt": "plain"},
        {"prompt": "<image> describe", "multi_modal_data": {"image": "image.png"}},
    ]

    def complete() -> None:
        prompts, images, _, callback = master.handle_batch_request_with_image_urls.call_args.args
        assert prompts == ["plain", "<image> describe"]
        assert images == [[], ["image.png"]]
        callback(0, RequestOutput())
        callback(1, RequestOutput())

    master.generate.side_effect = complete
    outputs = model.generate(requests, use_tqdm=False)
    assert [output.prompt for output in outputs] == ["plain", "<image> describe"]
    with pytest.raises(ValueError, match="multi_modal_data"):
        GenerationModel(master, "llm").generate(requests, use_tqdm=False)


def test_offline_validation_error_does_not_terminate_the_process() -> None:
    master = Mock(spec=LLMMaster)
    model = GenerationModel(master, "vlm")

    def reject() -> None:
        _, _, callback = master.handle_batch_request.call_args.args
        output = RequestOutput()
        output.status = Status(StatusCode.INVALID_ARGUMENT, "invalid prompt")
        callback(0, output)

    master.generate.side_effect = reject
    with pytest.raises(ValidationError, match="invalid prompt"):
        model.generate("single prompt", use_tqdm=False)
    model.finish()
    model.finish()


@pytest.mark.skipif(not os.getenv("XLLM_OFFLINE_MODEL_PATH"), reason="offline checkpoint not configured")
@pytest.mark.parametrize("model_class", ["LLM", "VLM"])
def test_finish_drains_in_flight_python_callbacks(model_class: str) -> None:
    # Isolate the device runtime and bound a possible GIL deadlock in teardown.
    script = """
import os
import signal
import sys

from xllm import LLM, VLM, RequestParams

received = []
signal.signal(signal.SIGTERM, lambda signum, frame: received.append(signum))

model = {"LLM": LLM, "VLM": VLM}[sys.argv[1]](
    model=os.environ["XLLM_OFFLINE_MODEL_PATH"],
    max_cache_size=1 << 30,
    block_size=128,
    max_tokens_per_batch=2048,
    max_seqs_per_batch=8,
    enable_graph=False,
    enable_prefix_cache=False,
    enable_shm=sys.argv[1] == "VLM",
)
signal.raise_signal(signal.SIGTERM)
assert received == [signal.SIGTERM], received
params = RequestParams()
params.max_tokens = 4
completed = []

def on_output(index, output):
    if output.status is None or output.status.ok:
        completed.append(index)
    return True

model.master.run()
prompts = [f"Tell me about {idx}" for idx in range(16)]
model.master.handle_batch_request(prompts, [params], on_output)
model.finish()
assert sorted(completed) == list(range(len(prompts))), completed
print("callbacks drained")
"""
    # A worker-installed signal handler could terminate the child with status 0.
    result = subprocess.run(
        [sys.executable, "-c", script, model_class], check=True, timeout=300, stdout=subprocess.PIPE, text=True
    )
    assert "callbacks drained" in result.stdout

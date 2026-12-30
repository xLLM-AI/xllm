# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run each configured checkpoint twice on exclusive NPUs with the same server build.

Set XLLM_TEST_SERVER_SHA to the revision used to build the server. For example,
set ASCEND_RT_VISIBLE_DEVICES=0,1 and XLLM_TEST_QWEN38 to
"/models/Qwen3.8-27B --nnodes=2 --backend=llm"
and run python -m pytest -rs tests/npu/test_layered_cache_execution.py.
Use the corresponding XLLM_TEST_<family> for each other checkpoint. The value
accepts xllm serve arguments, including --binary-path for a source build.
Use --junitxml to retain the model, placement and prefix results per run.
DeepSeek grouped VMM requires a single NPU. Kimi K3 requires a registered
kimi_k3 text decoder and its own checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from scripts.logger import logger
from xllm.entrypoints.launch_args import parse_launch_args, server_option

_ROOT = Path(__file__).resolve().parents[2]
_DECODE_STEPS = "num_processing_tokens_total_generated"


@contextmanager
def _serve(args: list[str], devices: list[str], port: int, log_dir: Path) -> Iterator[str]:
    url = f"http://127.0.0.1:{port}"
    command = [sys.executable, str(_ROOT / "launch_server.py"), "serve", *args, f"--log-dir={log_dir}"]
    logger.info("Starting %s with rank logs in %s", shlex.join(command), log_dir)
    processes = []
    try:
        # Worker memory RPC requires exactly one visible NPU per process.
        # Use the launcher's single-device slice for each rank in both modes.
        for rank, device in enumerate(devices):
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=device)
            rank_args = [f"--machine-rank={rank}", f"--port={port + rank}"] if len(devices) > 1 else []
            processes.append(subprocess.Popen([*command, *rank_args], env=env, start_new_session=True))
        deadline = time.monotonic() + 1800
        while True:
            for rank, process in enumerate(processes):
                if process.poll() is not None:
                    pytest.fail(f"Rank {rank} launcher exited with {process.returncode}, see {log_dir}")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except (urllib.error.URLError, TimeoutError):
                pass  # The launcher starts listening after model loading.
            if time.monotonic() >= deadline:
                pytest.fail(f"Server startup timed out, see {log_dir}")
            time.sleep(1)
        yield url
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def _scheduler_stats(url: str) -> dict[str, int]:
    with urllib.request.urlopen(f"{url}/vars/num_*?console=1", timeout=5) as response:
        stats = {}
        for line in response.read().decode().splitlines():
            name, _, value = line.partition(":")
            if name.strip() in ("num_running_requests", "num_used_blocks", _DECODE_STEPS):
                stats[name.strip()] = int(float(value))
        return stats


def _wait_for_release(url: str) -> int:
    deadline = time.monotonic() + 30
    while True:
        stats = _scheduler_stats(url)
        if stats["num_running_requests"] == 0 and stats["num_used_blocks"] == 0:
            return stats[_DECODE_STEPS]
        if time.monotonic() >= deadline:
            pytest.fail(f"Requests or active cache blocks still held: {stats}")
        time.sleep(0.1)


def _chat(url: str, body: dict[str, Any]) -> urllib.request.Request:
    return urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )


def _cancel_decode(url: str, body: dict[str, Any], before: int) -> int:
    # A closed socket alone does not prove cancellation. With min_tokens set,
    # a normal completion needs at least limit - 1 decode steps after prefill.
    limit = 256
    stream = dict(body, stream=True, min_tokens=limit, max_tokens=limit)
    with urllib.request.urlopen(_chat(url, stream), timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                pytest.fail("Stream finished before a generated token was observed")
            frame = json.loads(line[6:])
            if any(choice.get("logprobs") for choice in frame["choices"]):
                active = _scheduler_stats(url)
                assert active["num_running_requests"] == 1
                assert active["num_used_blocks"] > 0
                break
        else:
            pytest.fail("No generated token before the stream ended")
    steps = _wait_for_release(url) - before
    assert 0 <= steps < limit - 1
    return steps


def _generate(url: str, body: dict[str, Any]) -> tuple[list[bytes], int, int]:
    with urllib.request.urlopen(_chat(url, body), timeout=900) as response:
        result = json.load(response)
    usage = result["usage"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    content = result["choices"][0]["logprobs"]["content"]
    tokens = [bytes(entry["bytes"]) for entry in content]
    assert len(tokens) == usage["completion_tokens"] == body["max_tokens"]
    return tokens, usage["prompt_tokens"], cached


@pytest.mark.parametrize(
    "family,model_type,layers",
    [
        ("GLM53", "glm_moe_dsa", 78),
        ("DEEPSEEK_V4_PRO", "deepseek_v4", 61),
        ("DEEPSEEK_V41_FLASH", "deepseek_v41", 40),
        ("QWEN38", "qwen3_5", 64),
        ("KIMI_K3", "kimi_k3", 93),
    ],
)
def test_layered_cache_execution(
    family: str, model_type: str, layers: int, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    key = f"XLLM_TEST_{family}"
    if not os.environ.get(key):
        pytest.skip(f"{key} is unset, no {family} checkpoint run")
    args = shlex.split(os.environ[key])
    options = parse_launch_args(args)
    checkpoint = Path(server_option(options.extra_args, "model", options.config_json))
    config_bytes = (checkpoint / "config.json").read_bytes()
    config = json.loads(config_bytes)
    assert config["model_type"] == model_type
    assert config.get("text_config", config)["num_hidden_layers"] == layers
    record_property("server_sha", os.environ["XLLM_TEST_SERVER_SHA"])
    record_property("backend", "NPU")
    record_property("nnodes", options.args.nnodes)
    record_property("config_sha256", hashlib.sha256(config_bytes).hexdigest())
    record_property("checkpoint", str(checkpoint))
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    ranks = options.args.nnodes
    devices = visible.split(",")[:ranks] if visible else [str(i) for i in range(ranks)]
    assert len(set(devices)) == ranks, f"{family} needs {ranks} distinct NPUs"
    record_property("devices", ",".join(devices))

    # The coarsest V4 Pro partition spans 128 compressed rows of 128 tokens.
    # The other families need at least one complete prefill chunk.
    boundary = 128 * 128 if model_type == "deepseek_v4" else 1024
    # V4.1 also replays the last 128 tokens for the decoder window.
    suffix = 128 if model_type == "deepseek_v41" else 0
    numbers = " 1 2 3 4" * ((boundary + suffix) // 4)
    prompt = f"Remember these numbers:{numbers}\nRepeat the last four numbers."
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "min_tokens": 8,
        "max_tokens": 8,
        "skip_special_tokens": False,
        "logprobs": True,
    }
    args.extend(
        [
            "--model_impl=python",
            "--enable_graph=false",
            "--enable_schedule_overlap=false",
            "--num_speculative_tokens=0",
            "--dp_size=1",
            "--enable_prefix_cache=true",
            "--enable_chunked_prefill=true",
            "--block_size=128",
            "--max_tokens_per_chunk_for_prefill=1024",
            "--enable_vmm_weights=false",
        ]
    )
    if not options.args.binary_path and "XLLM_TEST_SERVER_BINARY" in os.environ:
        args.append(f"--binary-path={os.environ['XLLM_TEST_SERVER_BINARY']}")
    # The default worker memory port overlaps the first collective TCP store.
    if ranks > 1 and not server_option(options.extra_args, "worker_memory_master_node_addr", options.config_json):
        args.append("--worker_memory_master_node_addr=127.0.0.1:19988")
    reference = None
    for mode in ("static", "elastic"):
        if mode == "elastic" and model_type in ("deepseek_v4", "deepseek_v41") and options.args.nnodes != 1:
            pytest.skip(f"{family} static execution passed, grouped VMM currently requires one NPU")
        model = f"{family}-{mode}-{os.getpid()}"
        request = dict(body, model=model)
        launch = [
            *args,
            f"--model_id={model}",
            f"--enable_vmm_kvcache={str(mode == 'elastic').lower()}",
            "--vmm_elastic=true",
        ]
        record_property(f"{mode}_args", shlex.join(launch))
        with _serve(launch, devices, options.args.start_port, tmp_path / mode) as url:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=5) as response:
                assert model in [item["id"] for item in json.load(response)["data"]]
            for phase in ("cold", "repeat", "after_cancel"):
                tokens, prompt_tokens, cached = _generate(url, request)
                record_property(f"{mode}_{phase}_cached_tokens", cached)
                assert prompt_tokens > boundary + suffix
                if phase == "cold":
                    assert cached == 0
                else:
                    assert boundary <= cached <= prompt_tokens
                if reference is None:
                    reference = tokens
                assert tokens == reference, (mode, phase)
                steps = _wait_for_release(url)
                if phase == "repeat":
                    assert steps > 0
                    cancelled_steps = _cancel_decode(url, request, steps)
                    record_property(f"{mode}_cancelled_decode_steps", cancelled_steps)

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

"""Select diffusion checkpoints and launch the native Omni server."""

import argparse
import json
import sys
from collections.abc import Sequence
from importlib.util import find_spec
from pathlib import Path

from xllm._npu_runtime import configure_npu_runtime, preload_npu_ops
from xllm.entrypoints.launch_server import LaunchOptions, installed_binary, run_server, server_option
from xllm_omni.python.dit.registry import is_registered_pipeline


def is_diffusion_model(model: str, model_id: str) -> bool:
    root = Path(model)
    index_path = root / "model_index.json"
    if not index_path.exists():
        index_path = root / "modular_model_index.json"
        if not index_path.exists():
            return False

    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid pipeline index {index_path}: {error}") from error
    if not isinstance(index, dict) or not isinstance(index.get("_class_name", ""), str):
        raise ValueError(f"Invalid pipeline index {index_path}")

    pipeline = index.get("_class_name", "")
    if is_registered_pipeline(pipeline) or is_registered_pipeline(model_id or root.name):
        return True
    if "_diffusers_version" not in index and (root / "config.json").is_file():
        return False
    raise ValueError(f"Unsupported diffusion pipeline '{pipeline}' in {root}")


def _nonnegative_timeout(value: str) -> int:
    timeout = int(value)
    if timeout < 0:
        raise argparse.ArgumentTypeError("timeout must be nonnegative")
    return timeout


def launch_server(options: LaunchOptions) -> int:
    options.parser.add_argument(
        "--video-drain-timeout",
        type=_nonnegative_timeout,
        default=600,
        help="Seconds to allow the local video leader to finish before stopping workers (default 600).",
    )
    # The public launcher has already consumed common flags and the model path.
    args, options.extra_args = options.parser.parse_known_args(options.extra_args, namespace=options.args)
    encoder = server_option(options.extra_args, "dit_video_encoder_device", options.config_json)
    drain = args.video_drain_timeout if args.machine_rank is None and encoder else 0
    if args.binary_path:
        return run_server(options, drain_timeout=drain)
    if find_spec("xllm_omni.libxllm_omni") is None:
        options.parser.error("The installed xLLM package lacks diffusion support. Install the xLLM NPU wheel.")
    return run_server(options, command_prefix=[sys.executable, "-m", __name__], drain_timeout=drain)


def serve(argv: Sequence[str]) -> int:
    """Enter the C++ server in this rank only, after model selection."""
    bundled_ops = configure_npu_runtime(installed_binary())

    # Load the Torch and NPU libraries in this rank before importing the native
    # binding. Their wheel directories may be absent from LD_LIBRARY_PATH.
    import torch_npu  # noqa: F401

    if bundled_ops:
        preload_npu_ops(bundled_ops)

    from xllm_omni import libxllm_omni

    return libxllm_omni.serve(argv)


if __name__ == "__main__":
    raise SystemExit(serve(sys.argv[1:]))

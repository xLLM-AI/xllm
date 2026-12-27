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
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from scripts.logger import logger
from xllm._npu_runtime import configure_npu_runtime, preload_npu_ops
from xllm.entrypoints.launch_server import LaunchOptions, installed_file, run_server, server_option
from xllm.python.dit.registry import is_registered_pipeline

_LIBRARY = "libxllm_omni.so"
_MISSING_OMNI = "The installed xLLM package lacks diffusion support. Install the xLLM NPU wheel."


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
    path = installed_file(_LIBRARY)
    if not Path(path).is_file():
        options.parser.error(_MISSING_OMNI)
    return run_server(options, command_prefix=[sys.executable, "-m", __name__], drain_timeout=drain)


def serve(argv: Sequence[str]) -> int:
    """Enter the C++ server in this rank only, after model selection."""
    path = installed_file(_LIBRARY)
    if not Path(path).is_file():
        logger.error(_MISSING_OMNI)
        return 1
    bundled_ops = configure_npu_runtime(path)
    if bundled_ops:
        preload_npu_ops(bundled_ops)
    # A source checkout can shadow the installed xllm package.
    spec = spec_from_file_location("xllm.libxllm_omni", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the diffusion service from {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.serve(argv)


if __name__ == "__main__":
    raise SystemExit(serve(sys.argv[1:]))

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

"""Select the service for xllm serve before launching any ranks."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from importlib.util import find_spec

from scripts.logger import logger
from xllm.entrypoints.launch_args import LaunchOptions, parse_launch_args, server_option
from xllm.entrypoints.launch_server import run_server as launch_language_server
from xllm.entrypoints.server_process import ServerProcess

__all__ = ["ServerProcess", "launch_server", "main"]


def _select_launcher(options: LaunchOptions) -> Callable[[LaunchOptions], int]:
    argv, config = options.extra_args, options.config_json
    backend = server_option(argv, "backend", config)
    if backend:
        if backend not in ("llm", "vlm"):
            raise ValueError(
                f"Unsupported backend '{backend}'. Omit backend for automatic detection or specify 'llm' or 'vlm'."
            )
        return launch_language_server

    model = server_option(argv, "model")
    # The host build_py stage writes xllm_omni/__init__.py before Omni stages its entry points.
    if not model or find_spec("xllm_omni") is None or find_spec("xllm_omni.entrypoints") is None:
        return launch_language_server

    from xllm_omni.entrypoints import launch_server as omni

    if omni.is_diffusion_model(model, server_option(argv, "model_id", config)):
        return omni.launch_server
    return launch_language_server


def launch_server(argv: Sequence[str] | None = None) -> int:
    options = parse_launch_args(argv)
    try:
        launch = _select_launcher(options)
    except ValueError as error:
        logger.error("%s", error)
        return 1

    return launch(options)


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "serve":
        raise SystemExit(launch_server(args[1:]))

    parser = argparse.ArgumentParser(
        prog="xllm",
        usage="%(prog)s serve MODEL_PATH [options]",
        description="Run 'xllm serve --help' for launch options or 'xllm serve MODEL_PATH --help' for model options.",
        allow_abbrev=False,
    )
    if args and args not in (["-h"], ["--help"]):
        parser.error("start a model with 'xllm serve MODEL_PATH'")
    parser.print_help()


if __name__ == "__main__":
    main()

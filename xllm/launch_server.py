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

"""Select the serving executable before launching any ranks."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from importlib.util import find_spec

from scripts.logger import logger
from xllm.entrypoints import launch_server as language
from xllm.entrypoints.launch_server import ServerProcess, server_option

if find_spec("xllm.python.dit") is not None:
    from xllm.python.dit.entrypoints import launch_server as omni
else:
    omni = None

__all__ = ["ServerProcess", "launch_server", "main"]


def _use_omni(argv: Sequence[str], config: dict[str, object] | None) -> bool:
    backend = server_option(argv, "backend", config)
    if backend:
        if backend not in ("llm", "vlm"):
            raise ValueError(
                f"Unsupported backend '{backend}'. Omit backend for automatic detection or specify 'llm' or 'vlm'."
            )
        return False

    model = server_option(argv, "model")
    if not model or omni is None:
        return False
    return omni.is_diffusion_model(model, server_option(argv, "model_id", config))


def launch_server(argv: Sequence[str] | None = None) -> int:
    options = language.parse_launch_args(language.build_parser(), argv)
    try:
        use_omni = _use_omni(options.extra_args, options.config_json)
    except ValueError as error:
        logger.error("%s", error)
        return 1

    if use_omni:
        return omni.launch_server(options)
    return language.run_server(options)


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "serve":
        raise SystemExit(launch_server(args[1:]))

    # Direct invocations keep their PID and all original arguments.
    config_file = server_option(args, "config_json_file")
    config = language.load_config_json(language.build_parser(), config_file) if config_file else None
    try:
        use_omni = _use_omni(args, config)
    except ValueError as error:
        logger.error("%s", error)
        raise SystemExit(1) from error
    if use_omni:
        raise SystemExit(omni.serve(args))
    language.exec_binary(args)


if __name__ == "__main__":
    main()

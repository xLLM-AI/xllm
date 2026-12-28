# Copyright 2025-2026 The xLLM Authors.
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

"""Prepare the native xLLM binary or launch a service-provided command."""

from __future__ import annotations

import os
from collections.abc import Sequence

from xllm._npu_runtime import configure_npu_runtime
from xllm.entrypoints.launch_args import LaunchOptions, server_option
from xllm.entrypoints.server_process import installed_binary, run_ranks

# A source checkout can run alongside an independently installed Omni wheel.
__all__ = ["LaunchOptions", "installed_binary", "run_server", "server_option"]


def _resolve_binary_path(binary_path: str | None) -> str:
    path = os.path.realpath(os.path.expanduser(binary_path)) if binary_path else installed_binary()
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"xllm server binary was not found: {path}. Build and install the wheel before using `xllm serve`."
        )
    if not os.access(path, os.X_OK):
        raise PermissionError(f"xllm server binary is not executable: {path}")
    return path


def run_server(options: LaunchOptions, *, command_prefix: Sequence[str] | None = None, drain_timeout: int = 0) -> int:
    parser, args = options.parser, options.args
    if args.show_help:
        parser.print_help()

    if command_prefix is None:
        try:
            binary_path = _resolve_binary_path(args.binary_path)
            configure_npu_runtime(binary_path)
        except (FileNotFoundError, PermissionError, RuntimeError) as error:
            if args.show_help:
                parser.exit(status=0, message=f"\n{error}\n")
            parser.error(str(error))
        command_prefix = [binary_path]

    return run_ranks(options, command_prefix=command_prefix, drain_timeout=drain_timeout)

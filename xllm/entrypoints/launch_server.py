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

"""Launch the native xLLM server for language and vision-language models."""

from __future__ import annotations

import os

from xllm._npu_runtime import configure_npu_runtime
from xllm.entrypoints.launch_args import LaunchOptions
from xllm.entrypoints.server_process import installed_binary, run_server


def _resolve_binary_path(binary_path: str | None) -> str:
    path = os.path.realpath(os.path.expanduser(binary_path)) if binary_path else installed_binary()
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"xllm server binary was not found: {path}. Build and install the wheel before using `xllm serve`."
        )
    if not os.access(path, os.X_OK):
        raise PermissionError(f"xllm server binary is not executable: {path}")
    return path


def launch_server(options: LaunchOptions, *, drain_timeout: int = 0) -> int:
    try:
        binary_path = _resolve_binary_path(options.args.binary_path)
        configure_npu_runtime(binary_path)
    except (FileNotFoundError, PermissionError, RuntimeError) as error:
        if options.args.show_help:
            options.parser.print_help()
            options.parser.exit(status=0, message=f"\n{error}\n")
        options.parser.error(str(error))

    return run_server(options, command_prefix=[binary_path], drain_timeout=drain_timeout)

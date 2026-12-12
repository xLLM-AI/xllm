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

"""Launch the diffusion application with the shared rank orchestration."""

import sys
from pathlib import Path

from xllm.entrypoints.launch_server import launch_server


def main() -> None:
    binary = Path(__file__).resolve().parent / "xllm_diffusion"
    arguments = sys.argv[1:]
    if arguments and arguments[0] == "serve":
        arguments = arguments[1:]
    raise SystemExit(launch_server(["--binary-path", str(binary), *arguments]))


if __name__ == "__main__":
    main()

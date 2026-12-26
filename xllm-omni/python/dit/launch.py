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

"""Video job drain policy for the local launcher."""

import argparse
from collections.abc import Sequence


def _nonnegative_timeout(value: str) -> int:
    timeout = int(value)
    if timeout < 0:
        raise argparse.ArgumentTypeError("timeout must be nonnegative")
    return timeout


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--video-drain-timeout",
        type=_nonnegative_timeout,
        default=600,
        help="Seconds to allow the local video leader to finish before stopping workers (default 600).",
    )


def drain_timeout(
    args: argparse.Namespace,
    extra_args: Sequence[str],
    config_json: dict[str, object] | None,
) -> int:
    encoder = ""
    for i, arg in enumerate(extra_args):
        if arg.startswith("--dit_video_encoder_device="):
            encoder = arg.partition("=")[2]
        elif arg == "--dit_video_encoder_device" and i + 1 < len(extra_args):
            encoder = extra_args[i + 1]
    video_jobs = (config_json or {}).get("dit_video_encoder_device", encoder)
    return args.video_drain_timeout if args.machine_rank is None and video_jobs else 0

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

"""Parse shared serving options before selecting a model's server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass
class LaunchOptions:
    parser: argparse.ArgumentParser
    args: argparse.Namespace
    extra_args: list[str]
    config_json: dict[str, object] | None


def server_option(argv: Sequence[str], name: str, config_json: dict[str, object] | None = None) -> str:
    """Read a forwarded string flag without rewriting argv. CLI values take precedence over JSON."""
    value = (config_json or {}).get(name, "")
    for index, arg in enumerate(argv):
        key, separator, inline_value = arg.partition("=")
        if key not in (f"--{name}", f"-{name}"):
            continue
        if separator:
            value = inline_value
        elif index + 1 < len(argv):
            value = argv[index + 1]
    return value if isinstance(value, str) else ""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xllm serve",
        usage="%(prog)s [MODEL_PATH] [options]",
        description="Launch a model. Pass MODEL_PATH with --help for the selected server options.",
        allow_abbrev=False,
        # Print the selected server's options after the launcher's help.
        add_help=False,
    )
    parser.add_argument(
        "-h",
        "--help",
        dest="show_help",
        action="store_true",
        help="Show this launcher help and the xllm server options, then exit.",
    )
    parser.add_argument(
        "--config_json_file",
        "--config-json-file",
        dest="config_json_file",
        default=None,
        help=("JSON config file forwarded to xllm. port and nnodes are used by this launcher."),
    )
    parser.add_argument(
        "--enable-auto-tuning-gflags",
        "--enable_auto_tuning_gflags",
        dest="enable_auto_tuning",
        action="store_true",
        help=(
            "Generate an optimal JSON config for the model's model_type and "
            "launch with it. The tuned config is written to the current "
            "working directory and forwarded via --config_json_file. Mutually "
            "exclusive with --config_json_file."
        ),
    )
    parser.add_argument(
        "--port",
        "--start-port",
        "--start_port",
        dest="start_port",
        type=int,
        default=8010,
        help="Base service port. Local multi-rank launch uses port + rank.",
    )
    parser.add_argument(
        "--nnodes",
        type=int,
        default=1,
        help="Total number of nodes (one node per device) across all machines.",
    )
    parser.add_argument(
        "--machine_rank",
        "--machine-rank",
        dest="machine_rank",
        type=int,
        default=None,
        help=(
            "Index of this machine (0-based) in a multi-machine launch. This "
            "machine launches one node per local device (the local device "
            "count), and the launcher assigns each the global card rank "
            "machine_rank * device_count + local_index. If omitted, all nnodes "
            "nodes are launched locally on a single machine."
        ),
    )
    parser.add_argument(
        "--log-dir",
        "--log_dir",
        dest="log_dir",
        default="log",
        help="Directory for per-rank logs. Use --no-log-files to inherit the console.",
    )
    parser.add_argument(
        "--no-log-files",
        "--no_log_files",
        dest="log_dir",
        action="store_const",
        const=None,
        help="Do not redirect server stdout/stderr to log files.",
    )
    parser.add_argument(
        "--binary-path",
        "--binary_path",
        default=None,
        help="Override the packaged xllm binary path. Mainly useful for development.",
    )
    parser.add_argument(
        "--dry-run",
        "--dry_run",
        action="store_true",
        help="Print the commands that would be launched and exit.",
    )
    return parser


def _load_config_json(parser: argparse.ArgumentParser, config_path: str) -> dict[str, object]:
    try:
        with open(config_path, encoding="utf-8") as config_file:
            config_json = json.load(config_file)
    except FileNotFoundError:
        parser.error(f"--config_json_file does not exist: {config_path}")
    except json.JSONDecodeError as error:
        parser.error(f"failed to parse --config_json_file {config_path}: {error}")
    except OSError as error:
        parser.error(f"failed to read --config_json_file {config_path}: {error}")

    if not isinstance(config_json, dict):
        parser.error("--config_json_file must contain a JSON object")

    return config_json


def _read_json_int(
    parser: argparse.ArgumentParser,
    config_json: dict[str, object],
    key: str,
    default_value: int,
) -> int:
    if key not in config_json or config_json[key] is None:
        return default_value

    value = config_json[key]
    if isinstance(value, bool) or not isinstance(value, int):
        parser.error(f"--config_json_file field `{key}` must be an integer")
    return value


def _apply_config_json_overrides(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    config_json: dict[str, object] | None,
) -> None:
    if config_json is None:
        return

    args.start_port = _read_json_int(parser, config_json, "port", args.start_port)
    args.nnodes = _read_json_int(parser, config_json, "nnodes", args.nnodes)


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.nnodes < 1:
        parser.error("--nnodes must be greater than 0")
    if args.start_port < 1 or args.start_port > 65535:
        parser.error("--port/--start-port must be in range [1, 65535]")
    if args.machine_rank is not None and args.machine_rank < 0:
        parser.error("--machine-rank must be greater than or equal to 0")

    if args.machine_rank is None and args.nnodes > 1:
        if args.start_port + args.nnodes - 1 > 65535:
            parser.error("--port + --nnodes - 1 must be less than or equal to 65535")


def _reject_managed_flags(
    parser: argparse.ArgumentParser,
    extra_args: Sequence[str],
) -> None:
    """Reject a manual --node_rank, which the launcher assigns per process.

    The launcher generates each node's global card rank and forwards it to the
    binary as --node_rank, so a user-supplied one would only collide.
    """
    for arg in extra_args:
        flag = arg.split("=", 1)[0]
        if flag in ("--node_rank", "--node-rank"):
            parser.error(
                "The launcher assigns --node_rank automatically. Use --machine-rank for multi-machine launches."
            )


def parse_launch_args(argv: Sequence[str] | None) -> LaunchOptions:
    parser = _build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    # Only consume the leading positional argument: parse_known_args with an
    # optional positional would steal values belonging to unknown server flags.
    if argv and not argv[0].startswith("-"):
        if any(arg == "--model" or arg.startswith("--model=") for arg in argv[1:]):
            parser.error("specify the model either as MODEL_PATH or with --model, not both")
        argv[0] = f"--model={argv[0]}"
    args, extra_args = parser.parse_known_args(argv)

    if args.enable_auto_tuning and not args.show_help:
        if args.config_json_file:
            parser.error("--enable-auto-tuning-gflags and --config_json_file are mutually exclusive")
        # Imported lazily so the common launch path keeps a light import
        # surface and never touches the auto_config package.
        from xllm.auto_config.utils import AutoTuningError, generate_tuned_config

        try:
            args.config_json_file = generate_tuned_config(extra_args, os.getcwd())
        except AutoTuningError as error:
            parser.error(f"auto-tuning failed: {error}")

    config_json = None
    if args.config_json_file:
        args.config_json_file = os.path.realpath(os.path.expanduser(args.config_json_file))
        config_json = _load_config_json(parser, args.config_json_file)
    if not args.show_help:
        _apply_config_json_overrides(parser, args, config_json)
        _validate_args(parser, args)
        _reject_managed_flags(parser, extra_args)

    return LaunchOptions(parser, args, extra_args, config_json)

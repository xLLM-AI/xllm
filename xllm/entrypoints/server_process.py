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

"""Start, monitor and stop local server ranks for a selected service."""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TextIO

from scripts.logger import logger
from xllm.entrypoints.launch_args import LaunchOptions


@dataclass
class ServerProcess:
    rank: int
    process: subprocess.Popen
    log_file: TextIO | None


def _package_dir() -> str:
    return os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def installed_binary() -> str:
    """Find the installed host runtime even when a checkout shadows xllm."""
    binary = os.path.join(_package_dir(), "xllm")
    if os.path.isfile(binary):
        return binary
    for entry in sys.path:
        package_dir = os.path.realpath(os.path.join(entry, "xllm"))
        candidate = os.path.join(package_dir, "xllm")
        if os.path.isfile(candidate):
            logger.info("Using the installed xLLM runtime at %s.", package_dir)
            return candidate
    return binary


def _format_command(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def _ensure_python_model_path() -> None:
    # The Python model executor (--model_impl=python) imports the 'xllm.python'
    # subpackage. --python_model_path (or XLLM_PYTHON_MODEL_PATH when the flag
    # is empty) must point at the directory containing the 'xllm' package. For
    # a wheel install that is site-packages — the parent of the xllm package
    # directory. The embedded interpreter does not reliably pick up venv
    # site-packages on its own, so default the env var explicitly; an explicit
    # --python_model_path or a pre-set env var still takes precedence.
    os.environ.setdefault(
        "XLLM_PYTHON_MODEL_PATH",
        os.path.dirname(_package_dir()),
    )


def _detect_device_count(parser: argparse.ArgumentParser) -> int:
    """Number of local nodes (cards) on this machine, from the device count.

    Each machine hosts one node per visible device (matching multi_machine.md),
    reported by Platform.get_device_count() via the framework runtime.
    """
    # Imported lazily so the common launch path keeps a light import surface
    # and only touches the auto_config package (and its device probing) when a
    # multi-machine launch actually needs the local device count.
    from xllm.auto_config.utils import Platform

    device_count = Platform.get_device_count()
    if device_count is None or device_count < 1:
        parser.error(
            "could not detect the local device count for a multi-machine "
            "launch (--machine-rank is set); this requires the framework "
            "runtime (torch) to be importable so the device count is "
            "discoverable."
        )
    return device_count


def _validate_machine_topology(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    device_count: int,
) -> None:
    base_rank = args.machine_rank * device_count
    last_rank = base_rank + device_count - 1
    if last_rank >= args.nnodes:
        parser.error(
            f"--machine-rank {args.machine_rank} with {device_count} local "
            f"nodes maps to global card ranks [{base_rank}, {last_rank}], which "
            f"is outside [0, {args.nnodes}); check --nnodes and the visible "
            f"device count."
        )
    if args.start_port + device_count - 1 > 65535:
        parser.error("--port plus the number of local nodes minus 1 must be less than or equal to 65535")


def _resolve_launch_targets(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> list[tuple[int, int]]:
    """Map each launched process to its (global card rank, service port).

    The launcher generates the global card rank and passes it to the binary as
    --node_rank. Two modes:
    - --machine-rank M: launch this machine's slice of nodes, global ranks
      [M * device_count, (M + 1) * device_count), ports start_port + local_index.
    - no --machine-rank: single-machine launch of all nnodes nodes, global
      ranks 0..nnodes-1, ports start_port + rank.
    """
    if args.machine_rank is not None:
        device_count = _detect_device_count(parser)
        _validate_machine_topology(parser, args, device_count)
        base_rank = args.machine_rank * device_count
        return [(base_rank + local_index, args.start_port + local_index) for local_index in range(device_count)]
    return [(rank, args.start_port + rank) for rank in range(args.nnodes)]


def _build_command(
    prefix: Sequence[str],
    args: argparse.Namespace,
    rank: int,
    port: int,
    extra_args: Sequence[str],
) -> list[str]:
    command = list(prefix)
    if args.config_json_file is not None:
        command.append(f"--config_json_file={args.config_json_file}")
    command.append(f"--port={port}")
    command.append(f"--nnodes={args.nnodes}")
    command.append(f"--node_rank={rank}")
    command.extend(extra_args)
    return command


def _open_log_file(log_dir: str | None, rank: int) -> TextIO | None:
    if log_dir is None:
        return None
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"node_{rank}.log")
    return open(log_path, "w", encoding="utf-8")


def _start_process(command: Sequence[str], rank: int, log_dir: str | None, *, isolate: bool = False) -> ServerProcess:
    log_file = _open_log_file(log_dir, rank)
    try:
        process = subprocess.Popen(
            list(command),
            start_new_session=isolate,
            stdout=log_file if log_file is not None else None,
            stderr=subprocess.STDOUT if log_file is not None else None,
        )
    except BaseException:
        if log_file is not None:
            log_file.close()
        raise
    return ServerProcess(rank, process, log_file)


def _terminate_processes(processes: Sequence[ServerProcess]) -> None:
    for server_process in processes:
        if server_process.process.poll() is None:
            server_process.process.terminate()

    deadline = time.time() + 15
    for server_process in processes:
        process = server_process.process
        if process.poll() is not None:
            continue
        timeout = max(0.0, deadline - time.time())
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _close_logs(processes: Sequence[ServerProcess]) -> None:
    for server_process in processes:
        if server_process.log_file is not None:
            server_process.log_file.close()


def _probe_server_ready(
    port: int,
    stop_event: threading.Event,
    poll_interval_s: float = 2.0,
) -> None:
    # Only rank 0 (the master node) serves the HTTP API and /health, so this is
    # the readiness signal for the whole cluster: /health returns 200 once the
    # model is loaded and all workers report healthy. Poll indefinitely; a slow
    # model load must not be reported as a failure. The thread is a daemon and
    # also stops as soon as the main loop signals process exit.
    health_url = f"http://127.0.0.1:{port}/health"
    while not stop_event.is_set():
        try:
            with urllib.request.urlopen(health_url, timeout=2) as response:
                if response.status == 200:
                    logger.info(
                        "xllm server started successfully, serving on port %s (health: %s).",
                        port,
                        health_url,
                    )
                    return
        except (urllib.error.URLError, OSError):
            # Not accepting connections yet, or /health still reporting 503
            # (workers connecting / model loading). Keep waiting.
            pass
        stop_event.wait(poll_interval_s)


def _start_readiness_probe(port: int) -> tuple[threading.Thread, threading.Event]:
    stop_event = threading.Event()
    thread = threading.Thread(
        target=_probe_server_ready,
        args=(port, stop_event),
        name="xllm-readiness-probe",
        daemon=True,
    )
    thread.start()
    return thread, stop_event


def _wait_for_processes(processes: Sequence[ServerProcess], *, drain_timeout: int = 0) -> int:
    try:
        while True:
            for server_process in processes:
                return_code = server_process.process.poll()
                if return_code is None:
                    continue
                if len(processes) > 1:
                    logger.warning(
                        "xllm rank %s exited with code %s; terminating remaining ranks.",
                        server_process.rank,
                        return_code,
                    )
                    _terminate_processes(processes)
                return return_code
            time.sleep(1)
    except KeyboardInterrupt:
        logger.warning("Interrupted; terminating xllm server processes.")
        # Keep workers alive until the HTTP leader finishes in-flight collectives.
        if drain_timeout:
            previous = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
            leader = processes[0].process
            try:
                leader.terminate()
                leader.wait(timeout=drain_timeout)
            except subprocess.TimeoutExpired:
                logger.warning("Timed out waiting for rank 0 to drain.")
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
        _terminate_processes(processes)
        return 130


def _install_signal_handlers() -> None:
    def _raise_keyboard_interrupt(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _raise_keyboard_interrupt)
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)


def run_server(options: LaunchOptions, *, command_prefix: Sequence[str], drain_timeout: int = 0) -> int:
    parser, args, extra_args = options.parser, options.args, options.extra_args
    if args.show_help:
        parser.print_help()
        # The child writes directly to stdout even when the launcher is piped.
        print("\nxllm server options:\n", flush=True)
        try:
            return subprocess.run([*command_prefix, "--help"], check=False).returncode
        except OSError as error:
            parser.error(f"failed to show xllm server options: {error}")

    _ensure_python_model_path()
    targets = _resolve_launch_targets(parser, args)
    commands = [_build_command(command_prefix, args, rank, port, extra_args) for rank, port in targets]

    for (rank, port), command in zip(targets, commands):
        logger.info("rank %s (port %s): %s", rank, port, _format_command(command))

    if args.dry_run:
        return 0

    _install_signal_handlers()
    processes: list[ServerProcess] = []
    readiness_stop_event: threading.Event | None = None
    try:
        for (rank, _port), command in zip(targets, commands):
            processes.append(_start_process(command, rank, args.log_dir, isolate=bool(drain_timeout)))
            if args.log_dir is not None:
                logger.info(
                    "rank %s log: %s",
                    rank,
                    os.path.join(args.log_dir, f"node_{rank}.log"),
                )
        # Only rank 0 (the master node) serves the HTTP API, so probe its port
        # for readiness when this machine hosts it.
        rank_0_port = next((port for rank, port in targets if rank == 0), None)
        if rank_0_port is not None:
            _, readiness_stop_event = _start_readiness_probe(rank_0_port)
        return _wait_for_processes(processes, drain_timeout=drain_timeout)
    except BaseException:
        _terminate_processes(processes)
        raise
    finally:
        if readiness_stop_event is not None:
            readiness_stop_event.set()
        _close_logs(processes)

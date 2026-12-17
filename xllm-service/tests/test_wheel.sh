#!/usr/bin/env bash
# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

set -euo pipefail
wheel=$(realpath "${1:?Pass the path to the xllm-service wheel}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
cd "$work"
python -m venv venv
venv/bin/python -m pip install --no-index "$wheel"
package=$(venv/bin/python -c 'import pathlib, xllm_service; print(pathlib.Path(xllm_service.__file__).parent)')
binary="$package/bin/xllm_master_serving"

# Running on the build host can mask a wheel that still loads build-tree libraries.
ldd "$binary" | tee dependencies.txt
grep -Fq "librust_tokenizers.so => $package/" dependencies.txt
readelf -d "$binary" | grep -F '[$ORIGIN/../lib]'
venv/bin/xllm-service --version

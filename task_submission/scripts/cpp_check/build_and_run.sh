#!/usr/bin/env bash
# Build and run the standalone C++ strategy check against the local venv libtorch.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi
SITE="$("$PY" -c 'import torch, os; print(os.path.dirname(torch.__file__))')"
TORCH_LIB="$SITE/lib"
TORCH_INC="$SITE/include"
PY_INC="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
BIN_DIR="$ROOT/scripts/cpp_check/bin"
mkdir -p "$BIN_DIR"
CXX="${CXX:-clang++}"
"$CXX" -std=c++17 -O1 -Wno-macro-redefined \
  -I"$TORCH_INC" -I"$TORCH_INC/torch/csrc/api/include" -I"$PY_INC" \
  -I "$ROOT/xllm/xllm" -I "$ROOT/scripts/cpp_check/stub" \
  "$ROOT/scripts/cpp_check/check_diffusion_accel.cpp" \
  -L"$TORCH_LIB" -ltorch -ltorch_cpu -lc10 \
  -Wl,-rpath,"$TORCH_LIB" -o "$BIN_DIR/check_diffusion_accel"
"$BIN_DIR/check_diffusion_accel"

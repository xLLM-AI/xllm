#!/usr/bin/env bash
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

set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source the CANN environment before building}"
jobs=${BUILD_JOBS:-2}

# The CANN code generator needs an ASCII path even when the checkout has spaces.
stage=$(mktemp -d /tmp/row-col-int8-quant.XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
src="$stage/xllm/core/kernels/npu/xllm_ops/row_col_int8_quant"
mkdir -p "$src" "$stage/install" build
cp -R CMakeLists.txt aclnn examples include op_host op_kernel "$src/"
# npu_op_code_gen also invokes the host compiler outside CMake targets.
export CPATH="$stage/xllm${CPATH:+:$CPATH}"
(
  cd "$src/aclnn"
  cmake --preset=default
  cmake --build build_out --target binary package --parallel "$jobs"
)
packages=("$src"/aclnn/build_out/*.run)
if [[ ${#packages[@]} != 1 || ! -f "${packages[0]}" ]]; then
  echo "Expected exactly one ACLNN installer" >&2
  exit 1
fi
bash "${packages[0]}" --install-path="$stage/install"

cmake -S "$src" -B "$stage/native" -DCMAKE_BUILD_TYPE=Release \
  -DACLNN_ROOT="$stage/install/vendors/community_task2" \
  -DTORCH_ROOT="$(python3 -c 'import torch; print(torch.__path__[0])')" \
  -DTORCH_NPU_ROOT="$(python3 -c 'import importlib.util; print(importlib.util.find_spec("torch_npu").submodule_search_locations[0])')"
cmake --build "$stage/native" --parallel "$jobs"
mkdir -p aclnn_install
cp -a "$stage/install/." aclnn_install/
cp "${packages[0]}" "$stage/native/lib/libtask2_kernels.so" \
  "$stage/native/libtask2_torch.so" "$stage/native/run_aclnn_example" build/

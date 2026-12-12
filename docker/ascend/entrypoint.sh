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

set -e

# The vendor environment scripts reference unset variables.
# shellcheck disable=SC1091
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# shellcheck disable=SC1091
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

PYTHON_SITE_PACKAGES=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="${PYTHON_SITE_PACKAGES}/torch/lib:${PYTHON_SITE_PACKAGES}/torch_npu/lib:${LD_LIBRARY_PATH:-}"

# Use the Triton kernels carried by the installed wheel.
if [ -d "${PYTHON_SITE_PACKAGES}/xllm_kernel/triton_npu/binary" ]; then
    export TRITON_BINARY_PATH="${TRITON_BINARY_PATH:-${PYTHON_SITE_PACKAGES}/xllm_kernel/triton_npu/binary}"
fi

exec "$@"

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

if [[ -n "${GIT_HTTPS_MIRROR_PREFIX:-}" ]]; then
    git config --global url."${GIT_HTTPS_MIRROR_PREFIX}https://github.com/".insteadOf https://github.com/
fi

git clone --depth 1 --branch "v${FLASHINFER_VERSION}" --recurse-submodules \
    https://github.com/flashinfer-ai/flashinfer.git /tmp/flashinfer
cd /tmp/flashinfer
uv venv --managed-python --python "${PYTHON_VERSION}"
source .venv/bin/activate
uv pip install "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX_URL}"
uv pip install . "cuda-python==${CUDA_VERSION}" "apache-tvm-ffi==${TVM_FFI_VERSION}"
python -m flashinfer.aot
mv /root/.cache/flashinfer/"${FLASHINFER_VERSION}"/*/cached_ops /flashinfer_ops

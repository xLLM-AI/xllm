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
# ==============================================================================
set -eo pipefail
source /work/env210.sh
cd /work/repo/xllm
git config --global --add safe.directory "*"
export CCACHE_DIR=/work/ccache210
export CMAKE_BUILD_PARALLEL_LEVEL=64
echo "[build210] start $(date -Is)"
echo "[build210] PYTORCH_INSTALL_PATH=$PYTORCH_INSTALL_PATH"
echo "[build210] PYTORCH_NPU_INSTALL_PATH=$PYTORCH_NPU_INSTALL_PATH"
echo "[build210] PYTHONPATH=$PYTHONPATH"
python3 - <<'PY'
import torch, torch_npu
print('[build210] torch', torch.__version__)
print('[build210] torch_npu', torch_npu.__version__)
print('[build210] torch file', torch.__file__)
print('[build210] torch_npu file', torch_npu.__file__)
PY
python3 setup.py build --device npu "$@"
echo "[build210] done rc=$? $(date -Is)"

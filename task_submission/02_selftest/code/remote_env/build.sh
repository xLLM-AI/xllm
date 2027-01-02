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
source /usr/local/Ascend/cann-9.1.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export NPU_HOME_PATH=/usr/local/Ascend/cann-9.1.0
cd /work/repo/xllm
git config --global --add safe.directory "*"
export PYTHON_INCLUDE_PATH="$(python3 -c "from sysconfig import get_paths; print(get_paths()[\"include\"])")"
export PYTHON_LIB_PATH="$(python3 -c "from sysconfig import get_config_var; print(get_config_var(\"LIBDIR\"))")"
export PYTORCH_INSTALL_PATH="$(python3 -c "import torch, os; print(os.path.dirname(os.path.abspath(torch.__file__)))")"
export LIBTORCH_ROOT="$PYTORCH_INSTALL_PATH"
export PYTORCH_NPU_INSTALL_PATH="$(python3 -c "import torch_npu, os; print(os.path.dirname(os.path.abspath(torch_npu.__file__)))")"
export LD_LIBRARY_PATH="$PYTORCH_NPU_INSTALL_PATH/lib:$LD_LIBRARY_PATH"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=12
export CMAKE_BUILD_PARALLEL_LEVEL=12
export CCACHE_DIR=/work/ccache
echo "[build] start $(date -Is)"
python3 setup.py build --device npu "$@"
echo "[build] done rc=$? $(date -Is)"

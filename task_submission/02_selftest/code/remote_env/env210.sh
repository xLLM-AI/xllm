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
# Compliant environment for task book: CANN 9.1.0 + Python 3.11.15 +
# PyTorch 2.10.0 + torch_npu 2.10.0.post4 (26.1.0, CANN 9.1.0).
source /usr/local/Ascend/cann-9.1.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export NPU_HOME_PATH=/usr/local/Ascend/cann-9.1.0
export PYTHONPATH=/work/env210/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}
export PYTORCH_INSTALL_PATH=/work/env210/lib/python3.11/site-packages/torch
export LIBTORCH_ROOT="$PYTORCH_INSTALL_PATH"
export PYTORCH_NPU_INSTALL_PATH=/work/env210/lib/python3.11/site-packages/torch_npu
export PYTHON_INCLUDE_PATH="$(python3 -c "from sysconfig import get_paths; print(get_paths()[\"include\"])")"
export PYTHON_LIB_PATH="$(python3 -c "from sysconfig import get_config_var; print(get_config_var(\"LIBDIR\"))")"
export LD_LIBRARY_PATH="/work/repo/xllm/build/lib.linux-aarch64-cpython-311/xllm:/work/repo/xllm/build/lib.linux-aarch64-cpython-311:$PYTORCH_NPU_INSTALL_PATH/lib:$PYTORCH_INSTALL_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=12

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

if command -v yum >/dev/null 2>&1; then
    yum install -y libboundscheck
    yum clean all
    rm -rf /var/cache/yum
fi

cat >> /root/.bashrc <<'EOF'
export ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/opp/vendors/custom_xllm_math}
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/opp/vendors/custom_xllm_math/op_api/lib/:${LD_LIBRARY_PATH}
EOF

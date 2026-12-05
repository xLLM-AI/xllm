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

if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y --no-install-recommends cmake git make
    apt-get clean
    rm -rf /var/lib/apt/lists/*
elif command -v yum >/dev/null 2>&1; then
    yum install -y cmake git make
    yum clean all
    rm -rf /var/cache/yum
else
    echo "Unsupported operating system: apt-get or yum is required" >&2
    exit 1
fi
pip3 install --no-cache-dir --progress-bar off "PyYAML==${PYYAML_VERSION}"

# The vendor environment scripts reference unset variables.
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
set -u

# Image builds have no host driver mount. Append link-time driver stubs so
# CANN's real runtime libraries keep priority during linking and relocation.
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:$ASCEND_HOME_PATH/$(uname -m)-linux/devlib"

BUILD_ROOT=$(mktemp -d /tmp/xllm-atb.XXXXXX)
trap 'rm -rf "$BUILD_ROOT"' EXIT

fetch_source() {
    local repository=$1 revision=$2 destination=$3
    git init -q "$destination"
    git -C "$destination" remote add origin "$repository"
    git -C "$destination" fetch -q --depth 1 origin "$revision"
    git -C "$destination" checkout -q --detach FETCH_HEAD
}

fetch_source https://gitcode.com/xLLM-AI/xllm_ops.git \
    "$XLLM_OPS_COMMIT" "$BUILD_ROOT/xllm-ops"
SOURCE_ROOT="$BUILD_ROOT/xllm-ops/atb_customize"
THIRD_PARTY_ROOT="$SOURCE_ROOT/3rdparty"
fetch_source https://gitcode.com/cann/ascend-transformer-boost.git \
    "$ATB_SOURCE_COMMIT" "$THIRD_PARTY_ROOT/ascend-transformer-boost"
fetch_source https://gitcode.com/cann/ascend-boost-comm.git \
    "$MKI_SOURCE_COMMIT" "$THIRD_PARTY_ROOT/Mind-KernelInfra"
fetch_source https://gitcode.com/GitHub_Trending/js/json.git \
    "v${NLOHMANN_JSON_VERSION}" "$THIRD_PARTY_ROOT/nlohmannJson"

mkdir -p "$THIRD_PARTY_ROOT/compiler"
ln -s "$ASCEND_HOME_PATH/tools/ccec_compiler" "$THIRD_PARTY_ROOT/compiler/ccec_compiler"
ln -s "$ASCEND_HOME_PATH/compiler/tikcpp" "$THIRD_PARTY_ROOT/compiler/tikcpp"

# CANN 9.3 moved ATB's private headers from src/include to src/atb.
cmake -S "$SOURCE_ROOT" -B "$SOURCE_ROOT/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DUSE_CXX11_ABI=ON \
    -DBUILD_CUSTOMIZE_OPS_TEST=OFF \
    "-DCMAKE_CXX_FLAGS=-I$THIRD_PARTY_ROOT/ascend-transformer-boost/src/atb"
cmake --build "$SOURCE_ROOT/build" --parallel "$ATB_BUILD_JOBS"
cmake --install "$SOURCE_ROOT/build" --prefix /opt/xllm/atb-customize

# ldd can exit successfully even when relocation reports unresolved symbols.
LINK_REPORT=$(LD_LIBRARY_PATH="/opt/xllm/atb-customize/lib:${LD_LIBRARY_PATH}" \
    ldd -r /opt/xllm/atb-customize/lib/libatb_customize.so 2>&1)
printf '%s\n' "$LINK_REPORT"
if printf '%s\n' "$LINK_REPORT" | grep -E 'undefined symbol:|not found'; then
    exit 1
fi

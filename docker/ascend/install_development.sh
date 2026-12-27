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

# AscendC instantiates CATLASS templates when compiling the kernels.
catlass_repo=$(mktemp -d)
trap 'rm -rf "$catlass_repo"' EXIT
git init -q --bare "$catlass_repo"
git -C "$catlass_repo" fetch -q --depth 1 https://gitcode.com/cann/catlass.git "$CATLASS_COMMIT"
mkdir -p /opt/xllm/catlass
git -C "$catlass_repo" archive FETCH_HEAD include LICENSE LICENSE-APACHE |
    tar -x -C /opt/xllm/catlass

# openEuler inherits libboundscheck from the Ascend runtime image.
if ! command -v apt-get >/dev/null 2>&1; then
    exit 0
fi

# Ubuntu does not package the secure-C runtime required by custom ops.
mkdir -p /tmp/libboundscheck
curl -fsSL --max-time 600 -o /tmp/libboundscheck.tar.gz \
    "https://github.com/openeuler-mirror/libboundscheck/archive/refs/tags/${LIBBOUNDSCHECK_VERSION}.tar.gz"
tar -xzf /tmp/libboundscheck.tar.gz -C /tmp/libboundscheck --strip-components=1
make -C /tmp/libboundscheck -j "${VCPKG_BUILD_JOBS}"
install -m 0755 /tmp/libboundscheck/lib/libboundscheck.so /usr/local/lib/
ldconfig
rm -rf /tmp/libboundscheck /tmp/libboundscheck.tar.gz

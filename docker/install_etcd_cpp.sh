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

# Keep the IPv6 and GCC fixes made after v0.15.4.
revision=7c6e714f188f9576e25e0350cac4181139eec23e
sha512=29ea5153d900d9eeecdc11be360f09c00a04e46a311fd365684efcc3f2f5eeae634fbde881a55f56a8d2f7cff382c8b3d917f59dbfe39fe9f7b09f67f5dc1040
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
prefix=${ETCD_CPP_INSTALL_PREFIX:-/opt/xllm/etcd}
vcpkg_root=${VCPKG_ROOT:-/vcpkg}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Image builds pass the installed tree before it is removed. Standalone builds
# need only the shared dependencies from the repository's manifest.
installed=${1:-"$work/vcpkg_installed"}
if [[ $# -eq 0 ]]; then
    "$vcpkg_root/vcpkg" install --x-manifest-root="$script_dir/.." \
        --x-install-root="$installed" --x-no-default-features
fi

curl -fsSL --retry 3 "https://github.com/etcd-cpp-apiv3/etcd-cpp-apiv3/archive/$revision.tar.gz" \
    -o "$work/etcd.tar.gz"
echo "$sha512  $work/etcd.tar.gz" | sha512sum --check
mkdir "$work/src"
tar -xzf "$work/etcd.tar.gz" --strip-components=1 -C "$work/src"

cmake -S "$work/src" -B "$work/build" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$vcpkg_root/scripts/buildsystems/vcpkg.cmake" \
    -DVCPKG_MANIFEST_MODE=OFF -DVCPKG_INSTALLED_DIR="$installed" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 \
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DBUILD_ETCD_CORE_ONLY=ON -DBUILD_SHARED_LIBS=OFF -DBUILD_ETCD_TESTS=OFF
cmake --build "$work/build" --parallel "${VCPKG_BUILD_JOBS:-8}"
cmake --install "$work/build" --prefix "$work/install"

# The upstream package requires cpprestsdk and exports temporary OpenSSL paths.
install -d "$prefix/include"
cp -R "$work/install/include/etcd" "$prefix/include/"
install -Dm644 "$work/install/lib/libetcd-cpp-api-core.a" "$prefix/lib/libetcd-cpp-api-core.a"
install -Dm644 "$script_dir/etcd-cpp-api-config.cmake" \
    "$prefix/lib/cmake/etcd-cpp-api/etcd-cpp-api-config.cmake"
install -Dm644 "$work/src/LICENSE.txt" "$prefix/share/licenses/etcd-cpp-apiv3/LICENSE.txt"

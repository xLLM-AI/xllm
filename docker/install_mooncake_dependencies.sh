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

case "${1:-}" in
    ""|--ensure-go) ;;
    --help)
        echo "Usage: bash docker/install_mooncake_dependencies.sh [--ensure-go]"
        exit 0
        ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
esac

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MOONCAKE_SOURCE_DIR="${MOONCAKE_SOURCE_DIR:-${SCRIPT_DIR}/../third_party/Mooncake}"
MSGPACK_CXX_VERSION="${MSGPACK_CXX_VERSION:-6.1.0}"
CLI11_VERSION="${CLI11_VERSION:-2.7.2}"
WORK_DIR=$(mktemp -d -t xllm-build-deps-XXXXXX)
trap 'rm -rf "$WORK_DIR"' EXIT

header_exists() {
    [ -f "/usr/include/$1" ] || [ -f "/usr/local/include/$1" ]
}

install_system_dependencies() {
    # Let the package manager check the full set, including newly added libraries.
    if command -v apt-get >/dev/null 2>&1; then
        export DEBIAN_FRONTEND=noninteractive
        apt-get update
        apt-get install -y --no-install-recommends \
            build-essential cmake ninja-build git ca-certificates curl wget \
            unzip pkg-config patchelf libc6-dev libc-bin libibverbs-dev \
            libgoogle-glog-dev libgflags-dev libjsoncpp-dev libunwind-dev \
            libnuma-dev libpython3-dev libssl-dev libgrpc-dev libgrpc++-dev \
            libprotobuf-dev libyaml-cpp-dev protobuf-compiler-grpc \
            libcurl4-openssl-dev libhiredis-dev liburing-dev libjemalloc-dev \
            libzmq3-dev libzstd-dev libasio-dev libxxhash-dev libcli11-dev
        if apt-cache show libmsgpack-cxx-dev >/dev/null 2>&1; then
            apt-get install -y --no-install-recommends libmsgpack-cxx-dev
        else
            apt-get install -y --no-install-recommends libmsgpack-dev
        fi
        apt-get clean
        rm -rf /var/lib/apt/lists/*
    elif command -v dnf >/dev/null 2>&1 || command -v yum >/dev/null 2>&1; then
        local package_manager
        package_manager=$(command -v dnf || command -v yum)
        "$package_manager" install -y \
            gcc-c++ make cmake ninja-build git ca-certificates curl wget unzip \
            pkgconf-pkg-config patchelf libibverbs-devel glog-devel \
            gflags-devel jsoncpp-devel libunwind-devel numactl-devel \
            python3-devel openssl-devel protobuf-devel yaml-cpp-devel \
            libcurl-devel hiredis-devel liburing-devel jemalloc-devel \
            zeromq-devel zstd-devel xxhash-devel \
            elfutils-libelf-devel libbsd-devel
        "$package_manager" clean all
    else
        echo "Unsupported package manager: apt-get, dnf or yum is required" >&2
        exit 1
    fi
}

install_msgpack() {
    if header_exists msgpack.hpp; then
        echo "msgpack-cxx headers are already installed"
        return
    fi
    echo "Installing msgpack-cxx cpp-${MSGPACK_CXX_VERSION} headers"
    curl -fsSL --max-time 600 -o "$WORK_DIR/msgpack.tar.gz" \
        "https://github.com/msgpack/msgpack-c/archive/refs/tags/cpp-${MSGPACK_CXX_VERSION}.tar.gz"
    mkdir "$WORK_DIR/msgpack"
    tar -xzf "$WORK_DIR/msgpack.tar.gz" -C "$WORK_DIR/msgpack" --strip-components=1
    mkdir -p /usr/local/include
    cp -r "$WORK_DIR/msgpack/include/msgpack" /usr/local/include/
    install -m 0644 "$WORK_DIR/msgpack/include/msgpack.hpp" /usr/local/include/msgpack.hpp
}

install_cli11() {
    if header_exists CLI/CLI.hpp; then
        echo "CLI11 headers are already installed"
        return
    fi
    # RHEL-family repositories do not consistently package CLI11.
    echo "Installing CLI11 ${CLI11_VERSION} headers"
    curl -fsSL --max-time 600 -o "$WORK_DIR/CLI11.hpp" \
        "https://github.com/CLIUtils/CLI11/releases/download/v${CLI11_VERSION}/CLI11.hpp"
    install -D -m 0644 "$WORK_DIR/CLI11.hpp" /usr/local/include/CLI/CLI.hpp
}

go_version() {
    local output
    output=$("$1" version 2>/dev/null) || return 1
    [[ "$output" =~ go([0-9]+\.[0-9]+\.[0-9]+) ]] || return 1
    printf '%s\n' "${BASH_REMATCH[1]}"
}

go_satisfies() {
    local version
    version=$(go_version "$1") || return 1
    printf '%s\n%s\n' "$REQUIRED_GO_VERSION" "$version" | sort -V -C
}

ensure_go() {
    REQUIRED_GO_VERSION=$(sed -n 's/^GOVER=["'"'"']*\([0-9.]*\).*/\1/p' "$MOONCAKE_SOURCE_DIR/dependencies.sh")
    if [[ ! "$REQUIRED_GO_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        echo "Cannot read a Go version from $MOONCAKE_SOURCE_DIR/dependencies.sh" >&2
        exit 1
    fi
    # Release dependency scripts can lag behind the etcd module's toolchain.
    REQUIRED_GO_VERSION=$(printf '%s\n' "$REQUIRED_GO_VERSION"; \
        sed -n -E 's/^(go |toolchain go)([0-9]+\.[0-9]+\.[0-9]+)$/\2/p' \
            "$MOONCAKE_SOURCE_DIR/mooncake-common/etcd/go.mod")
    REQUIRED_GO_VERSION=$(printf '%s\n' "$REQUIRED_GO_VERSION" | sort -V | tail -n 1)
    local install_dir="${GO_INSTALL_DIR:-${XDG_CACHE_HOME:-${HOME}/.cache}/xllm/go${REQUIRED_GO_VERSION}}"
    if command -v go >/dev/null 2>&1 && go_satisfies "$(command -v go)"; then
        echo "Go on PATH satisfies Mooncake's minimum version $REQUIRED_GO_VERSION"
        return
    fi
    if [ -x "$install_dir/bin/go" ] && go_satisfies "$install_dir/bin/go"; then
        echo "Go is already installed at $install_dir"
        return
    fi
    local arch
    case "$(uname -m)" in
        aarch64|arm64) arch=arm64 ;;
        x86_64|amd64) arch=amd64 ;;
        *) echo "Unsupported CPU architecture: $(uname -m)" >&2; exit 1 ;;
    esac
    local archive="go${REQUIRED_GO_VERSION}.linux-${arch}.tar.gz"
    local url
    local downloaded=false
    echo "Installing Go $REQUIRED_GO_VERSION at $install_dir"
    for url in \
        "https://go.dev/dl/$archive" \
        "https://golang.google.cn/dl/$archive" \
        "https://mirrors.aliyun.com/golang/$archive"; do
        if curl -fsSL --connect-timeout 15 --max-time 300 -o "$WORK_DIR/go.tar.gz" "$url"; then
            downloaded=true
            break
        fi
    done
    if [ "$downloaded" = false ]; then
        echo "Failed to download Go $REQUIRED_GO_VERSION" >&2
        exit 1
    fi
    tar -xzf "$WORK_DIR/go.tar.gz" -C "$WORK_DIR"
    local toolchain="$WORK_DIR/go"
    [ "$(go_version "$toolchain/bin/go")" = "$REQUIRED_GO_VERSION" ]
    mkdir -p "$(dirname "$install_dir")"
    rm -rf "$install_dir"
    mv "$toolchain" "$install_dir"
}

if [ "${1:-}" = --ensure-go ]; then
    ensure_go
else
    install_system_dependencies
    install_msgpack
    install_cli11
fi

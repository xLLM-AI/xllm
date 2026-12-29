#!/usr/bin/env bash
# Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0.
# Run inside the dedicated A3 ARM64 development container. See BUILD.md.
set -eo pipefail
cd "$(dirname "$0")/.."
mode=${1:-check}
case "$mode" in
  prepare|check|build|all) ;;
  *) echo "Usage: bash task_submission/build_a3.sh {prepare|check|build|all}" >&2; exit 2 ;;
esac
fail() { echo "$*" >&2; exit 1; }
[[ "$(uname -s)/$(uname -m)" == Linux/aarch64 ]] || fail "Expected Linux/aarch64"
base=a5576fca9227af24f145190bf9e5adc8568b2814
git merge-base --is-ancestor "$base" HEAD || fail "Use the v0.12.0-based Git checkout, including its history"
[[ -e xllm/models/dit/acceleration/h3_acceleration.h ]] || fail "Missing H3 branch"
home=${H3_BUILD_HOME:-/workspace/h3/build-env}
[[ "$home" == /* && "$home" != *' '* ]] || fail "H3_BUILD_HOME must be an absolute path without spaces"
venv="$home/venv"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NPU_TOOLKIT_HOME=${NPU_TOOLKIT_HOME:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}
info="$NPU_TOOLKIT_HOME/compiler/version.info"
[[ -f "$info" ]] && grep -Eq '^Version=9\.1\.0([.][0-9]+)?[[:space:]]*$' "$info" ||
  fail "Expected CANN 9.1.0 in $info"
command -v npu-smi >/dev/null || fail "Mount npu-smi and the Ascend driver"
# Native build prerequisites from xLLM's openEuler A3 development environment.
# Keep the ATB extension and vcpkg tree private to this checkout.
export XDG_CACHE_HOME="$home/cache"
export VCPKG_ROOT="$home/vcpkg-src"
export VCPKG_TARGET_TRIPLET=arm64-linux VCPKG_DEFAULT_TRIPLET=arm64-linux
export VCPKG_FORCE_SYSTEM_BINARIES=1 VCPKG_OVERLAY_TRIPLETS="$VCPKG_ROOT/triplets/community"
export CARGO_HOME="$home/cargo" XLLM_USE_INSTALLED_TORCH_NPU=1
export TMPDIR="$home/tmp"
base_atb=/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1
atb="$home/atb/latest/atb/cxx_abi_1"
[[ -d "$base_atb/lib" ]] || fail "Missing ATB cxx_abi_1"

if [[ "$mode" == prepare || "$mode" == all ]]; then
  mkdir -p "$TMPDIR" "$CARGO_HOME" "$XDG_CACHE_HOME"
  df -h "$home"
  npu-smi info | tee "$home/npu-smi.txt"
  yum install -y unzip ninja-build gmp-devel mpfr-devel libtermcap-devel \
    libibverbs-devel dbus-devel rpm-build gperftools-devel nasm bison \
    libX11-devel libXft-devel libXext-devel autoconf automake libtool \
    libXi-devel libXtst-devel libXrandr-devel ccache numactl numactl-devel \
    zstd-devel xxhash-devel boost-devel openssl-devel patchelf pkgconf-pkg-config \
    zlib-devel rust cargo glog-devel jsoncpp-devel jemalloc-devel liburing-devel \
    libunwind libnl3 libboundscheck
  if [[ ! -f "$CARGO_HOME/config.toml" ]]; then
    cat > "$CARGO_HOME/config.toml" <<'TOML'
[source.crates-io]
replace-with = "rsproxy-sparse"
[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"
[net]
git-fetch-with-cli = true
TOML
  fi
  if [[ ! -s "$home/vcpkg-head.txt" ]]; then
    archive="$home/vcpkg-src-arm-260801.tar.gz"
    if [[ ! -e "$archive" || "$(stat -c %s "$archive")" != 1091843355 ]]; then
      curl -fL --retry 3 --connect-timeout 25 -C - -o "$archive" \
        https://gitcode.com/zh_-/dockerfile/releases/download/base/vcpkg-src-arm-260801.tar.gz
    fi
    tar --no-same-owner -xzf "$archive" -C "$home"
    [[ -f "$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" ]] || fail "Incomplete vcpkg"
    git -C "$VCPKG_ROOT" rev-parse HEAD > "$home/vcpkg-head.txt"
  fi
  if [[ ! -f "$atb/.h3-ready" ]]; then
    custom="$home/ops_customize_aarch64.tar.gz"
    curl -fL --retry 3 --connect-timeout 25 -o "$custom" \
      https://gitcode.com/xLLM-AI/xllm/releases/download/v0.10.0/ops_customize_aarch64.tar.gz
    echo "25d27b9224d68f2f38ab215d44b80eb1672f47a74a22800c1c79153b1ef4d066  $custom" | sha256sum -c -
    mkdir -p "$atb"
    cp -a "$base_atb/." "$atb/"
    tar -xzf "$custom" -C "$atb" --strip-components=3 output/ops_customize/cxx_abi_1
    test -f "$atb/lib/libatb_customize.so"
    touch "$atb/.h3-ready"
  fi
  if [[ ! -x "$venv/bin/python" ]]; then
    /usr/local/python3.11.15/bin/python3.11 -m venv "$venv"
  fi
  [[ "$("$venv/bin/python" -V)" == 'Python 3.11.15' ]] || fail "Wrong Python in $venv"
  site=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  lib=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
  {
    printf 'source %q\n' "$venv/bin/activate"
    printf 'export NPU_TOOLKIT_HOME=%q\n' "$NPU_TOOLKIT_HOME"
    echo 'export PYTHON_VERSION=3.11.15 PYTHON_MAJOR_VERSION=3.11 PYTHON_SHORT_VERSION=311'
    printf 'export ATB_PATH=%q\n' "$home/atb"
    printf 'export ATB_HOME_PATH=%q ASDOPS_HOME_PATH=%q\n' "$atb" "$atb"
    printf 'export PYTORCH_NPU_INSTALL_PATH=%q\n' "$site/torch_npu"
    printf 'export LD_LIBRARY_PATH=%q:${LD_LIBRARY_PATH:-}\n' "$atb/lib:$lib:$site/torch/lib:$site/torch_npu/lib:$site/torch.libs"
  } > "$home/activate"
fi
[[ -f "$home/activate" ]] || fail "Run prepare first"
source "$home/activate"

if [[ "$mode" == prepare || "$mode" == all ]]; then
  python -m pip install 'setuptools==80.9.0' 'wheel==0.45.1' 'cmake==3.31.6' \
    ninja pre-commit build pybind11 Cython 'numpy==1.26.4' cffi protobuf==3.20.0 \
    requests regex einops pathlib2
  cpu=https://download.pytorch.org/whl/cpu
  python -m pip install \
    "$cpu/torch-2.10.0%2Bcpu-cp311-cp311-manylinux_2_28_aarch64.whl#sha256=1cfcb9b1558c6e52dffd0d4effce83b13c5ae5d97338164c372048c21f9cfccb" \
    "$cpu/torchvision-0.25.0%2Bcpu-cp311-cp311-manylinux_2_28_aarch64.whl#sha256=59be99d1c470ef470b134468aa6afa6f968081a503acb4ee883d70332f822e35" \
    'torch-npu==2.10.0'
  # v0.12.0 expects the cp311 A3 TileLang wheel listed in tilelang_ascend_install.py.
  python -m pip install 'torch==2.10.0+cpu' 'torch-npu==2.10.0' 'numpy==1.26.4' \
    'https://repo.huaweicloud.com/ascend/repos/pypi/triton-ascend/triton_ascend-3.2.2-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl' \
    'https://gitcode.com/xLLM-AI/tilelang-ascend/releases/download/v0.1.1.010-release/tilelang-0.1.0%2Bascendc_pto.56d3f9b8.a3.cann850-cp311-cp311-linux_aarch64.whl'
  git submodule update --init --recursive --jobs 4
fi

test -f "$atb/lib/libatb_customize.so"
test -f "$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
for tool in git g++ cmake ninja bisheng pre-commit cargo rustc rustdoc; do
  command -v "$tool" || fail "Missing $tool"
done
if [[ "$mode" == build || "$mode" == check ]]; then
  npu-smi info | tee "$home/npu-smi.txt"
fi
git rev-parse HEAD | tee "$home/commit.txt"
git submodule status --recursive > "$home/submodules.txt"
if grep -Eq '^[-+U]' "$home/submodules.txt"; then
  fail "Uninitialized or mismatched submodules. See $home/submodules.txt"
fi
python - "$home/environment.json" <<'PY'
import json
import os
import sys
import sysconfig
from importlib.metadata import version
from pathlib import Path

if sys.version_info[:3] != (3, 11, 15):
    raise SystemExit(f"Expected Python 3.11.15, found {sys.version}")
packages = {p: version(p) for p in ("torch", "torch-npu", "torchvision", "tilelang", "triton-ascend")}
if any(packages[p].split("+")[0] != "2.10.0" for p in ("torch", "torch-npu")):
    raise SystemExit(f"Expected torch and torch-npu 2.10.0, found {packages}")
for path in [Path(sysconfig.get_path("include")) / "Python.h",
             Path(sysconfig.get_config_var("LIBDIR")) / "libpython3.11.so"]:
    if not path.is_file():
        raise SystemExit(f"Missing CPython development file {path}")

import torch
import torch_npu

count = torch.npu.device_count()
if count != 8:
    raise SystemExit(f"Expected 8 visible dies, found {count}")
names = [torch.npu.get_device_name(i) for i in range(count)]
if not all("910C" in s.upper() or "910_93" in s.upper() for s in names):
    raise SystemExit(f"Expected A3 (910C/910_93x), found {names}")
for index in range(count):
    if torch.ones(1, device=f"npu:{index}").add(1).item() != 2:
        raise SystemExit(f"NPU {index} smoke test failed")
toolkit = Path(os.environ["NPU_TOOLKIT_HOME"])
details = dict(python=sys.version, packages=packages, devices=names, toolkit=str(toolkit),
               compiler=(toolkit / "compiler/version.info").read_text().strip(),
               cxx11_abi=torch.compiled_with_cxx11_abi())
Path(sys.argv[1]).write_text(json.dumps(details, indent=2) + "\n")
print(json.dumps(details))
PY
python -m pip freeze > "$home/packages.txt"
[[ "$mode" == build || "$mode" == all ]] || exit 0

export MAX_JOBS=${MAX_JOBS:-64}
export VCPKG_DEFAULT_BINARY_CACHE=${VCPKG_DEFAULT_BINARY_CACHE:-$home/vcpkg-cache}
export CCACHE_MAXSIZE=${CCACHE_MAXSIZE:-4G}
export CCACHE_DIR=${CCACHE_DIR:-$home/ccache}
mkdir -p "$VCPKG_DEFAULT_BINARY_CACHE" "$CCACHE_DIR"
pyroot=$(python -c 'import sys; print(sys.base_prefix)')
export CMAKE_ARGS="-DPython_ROOT_DIR=$pyroot -DPython3_ROOT_DIR=$pyroot -DUSE_XLITE=OFF"
export CMAKE_ARGS="$CMAKE_ARGS -DVCPKG_INSTALL_OPTIONS=--clean-buildtrees-after-build;--clean-packages-after-build"
# Upstream setup.py logs the full environment. Do not copy it to the build log.
python setup.py install --device npu --deps --tilelang-jobs "${TILELANG_JOBS:-12}" 2>&1 |
  sed -u '/] Env: {/d' | tee "$home/build.log"

binary=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib") + "/xllm/xllm")')
[[ -x "$binary" ]] || fail "Server missing at $binary"
LC_ALL=C grep -aFq 'XLLM_H3_ACCEL_ENABLED' "$binary" || fail "H3 code missing from server"
xllm serve --binary-path "$binary" --help > "$home/server-help.txt" 2>&1
grep -q 'dit_h3_task_type' "$home/server-help.txt" || fail "Check $home/server-help.txt for runtime errors"
sha256sum "$binary" | tee "$home/server.sha256"
printf 'Ready. In the serving shell run: source %q\n' "$home/activate"

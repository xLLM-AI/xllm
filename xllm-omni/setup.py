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

"""Build the Omni server library against xLLM or an installed native SDK."""

import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from importlib.util import find_spec
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent


def _package_path(name: str) -> Path:
    spec = find_spec(name)
    if spec is None or spec.origin is None:
        raise RuntimeError(f"Install {name} before building xllm-omni")
    return Path(spec.origin).parent


class BuildOmniPython(build_py):
    def run(self) -> None:
        # setuptools reuses build_lib across revisions and devices. Remove both
        # the old in-package layout and any previous native Omni build.
        staging = Path(self.build_lib)
        for name in ("xllm/python/dit", "xllm/include/xllm-omni", "xllm_omni"):
            directory = staging / name
            if directory.is_dir():
                shutil.rmtree(directory)
        (staging / "xllm/libxllm_omni.so").unlink(missing_ok=True)
        super().run()


class BuildOmni(build_ext):
    def get_ext_filename(self, fullname: str) -> str:
        return os.path.join(*fullname.split(".")) + ".so"

    def build_extension(self, ext: Extension) -> None:
        output_dir = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        env = os.environ.copy()
        if host_build := env.get("XLLM_BUILD_DIR"):
            build_dir = Path(host_build)
        else:
            build_dir = Path(self.build_temp).resolve()
            sdk = Path(env["XLLM_NATIVE_ROOT"]) if "XLLM_NATIVE_ROOT" in env else _package_path("xllm")
            torch = _package_path("torch")
            env.setdefault("PYTORCH_NPU_INSTALL_PATH", str(_package_path("torch_npu")))
            configure = [
                "cmake",
                "-S",
                str(ROOT),
                "-B",
                str(build_dir),
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DPython_EXECUTABLE={sys.executable}",
                f"-DXLLMNative_DIR={sdk / 'lib/cmake/XLLMNative'}",
                f"-DTorch_DIR={torch / 'share/cmake/Torch'}",
            ]
            # Reuse the host's dependency tree without reconfiguring its build.
            host_dir = ROOT.parent / "build" / f"cmake.{sysconfig.get_platform()}-{sys.implementation.cache_tag}"
            dependencies = host_dir / "vcpkg_installed"
            if (vcpkg := env.get("VCPKG_ROOT")) and dependencies.is_dir():
                configure.extend(
                    [
                        f"-DCMAKE_TOOLCHAIN_FILE={vcpkg}/scripts/buildsystems/vcpkg.cmake",
                        f"-DVCPKG_INSTALLED_DIR={dependencies}",
                        "-DVCPKG_MANIFEST_MODE=OFF",
                    ]
                )
            configure.extend(shlex.split(env.get("CMAKE_ARGS", "")))
            subprocess.check_call(configure, env=env)

        jobs = env.get("MAX_JOBS", str(os.cpu_count() or 1))
        subprocess.check_call(["cmake", "--build", str(build_dir), "--target", "xllm_omni", "-j", jobs], env=env)
        subprocess.check_call(
            ["cmake", "--install", str(build_dir), "--component", "omni", "--prefix", str(output_dir)],
            env=env,
        )


if __name__ == "__main__":
    version = os.getenv("XLLM_VERSION") or (ROOT.parent / "version.txt").read_text(encoding="utf-8").strip()
    modules = find_packages(include=["entrypoints", "python", "python.*"])
    setup(
        name="xllm-omni",
        description="xLLM Omni diffusion server for Ascend NPUs",
        python_requires=">=3.10",
        version=version.removeprefix("v") + os.getenv("XLLM_VERSION_SUFFIX", ""),
        packages=["xllm_omni", *(f"xllm_omni.{name}" for name in modules)],
        package_dir={"xllm_omni": "."},
        ext_modules=[Extension("xllm_omni.libxllm_omni", sources=[])],
        cmdclass={"build_py": BuildOmniPython, "build_ext": BuildOmni},
        zip_safe=False,
    )

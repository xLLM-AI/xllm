# Copyright 2026 The xLLM Authors.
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

"""Build diffusion against the installed xLLM and kernel SDKs."""

import argparse
import importlib.metadata
import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Command, Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

from scripts.build_support.install import InstallWheel, NativeWheel, installed_kernel_sdk
from scripts.logger import logger


def _installed_runtime() -> tuple[Path, str, str]:
    for package in importlib.metadata.distributions():
        if not package.name.lower().startswith("xllm"):
            continue
        if any(str(file) == "xllm/lib/cmake/XLLM/XLLMConfig.cmake" for file in package.files or ()):
            return Path(package.locate_file("xllm")), package.version, package.metadata["Name"]
    raise RuntimeError("Install xllm-kernel, then xllm with its C++ SDK, before building diffusion")


class DiffusionExtension(Extension):
    def __init__(self, sdk: Path, kernel: Path, device: str, dev: bool) -> None:
        super().__init__("xllm_diffusion", sources=[])
        self.path = "xllm_diffusion/"
        self.sdk = sdk
        self.kernel = kernel
        self.device = device
        self.dev = dev


class DiffusionBuild(build_ext):
    def _build(self, extension: DiffusionExtension, tests: bool = False, target: str | None = None) -> Path:
        project = Path(__file__).resolve().parent
        build = project / "build" / ("cmake." + Path(self.build_lib).name)
        output = Path(self.get_ext_fullpath(extension.path)).resolve().parent
        if extension.device in ("auto", "npu") and importlib.util.find_spec("torch_npu") is not None:
            from scripts.build_support.env import set_npu_envs

            set_npu_envs()
        env = os.environ.copy()
        torch_prefix = importlib.metadata.distribution("torch").locate_file("torch/share/cmake")
        configure = [
            "cmake",
            "-S",
            str(project),
            "-B",
            str(build),
            "-G",
            "Ninja",
            f"-DXLLM_DIR={extension.sdk / 'lib/cmake/XLLM'}",
            f"-DXLLMKernel_DIR={extension.kernel / 'lib/cmake/XLLMKernel'}",
            f"-DCMAKE_PREFIX_PATH={torch_prefix}",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-DXLLM_REQUESTED_DEVICE={extension.device}",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DXLLM_DEV_MODE={'ON' if extension.dev else 'OFF'}",
            f"-DBUILD_TESTING={'ON' if tests else 'OFF'}",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        ]
        configure.extend(shlex.split(env.get("CMAKE_ARGS", "")))
        logger.info("Configuring diffusion against the installed runtime SDK")
        subprocess.run(configure, env=env, check=True)
        targets = [target or "all_tests"] if tests else ["xllm_diffusion", "spawn_worker"]
        subprocess.run(
            ["cmake", "--build", str(build), "--parallel", env.get("MAX_JOBS", "8"), "--target", *targets],
            env=env,
            check=True,
        )
        if not tests:
            if output.is_dir():
                for artifact in output.iterdir():
                    if artifact.suffix == ".py" or artifact.name == "__pycache__":
                        continue
                    if artifact.is_dir():
                        shutil.rmtree(artifact)
                    else:
                        artifact.unlink()
            subprocess.run(["cmake", "--install", str(build), "--prefix", str(output)], env=env, check=True)
        return build

    def build_extension(self, extension: DiffusionExtension) -> None:
        self._build(extension)

    def get_outputs(self) -> list[str]:
        outputs = []
        for extension in self.extensions:
            package = Path(self.get_ext_fullpath(extension.path)).resolve().parent
            outputs.extend(str(path) for path in package.rglob("*") if path.is_file())
        return outputs


class DiffusionTest(Command):
    user_options: list[tuple[str, str | None, str]] = []

    def initialize_options(self) -> None:
        pass

    def finalize_options(self) -> None:
        pass

    def run(self) -> None:
        builder = self.get_finalized_command("build_ext")
        target = self.distribution.diffusion_test_name
        build = builder._build(builder.extensions[0], tests=True, target=target)
        command = ["ctest", "--test-dir", str(build), "--output-on-failure", "--no-tests=error"]
        if target:
            command.extend(["-R", "^" + re.escape(target) + r"\."])
        subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--test-name")
    arguments, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    sdk, version, runtime_name = _installed_runtime()
    kernel = installed_kernel_sdk()
    if kernel is None:
        raise RuntimeError("Install xllm-kernel with its C++ SDK before building diffusion")
    suffix = runtime_name[len("xllm") :] if runtime_name.startswith("xllm") else ""
    dit_packages = ["xllm.python." + name for name in find_packages(where="python", include=["dit", "dit.*"])]
    from setuptools import Distribution

    class DiffusionDistribution(Distribution):
        diffusion_test_name = arguments.test_name

    setup(
        distclass=DiffusionDistribution,
        name="xllm-diffusion" + suffix,
        version=version,
        description="Independent diffusion generation for xLLM",
        license="Apache-2.0",
        python_requires=">=3.10",
        ext_modules=[DiffusionExtension(sdk, kernel, arguments.device, arguments.dev)],
        cmdclass={
            "build_ext": DiffusionBuild,
            "bdist_wheel": NativeWheel,
            "install": InstallWheel,
            "test": DiffusionTest,
        },
        packages=dit_packages + ["xllm_diffusion"],
        package_dir={"xllm.python.dit": "python/dit", "xllm_diffusion": "python/xllm_diffusion"},
        entry_points={"console_scripts": ["xllm-diffusion=xllm_diffusion.launch_server:main"]},
        zip_safe=False,
        options={"test": {}},
        script_args=sys.argv[1:],
    )


if __name__ == "__main__":
    main()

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

import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

from setuptools.command.install import install

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ModuleNotFoundError:
    from wheel.bdist_wheel import bdist_wheel

from scripts.logger import logger


def installed_kernel_sdk() -> Path | None:
    """Locate the SDK beside the importable wheel or editable package without loading device bindings."""
    spec = find_spec("xllm_kernel")
    if spec is None or spec.origin is None:
        return None
    package = Path(spec.origin).parent
    if (package / "lib/cmake/XLLMKernel/XLLMKernelConfig.cmake").is_file():
        return package
    return None


class NativeWheel(bdist_wheel):
    def run(self) -> None:
        build_ext_cmd = self.get_finalized_command("build_ext")
        for option in ("device", "arch", "tilelang_jobs"):
            if hasattr(self, option):
                setattr(build_ext_cmd, option, getattr(self, option))

        logger.info("🔨 build project...")
        self.run_command("build")

        for extension in self.distribution.ext_modules:
            package_dir = os.path.dirname(build_ext_cmd.get_ext_fullpath(extension.path))
            for item in os.listdir(package_dir):
                path = os.path.join(package_dir, item)
                native_fixture = item.startswith("libnative_library_") and "_fixture" in item
                if ("_test" in item or native_fixture) and os.path.isfile(path):
                    os.remove(path)
        self.skip_build = True
        InstallWheel._building_wheel = True
        try:
            super().run()
        finally:
            InstallWheel._building_wheel = False


class InstallWheel(install):
    """`python setup.py install` builds the wheel, then pip-installs it.

    bdist_wheel re-invokes the install command internally to stage files into
    its own build directory; the _building_wheel guard makes that re-entrant
    call fall back to the standard install behavior to avoid infinite recursion.
    """

    _building_wheel = False

    def run(self) -> None:
        if InstallWheel._building_wheel:
            super().run()
            return

        self.run_command("bdist_wheel")

        # Only install artifacts of this invocation. A dist directory may
        # contain older builds or wheels for a different device.
        wheels = [
            path
            for command, _, path in self.distribution.dist_files
            if command == "bdist_wheel" and path.endswith(".whl")
        ]
        if not wheels:
            raise RuntimeError("No built wheel found for installation")
        logger.info("Installing %s", ", ".join(wheels))
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", *wheels])

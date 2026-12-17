# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext

_SERVICE_DIR = Path(__file__).resolve().parent


class ServiceDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


class BuildService(build_ext):
    def run(self) -> None:
        if sys.platform != "linux":
            raise RuntimeError("Building xllm-service requires Linux")

        build_dir = Path(self.build_temp).resolve()
        package = Path(self.build_lib).resolve() / "xllm_service"
        jobs = os.environ.get("MAX_JOBS", "8")
        subprocess.check_call(["cmake", "-S", _SERVICE_DIR, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release"])
        subprocess.check_call(["cmake", "--build", build_dir, "--target", "xllm_master_serving", "--parallel", jobs])
        # A previous build may have resolved a different set of shared libraries.
        if (package / "lib").exists():
            shutil.rmtree(package / "lib")
        subprocess.check_call(["cmake", "--install", build_dir, "--prefix", package, "--strip"])


class ServiceWheel(bdist_wheel):
    def get_tag(self) -> tuple[str, str, str]:
        # The launcher executes a native program with no Python ABI dependency.
        return "py3", "none", super().get_tag()[2]


if sys.argv[1:] == ["install"]:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-build-isolation", "--force-reinstall", "."])
else:
    setup(
        distclass=ServiceDistribution,
        cmdclass={"build_ext": BuildService, "bdist_wheel": ServiceWheel},
    )

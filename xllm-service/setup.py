# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Command, Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext

_SERVICE_DIR = Path(__file__).resolve().parent


class ServiceDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


def _build_native(build_temp: str, *, testing: bool) -> Path:
    if sys.platform != "linux":
        raise RuntimeError("Building xllm-service requires Linux")

    import torch
    from torch.utils.cpp_extension import include_paths

    build_dir = Path(build_temp).resolve() / "native"
    jobs = os.environ.get("MAX_JOBS", "8")
    target = "service_tests" if testing else "xllm_master_serving"
    subprocess.check_call(
        [
            "cmake",
            "-S",
            _SERVICE_DIR / "cmake",
            "-B",
            build_dir,
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DUSE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
            f"-DTORCH_HEADER_INCLUDE_DIRS={';'.join(include_paths())}",
            f"-DBUILD_TESTING={'ON' if testing else 'OFF'}",
        ]
    )
    subprocess.check_call(["cmake", "--build", build_dir, "--target", target, "--parallel", jobs])
    return build_dir


class BuildService(build_ext):
    def run(self) -> None:
        build_dir = _build_native(self.build_temp, testing=False)
        package = Path(self.build_lib).resolve() / "xllm_service"
        # A previous build may have resolved a different set of shared libraries.
        if (package / "lib").exists():
            shutil.rmtree(package / "lib")
        subprocess.check_call(["cmake", "--install", build_dir, "--prefix", package, "--strip"])


class TestService(Command):
    description = "Build and run the service tests"
    user_options = [("regex=", "R", "Run tests whose names match this regular expression")]

    def initialize_options(self) -> None:
        self.regex: str | None = None

    def finalize_options(self) -> None:
        pass

    def run(self) -> None:
        build_dir = _build_native(self.get_finalized_command("build").build_temp, testing=True)
        command = ["ctest", "--test-dir", str(build_dir / "tests"), "--output-on-failure", "--no-tests=error"]
        if self.regex:
            command.extend(["-R", self.regex])
        subprocess.check_call(command)


class ServiceWheel(bdist_wheel):
    def get_tag(self) -> tuple[str, str, str]:
        # The launcher executes a native program with no Python ABI dependency.
        return "py3", "none", super().get_tag()[2]


if sys.argv[1:] == ["install"]:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-build-isolation", "--force-reinstall", "."])
else:
    setup(
        distclass=ServiceDistribution,
        cmdclass={"build_ext": BuildService, "bdist_wheel": ServiceWheel, "test": TestService},
    )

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

"""Build command boundaries without compiling native dependencies."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

from setuptools import Command, Distribution

from scripts.build_support.install import bdist_wheel
from scripts.build_support.utils import load_setup_module as _load_setup_module


class BuildCommandsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.setup = _load_setup_module()
        self._stack = ExitStack()
        self.addCleanup(self._stack.close)
        self.root = Path(self._stack.enter_context(tempfile.TemporaryDirectory()))
        self.cmake_dir = self.root / "build" / "cmake"
        self.extdir = self.root / "build" / "lib" / "xllm"
        self.cmake_dir.mkdir(parents=True)
        self.extdir.mkdir(parents=True)
        (self.cmake_dir / "mooncake_ha_runtime_libraries.txt").touch()
        (self.extdir / "xllm").write_text("native executable", encoding="utf-8")
        compiler = self.root / "xllm" / "compiler"
        (compiler / "triton").mkdir(parents=True)
        (self.root / "xllm" / "__init__.py").write_text("STAGED_ROOT = True\n", encoding="utf-8")
        for name in ("__init__.py", "triton/__init__.py", "triton/compile.py"):
            (compiler / name).write_text("STAGED = True\n", encoding="utf-8")
        kernels = self.root / "xllm" / "core" / "kernels" / "mlu" / "triton_kernel"
        kernels.mkdir(parents=True)
        (kernels / "fixture_kernel.py").write_text("STAGED = True\n", encoding="utf-8")
        self._stack.enter_context(mock.patch.object(self.setup, "get_cmake_dir", return_value=str(self.cmake_dir)))
        self._stack.enter_context(mock.patch.object(self.setup.TestUT, "run_ctest"))
        self.ext = self.setup.CMakeExtension("xllm", "xllm/")
        self.env = {"PATH": "/toolchain/bin", "CCACHE_BASEDIR": str(self.root)}
        # Editable installs place the SDK beside the importable package, outside site-packages.
        self.kernel = self.root / "editable/python/xllm_kernel"
        self.kernel_config = self.kernel / "lib/cmake/XLLMKernel/XLLMKernelConfig.cmake"
        self.kernel_config.parent.mkdir(parents=True)
        self.kernel_config.write_text("# Installed kernel SDK\n", encoding="utf-8")
        (self.kernel / "__init__.py").write_text(
            "raise RuntimeError('SDK discovery must not initialize device bindings')\n", encoding="utf-8"
        )
        self._stack.enter_context(mock.patch.object(sys, "path", [str(self.kernel.parent), *sys.path]))

    def _command(self, command_type: type[Command], device: str = "npu") -> Command:
        command = command_type(Distribution({"ext_modules": [self.ext]}))
        command.base_dir = str(self.root)
        command.device = device
        command.arch = "x86"
        return command

    def _build_targets(self, command: Command) -> None:
        command.build_cmake_targets(self.ext, [], ["--config", "Release", "-j8"], self.env, str(self.extdir))

    def _diffusion_setup(self) -> ModuleType:
        path = Path(__file__).resolve().parents[2] / "xllm-diffusion/setup.py"
        spec = importlib.util.spec_from_file_location("diffusion_setup", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_diffusion_build_consumes_installed_sdks_without_rebuilding_dependencies(self) -> None:
        module = self._diffusion_setup()
        sdk = self.root / "installed_runtime"
        extension = module.DiffusionExtension(sdk, self.kernel, "npu", True)
        command = module.DiffusionBuild(Distribution({"ext_modules": [extension]}))
        command.build_lib = str(self.root / "diffusion/lib")
        output = Path(command.get_ext_fullpath(extension.path)).resolve().parent
        with (
            mock.patch("scripts.build_support.env.set_npu_envs"),
            mock.patch(
                "importlib.metadata.distribution",
                return_value=SimpleNamespace(locate_file=lambda name: self.root / name),
            ),
            mock.patch.dict(os.environ, {"MAX_JOBS": "2"}, clear=True),
            mock.patch.object(module.subprocess, "run") as run,
        ):
            command.build_extension(extension)
        configure, build, install = run.call_args_list
        self.assertEqual(configure.args[0][:3], ["cmake", "-S", str(Path(module.__file__).parent)])
        self.assertIn(f"-DXLLM_DIR={sdk / 'lib/cmake/XLLM'}", configure.args[0])
        self.assertIn(f"-DXLLMKernel_DIR={self.kernel / 'lib/cmake/XLLMKernel'}", configure.args[0])
        self.assertEqual(build.args[0][-3:], ["--target", "xllm_diffusion", "spawn_worker"])
        self.assertEqual(install.args[0][-2:], ["--prefix", str(output)])

    def test_product_build_excludes_tests_and_shares_one_build_invocation(self) -> None:
        command = self._command(self.setup.ExtBuild)
        for export in (True, False):
            with self.subTest(export=export), ExitStack() as stack:
                stack.enter_context(mock.patch.object(self.setup, "BUILD_EXPORT", export))
                for stage in (
                    "_stage_native_sdk",
                    "_stage_mooncake_liburing",
                    "_stage_mlu_triton_kernels",
                    "_stage_triton_compiler_package",
                    "_stage_auto_tuning_config",
                ):
                    stack.enter_context(mock.patch.object(self.setup, stage))
                call = stack.enter_context(mock.patch.object(self.setup.subprocess, "check_call"))

                stale_vendor = self.extdir / "opp" / "vendors" / "custom_xllm_math"
                stale_vendor.mkdir(parents=True)
                (stale_vendor / "old-kernel.o").write_bytes(b"stale operator")

                self._build_targets(command)

                self.assertFalse((self.extdir / "opp").exists())
                self.setup._stage_native_sdk.assert_called_once_with(
                    "cmake", str(self.cmake_dir), str(self.extdir), self.env
                )

                configure, build = call.call_args_list
                self.assertEqual(configure.args[0][-1], "-DBUILD_TESTING=OFF")
                targets = build.args[0][build.args[0].index("--target") + 1 :]
                expected = ["xllm", "mooncake_master", "mooncake_client", "stage_mooncake_ha_runtime"]
                if export:
                    expected.append("export_module")
                self.assertEqual(targets, expected)
                self.assertEqual(build.kwargs["env"], self.env)

        self.assertEqual(
            (self.root / "build" / "xllm" / "core" / "server" / "xllm").read_text(encoding="utf-8"),
            "native executable",
        )

    def test_native_build_uses_job_budget_and_preserves_operator_override(self) -> None:
        for override, expected in (({}, None), ({"OPS_CPU_NUMBER": "4"}, "4")):
            with self.subTest(override=override):
                command = self._command(self.setup.ExtBuild)
                command.build_temp = str(self.cmake_dir)
                with (
                    mock.patch.dict(os.environ, {"MAX_JOBS": "8", **override}, clear=True),
                    mock.patch.object(command, "get_ext_fullpath", return_value=str(self.extdir / "xllm")),
                    mock.patch.object(self.setup, "set_npu_envs"),
                    mock.patch.object(self.setup, "get_cxx_abi", return_value=True),
                    mock.patch.object(self.setup, "configure_ccache"),
                    mock.patch.object(self.setup.subprocess, "check_call"),
                    mock.patch.object(command, "build_cmake_targets") as build,
                ):
                    command.build_extension(self.ext)
                self.assertEqual(build.call_args.args[3].get("OPS_CPU_NUMBER"), expected)
                self.assertIn("-j8", build.call_args.args[2])

    def test_native_build_consumes_kernel_sdk_for_every_target_path(self) -> None:
        for command_type in (self.setup.ExtBuild, self.setup.ExtBuildSingleTest, self.setup.TestUT):
            for device in ("npu", "cuda"):
                with self.subTest(command=command_type.__name__, device=device):
                    command = self._command(command_type, device)
                    command.build_temp = str(self.root / "temp")
                    with (
                        mock.patch.dict(os.environ, {"MAX_JOBS": "2"}, clear=True),
                        mock.patch.object(command, "get_ext_fullpath", return_value=str(self.extdir / "xllm")),
                        mock.patch.object(self.setup, "set_npu_envs"),
                        mock.patch.object(self.setup, "set_cuda_envs"),
                        mock.patch.object(self.setup, "get_cxx_abi", return_value=True),
                        mock.patch.object(self.setup, "configure_ccache"),
                        mock.patch.object(self.setup.subprocess, "check_call") as child,
                        mock.patch.object(command, "build_cmake_targets") as targets,
                    ):
                        command.build_extension(self.ext)
                    child.assert_not_called()
                    targets.assert_called_once()
                    self.assertIn(f"-DXLLMKernel_DIR={self.kernel / 'lib/cmake/XLLMKernel'}", targets.call_args.args[1])

    def test_missing_kernel_sdk_fails_before_any_build_command(self) -> None:
        command = self._command(self.setup.ExtBuild)
        command.build_temp = str(self.root / "temp")
        self.kernel_config.unlink()
        with (
            mock.patch.object(command, "get_ext_fullpath", return_value=str(self.extdir / "xllm")),
            mock.patch.object(self.setup.subprocess, "check_call") as child,
            self.assertRaisesRegex(RuntimeError, "Install xllm-kernel before"),
        ):
            command.build_extension(self.ext)
        child.assert_not_called()

    def test_checkout_without_sdk_stages_a_separate_kernel_wheel(self) -> None:
        project = self.root / "xllm-kernel"
        package = project / "xllm_kernel"
        relative = Path("lib/cmake/XLLMKernel/XLLMKernelConfig.cmake")
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        (project / "setup.py").write_text(
            textwrap.dedent(
                f"""\
                from pathlib import Path
                from setuptools import Extension, setup
                from setuptools.command.build_ext import build_ext

                class BuildKernel(build_ext):
                    def run(self):
                        config = Path(self.build_lib) / "xllm_kernel/{relative.as_posix()}"
                        config.parent.mkdir(parents=True, exist_ok=True)
                        # Rebuilding the native SDK during wheel installation is a failure.
                        with config.open("x") as output:
                            output.write("# local SDK")

                setup(name="xllm-kernel", version="0.1", packages=["xllm_kernel"],
                      ext_modules=[Extension("xllm_kernel.native", sources=[])],
                      cmdclass={{"build_ext": BuildKernel}})
                """
            ),
            encoding="utf-8",
        )
        command = self._command(self.setup.ExtBuild)
        command.build_temp = str(self.root / "build/temp")
        command.distribution.script_args = ["bdist_wheel"]
        dist = self.root / "dist"
        command.distribution.get_command_obj("bdist_wheel").dist_dir = str(dist)
        self.kernel_config.unlink()
        config = command._kernel_config()
        self.assertEqual((config / relative.name).read_text(), "# local SDK")
        self.assertFalse(config.is_relative_to(self.extdir.parent))
        (wheel,) = dist.glob("*.whl")
        with zipfile.ZipFile(wheel) as archive:
            self.assertEqual(archive.read(f"xllm_kernel/{relative}"), b"# local SDK")

    def test_install_uses_only_wheels_from_this_build(self) -> None:
        dist = self.root / "dist"
        dist.mkdir()
        kernel, runtime, stale = (dist / name for name in ("kernel.whl", "runtime.whl", "old.whl"))
        for wheel in (kernel, runtime, stale):
            wheel.touch()
        command = self._command(self.setup.InstallWheel)
        command.distribution.dist_files = [("bdist_wheel", "", str(wheel)) for wheel in (kernel, runtime)]
        with mock.patch.object(command, "run_command"), mock.patch.object(subprocess, "check_call") as install:
            command.run()
        self.assertEqual(install.call_args.args[0][-2:], [str(kernel), str(runtime)])
        self.assertNotIn(str(stale), install.call_args.args[0])

    def test_test_command_builds_the_test_tree(self) -> None:
        for device, cmake in (("npu", "cmake"), ("maca", "cmake_maca")):
            with self.subTest(device=device), mock.patch.object(self.setup.subprocess, "check_call") as call:
                self._build_targets(self._command(self.setup.TestUT, device))

                configure, build = call.call_args_list
                self.assertEqual(configure.args[0][-1], "-DBUILD_TESTING=ON")
                self.assertEqual(build.args[0][0], cmake)
                self.assertEqual(build.args[0][-2:], ["--target", "all_tests"])
                self.assertEqual(build.kwargs["env"], self.env)
                self.assertFalse((self.root / "build" / "xllm").exists())

    def test_command_controls_test_registration_after_opposite_configuration(self) -> None:
        commands = (
            (self.setup.ExtBuild, "ON", "OFF"),
            (self.setup.TestUT, "OFF", "ON"),
            (self.setup.ExtBuildSingleTest, "OFF", "ON"),
        )
        for command_type, previous, expected in commands:
            with self.subTest(command=command_type.__name__):
                command = self._command(command_type)
                with mock.patch.object(self.setup.subprocess, "check_call") as call:
                    command._configure_cmake("cmake", [f"-DBUILD_TESTING={previous}"], self.env)
                self.assertEqual(call.call_args.args[0][-1], f"-DBUILD_TESTING={expected}")

    def test_standalone_mlu_tests_can_import_staged_runtime(self) -> None:
        command = self._command(self.setup.TestUT, "mlu")
        with mock.patch.object(self.setup.subprocess, "check_call"):
            self._build_targets(command)

        installed = self.root / "installed"
        (installed / "xllm").mkdir(parents=True)
        (installed / "xllm" / "__init__.py").write_text(
            "raise RuntimeError('stale installed wheel')\n", encoding="utf-8"
        )
        result = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                "from xllm.compiler.triton import compile; "
                "from xllm.core.kernels.mlu.triton_kernel import fixture_kernel; "
                "assert compile.STAGED and fixture_kernel.STAGED",
            ],
            cwd=self.cmake_dir,
            env={**os.environ, "PYTHONPATH": os.pathsep.join((str(self.extdir.parent), str(installed)))},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_single_test_builds_and_runs_only_selected_target(self) -> None:
        command = self._command(self.setup.ExtBuildSingleTest)
        command.test_name = "slot_buffer_test"
        executable = self.extdir / command.test_name
        executable.touch(mode=0o755)

        with mock.patch.object(self.setup.subprocess, "check_call") as call:
            self._build_targets(command)

        configure, build, run = call.call_args_list
        self.assertEqual(configure.args[0][-1], "-DBUILD_TESTING=ON")
        self.assertEqual(build.args[0][-2:], ["--target", "slot_buffer_test"])
        self.assertEqual(run.args[0], [str(executable)])

    def test_unsupported_test_backend_fails_before_configuration(self) -> None:
        command = self._command(self.setup.TestUT, "musa")
        with (
            mock.patch.object(self.setup.subprocess, "check_call") as call,
            self.assertRaisesRegex(ValueError, "not supported.*musa"),
        ):
            self._build_targets(command)
        call.assert_not_called()

    def test_test_command_builds_before_running_ctest(self) -> None:
        command = self._command(self.setup.TestUT)
        calls = mock.Mock()
        calls.attach_mock(mock.Mock(), "native")
        calls.attach_mock(mock.Mock(), "ctest")
        with (
            mock.patch.object(self.setup.subprocess, "check_call", calls.native),
            mock.patch.object(command, "run_ctest", calls.ctest),
        ):
            self._build_targets(command)
        self.assertEqual([call[0] for call in calls.mock_calls], ["native", "native", "ctest"])
        self.assertEqual(calls.mock_calls[1].args[0][-2:], ["--target", "all_tests"])
        calls.ctest.assert_called_once_with(str(self.cmake_dir))

    def test_test_build_failure_prevents_running_stale_tests(self) -> None:
        command = self._command(self.setup.TestUT)
        with (
            mock.patch.object(
                self.setup.subprocess,
                "check_call",
                side_effect=[None, subprocess.CalledProcessError(1, "cmake")],
            ),
            mock.patch.object(command, "run_ctest") as run_ctest,
            self.assertRaises(subprocess.CalledProcessError),
        ):
            self._build_targets(command)
        run_ctest.assert_not_called()

    def test_setuptools_build_test_dispatches_both_commands_with_build_options(self) -> None:
        distribution = Distribution(
            {
                "ext_modules": [self.ext],
                "cmdclass": {"build_ext": self.setup.ExtBuild, "test": self.setup.TestUT},
                "script_name": "setup.py",
                "script_args": ["build", "test"],
            }
        )
        options = {"device": "npu", "arch": "x86", "dev": True, "tilelang_jobs": 4}
        distribution.command_options = {
            name: {key: ("test", value) for key, value in options.items()} for name in ("build_ext", "test")
        }
        self.assertTrue(distribution.parse_command_line())
        commands = []

        def record_build(command: Command, ext: object) -> None:
            commands.append(type(command))
            self.assertIs(ext, self.ext)
            for key, value in options.items():
                self.assertEqual(getattr(command, key), value)

        with (
            mock.patch.object(self.setup.subprocess, "check_output", return_value=b"cmake version 3.27.0"),
            mock.patch.object(self.setup.ExtBuild, "build_extension", autospec=True, side_effect=record_build),
        ):
            distribution.run_commands()
        self.assertEqual(commands, [self.setup.ExtBuild, self.setup.TestUT])

    def test_diffusion_wheel_cleans_only_its_own_test_artifacts(self) -> None:
        project = self.root / "xllm-diffusion"
        module = self._diffusion_setup()
        extension = module.DiffusionExtension(self.root / "installed_runtime", self.kernel, "npu", True)
        distribution = Distribution({"ext_modules": [extension]})
        command = module.NativeWheel(distribution)
        build = module.DiffusionBuild(distribution)
        build.build_lib = str(project / "build" / "lib")
        package = Path(build.get_ext_fullpath(extension.path)).parent
        package.mkdir(parents=True)
        test_binary = package / "dit_request_test"
        test_binary.touch()
        test_library = package / "libnative_library_valid_fixture.so"
        test_library.touch()
        runtime_library = package / "libnative_library.so"
        runtime_library.touch()
        product_binary = package / "xllm_diffusion"
        product_binary.touch()
        sdk_test_helper = package / "lib/cmake/XLLM/cc_test.cmake"
        sdk_test_helper.parent.mkdir(parents=True)
        sdk_test_helper.touch()
        core_test = self.extdir / "batch_test"
        core_test.touch()

        with (
            mock.patch.object(command, "get_finalized_command", return_value=build),
            mock.patch.object(command, "run_command"),
            mock.patch.object(bdist_wheel, "run"),
        ):
            command.run()

        self.assertFalse(test_binary.exists())
        self.assertFalse(test_library.exists())
        self.assertTrue(runtime_library.is_file())
        self.assertTrue(product_binary.is_file())
        self.assertTrue(sdk_test_helper.is_file())
        self.assertTrue(core_test.is_file())

    def test_wheel_builds_product_without_invoking_tests(self) -> None:
        for device, skip in (
            ("npu", False),
            ("npu", True),
            ("musa", False),
        ):
            with self.subTest(device=device, skip=skip):
                command = self._command(self.setup.BuildDistWheel, device)
                builder = self._command(self.setup.ExtBuild, device)
                builder.build_lib = str(self.root / "build/lib")
                with (
                    mock.patch.dict(os.environ, {"SKIP_TEST": "1"} if skip else {}, clear=True),
                    mock.patch.object(command, "get_finalized_command", return_value=builder),
                    mock.patch.object(command, "run_command") as run,
                    mock.patch.object(self.setup, "get_base_dir", return_value=str(self.root)),
                    mock.patch.object(bdist_wheel, "run"),
                ):
                    command.run()
                self.assertEqual(run.call_args_list, [mock.call("build")])
                self.assertTrue(command.skip_build)
                self.assertFalse(self.setup.InstallWheel._building_wheel)


if __name__ == "__main__":
    unittest.main()

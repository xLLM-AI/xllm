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
# ==============================================================================

"""Verify serving arguments and bundled operators for packaged entry points."""

import json
import os
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import xllm
from xllm._npu_runtime import configure_npu_runtime
from xllm.entrypoints import launch_server, server_process
from xllm.launch_server import launch_server as serve

_CC = shutil.which("cc")
_COMPILER_PATH = os.environ.get("PATH", os.defpath)


def _stage_omni(root: Path) -> None:
    subprocess.run(
        [sys.executable, "setup.py", "build_py", "--build-lib", str(root)],
        cwd=Path(__file__).resolve().parents[2] / "xllm-omni",
        check=True,
        stdout=subprocess.DEVNULL,
    )


class LaunchServerArgumentsTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="xllm serve arguments ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.binary = self.root / "server"
        self.binary.write_text(
            f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        self.binary.chmod(0o755)

    def _run_cli(self, *args: str, module: str = "xllm") -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", module, *args],
            cwd=Path(xllm.__file__).parent.parent,
            env={**os.environ, "PYTHONPATH": str(self.root)},
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    def _run_serve(self, *args: str, module: str = "xllm") -> subprocess.CompletedProcess[str]:
        return self._run_cli("serve", *args, "--binary-path", str(self.binary), "--no-log-files", module=module)

    def test_video_shutdown_drains_leader_before_workers(self) -> None:
        leader, worker = mock.Mock(), mock.Mock()
        previous = signal.getsignal(signal.SIGINT)
        leader.wait.side_effect = lambda timeout: signal.raise_signal(signal.SIGINT)
        leader.poll.side_effect = [KeyboardInterrupt, 0, 0]
        worker.poll.side_effect = [None, 0]
        worker.terminate.side_effect = lambda: leader.wait.assert_called_once_with(timeout=75)
        processes = [server_process.ServerProcess(i, proc, None) for i, proc in enumerate((leader, worker))]
        self.assertEqual(server_process._wait_for_processes(processes, drain_timeout=75), 130)
        worker.terminate.assert_called_once()
        self.assertEqual(signal.getsignal(signal.SIGINT), previous)

    def test_video_timeout_is_launcher_only(self) -> None:
        _stage_omni(self.root)
        (self.root / "model_index.json").write_text('{"_class_name": "MiniMaxH3ModularPipeline"}', encoding="utf-8")
        result = self._run_serve(str(self.root), "--video-drain-timeout=75", "--dit_video_encoder_device=cpu")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("--video-drain-timeout=75", json.loads(result.stdout))
        self.assertNotEqual(self._run_serve(str(self.root), "--video-drain-timeout=-1").returncode, 0)
        self.assertIn("--video-drain-timeout", self._run_serve(str(self.root), "--help").stdout)

    def test_model_forms_preserve_server_flag_values(self) -> None:
        model_path = str(self.root / "model with spaces")
        for model_args, expected in (
            ([model_path], [f"--model={model_path}"]),
            ([f"--model={model_path}"], [f"--model={model_path}"]),
            (["--model", model_path], ["--model", model_path]),
        ):
            with self.subTest(model_args=model_args):
                result = self._run_serve(*model_args, "--port", "8015", "--devices", "npu:0", "--enable_graph=false")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    json.loads(result.stdout),
                    [
                        "--port=8015",
                        "--nnodes=1",
                        "--node_rank=0",
                        *expected,
                        "--devices",
                        "npu:0",
                        "--enable_graph=false",
                    ],
                )

    def test_top_level_help_only_advertises_serve(self) -> None:
        result = self._run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("xllm serve MODEL_PATH", result.stdout)
        self.assertNotIn("--model", result.stdout)
        self.assertNotIn("--dit_", result.stdout)

    def test_host_build_with_only_omni_package_marker_launches_language_model(self) -> None:
        package = self.root / "xllm_omni"
        package.mkdir()
        (package / "__init__.py").touch()
        result = self._run_serve("/models/chat")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--model=/models/chat", json.loads(result.stdout))

    def test_explicit_language_backend_does_not_import_omni(self) -> None:
        omni = self.root / "xllm_omni"
        omni.mkdir()
        (omni / "__init__.py").write_text("raise AssertionError('unexpected Omni import')\n", encoding="utf-8")
        for backend in ("llm", "vlm"):
            with self.subTest(backend=backend):
                result = self._run_serve("/models/chat", f"--backend={backend}", "--dry-run")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"--backend={backend}", result.stderr)

    def test_model_arguments_require_serve_before_model_selection(self) -> None:
        (self.root / "model_index.json").write_text("{", encoding="utf-8")
        for args in ([f"--model={self.root}"], ["--model", str(self.root)], [str(self.root)]):
            with self.subTest(args=args):
                result = self._run_cli(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("xllm serve MODEL_PATH", result.stderr)
                self.assertNotIn("Invalid pipeline index", result.stderr)
                self.assertNotIn("rank 0 (port", result.stderr)

    def test_module_help_uses_public_command(self) -> None:
        for module in ("xllm", "xllm.launch_server"):
            with self.subTest(module=module):
                result = self._run_serve("--help", module=module)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage: xllm serve", result.stdout)
                self.assertNotIn("--video-drain-timeout", result.stdout)

    def test_config_only_launch_preserves_server_flag_values(self) -> None:
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps({"model": "/models/from-config", "port": 8020}), encoding="utf-8")
        for module in ("xllm", "xllm.launch_server"):
            with self.subTest(module=module):
                result = self._run_serve("--config_json_file", str(config_path), "--devices", "npu:0", module=module)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    json.loads(result.stdout),
                    [
                        f"--config_json_file={config_path}",
                        "--port=8020",
                        "--nnodes=1",
                        "--node_rank=0",
                        "--devices",
                        "npu:0",
                    ],
                )

    def test_positional_model_rejects_explicit_model_before_launch(self) -> None:
        for model_args in (["--model=/models/other"], ["--model", "/models/other"]):
            with self.subTest(model_args=model_args):
                result = self._run_serve("/models/positional", *model_args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("specify the model either as MODEL_PATH or with --model, not both", result.stderr)
                self.assertEqual(result.stdout, "")


class ServerSelectionTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="xllm selection ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.model = self.root / "model with spaces"
        self.model.mkdir()
        self.index = self.model / "model_index.json"
        package = self.root / "xllm"
        package.mkdir()
        host = package / "xllm"
        host.touch(mode=0o755)
        _stage_omni(self.root)
        self.library = self.root / "xllm_omni" / "libxllm_omni.so"
        self.library.touch()

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "xllm", *args, "--dry-run"],
            cwd=Path(xllm.__file__).parent.parent,
            env={**os.environ, "PYTHONPATH": str(self.root)},
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    def test_python_only_rebuild_drops_old_omni_files_and_preserves_host(self) -> None:
        stale = [
            self.root / name
            for name in (
                "xllm/python/dit/registry.py",
                "xllm/include/xllm-omni/proto/dit.pb.h",
                "xllm/libxllm_omni.so",
                "xllm_omni/include/xllm-omni/proto/dit.pb.h",
            )
        ]
        for path in stale:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        _stage_omni(self.root)
        for path in [*stale, self.library]:
            self.assertFalse(path.exists(), path)
        self.assertTrue((self.root / "xllm/xllm").is_file())
        self.assertTrue((self.root / "xllm_omni/python/dit/registry.py").is_file())
        self.assertTrue((self.root / "xllm_omni/entrypoints/launch_server.py").is_file())

    def test_root_script_launches_diffusion_ranks_from_outside_checkout(self) -> None:
        self.index.write_text('{"_class_name": "WanImageToVideoPipeline"}', encoding="utf-8")
        script = Path(__file__).resolve().parents[2] / "launch_server.py"
        result = subprocess.run(
            [sys.executable, str(script), "serve", str(self.model), "--nnodes=2", "--port=8112", "--dry-run"],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": str(self.root)},
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("-m xllm_omni.entrypoints.launch_server --port=8112 --nnodes=2 --node_rank=0", result.stderr)
        self.assertIn("-m xllm_omni.entrypoints.launch_server --port=8113 --nnodes=2 --node_rank=1", result.stderr)

    def test_only_registered_diffusion_models_launch_omni(self) -> None:
        (self.model / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
        self.index.write_text('{"_class_name": "UnrelatedIndex"}', encoding="utf-8")
        result = self._run("serve", str(self.model), "--no-log-files")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(self.root / "xllm" / "xllm"), result.stderr)
        self.assertNotIn("xllm_omni.entrypoints", result.stderr)

        self.index.write_text('{"_class_name": "FluxPipeline"}', encoding="utf-8")
        result = self._run("serve", "--model", str(self.model), "--no-log-files")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("-m xllm_omni.entrypoints.launch_server", result.stderr)

        self.index.rename(self.model / "modular_model_index.json")
        result = self._run("serve", f"--model={self.model}")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("-m xllm_omni.entrypoints.launch_server", result.stderr)

    def test_model_id_and_backend_precedence_match_the_native_flags(self) -> None:
        self.index.write_text('{"_class_name": "CustomPipeline"}', encoding="utf-8")
        config = self.root / "settings.json"
        config.write_text('{"model_id": "FluxPipeline"}', encoding="utf-8")
        args = ("serve", str(self.model), "--config_json_file", str(config), "--no-log-files")
        result = self._run(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("-m xllm_omni.entrypoints.launch_server", result.stderr)

        config.write_text('{"backend": "vlm"}', encoding="utf-8")
        result = self._run(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(self.root / "xllm" / "xllm"), result.stderr)
        self.assertNotIn("xllm_omni.entrypoints", result.stderr)
        result = self._run(*args, "--backend=", "--model_id=FluxPipeline")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("-m xllm_omni.entrypoints.launch_server", result.stderr)

    def test_missing_omni_library_never_falls_back_to_a_language_server(self) -> None:
        self.index.write_text('{"_class_name": "WanImageToVideoPipeline"}', encoding="utf-8")
        # A stale copy under the host must not make a Python-only wheel usable.
        self.library.rename(self.root / "xllm" / self.library.name)
        result = self._run("serve", str(self.model), "--no-log-files")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("lacks diffusion support", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_invalid_primary_index_prevents_all_rank_launches(self) -> None:
        self.index.write_text("{", encoding="utf-8")
        (self.model / "modular_model_index.json").write_text(
            '{"_class_name": "MiniMaxH3ModularPipeline"}', encoding="utf-8"
        )
        result = self._run("serve", str(self.model), "--nnodes=2", "--no-log-files")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Invalid pipeline index", result.stderr)
        self.assertNotIn("rank 0 (port", result.stderr)


class NpuRuntimeTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="xllm packaged runtime ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        environment = mock.patch.dict(
            os.environ,
            {
                "LD_LIBRARY_PATH": "/cann/lib:/external/lib",
                "ASCEND_CUSTOM_OPP_PATH": "/external/vendor",
                "ASCEND_OPP_PATH": "/cann/opp",
            },
            clear=True,
        )
        environment.start()
        self.addCleanup(environment.stop)

    def _make_binary(self, package_dir: Path, *, bundle: bool = True) -> Path:
        package_dir.mkdir(parents=True, exist_ok=True)
        binary = package_dir / "xllm"
        binary.write_text(
            # Inspect the inherited environment before installed site hooks run.
            f"#!{sys.executable} -S\n"
            "import json, os\n"
            "print(json.dumps({name: os.environ.get(name) for name in "
            "('LD_LIBRARY_PATH', 'ASCEND_CUSTOM_OPP_PATH', 'ASCEND_OPP_PATH')}))\n",
            encoding="utf-8",
        )
        binary.chmod(0o755)
        if bundle:
            vendor = package_dir / "opp" / "vendors" / "custom_xllm_math"
            for directory in ("op_api/lib", "op_impl", "op_proto"):
                (vendor / directory).mkdir(parents=True)
            for directory in ("op_impl", "op_proto"):
                (vendor / directory / "operator-resource").write_bytes(b"operator resource")
            (vendor / "op_api" / "lib" / "libcust_opapi.so").write_bytes(b"operator library")
        return binary

    def _assert_bundle_environment(self, package_dir: Path) -> None:
        vendor = package_dir / "opp" / "vendors" / "custom_xllm_math"
        self.assertEqual(os.environ["LD_LIBRARY_PATH"], f"{vendor / 'op_api' / 'lib'}:/cann/lib:/external/lib")
        self.assertEqual(os.environ["ASCEND_CUSTOM_OPP_PATH"], f"{vendor}:/external/vendor")
        self.assertEqual(os.environ["ASCEND_OPP_PATH"], "/cann/opp")

    def _run_offline_export(self, package_dir: Path, *, bundle: bool, npu: bool) -> None:
        self._make_binary(package_dir, bundle=bundle)
        source_package = Path(xllm.__file__).parent
        for name in ("__init__.py", "_npu_runtime.py"):
            shutil.copy2(source_package / name, package_dir / name)

        expected_environment = {
            name: os.environ[name] for name in ("LD_LIBRARY_PATH", "ASCEND_CUSTOM_OPP_PATH", "ASCEND_OPP_PATH")
        }
        if bundle:
            vendor = package_dir / "opp" / "vendors" / "custom_xllm_math"
            expected_environment["LD_LIBRARY_PATH"] = (
                f"{vendor / 'op_api' / 'lib'}:{expected_environment['LD_LIBRARY_PATH']}"
            )
            expected_environment["ASCEND_CUSTOM_OPP_PATH"] = (
                f"{vendor}:{expected_environment['ASCEND_CUSTOM_OPP_PATH']}"
            )
        check_environment = textwrap.dedent(
            f"""
            import os
            expected = {expected_environment!r}
            actual = {{name: os.environ.get(name) for name in expected}}
            assert actual == expected, (actual, expected)
            """
        )
        if npu:
            (package_dir.parent / "torch_npu.py").write_text(
                check_environment + "INITIALIZED = True\n", encoding="utf-8"
            )

        # Use a Python module in place of the native extension, preserving the
        # actual lazy loader and torch_npu import without requiring either SDK.
        export = package_dir / "offline_export.py"
        export.write_text(
            check_environment
            + f"import sys\nassert ('torch_npu' in sys.modules) is {npu!r}\n"
            + ("assert sys.modules['torch_npu'].INITIALIZED\n" if npu else "")
            + "LOADED = True\n",
            encoding="utf-8",
        )
        script = textwrap.dedent(
            f"""
            import sys
            from unittest import mock
            import xllm

            def load_operator_library(path: str, mode: int) -> None:
                assert {bundle!r}
                assert ('torch_npu' in sys.modules) is {npu!r}
                assert path == {str(package_dir / "opp/vendors/custom_xllm_math/op_api/lib/libcust_opapi.so")!r}

            assert 'torch_npu' not in sys.modules
            assert 'xllm_export' not in sys.modules
            with (
                mock.patch.object(xllm, '_find_export_so_path', return_value={str(export)!r}),
                mock.patch('xllm._npu_runtime.ctypes.CDLL', side_effect=load_operator_library) as preload,
            ):
                from xllm import xllm_export
            assert preload.call_count == {int(bundle)}
            assert xllm_export.LOADED
            assert sys.modules['xllm_export'] is xllm_export
            assert 'torch' not in sys.modules
            """
        )
        result = subprocess.run(
            [sys.executable, "-S", "-c", script],
            cwd=package_dir.parent,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_offline_export_registers_bundle_before_torch_npu_import(self) -> None:
        self._run_offline_export(self.root / "installed" / "xllm", bundle=True, npu=True)

    def test_offline_export_without_bundle_preserves_external_npu_environment(self) -> None:
        self._run_offline_export(self.root / "installed" / "xllm", bundle=False, npu=True)

    def test_offline_export_without_bundle_or_torch_npu_remains_supported(self) -> None:
        self._run_offline_export(self.root / "installed" / "xllm", bundle=False, npu=False)

    def _build_native_offline_fixture(self) -> tuple[Path, Path]:
        package = self.root / "installed" / "xllm"
        self._make_binary(package)
        for name in ("__init__.py", "_npu_runtime.py"):
            shutil.copy2(Path(xllm.__file__).parent / name, package / name)
        (package.parent / "torch_npu.py").write_text("INITIALIZED = True\n", encoding="utf-8")
        bundled = package / "opp/vendors/custom_xllm_math/op_api/lib"
        external = self.root / "external-vendor"
        external.mkdir()

        def compile_library(source: str, output: Path, *options: str) -> None:
            result = subprocess.run(
                [_CC, "-shared", "-fPIC", "-x", "c", "-", "-o", str(output), *options],
                input=source,
                env=dict(os.environ, PATH=_COMPILER_PATH),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        for directory, revision in ((bundled, 7), (external, 99)):
            compile_library(
                f"int operator_revision(void) {{ return {revision}; }}\n",
                directory / "libcust_opapi.so",
                "-Wl,-soname,libcust_opapi.so",
            )
        compile_library(
            "#include <Python.h>\n"
            "extern int operator_revision(void);\n"
            "PyMODINIT_FUNC PyInit_xllm_export(void) {\n"
            '  static struct PyModuleDef definition = {PyModuleDef_HEAD_INIT, "xllm_export", NULL, -1, NULL};\n'
            "  PyObject *module = PyModule_Create(&definition);\n"
            '  if (module) PyModule_AddIntConstant(module, "OPERATOR_REVISION", operator_revision());\n'
            "  return module;\n"
            "}\n",
            package / f"xllm_export{sysconfig.get_config_var('EXT_SUFFIX')}",
            f"-I{sysconfig.get_paths()['include']}",
            f"-L{bundled}",
            "-lcust_opapi",
            "-Wl,--enable-new-dtags,-rpath,$ORIGIN/opp/vendors/custom_xllm_math/op_api/lib",
        )
        return package, external

    def _run_native_offline_fixture(self, package: Path, external: Path, script: str) -> None:
        environment = dict(os.environ, LD_LIBRARY_PATH=str(external))
        result = subprocess.run(
            [sys.executable, "-S", "-c", script],
            cwd=package.parent,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipUnless(sys.platform.startswith("linux") and _CC, "ELF loader and a C compiler are required")
    def test_offline_extension_prefers_bundle_over_startup_library_search_path(self) -> None:
        package, external = self._build_native_offline_fixture()
        # Prove that startup LD_LIBRARY_PATH would win over the extension's
        # RUNPATH without the package's in-process library initialization.
        self._run_native_offline_fixture(
            package,
            external,
            "import importlib.util, xllm\n"
            "spec = importlib.util.spec_from_file_location('xllm_export', xllm._find_export_so_path())\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "assert module.OPERATOR_REVISION == 99\n",
        )
        self._run_native_offline_fixture(
            package,
            external,
            "from pathlib import Path\n"
            "from xllm import xllm_export\n"
            "assert xllm_export.OPERATOR_REVISION == 7\n"
            "maps = Path('/proc/self/maps').read_text()\n"
            f"assert {str(external / 'libcust_opapi.so')!r} not in maps\n"
            f"assert {str(package / 'opp/vendors/custom_xllm_math/op_api/lib/libcust_opapi.so')!r} in maps\n",
        )

    @unittest.skipUnless(sys.platform.startswith("linux") and _CC, "ELF loader and a C compiler are required")
    def test_offline_extension_without_bundle_keeps_external_operator_library(self) -> None:
        package, external = self._build_native_offline_fixture()
        shutil.rmtree(package / "opp")
        self._run_native_offline_fixture(
            package,
            external,
            "from xllm import xllm_export\nassert xllm_export.OPERATOR_REVISION == 99\n",
        )

    @unittest.skipUnless(sys.platform.startswith("linux") and _CC, "ELF loader and a C compiler are required")
    def test_unloadable_bundle_fails_without_using_external_operator_library(self) -> None:
        package, external = self._build_native_offline_fixture()
        library = package / "opp/vendors/custom_xllm_math/op_api/lib/libcust_opapi.so"
        library.write_bytes(b"invalid ELF library")
        self._run_native_offline_fixture(
            package,
            external,
            "import sys\n"
            "try:\n"
            "    from xllm import xllm_export\n"
            "except OSError as error:\n"
            f"    assert {str(library)!r} in str(error)\n"
            "else:\n"
            "    raise AssertionError('invalid bundle was ignored')\n"
            "assert 'xllm_export' not in sys.modules\n",
        )

    def test_registers_optional_aicpu_vendor_beside_selected_binary(self) -> None:
        binary = self._make_binary(self.root / "wheel/xllm")
        legacy = binary.parent / "opp/vendors/custom_xllm_math"
        opp = binary.parent.parent / "xllm_kernel/ascendc_opp"
        core = opp / "xllm_kernel"
        math = opp / "xllm_kernel_math"
        core.mkdir(parents=True)

        configure_npu_runtime(str(binary))
        self.assertEqual(
            os.environ["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep), [str(legacy), str(core), "/external/vendor"]
        )

        math.mkdir()
        configure_npu_runtime(str(binary))
        configure_npu_runtime(str(binary))
        self.assertEqual(
            os.environ["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep),
            [str(legacy), str(core), str(math), "/external/vendor"],
        )

    def test_existing_duplicates_are_removed_without_dropping_empty_search_entries(self) -> None:
        binary = self._make_binary(self.root / "installed")
        vendor = binary.parent / "opp" / "vendors" / "custom_xllm_math"
        library_dir = vendor / "op_api" / "lib"
        os.environ["LD_LIBRARY_PATH"] = f"/cann/lib::{library_dir}:/cann/lib"
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = f"/external/vendor:{vendor}:/external/vendor"

        configure_npu_runtime(str(binary))

        self.assertEqual(os.environ["LD_LIBRARY_PATH"], f"{library_dir}:/cann/lib:")
        self.assertEqual(os.environ["ASCEND_CUSTOM_OPP_PATH"], f"{vendor}:/external/vendor")

        configured = dict(os.environ)
        configure_npu_runtime(str(binary))
        self.assertEqual(dict(os.environ), configured)

    def test_missing_environment_variables_are_initialized_without_empty_path_entries(self) -> None:
        binary = self._make_binary(self.root / "installed")
        os.environ.pop("LD_LIBRARY_PATH")
        os.environ.pop("ASCEND_CUSTOM_OPP_PATH")

        configure_npu_runtime(str(binary))

        vendor = binary.parent / "opp" / "vendors" / "custom_xllm_math"
        self.assertEqual(os.environ["LD_LIBRARY_PATH"], str(vendor / "op_api" / "lib"))
        self.assertEqual(os.environ["ASCEND_CUSTOM_OPP_PATH"], str(vendor))

    def test_corrupt_bundle_fails_before_changing_environment(self) -> None:
        (self.root / "xllm_kernel" / "ascendc_opp" / "xllm_kernel").mkdir(parents=True)
        for missing in ("op_api/lib/libcust_opapi.so", "op_impl", "op_proto"):
            with self.subTest(missing=missing):
                binary = self._make_binary(self.root / missing.replace("/", "_"))
                path = binary.parent / "opp" / "vendors" / "custom_xllm_math" / missing
                if path.is_file():
                    path.unlink()
                else:
                    (path / "operator-resource").unlink()
                    path.rmdir()
                original = os.environ.copy()

                with self.assertRaisesRegex(RuntimeError, "Incomplete bundled xllm_ops") as raised:
                    configure_npu_runtime(str(binary))

                self.assertIn(str(path), str(raised.exception))
                self.assertEqual(dict(os.environ), original)

    def test_empty_operator_resource_directory_is_reported_as_incomplete(self) -> None:
        binary = self._make_binary(self.root / "installed")
        resource = binary.parent / "opp" / "vendors" / "custom_xllm_math" / "op_impl" / "operator-resource"
        resource.unlink()

        with self.assertRaisesRegex(RuntimeError, "missing or empty"):
            configure_npu_runtime(str(binary))

    def test_broken_bundle_symlink_is_reported_as_incomplete(self) -> None:
        binary = self._make_binary(self.root / "installed", bundle=False)
        (binary.parent / "opp").symlink_to(self.root / "missing-operators", target_is_directory=True)

        with self.assertRaisesRegex(RuntimeError, "Incomplete bundled xllm_ops"):
            configure_npu_runtime(str(binary))

    def test_binary_symlink_uses_operators_belonging_to_its_actual_binary(self) -> None:
        binary = self._make_binary(self.root / "installed")
        alias = self.root / "xllm-alias"
        alias.symlink_to(binary)

        configure_npu_runtime(str(alias))

        self._assert_bundle_environment(binary.parent)

    def test_start_process_passes_operator_paths_to_the_child(self) -> None:
        binary = self._make_binary(self.root / "installed")
        log_dir = self.root / "logs"

        for signum in (signal.SIGINT, signal.SIGTERM):
            self.addCleanup(signal.signal, signum, signal.getsignal(signum))
        status = serve(["--binary-path", str(binary), "--log-dir", str(log_dir)])
        self.assertEqual(status, 0)
        child_environment = json.loads((log_dir / "node_0.log").read_text(encoding="utf-8"))
        self._assert_bundle_environment(binary.parent)
        self.assertEqual(child_environment, {key: os.environ[key] for key in child_environment})

    def test_source_launcher_uses_installed_binary_bundle(self) -> None:
        install_root = self.root / "site-packages"
        binary = self._make_binary(install_root / "xllm")
        with (
            mock.patch.object(server_process, "_package_dir", return_value=str(self.root / "missing")),
            mock.patch.object(sys, "path", [str(install_root)]),
        ):
            selected = launch_server._resolve_binary_path(None)

        configure_npu_runtime(selected)

        self.assertEqual(selected, str(binary))
        self._assert_bundle_environment(binary.parent)

    def test_external_binary_override_does_not_use_launchers_bundle(self) -> None:
        installed = self._make_binary(self.root / "installed")
        external = self._make_binary(self.root / "external", bundle=False)
        original = os.environ.copy()
        with mock.patch.object(server_process, "__file__", str(installed.parent / "entrypoints" / "server_process.py")):
            selected = launch_server._resolve_binary_path(str(external))
            configure_npu_runtime(selected)

        self.assertEqual(dict(os.environ), original)

    def test_server_help_prepares_the_bundle_before_running_the_binary(self) -> None:
        binary = self._make_binary(self.root / "installed")

        result = subprocess.run(
            # Skip site hooks that prepend operator directories before the launcher runs.
            [sys.executable, "-S", "-m", "xllm", "serve", "--binary-path", str(binary), "--help"],
            cwd=Path(xllm.__file__).parent.parent,
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("xllm server options:", result.stdout)
        environment = json.loads(result.stdout.splitlines()[-1])
        with mock.patch.dict(os.environ, environment):
            self._assert_bundle_environment(binary.parent)


if __name__ == "__main__":
    unittest.main()

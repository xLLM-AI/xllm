# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Build Python kernels and the optional NPU device binding."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


def _triton_binary_dir(project: Path, build_temp: Path) -> Path:
    if prebuilt := os.environ.get("TRITON_BINARY_PATH"):
        triton = Path(prebuilt).resolve()
    else:
        repository = project.parent
        triton = build_temp / "triton_npu/binary"
        # The builder and its compiler subprocess both import scripts.logger.
        python_path = os.pathsep.join(filter(None, (str(repository), os.getenv("PYTHONPATH"))))
        subprocess.run(
            [
                sys.executable,
                str(repository / "scripts/build_support/npu_triton.py"),
                "--source-dir",
                str(project / "csrc/npu/triton_adapter/kernels"),
                "--binary-dir",
                str(triton),
            ],
            cwd=repository,
            env={**os.environ, "PYTHONPATH": python_path},
            check=True,
        )
    if not any(triton.glob("*.npubin")):
        raise RuntimeError(f"No Triton NPU binaries found under {triton}")
    return triton


def _stage_tilelang(tilelang: Path, destination: Path) -> None:
    """Keep compiled variants and make manifest paths relative to the installed package."""
    if destination.exists():
        shutil.rmtree(destination)
    for artifact in tilelang.rglob("*"):
        if not artifact.is_file() or (artifact.suffix not in (".o", ".inc") and artifact.name != "manifest.json"):
            continue
        target = destination / artifact.relative_to(tilelang)
        target.parent.mkdir(parents=True, exist_ok=True)
        if artifact.name != "manifest.json":
            shutil.copy2(artifact, target)
            continue
        manifest = json.loads(artifact.read_text())
        for key in ("variants_inc", "registry_inc"):
            if key in manifest:
                installed = destination / Path(manifest[key]).relative_to(tilelang)
                manifest[key] = os.path.relpath(installed, target.parent)
        for variant in manifest["variants"]:
            installed = destination / Path(variant["compiled_binary"]).relative_to(tilelang)
            variant["compiled_binary"] = os.path.relpath(installed, target.parent)
        target.write_text(json.dumps(manifest, indent=2) + "\n")


def _build_native_sdk(build_temp: str, build_lib: str, inplace: bool, compute_unit: str | None = None) -> None:
    import torch

    project = Path(__file__).resolve().parent
    repository = project.parent
    sys.path.insert(0, str(repository))
    from scripts.logger import logger

    build = Path(build_temp).resolve() / "native_sdk"
    prefix = build / "install"
    prefixes = [torch.utils.cmake_prefix_path, str(Path(build_temp).resolve() / "glog/install")]
    prefixes.extend(str(path) for path in (repository / "build").glob("cmake.*/vcpkg_installed/*") if path.is_dir())
    prefixes.extend(os.environ.get("CMAKE_PREFIX_PATH", "").split(os.pathsep))
    command = [
        "cmake",
        "-S",
        str(project),
        "-B",
        str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_PREFIX_PATH={';'.join(filter(None, prefixes))}",
        f"-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        f"-DUSE_NPU={'ON' if compute_unit else 'OFF'}",
    ]
    if compute_unit:
        from scripts.build_support.env import set_npu_envs
        from scripts.build_support.utils import get_ascend_platform

        set_npu_envs()
        command.append(f"-DTORCH_NPU_ROOT={os.environ['PYTORCH_NPU_INSTALL_PATH']}")
        tilelang = Path(build_temp).resolve() / "tilelang"
        jobs = os.environ.get("TILELANG_JOBS") or os.environ.get("MAX_JOBS") or "8"
        logger.info("Compiling the kernel package's TileLang artifacts")
        subprocess.run(
            [
                sys.executable,
                str(repository / "xllm/compiler/tilelang_launcher.py"),
                "compile-kernels",
                "--target",
                "ascend",
                "--output-root",
                str(tilelang),
                "--device",
                get_ascend_platform(),
                "--jobs",
                jobs,
            ],
            cwd=repository,
            check=True,
        )
        triton = _triton_binary_dir(project, Path(build_temp).resolve())

    logger.info("Building the installable kernel C++ SDK")
    subprocess.run(command, check=True)
    jobs = os.environ.get("MAX_JOBS") or "8"
    subprocess.run(["cmake", "--build", str(build), "--parallel", jobs], check=True)
    if prefix.exists():
        shutil.rmtree(prefix)
    subprocess.run(["cmake", "--install", str(build), "--prefix", str(prefix)], check=True)
    outputs = [Path(build_lib) / "xllm_kernel"]
    if inplace:
        outputs.append(project / "python/xllm_kernel")
    for output in outputs:
        for component in ("include", "lib"):
            destination = output / component
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(prefix / component, destination)
        if not compute_unit:
            continue
        _stage_tilelang(tilelang, output / "tilelang")
        destination = output / "triton_npu/binary"
        if destination.resolve() == triton:
            continue
        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True)
        for artifact in triton.iterdir():
            if artifact.is_file() and artifact.suffix in (".npubin", ".json"):
                shutil.copy2(artifact, destination)


extensions = []
commands = {}
if (npu_spec := find_spec("torch_npu")) is not None:
    from torch.utils import cmake_prefix_path
    from torch.utils.cpp_extension import BuildExtension, CppExtension

    npu_root = Path(npu_spec.origin).parent
    ascend_root = Path(os.environ.get("NPU_HOME_PATH") or os.environ["ASCEND_HOME_PATH"])
    atb_root = Path(os.environ["ATB_HOME_PATH"])
    ascendc_opp = Path("xllm_kernel/ascendc_opp")
    compiler_launcher = f"-DCMAKE_CXX_COMPILER_LAUNCHER={shutil.which('ccache') or ''}"

    class NpuBuildExtension(BuildExtension):
        def build_extensions(self) -> None:
            from torch import _C

            build = Path(self.build_temp).resolve() / "glog"
            prefix = build / "install"
            subprocess.run(
                [
                    "cmake",
                    "-S",
                    str(Path(__file__).resolve().parent / "cmake" / "glog"),
                    "-B",
                    str(build),
                    f"-DCMAKE_INSTALL_PREFIX={prefix}",
                    compiler_launcher,
                    f"-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI={int(_C._GLIBCXX_USE_CXX11_ABI)}",
                ],
                check=True,
            )
            jobs = os.environ.get("MAX_JOBS") or os.environ.get("OPS_CPU_NUMBER") or "8"
            subprocess.run(["cmake", "--build", str(build), "--target", "install", "--parallel", jobs], check=True)
            for extension in self.extensions:
                extension.include_dirs.insert(0, str(prefix / "include"))
                # Keep Torch headers from replacing glog's LOG/CHECK macros.
                extension.define_macros.extend([("GLOG_STATIC_DEFINE", "1"), ("C10_USE_GLOG", "1")])
                extension.extra_objects.append(str(prefix / "lib" / "libglog.a"))
                # Keep the binding's logging state separate from an embedding host.
                extension.extra_link_args.append("-Wl,--exclude-libs,libglog.a")
            super().build_extensions()

        def run(self) -> None:
            super().run()

            compute_unit = os.environ.get("ASCEND_COMPUTE_UNIT")
            if not compute_unit:
                from torch_npu import _C

                soc_version = _C._npu_get_soc_version()
                compute_unit = (
                    "ascend910b" if soc_version < 250 else "ascend950" if soc_version == 260 else "ascend910_93"
                )

            source = Path(__file__).resolve().parent / "csrc" / "ascendc"
            build = Path(self.build_temp).resolve() / "ascendc"
            subprocess.run(
                [
                    "cmake",
                    "-S",
                    str(source),
                    "-B",
                    str(build),
                    "-DCMAKE_BUILD_TYPE=Release",
                    compiler_launcher,
                    f"-DCMAKE_PREFIX_PATH={cmake_prefix_path}",
                    f"-DTORCH_NPU_ROOT={npu_root}",
                    f"-DASCEND_CANN_PACKAGE_PATH={ascend_root}",
                    f"-DASCEND_COMPUTE_UNIT={compute_unit}",
                ],
                check=True,
            )
            jobs = os.environ.get("MAX_JOBS") or os.environ.get("OPS_CPU_NUMBER") or "8"
            subprocess.run(
                ["cmake", "--build", str(build), "--target", "binary", "all", "--parallel", jobs], check=True
            )

            with tempfile.TemporaryDirectory(dir=build) as output:
                subprocess.run(["cmake", "--install", str(build), "--prefix", output], check=True)
                vendors = Path(output) / "packages/vendors"
                vendor = vendors / "xllm_kernel"
                headers = vendor / "op_api/include"
                (headers / "aclnn_xllm_kernel_gamma_add_rms_norm.h").unlink(missing_ok=True)
                gamma = source / "gamma_add_rms_norm"
                for header in ("aclnn_gamma_add_rms_norm.h", "aclnn_util.h"):
                    shutil.copy2(gamma / "op_host/op_api" / header, headers)
                for component in ("moe_init_routing_v3", "moe_grouped_matmul_swiglu_quant", "scatter_nd_update_v2"):
                    packaged_header = headers / f"aclnn_xllm_kernel_{component}.h"
                    if packaged_header.exists():
                        header = source / component / "op_host/op_api" / f"aclnn_{component}.h"
                        shutil.copy2(header, packaged_header)
                for component in ("quant_lightning_indexer_metadata", "sparse_attn_sharedkv_metadata"):
                    metadata_header = source / component / "op_api" / f"aclnn_{component}.h"
                    shutil.copy2(metadata_header, headers)
                chunk_gdn = source / "mega_chunk_gdn/op_host/op_api"
                shutil.copy2(chunk_gdn / "aclnn_mega_chunk_gdn.h", headers / "aclnn_xllm_kernel_mega_chunk_gdn.h")
                recurrent_header = headers / "aclnn_xllm_kernel_recurrent_gated_delta_rule.h"
                if recurrent_header.exists():
                    recurrent_header.unlink()
                    recurrent_gdn = source / "recurrent_gated_delta_rule/op_host/op_api"
                    shutil.copy2(recurrent_gdn / "aclnn_recurrent_gated_delta_rule.h", headers)
                for component in ("dispatch_ffn_combine", "dispatch_gmm_combine_decode"):
                    generated_header = headers / f"aclnn_xllm_kernel_{component}_op.h"
                    if generated_header.exists():
                        header = source / component / "op_host/op_api" / f"aclnn_xllm_kernel_{component}.h"
                        shutil.copy2(header, headers)
                shutil.copy2(gamma / "CANN_LICENSE.txt", vendor)
                for provenance in sorted(source.glob("*/SOURCE.txt")):
                    shutil.copy2(provenance, vendor / f"{provenance.parent.name}_SOURCE.txt")
                paths = [Path(self.build_lib)]
                if self.inplace:
                    paths.append(Path("python"))
                for package in paths:
                    destination = package / ascendc_opp
                    if destination.exists():
                        shutil.rmtree(destination)
                    shutil.copytree(vendors, destination, symlinks=True)
            _build_native_sdk(self.build_temp, self.build_lib, self.inplace, compute_unit)

        def get_outputs(self) -> list[str]:
            native = Path(self.build_lib) / "xllm_kernel"
            return [*super().get_outputs(), *(str(path) for path in native.rglob("*") if path.is_file())]

    extensions.append(
        CppExtension(
            "xllm_kernel._atb",
            sources=[
                "csrc/atb/matmul_ein_sum.cpp",
                "csrc/atb/reshape_paged_cache.cpp",
                "csrc/npu/collectives.cpp",
                "csrc/npu/cp_context.cpp",
                "csrc/npu/decode_graph_metadata.cpp",
                "csrc/npu/gamma_add_rms_norm.cpp",
                "csrc/npu/gdn.cpp",
                "csrc/npu/grouped_matmul.cpp",
                "csrc/npu/hyper_connection.cpp",
                "csrc/npu/inplace_partial_rotary_mul.cpp",
                "csrc/npu/laser_attention_binding.cpp",
                "csrc/npu/lightning_indexer.cpp",
                "csrc/npu/mla_preprocess_v2.cpp",
                "csrc/npu/mega_gdn.cpp",
                "csrc/npu/mega_moe.cpp",
                "csrc/npu/moe.cpp",
                "csrc/npu/moe_collectives_bindings.cpp",
                "csrc/npu/normalization.cpp",
                "csrc/npu/quant_matmul.cpp",
                "csrc/npu/quantization.cpp",
                "csrc/npu/reshape_paged_cache.cpp",
                "csrc/npu/sparse_attention.cpp",
                "csrc/npu/sparse_indexing.cpp",
                "csrc/npu/deepseek_v41_quant_indexer.cpp",
                "csrc/npu/top_k_top_p.cpp",
                "csrc/npu/sampling_bindings.cpp",
            ],
            include_dirs=[
                str(Path(__file__).resolve().parent),
                str(npu_root / "include"),
                str(npu_root / "include" / "third_party" / "op-plugin"),
                str(ascend_root / "include"),
                str(atb_root / "include"),
            ],
            library_dirs=[str(npu_root / "lib"), str(ascend_root / "lib64"), str(atb_root / "lib")],
            libraries=["torch_npu", "atb", "hccl", "hcomm", "opapi_nn", "dl"],
            extra_compile_args=["-O2", "-fvisibility=hidden", "-fvisibility-inlines-hidden"],
        )
    )
    commands["build_ext"] = NpuBuildExtension.with_options(no_python_abi_suffix=True)

if not extensions:

    class KernelBuildPy(build_py):
        def run(self) -> None:
            super().run()
            build = self.get_finalized_command("build")
            _build_native_sdk(build.build_temp, self.build_lib, self.editable_mode)

    commands["build_py"] = KernelBuildPy

setup(ext_modules=extensions, cmdclass=commands)

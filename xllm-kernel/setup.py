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
from setuptools.command.sdist import sdist

package_root = Path(__file__).resolve().parent
# A checkout shares the compiler with xLLM. The standalone sdist carries the
# same build-time sources, including the type-safe native dispatch header.
tool_root = package_root / "_build_tools"
if not tool_root.is_dir():
    tool_root = package_root.parent


class KernelSourceDistribution(sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        compiler = Path("xllm/compiler/tilelang")
        inputs = [
            Path("scripts/logger.py"),
            Path("xllm/core/kernels/npu/tilelang/dispatch_registry.h"),
            compiler / "targets/ascend/aot/utils.py",
        ]
        for directory in (compiler / "common", compiler / "targets/ascend"):
            inputs.extend(path.relative_to(tool_root) for path in (tool_root / directory).glob("*.py"))
        for source in inputs:
            destination = Path(base_dir) / "_build_tools" / source
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tool_root / source, destination)


extensions = []
commands = {"sdist": KernelSourceDistribution}
if (npu_spec := find_spec("torch_npu")) is not None:
    from torch.utils.cpp_extension import BuildExtension, CppExtension

    npu_root = Path(npu_spec.origin).parent
    ascend_root = Path(os.environ.get("NPU_HOME_PATH") or os.environ["ASCEND_HOME_PATH"])
    atb_root = Path(os.environ["ATB_HOME_PATH"])
    ascendc_vendor = Path("xllm_kernel/ascendc_opp/xllm_kernel")

    def ascend_compute_unit() -> str:
        if compute_unit := os.environ.get("ASCEND_COMPUTE_UNIT"):
            return compute_unit
        from torch_npu import _C

        soc_version = _C._npu_get_soc_version()
        return "ascend910b" if soc_version < 250 else "ascend950" if soc_version == 260 else "ascend910_93"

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
                    f"-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI={int(_C._GLIBCXX_USE_CXX11_ABI)}",
                ],
                check=True,
            )
            jobs = os.environ.get("MAX_JOBS") or os.environ.get("OPS_CPU_NUMBER") or "8"
            subprocess.run(["cmake", "--build", str(build), "--target", "install", "--parallel", jobs], check=True)
            tilelang_build = Path(self.build_temp).resolve() / "tilelang"
            device = {"ascend910b": "a2", "ascend910_93": "a3", "ascend950": "a5"}[ascend_compute_unit()]
            # Keep TVM and the CANN compiler in different Python processes.
            python_path = os.pathsep.join(
                map(str, (tool_root / "xllm", tool_root, package_root / "python", package_root))
            )
            subprocess.run(
                [sys.executable, str(package_root / "build_aot.py"), str(tilelang_build), device],
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join(filter(None, (python_path, os.environ.get("PYTHONPATH")))),
                },
                check=True,
            )
            for path in json.loads((tilelang_build / "manifests.json").read_text()):
                manifest = json.loads(Path(path).read_text())
                extension = self.extensions[0]
                extension.define_macros.append(
                    (f"XLLM_TL_{manifest['kernel_name'].upper()}_REGISTRY_INC", f'"{manifest["registry_inc"]}"')
                )
                objects = [variant["compiled_binary"] for variant in manifest["variants"]]
                extension.extra_objects.extend(objects)
                extension.depends.extend([manifest["registry_inc"], *objects])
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
                    f"-DASCEND_CANN_PACKAGE_PATH={ascend_root}",
                    f"-DASCEND_COMPUTE_UNIT={ascend_compute_unit()}",
                ],
                check=True,
            )
            jobs = os.environ.get("MAX_JOBS") or os.environ.get("OPS_CPU_NUMBER") or "8"
            subprocess.run(
                ["cmake", "--build", str(build), "--target", "binary", "all", "--parallel", jobs], check=True
            )

            with tempfile.TemporaryDirectory(dir=build) as output:
                subprocess.run(["cmake", "--install", str(build), "--prefix", output], check=True)
                vendor = Path(output) / "packages/vendors/xllm_kernel"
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
                kda_source = build / "kda/csrc/ascendc"
                for component in (
                    "chunk_kda_fwd",
                    "recurrent_kda",
                    "chunk_kda_fwd_prepare",
                    "chunk_kda_fwd_finalize",
                    "chunk_fwd_h",
                ):
                    header = kda_source / component / "op_host/op_api" / f"aclnn_{component}.h"
                    contents = header.read_text().replace(
                        "csrc/ascendc/gamma_add_rms_norm/op_host/op_api/aclnn_util.h", "aclnn_util.h"
                    )
                    (headers / f"aclnn_xllm_kernel_{component}.h").write_text(contents)
                chunk_v2 = kda_source / "chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd_v2.h"
                (headers / "aclnn_xllm_kernel_chunk_kda_fwd_v2.h").write_text(
                    chunk_v2.read_text().replace(
                        "csrc/ascendc/gamma_add_rms_norm/op_host/op_api/aclnn_util.h", "aclnn_util.h"
                    )
                )
                shutil.copy2(gamma / "CANN_LICENSE.txt", vendor)
                kda = Path(__file__).resolve().parent / "third_party/flash-linear-attention-npu"
                shutil.copy2(kda / "LICENSE", vendor / "KDA_LICENSE.txt")
                shutil.copy2(kda / "NOTICE", vendor / "KDA_NOTICE.txt")
                shutil.copy2(
                    kda / "LICENSES/CANN-Open-Software-License-Agreement-Version-2.0.txt",
                    vendor / "KDA_CANN_LICENSE.txt",
                )
                paths = [Path(self.build_lib)]
                if self.inplace:
                    paths.append(Path("python"))
                for package in paths:
                    destination = package / ascendc_vendor
                    if destination.exists():
                        shutil.rmtree(destination)
                    shutil.copytree(vendor, destination, symlinks=True)

        def get_outputs(self) -> list[str]:
            vendor = Path(self.build_lib) / ascendc_vendor
            return [*super().get_outputs(), *(str(path) for path in vendor.rglob("*") if path.is_file())]

    extensions.append(
        CppExtension(
            "xllm_kernel._atb",
            sources=[
                *[str(path) for path in sorted(Path("csrc/tilelang").glob("*_wrapper.cpp"))],
                "csrc/atb/matmul_ein_sum.cpp",
                "csrc/atb/reshape_paged_cache.cpp",
                "csrc/npu/collectives.cpp",
                "csrc/npu/cp_context.cpp",
                "csrc/npu/decode_graph_metadata.cpp",
                "csrc/npu/gamma_add_rms_norm.cpp",
                "csrc/npu/gdn.cpp",
                "csrc/npu/kda.cpp",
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
                "csrc/npu/top_k_top_p.cpp",
                "csrc/npu/sampling_bindings.cpp",
            ],
            depends=[str(package_root / "setup.py")],
            include_dirs=[
                str(package_root),
                str(tool_root / "xllm"),
                str(npu_root / "include"),
                str(npu_root / "include" / "third_party" / "op-plugin"),
                str(ascend_root / "include"),
                str(atb_root / "include"),
            ],
            library_dirs=[str(npu_root / "lib"), str(ascend_root / "lib64"), str(atb_root / "lib")],
            libraries=[
                "torch_npu",
                "atb",
                "hccl",
                "hcomm",
                "opapi",
                "dl",
                "ascendc_runtime",
                "runtime",
                "ascendcl",
                "tiling_api",
                "platform",
                "c_sec",
                "ascend_dump",
                "profapi",
                "mmpa",
                "unified_dlog",
            ],
            extra_compile_args=["-O2", "-fvisibility=hidden", "-fvisibility-inlines-hidden"],
        )
    )
    commands["build_ext"] = NpuBuildExtension.with_options(no_python_abi_suffix=True)

setup(ext_modules=extensions, cmdclass=commands)

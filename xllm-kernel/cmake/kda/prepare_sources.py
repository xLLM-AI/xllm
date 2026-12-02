# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Adapt the pinned FLA forward sources in the CMake build directory."""

import argparse
import re
from pathlib import Path


def _prepare_sources(source: Path, output: Path) -> None:
    ascendc = source / "fla/ops/ascendc"
    components = {
        "chunk_kda_fwd": "ChunkKdaFwd",
        "recurrent_kda": "RecurrentKda",
        "chunk_kda_fwd_prepare": "ChunkKdaFwdPrepare",
        "chunk_kda_fwd_finalize": "ChunkKdaFwdFinalize",
        "chunk_fwd_h": "ChunkFwdH",
    }
    mapping: dict[Path, Path] = {}
    for component in (*components, "chunk_gated_delta_rule_fwd_h"):
        parent = "gdn/chunk_gdn_fwd" if component in ("chunk_fwd_h", "chunk_gated_delta_rule_fwd_h") else "kda"
        directory = ascendc / parent / component
        for path in sorted(directory.rglob("*")):
            if path.suffix not in (".cpp", ".h", ".hpp") or "tests" in path.parts:
                continue
            if component == "chunk_gated_delta_rule_fwd_h" and (
                "op_kernel" not in path.parts or path.suffix == ".cpp" or "_preload" in path.name
            ):
                continue
            destination = output / "csrc/ascendc" / component / path.relative_to(directory)
            if path.name == f"{component}.cpp" and path.parent.name == "op_kernel":
                destination = destination.with_name(f"xllm_kernel_{path.name}")
            mapping[path.resolve()] = destination
    gate = "kda_gate_cumsum/op_kernel/kda_gate_cumsum_kernel.h"
    mapping[(ascendc / "kda" / gate).resolve()] = output / "csrc/ascendc" / gate
    for name in (
        "block/block_mmad_pingpong_tla.hpp",
        "block/block_mmad_pingpong_tla_multi.hpp",
        "block/block_mmad_pingpong_tla_preloadA_l1B.hpp",
        "tile/copy_l0c_to_ub.hpp",
        "vector/regbase.hpp",
    ):
        mapping[(ascendc / "common/kernel_utils" / name).resolve()] = (
            output / "csrc/ascendc/kda_common/kernel_utils" / name
        )
    for name in ("tiling_base.h", "tiling_templates_registry.h"):
        mapping[(source / "common/include/tiling_base" / name).resolve()] = (
            output / "csrc/ascendc/kda_common/tiling_base" / name
        )
    names = (*components.values(), "KdaGateCumsum")
    for path, destination in mapping.items():
        contents = path.read_text()

        # The pinned source supports two upstream layouts; the package builds one.
        if path.name == "chunk_kda_fwd_common.h":
            start = contents.index("#if __has_include")
            end = contents.index("\nnamespace KdaForward", start)
            primary = contents[start:end].split('\n#else\n#include "../../chunk_gated_delta_rule_fwd_h/')[0]
            contents = contents[:start] + primary[primary.index("\n") + 1 :] + "\n" + contents[end:]
        if path.name == "chunk_kda_fwd_prepare_tiling_key.h":
            start = contents.index("// SAFE_GATE")
            end = contents.index("} // namespace KdaPrepare", start)
            selection = Path(__file__).with_name("prepare_specializations.inc").read_text()
            contents = contents[:start] + selection + "\n" + contents[end:]
        if path.name == "chunk_kda_fwd_prepare_tiling.cpp":
            start = contents.index("  using namespace KdaPrepare;", contents.index("  const uint64_t gateMode ="))
            contents = (
                contents[:start]
                + """  if (gateDtypeToken != CHUNK_KDA_FWD_PREPARE_TPL_FP32 ||
      betaDtypeToken != CHUNK_KDA_FWD_PREPARE_TPL_FP32 || *useNormPtr ||
      *useBetaPtr || *allowNegPtr || !*useExp2Ptr ||
      outputMode != CHUNK_KDA_FWD_PREPARE_OUTPUT_FORWARD ||
      (*safeGatePtr && !*useGatePtr)) {
    OP_LOGE(context->GetNodeName(),
            "xllm-kernel KDA prepare requires FP32 gate/beta and the pre-normalized forward contract.");
    return ge::GRAPH_FAILED;
  }
"""
                + contents[start:]
            )
        if path.name == "aclnn_chunk_kda_fwd.h":
            contents = contents.replace("aclnnStatus aclnn", "ACLNN_API aclnnStatus aclnn")

        def _include(match: re.Match[str], path: Path = path) -> str:
            name = match[1]
            if name == "aclnn_util.h":
                return '#include "csrc/ascendc/gamma_add_rms_norm/op_host/op_api/aclnn_util.h"'
            for candidate in (path.parent / name, ascendc / "common" / name, source / "common/include" / name):
                target = mapping.get(candidate.resolve())
                if target is not None:
                    return f'#include "{target.relative_to(output)}"'
            return match[0]

        contents = re.sub(r'#include\s+"([^"\n]+)"', _include, contents)
        for name in sorted(names, key=len, reverse=True):
            contents = re.sub(r"\b" + name + r"\b", "XllmKernel" + name, contents)
            contents = contents.replace("aclnn" + name, "aclnnXllmKernel" + name)
        if destination.stem.startswith("xllm_kernel_"):
            component = destination.stem.removeprefix("xllm_kernel_")
            contents = re.sub(r"\b" + component + r"\s*\(", "xllm_kernel_" + component + "(", contents)
        contents = contents.replace("Ops::Transformer::OpTiling", "xllm_kernel::kda::tiling")
        contents = contents.replace(
            "namespace Ops {\nnamespace Transformer {\nnamespace OpTiling {",
            "namespace xllm_kernel {\nnamespace kda {\nnamespace tiling {",
        )
        contents = contents.replace('#include "catlass/debug.hpp"\n', "")
        contents = contents.replace('#include "tiling_base/data_copy_transpose_tiling.h"\n', "")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or destination.read_text() != contents:
            destination.write_text(contents)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _prepare_sources(args.source.resolve(), args.output.resolve())

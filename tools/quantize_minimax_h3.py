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

"""Export MiniMax-H3 DiT weights for offline W8A8 serving with xLLM."""

import argparse
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.logger import logger
from xllm.python.dit.models.transformers.minimax_h3_weights import minimax_h3_w8a8_weight_names

_COMPONENTS = ("transformer", "transformer_ref")
_INDEX = "diffusion_pytorch_model.safetensors.index.json"
_QUANT_DESCRIPTION = "quant_model_description.json"
_METHOD = "W8A8_DYNAMIC"


def _quantize_weight(name: str, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.ndim != 2 or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"{name} must be a floating-point matrix")
    values = weight.to(torch.float32, copy=True)
    scale = values.abs().amax(dim=1)
    if not scale.isfinite().all().item():
        raise ValueError(f"{name} contains a non-finite value")
    scale.div_(127)
    # A zero channel stays zero with a positive scale.
    scale.masked_fill_(scale == 0, 1)
    quantized = values.div_(scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
    return quantized, scale


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _component_shards(source: Path) -> Mapping[Path, list[str] | None]:
    index = source / _INDEX
    if not index.is_file():
        return dict.fromkeys(sorted(source.glob("*.safetensors")))
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Expected a nonempty weight_map in {index}")
    shards: dict[Path, list[str]] = {}
    for name, filename in sorted(weight_map.items()):
        if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Invalid shard filename for {name} in {index}: {filename!r}")
        shards.setdefault(source / filename, []).append(name)
    return dict(sorted(shards.items()))


def _export_component(source: Path, destination: Path) -> None:
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    num_layers = config["num_layers"]
    if config.get("_class_name") != "MiniMaxH3Transformer3DModel" or type(num_layers) is not int or num_layers < 1:
        raise ValueError(f"Expected a MiniMax-H3 Diffusers transformer in {source}")
    if any("quant" in path.stem.lower() for path in source.glob("*.json")) or config.get("quantization_config"):
        raise ValueError(f"Expected an unquantized transformer in {source}")
    targets = minimax_h3_w8a8_weight_names(num_layers)
    shards = _component_shards(source)
    if not shards:
        raise ValueError(f"No safetensors shards in {source}")
    destination.mkdir()
    for path in source.iterdir():
        if path.is_file() and path.suffix != ".safetensors" and path.name != _INDEX:
            shutil.copy2(path, destination / path.name)

    weight_map: dict[str, str] = {}
    description: dict[str, str] = {}
    total_size = 0
    for shard, indexed_names in shards.items():
        logger.info(f"Quantizing {source.name}/{shard.name}")
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(shard, framework="pt", device="cpu") as reader:
            for name in reader.keys() if indexed_names is None else indexed_names:
                if name in weight_map or name in tensors:
                    raise ValueError(f"Duplicate checkpoint tensor {name}")
                tensor = reader.get_tensor(name)
                if name in targets:
                    tensor, scale = _quantize_weight(name, tensor)
                    scale_name = f"{name}_scale"
                    if scale_name in weight_map or scale_name in tensors:
                        raise ValueError(f"Duplicate checkpoint tensor {scale_name}")
                    tensors[scale_name] = scale
                    description[name] = description[scale_name] = _METHOD
                tensors[name] = tensor
            save_file(tensors, destination / shard.name, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, shard.name))
        total_size += sum(tensor.nbytes for tensor in tensors.values())
    if missing := targets - weight_map.keys():
        raise ValueError(f"Missing MiniMax-H3 projection {min(missing)} in {source}")
    _write_json(destination / _INDEX, {"metadata": {"total_size": total_size}, "weight_map": weight_map})
    _write_json(destination / _QUANT_DESCRIPTION, description)


def export_minimax_h3(input_dir: Path, output_dir: Path, components: Sequence[str]) -> None:
    """Export selected DiT components and link the other model components."""
    input_dir = input_dir.resolve()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(input_dir):
        raise ValueError("Output directory must be outside the source checkpoint")
    model_index = json.loads((input_dir / "model_index.json").read_text(encoding="utf-8"))
    selected = tuple(dict.fromkeys(components))
    if not selected or any(name not in _COMPONENTS or name not in model_index for name in selected):
        raise ValueError(f"Expected MiniMax-H3 transformer components in {input_dir}: {selected}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".minimax-h3-w8a8-", dir=output_dir.parent) as temporary:
        checkpoint = Path(temporary) / "checkpoint"
        checkpoint.mkdir()
        for path in input_dir.iterdir():
            if path.name in selected:
                continue
            if path.is_dir():
                (checkpoint / path.name).symlink_to(path, target_is_directory=True)
            elif path.is_file():
                shutil.copy2(path, checkpoint / path.name)
        for name in selected:
            _export_component(input_dir / name, checkpoint / name)
        checkpoint.rename(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path, help="MiniMax-H3 Diffusers model directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="New checkpoint directory")
    parser.add_argument(
        "--component", required=True, action="append", choices=_COMPONENTS, help="Repeat to export both"
    )
    args = parser.parse_args()
    export_minimax_h3(args.input_dir, args.output_dir, args.component)
    logger.info(f"Exported MiniMax-H3 W8A8 checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()

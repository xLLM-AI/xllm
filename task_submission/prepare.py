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

"""Freeze MiniMax-H3 T2VA conditioning once for both native xLLM runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.logger import logger

DATASET = Path(__file__).with_name("vbench50_seed42.json")
DATASET_SHA256 = "c37c88539c665cfcd12737cf072121f7d84f4bb9af5ea1e2d697573b45b2b499"
# SHA-256 of the 32 active checkpoint shard names and their official LFS SHA-256 values.
WEIGHTS_SHA256 = "b319a48b1d2f81d39d93822c1ab880f2deee53a8e9e1be048a39fdece9f8d710"
TEXT_LAYER = 50


def load_samples() -> list[dict]:
    raw = DATASET.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATASET_SHA256:
        raise ValueError(f"Frozen dataset changed: {DATASET}")
    return json.loads(raw)["samples"]


def _model_files(model: Path) -> dict[str, list[int]]:
    index = model / "model_index.json"
    config = json.loads(index.read_bytes())
    if config["_class_name"] != "MiniMaxH3ModularPipeline":
        raise ValueError("Expected the Diffusers MiniMax-H3 model root")
    for component, expected in {
        "transformer": "MiniMaxH3Transformer3DModel",
        "text_encoder": "Qwen3VLForConditionalGeneration",
        "tokenizer": "Qwen2TokenizerFast",
        "vae": "AutoencoderKLMiniMaxH3",
        "audio_vae": "AutoencoderKLMiniMaxH3Audio",
        "scheduler": "MiniMaxH3Scheduler",
        "audio_scheduler": "MiniMaxH3Scheduler",
    }.items():
        if config[component][1] != expected:
            raise ValueError(f"Unexpected component {component}, expected {expected}")
    files = [index]
    for name, spec in config.items():
        if not isinstance(spec, list) or len(spec) < 2 or spec[1] is None:
            continue
        folder = model / name
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        # FL2VA never reads Ref2VA weights. The native loader still reads its config.
        if name == "transformer_ref":
            files.append(folder / "config.json")
            continue
        if name in {"text_encoder", "transformer", "vae", "audio_vae"}:
            if not any(folder.glob("*.safetensors")):
                raise FileNotFoundError(f"No weights under {folder}")
            for shards in folder.glob("*.safetensors.index.json"):
                for part in set(json.loads(shards.read_bytes())["weight_map"].values()):
                    if not (folder / part).is_file():
                        raise FileNotFoundError(folder / part)
        files.extend(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))
    result = {}
    for path in sorted(files):
        stat = path.stat()
        result[path.relative_to(model).as_posix()] = [stat.st_size, stat.st_mtime_ns]
    return result


def model_id(hashes: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_model(model: Path, manifest: dict) -> None:
    if manifest["files"] != _model_files(model) or manifest["model_id"] != model_id(manifest["sha256"]):
        raise ValueError("Checkpoint files or fingerprint changed after feature preparation")
    shards = {name: sha for name, sha in manifest["sha256"].items() if name.endswith(".safetensors")}
    if model_id(shards) != WEIGHTS_SHA256:
        raise ValueError("Checkpoint shards do not match the original unquantized MiniMax-H3 snapshot")


def embedding_hash(embedding: np.ndarray, tags: np.ndarray) -> str:
    if (
        embedding.ndim != 2
        or embedding.shape[1] != 5120
        or not len(embedding)
        or embedding.dtype != "<f4"
        or not np.isfinite(embedding).all()
    ):
        raise ValueError("Expected finite FP32 [L,5120] features")
    if tags.shape != (len(embedding),) or tags.dtype != "<i8" or not np.all(tags == 1):
        raise ValueError("Expected one INT64 text tag per token")
    digest = hashlib.sha256(embedding.tobytes())
    digest.update(tags.tobytes())
    return digest.hexdigest()


def encode(prompt: str, tokenizer: Any, model: Any) -> tuple[np.ndarray, np.ndarray]:
    import torch

    # The text-only H3 presentation has neither a chat template nor special tokens.
    tokens = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    input_ids = tokens["input_ids"].to(model.get_input_embeddings().weight.device)
    with torch.inference_mode():
        result = model.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        # The last (post-normalization) hidden state is not H3's conditioning.
        embedding = result.hidden_states[TEXT_LAYER][0].float().cpu().contiguous().numpy()
    return embedding, np.ones(input_ids.size(1), dtype="<i8")


def prepare(model: Path, features: Path, device: str) -> None:
    import torch

    if device == "npu":
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            raise RuntimeError("NPU requested but unavailable")
    import transformers
    from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration

    samples = load_samples()
    features.mkdir(parents=True, exist_ok=True)
    if (features / "manifest.json").exists():
        raise FileExistsError(f"Already frozen: {features}. Reuse this directory or choose a new one.")
    files = _model_files(model)
    hashes = {}
    logger.info("Hashing the active checkpoint once")
    for name in files:
        with (model / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "dataset_sha256": DATASET_SHA256,
        "model_id": model_id(hashes),
        "files": files,
        "sha256": hashes,
        "embedding_sha256": {},
        "text_layer": TEXT_LAYER,
        "encoder_device": device,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
    }
    check_model(model, manifest)
    tokenizer = Qwen2TokenizerFast.from_pretrained(model / "tokenizer", local_files_only=True)
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        model / "text_encoder",
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="balanced" if device == "npu" else "cpu",
        local_files_only=True,
    ).eval()
    if encoder.config.text_config.num_hidden_layers <= TEXT_LAYER:
        raise ValueError("H3 requires the untruncated Qwen3-VL encoder")
    for sample in samples:
        sample_id = str(sample["id"])
        embedding, tags = encode(sample["prompt"], tokenizer, encoder)
        manifest["embedding_sha256"][sample_id] = embedding_hash(embedding, tags)
        np.savez(features / f"{sample_id}.npz", prompt=sample["prompt"], embedding=embedding, tags=tags)
        logger.info("Saved conditioning for VBench %s", sample_id)
    check_model(model, manifest)
    (features / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--device", choices=("npu", "cpu"), default="npu")
    args = parser.parse_args()
    prepare(args.model, args.features, args.device)


if __name__ == "__main__":
    main()

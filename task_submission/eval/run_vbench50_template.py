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
"""Template runner for same-host / same-session Ascend 910C VBench-50 eval.

Enforces the red-line protocol:
  - Fixed 960x544, 124 frames, 24 FPS, 50 sigma points (49 joint DiT steps)
  - Fixed seed = 42 + VBench id
  - Identical prompt embeddings and initial noise between baseline and candidate
  - Warmup before timed runs; denoise timing excludes text encoding, VAE decode,
    disk I/O, and network transfer
  - Emits raw uncompressed RGB uint8 frames.npy, audio.npy, and meta.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_run_manifest(
    dataset_path: Path,
    model_path: str,
    xllm_binary: str,
    output_root: Path,
    config_path: Path,
    warmup_samples: int = 2,
) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    gen = cfg["generation"]
    accel = cfg["acceleration"]
    commands: list[dict[str, Any]] = []

    for mode, enabled in (("baseline", False), ("candidate", True)):
        mode_dir = output_root / mode
        common_flags = [
            f"--model={model_path}",
            "--dit_h3_task_type=fl2va",
            f"--dit_h3_accel_enabled={'true' if enabled else 'false'}",
            f"--dit_h3_accel_threshold={accel['dit_h3_accel_threshold']}",
            f"--dit_h3_accel_power={accel['dit_h3_accel_power']}",
            f"--dit_h3_accel_raic_gain={accel['dit_h3_accel_raic_gain']}",
            f"--dit_h3_accel_max_consecutive_reuse={accel['dit_h3_accel_max_consecutive_reuse']}",
            f"--dit_h3_accel_force_last_step_refresh={'true' if accel['dit_h3_accel_force_last_step_refresh'] else 'false'}",
            f"--dit_h3_accel_alpha_max={accel['dit_h3_accel_alpha_max']}",
            f"--dit_h3_accel_min_secant_norm_sq={accel['dit_h3_accel_min_secant_norm_sq']}",
            f"--dit_h3_accel_use_3d_fft={'true' if accel['dit_h3_accel_use_3d_fft'] else 'false'}",
            "--dit_h3_accel_log_steps=true",
        ]
        commands.append(
            {
                "mode": mode,
                "output_dir": str(mode_dir),
                "server_binary": xllm_binary,
                "flags": common_flags,
                "warmup_samples": warmup_samples,
                "request_spec": {
                    "width": int(gen["width"]),
                    "height": int(gen["height"]),
                    "num_frames": int(gen["num_frames"]),
                    "video_fps": float(gen["video_fps"]),
                    "num_inference_steps": int(gen["num_inference_steps"]),
                    "audio_sampling_rate": int(gen["audio_sampling_rate"]),
                },
                "sample_count": len(dataset["samples"]),
            }
        )
    return {
        "protocol": "same_machine_same_session_paired_vbench50",
        "dataset_path": str(dataset_path),
        "dataset_count": len(dataset["samples"]),
        "runs": commands,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate paired 910C evaluation manifest.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--xllm-binary", type=str, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    args = parser.parse_args()

    manifest = build_run_manifest(
        dataset_path=args.dataset,
        model_path=args.model_path,
        xllm_binary=args.xllm_binary,
        output_root=args.output_root,
        config_path=args.config,
    )
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

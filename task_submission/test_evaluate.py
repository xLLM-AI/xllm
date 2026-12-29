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
"""Run from the repository root with python -m unittest task_submission.test_evaluate."""

import json
import math
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from task_submission import evaluate as ev


class _InputProbe(torch.nn.Module):
    """Observe scaling and batching without loading a perceptual network."""

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float32 or not (x == -1).all() or y.max() > 1 or y.min() < -1:
            raise ValueError("LPIPS input was not FP32 in [-1, 1]")
        return y[:, 0, 0, 0].view(-1, 1, 1, 1)


class VideoTest(unittest.TestCase):
    def test_per_frame_psnr_and_lpips_input(self) -> None:
        x = np.zeros((3, 13, 14, 3), dtype=np.uint8)
        y = x.copy()
        y[:] = np.array([255, 64, 32], dtype=np.uint8)[:, None, None, None]
        result = ev._score_video(x, y, _InputProbe(), batch_size=2)
        self.assertAlmostEqual(result["psnr_db"], (20 / 3) * math.log10(255**2 / (64 * 32)), places=5)
        self.assertAlmostEqual(result["lpips"], 2 * (255 + 64 + 32) / (3 * 255) - 1, places=6)
        self.assertEqual(result["exact_frames"], 0)
        identical = ev._score_video(x, x, _InputProbe(), batch_size=2)
        self.assertEqual(identical["exact_frames"], 3)
        self.assertEqual(identical["psnr_db"], math.inf)
        self.assertEqual(identical["ssim"], 1.0)

    def test_ssim_against_direct_gaussian_moments(self) -> None:
        rng = np.random.default_rng(42)
        x, y = rng.random((2, 3, 11, 11))
        row, col = np.mgrid[-5:6, -5:6]
        weights = np.exp(-(row**2 + col**2) / (2 * 1.5**2))
        weights /= weights.sum()
        # One valid window, evaluated directly in float64 for each RGB channel.
        mx, my = [(a * weights).sum((1, 2), keepdims=True) for a in (x, y)]
        dx, dy = x - mx, y - my
        expected = ((2 * mx * my + 0.01**2) / (mx**2 + my**2 + 0.01**2)).flatten()
        expected *= (2 * (dx * dy * weights).sum((1, 2)) + 0.03**2) / (
            ((dx**2 + dy**2) * weights).sum((1, 2)) + 0.03**2
        )
        measured = ev._ssim(torch.tensor(x[None]).float(), torch.tensor(y[None]).float())
        self.assertAlmostEqual(measured.item(), expected.mean(), places=5)

    @unittest.skipUnless(
        find_spec("lpips") and (Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth").is_file(),
        "requires local LPIPS and ImageNet AlexNet weights",
    )
    def test_real_lpips(self) -> None:
        model, _ = ev._load_lpips()
        x = np.zeros((2, 80, 80, 3), dtype=np.uint8)
        y = x.copy()
        y[1] = 255
        self.assertEqual(ev._score_video(x, x, model, 2)["lpips"], 0)
        self.assertGreater(ev._score_video(x, y, model, 2)["lpips"], 0)


def _make_pair(root: Path, sample: ev._Record) -> None:
    metadata = {
        **sample,
        "seed": 42 + sample["id"],
        "model_id": "a" * 64,
        "embedding_sha256": "b" * 64,
        "warmup_completed": True,
        "frames": 124,
        "fps": 24,
        "sigma_points": 50,
        "width": 960,
        "height": 544,
        "sampling_rate": 32000,
    }
    for mode in ("off", "on"):
        folder = root / mode / str(sample["id"])
        folder.mkdir(parents=True)
        np.zeros(ev._VIDEO_SHAPE, dtype=np.uint8).tofile(folder / "video.rgb")
        np.zeros(ev._AUDIO_SHAPE, dtype="<f4").tofile(folder / "audio.f32")
        metadata["capture_sha256"] = {
            "video.rgb": ev._sha256(folder / "video.rgb"),
            "audio.f32": ev._sha256(folder / "audio.f32"),
            "evaluate.py": ev._sha256(Path(ev.__file__)),
        }
        ev._write_json(folder / "input.json", metadata)
        accelerated = mode == "on"
        steps = [
            {
                "step": i,
                "reason": "fixture",
                "branch": "reuse" if accelerated and i == 2 else "refresh",
                "corrected": accelerated and i == 3,
                "video_position": i + 1,
                "audio_position": i + 1,
                "t_video": i / 49,
                "t_audio": (i / 49) ** 2,
                **dict.fromkeys(ev._STAGES, 0.001),
            }
            for i in range(49)
        ]
        for rank in range(8):
            log = {
                "id": sample["id"],
                "seed": metadata["seed"],
                "rank": rank,
                "enabled": accelerated,
                "sampling_rate": 32000,
                "threshold": 0.3,
                "power": 3.0,
                "noise_hash": "n",
                "embedding_hash": "e",
                "denoise_ms": 10 - rank if accelerated else 14 + rank,
                "steps": steps,
                **dict.fromkeys(ev._MEMORY, 0),
            }
            (folder / f"rank_{rank}.json").write_text(json.dumps(log), encoding="utf-8")


class EvidenceTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.samples = ev._samples(ev._DATASET)
        self.sample = self.samples[0]
        self.enterContext(patch.object(ev, "_VIDEO_SHAPE", (3, 12, 13, 3)))
        self.enterContext(patch.object(ev, "_AUDIO_SHAPE", (2, 32)))
        _make_pair(self.root, self.sample)
        self.folder = self.root / "on" / str(self.sample["id"])

    def test_critical_rank_and_strict_thresholds(self) -> None:
        pair = ev._pairs(self.root, [self.sample])[0]
        self.assertEqual(pair["off"]["slowest_rank"], 7)
        self.assertEqual(pair["on"]["slowest_rank"], 0)
        self.assertEqual(pair["on"]["reuse"], 1)
        self.assertEqual(pair["on"]["corrections"], 1)
        pairs = [{**pair, "id": s["id"], "psnr_db": 25.4, "lpips": 0.12, "ssim": 0.84} for s in self.samples]
        result = ev._summary(pairs, self.samples)
        self.assertEqual(result["speedup"], 2.1)
        self.assertFalse(any(result["checks"].values()))
        pairs[0].update(psnr_db=25.40001, lpips=0.11999, ssim=0.84001, on={**pair["on"], "denoise_ms": 5})
        result = ev._summary(pairs, self.samples)
        self.assertEqual(result["speedup"], 1050 / 495)
        self.assertTrue(result["four_metrics_pass"])
        self.assertEqual(result["audio_quality"], "pending_separate_review")
        with self.assertRaisesRegex(ValueError, "50 paired"):
            ev._summary(pairs[:-1], self.samples)

    def test_rank_evidence_and_pairing(self) -> None:
        rank_path = self.folder / "rank_7.json"
        raw = rank_path.read_text(encoding="utf-8")
        for field, value, message in (
            ("branch", "reuse", "ranks disagree"),
            ("audio_position", 4, "sampling position"),
            ("dit_ms", -1, "stage time"),
        ):
            log = json.loads(raw)
            log["steps"][5][field] = value
            ev._write_json(rank_path, log)
            with self.assertRaisesRegex(ValueError, message):
                ev._pairs(self.root, [self.sample])
        rank_path.write_text(raw, encoding="utf-8")
        for path in self.folder.glob("rank_*.json"):
            log = json.loads(path.read_text(encoding="utf-8"))
            log["noise_hash"] = "different"
            ev._write_json(path, log)
        with self.assertRaisesRegex(ValueError, "unpaired noise_hash"):
            ev._pairs(self.root, [self.sample])
        rank_path.unlink()
        with self.assertRaises(FileNotFoundError):
            ev._pairs(self.root, [self.sample])

    def test_invalid_raw_audio_and_video(self) -> None:
        wave = self.folder / "audio.f32"
        np.full(ev._AUDIO_SHAPE, np.nan, dtype="<f4").tofile(wave)
        with self.assertRaisesRegex(ValueError, "non-finite waveform"):
            ev._pairs(self.root, [self.sample])
        wave.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "stereo"):
            ev._pairs(self.root, [self.sample])
        (self.folder / "video.rgb").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "raw RGB"):
            ev._pairs(self.root, [self.sample])

    def test_same_size_replacement(self) -> None:
        path = self.folder / "video.rgb"
        path.write_bytes(b"\xff" + path.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, "changed after capture"):
            ev._pairs(self.root, [self.sample])

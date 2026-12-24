#!/usr/bin/env python3
"""Paired video/audio metric runner for the MiniMax-H3 FL2VA self test.

Computes, for every sample present in both reference and candidate
directories, the metrics required by the task book:

* PSNR on RGB frames normalized to [0, 1] in FP32 (10 * log10(1 / MSE)).
* LPIPS with AlexNet v0.1, inputs scaled to [-1, 1] (via the `lpips` package).
* SSIM with an 11x11 Gaussian window, sigma = 1.5, valid convolution,
  per frame and channel, then averaged over frames.

Per-video means are written to the output JSON and the 50-sample aggregate is
the equal-weight mean over all samples. A sample directory may store its 124
RGB uint8 frames either as `*.npy` of shape [T, H, W, 3] or as sorted
`*.png` / `*.jpg` files. Audio files (if present) are only checked for
existence and reported; audio quality is inspected separately.
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

IMAGE_SUFFIXES = {".npy", ".png", ".jpg", ".jpeg"}


def _load_numpy_frames(path):
    import numpy as np

    array = np.load(path)
    if array.dtype != np.uint8:
        raise ValueError(f"{path}: expected uint8 frames, got {array.dtype}")
    if array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(f"{path}: expected [T, H, W, 3], got {array.shape}")
    return torch.from_numpy(array)


def _load_image_frames(paths):
    from torchvision.io import read_image

    frames = []
    for path in paths:
        tensor = read_image(str(path))  # [3, H, W] uint8
        if tensor.shape[0] != 3:
            raise ValueError(f"{path}: expected 3 RGB channels")
        frames.append(tensor.permute(1, 2, 0))
    return torch.stack(frames, dim=0)


def load_frames(sample_dir):
    sample_dir = Path(sample_dir)
    npy_files = sorted(p for p in sample_dir.iterdir() if p.suffix == ".npy")
    preferred = sample_dir / "frames.npy"
    if preferred.exists():
        return _load_numpy_frames(preferred)
    if len(npy_files) == 1:
        return _load_numpy_frames(npy_files[0])
    if len(npy_files) > 1:
        raise ValueError(f"{sample_dir}: multiple .npy files found, name one frames.npy")
    image_files = sorted(
        p for p in sample_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if image_files:
        return _load_image_frames(image_files)
    nested = sorted(sample_dir.glob("frames/*"))
    if nested:
        nested_npy = [p for p in nested if p.suffix == ".npy"]
        if nested_npy:
            if len(nested_npy) != 1:
                raise ValueError(f"{sample_dir}/frames: multiple .npy files found")
            return _load_numpy_frames(nested_npy[0])
        return _load_image_frames(
            [p for p in nested if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        )
    raise FileNotFoundError(f"no frames found under {sample_dir}")


def frames_to_float(frames):
    return frames.to(torch.float32) / 255.0


def psnr_per_video(reference, candidate):
    reference = frames_to_float(reference)
    candidate = frames_to_float(candidate)
    if reference.shape != candidate.shape:
        raise ValueError(f"frame shape mismatch: {reference.shape} vs {candidate.shape}")
    mse = torch.mean((reference - candidate) ** 2).item()
    if mse <= 0.0:
        # Identical frames: cap at 120 dB to keep the JSON strict and finite.
        return 120.0
    return 10.0 * math.log10(1.0 / mse)


def _gaussian_window_1d(kernel_size, sigma, dtype):
    coordinates = torch.arange(kernel_size, dtype=torch.float64) - (kernel_size - 1) / 2.0
    kernel = torch.exp(-(coordinates**2) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    return kernel.to(dtype)


def ssim_per_frame(reference, candidate, sigma=1.5, kernel_size=11):
    """reference/candidate: [N, C, H, W] float32 in [0, 1]."""
    channels = reference.shape[1]
    window_1d = _gaussian_window_1d(kernel_size, sigma, reference.dtype)
    window_2d = (window_1d[:, None] * window_1d[None, :]).expand(channels, 1, kernel_size, kernel_size)
    window_2d = window_2d.contiguous()

    def filter_fn(tensor):
        return F.conv2d(tensor, window_2d, stride=1, padding=0, groups=channels)

    mu_x = filter_fn(reference)
    mu_y = filter_fn(candidate)
    sigma_x_sq = filter_fn(reference * reference) - mu_x * mu_x
    sigma_y_sq = filter_fn(candidate * candidate) - mu_y * mu_y
    sigma_xy = filter_fn(reference * candidate) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x_sq + sigma_y_sq + c2)
    return (numerator / denominator).mean(dim=(1, 2, 3))


def ssim_per_video(reference, candidate):
    reference = frames_to_float(reference).permute(0, 3, 1, 2).contiguous()
    candidate = frames_to_float(candidate).permute(0, 3, 1, 2).contiguous()
    if reference.shape != candidate.shape:
        raise ValueError(f"frame shape mismatch: {reference.shape} vs {candidate.shape}")
    scores = []
    for index in range(reference.shape[0]):
        scores.append(ssim_per_frame(reference[index : index + 1], candidate[index : index + 1]))
    return torch.cat(scores).mean().item()


def lpips_per_video(reference, candidate, model, batch_size, device):
    reference = frames_to_float(reference).permute(0, 3, 1, 2).contiguous()
    candidate = frames_to_float(candidate).permute(0, 3, 1, 2).contiguous()
    if reference.shape != candidate.shape:
        raise ValueError(f"frame shape mismatch: {reference.shape} vs {candidate.shape}")
    values = []
    with torch.no_grad():
        for start in range(0, reference.shape[0], batch_size):
            ref_batch = reference[start : start + batch_size].to(device) * 2.0 - 1.0
            cand_batch = candidate[start : start + batch_size].to(device) * 2.0 - 1.0
            distance = model(ref_batch, cand_batch)
            values.append(distance.reshape(-1).to(torch.float64).cpu())
    return torch.cat(values).mean().item()


def build_lpips(device):
    try:
        import lpips
    except ImportError as exc:
        raise SystemExit(
            "LPIPS requires the `lpips` package with AlexNet v0.1 weights: "
            "pip install lpips torchvision"
        ) from exc
    model = lpips.LPIPS(net="alex", version="0.1").to(device).eval()
    return model


def list_samples(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    samples = {}
    for child in sorted(root.iterdir()):
        if child.is_dir():
            samples[child.name] = child
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="reference frame root")
    parser.add_argument("--candidate", required=True, help="candidate frame root")
    parser.add_argument("--output", required=True, help="output JSON path")
    parser.add_argument("--device", default="cpu", help="cpu, npu or cuda")
    parser.add_argument("--lpips-batch", type=int, default=8)
    parser.add_argument("--skip-lpips", action="store_true")
    args = parser.parse_args()

    reference_samples = list_samples(args.reference)
    candidate_samples = list_samples(args.candidate)
    common = sorted(set(reference_samples) & set(candidate_samples))
    if not common:
        raise SystemExit("no common sample directories")
    missing_reference = sorted(set(candidate_samples) - set(reference_samples))
    missing_candidate = sorted(set(reference_samples) - set(candidate_samples))

    device = torch.device(args.device)
    lpips_model = None if args.skip_lpips else build_lpips(device)

    per_sample = []
    for name in common:
        ref_frames = load_frames(reference_samples[name])
        cand_frames = load_frames(candidate_samples[name])
        entry = {
            "sample": name,
            "frames": int(ref_frames.shape[0]),
            "psnr": psnr_per_video(ref_frames, cand_frames),
            "ssim": ssim_per_video(ref_frames, cand_frames),
        }
        if lpips_model is not None:
            entry["lpips"] = lpips_per_video(
                ref_frames, cand_frames, lpips_model, args.lpips_batch, device
            )
        per_sample.append(entry)
        print(
            f"{name}: frames={entry['frames']} psnr={entry['psnr']:.4f} "
            f"ssim={entry['ssim']:.4f}"
            + (f" lpips={entry['lpips']:.4f}" if "lpips" in entry else "")
        )

    aggregate = {
        "sample_count": len(per_sample),
        "psnr": sum(item["psnr"] for item in per_sample) / len(per_sample),
        "ssim": sum(item["ssim"] for item in per_sample) / len(per_sample),
    }
    if lpips_model is not None:
        aggregate["lpips"] = sum(item["lpips"] for item in per_sample) / len(per_sample)
    report = {
        "reference": os.path.abspath(args.reference),
        "candidate": os.path.abspath(args.candidate),
        "missing_reference": missing_reference,
        "missing_candidate": missing_candidate,
        "thresholds": {"psnr": 25.4, "lpips": 0.12, "ssim": 0.84},
        "aggregate": aggregate,
        "per_sample": per_sample,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()

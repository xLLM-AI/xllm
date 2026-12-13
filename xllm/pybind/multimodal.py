# Copyright 2025-2026 The xLLM Authors.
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

from functools import lru_cache
from io import BytesIO
from typing import Any

import torch
from PIL import Image


@lru_cache(maxsize=1)
def __cache_image_processor(
    processor_name: str,
    *args: Any,
    trust_remote_code: bool = False,
    **kwargs: Any,
) -> Any:
    """Load an image processor for the given model name via HuggingFace.

    Returns ``None`` (cached) when the processor class is unavailable — e.g.
    GLM-5.3-Flash's ``Glm5NextImageProcessor`` only ships in the dev (patched)
    transformers. Callers fall back to xllm's C++ image processor in that case,
    so image input does not require the dev transformers build.
    """
    # don't put this import at the top level
    # it will call torch.cuda.device_count()
    try:
        from transformers import AutoImageProcessor

        return AutoImageProcessor.from_pretrained(processor_name, *args, trust_remote_code=trust_remote_code, **kwargs)
    except (ValueError, ImportError, KeyError):
        return None


def initialize_image_processor(model: str) -> None:
    """Load the processor before online requests pay the import and load cost."""
    __cache_image_processor(model, trust_remote_code=True)


@lru_cache(maxsize=1)
def _minimax_m3_video_processor() -> Any:
    from transformers.models.minimax_m3_vl.video_processing_minimax_m3_vl import MiniMaxM3VLVideoProcessor

    return MiniMaxM3VLVideoProcessor()


def preprocess_minimax_m3_video(video: torch.Tensor, fps: float) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    """Keep one xLLM media item per clip, with timestamps at temporal patch starts."""
    from transformers.video_utils import VideoMetadata

    processor = _minimax_m3_video_processor()
    data = processor(
        videos=[video],
        video_metadata=[VideoMetadata(total_num_frames=video.shape[0], fps=fps)],
        do_sample_frames=True,
        # MiniMaxM3Vision splits attention segments after the per-clip cache lookup.
        vision_segment_max_frames=None,
        return_metadata=True,
        return_tensors="pt",
    )
    indices = data["video_metadata"][0].frames_indices
    timestamps = [float(frame) / fps for frame in indices[:: processor.temporal_patch_size]]
    return data["pixel_values_videos"], data["video_grid_thw"], timestamps


def try_cat_feature(item):
    if isinstance(item, torch.Tensor):
        return item

    assert isinstance(item, list), f"expected list, got {type(item)}"
    lst = []

    for i in item:
        res = try_cat_feature(i)
        if isinstance(res, list):
            lst.extend(res)
        elif isinstance(res, torch.Tensor):
            lst.append(res)
        else:
            raise TypeError(f"expected list or torch.Tensor, got {type(res)}")

    if len(lst) == 1:
        return lst[0]
    if any(t.shape[1:] != lst[0].shape[1:] for t in lst):
        return lst

    return torch.cat(lst)


def preprocess(lst: list[str], model: str) -> dict[str, Any]:
    images = [Image.open(BytesIO(item)) for item in lst]
    image_processor = __cache_image_processor(model, trust_remote_code=True)
    if image_processor is None:
        raise RuntimeError(
            f"HF AutoImageProcessor unavailable for {model}; the caller should fall back to the C++ image processor."
        )

    data = image_processor.preprocess(images, return_tensors="pt").data
    return {key: try_cat_feature(val) for key, val in data.items()}


def preprocess_tensors(tensors: list[torch.Tensor], model: str) -> dict[str, Any]:
    """Preprocess already-decoded images (uint8 [C,H,W] RGB torch tensors).

    Used by the Python model-executor online path: the C++ side decodes
    image_url -> uint8 [C,H,W] tensor (OpenCV), and delegates the actual
    preprocessing (smart_resize / normalize / patchify) here to the HF
    AutoImageProcessor, so no per-model C++ image processor is needed.
    """
    image_processor = __cache_image_processor(model, trust_remote_code=True)
    if image_processor is None:
        raise RuntimeError(
            f"HF AutoImageProcessor unavailable for {model}; the caller should fall back to the C++ image processor."
        )

    if getattr(image_processor, "backend", None) == "torchvision":
        # This backend accepts decoded CHW tensors directly; PIL would copy the
        # image to HWC and back before the same resize/normalize operations.
        images = tensors
    else:
        import numpy as np

        images = []
        for tensor in tensors:
            arr = tensor.permute(1, 2, 0).contiguous().numpy()
            if arr.dtype != np.uint8:
                arr = arr.astype(np.uint8)
            images.append(Image.fromarray(arr, mode="RGB"))

    data = image_processor.preprocess(images, return_tensors="pt").data
    return {key: try_cat_feature(val) for key, val in data.items()}

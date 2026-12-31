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
"""Resolve ordered multipart image inputs before the native decoder runs."""

import http.client
import io
import json
from urllib.parse import urlsplit

from PIL import Image

_MAX_BYTES = 32 << 20
_MAX_PIXELS = 4096 * 4096


def _download(url: str, origins: dict[str, dict[str, str]], remaining: int) -> bytes:
    parts = urlsplit(url)
    origin = f"{parts.scheme}://{parts.netloc}"
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or origin not in origins
        or parts.fragment
    ):
        raise ValueError("Image origin is not allowed")
    target = parts.path or "/"
    if parts.query:
        target += "?" + parts.query
    # Use the configured origin directly. Never follow a redirect with its headers.
    client = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = client(parts.hostname, parts.port, timeout=5)
    try:
        conn.request("GET", target, headers=origins[origin])
        with conn.getresponse() as response:
            if response.status != 200 or response.getheader("Content-Encoding", "identity") != "identity":
                raise ValueError("Expected an uncompressed image response")
            return response.read(remaining + 1)
    except (OSError, http.client.HTTPException) as exc:
        raise ValueError("Could not download image") from exc
    finally:
        conn.close()


def load_images(sources: list[tuple[str, bool, bytes]], allowed_origins: str) -> list[tuple[str, bytes]]:
    origins = json.loads(allowed_origins)
    images = []
    remaining = _MAX_BYTES
    mask = None
    pixels = 0
    if not 1 <= len(sources) <= 8:
        raise ValueError("Expected one to eight image parts")
    for name, uploaded, data in sources:
        if not uploaded:
            data = _download(data.decode(), origins, remaining)
        remaining -= len(data)
        if remaining < 0:
            raise ValueError("Image input exceeds 32 MiB")
        try:
            with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
                # The native decoder reads uint8. Pillow reports RGB for 16-bit color PNGs too.
                if image.format == "PNG" and data[24] > 8:  # IHDR bit depth
                    raise ValueError("Unsupported PNG bit depth")
                pixels += image.width * image.height
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("Invalid input image") from exc
        if pixels > _MAX_PIXELS:
            raise ValueError("Too many input pixels")
        if name in ("mask", "mask_image"):
            if mask is not None:
                raise ValueError("Only one mask is supported")
            mask = data
        else:
            images.append(("image", data))
    if not images:
        raise ValueError("Image required")
    if mask is not None:
        images.append(("mask_image", mask))
    return images

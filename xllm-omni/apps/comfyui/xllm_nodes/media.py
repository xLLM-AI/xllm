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

"""Materialize video results for ComfyUI's file-backed VIDEO objects."""

import base64
import os
import tempfile
from pathlib import Path


def save_video(encoded: str, output_directory: Path) -> Path:
    video = base64.b64decode(encoded, validate=True)
    if not video:
        raise ValueError("xLLM returned an empty video")

    # Cached VIDEO objects read the file lazily. Let ComfyUI clean up its
    # temporary directory after downstream nodes have finished with the file.
    output_directory.mkdir(parents=True, exist_ok=True)
    descriptor, filename = tempfile.mkstemp(prefix="xllm_", suffix=".mp4", dir=output_directory)
    path = Path(filename)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(video)
    except OSError:
        path.unlink(missing_ok=True)
        raise
    return path

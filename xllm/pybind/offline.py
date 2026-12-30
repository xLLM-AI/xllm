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

from __future__ import annotations

import atexit
import threading
import weakref
from collections.abc import Callable
from typing import Any

from xllm_export import LLMMaster, RequestOutput, VLMMaster

from .errors import ValidationError
from .params import SamplingParams, to_request_params_list

# torch_npu registers its shutdown hook before the offline bindings load.
# Release the remaining models while their device streams are still valid.
_live_models: weakref.WeakSet[OfflineModel] = weakref.WeakSet()


@atexit.register
def _finish_models() -> None:
    for model in list(_live_models):
        model.finish()


class OfflineModel:
    def __init__(self, master: LLMMaster | VLMMaster) -> None:
        self.master = master
        _live_models.add(self)

    def finish(self) -> None:
        if self in _live_models:
            _live_models.discard(self)
            del self.master


def _get_tqdm(
    use_tqdm: bool | Callable[..., Any],
) -> Callable[..., Any] | None:
    if not use_tqdm:
        return None
    if callable(use_tqdm):
        return use_tqdm
    try:
        from tqdm import tqdm
    except ImportError as exc:
        raise ImportError(
            "tqdm is required when use_tqdm=True. Set use_tqdm=False to disable the progress bar."
        ) from exc
    return tqdm


class GenerationModel(OfflineModel):
    def __init__(self, master: LLMMaster | VLMMaster, backend: str) -> None:
        super().__init__(master)
        self._backend = backend

    def generate(
        self,
        prompts: str | list[str] | dict[str, object] | list[dict[str, object]],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
        wait_for_schedule: bool = True,
        use_tqdm: bool | Callable[..., Any] = True,
        **kwargs: Any,
    ) -> list[RequestOutput]:
        request_params = kwargs.pop("request_params", None)
        if kwargs:
            unknown = ", ".join(kwargs.keys())
            raise TypeError(f"Unexpected keyword arguments: {unknown}")
        if request_params is None:
            request_params = sampling_params
        elif sampling_params is not None:
            raise ValueError("sampling_params and request_params cannot both be set")

        mm_datas = None
        image_urls = None
        if isinstance(prompts, dict) or (
            isinstance(prompts, list) and prompts and all(isinstance(x, dict) for x in prompts)
        ):
            from . import mm_utils

            prompts, mm_datas, image_urls = mm_utils.normalize_vllm_style_inputs(prompts)
            if not any(image_urls or []):
                image_urls = None
            if self._backend != "vlm" and (mm_datas is not None or image_urls is not None):
                raise ValueError("multi_modal_data is only supported for VLM models")
        else:
            if isinstance(prompts, str):
                prompts = [prompts]
            if not isinstance(prompts, list) or not all(isinstance(x, str) for x in prompts):
                raise TypeError("prompts must be str/list[str] or vLLM-style dicts")

        request_params_list = to_request_params_list(request_params, default_cls=SamplingParams)
        if len(request_params_list) not in (1, len(prompts)):
            raise ValueError("The number of request_params must be 1 or equal to the number of prompts.")

        outputs: list[RequestOutput | None] = [None] * len(prompts)
        progress_bar = None
        progress_bar_lock = threading.Lock()
        tqdm_cls = _get_tqdm(use_tqdm)
        if tqdm_cls is not None:
            progress_bar = tqdm_cls(total=len(prompts), desc="Processed prompts")

        def callback(index: int, output: RequestOutput) -> bool:
            outputs[index] = output
            if progress_bar is not None:
                with progress_bar_lock:
                    progress_bar.update(1)
            return True

        try:
            if mm_datas is not None:
                self.master.handle_batch_request(prompts, mm_datas, request_params_list, callback)
            elif image_urls is not None:
                self.master.handle_batch_request_with_image_urls(prompts, image_urls, request_params_list, callback)
            else:
                self.master.handle_batch_request(prompts, request_params_list, callback)

            # Both scheduler modes wait for the output callbacks before returning.
            self.master.generate()
            results = []
            for prompt, output in zip(prompts, outputs, strict=True):
                if output is None:
                    raise RuntimeError("Request failed, no output received")
                if output.status is not None and not output.status.ok:
                    raise ValidationError(output.status.code, output.status.message)
                output.prompt = prompt
                results.append(output)
            return results
        finally:
            if progress_bar is not None:
                progress_bar.close()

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

"""Async video jobs backed by xLLM's synchronous DiT HTTP service."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from aiohttp import ClientResponse, ClientSession, ClientTimeout, web
from pydantic import ValidationError
from yarl import URL

from scripts.logger import logger
from xllm.python.dit.video_progress import VideoProgress, video_progress
from xllm.python.dit.video_request import VideoRequest, parse_video_header

if TYPE_CHECKING:
    from xllm.python.dit.minimax_h3_conditioning import MiniMaxH3Conditioner


@dataclass
class _RemoteProgress:
    step: int = -1


_DEFAULT_MAX_IMAGE_AREA = 1344 * 768
_DEFAULT_RESULT_CACHE_MIB = 1024


@dataclass
class _VideoJob:
    model: str
    task: str
    size: str
    seed: int
    count: int
    frames: int
    steps: int
    id: str = field(default_factory=lambda: f"video_{uuid4().hex}")
    created_at: int = field(default_factory=lambda: int(time.time()))
    stage: str = "queued"
    error: str | None = None
    results: list[dict[str, Any]] = field(default_factory=list)
    result_bytes: int = 0
    videos: dict[int, bytes] = field(default_factory=dict)
    delivered: dict[int, asyncio.Event] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    conditioning_cache_hit: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    work: asyncio.Task[None] | None = None
    controls: dict[int, VideoProgress | _RemoteProgress | None] = field(default_factory=dict)

    def cancel_candidates(self) -> None:
        for control in self.controls.values():
            if isinstance(control, VideoProgress):
                control.cancel()

    def metadata(self) -> dict[str, Any]:
        status = "in_progress" if self.stage in ("encoding", "waiting_for_backend", "generating") else self.stage
        stage = self.stage
        steps = {index: control.step for index, control in self.controls.items() if control}
        current = [step for step in steps.values() if step >= 0]
        step = min(current, default=-1)
        if stage == "generating":
            if not self.controls:
                stage = "waiting_for_backend"
            elif step >= 0:
                stage = "denoising" if step < self.steps else "decoding"
        units = len(self.results) * (self.steps + 1) + sum(current)
        return {
            "id": self.id,
            "object": "video",
            "created_at": self.created_at,
            "model": self.model,
            "size": self.size,
            "task": self.task,
            "seed": self.seed,
            "requested_frames": self.frames,
            "num_inference_steps": self.steps,
            "status": status,
            "stage": stage,
            "denoising_step": step if step >= 0 else None,
            "progress": 100 * units // (self.count * (self.steps + 1)),
            "num_outputs_per_prompt": self.count,
            "outputs": sorted(self.results, key=lambda output: output["index"]),
            "candidate_steps": {str(i): n for i, n in steps.items() if n >= 0},
            "conditioning_cache_hit": self.conditioning_cache_hit,
            **self.settings,
            "timings": self.timings,
            "error": {"message": self.error} if self.error else None,
        }


async def _parse_request(request: web.Request) -> VideoRequest:
    try:
        if request.content_type == "multipart/form-data":
            form = await request.post()
            fields = {key: value for key, value in form.items() if key not in {"input_reference", "media"}}
            legacy_images = form.getall("input_reference", [])
            uploads = form.getall("media", [])
            if legacy_images and uploads:
                raise web.HTTPBadRequest(text="Choose input_reference or media uploads")
            if legacy_images:
                if "media_sources" in fields or not all(isinstance(part, web.FileField) for part in legacy_images):
                    raise web.HTTPBadRequest(text="Use input_reference file uploads for keyframes")
                fields.setdefault("task", "fl2va")
                fields["media_sources"] = [
                    {"modality": "image", "base64": await asyncio.to_thread(part.file.read)} for part in legacy_images
                ]
            elif uploads:
                if not all(isinstance(part, web.FileField) for part in uploads):
                    raise web.HTTPBadRequest(text="Expected media file uploads")
                descriptors = fields.pop("media_sources", None)
                if descriptors is None:
                    descriptors = [{"modality": "image"} for _ in uploads]
                    fields.setdefault("task", "fl2va")
                elif isinstance(descriptors, str):
                    descriptors = json.loads(descriptors)
                if not isinstance(descriptors, list) or len(descriptors) != len(uploads):
                    raise web.HTTPBadRequest(text="media_sources must describe each uploaded media file in order")
                fields["media_sources"] = [
                    {**descriptor, "base64": await asyncio.to_thread(upload.file.read)}
                    for descriptor, upload in zip(descriptors, uploads, strict=True)
                ]
            return VideoRequest.model_validate(fields)
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        return await asyncio.to_thread(VideoRequest.model_validate_json, await request.read())
    except ValidationError as exc:
        raise web.HTTPBadRequest(text=exc.json(include_input=False), content_type="application/json") from exc
    except (json.JSONDecodeError, TypeError) as exc:
        raise web.HTTPBadRequest(text="Invalid multipart media_sources") from exc


class _VideoService:
    def __init__(
        self,
        encoder: MiniMaxH3Conditioner,
        model_id: str,
        backends: dict[str, list[str]],
        capacity: int,
        ttl: int,
        max_image_area: int,
        max_result_bytes: int,
        cache_bytes: int,
        control_port: int | None,
        local_url: str | None,
    ) -> None:
        if capacity < 1 or ttl < 1 or cache_bytes < 0:
            raise ValueError("Video job capacity and TTL must be positive and cache budget nonnegative")
        if control_port is not None and not 1 <= control_port <= 65535:
            raise ValueError("Video control port must be between 1 and 65535")
        self._control_port = control_port
        self._local_url = local_url
        self._control_token = os.getenv("XLLM_VIDEO_CONTROL_TOKEN")
        if control_port is not None and (not self._control_token or len(self._control_token) < 32):
            raise ValueError("Set XLLM_VIDEO_CONTROL_TOKEN to a secret with at least 32 characters")
        self._encoder = encoder
        self._model_id = model_id
        self._backends: dict[str, asyncio.Queue[str]] = {}
        if any(not urls for urls in backends.values()):
            raise ValueError("Each configured video partition requires at least one backend")
        for partition, urls in backends.items():
            replicas = dict.fromkeys(urls)
            available: asyncio.Queue[str] = asyncio.Queue(maxsize=len(replicas))
            for url in replicas:
                available.put_nowait(url)
            self._backends[partition] = available
        if max_image_area < 1 or max_result_bytes < 1:
            raise ValueError("Video area and result cache limits must be positive")
        self._max_image_area = max_image_area
        self._max_result_bytes = max_result_bytes
        self._capacity = capacity
        self._ttl = ttl
        self._jobs: dict[str, _VideoJob] = {}
        self._cache: OrderedDict[bytes, tuple[bytes, list[int]]] = OrderedDict()
        self._cache_bytes = cache_bytes
        self._used_bytes = 0
        self._encoder_lock = asyncio.Lock()
        self._encoder_pool = ThreadPoolExecutor(max_workers=1)

    async def lifecycle(self, app: web.Application) -> AsyncIterator[None]:
        async with ClientSession(timeout=ClientTimeout(total=3600)) as self._client:
            yield
            tasks = [job.work for job in self._jobs.values() if job.work is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._encoder_pool.shutdown(wait=True, cancel_futures=True)

    def _cached_condition(self, job: _VideoJob, key: bytes | None) -> tuple[bytes, list[int]] | None:
        if key is None or key not in self._cache:
            return None
        self._cache.move_to_end(key)
        job.conditioning_cache_hit = True
        return self._cache[key]

    async def _condition(self, job: _VideoJob, spec: VideoRequest) -> tuple[bytes, list[int]]:
        # A hit can bypass a long video encode. Recheck after waiting for an identical miss.
        job.timings["queue_s"] = 0.0
        key = await asyncio.to_thread(spec.conditioning_key) if self._cache_bytes else None
        if cached := self._cached_condition(job, key):
            return cached
        queued = time.monotonic()
        async with self._encoder_lock:
            job.timings["queue_s"] = time.monotonic() - queued
            if cached := self._cached_condition(job, key):
                return cached
            job.stage = "encoding"
            embedding, tags = await asyncio.get_running_loop().run_in_executor(
                self._encoder_pool,
                self._encoder.encode,
                spec.prompt,
                spec.task,
                spec.media_sources,
                *spec.dimensions,
                spec.frames,
            )
            if key is not None and len(embedding) <= self._cache_bytes:
                while self._used_bytes + len(embedding) > self._cache_bytes:
                    _, (old, _) = self._cache.popitem(last=False)
                    self._used_bytes -= len(old)
                self._cache[key] = embedding, tags
                self._used_bytes += len(embedding)
            return embedding, tags

    def _reserve_result(self, job: _VideoJob, size: int) -> None:
        # Each job owns its stored and in-flight bytes. Removing a job releases both.
        available = self._max_result_bytes - sum(item.result_bytes for item in self._jobs.values())
        if size > available:
            finished = [item for item in self._jobs.values() if item.work is None and item.result_bytes]
            if size > available + sum(item.result_bytes for item in finished):
                raise ValueError("Generated video exceeds the available result cache budget")
            for item in finished:
                del self._jobs[item.id]
                available += item.result_bytes
                if size <= available:
                    break
        job.result_bytes += size

    async def _receive_result(self, response: ClientResponse, job: _VideoJob, index: int) -> dict[str, Any]:
        header_size = int(response.headers["X-Json-Length"])
        if not 0 < header_size <= 1 << 20:
            raise ValueError("Invalid xLLM response header length")
        result, size = parse_video_header(await response.content.readexactly(header_size))
        self._reserve_result(job, size)
        try:
            video = await response.content.readexactly(size)
            if await response.content.read(1):
                raise ValueError("Unexpected bytes after xLLM video attachment")
            job.videos[index] = video
            return result
        finally:
            if index not in job.videos:
                job.result_bytes -= size

    async def _generate(self, job: _VideoJob, spec: VideoRequest, available: asyncio.Queue[str]) -> None:
        started = time.monotonic()
        embedding, tags = await self._condition(job, spec)
        job.timings["conditioning_s"] = time.monotonic() - started - job.timings["queue_s"]
        job.stage = "generating"
        # Rejoin the queue after each candidate so a large job cannot reserve all future slots.
        indices = iter(range(job.count))

        async def generate_next() -> None:
            for index in indices:
                await self._candidate(job, spec, available, index, embedding, tags)

        candidates = [asyncio.create_task(generate_next()) for _ in range(min(job.count, available.maxsize))]
        try:
            await asyncio.gather(*candidates)
        finally:
            # A failed candidate must not leave its siblings running.
            job.cancel_candidates()
            for task in candidates:
                task.cancel()
            await asyncio.gather(*candidates, return_exceptions=True)
        job.timings["total_s"] = time.monotonic() - started

    @asynccontextmanager
    async def _control(self, url: str) -> AsyncIterator[tuple[str | None, VideoProgress | _RemoteProgress | None]]:
        if url == self._local_url or (self._local_url is None and self._control_port is None):
            control_id = f"video_{uuid4().hex}"
            with video_progress(control_id, create=True) as control:
                yield control_id if control else None, control
            return

        if self._control_port is None:
            yield None, None
            return
        endpoint = URL.build(scheme="wss", host=URL(url).host, port=self._control_port, path="/v1/video/control")
        async with self._client.ws_connect(
            endpoint, headers={"Authorization": f"Bearer {self._control_token}"}
        ) as socket:
            remote_id = await socket.receive_str()
            progress = _RemoteProgress()

            async def receive_steps() -> None:
                async for message in socket:
                    progress.step = int(message.data)

            reader = asyncio.create_task(receive_steps())
            try:
                yield remote_id, progress
            finally:
                await socket.close()
                await reader

    async def _candidate(
        self,
        job: _VideoJob,
        spec: VideoRequest,
        available: asyncio.Queue[str],
        index: int,
        embedding: bytes,
        tags: list[int],
    ) -> None:
        ready = time.monotonic()
        url = await available.get()
        try:
            job.timings[f"backend_queue_{index}_s"] = time.monotonic() - ready
            async with self._control(url) as (control_id, control):
                job.controls[index] = control
                body, headers = await asyncio.to_thread(
                    spec.generation_payload, job.model, job.id, index, embedding, tags, control_id
                )
                sent = time.monotonic()
                async with self._client.post(url, data=body, headers=headers) as response:
                    response.raise_for_status()
                    result = await self._receive_result(response, job, index)
                received = time.monotonic()
                if isinstance(control, VideoProgress):
                    job.timings.update(control.timings(index, sent, received))
            job.timings[f"generation_{index}_s"] = received - sent
            result.update(index=index, seed=spec.seed + index, url=f"/v1/videos/{job.id}/content?index={index}")
            job.results.append(result)
            if index in job.delivered:
                job.delivered[index].set()
        finally:
            job.controls.pop(index, None)
            available.put_nowait(url)

    def _finish(self, job: _VideoJob, task: asyncio.Task[None]) -> None:
        # This is the asynchronous job boundary. Never retry a failed generation.
        job.work = None
        for event in job.delivered.values():
            event.set()
        if task.cancelled():
            job.stage = "cancelled"
        elif error := task.exception():
            job.error = str(error) or type(error).__name__
            logger.error("Video job %s failed during %s", job.id, job.stage, exc_info=error)
            job.stage = "failed"
        else:
            job.stage = "completed"
        asyncio.get_running_loop().call_later(self._ttl, self._jobs.pop, job.id, None)

    async def capabilities(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "model": self._model_id,
                "tasks": (["t2va"] if "fl2va" in self._backends else []) + list(self._backends),
                "replicas": {name: pool.maxsize for name, pool in self._backends.items()},
                "fps": 24,
                "sampling_rate": 32000,
                "balanced_steps": 50,
                "max_image_area": self._max_image_area,
                "result_cache_bytes": self._max_result_bytes,
                "conditioning_cache_bytes": self._cache_bytes,
                "request_schema": VideoRequest.model_json_schema(),
            }
        )

    async def create(self, request: web.Request) -> web.Response:
        spec = await _parse_request(request)
        if spec.model is not None and spec.model != self._model_id:
            raise web.HTTPBadRequest(text="Unknown video model")
        partition = "ref2va" if spec.task == "ref2va" else "fl2va"
        available = self._backends.get(partition)
        if available is None:
            raise web.HTTPBadRequest(text=f"No backend configured for {spec.task}")
        width, height = spec.dimensions
        if width * height > self._max_image_area:
            raise web.HTTPBadRequest(text=f"Video area exceeds {self._max_image_area} pixels")
        if len(self._jobs) >= self._capacity:
            oldest = next((key for key, job in self._jobs.items() if job.work is None), None)
            if oldest is None:
                raise web.HTTPTooManyRequests(text="Video queue full")
            del self._jobs[oldest]
        job = _VideoJob(
            self._model_id,
            spec.task,
            spec.size,
            spec.seed,
            spec.num_outputs_per_prompt,
            spec.frames,
            spec.num_inference_steps,
        )
        job.settings = spec.model_dump(
            include={"quality", "enable_cache_dit", "cache_dit_params"}, by_alias=True, exclude_none=True
        )
        self._jobs[job.id] = job
        job.work = asyncio.create_task(self._generate(job, spec, available))
        job.work.add_done_callback(lambda task: self._finish(job, task))
        return web.json_response(job.metadata())

    def _lookup(self, request: web.Request) -> _VideoJob:
        job = self._jobs.get(request.match_info["id"])
        if job is None:
            raise web.HTTPNotFound(text="Video job not found")
        return job

    async def retrieve(self, request: web.Request) -> web.Response:
        return web.json_response(self._lookup(request).metadata())

    async def list_jobs(self, request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [job.metadata() for job in reversed(self._jobs.values())]})

    async def delete(self, request: web.Request) -> web.Response:
        job = self._lookup(request)
        if job.work and job.work.cancel():
            job.cancel_candidates()
            job.stage = "cancelled"
            return web.json_response(job.metadata())
        del self._jobs[job.id]
        return web.json_response({"id": job.id, "object": "video.deleted", "deleted": True})

    async def content(self, request: web.Request) -> web.Response:
        job = self._lookup(request)
        index = request.query.get("index", "0")
        if not index.isdecimal() or len(index) > 2 or int(index) >= job.count:
            raise web.HTTPBadRequest(text="Invalid output index")
        if request.query.get("wait") == "true" and job.work and int(index) not in job.videos:
            await job.delivered.setdefault(int(index), asyncio.Event()).wait()
        if int(index) not in job.videos:
            raise web.HTTPConflict(text="Video not available")
        return web.Response(body=job.videos[int(index)], content_type="video/mp4")


def create_app(
    encoder: MiniMaxH3Conditioner,
    model_id: str,
    fl2va_urls: list[str],
    ref2va_urls: list[str] | None,
    capacity: int,
    ttl: int,
    cache_bytes: int = 0,
    control_port: int | None = None,
    *,
    local_url: str | None = None,
    max_image_area: int = _DEFAULT_MAX_IMAGE_AREA,
    max_result_bytes: int = _DEFAULT_RESULT_CACHE_MIB << 20,
) -> web.Application:
    backends = {"fl2va": fl2va_urls} if fl2va_urls else {}
    if ref2va_urls:
        backends["ref2va"] = ref2va_urls
    service = _VideoService(
        encoder,
        model_id,
        backends,
        capacity,
        ttl,
        max_image_area,
        max_result_bytes,
        cache_bytes,
        control_port,
        local_url,
    )
    app = web.Application(client_max_size=128 * 1024 * 1024)
    app.cleanup_ctx.append(service.lifecycle)
    app.router.add_post("/v1/videos", service.create)
    app.router.add_get("/v1/videos", service.list_jobs)
    app.router.add_get("/v1/videos/capabilities", service.capabilities)
    app.router.add_get("/v1/videos/{id}", service.retrieve)
    app.router.add_get("/v1/videos/{id}/content", service.content)
    app.router.add_delete("/v1/videos/{id}", service.delete)
    return app


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local H3 checkpoint root")
    parser.add_argument("--model-id", default="minimax-h3")
    parser.add_argument("--encoder-device", default="cpu")
    parser.add_argument("--fl2va-url", action="append", help="Repeat for each FL2VA replica on /v1/video/generation")
    parser.add_argument("--ref2va-url", action="append", help="Repeat for each Ref2VA replica on /v1/video/generation")
    parser.add_argument(
        "--conditioning-cache-mib", type=int, default=256, help="BF16 embedding budget, 0 disables reuse"
    )
    parser.add_argument("--control-port", type=int, help="Video control service port on each backend host")
    parser.add_argument("--local-url", required=True)
    parser.add_argument(
        "--max-image-area", type=int, default=_DEFAULT_MAX_IMAGE_AREA, help="Maximum pixels per video frame"
    )
    parser.add_argument(
        "--result-cache-mib", type=int, default=_DEFAULT_RESULT_CACHE_MIB, help="Shared MP4 memory budget"
    )
    parser.add_argument("--max-jobs", type=int, default=64)
    parser.add_argument("--result-ttl", type=int, default=3600, help="Seconds to retain finished jobs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args(argv)
    if args.conditioning_cache_mib < 0:
        parser.error("--conditioning-cache-mib cannot be negative")
    if args.control_port is not None:
        token = os.getenv("XLLM_VIDEO_CONTROL_TOKEN")
        if not token or len(token) < 32:
            parser.error("--control-port requires XLLM_VIDEO_CONTROL_TOKEN with at least 32 characters")
    if min(args.max_jobs, args.result_ttl, args.max_image_area, args.result_cache_mib) < 1:
        parser.error("--max-jobs, --result-ttl, --max-image-area and --result-cache-mib must be positive")
    from xllm.python.dit.minimax_h3_conditioning import MiniMaxH3Conditioner

    encoder = MiniMaxH3Conditioner(args.model, args.encoder_device)
    fl2va_urls = args.fl2va_url or []
    app = create_app(
        encoder,
        args.model_id,
        fl2va_urls,
        args.ref2va_url,
        args.max_jobs,
        args.result_ttl,
        args.conditioning_cache_mib << 20,
        args.control_port,
        local_url=args.local_url,
        max_image_area=args.max_image_area,
        max_result_bytes=args.result_cache_mib << 20,
    )
    web.run_app(app, host=args.host, port=args.port, print=logger.info, access_log=None)


if __name__ == "__main__":
    main()

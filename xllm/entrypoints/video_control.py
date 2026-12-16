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


"""Forward local H3 step progress to a gateway on a different host."""

from __future__ import annotations

import argparse
import asyncio
import os
import secrets
import ssl
from collections.abc import Sequence
from uuid import uuid4

from aiohttp import web
from aiohttp.typedefs import Handler

from scripts.logger import logger
from xllm.python.dit.video_progress import video_progress


def create_control_app(token: str) -> web.Application:
    expected = f"Bearer {token}".encode()

    @web.middleware
    async def authenticate(request: web.Request, handler: Handler) -> web.StreamResponse:
        authorization = request.headers.get("Authorization", "").encode(errors="surrogateescape")
        if not secrets.compare_digest(authorization, expected):
            raise web.HTTPUnauthorized()
        return await handler(request)

    app = web.Application(middlewares=[authenticate])
    app.router.add_get("/v1/video/control", _control)
    return app


async def _control(request: web.Request) -> web.WebSocketResponse:
    socket = web.WebSocketResponse(heartbeat=30)
    job_id = f"video_{uuid4().hex}"
    with video_progress(job_id, create=True) as control:
        if control is None:
            raise web.HTTPServiceUnavailable(text="Missing XLLM_VIDEO_JOB_DIR")
        await socket.prepare(request)
        try:
            # The worker can open the record as soon as the gateway receives the ID.
            await socket.send_str(job_id)
            last = -1
            while not socket.closed:
                step = control.step
                if step != last:
                    await socket.send_str(str(step))
                    last = step
                try:
                    await socket.receive(timeout=0.1)
                except asyncio.TimeoutError:
                    continue
        finally:
            # The worker retains its mapping even after the file is removed.
            control.cancel()
    return socket


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--cert-file", required=True, help="TLS certificate chain in PEM format")
    parser.add_argument("--key-file", required=True, help="TLS private key in PEM format")
    args = parser.parse_args(argv)
    token = os.getenv("XLLM_VIDEO_CONTROL_TOKEN")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not token or len(token) < 32:
        parser.error("Set XLLM_VIDEO_CONTROL_TOKEN to a secret with at least 32 characters")
    if not os.getenv("XLLM_VIDEO_JOB_DIR"):
        parser.error("Set XLLM_VIDEO_JOB_DIR to the driver's local progress directory")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(args.cert_file, args.key_file)
    web.run_app(
        create_control_app(token),
        ssl_context=context,
        host=args.host,
        port=args.port,
        print=logger.info,
        access_log=None,
    )


if __name__ == "__main__":
    main()

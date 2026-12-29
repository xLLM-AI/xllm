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

"""CPU tests for conditioning identity, the HTTP boundary and paired capture validation."""

import base64
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from task_submission import prepare, run


class RunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.sample = prepare.load_samples()[0]
        self.embedding = np.arange(2 * 5120, dtype="<f4").reshape(2, 5120)
        self.tags = np.ones(2, dtype="<i8")
        self.manifest = {
            "model_id": "a" * 64,
            "embedding_sha256": {"654": prepare.embedding_hash(self.embedding, self.tags)},
        }
        self.meta = run._metadata(self.sample, self.manifest)

    def test_feature_lock_rejects_swaps_and_corruptions(self) -> None:
        def write(prompt: str) -> None:
            np.savez(self.directory / "654.npz", prompt=prompt, embedding=self.embedding, tags=self.tags)

        write(self.sample["prompt"])
        actual, tags = run._read_embedding(self.sample, self.directory, self.manifest)
        np.testing.assert_array_equal(actual, self.embedding)
        np.testing.assert_array_equal(tags, self.tags)
        write("different prompt")
        with self.assertRaisesRegex(ValueError, "Conditioning changed"):
            run._read_embedding(self.sample, self.directory, self.manifest)
        self.embedding[0, 1] += 1
        write(self.sample["prompt"])
        with self.assertRaisesRegex(ValueError, "Conditioning changed"):
            run._read_embedding(self.sample, self.directory, self.manifest)
        self.tags[0] = 0
        with self.assertRaisesRegex(ValueError, "text tag"):
            prepare.embedding_hash(self.embedding, self.tags)
        self.embedding[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            prepare.embedding_hash(self.embedding, self.tags)

    def test_wire_format_and_warmup(self) -> None:
        captured = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                captured.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                result = {
                    "width": 960,
                    "height": 544,
                    "seed": "696",
                    "fps": 24,
                    "num_frames": 124,
                    "video": {"base64": base64.b64encode(b"test payload").decode()},
                }
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"output": {"results": [result]}}).encode())

            def log_message(self, format: str, *args: object) -> None:
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.handle_request, daemon=True)
            worker.start()
            warmup = run._payload(self.meta, self.embedding, self.tags, -1)
            self.assertEqual(run._request(server.server_port, warmup, self.meta), b"test payload")
            worker.join(timeout=5)
        path, body = captured[0]
        self.assertEqual(path, "/v1/video/generation")
        self.assertEqual(body["parameters"]["num_inference_steps"], 49)
        self.assertEqual(body["parameters"]["size"], "960*544")
        self.assertEqual(body["parameters"]["seed"], 696)
        self.assertEqual(body["input"]["prompt"], self.sample["prompt"])
        features = body["input"]["prompt_embed"]
        self.assertEqual(features["shape"], [2, 5120])
        self.assertEqual(features["parameters"]["prompt_token_tags"], {"int64_tensor_param": [1, 1]})
        self.assertEqual(features["parameters"]["h3_eval_id"]["int64_param"], -1)
        features["parameters"]["h3_eval_id"]["int64_param"] = 654
        self.assertEqual(body, run._payload(self.meta, self.embedding, self.tags, 654))

    def test_rejects_partial_runs_and_divergent_ranks(self) -> None:
        with (self.directory / "video.rgb").open("wb") as stream:
            stream.truncate(124 * 544 * 960 * 3)
        np.ones(2 * 165333, dtype="<f4").tofile(self.directory / "audio.f32")
        record = {
            "id": 654,
            "seed": 696,
            "enabled": True,
            "sampling_rate": 32000,
            "denoise_ms": 1000.0,
            "cache_after_bytes": 0,
            "noise_hash": "noise",
            "embedding_hash": "embedding",
            "steps": [{"branch": "refresh"} for _ in range(49)],
        }
        for rank in range(8):
            (self.directory / f"rank_{rank}.json").write_text(json.dumps(dict(record, rank=rank)), encoding="utf-8")
        self.assertEqual(run._check_output(self.directory, self.meta, True, 654), ("noise", "embedding"))
        record["steps"][7]["branch"] = "reuse"
        (self.directory / "rank_3.json").write_text(json.dumps(dict(record, rank=3)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Ranks disagree"):
            run._check_output(self.directory, self.meta, True, 654)
        with self.assertRaisesRegex(ValueError, "Invalid request"):
            run._check_output(self.directory, self.meta, False, 654)
        (self.directory / "video.rgb").write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "Missing RGB"):
            run._check_output(self.directory, self.meta, True, 654)


if __name__ == "__main__":
    unittest.main()

<!-- Copyright 2026 The xLLM Authors. Licensed under Apache-2.0. -->

# M0: shared-component migration baseline

M0 freezes observable behavior before extracting the shared SDK. It does not
replace the tokenizer, template renderer, scheduler, or transport. The first
recorded model is Qwen3-8B; real SentencePiece/Tiktoken models, DeepSeek V4,
and multimodal inference need separate captures. The Qwen3-8B record includes
direct HTTP and gateway P/D inference.
Existing unit tests cover their supported protocol/template boundaries, but are
not substitutes for those model captures.

## Build

Build xllm from the same checkout and dependency revisions as service. On an
Ascend development machine, install it inside the development container with
`python setup.py install --device npu`. Use Release builds for timing; `--dev`
changes optimization and must be recorded separately. Do not reuse an unrelated
installed binary as the engine baseline.

From the checkout root, in a prepared Linux build environment:

```bash
cmake -S xllm-service -B /path/to/service-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build /path/to/service-build \
  --target xllm_master_serving service_migration_baseline tests/all --parallel 8
ctest --test-dir /path/to/service-build/tests --output-on-failure
```

`service_migration_baseline` is an explicitly invoked capture executable, not a
CTest that downloads a model. It exercises the actual service tokenizer factory,
bounded pool, and Jinja JSON rendering interface. HTTP capture additionally
exercises typed OpenAI/Anthropic adapters and the live engine.

## Start isolated processes

Use a fresh etcd data directory, unused ports, and a unique namespace. Start
service with the model's tokenizer directory, then start Prefill and Decode
engines with the same model ID, `--enable_service_routing=true`,
`--enable_disagg_pd=true`, `--instance_role=PREFILL` / `DECODE`, and the explicit
P/D ports and transfer settings from the run manifest. Use the repository's
disaggregated P/D guide for the deployment flow. Start a third engine with
`--enable_service_routing=false` on a separate idle NPU and
port for direct HTTP capture. Service-routing mode sends results through the
gateway callback channel, so its HTTP endpoint cannot be the direct baseline.
Pass the direct instance URL as `--engine-url`. See the
service getting-started guide for the registration flow. Record exact commands,
environment overrides, readiness times, compiler/dependency versions, and binary
paths in a JSON run manifest. Never stop another task's processes or reuse its
etcd namespace. Check that the selected NPU is idle immediately before starting
the engine, and wait if it is occupied.

## Capture

```bash
python xllm-service/tests/capture_migration_baseline.py \
  --model-path /path/to/Qwen3-8B --model-id Qwen3-8B \
  --probe /path/to/service-build/tests/service_migration_baseline \
  --engine-binary /path/to/installed/xllm/xllm \
  --service-binary /path/to/service-build/xllm_service/xllm_master_serving \
  --engine-url http://127.0.0.1:19000 \
  --service-url http://127.0.0.1:19888 \
  --run-manifest /path/to/run.json \
  --process-pid ENGINE_PID --process-pid SERVICE_PID \
  --samples 16 --concurrency 2 --warmup 2 \
  --output /path/to/new-baseline
```

The output directory must not exist. Capture writes:

- `probe.json`: exact prompts, prompt token IDs, both special-token decode modes,
  explicit encode policy, and all renderer/tokenizer timing samples.
- `source_files.json`: hashes of tracked and unignored files in the checkout.
- `report.json`: model/config/weight and binary hashes, source/dependency
  revisions, host and process RSS, raw HTTP/SSE responses, usage, status codes,
  and client-observed latency/TTFT/TPOT samples.

Keep outputs outside the checkout so they do not become inputs to their own
source manifest. Keep the fixture file unchanged for comparisons. Every weight
shard is hashed; the collector does not assume the directory name identifies
the weights. The Git revision plus source manifest identifies uncommitted code
when capturing before a commit.

Use `--compare /path/to/previous/report.json` to require exact
prompt/token/decode contracts and identical model files. HTTP raw bodies retain
IDs, timestamps, tools, reasoning, usage and event ordering for review; the
collector does not silently discard those fields to claim response equivalence.
It validates HTTP statuses, envelopes and stream completion against the cases.
Comparison does not assert bitwise equality of generated text or SSE chunking.

Timing summaries use nearest-rank p50/p95/p99. The benchmark runs the fixed
`chat_stream` fixture against service after explicit warmup. TTFT is time to the
first content/reasoning/tool delta, not the initial role/header event.
`observed_tpot_ms` is `(response latency - TTFT) / (output tokens - 1)`, when
defined; it includes client/transport completion overhead and is not the engine's
internal kernel timing. Sixteen requests are a smoke baseline, not a capacity or
tail-latency claim. Record other machine workloads and repeat under controlled
conditions before setting a performance acceptance threshold.

## Intentional fix and recorded differences

The engine's wire status values 6/7/8 mean unavailable/not-found/rate-limited,
while service's local values mean unauthenticated/unavailable/unimplemented.
M0 replaces the RPC cast with an explicit conversion using the engine enum,
preserves error messages, and maps the semantic errors to HTTP 503/404/429.
Unknown wire integers become UNKNOWN, including integers that would truncate to
zero in the local uint8 enum. Local authentication and unsupported-operation
errors remain HTTP 401/501. The RPC and CallData tests cover these contracts for
OpenAI and Anthropic; this is an intentional correction, not a compatibility
baseline to preserve from the old cast.

Live DEFAULT-mode validation also exposed that the gateway attached an empty
P/D routing message to every request. The engine correctly rejects routed
requests outside P/D mode. M0 now attaches routing only when the scheduler has
selected a Decode route, for completion, chat and Anthropic requests. Client
routing fields are cleared before applying the scheduler's decision.

DEFAULT mode still has an independent existing limitation: its engine path does
not attach the structured chat output formatter required by the current gateway.
Completion works, but chat and Anthropic requests fail with missing `chat_output`,
even with both parsers configured. The validation record retains this failed
capture explicitly. The passing gateway baseline uses P/D, where the Decode
formatter is installed. Do not claim passing DEFAULT chat coverage from it.

The invalid-content fixture records a separate existing boundary difference:
gateway JSON normalization uses bRPC `SetFailed`, while the engine has structured
input validation. Its target-specific HTTP status and error envelope are explicit
in `migration_cases.json`. Do not weaken a success expectation to make a capture
pass; inspect the raw response and document any existing discrepancy before
changing a fixture. Fixing that API boundary is separate from extracting the SDK.

Qwen3-8B is a text-only model. Do not claim image inference or V4 template coverage
from a passing Qwen3 run. Environment-specific results and uncovered cases belong
in the checked-in M0 validation record, alongside the exact source baseline and
artifact hashes.

<!-- Copyright 2026 The xLLM Authors. Licensed under Apache-2.0. -->

# M0 validation: Qwen3-8B on 910b-69

Recorded on 2026-12-11 in container `zx-xllm-npu`. The Qwen3-8B direct HTTP
and gateway P/D captures passed, including a separate strict contract replay.
This freezes the pre-extraction behavior; it does not implement the M1 SDK.
DEFAULT chat has a known failure recorded below and is not covered by the
passing gateway result.

## Source and artifacts

- Branch: `test/service-migration-m0`, created from upstream `main` at
  `e4d9f2143b1ec9f14ecfb14eb9cb6a9d0431a5d4`.
- Capture checkout: `74862f74587f8ccb7bb799b12d3f1853f0962d55`, clean for both
  final captures. Their complete source-file manifests match byte for byte.
- Engine binary was built at `be818328d`; service was rebuilt at `99d50ccb9`.
  Subsequent changes before capture only strengthened the capture assertions.
  The final commit adds documentation and evidence without changing binaries.
- Model: ModelScope `Qwen/Qwen3-8B`, native BF16, TP1. The five weight shards,
  model configuration, tokenizer JSON and embedded Jinja template configuration
  are identified by SHA-256 in [report.json](report.json).
- Installed wheel: `xllm_npu_torch2_10_0-0.12.0-cp312-cp312-linux_aarch64.whl`,
  250,500,736 bytes; SHA-256
  `b927ff426f378cdba75bdc6d58516429529e33735d36c47fe96c2ac2eca9a0af`.
  Installation contains 938 headers and `XLLMNativeConfig.cmake`.

[report.json](report.json) retains every HTTP/SSE body, response field, usage,
status, request, binary hash, model hash, source revision, process RSS and timing
sample. [probe.json](probe.json) retains all offline timing measurements and
exact prompt/token/decode values. [source_files.json](source_files.json) is the
source manifest whose digest appears in both final reports.
[replay_report.json](replay_report.json) records the separate successful replay.
Dynamic IDs and timestamps remain in the raw responses. Generated text and SSE
chunk boundaries are not asserted to be byte-identical across runs.

## Environment and build

The machine is shared: other tasks occupied NPU 0 and 4-7 during validation.
Each selected NPU was checked idle immediately before its process started.
Prefill used physical NPU 1, the independent direct engine used NPU 2, and
Decode used NPU 3. All were TP1. Graph execution, schedule overlap and prefix
caching were disabled; the KV-cache cap was 2 GiB per instance. P/D used PUSH,
shared memory and the `baidu_std` result protocol. The exact commands, ports,
namespace and environment overrides are in [run-pd.json](run-pd.json).

| Dependency | Recorded version/configuration |
| --- | --- |
| Architecture / compiler | aarch64 / GCC 12.3.1 (openEuler) |
| Python / PyTorch | Python 3.12.13 / torch 2.10.0+cpu, torch-npu 2.10.0.post7 |
| C++ ABI | `_GLIBCXX_USE_CXX11_ABI=1`, ATB `cxx_abi_1` |
| CANN / driver | 9.3.0.P256 / npu-smi 26.1.1 |
| CMake / Rust / Cargo | 3.31.12 / 1.96.0 / 1.96.0 |
| Protobuf / Abseil | 3.21.12 / 20230802.1 |
| C++ Rust tokenizer | tokenizers 0.21.4; engine unicode-segmentation 1.11.0, service 1.14.0 |
| Python tokenizer package | tokenizers 0.23.3; distinct from the C++ implementation |
| etcd | 3.6.1 |

Full native dependency versions and ABI identifiers are in
[vcpkg-status.txt.gz](vcpkg-status.txt.gz) (the original status file, gzip-compressed). Both resolved Rust lockfiles and their
digests are retained; [environment.json](environment.json) records the Python
packages, build commands, cache overrides, package digest and build timings.

Engine installation ran inside the container in an isolated venv with system
site packages, using `python setup.py install --device npu --tilelang-jobs 8`.
It was a Release install with `SKIP_EXPORT=1`, so the optional Python export
extension was excluded. This validates the native serving binary and installed
headers, not the Python extension or an independent SDK consumer.

The successful resumed engine installation took 1,123.82 s. Earlier attempts
had already compiled the nine AOT families and kernel binding; this is not a
cold-build measurement. Two environment repairs were needed: restoring the
exact SHA-verified glog archive to its task-local CMake cache and pointing the
task-local vcpkg include alias at the matching existing dependency installation.
No repository source was changed for either repair.

The successful repeat service build took 0.119 s with all targets already built.
The initial timestamp files describe a failed configuration and are excluded.
A cold service-build timing remains unmeasured. These cached/incremental
observations must not be used to claim build-time improvement in later phases.

## Validation results

- Service Release build and CTest: **191/191 passed**, 2.23 s. The complete
  CTest result is [service-tests-final.log](service-tests-final.log).
- Offline capture: 4 real Qwen Jinja cases, 64 render/encode repetitions each;
  8 tokenizer combinations including Unicode, empty input and special tokens.
  Prompt bytes, token IDs and both decode policies were stable.
- HTTP capture: **18/18 target/case contracts passed**: chat, chat stream,
  reasoning, tool call, completion, Anthropic, Anthropic stream, invalid
  temperature and invalid content, each against direct engine and gateway P/D.
  The target-specific invalid-content error below is an explicit known difference.
- Text chat returned `baseline ready`; completion included `Paris`; reasoning
  contained a parsed reasoning field; the tool call was `get_weather` with
  `{"city":"Paris"}`. Streaming assertions checked content, completion events,
  and requested OpenAI usage.
- Replay: 18/18 interface contracts, 4 benchmark requests at concurrency 1,
  plus exact prompt/token/decode, model-file and fixture-digest comparison.
  Both final captures had clean worktrees and identical source manifests.
- Local Ruff, Python compilation, clang-format 20.1.6, whitespace checks and
  commit hooks passed.

The fixed service streaming benchmark used 29 input tokens, 3 output tokens,
2 warmups, 16 measured requests and concurrency 2:

| Client observation | p50 | p95 | p99 |
| --- | ---: | ---: | ---: |
| Response latency, ms | 95.67 | 136.10 | 136.10 |
| First content delta, ms | 37.00 | 73.64 | 73.64 |

The observed rate was 19.57 requests/s. This short, shared-machine sample is a
smoke baseline, not a capacity/SLO or tail-latency acceptance threshold. Raw
TPOT estimates remain in the report. The gateway's final RSS was 243.07 MiB;
native engine RSS was 4054.56 MiB direct, 5502.68 MiB Prefill and 5132.55 MiB
Decode. Launcher processes are listed separately in the report.

Offline prompt lengths were text 29, Unicode 25, reasoning 25 and tool-history
190 tokens. Text render/encode p50 was 139.35/57.47 microseconds; tool-history
render/encode p50 was 254.73/317.10 microseconds. Each operation's full samples
are in the probe rather than inferred from an end-to-end HTTP duration.

## Differences and coverage limits

| Behavior | Decision |
| --- | --- |
| Engine wire errors 6/7/8 were misread as gateway-local enums | Corrected explicitly to HTTP 503/404/429; all engine errors and unknown integers are covered through the production RPC adapter and HTTP serializers. |
| Empty P/D routing was attached to DEFAULT requests | Corrected: only a scheduler-selected Decode route creates the routing message; client routing is cleared. |
| DEFAULT chat/Anthropic lack structured `chat_output` | Existing limitation, retained in [known_default_failure.json](known_default_failure.json). Parsers alone do not enable its missing formatter; repairing DEFAULT response construction is separate work. Completion succeeds. |
| Invalid text content item lacks `text` | Existing direct-engine HTTP 400 JSON versus gateway HTTP 500 text. Both raw responses are retained; the fixture makes the distinction explicit. |
| Anthropic/reasoning token budgets end before a final text answer | The recorded fixtures intentionally capture reasoning and max-token termination; they do not assert an arithmetic answer or Anthropic literal text. |

Real SentencePiece/Tiktoken assets, DeepSeek V4 and multimodal inference were
not run. Existing protocol/template tests do not replace those model captures.
No performance threshold or production SLO was supplied. Before those models
are migrated, add their asset-backed contracts; before performance acceptance,
collect a controlled workload with adequate samples and define the service SLO.

## Reproduce

Use the same model digests and matching dependency/ABI environment. In the
container, configure service from the same checkout:

```bash
cmake -S xllm-service -B /dev/shm/service-migration-m0/service-build -G Ninja \
  -DUSE_ASCEND=OFF -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DVCPKG_MANIFEST_INSTALL=OFF \
  -DVCPKG_INSTALLED_DIR=/opt/xllm-unified-forward-input-build/cmake.linux-aarch64-cpython-312/vcpkg_installed
cmake --build /dev/shm/service-migration-m0/service-build \
  --target xllm_master_serving service_migration_baseline tests/all --parallel 8
ctest --test-dir /dev/shm/service-migration-m0/service-build/tests \
  --output-on-failure --parallel 4
```

After preparing the CANN environment, use the recorded `etcd`, `service`,
`engine_direct`, `prefill` and `decode` commands and their per-process overrides
from `run-pd.json`. Select idle NPUs and unused ports first. The old `engine`
entry describes the stopped DEFAULT experiment, not a fourth live engine.
Never reuse the recorded PIDs for a new launch.

The complete capture command is in [run-final.json](run-final.json), and the
comparison command is in [run-final-replay.json](run-final-replay.json).
Change deployment paths, current PIDs, URLs and the fresh output directory as
needed. Point `--compare` at this record's `report.json` for future migrations.
Outputs must stay outside the checkout to avoid hashing their own artifacts.
See [the capture guide](../../MIGRATION_BASELINE.md) for the collector contract.

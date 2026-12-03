# OPT-01 current measured results

**Current NPU measurements and fixed-order precision follow-up are complete.**
Results apply to the exact measured source and documented configurations below.

## Source and environment

Measured Python feature: `1a14ec81b61aa651606924391b0aef0a2f9f98ed`, based on upstream
`0d5231679bd7549b1c6b0e2212773601829407c5`. One physical Ascend 910B2, TP1,
64 GiB HBM; openEuler 24.03 LTS-SP3 container, Python 3.12.13, PyTorch 2.10.0+cpu,
torch_npu 2.10.0.post4, CANN 9.1.0, Triton 3.5.0, triton_ascend 3.2.2 and
TileLang 0.1.4. The container has a 16-CPU limit and 96 GiB host-memory limit.

The native core was freshly compiled at `4217f212`. The later Python-only weight
helper correction was repacked into the wheel; all other member CRCs are identical.
The xllm-kernel component was reused after source equivalence and file hashes were
verified; intervening changes only replaced license URLs. xllm_ops uses `8bd2b014`
and its upstream build script generated the recorded CATLASS macro adaptation.
The active SDK has no private loader/ELF changes. FLA and ops-transformer were
not built or evaluated. See `evidence/measured_source_manifest.json`.

Both A and B use the same corrected ND weight preparation when internal formats
are disabled. This matches the actual SDK layout, values and matrix products;
it avoids unnecessary GE/TBE initialization. Twenty real SDK comparisons cover
both layout settings, FP16/BF16 and five shapes.

A clean Git merge-tree check against December 3 main `acc8952053b30400bed26334b4f792dd9a0b6c8f`
found no conflicts. That is a separate source-compatibility check, not a runtime
test on the newer merged tree. The running checkout was kept pinned.

## Correctness and model integration

Four current installed-wheel pytest entrypoints passed. Numerical tolerances
remain `atol=rtol=0`.

| Coverage | Current result |
|---|---|
| Six eager comparisons to real unfused NPU operators | Q/K/V maximum absolute error 0 |
| Six fake/meta cases | Shape, dtype and device checked |
| Eight ACLGraph input mutations | Both QKV and T/H/W positions changed at stable addresses; maximum error 0 |
| Twelve initialization/dispatch cases | Supported and existing paths selected before execution |
| Six boundary/fallback forwards | Position 0/262143, four local-head pairs, alternate sections and FP16 legacy path |
| Twenty actual ND/NZ SDK comparisons | Layout, values and matrix products identical |
| Functional run: 1,008 requested layer calls plus 180 startup calls | Q/K/V and Attention maximum error 0; changed elements 0 |
| Difference-input probe: 2,448 requested layer calls plus 180 startup calls | Q/K/V and Attention maximum error 0; changed elements 0 |
| Functional A/B, 36 requests per variant | Identical payloads and all output texts identical |

Functional inputs cover single image, larger image, multiple images, video,
long context and unequal-length mixed batches. Direct Attention checks clone
the actual result before the reference reuses the backend workspace. Inference
continues with the saved fused result. Offline hooks are removed for ordinary
timing runs and the installed source is verified against the measured source.

## Full accuracy evaluations

EvalScope 1.8.1, no sampling limit, temperature 0, top-p 1, seed 42, maximum
output 2048 and concurrency 32. GSM8K uses the default four-shot test split.
MMBench includes both complete CN and EN dev splits. Dense Qwen3-8B disables
thinking consistently. All 11,296 paired input-content hashes match, and all
22,592 individual evaluation requests completed without a recorded request error.

| Model / dataset | A correct / samples | B correct / samples | A accuracy | B accuracy |
|---|---:|---:|---:|---:|
| Qwen3-VL-8B / MMBench CN+EN | 7491 / 8658 | 7501 / 8658 | 86.5211% | 86.6366% |
| Qwen3-VL-8B / GSM8K | 1245 / 1319 | 1244 / 1319 | 94.3897% | 94.3139% |
| Qwen3-8B unchanged path / GSM8K | 1229 / 1319 | 1221 / 1319 | 93.1766% | 92.5701% |

Full responses are not identical. In MMBench, CN correct counts are 3730/3728
and EN counts are 3761/3773 for A/B. Scores differ on 406 MMBench, 13 VL GSM8K
and 18 dense GSM8K inputs, with changes in both directions. Reaching the output
limit remains part of the recorded result, not an ignored error. No statistical
accuracy non-inferiority or quality-improvement claim is made.

The fixed-order follow-up uses all 28 VL and 30 dense GSM answer/score differences
plus a deterministic balanced subset of 40 MMBench score differences. It repeats
single-request A/B/A and separately checks actual VL Attention on those inputs.
All 98 complete responses match across A/B/A, including all three pairwise
comparisons. The follow-up does not replace the original full scores or cover
all 590 MMBench answer/score differences. It supports execution variability as
an explanation, without proving the cause of every batched difference.

The separate real Attention probe checked 68 requested prefills (2448 layer
calls) and five startup forwards (180 layer calls), all with zero error. The
initial diagnostic wrapper omitted startup forwards from its expected count;
the retained raw rows were then strictly matched to startup logs and all 68
API prompt-token counts. No comparison was excluded or tolerance relaxed.
See `evidence/precision_control_summary.json` and the fixed case plan.

## Exact 2048-input / 2048-output performance

Same-device serial unfused A / fused B / returning unfused A2. One full-length
warmup and three measured waves per concurrency. All 792 requests, including
warmups, passed exact count checks; the measured series contains 594 requests
in 36 waves. Text and real 448x448 photograph payloads match across variants.

Prefix, encoder and processor caches were disabled; decode ACLGraph enabled,
block size 128, maximum sequences 32, prefill budget 8192, chunked prefill and
scheduling overlap disabled. C32 is client concurrency, not necessarily one
32-request prefill batch. This series has no profiler or numerical hooks.

| Input / concurrency | A TTFT ms | B TTFT ms | A2 TTFT ms |
|---|---:|---:|---:|
| Text / 1 | 152.107 | 139.563 | 151.154 |
| Text / 32 | 2,341.212 | 2,221.609 | 2,466.789 |
| Image / 1 | 237.737 | 226.965 | 246.832 |
| Image / 32 | 2,862.641 | 2,723.485 | 2,764.802 |

The observed median TTFT reduction is 1.49-9.94% against the two bracketing
baselines. C32 image ranges overlap returning A: B 2604.500-2732.599 ms versus
A2 2720.487-2773.741 ms. This case does not establish a stable improvement.
All wave ranges, medians and TPOT are retained in `evidence/performance_summary.json`.

| Input / concurrency | A output token/s | B | A2 |
|---|---:|---:|---:|
| Text / 1 | 58.442 | 58.420 | 58.759 |
| Text / 32 | 928.309 | 934.423 | 919.832 |
| Image / 1 | 58.422 | 58.485 | 57.507 |
| Image / 32 | 918.908 | 922.874 | 905.517 |

Small long-decode throughput changes do not establish a stable decode speedup.

## Independent decoder prefill and memory

Separate instrumented real-image 2048/2048 A/B/A, three measured waves at C1/C32.
NPU events bracket decoder forward, excluding vision, LM head, queueing and
networking. C32 below is summed decoder event time for a 32-request wave, not
single-request latency. Explicit synchronization affects these measurements;
they are not merged with uninstrumented TTFT.

| Concurrency | A decoder prefill ms | B | A2 |
|---|---:|---:|---:|
| 1 | 140.039 | 128.712 | 140.081 |
| 32 | 4,279.092 | 4,049.217 | 4,269.196 |

Decoder event sums decreased 5.15-8.12% against the bracketing baselines.

| Concurrency | A peak allocated MiB | B | A2 |
|---|---:|---:|---:|
| 1 | 53,353.750 | 53,354.250 | 53,353.750 |
| 32 | 54,220.546 | 54,222.547 | 54,220.546 |

Peak allocation increased approximately 0.501 MiB at C1 and 2.001 MiB at C32.
Peak reserved memory is unchanged at 53814/54554 MiB for C1/C32. Counters were
reset and acknowledged before each complete wave, so peaks include vision,
prefill and decode. Separately sampled 50 ms HBM peaks are lower bounds.

Instrumented throughput A/B/A2 is 57.939/57.997/57.170 token/s at C1 and
917.804/913.216/918.879 at C32. C32 B is slightly slower in this series and its
range overlaps the baselines; no throughput non-inferiority claim is made.

## Real-image profiling

A separate warmed photograph request has 1714 input and one output token.
A/B payload hashes match. CANN msprof exports are retained with SHA-256 hashes.

| Device task | A | B |
|---|---:|---:|
| Independent RmsNorm | 73 | 1 |
| RopeWithSinCosCache | 36 | 0 |
| Ordinary-QKV fused kernel | 0 | 36 |
| Shared position prepare | 0 | 1 |
| AddRmsNorm | 72 | 72 |
| Slice, including unrelated operations | 221 | 113 |
| Total device task rows | 1476 | 1297 |

Independent norm plus mRoPE task durations sum to 10.755 ms in A. Fused work,
shared preparation and the remaining independent norm sum to 2.265 ms in B.
These are single-trace task sums, not repeated-run end-to-end durations.
Vision encoder normalization and rotary work remain.

## Scope and limitations

The supported specialization is NPU BF16, full head/rotary dimension 128,
interleaved sections `[24,20,20]` and four documented local-head pairs. Other
configurations choose the existing path before execution; failures propagate.
Current full-model testing is TP1. Full-model TP2/4/8, FP16 fusion, arbitrary
partial rotary, torch.compile and whole-model prefill graph capture are not
claimed. The serving backend uses decode ACLGraph; operator capture/replay is
checked separately. The supplied Qwen3-30B-A3B is outside this VL optimization.

Full batched scores remain separate from the controlled fixed-order checks.
Historical A3 measurements were archived and are not relabelled as current tests.

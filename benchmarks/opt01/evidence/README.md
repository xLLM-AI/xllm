<!-- Copyright 2026 The xLLM Authors. Licensed under Apache-2.0. -->

# OPT-01 current measurement summaries

These records belong to feature source `1a14ec81b61aa651606924391b0aef0a2f9f98ed`,
based on upstream `0d5231679bd7549b1c6b0e2212773601829407c5`, on one physical
Ascend 910B2. They replace the earlier A3 summaries. Original historical records
remain in the experiment archive and the earlier draft PR history.

| File | Evidence and interpretation |
|---|---|
| `performance_summary.json` | Uninstrumented A/B/A; actual 2048/2048 tokens, C1/C32, all waves, TTFT, TPOT and throughput. C32 image ranges overlap returning A. |
| `accuracy_summary.json` | Six full EvalScope runs, exact correct counts and paired answer/score differences. Original scores are preserved. Identical inputs do not imply identical responses. |
| `extended_summary.json` | Actual Attention checks and separate decoder-event/allocator-peak A/B/A. C32 prefill is the sum over a 32-request wave. Sampled HBM peaks are lower bounds. |
| `profile_summary.json` | Same warmed photograph, 1714 input and one output token. Exported msprof task counts/durations are separate from 2k/2k timing. |
| `kernel_checks.json` | Six eager, six fake/meta and eight mutated-input ACLGraph cases against real current unfused operators. |
| `dispatch_checks.json` | Twelve real initialization/dispatch conditions. |
| `boundary_checks.json` | Six real boundary and supported fallback executions. |
| `linear_weight_checks.json` | Twenty real SDK API comparisons: both format settings, FP16/BF16 and five shapes. |
| `precision_control_summary.json` | All 98 fixed-order A/B/A full responses match; 2448 requested plus 180 startup Attention comparisons have zero error. The original startup-count assertion and subsequent strict audit are retained. |
| `precision_control_cases.json` | All 58 GSM answer differences and 40 deterministically balanced MMBench score differences, with source input hashes and seed. |
| `measured_source_manifest.json` | Actual source hashes, environment, incremental-wheel/native-build provenance and separate clean-merge compatibility check. |

Complete response records, per-wave requests, original profiler CSVs and tensor
logs are retained in the experiment archive. Compact accuracy records retain
input-content hashes and full generated responses; raw image bytes are not
duplicated here. Model weights and connection credentials are excluded.

Fixed-order precision follow-up remains separate from the original full scores.
Full-model TP2/4/8, arbitrary partial rotary, FP16 fusion, torch.compile and
whole-model prefill graph capture are not claimed. Three waves do not establish
statistical accuracy/throughput non-inferiority or cross-machine portability.

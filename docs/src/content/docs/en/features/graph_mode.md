---
title: "Graph Mode"
sidebar:
  order: 81
---
## Overview

xLLM supports Graph Mode: computation graphs are pre-captured and replayed in subsequent runs to reduce CPU overhead and improve inference performance. Graph Mode has corresponding implementations on different hardware platforms.

## Feature Description

To optimize Host-side scheduling, graph mode submits a large task from the CPU once and then executes small kernels in a streaming manner on the device, significantly reducing startup time and device bubbles.

In the xLLM engine, Graph Mode provides the following:

### Dynamic Shape Parameterization
  - Key dynamic dimensions other than num_tokens are treated as whole-graph input parameters, including batch_size, kv_seq_lens, q_seq_lens, block_table_size, and the like, for flexibility. During memory allocation and kernel configuration. At graph launch, the actual values of these parameters are passed so kernels use the correct strides to access data.

### Piecewise Graph
  - When some operators do not support graph capture and thus break the full graph, each segment (piece) after the break is captured as a separate graph. This maximizes graph-mode benefits even when the full graph cannot be captured, and is commonly used for prefill and chunked prefill.

### Double-Buffered Decode
  - `enable_graph_double_buffer` used to apply to the libtorch path only; the Python decode path now
    also holds two graph instances and two sets of static inputs. During the current replay, the
    worker's prepare thread writes the next step's inputs into the other set and updates the
    per-layer attention Host parameters that step will use, so the next step only replays. The
    prepare thread comes from `enable_schedule_overlap`, so the Python path needs that flag as well.
    It covers plain decode steps under DP 1 without KV-capacity graphs; any other step is still
    prepared while it executes, and draft workers keep a single set. The cost is twice the graph
    instances and static inputs, about 450 MB at a decode limit of 32.

### KV capacity graphs for Python decode on Ascend

For ordinary generation with `--model_impl=python --enable_graph=true`, the
runner can capture paged attention at several KV capacities during startup.
DP, CP, KV split and layerwise split must each be 1. Tensor parallelism is
supported. The backend must read live sequence lengths from the device.
Backends that require host lengths retain the usual decode path, including
double buffering when enabled.

The host selects the smallest captured tier covering the longest KV bound
in the batch. Attention masks the unused tail on the device. Tiers start at
4 pages and grow by a factor of 4. The last tier covers the full table and
absorbs any tier greater than half its size. A 321-page table uses 4, 16,
64 and 321 pages.

This avoids updating each layer's host lengths on every replay. Each decode
batch shape needs one graph per tier, which increases startup time and graph
memory. Shorter sequences can pay for a longer sequence in the same batch.
Rounding can change generated tokens. Use `--disable_graph_warmup=true` to
keep lazy capture for ordinary decode.

### Multimodal Encoder Graph
  - `enable_graph` captures decode steps, so the vision encoder still dispatches one operator at a
    time from the Host. With `enable_graph_mm_encoder`, Python Qwen3-VL captures a separate encoder
    graph per **encode shape** -- the grid (`t`/`h`/`w`, in order) of every image in one encode
    call. The encode shape fixes every tensor shape and every Host scalar inside the encoder (patch count, frame
    boundaries, rotary tables, interpolation weights), so replay only writes the new pixels and the
    Host attention lengths captured inside the graph stay correct without task updates. A shape is
    captured on its first occurrence and replayed afterwards, and replay reproduces the eager output
    bit for bit. `mm_encoder_graph_capture_shapes` bounds how many shapes are captured; the rest
    stay eager. Both flags apply to the serving command line, and the encoder stays eager in
    offline inference.
### Multi-Shape Reusable Memory Pool
  - To avoid waste from separate memory buffers (input, output, and intermediate tensors) per shape, we use an expandable memory pool. Multiple shapes share the pool base address, with different shapes using different offsets from that base.

## Usage

These capabilities are implemented inside the xLLM engine and are generally controlled through gflags.

The minimal configuration only needs `enable_graph` to turn on Graph Mode for the decode phase:

```shell
--enable_graph=true
```

Common companion flags include:

- `enable_graph`: enables the base Graph Mode capability for the decode phase
- `enable_prefill_piecewise_graph`: enables Piecewise Graph for the prefill phase
- `enable_graph_mode_decode_no_padding`: builds decode graphs with the actual `num_tokens` instead of the padded shape
- `max_tokens_for_graph_mode`: limits the maximum number of tokens covered by Graph Mode; `0` means no limit
- `enable_graph_double_buffer`: prepares the next decode step's graph instance ahead of its replay; on by default

If you want to enable both decode Graph and prefill Piecewise Graph, use:

```shell
--enable_graph=true \
--enable_prefill_piecewise_graph=true \
--max_tokens_for_graph_mode=2048
```

If you need decode graph capture without padding, add:

```shell
--enable_graph=true \
--enable_graph_mode_decode_no_padding=true
```

For a more complete description of the flags, see [CLI Reference](/en/cli_reference/).

## Performance Impact

- With Graph Mode enabled, decode-phase throughput **improves by about 8%–10%** on models such as Qwen3-0.6B and Qwen3-1.7B.

## Model Support

The following table lists each model’s support on ACLGraph, CudaGraph, and MLUGraph.

| Model | ACLGraph | CudaGraph | MLUGraph |
|------|----------|-----------|----------|
| Qwen3/Qwen3-MoE | ✅ | ✅ | ✅ |
| DeepseekV3.2 | ✅ | | ✅ |
| GLM4.5/4.6/4.7 | ✅ | | |
| Qwen2.5-VL | | | ✅ |
| Qwen3-VL/Qwen3-VL-MoE | ✅ | | |
| GLM4V | ✅ | | |
| GLM4V-MoE | ✅ | | |

:::caution[Adding Graph Mode support for new models]
Ensure that the kernels used in the computation implement dynamic dimension parameterization; otherwise the graph may break and kernels may need to be re-implemented.

:::
## Related Documentation

- For more detailed Graph Mode design and implementation notes, including ACL Graph / CUDA Graph fundamentals, dynamic dimension parameterization, Piecewise Graph, and multi-shape memory reuse, see: [Graph Execution and Memory Reuse](/en/design/graph_mode_design/)


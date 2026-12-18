---
title: "Flux"
description: "Python and libtorch graphs for FLUX.1-dev"
---

This page covers deploying FLUX.1-dev with xLLM on Ascend NPU and generating
images through `/v1/image/generation`. Single-card BF16 text-to-image is
verified; the Python graph and the libtorch graph share the same endpoint.

## Environment

Prepare the development environment with the xLLM
[Ascend NPU guide](/en/hardware/ascend_npu/), then build and install from the
repository root:

```bash
git submodule update --init --recursive
python setup.py install --device npu
```

The Python graph also needs Diffusers 0.43.0 and Transformers, both included in
the NPU Docker image.

## Weights

Use the Diffusers layout of `black-forest-labs/FLUX.1-dev`. Keep
`model_index.json` together with the `transformer`, `text_encoder`,
`tokenizer`, `text_encoder_2`, `tokenizer_2`, `vae` and `scheduler`
directories.

The `_class_name` in `model_index.json` is `FluxPipeline`, which xLLM does not
use to identify the model; it falls back to `--model_id`, which defaults to the
last component of the `--model` path. Name the weight directory `flux`, or pass
`--model_id=flux`.

The checkpoint ships the CLIP tokenizer as `vocab.json` and `merges.txt`, while
the xLLM fast tokenizer reads `tokenizer.json`. Generate it once:

```bash
python tools/build_fast_tokenizer_json.py --tokenizer-dir "$MODEL_PATH/tokenizer"
```

## Launch

Single card, Python graph:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export MODEL_PATH=/path/to/flux

xllm serve \
  --backend=dit --model="$MODEL_PATH" --model_id=flux \
  --model_impl=python --tp_size=1 --sp_size=1 --cfg_size=1 --vae_size=1 \
  --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false \
  --dit_sparse_attention_enabled=false \
  --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

Set `--model_impl=libtorch` for the libtorch graph, keeping the other flags.

## Requests

`POST /v1/image/generation`:

```bash
curl http://127.0.0.1:8000/v1/image/generation \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "flux",
    "input": {"prompt": "a glass of iced coffee on a wooden table"},
    "parameters": {
      "size": "1024*1024",
      "num_inference_steps": 28,
      "guidance_scale": 3.5,
      "num_images_per_prompt": 1,
      "seed": 42
    }
  }'
```

Width and height must be positive multiples of 16. FLUX.1-dev works with
`num_inference_steps=28` and `guidance_scale=3.5`; it uses no negative prompt
and no CFG. Output follows the existing Base64 and binary response protocol.

## FLUX.1-Fill and FLUX.1-Canny

Only the Python graph serves these two. The libtorch path builds `x_embedder`
with the default 64 input channels, while their `transformer/config.json`
declares 384 and 128, so the weight load fails its shape check.

The launch arguments are the ones above with a different `--model` and
`--model_id`; name the weight directory `fluxfill` or `flux_control`.

FLUX.1-Fill takes one `image` and one `mask_image`, both with `modality` set to
`image`. The white part of the mask is repainted:

```bash
curl http://127.0.0.1:8000/v1/image/generation \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "fluxfill",
    "input": {
      "prompt": "a red ceramic mug",
      "media_sources": [
        {"name": "image", "modality": "image", "type": "base64", "base64": "'"$IMAGE_B64"'"},
        {"name": "mask_image", "modality": "image", "type": "base64", "base64": "'"$MASK_B64"'"}
      ]
    },
    "parameters": {"size": "1024*1024", "num_inference_steps": 28, "seed": 42}
  }'
```

FLUX.1-Canny takes one edge map, named `image`, and the output follows it. Take
`guidance_scale` for both models from their own model cards; it differs from
FLUX.1-dev.

## Cache-DiT

All three pipelines take Cache-DiT. A source install needs the optional
dependency `cache-dit==1.5.1`; the NPU Docker image already carries it, and
`python setup.py install` installs no dependencies. Cache-DiT is off by default.

Turn it on with `--enable_cache_dit=true`. `--cache_dit_config=/path/to/cache.json`
sets the server defaults, for example:

```json
{
  "Fn_compute_blocks": 8,
  "Bn_compute_blocks": 0,
  "max_warmup_steps": 8,
  "residual_diff_threshold": 0.12,
  "max_continuous_cached_steps": 2,
  "enable_taylorseer": false,
  "taylorseer_order": 1
}
```

A request overrides either field through `parameters.enable_cache_dit` and
`parameters.cache_dit_params`; an explicit `false` and an explicit zero are both
kept. `Fn_compute_blocks` is at least 1, and Fn plus Bn cannot exceed 57, the 19
double stream blocks plus the 38 single stream ones. `max_continuous_cached_steps=0`
forces every step to compute, `-1` leaves the run of cache hits unbounded.

The adapter takes the layout cache-dit 1.5.1 registers for
`FluxTransformer2DModel`: both streams cached as one list under Pattern_1, and
`FluxPatchFunctor` giving the single stream the double stream's forward pattern.
Each request resets the history. The `Cache-DiT end` log line carries the cached
steps and the per-block call counts.

The cache approximates the denoiser, so the residual threshold and the
TaylorSeer parameters have to be chosen against generated quality on
representative prompts. To check the wiring alone, turn the cache on with
`max_continuous_cached_steps=0` and compare against a cache-off run at the same
seed.

## Limits

The Python graph runs on one card with TP, SP, CFG and DP all set to 1, needs
dense eager execution, and needs floating point transformer weights.
`dit_online_quantization` serves other Python pipelines and has no effect on any
of the three. The `strength` field is not wired to the request parameters, so
FLUX.1-Fill always repaints over the full schedule.

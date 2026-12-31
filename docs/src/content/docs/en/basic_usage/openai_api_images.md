---
title: "Image generation and editing"
---

Use an xLLM-Omni image server. The examples assume FLUX.1-dev on port 8000 for generation and FLUX.1 Fill on port 8001 for editing. Keep using `/v1/image/generation` for native requests.

| Method and path | Result |
| --- | --- |
| `POST /v1/images/generations` | Generate images from a JSON request and wait for the result. |
| `POST /v1/images/edits` | Wait for an edit from a multipart form. |
| `POST /v1/images` | Submit a JSON generation request and return a job ID. |
| `GET /v1/images/{id}` | Query status, progress and output URLs or the error. |
| `GET /v1/images/{id}/content?index=0` | Download one PNG. The index starts at zero and defaults to zero. |
| `DELETE /v1/images/{id}` | Request cancellation and remove the job or delete a stored result. |

## Generate and download images

```bash
base=http://localhost:8000
body='{"prompt":"A tram in the rain","size":"1024x1024","seed":42,"n":2,"num_inference_steps":28,"guidance_scale":3.5,"true_cfg_scale":1}'
curl -fsS "$base/v1/images/generations" -H 'Content-Type: application/json' -d "$body" > result.json

id=$(curl -fsS "$base/v1/images" -H 'Content-Type: application/json' -d "$body" | jq -er .id)
job="$base/v1/images/$id"
while state=$(curl -fsS "$job"); do
  case $(echo "$state" | jq -r .status) in
    completed) curl -fsS "$job/content?index=1" -o second.png && curl -fsS -X DELETE "$job"; break ;;
    failed) echo "$state" | jq .error; break ;;
    queued|in_progress) sleep 1 ;;
    *) break ;;
  esac
done
```

| Field | Default and constraints |
| --- | --- |
| `model`, `prompt`, `negative_prompt` | Model defaults to the served ID. A prompt is required. Negative prompts are optional on supporting models. |
| `n`, `seed` | 1–10 outputs, default 1. Each occupies a request slot. Seeds start at 42 by default and increase by one per image. All seeds must fit in a nonnegative int64. |
| `size` | Model default. Use `WIDTHxHEIGHT` with each side in 1–4096 and follow the model's alignment requirements. |
| `num_inference_steps` | Model default, range 1–1000. |
| `guidance_scale`, `true_cfg_scale` | Model defaults. FLUX.1-dev requires `true_cfg_scale=1`. Qwen Image Edit supports true CFG. |
| `response_format` | Synchronous calls return `data[].b64_json` by default. Set `url` for `data[].url`. Async calls only support URLs. Resolve paths against the server origin. |

## Edit an image

Upload client files with `@`. A text field can carry an HTTP(S) URL instead. To enable downloads, start the server with trusted origins, for example `--mm_allowed_media_origins='{"https://images.example.org":{}}'`. The default is empty. Redirects and server file paths are rejected.

```bash
curl -fsS http://localhost:8001/v1/images/edits \
  -F 'prompt=Replace the sky with stars' -F image=@scene.png -F mask=@mask.png \
  -F response_format=url

curl -fsS http://localhost:8001/v1/images/edits \
  -F 'prompt=Replace the sky with stars' -F url=https://images.example.org/scene.png \
  -F mask=https://images.example.org/mask.png -F response_format=url
```

FLUX.1 Fill needs one image and a mask. Omit the mask for Canny and Qwen Image Edit. Repeat `image` for models that accept multiple references. JSON requests are limited to 1 MiB. The multipart body and the combined image bytes each have a 32 MiB limit. Supply up to eight PNG, JPEG or WebP parts with at most 16,777,216 pixels in total. Use PNGs with at most 8 bits per channel, including masks.

## Job lifetime

Route lookups and downloads to the same process. It holds up to 128 jobs and 512 MiB of PNG data in memory. Finished jobs expire after 600 seconds. A restart clears the store. Synchronous Base64 results are not retained. A busy server can return 429. Content requests return 409 before completion or after failure, and 404 after deletion or expiry. Cancellation can take until the next pipeline checkpoint.

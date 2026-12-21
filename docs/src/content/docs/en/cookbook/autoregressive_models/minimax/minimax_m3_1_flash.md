---
title: "MiniMax-M3.1-Flash"
description: "Serve MiniMax-M3.1-Flash W8A8 on Ascend A3 with the xLLM PyTorch executor for text, image and video requests."
---

This guide uses 16 Ascend A3 NPUs on one host with TP4 × DP4, EP16 and CP1.
The service uses eager prefill, ACLGraph decode and a BF16 KV cache with a 4 GiB limit per rank.

## Prepare the environment and weights

1. Follow the [Ascend NPU setup guide](/en/hardware/ascend_npu/) to install xLLM in an A3 ARM64 container. Expose all 16 devices, load CANN and ATB, and install the Ascend build of TileLang.
2. Mount the complete [Eco-Tech/Minimax-M3.1-Flash-w8a8](https://modelscope.cn/models/Eco-Tech/Minimax-M3.1-Flash-w8a8) checkpoint. Keep the tokenizer, chat template, preprocessing and quantization files with the weight shards. DSpark also needs `dspark/` and `optional/quarot.safetensors`.

## Text generation

Run the following command outside the source tree. Adjust `MODEL_PATH` to the mounted checkpoint.
Reserve ports 28200–28215 and 28299. If the hostname does not resolve to a local IP reachable by all ranks, set `MASTER_IP` manually.

```bash
export MODEL_PATH=/models/Minimax-M3.1-Flash-w8a8
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export TL_PLATFORM=A3 ASCEND_COMPUTE_UNIT=ascend910_93 HCCL_DETERMINISTIC=strict
MASTER_IP=$(python -c 'import socket; print(socket.gethostbyname(socket.gethostname()))')

xllm serve "$MODEL_PATH" \
  --model_id=minimax-m3.1-flash --backend=llm --model_impl=python \
  --host=127.0.0.1 --port=28200 --master_node_addr="$MASTER_IP:28299" \
  --nnodes=16 --communication_backend=hccl --dp_size=4 --cp_size=1 --ep_size=16 \
  --enable_graph=true --enable_mega_moe=false --num_speculative_tokens=0 \
  --enable_chunked_prefill=true --max_tokens_per_chunk_for_prefill=2048 \
  --enable_prefix_cache=false --enable_mix_batch=false --enable_schedule_overlap=false \
  --block_size=128 --kv_cache_dtype=auto --indexer_cache_dtype=auto \
  --max_cache_size=4294967296 --max_memory_utilization=0.96 \
  --max_tokens_per_batch=2048 --max_seqs_per_batch=16
```

From another terminal, send a request to rank 0. Check that the final answer is `43`.

```bash
curl -fsS http://127.0.0.1:28200/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "minimax-m3.1-flash",
    "messages": [{"role": "user", "content": "What is 17 + 26? Reply only with the integer result."}],
    "temperature": 0,
    "stream": false,
    "max_tokens": 256,
    "chat_template_kwargs": {"thinking_mode": "disabled", "enable_thinking": false}
  }'
```

### Optional DSpark decoding

For text generation, replace `--num_speculative_tokens=0` in the launch command with the following flags.
The BF16 draft proposes seven tokens per round using xLLM's fixed-length DSpark runtime.

```bash
--speculative_algorithm=DSpark --draft_model="$MODEL_PATH/dspark" --num_speculative_tokens=7
```

## VLM

For image and video requests, restart the service with `--backend=vlm` in place of `--backend=llm`.
Keep `--num_speculative_tokens=0` and the other settings from the text generation command.
MiniMax-M3.1-Flash uses the MiniMax-M3 vision encoder and projector with the Flash checkpoint.

Send a local PNG image as an `image_url` content item. Replace `image.png` with your file.

```bash
python - <<'PY' | curl -fsS http://127.0.0.1:28200/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @-
import base64
import json
from pathlib import Path

image = base64.b64encode(Path("image.png").read_bytes()).decode("ascii")
print(json.dumps({
    "model": "minimax-m3.1-flash",
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
        {"type": "text", "text": "Describe the image in one sentence."}
    ]}],
    "temperature": 0,
    "stream": False,
    "max_tokens": 256,
    "chat_template_kwargs": {"thinking_mode": "disabled", "enable_thinking": False}
}))
PY
```

For a video, use a `video_url` item with the URL in `video_url.url` and a question about the clip.

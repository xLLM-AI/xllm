---
title: "MiniMax-M3"
description: "Serve MiniMax-M3 W8A8 for text generation on Ascend A3 with the xLLM PyTorch executor."
---

Serve MiniMax-M3 for text generation on a single host with eight Ascend A3 NPUs.
The PyTorch executor uses eager prefill and ACLGraph decode. The last section
lists the changes for a 16-NPU host.

## Prepare the environment and weights

1. Follow the [Ascend NPU setup guide](/en/hardware/ascend_npu/) to start an A3 ARM64 development container. Expose all required devices and mount the weights directory. Check that the CANN and ATB environments are loaded and the Ascend build of TileLang is installed.
2. Download the full [Eco-Tech/MiniMax-M3-w8a8-0626](https://modelscope.cn/models/Eco-Tech/MiniMax-M3-w8a8-0626) checkpoint, including the configuration, tokenizer, chat template, quantization metadata and all weight shards. Earlier versions used a different QKV quantization scheme.
3. Run the following commands from an xLLM checkout that includes MiniMax-M3 support. The tested environment used Python 3.12, PyTorch 2.10.0, `torch_npu` 2.10.0.post7 and CANN 9.3.0.P256.

```bash
git submodule update --init --recursive
python -m pip show tilelang
python setup.py install --device npu
```

## Launch on eight NPUs

Run these commands outside the source tree. Set `MODEL_PATH` to the checkpoint directory inside the container. If the hostname does not resolve to a local IP reachable by all ranks, set `MASTER_IP` manually. Keep ports 28200–28207 and 28299 free.

```bash
export MODEL_PATH=/models/MiniMax-M3-w8a8-0626
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TL_PLATFORM=A3
export ASCEND_COMPUTE_UNIT=ascend910_93
export HCCL_DETERMINISTIC=strict
MASTER_IP=$(python -c 'import socket; print(socket.gethostbyname(socket.gethostname()))')

xllm serve "$MODEL_PATH" \
  --model_id=minimax-m3 --language_model_only --model_impl=python \
  --host=127.0.0.1 --port=28200 --master_node_addr="$MASTER_IP:28299" \
  --nnodes=8 --communication_backend=hccl --dp_size=2 --cp_size=1 --ep_size=8 \
  --enable_graph=true --enable_chunked_prefill=true \
  --max_tokens_per_chunk_for_prefill=512 --enable_prefix_cache=true \
  --enable_mix_batch=false --enable_schedule_overlap=false \
  --block_size=128 --kv_cache_dtype=auto --indexer_cache_dtype=auto \
  --max_cache_size=1073741824 --max_memory_utilization=0.97 \
  --max_tokens_per_batch=512 --max_seqs_per_batch=8
```

The [launcher](/en/getting_started/launch_xllm/) starts one process per device according to `--nnodes` and assigns each a rank and port. This configuration uses TP4 × DP2, EP8 and CP1 with a 1 GiB cache limit per rank and prefill chunks of up to 512 tokens. Append `--dry-run` to preview the command for each rank.

## Verify the service

In a second terminal inside the container, list the served models. Once `minimax-m3` appears, send a request to rank 0. The request's `model` must match `--model_id`.

```bash
curl -fsS http://127.0.0.1:28200/v1/models

curl -fsS http://127.0.0.1:28200/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "minimax-m3",
    "messages": [
      {"role": "user", "content": "What is 17 + 26? Reply only with the integer result."}
    ],
    "temperature": 0,
    "stream": false,
    "max_tokens": 256,
    "chat_template_kwargs": {"thinking_mode": "disabled", "enable_thinking": false}
  }'
```

The test returned `"43"` in `choices[0].message.content`. Look for
`npu.tilelang.minimax_m3_sparse_attention` in `log/node_*.log` to confirm
TileLang kernel selection. After decoding, `Python serving ACL graph replay`
confirms that the service replayed the graph.

If prefill reports a missing tiling function for `DequantSwigluQuant`, check for
`xllm_kernel/ascendc_opp/xllm_kernel/op_impl/ai_core/tbe/op_tiling/liboptiling.so` alongside the installed `xllm/` directory.
Copying the executable alone omits the operator package. Reinstall from the same
source revision and restart the service.

## Launch on 16 NPUs

The earlier 16-NPU run used the following changes to the eight-NPU command.
Both configurations keep TP4 and CP1. The 16-NPU setup uses DP4 and EP16 and
requires ports 28200–28215 and 28299.

| Setting | 8 NPUs | 16 NPUs |
| --- | --- | --- |
| `ASCEND_RT_VISIBLE_DEVICES` | `0,1,2,3,4,5,6,7` | `0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15` |
| `--nnodes` | 8 | 16 |
| `--dp_size` | 2 | 4 |
| `--ep_size` | 8 | 16 |
| `--max_cache_size` | 1073741824 | 4294967296 |
| `--max_memory_utilization` | 0.97 | 0.96 |
| `--max_tokens_per_chunk_for_prefill` | 512 | 2048 |
| `--max_tokens_per_batch` | 512 | 2048 |
| `--max_seqs_per_batch` | 8 | 16 |

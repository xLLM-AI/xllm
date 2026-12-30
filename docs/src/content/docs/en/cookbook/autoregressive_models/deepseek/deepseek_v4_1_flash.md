---
title: "DeepSeek-V4.1-Flash-1017"
description: "Serve W4A8 or W8A8 on a single Ascend A3 node with fixed-step DSpark and Python ACL Graph."
---

This recipe runs DeepSeek-V4.1-Flash-1017 on one Ascend A3 host with 16 visible NPU devices (64 GB each). It uses DP4, TP4 and EP16, with asynchronous scheduling and five draft tokens per DSpark step.

## 1. Prepare the Ascend environment

Follow the [Ascend NPU setup guide](/en/hardware/ascend_npu/) to start an A3 ARM64 development container with CANN 9, all 16 devices and the checkpoint directory mounted. Run `npu-smi info` inside the container to check device visibility. This deployment supports a single host. With Engram host offload enabled, all DP ranks sharing INT8 tables must use the same `/dev/shm` mount, including ranks in separate containers. The reference deployment provided a 256 GiB shared-memory mount. Check the available space with `df -h /dev/shm`.

Install an NPU wheel that includes V4.1-Flash-1017 support. For a source installation, run the following commands from the root of a checkout that includes the model.

```bash
git submodule update --init --recursive
python setup.py install --device npu
```

Use the TileLang-Ascend and Triton-Ascend versions supplied by the A3 image for the installed CANN release. During model initialization xLLM prepares the TileLang kernels for eager execution and ACL Graph replay.

## 2. Prepare the checkpoint

Download the complete checkpoint, including its tokenizer and embedded DSpark parameters. The target and draft both load from the same directory. [W4A8 weights](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8) · [W8A8 weights](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8)

At model initialization, xLLM reads the checkpoint’s `tokenizer.json`, checks the compressed vocabulary size against the model configuration, and builds the Engram hash state in memory.

```bash
export MODEL_DIR="/path/to/DeepSeek-V4.1-Flash-1017-w8a8"
```

## 3. Start the service

Run the following in the same shell. The launcher starts 16 local ranks and assigns ports 8000–8015. DP4 gives each group four tensor-parallel ranks. EP spans all 16 ranks.

On A3 with CANN 9.3, `--enable_mega_moe=true` selects CANN MegaMoE for the target. The kernel can compute the routed and shared experts together, including the W4A8 checkpoint's INT4 routed weights and INT8 shared weights. For W8A8, set `--enable_fused_mc2=1` to use DispatchFFNCombine in the embedded draft. With `--enable_mega_moe=false`, this flag also selects DispatchFFNCombine for the W8A8 target.

```bash
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve "$MODEL_DIR" \
  --model_id=deepseek-v41-flash \
  --host=127.0.0.1 --port=8000 --nnodes=16 \
  --master_node_addr=127.0.0.1:19888 \
  --worker_memory_master_node_addr=127.0.0.1:19889 \
  --log-dir=./logs/deepseek-v41-flash \
  --dp_size=4 --ep_size=16 --cp_size=1 \
  --model_impl=python --npu_kernel_backend=TORCH --communication_backend=hccl \
  --enable_graph=true --enable_schedule_overlap=true \
  --speculative_algorithm=dspark --draft_model="$MODEL_DIR" --num_speculative_tokens=5 \
  --enable_mega_moe=true --enable_fused_mc2=0 --enable_engram_host_offload=true \
  --kv_cache_dtype=auto --indexer_cache_dtype=int8 --block_size=128 \
  --max_memory_utilization=0.90 --max_cache_size=2147483648 \
  --max_tokens_per_batch=8192 --max_tokens_per_chunk_for_prefill=4096 \
  --max_seqs_per_batch=64 --max_concurrent_requests=32 \
  --enable_chunked_prefill=true --enable_mix_batch=false --enable_prefill_piecewise_graph=false \
  --enable_prefix_cache=true --enable_swa_bounded_replay=true
```

The service reads the context length limit from the checkpoint configuration. The example caps the KV cache at 2 GiB. The request lengths and concurrency that fit in this budget depend on how much of the prefix is shared. If the host has several network interfaces, set `HCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` to the interface used for communication before launching.

### Image inputs

When the checkpoint includes a vision configuration, each target rank loads one copy of the vision encoder and projector. Pass `--language_model_only` to skip these weights. The encoder supports images only. Set `--limit_image_per_prompt` to cover all the images in the conversation, including tool results.

With OpenAI Chat, return an `image_url` block in the tool message’s `content` array and keep the matching `tool_call_id`. With Anthropic Messages, place the image in `tool_result.content` and keep the corresponding `tool_use_id`.

## 4. Verify the service

From another shell in the container, check the rank-0 endpoint and send a chat request. The model list should include `deepseek-v41-flash`, and the chat response should contain a `choices` array. Each rank writes its startup log to `./logs/deepseek-v41-flash/node_<rank>.log`.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "deepseek-v41-flash",
    "messages": [{"role": "user", "content": "What is 12 times 8?"}],
    "temperature": 0,
    "max_tokens": 128
  }'
```

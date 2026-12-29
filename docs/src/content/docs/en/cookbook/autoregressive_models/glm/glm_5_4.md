---
# Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0.
title: "GLM-5.4"
description: "Serve GLM-5.4 MXFP8 on two hosts with eight Ascend A5 NPUs each, enable MTP speculative decoding, and send a chat request."
---

This recipe serves [GLM-5.4](https://modelscope.cn/models/ZhipuAI/GLM-5.4) MXFP8 on two hosts with eight Ascend A5 NPUs each.
It uses HCCL with DP 1, CP 2, and EP 16. The MTP draft model proposes three tokens per decoding step.

## 1. Prepare both hosts

On each host, initialize the CANN environment for A5 and [install xLLM](/en/hardware/ascend_npu/#install-xllm).
Run `npu-smi info` to confirm that all eight NPUs are visible and `xllm serve --help` to check the launcher.

Both hosts need access to the GLM-5.4 MXFP8 checkpoint and its matching MTP draft checkpoint.
Set the local paths on each host and use host 0's actual IPv4 address for `MASTER_IP` on both hosts.
The hosts must be able to reach each other over the selected network interfaces.
Reserve ports 18631–18638 on each host and allow connections to port 28631 on host 0 for cluster setup.

```bash
export MODEL_PATH=/models/GLM-5.4-MXFP8
export DRAFT_PATH=/models/GLM-5.4-MTP
MASTER_IP=192.0.2.1
```

## 2. Set the local address and machine rank

Run only the block for the current host. Replace `eth0` with the local network interface name.
On host 1, also replace `192.0.2.2` with the IPv4 address of that interface.

**Host 0 (master)**

```bash
MACHINE_RANK=0
LOCAL_IP="$MASTER_IP"
INTERFACE=eth0
```

**Host 1**

```bash
MACHINE_RANK=1
LOCAL_IP=192.0.2.2
INTERFACE=eth0
```

## 3. Start the service on both hosts

Run the following command once in the same terminal on each host. The value of `--nnodes=16` counts NPUs across both hosts.
`xllm serve` starts one process per NPU, assigning global ranks 0–7 to host 0 and 8–15 to host 1.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_IF_IP="$LOCAL_IP"
export HCCL_SOCKET_IFNAME="$INTERFACE"
export HCCL_SOCKET_FAMILY=AF_INET
export HCCL_BUFFSIZE=512
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export GLOO_SOCKET_IFNAME="$INTERFACE"

xllm serve "$MODEL_PATH" \
  --model_id=glm-5.4 --language_model_only --model_impl=python --npu_kernel_backend=TORCH \
  --host="$LOCAL_IP" --port=18631 --master_node_addr="${MASTER_IP}:28631" \
  --nnodes=16 --machine-rank="$MACHINE_RANK" --log-dir="log/glm54-${MACHINE_RANK}" \
  --communication_backend=hccl --dp_size=1 --cp_size=2 --ep_size=16 \
  --kv_split_size=1 --enable_fused_mc2=0 \
  --max_memory_utilization=0.82 --max_cache_size=2147483648 --block_size=128 \
  --max_tokens_per_batch=32768 --max_seqs_per_batch=8 \
  --enable_chunked_prefill=true --max_tokens_per_chunk_for_prefill=4096 \
  --enable_prefix_cache=false --enable_disagg_pd=false --enable_mix_batch=false \
  --enable_schedule_overlap=true --enable_graph=true --disable_graph_warmup=true \
  --acl_graph_decode_batch_size_limit=8 \
  --draft_model="$DRAFT_PATH" --speculative_algorithm=MTP --num_speculative_tokens=3 \
  --reasoning_parser=glm5 --tool_call_parser=glm5
```

## 4. Verify the service

Open another terminal and set `MASTER_IP` to host 0's address. Only rank 0 serves the HTTP API.

```bash
MASTER_IP=192.0.2.1
curl -i "http://${MASTER_IP}:18631/health"
```

Once `/health` returns HTTP 200 and `{"status":"healthy"}`, send the request below and check that the answer in `choices[0].message.content` is `43`.
If HTTP 503 persists, check the `reason` field in the response and the per-rank logs on both hosts, starting with `log/glm54-0/node_0.log` on host 0 and `log/glm54-1/node_8.log` on host 1.

```bash
curl -fsS "http://${MASTER_IP}:18631/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm-5.4",
    "messages": [{"role": "user", "content": "What is 17 + 26? Reply with just the number."}],
    "temperature": 0,
    "stream": false,
    "max_tokens": 256
  }'
```

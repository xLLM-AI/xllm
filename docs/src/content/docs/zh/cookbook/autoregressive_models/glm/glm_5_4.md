---
# Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0.
title: "GLM-5.4"
description: "在两台各有 8 张昇腾 A5 卡的主机上部署 GLM-5.4 MXFP8，启用 MTP 投机解码并发送对话请求。"
---

本指南使用两台主机部署 [GLM-5.4](https://modelscope.cn/models/ZhipuAI/GLM-5.4) MXFP8，每台配备 8 张昇腾 A5 卡。
服务使用 HCCL 通信，配置为 DP 1、CP 2、EP 16。MTP 草稿模型每轮提出 3 个候选 token。

## 1. 准备两台主机

在两台主机上初始化适用于 A5 的 CANN 环境并[安装 xLLM](/zh/hardware/ascend_npu/#安装-xllm)。
用 `npu-smi info` 确认每台主机都能看到 8 张卡，运行 `xllm serve --help` 检查启动命令是否可用。

两台主机都需要访问 GLM-5.4 MXFP8 主模型和配套的 MTP 草稿模型。分别填写本机的权重目录，
并将两端的 `MASTER_IP` 都设为主机 0 的实际 IPv4 地址。两台主机需要通过所选网卡互通。
每台主机预留端口 18631–18638，主机 0 还需开放端口 28631 供两机建立连接。

```bash
export MODEL_PATH=/models/GLM-5.4-MXFP8
export DRAFT_PATH=/models/GLM-5.4-MTP
MASTER_IP=192.0.2.1
```

## 2. 设置本机地址和编号

在各自的终端中只执行对应主机的代码块。将 `eth0` 替换为本机通信网卡名，主机 1 还需将 `192.0.2.2` 替换为该网卡的 IPv4 地址。

**主机 0（主节点）**

```bash
MACHINE_RANK=0
LOCAL_IP="$MASTER_IP"
INTERFACE=eth0
```

**主机 1**

```bash
MACHINE_RANK=1
LOCAL_IP=192.0.2.2
INTERFACE=eth0
```

## 3. 在两台主机上启动服务

在两台主机的原终端中各执行一次以下命令。`--nnodes=16` 表示两台主机的 NPU 总数。
`xllm serve` 为每张卡启动一个进程，主机 0 对应全局 rank 0–7，主机 1 对应 rank 8–15。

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

## 4. 验证服务

另开一个终端，将 `MASTER_IP` 改为主机 0 的地址。只有 rank 0 提供 HTTP API。

```bash
MASTER_IP=192.0.2.1
curl -i "http://${MASTER_IP}:18631/health"
```

当 `/health` 返回 HTTP 200 和 `{"status":"healthy"}` 时，发送以下请求，检查 `choices[0].message.content` 中的答案是否为 `43`。
如果持续返回 HTTP 503，查看响应中的 `reason` 和两台主机上的进程日志，例如主机 0 的 `log/glm54-0/node_0.log` 和主机 1 的 `log/glm54-1/node_8.log`。

```bash
curl -fsS "http://${MASTER_IP}:18631/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm-5.4",
    "messages": [{"role": "user", "content": "17 加 26 等于多少？只回答数字。"}],
    "temperature": 0,
    "stream": false,
    "max_tokens": 256
  }'
```

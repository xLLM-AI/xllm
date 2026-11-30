---
title: "PD分离"
sidebar:
  order: 30
---
## 背景
LLM在线推理服务通常需要满足TTFT和TPOT两项性能指标，而传统的Contiguous Batching调度策略将Prefill和Decode请求混合在一起调度，导致P和D会互相抢占计算资源，影响性能指标无法最大程度的利用计算资源。为解决上述矛盾，将Prefill和Decode两阶段拆分到独立的计算资源并行执行，从而同时降低TTFT和TPOT并提升吞吐量。
## 功能介绍
xLLM PD分离功能主要通过以下三个模块实现：

- **etcd**: 存储实例信息等元数据
- **xLLM Service**: 调度请求和管理所有计算实例
- **xLLM**: 请求计算实例

整体架构图如下：
![xLLM PD分离架构图](../../assets/pd_architecture.jpg)
## 在八张 Ascend 910B 上部署 Qwen3.8-27B

本例在一台机器上分别给 Prefill 和 Decode 分配四张卡，每个实例使用 TP4。两组加载相同的 Qwen3.8-27B 权重，使用 Python 模型实现、eager 执行和 PUSH KV 传输。示例选择 VLM 后端，以便在同一条请求中发送图片和文字。

### 启动 etcd 和网关

按[快速开始](/zh/getting_started/quick_start/)编译 Ascend 引擎，并将宿主机的 `/etc/hccn.conf` 映射到引擎容器，供设备通信使用。按 [service 编译与运行](/zh/xllm_service/getting_started/)编译网关，先启动 etcd，再启动网关，将网关的 `tokenizer_path` 指向 Qwen3.8-27B 权重目录。保持这两个进程运行。

本例的 etcd 地址为 `127.0.0.1:2379`，namespace 为 `demo`，网关 HTTP 和 RPC 端口分别为 `8888`、`8889`。所有进程共享同一主机网络。多机部署时请使用彼此可达的地址。网关使用主机名解析出的非回环 IPv4 地址和 RPC 端口注册，Decode 需要能访问这个地址。

### 启动 Prefill 和 Decode

在已配置 Ascend 运行环境的终端中，从 xLLM 仓库根目录用 Bash 执行以下命令。将 `MODEL_PATH` 改为网关使用的权重目录。每组分别启动 rank 0–3，共享组内的可见设备和 master 地址。每个 rank 使用独立的引擎 API、KV 传输及 P/D RPC 端口，两组的 HCCL 端口段也分开配置。

```bash
export XLLM_ROOT="$PWD"
export MODEL_PATH=/path/to/Qwen3.8-27B
export PYTHONPATH="$XLLM_ROOT/xllm-kernel/python:$XLLM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
XLLM_BIN="$XLLM_ROOT/build/xllm/core/server/xllm"
LOG_DIR=$(mktemp -d)
common=(
  "--model=$MODEL_PATH" --model_id=Qwen3.8-27B
  --backend=vlm --model_impl=python "--python_model_path=$XLLM_ROOT"
  --python_graph_backend=off --enable_graph=false --num_speculative_tokens=0
  --nnodes=4 --dp_size=1 --ep_size=1 --communication_backend=hccl
  --enable_service_routing=true --enable_disagg_pd=true
  --xservice_rpc_protocol=baidu_std --kv_cache_transfer_mode=PUSH
  --etcd_addr=127.0.0.1:2379 --etcd_namespace=demo
  --reasoning_parser=qwen35 --enable_prefix_cache=true --enable_chunked_prefill=true
  --enable_schedule_overlap=false --enable_shm=true
  --block_size=128 --max_memory_utilization=0.8 --max_tokens_per_batch=4096
  --max_tokens_per_chunk_for_prefill=1536 --max_seqs_per_batch=256
  --max_linear_state_cache_slots=4 --host_blocks_factor=0 --enable_fia_decode=true
)

pids=()
for role in PREFILL DECODE; do
  if [[ $role == PREFILL ]]; then
    devices=0,1,2,3; group=0
  else
    devices=4,5,6,7; group=1
  fi
  for rank in 0 1 2 3; do
    slot=$((4 * group + rank))
    ASCEND_RT_VISIBLE_DEVICES="$devices" HCCL_IF_BASE_PORT=$((40000 + 128 * group)) \
      "$XLLM_BIN" "${common[@]}" "--instance_role=$role" "--node_rank=$rank" \
      "--master_node_addr=127.0.0.1:$((19000 + 64 * group))" \
      "--port=$((18000 + slot))" "--transfer_listen_port=$((26000 + slot))" \
      "--disagg_pd_port=$((27000 + slot))" >"$LOG_DIR/$role-$rank.log" 2>&1 &
    pids+=("$!")
  done
done
```

两组均已注册后，执行 `curl -fsS http://127.0.0.1:8888/v1/models`，应能看到 `Qwen3.8-27B`。各 rank 的日志位于 `$LOG_DIR`。测试结束后，在启动它们的同一终端执行 `kill "${pids[@]}"`，停止本例的八个 rank。

### 通过网关发送图文请求

下面的示例使用 Python、Pillow 和 Requests，在内存中生成一张红色 PNG 图片，将图片和问题一起发送，并打印模型回答。Prefill 预处理图片，向 Decode 交接首 token 和位置信息，网关向客户端返回完整回复。

```python
import base64
import io

import requests
from PIL import Image

png = io.BytesIO()
Image.new("RGB", (224, 224), "red").save(png, format="PNG")
url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode("ascii")
response = requests.post(
    "http://127.0.0.1:8888/v1/chat/completions",
    json={
        "model": "Qwen3.8-27B",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "What color is the image? Answer with one word."},
        ]}],
        "temperature": 0,
        "max_tokens": 32,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    },
    timeout=120,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

回答应指出图片是红色。若要流式返回，将 HTTP 请求中的 `stream` 设为 `true`，按 SSE 事件读取直到 `[DONE]`。流式客户端示例和推理开关参见 [OpenAI 兼容 API](/zh/basic_usage/openai_api/)。

开启 chunked prefill 和 prefix cache 时，Prefill 会先匹配已有的前缀缓存块，再计算当前 chunk 的预算。

---
title: "MiniMax-M3.1-Flash"
description: "使用 xLLM PyTorch 执行器在昇腾 A3 上部署 MiniMax-M3.1-Flash W8A8，处理文本、图片和视频请求。"
---

本指南使用单机 16 个昇腾 A3 NPU，配置为 TP4 × DP4、EP16、CP1。
服务使用 Eager 预填充和 ACLGraph 解码，KV 缓存为 BF16，每个 rank 的缓存上限为 4 GiB。

## 准备环境和权重

1. 按[昇腾 NPU 环境配置](/zh/hardware/ascend_npu/)在 A3 ARM64 容器内安装 xLLM。映射全部 16 个设备，加载 CANN 和 ATB，并安装昇腾版 TileLang。
2. 挂载完整的 [Eco-Tech/Minimax-M3.1-Flash-w8a8](https://modelscope.cn/models/Eco-Tech/Minimax-M3.1-Flash-w8a8) 权重目录，保留分词器、对话模板、预处理配置、量化描述和全部权重分片。使用 DSpark 时还需保留 `dspark/` 和 `optional/quarot.safetensors`。

## 文本生成

在源码目录外执行以下命令，将 `MODEL_PATH` 改为容器内的权重目录。
预留端口 28200–28215 和 28299。如果主机名无法解析到所有 rank 均可访问的本机 IP，请手动设置 `MASTER_IP`。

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

在另一终端向 rank 0 发送请求，检查最终答案是否为 `43`。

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

### 可选的 DSpark 投机解码

文本生成时，将启动命令中的 `--num_speculative_tokens=0` 替换为以下参数。
BF16 草稿模型使用 xLLM 的固定长度 DSpark 流程，每轮提出 7 个候选 token。

```bash
--speculative_algorithm=DSpark --draft_model="$MODEL_PATH/dspark" --num_speculative_tokens=7
```

## VLM

处理图片和视频请求时，将文本生成命令中的 `--backend=llm` 改为 `--backend=vlm` 后重新启动服务。
保留 `--num_speculative_tokens=0` 及其余参数。MiniMax-M3.1-Flash 复用 MiniMax-M3 的视觉编码器和投影层实现，加载 Flash 自身的配置和权重。

以下示例将本地 PNG 图片作为 `image_url` 发送，请将 `image.png` 换成实际文件路径。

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

处理视频时，使用 `video_url` 类型，将视频地址填入 `video_url.url`，并将问题改为与视频内容相关的问题。

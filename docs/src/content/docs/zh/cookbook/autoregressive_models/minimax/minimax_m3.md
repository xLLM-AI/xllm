---
title: "MiniMax-M3 和 MiniMax-M3.1-Flash"
description: "使用 xLLM PyTorch 执行器在昇腾 A3 上部署 MiniMax-M3 和 MiniMax-M3.1-Flash W8A8 文本生成服务。"
---

本指南介绍如何在昇腾 A3 上部署单机 8 卡或 16 卡的 MiniMax-M3，以及单机 16 卡的 [MiniMax-M3.1-Flash](#minimax-m31-flash)。
两种模型均使用 Eager 预填充和 ACLGraph 解码。

## 准备环境和权重

1. 按[昇腾 NPU 环境配置](/zh/hardware/ascend_npu/)启动 A3 ARM64 开发容器，映射所需的全部设备和权重目录。确认已加载 CANN 和 ATB 环境，并已安装昇腾版 TileLang。
2. 按模型下载完整权重，保留配置、分词器、对话模板、量化描述和全部权重分片。
   - MiniMax-M3 使用 [Eco-Tech/MiniMax-M3-w8a8-0626](https://modelscope.cn/models/Eco-Tech/MiniMax-M3-w8a8-0626)。早期版本的 QKV 量化配置不同。
   - MiniMax-M3.1-Flash 使用 [Eco-Tech/Minimax-M3.1-Flash-w8a8](https://modelscope.cn/models/Eco-Tech/Minimax-M3.1-Flash-w8a8)。投机解码需要保留原目录中的 `optional/quarot.safetensors` 和 `dspark/`。
3. 使用支持所选模型的 xLLM 版本，在源码根目录执行以下命令。实测环境使用 Python 3.12、PyTorch 2.10.0、`torch_npu` 2.10.0.post7 和 CANN 9.3.0.P256。

```bash
git submodule update --init --recursive
python -m pip show tilelang
python setup.py install --device npu
```

## 启动 8 卡服务

安装完成后，在源码目录外运行以下命令。将 `MODEL_PATH` 改为容器内的权重目录。确认主机名能解析到各进程可访问的本机 IP，否则手动设置 `MASTER_IP`。预留端口 28200–28207 和 28299。

```bash
export MODEL_PATH=/models/MiniMax-M3-w8a8-0626
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TL_PLATFORM=A3
export ASCEND_COMPUTE_UNIT=ascend910_93
export HCCL_DETERMINISTIC=strict
MASTER_IP=$(python -c 'import socket; print(socket.gethostbyname(socket.gethostname()))')

xllm serve "$MODEL_PATH" \
  --model_id=minimax-m3 --backend=llm --model_impl=python \
  --host=127.0.0.1 --port=28200 --master_node_addr="$MASTER_IP:28299" \
  --nnodes=8 --communication_backend=hccl --dp_size=2 --cp_size=1 --ep_size=8 \
  --enable_graph=true --enable_chunked_prefill=true \
  --max_tokens_per_chunk_for_prefill=512 --enable_prefix_cache=true \
  --enable_mix_batch=false --enable_schedule_overlap=false \
  --block_size=128 --kv_cache_dtype=auto --indexer_cache_dtype=auto \
  --max_cache_size=1073741824 --max_memory_utilization=0.97 \
  --max_tokens_per_batch=512 --max_seqs_per_batch=8
```

[启动器](/zh/getting_started/launch_xllm/)按 `--nnodes` 为每张卡启动一个进程，自动分配 rank 和端口。上面的配置使用 TP4 × DP2、EP8、CP1，每个 rank 的缓存上限为 1 GiB，预填充每块最多 512 个 token。可在命令末尾加 `--dry-run` 查看每个进程的启动参数。

## 验证服务

在同一容器的另一个终端查询模型列表。看到 `minimax-m3` 后，向 rank 0 发送请求。请求的 `model` 必须与 `--model_id` 一致。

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

实测 `choices[0].message.content` 为 `"43"`。在 `log/node_*.log` 中查找
`npu.tilelang.minimax_m3_sparse_attention` 确认选用了 TileLang 稀疏注意力。
请求解码后，`Python serving ACL graph replay` 表示服务执行了图回放。

如果预填充时报 `DequantSwigluQuant` 缺少 tiling 函数，检查安装目录下与 `xllm/` 同级的
`xllm_kernel/ascendc_opp/xllm_kernel/op_impl/ai_core/tbe/op_tiling/liboptiling.so` 是否存在。仅复制可执行文件会遗漏算子包。用同一版本的源码完整安装后再重启服务。

## 单机 16 卡

下表列出此前 16 卡实测相对 8 卡命令需要调整的全部参数。两种配置都保持 TP4、CP1。16 卡使用 DP4、EP16，预留端口 28200–28215 和 28299。

| 参数 | 8 卡 | 16 卡 |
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

## MiniMax-M3.1-Flash

安装完成后，在源码目录外执行以下命令。该配置使用 TP4 × DP4、EP16、CP1，主模型为 W8A8，KV 缓存为 BF16，每个 rank 的缓存上限为 4 GiB。预留端口 28200–28215 和 28299。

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

验证服务时，使用上面的对话请求，将模型字段改为 `"model": "minimax-m3.1-flash"`。如果回复带有思考过程，检查其后的最终答案是否为 `43`。

### 可选的 DSpark 投机解码

要使用权重包中的 BF16 草稿模型，将启动命令中的 `--num_speculative_tokens=0` 替换为以下参数。

```bash
--speculative_algorithm=DSpark --draft_model="$MODEL_PATH/dspark" --num_speculative_tokens=7
```

按上述配置，草稿模型每轮提出 7 个候选 token，主模型通过 xLLM 现有的 DSpark 流程进行验证。

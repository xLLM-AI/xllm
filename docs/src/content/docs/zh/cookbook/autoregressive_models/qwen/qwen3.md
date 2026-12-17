---
title: "Qwen3"
description: "Qwen3 稠密模型与 Qwen3-MoE 在昇腾 NPU 上的部署实践"
sidebar:
  order: 2
---

+ 源码地址：https://github.com/xLLM-AI/xllm

+ 国内可用: https://gitcode.com/xLLM-AI/xllm

+ 权重下载: [modelscope-Qwen3-8B](https://www.modelscope.cn/models/Qwen/Qwen3-8B)、[modelscope-Qwen3-30B-A3B](https://www.modelscope.cn/models/Qwen/Qwen3-30B-A3B)

本页覆盖 Qwen3 稠密模型和 Qwen3-MoE，示例硬件为昇腾 A2（910B2）。

## 1.环境与安装

驱动、镜像、容器和 xLLM 安装按 [昇腾 NPU](/zh/hardware/ascend_npu/) 操作。进入容器后加载工具链：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

镜像里已经装了 xLLM wheel 时直接就有 `xllm serve`，否则先按那页从源码安装。参数见 [启动 xllm](/zh/getting_started/launch_xllm/)。

## 2.启动 Qwen3-8B（单卡）

一张卡算一个 node，`--dp_size` 保持默认 1 时 `--nnodes` 就是张量并行度，`ASCEND_RT_VISIBLE_DEVICES` 决定用哪几张卡。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
MODEL_PATH=/path/to/Qwen3-8B

xllm serve "$MODEL_PATH" \
  --model_id=Qwen3-8B \
  --backend=llm \
  --port=8010 \
  --master_node_addr=127.0.0.1:9748 \
  --nnodes=1 \
  --block_size=128 \
  --max_memory_utilization=0.9 \
  --max_tokens_per_batch=4096 \
  --max_seqs_per_batch=256 \
  --enable_chunked_prefill=true \
  --enable_schedule_overlap=true \
  --enable_prefix_cache=true \
  --enable_graph=true \
  --max_tokens_for_graph_mode=2048
```

## 3.启动 Qwen3-30B-A3B（2 卡 TP=2）

MoE 的专家权重按 TP 切分，两卡起即可放下 30B-A3B。多卡时每个 rank 一个端口，`--master_node_addr` 的端口不要和服务端口冲突。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
MODEL_PATH=/path/to/Qwen3-30B-A3B

xllm serve "$MODEL_PATH" \
  --model_id=Qwen3-30B-A3B \
  --backend=llm \
  --port=8010 \
  --master_node_addr=127.0.0.1:9748 \
  --nnodes=2 \
  --block_size=128 \
  --communication_backend=hccl \
  --max_memory_utilization=0.9 \
  --max_tokens_per_batch=4096 \
  --max_seqs_per_batch=256 \
  --enable_chunked_prefill=true \
  --enable_schedule_overlap=true \
  --enable_prefix_cache=true \
  --enable_graph=true \
  --max_tokens_for_graph_mode=2048
```

## 4.Python 模型实现

两个模型都有 Python 侧实现，加 `--model_impl=python` 切换，其余参数不变：

```bash
xllm serve "$MODEL_PATH" \
  --model_impl=python \
  --python_graph_backend=aclgraph \
  --enable_graph=true \
  ...
```

`--model_impl` 留空或填 `native` 用内置的 C++ 实现。Python 实现用嵌入的解释器执行 `xllm/python` 下的模型包，组图走 ACL Graph。

## 5.常用开关

| 参数 | 默认值 | 说明 |
|---|---|---|
| `enable_graph` | `false` | 捕获并重放 decode 图，详见 [Graph Mode](/zh/features/graph_mode/) |
| `max_tokens_for_graph_mode` | `2048` | 图执行覆盖的最大 token 数，`0` 表示不限制 |
| `acl_graph_decode_batch_size_limit` | `16` | decode batch 超过该值回退 eager，调大会增加捕获的图数量和显存 |
| `npu_kernel_backend` | `AUTO` | NPU kernel 后端，`AUTO` 或 `TORCH` |
| `enable_schedule_overlap` | `false` | 调度与执行重叠 |
| `enable_prefix_cache` | `true` | 复用相同前缀的 KV，压测随机数据时建议关掉 |
| `python_graph_backend` | `off` | Python 实现的组图后端，昇腾上开 `enable_graph` 时解析为 `aclgraph` |
| `communication_backend` | `hccl` | NPU 通信后端，另有 `lccl`，开 DP 时用 `hccl` |

上面的命令没动 `acl_graph_decode_batch_size_limit`，所以 decode batch 超过 16 的部分走 eager，按实际会到的批量调大它。完整参数见 [CLI 参数说明](/zh/cli_reference/)。

多卡时 `XLLM_HCCL_TP_AIV=1` 让张量并行组的通信走 HCCL 的 AIV 展开，native 和 Python 两条路径都读这个环境变量，单卡不生效。

## 6.验证

```bash
curl http://127.0.0.1:8010/health
curl http://127.0.0.1:8010/v1/models

curl http://127.0.0.1:8010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3-8B",
    "messages": [{"role": "user", "content": "介绍一下你自己"}],
    "max_tokens": 64,
    "stream": false
  }'
```

请求里的 `model` 用 `/v1/models` 返回的 ID。性能和精度测量口径见 [性能测试](/zh/dev_guide/performance_testing/) 和 [精度评测](/zh/dev_guide/accuracy_testing/)。

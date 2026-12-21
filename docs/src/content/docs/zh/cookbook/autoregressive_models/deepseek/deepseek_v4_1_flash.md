---
title: "DeepSeek-V4.1-Flash-1017"
description: "在单机 Ascend A3 上使用固定步数 DSpark 和 Python ACL Graph 部署 W4A8 或 W8A8 权重。"
---

本文在一台 Ascend A3 服务器上部署 DeepSeek-V4.1-Flash-1017，使用 16 个可见 NPU 设备，每个设备 64 GB。并行配置为 DP4、TP4、EP16，开启异步调度，每轮 DSpark 固定提出 5 个候选 token。

## 1. 准备 Ascend 环境

参照 [Ascend NPU 环境配置](/zh/hardware/ascend_npu/) 启动带 CANN 9 的 A3 ARM64 开发容器，挂载全部 16 个设备和权重目录。在容器内运行 `npu-smi info` 检查设备。本部署支持单机。开启 Engram 主存卸载时，共享 INT8 权重表的 DP rank 必须挂载同一个 `/dev/shm`，同一台服务器上的多个容器也需满足此条件。参考部署为共享内存提供了 256 GiB，可用 `df -h /dev/shm` 查看剩余空间。

安装包含 V4.1-Flash-1017 支持的 NPU wheel。如果从源码安装，请在包含该模型支持的仓库根目录运行以下命令。

```bash
git submodule update --init --recursive
python setup.py install --device npu
```

使用 A3 镜像中与 CANN 匹配的 TileLang-Ascend 和 Triton-Ascend。xLLM 在模型初始化时准备 TileLang 算子，供 eager 前向和 ACL Graph 回放复用。

## 2. 准备模型权重

下载完整权重，包含配套的 tokenizer 和内置 DSpark 参数。Target 和 draft 从同一个目录加载。[W4A8 权重](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8) · [W8A8 权重](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8)

模型初始化时，xLLM 会读取权重目录中的 `tokenizer.json`，校验压缩词表大小，并在内存中构建 Engram 哈希状态。

```bash
export MODEL_DIR="/path/to/DeepSeek-V4.1-Flash-1017-w8a8"
```

## 3. 启动服务

在同一个终端执行以下命令。启动器在本机拉起 16 个 rank，使用 8000–8015 端口。DP4 下每组有 4 个张量并行 rank，EP 跨全部 16 个 rank。

在使用 CANN 9.3 的 A3 上，`--enable_mega_moe=true` 为 target 启用 CANN MegaMoE，可在同一次调用中计算 routed 和 shared expert，包括 W4A8 权重中的 INT4 routed expert 和 INT8 shared expert。部署 W8A8 时，将 `--enable_fused_mc2` 设置为 `1`，让内置 draft 使用 DispatchFFNCombine。关闭 `--enable_mega_moe` 时，该参数也会为 W8A8 target 选择 DispatchFFNCombine。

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

服务从模型配置读取上下文长度上限。示例将 KV cache 上限设为 2 GiB，在此预算下可容纳的请求长度和并发数取决于前缀复用情况。如果主机有多块网卡，启动前将 `HCCL_SOCKET_IFNAME` 和 `GLOO_SOCKET_IFNAME` 设为通信网卡名称。

### 图片输入

如果权重包含视觉模块，可在启动命令中加入 `--backend=vlm`。每个目标模型 rank 会各自加载一份视觉编码器和投影层。纯文本后端跳过这些权重。视觉编码器仅支持图片。设置 `--limit_image_per_prompt` 时，请计入整段对话里的图片，包括工具返回的图片。

使用 OpenAI Chat 时，在工具消息的 `content` 数组中放入 `image_url` 块，保留对应的 `tool_call_id`。使用 Anthropic Messages 时，把图片放入 `tool_result.content`，保留对应的 `tool_use_id`。

## 4. 验证服务

在容器内另开终端，检查 rank 0 的服务并发送一条请求。模型列表应包含 `deepseek-v41-flash`，聊天接口应返回含有 `choices` 数组的应答。各 rank 的启动日志位于 `./logs/deepseek-v41-flash/node_<rank>.log`。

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

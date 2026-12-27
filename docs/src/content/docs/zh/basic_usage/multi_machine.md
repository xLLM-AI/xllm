---
title: "多机部署"
sidebar:
  order: 5
---

两台机器各使用 16 张卡。分别在两台机器上运行下方脚本，第一台设置 `MACHINE_RANK=0`，第二台设置 `MACHINE_RANK=1`。两台机器的 `MASTER_NODE_ADDR` 都填第一台机器的地址，`LOCAL_HOST` 填本机地址。

```bash
#!/bin/bash
set -e

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export HCCL_IF_BASE_PORT=43432

MODEL_PATH="/path/to/your/DeepSeek-R1"
MASTER_NODE_ADDR="10.0.0.1:9748"
LOCAL_HOST="10.0.0.1"
MACHINE_RANK=0

xllm serve "$MODEL_PATH" \
  --host="$LOCAL_HOST" \
  --port=18000 \
  --master_node_addr="$MASTER_NODE_ADDR" \
  --nnodes=32 \
  --machine-rank="$MACHINE_RANK" \
  --max_memory_utilization=0.86 \
  --max_tokens_per_batch=40000 \
  --max_seqs_per_batch=256 \
  --block_size=128 \
  --enable_prefix_cache=false \
  --enable_chunked_prefill=false \
  --communication_backend="hccl" \
  --enable_schedule_overlap=true \
  --rank_tablefile=./ranktable_2s_32p.json
```

`--nnodes` 指定两台机器的总卡数。启动器为第一台机器分配 rank 0–15，为第二台分配 rank 16–31。每台机器都使用 18000–18015 端口。

`--rank_tablefile=./ranktable_2s_32p.json`为构建npu通信域所需文件，可参考[ranktable 生成](https://gitee.com/mindspore/models/blob/master/utils/hccl_tools/README.md)生成。


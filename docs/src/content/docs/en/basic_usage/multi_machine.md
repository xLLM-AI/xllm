---
title: "Multi-Machine Deployment"
sidebar:
  order: 5
---

Run the following script on each machine with 16 visible devices per machine. Set `MACHINE_RANK=0` on the first machine and `MACHINE_RANK=1` on the second. Both machines use the first machine's address for `MASTER_NODE_ADDR` and their own address for `LOCAL_HOST`.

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

Set `--nnodes` to the total device count. The launcher assigns ranks 0–15 on the first machine and 16–31 on the second. Each machine uses ports 18000–18015.

The `--rank_tablefile=./ranktable_2s_32p.json`parameter points to the configuration file required for establishing the NPU communication domain. For instructions on generating this file, refer to [Ranktable Generation](https://gitee.com/mindspore/models/blob/master/utils/hccl_tools/README.md).


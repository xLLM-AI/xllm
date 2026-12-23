#!/bin/bash

# GLM-5.4 MXFP8 launch example for two Ascend A5 hosts with eight NPUs each.
# Install xLLM and initialize CANN on both hosts. Set the checkpoint paths:
#   export MODEL_PATH=/models/GLM-5.4-MXFP8
#   export DRAFT_PATH=/models/GLM-5.4-MTP
# Replace the example addresses and network interface on each host:
#   Host 0: bash examples/run_glm_54.sh 0 192.0.2.1 192.0.2.1 eth0
#   Host 1: bash examples/run_glm_54.sh 1 192.0.2.2 192.0.2.1 eth0
# Check readiness with curl http://192.0.2.1:18631/health

set -euo pipefail

if [[ $# != 4 || ! $1 =~ ^[01]$ ]]; then
    echo "Usage: $0 MACHINE_RANK LOCAL_IP MASTER_IP INTERFACE" >&2
    exit 2
fi

# Launch config.
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the GLM-5.4 MXFP8 checkpoint directory}"
DRAFT_PATH="${DRAFT_PATH:?Set DRAFT_PATH to the matching MTP checkpoint directory}"
MODEL_ID="glm-5.4"
MACHINE_RANK="$1"
LOCAL_IP="$2"
MASTER_NODE_ADDR="$3:28631"
INTERFACE="$4"
START_PORT=18631
LOG_DIR="log/glm54-${MACHINE_RANK}"
NNODES=16
DP_SIZE=1
CP_SIZE=2
EP_SIZE=16
MAX_TOKENS_PER_BATCH=32768
MAX_SEQS_PER_BATCH=8
MAX_MEMORY_UTILIZATION=0.82

# Ascend and HCCL environment.
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_IF_IP="${LOCAL_IP}"
export HCCL_SOCKET_IFNAME="${INTERFACE}"
export HCCL_SOCKET_FAMILY=AF_INET
export HCCL_BUFFSIZE=512
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export GLOO_SOCKET_IFNAME="${INTERFACE}"

# xllm serve assigns one rank per visible NPU and writes node_<rank>.log.
exec xllm serve "${MODEL_PATH}" \
    --model_id="${MODEL_ID}" \
    --backend=llm \
    --model_impl=python \
    --npu_kernel_backend=TORCH \
    --host="${LOCAL_IP}" \
    --port="${START_PORT}" \
    --master_node_addr="${MASTER_NODE_ADDR}" \
    --nnodes="${NNODES}" \
    --machine-rank="${MACHINE_RANK}" \
    --log-dir="${LOG_DIR}" \
    --communication_backend=hccl \
    --dp_size="${DP_SIZE}" \
    --cp_size="${CP_SIZE}" \
    --ep_size="${EP_SIZE}" \
    --kv_split_size=1 \
    --enable_fused_mc2=0 \
    --max_memory_utilization="${MAX_MEMORY_UTILIZATION}" \
    --max_cache_size=2147483648 \
    --block_size=128 \
    --max_tokens_per_batch="${MAX_TOKENS_PER_BATCH}" \
    --max_seqs_per_batch="${MAX_SEQS_PER_BATCH}" \
    --enable_chunked_prefill=true \
    --max_tokens_per_chunk_for_prefill=4096 \
    --enable_prefix_cache=false \
    --enable_disagg_pd=false \
    --enable_mix_batch=false \
    --enable_schedule_overlap=true \
    --enable_graph=true \
    --disable_graph_warmup=true \
    --acl_graph_decode_batch_size_limit=8 \
    --draft_model="${DRAFT_PATH}" \
    --speculative_algorithm=MTP \
    --num_speculative_tokens=3 \
    --reasoning_parser=glm5 \
    --tool_call_parser=glm5

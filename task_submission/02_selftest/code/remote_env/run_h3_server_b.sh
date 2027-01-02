#!/usr/bin/env bash
# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Run MiniMax-H3 DiT server on 8 NPUs inside container da-xllm
MODE_ENABLE=${DA_ENABLED:-false}
THRESHOLD=${DA_THRESHOLD:-0.3}
POWER=${DA_POWER:-3.0}
RUN_DIR=${RUN_DIR:-/logs/h3_$MODE_ENABLE}
mkdir -p "$RUN_DIR"
source /work/env210.sh
export NPU_HOME_PATH=/usr/local/Ascend/cann-9.1.0
export PYTHON_INCLUDE_PATH="$(python3 -c "from sysconfig import get_paths; print(get_paths()[\"include\"])")"
export PYTHON_LIB_PATH="$(python3 -c "from sysconfig import get_config_var; print(get_config_var(\"LIBDIR\"))")"
export PYTORCH_INSTALL_PATH="$(python3 -c "import torch, os; print(os.path.dirname(os.path.abspath(torch.__file__)))")"
export LIBTORCH_ROOT="$PYTORCH_INSTALL_PATH"
export PYTORCH_NPU_INSTALL_PATH="$(python3 -c "import torch_npu, os; print(os.path.dirname(os.path.abspath(torch_npu.__file__)))")"
export LD_LIBRARY_PATH="/work/repo/xllm/build/lib.linux-aarch64-cpython-311/xllm:/work/repo/xllm/build/lib.linux-aarch64-cpython-311:$PYTORCH_NPU_INSTALL_PATH/lib:$PYTORCH_INSTALL_PATH/lib:$LD_LIBRARY_PATH"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export NPU_MEMORY_FRACTION=0.95
export ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE=3
export ATB_WORKSPACE_MEM_ALLOC_GLOBAL=1
export OMP_NUM_THREADS=12
export HCCL_CONNECT_TIMEOUT=7200
export INF_NAN_MODE_ENABLE=0
export INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_IF_BASE_PORT=46432
export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15
export NNODES=${NNODES:-8}
export TP=${TP:-8}
export SP=${SP:-1}
MASTER=127.0.0.1:19900
START_PORT=18200
XLLM=/work/repo/xllm/build/xllm/core/server/xllm
for (( i=0; i<$NNODES; i++ )); do
  PORT=$((START_PORT + i))
  LOG_FILE="$RUN_DIR/server_node_$i.log"
  "$XLLM" \
    --nnodes=$NNODES --node_rank=$i --model=/models/MiniMax-H3 --model_id=minimax-h3 \
    --backend=dit --dit_h3_task_type=fl2va \
    --tp_size=$TP --sp_size=$SP --cfg_size=1 --vae_size=$NNODES --text_encoder_tp_size=$NNODES \
    --max_seqs_per_batch=1 --max_memory_utilization=0.9 \
    --enable_rolling_load=false --enable_graph=false --enable_prefix_cache=false \
    --enable_chunked_prefill=false --enable_schedule_overlap=false \
    --enable_shm=true --input_shm_size=16 --output_shm_size=2048 \
    --dit_cache_policy=None \
    --dit_debug_print=${DIT_DEBUG:-false} \
    --dit_diffusion_acceleration_enabled=$MODE_ENABLE \
    --dit_diffusion_acceleration_threshold=$THRESHOLD \
    --dit_diffusion_acceleration_power=$POWER \
    --master_node_addr=$MASTER --host=127.0.0.1 --port=$PORT \
    --max_body_size=2147483648 --logtostderr=true --communication_backend=hccl \
    > "$LOG_FILE" 2>&1 &
  echo "started rank $i pid $! port $PORT log $LOG_FILE"
done

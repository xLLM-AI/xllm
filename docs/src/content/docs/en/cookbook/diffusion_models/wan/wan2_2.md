---
title: "Wan2.2 Deployment"
sidebar:
  order: 2
---

This document describes how to deploy the Wan2.2 video generation service using xLLM in an Ascend NPU environment.

## Python inference on four Ascend NPUs

Use the dense `Wan-AI/Wan2.2-I2V-A14B-Diffusers` checkpoint with a UniPC
flow-matching scheduler. Install the xLLM wheel using the
[Ascend NPU guide](/en/hardware/ascend_npu/) and the same Python dependencies
as [Wan2.1 I2V](/en/cookbook/diffusion_models/wan/wan2_1/). Wan2.2 conditions on
the input image through the VAE and needs no CLIP encoder or image processor.

Both experts stay in device memory. This example shards their attention and
feed-forward weights across two ranks and splits video tokens across two ranks.
Use CFG1, DP1, text encoder TP1 and one video per request.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export MODEL_PATH=/path/to/Wan2.2-I2V-A14B-Diffusers
export OMP_NUM_THREADS=8 HCCL_BUFFSIZE=256
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve \
  --model="$MODEL_PATH" --model_id=wan22-i2v --backend=dit --model_impl=python \
  --nnodes=4 --tp_size=2 --sp_size=2 --cfg_size=1 --vae_size=4 \
  --text_encoder_tp_size=1 --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false --enable_cache_dit=false \
  --dit_laser_attention_enabled=true --dit_sparse_attention_enabled=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

Save a source image as `input.jpg` and run the client in another terminal.
The Python pipeline uses the requested width and height, both multiples of 16.

```bash
python - <<'PYTHON'
import base64
from pathlib import Path

import requests

image = base64.b64encode(Path("input.jpg").read_bytes()).decode()
response = requests.post(
    "http://127.0.0.1:8000/v1/video/generation",
    json={
        "model": "wan22-i2v",
        "input": {
            "prompt": "The camera moves slowly toward the subject.",
            "media_sources": [{"type": "base64", "name": "image", "modality": "image", "base64": image}],
        },
        "parameters": {
            "size": "832*480", "num_frames": 81, "fps": 16, "num_inference_steps": 50,
            "guidance_scale": 3.5, "guidance_scale_2": 3.5, "boundary_ratio": 0.9,
            "flow_shift": 3.0, "seed": 42, "output_type": "base64",
        },
    },
    timeout=3600,
)
response.raise_for_status()
video = response.json()["output"]["results"][0]["video"]["base64"]
Path("wan22.mp4").write_bytes(base64.b64decode(video))
PYTHON
```

The high-noise expert (`transformer`) handles scheduler timesteps at or above
`boundary_ratio * num_train_timesteps`. The low-noise expert (`transformer_2`)
handles the rest. The ratio is in [0, 1] and defaults to 0.9. Set both guidance
scales explicitly. With `guidance_scale > 1`, a negative `guidance_scale_2`
reuses the first scale. The request sets `flow_shift` to the checkpoint value
of 3.0. The xLLM request default is 1.0.

Optional [Cache-DiT](/en/cookbook/diffusion_models/wan/wan2_1/#cache-dit)
keeps separate histories for each expert and guidance branch. The static
mask covers the full request. Each expert always computes its first step.

To run the same four-rank layout with libtorch, change `--model_impl=python`
to `--model_impl=libtorch`. The following eight-rank example uses libtorch
with rolling weight loading and CFG parallelism.

## 1. Pull the Docker Image

First, pull the xLLM-provided image:

```bash
# A2 x86
docker pull quay.io/jd_xllm/xllm-ai:xllm-dev-a2-x86-cann9-20260911
# A2 arm
docker pull quay.io/jd_xllm/xllm-ai:xllm-dev-a2-arm-cann9-20260911
# A3 arm
docker pull quay.io/jd_xllm/xllm-ai:xllm-dev-a3-arm-cann9-20260911
```

Then create the corresponding container:

```bash
sudo docker run -it --ipc=host -u 0 --privileged --name mydocker --network=host \
 -v /var/queue_schedule:/var/queue_schedule \
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
 -v /usr/local/Ascend/add-ons/:/usr/local/Ascend/add-ons/ \
 -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
 -v /var/log/npu/conf/slog/slog.conf:/var/log/npu/conf/slog/slog.conf \
 -v /var/log/npu/slog/:/var/log/npu/slog \
 -v ~/.ssh:/root/.ssh  \
 -v /var/log/npu/profiling/:/var/log/npu/profiling \
 -v /var/log/npu/dump/:/var/log/npu/dump \
 -v /runtime/:/runtime/ -v /etc/hccn.conf:/etc/hccn.conf \
 -v /export/home:/export/home \
 -v /home/:/home/  \
 -w /export/home \
 quay.io/jd_xllm/xllm-ai:xllm-dev-a3-arm-cann9-20260911
```

## 2. Clone the Source Code and Build

Clone the official repository and module dependencies:

```bash
git clone https://github.com/xLLM-AI/xllm.git
cd xllm
git submodule update --init --recursive
```

Install dependencies:

```bash
pip install --upgrade pre-commit
```

Build the project to generate the executable `build/xllm/core/server/xllm` under the `build/` directory:

```bash
python setup.py build --device npu
```

## 3. Model Weight Preparation

The model root directory should contain the component directories required by the DiT service. A typical directory structure is as follows:

```text
Wan2.2-I2V/
├── model_index.json
├── scheduler/
├── text_encoder/
├── tokenizer/
├── transformer/
├── transformer_2/
└── vae/
```

## 4. Start the Model and Expose the `/v1/video/generation` API

### Kill Previous xLLM Service Processes

```bash
pkill -9 xllm
```

### Environment Variables

```bash
# 0. Load Ascend environment (must be executed before python3)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH

# 1. Configure dependency path environment variables
export PYTHON_INCLUDE_PATH="$(python3 -c 'from sysconfig import get_paths; print(get_paths()["include"])')"
export PYTHON_LIB_PATH="$(python3 -c 'from sysconfig import get_config_var; print(get_config_var("LIBDIR"))')"
export PYTORCH_NPU_INSTALL_PATH=/usr/local/libtorch_npu/
export PYTORCH_INSTALL_PATH="$(python3 -c 'import torch, os; print(os.path.dirname(os.path.abspath(torch.__file__)))')"
export LIBTORCH_ROOT="$PYTORCH_INSTALL_PATH"
export LD_LIBRARY_PATH=/usr/local/libtorch_npu/lib:$LD_LIBRARY_PATH

# 2. NPU-device environment variables
export ASDOPS_LOG_TO_STDOUT=1
export ASDOPS_LOG_LEVEL=ERROR
export ASDOPS_LOG_TO_FILE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export NPU_MEMORY_FRACTION=0.98
export ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE=3
export ATB_WORKSPACE_MEM_ALLOC_GLOBAL=1
export OMP_NUM_THREADS=12
export HCCL_CONNECT_TIMEOUT=7200
export INF_NAN_MODE_ENABLE=0
export INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_IF_BASE_PORT=41433

# 3. Clean up old logs
\rm -rf core.*
\rm -rf log/node_*.log
```

## Startup Command — Single-Machine Example

```bash
# 4. Inference configuration
XLLM_PATH="./build/xllm/core/server/xllm"
MODEL_PATH="/export/home/models/wan2_2"
MASTER_NODE_ADDR="127.0.0.1:17372"
START_PORT=18013
START_DEVICE=8
LOG_DIR="log"
mkdir -p "$LOG_DIR"
NNODES=8
LAST_DEVICE=$((START_DEVICE + NNODES - 1))
# Make START_DEVICE through LAST_DEVICE visible to every rank.
export ASCEND_RT_VISIBLE_DEVICES="$(seq -s, "$START_DEVICE" "$LAST_DEVICE")"

for (( i=0; i<$NNODES; i++ ))
do
  PORT=$((START_PORT + i))
  LOG_FILE="$LOG_DIR/node_$i.log"

  ${XLLM_PATH} \
    --model="$MODEL_PATH" \
    --max_memory_utilization=0.98 \
    --backend="dit" \
    --model_impl=libtorch \
    --tp_size=1 \
    --cfg_size=2 \
    --sp_size=4 \
    --vae_size=4 \
    --output_shm_size=1024 \
    --master_node_addr=$MASTER_NODE_ADDR \
    --nnodes=$NNODES \
    --port $PORT \
    --communication_backend="hccl" \
    --enable_prefix_cache=false \
    --enable_chunked_prefill=false \
    --enable_schedule_overlap=false \
    --use_contiguous_input_buffer=false \
    --enable_rolling_load=true \
    --rolling_load_num_rolling_slots=2 \
    --dit_laser_attention_enabled=true \
    --dit_sparse_attention_enabled=false \
    --dit_sparse_attention_sparsity=0.8 \
    --dit_sparse_attention_sparse_start_step=15 \
    --enable_shm=true \
    --node_rank=$i > $LOG_FILE 2>&1 &
done
```

When "Brpc Server Started" appears in the log, the service has started successfully.

## DiT Parameter Reference

| Parameter | Description | Default | Values |
| --------- | ----------- | ------- | ------ |
| `--sp_size` | Sequence Parallel degree | `1` | Positive integer, e.g. `1`, `2`, `4`, `8` |
| `--cfg_size` | Classifier-Free Guidance parallel degree | `1` | `1` or `2` |
| `--vae_size` | VAE Spatial Parallel degree | `1` | Positive integer, e.g. `1`, `2`, `4`; can be set to the same value as `sp_size` |
| `--tp_size` | Tensor Parallel degree | `1` | Positive integer, e.g. `2`, `4`; it is recommended not to enable this and use dynamic weight loading instead |
| `--enable_rolling_load` | Enable dynamic weight loading | `false` | Bool, `true` or `false` |
| `--rolling_load_num_rolling_slots` | Number of slots for dynamic weight loading | `2` | Positive integer, e.g. `2`, `3` |
| `--dit_laser_attention_enabled` | Enable Laser Attention | `false` | Bool, `true` or `false` |
| `--dit_distill_enable` | Enable distilled model | `false` | Bool, `true` or `false` |
| `--dit_sparse_attention_enabled` | Enable sparse attention | `false` | Bool, `true` or `false`; mutually exclusive with `laser_attention` |
| `--dit_sparse_attention_sparsity` | Sparsity ratio for sparse attention | `0.5` | Float, e.g. `0.5`, `0.6`; depends on `dit_sparse_attention_enabled` |
| `--dit_sparse_attention_sparse_start_step` | Step at which sparsification starts | `0` | Integer, e.g. `5`, `10`; depends on `dit_sparse_attention_enabled` |
| `--dit_sparse_attention_version` | Sparse attention version | `rain_fusion` | String, `rain_fusion` or `sparse_attention`; depends on `dit_sparse_attention_enabled` |

`NNODES` must equal `sp_size * cfg_size * tp_size`.

| `sp_size` | `cfg_size` | `vae_size` | `tp_size` | `NNODES` | Description |
| --------- | ---------- | ---------- | --------- | -------- | ----------- |
| `1` | `1` | `1` | `1` | `1` | Single-card deployment |
| `2` | `1` | `1` | `1` | `2` | SP only |
| `1` | `2` | `1` | `1` | `2` | CFG parallel only |
| `2` | `2` | `2` | `1` | `4` | SP + CFG + VAE parallel |
| `4` | `2` | `2` | `1` | `8` | 8-card deployment |

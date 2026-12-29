#!/usr/bin/env bash
# Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0.
set -eo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:?Set MODEL to the MiniMax-H3 model root}"
: "${RUN:?Set RUN to the absolute run directory}"
[[ "$RUN" = /* && "$MODEL" = /* ]]
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export BIN="$(python -I -c 'from pathlib import Path;import xllm;print(Path(xllm.__file__).with_name("xllm"))')"
test -x "$BIN" || exit 1
mkdir -p "$RUN"
case "${1:-}" in off|on) ;; *) echo 'Usage: bash task_submission/serve.sh off|on' >&2; exit 2;; esac
if [[ -f "$RUN/commit.txt" ]]; then
  test "$(git rev-parse HEAD)" = "$(cat "$RUN/commit.txt")"
  sha256sum -c "$RUN/sha256.txt"
else
  git rev-parse HEAD > "$RUN/commit.txt"
  sha256sum "$BIN" task_submission/{prepare.py,run.py,evaluate.py,vbench50_seed42.json} > "$RUN/sha256.txt"
fi
npu-smi info > "$RUN/npu-smi.txt"
python -V > "$RUN/python.txt"
python -m pip freeze > "$RUN/packages.txt"
export OMP_NUM_THREADS=8 HCCL_BUFFSIZE=256
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export XLLM_H3_ACCEL_THRESHOLD=${XLLM_H3_ACCEL_THRESHOLD:-0.3} XLLM_H3_ACCEL_POWER=${XLLM_H3_ACCEL_POWER:-3.0}

serve_h3_eval() {
  local mode="$1"
  case "$mode" in
    off) export XLLM_H3_ACCEL_ENABLED=0 ;;
    on) export XLLM_H3_ACCEL_ENABLED=1 ;;
    *) return 2 ;;
  esac
  export XLLM_H3_EVAL_DIR="$RUN/$mode"
  mkdir -p "$XLLM_H3_EVAL_DIR"
  exec xllm serve --binary-path "$BIN" \
    --nnodes=8 --port=8010 --master_node_addr=127.0.0.1:19888 \
    --backend=dit --model_impl=native --model="$MODEL" --model_id=MiniMax-H3 \
    --dit_h3_task_type=fl2va --tp_size=8 --sp_size=1 --cfg_size=1 --vae_size=8 \
    --max_requests_per_batch=1 --communication_backend=hccl \
    --enable_graph=false --enable_rolling_load=false --dit_cache_policy=None \
    --dit_laser_attention_enabled=false --dit_sparse_attention_enabled=false \
    --enable_shm=true --input_shm_size=16 --output_shm_size=1024 \
    --enable_prefix_cache=false --enable_chunked_prefill=false \
    --enable_schedule_overlap=false --use_contiguous_input_buffer=false \
    --log-dir "$RUN/logs/$mode-$(date +%Y%m%d-%H%M%S)"
}
serve_h3_eval "$1"

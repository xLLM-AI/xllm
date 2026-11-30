#!/usr/bin/env bash
set -uo pipefail

LOG_DIR=${LOG_DIR:-/tmp/xllm-service-demo}
MASTER_PID=${MASTER_PID:-$LOG_DIR/xllm-master.pid}
VLLM_PID=${VLLM_PID:-$LOG_DIR/vllm.pid}
ETCD=${ETCD:-127.0.0.1:2379}
STOP_VLLM=${STOP_VLLM:-1}

[ -f "$MASTER_PID" ] && kill "$(cat "$MASTER_PID")" 2>/dev/null && echo "  ✓ stopped master ($(cat "$MASTER_PID"))" || echo "  - master not running"
if [ "$STOP_VLLM" = "1" ]; then
  [ -f "$VLLM_PID" ] && kill "$(cat "$VLLM_PID")" 2>/dev/null && echo "  ✓ stopped vLLM ($(cat "$VLLM_PID"))" || echo "  - vLLM not running"
fi

INSTANCE_ADDR=${INSTANCE_ADDR:-127.0.0.1:${VLLM_PORT:-18000}}
etcdctl --endpoints="$ETCD" del "XLLM:DEFAULT:$INSTANCE_ADDR"

---
title: "DeepSeek-V4.1 Release"
description: "xLLM v0.12.0 对 DeepSeek-V4.1-Flash-1017 的支持、双机 A3 PD 分离部署与评测"
---

<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

# DeepSeek-V4.1-Flash-1017 Release 部署与评测

介绍 xLLM 对模型的支持特性、运行架构与评估方法，呈现双机 1P1D 参考配置的验证边界。

<a id="introduction"></a>

## 1 简介

[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) 是一个原生多模态混合专家（MoE）模型，主干参数量为 552B，上下文长度最高可达一百万个 token。它采用 40 层因果编码器-解码器（CED）架构，包含 20 层因果编码器层和 20 层解码器层，在 Prefill 阶段每个 token 激活 8B 参数，在 Decode 阶段激活 16B 参数。

该模型引入压缩稀疏注意力 2（CSA2）、FP4 主 KV 缓存、SWA 有界重放、单遍 mHC、Engram 条件记忆以及 DSpark 推测解码。根据模型介绍，这些设计将全局 KV 缓存占用降低至每个 token 890 字节，并将持久化 KV 缓存占用降低至 DeepSeek-V4-Flash 的约八分之一。模型接受文本和图像输入，并支持从 1 到 100 连续可调的推理强度。

本指南基于 **xLLM v0.12.0**，介绍在双机 Ascend A3 环境中，使用 DeepSeek-V4.1-Flash-1017 W8A8 权重进行 **1P1D Prefill / Decode 分离部署**的方法，并提供启动脚本、GPQA-Diamond 精度结果与并发性能数据。

Prefill 实例承担输入处理，采用 DP4 / TP4 / EP16；Decode 实例承担逐 token 生成，采用 DP8 / TP2 / EP16。两端通过 Mooncake 传递 KV cache，由 xllm-service 提供统一请求入口和协调能力。

上述模型架构与原生能力不等同于本文部署的功能验收范围。本次评测覆盖文本推理；图像输入、推理强度调节、A2 / Ascend 950DT、单节点与 KV Cache 池化部署未在本文中验证。

<a id="features"></a>

## 2 支持的特性

下表列出本次 DeepSeek-V4.1-Flash 适配中已配置或验证的特性。“已启用”表示参考实例采用该配置，不等同于完成所有场景的正确性与性能验收。

| 特性 | xLLM 中的作用 | 本次验证范围 |
| --- | --- | --- |
| W8A8 权重加载 | 以量化权重执行模型推理 | DeepSeek-V4.1-Flash-1017 版本 checkpoint；文本请求已通过 |
| Prefill / Decode 分离 | 按推理阶段分配实例与资源 | 双机 1P1D 链路已验证 |
| DP / TP / EP 并行 | 组合数据、张量与专家并行 | P：DP4 / TP4 / EP16；D：DP8 / TP2 / EP16 |
| DSpark 推测解码 | 利用 draft 提案与验证路径推进生成 | 启用；speculative tokens = 5 |
| 图执行与调度重叠 | 组合图模式与 schedule overlap | 两端已启用；收益待对照评估 |
| Mooncake KV 传输 | 连接 P 与 D 的 KV cache 数据路径 | 设备 RoCE 配置已通过建链及短请求验证 |
| Engram CPU offload | 将 Engram 存储卸载到主机侧 | 参考配置已启用 |
| 统一在线接口 | 通过 ROUTER 接收聊天补全请求 | 模型列表、就绪检查与文本请求已验证 |

多模态输入、工具调用、其他量化格式和其他部署拓扑未纳入本次验收范围，本文不据此给出支持结论。

<a id="prerequisites"></a>

## 3 前提条件

### 3.1 模型权重与硬件

**权重下载：**[DeepSeek-V4.1-Flash-1017 · ModelScope](https://www.modelscope.ai/models/deepseek-ai/DeepSeek-V4.1-Flash-1017)。此链接为官方发布权重；本文部署与评测使用 W8A8 量化权重，需准备与加载器及算子匹配的 W8A8 checkpoint。

本次参考配置使用 DeepSeek-V4.1-Flash-1017 W8A8 权重，两台昇腾节点分别承载 Prefill 与 Decode，每台向运行环境提供 16 个逻辑设备。模型文件需与 xLLM 加载实现、量化算子及 DSpark 路径匹配；节点还需提供用于 Engram offload 的主机内存。

这里记录的是已验证的资源配置，尚不构成最低硬件要求，也不表示其他设备规模已完成适配验收。

### 3.2 多节点通信

模型内部集合通信采用 HCCL，P/D 间的 KV 数据路径采用 Mooncake。参考实例使用 bond0 网络接口，并显式选择设备 RoCE。业务入口、实例通信与 KV 传输分别使用独立端口；固定监听端口需要与操作系统临时端口分配范围协调。

### 3.3 服务发现与协调

xllm-service 的 ROUTER 负责请求入口，COORDINATOR 负责协调；P/D 引擎通过 etcd 注册与维持成员身份。因此，进程存活、控制面就绪、实例完成注册和数据路径可用是不同层次的状态。本文不展开 service 与 etcd 的安装启动过程。

<a id="installation"></a>

## 4 安装与软件栈

### 4.1 容器运行环境

xLLM 引擎运行于可访问昇腾设备、驱动及通信资源的容器中。CANN、ATB、模型算子、Python 依赖和底层通信库共同构成模型运行环境。两端环境需保持兼容，以避免模型实现和通信协议不一致。

当前实例使用现有容器，本文尚未提供经过独立复现的公共镜像标签，因此不列出未经验证的镜像拉取命令。

### 4.2 源码构建基线

| 组件 | 本次验证基线 |
| --- | --- |
| xLLM | release/v0.12.0 · 5257f6736 |
| Mooncake | ff3258bbd3051c212653d75850a4e3e0f43808e4 |
| etcd wrapper 构建运行时 | Go 1.26.10；etcd Go client 3.5.34 |
| 模型算子 vendor | custom_xllm_math / custom_transformer |

源码构建需要同时固定主仓库、子模块与依赖版本。上述信息用于界定本次验证结果的适用范围；完整构建命令、容器镜像标识及驱动版本仍需在发布前补齐。

<a id="deployment"></a>

## 5 在线服务部署

### 5.1 双机 A3 · 1P1D

以下为两台节点的 P/D 启动脚本快照，采集于 2026-11-12。P 为 DP4 / TP4 / EP16，D 为 DP8 / TP2 / EP16；两端使用 DeepSeek-V4.1-Flash-1017 W8A8 权重与 DSpark（5 个 speculative tokens）。主稿按模型教程的前提条件、部署、验证与评估顺序组织。

个人目录统一为 /opt/xllm，权重统一为 /models，P/D 地址使用文档示例地址 192.0.2.10 / 192.0.2.20。标准 CANN、ATB、Python 和系统库路径保留其接口含义。运行前替换为实际环境。

脚本包含部署环境的 SVM guard 兼容措施，依赖 `/opt/xllm/diagnostics/ascend_svm_guard_v2.so`；本指南不附带该自定义二进制，需由部署方提供并验证。脚本内历史分支注释保留为来源记录，不代表当前构建版本。D 侧 expandable segments 的设置以本页脚本快照为准；快照采集时间晚于下述评测，不等同于评测时配置。

| 参数 | P | D |
| --- | --- | --- |
| 并行 | DP4 / TP4 / EP16 | DP8 / TP2 / EP16 |
| 逻辑设备 | 16 | 16 |
| 模型 | DeepSeek-V4.1-Flash-1017 W8A8 | DeepSeek-V4.1-Flash-1017 W8A8 |
| 最大序列数 | 64 | 64 |
| 模型 ID | DeepSeek-V4.1-Flash-w8a8 | DeepSeek-V4.1-Flash-w8a8 |

### Prefill（P）：start_prefill.sh


<details>
<summary>展开完整 start_prefill.sh</summary>

```bash
#!/usr/bin/env bash
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# DeepSeek-V4.1-Flash W8A8 + DSpark gamma5, PD PREFILL.
# Standalone script: edit the configuration below on the destination machine.
# No dependency on the author's environment.json, runtime overlay or Git branch.
#
# Source: perf/wxh_dsv41_decode_optimization, rebased revision 38f7f2a81.
# Set XLLM_PATH to the executable freshly built from that revision.
# Rebuild xllm after updating: the Engram/packed-input fix includes C++ changes.
# Install the matching xllm_ops and source the matching CANN environment.
#
# P: DP4/TP4/EP16; D: DP8/TP2/EP16.
# Both containers must use the same image and source.
# Use this run's isolated etcd namespace and send requests to the router.
set -euo pipefail
# Preserve Ascend fixed SVM address space.
export TCMALLOC_SKIP_MMAP=1

SVM_GUARD_LIB=/opt/xllm/diagnostics/ascend_svm_guard_v2.so
[[ -r "$SVM_GUARD_LIB" ]] || { echo "Missing SVM address guard: $SVM_GUARD_LIB" >&2; exit 1; }

# ---- Deployment configuration: edit for the colleague's actual containers ----
XLLM_ROOT="${XLLM_ROOT:-/opt/xllm}"
XLLM_PATH="${XLLM_PATH:-$XLLM_ROOT/build/lib.linux-aarch64-cpython-312/xllm/xllm}"
MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V4.1-Flash-1017-w8a8}"
MODEL_ID="${MODEL_ID:-DeepSeek-V4.1-Flash-w8a8}"
ATB_ENV="${ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
# xllm_ops vendors installed in this CANN OPP. Use packages built from xllm_ops;
# do not inject old private dsv41/customize packages or vendor lib directories.
OPS_VENDOR_NAMES="${OPS_VENDOR_NAMES:-custom_xllm_math custom_transformer}"

LOCAL_IP="${LOCAL_IP:-192.0.2.10}"
ETCD_ADDR="${ETCD_ADDR:-192.0.2.10:12389}"
ETCD_NAMESPACE="${ETCD_NAMESPACE:-xllm-pd}"
MASTER_PORT="${MASTER_PORT:-28873}"
BASE_PORT="${BASE_PORT:-28104}"
HCCL_BASE_PORT="${HCCL_BASE_PORT:-28532}"
TRANSFER_BASE_PORT="${TRANSFER_BASE_PORT:-900}"
DISAGG_PD_PORT="${DISAGG_PD_PORT:-7777}"
SOCKET_IFNAME="${SOCKET_IFNAME:-bond0}"
INSTANCE_ROLE=PREFILL
RANKS=16
DP_SIZE=4
EP_SIZE=16
CP_SIZE=1

# xLLM token budget is GLOBAL: P=4*8192, D=8*512.
# Sequence budget supports the concurrency sweep through 64 clients.
MAX_SEQS_PER_BATCH=64
MAX_TOKENS_PER_BATCH=32768
PREFILL_CHUNK=8192
MAX_MEMORY_UTILIZATION=0.85
MAX_CACHE_SIZE=2147483648
CACHE_ROOT="${CACHE_ROOT:-/var/tmp/xllm-cache}"
LOG_ROOT="${LOG_ROOT:-$XLLM_ROOT/log/dsv41_pd/$INSTANCE_ROLE}"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$LOG_ROOT/${TS}_$$"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/launcher.log") 2>&1
# ---- Environment: CANN + installed xllm_ops only ----
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
unset ASCEND_CUSTOM_OPP_PATH DSV41_OPS_ROOT HCCL_OP_EXPANSION_MODE
unset XLLM_SMLA_ACCEPT_NONMAINLINE XLLM_V41_DSPARK_DRAFT_GRAPH
unset DSV41_PROFILE_RAW_ONLY
set +u
source "$CANN_ENV"
source "$ATB_ENV"
set -u
PY_SITE="${PY_SITE:-$($PYTHON_BIN -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')}"
TOOLKIT="${TOOLKIT:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
custom_opp=""
read -r -a OPS_VENDORS <<< "$OPS_VENDOR_NAMES"
for vendor in "${OPS_VENDORS[@]}"; do
    custom_opp="${custom_opp:+$custom_opp:}$ASCEND_OPP_PATH/vendors/$vendor"
done
export ASCEND_CUSTOM_OPP_PATH="$custom_opp"
export PYTHONPATH="$XLLM_ROOT:$PY_SITE:$TOOLKIT/python/site-packages:$ASCEND_OPP_PATH/built-in/op_impl/ai_core/tbe"
export LD_LIBRARY_PATH="$(dirname "$XLLM_PATH"):$PY_SITE/torch/lib:$PY_SITE/torch_npu/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=123
export ASCEND_CACHE_PATH="$CACHE_ROOT/ascend_cache"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton_cache"
export TORCH_EXTENSIONS_DIR="$CACHE_ROOT/torch_extensions"
mkdir -p "$ASCEND_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True NPU_MEMORY_FRACTION=0.96
export ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE=3 ATB_WORKSPACE_MEM_ALLOC_GLOBAL=1
export OMP_NUM_THREADS=12 TASK_QUEUE_ENABLE=1 FLA_NPU_DISABLE_PTH=1
# Pin KV transfer to device RoCE: the default HCCS path fails across P/D.
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":"roce:device"}'
export HCCL_CONNECT_TIMEOUT=7200 INF_NAN_MODE_ENABLE=0 INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_SOCKET_IFNAME="$SOCKET_IFNAME" GLOO_SOCKET_IFNAME="$SOCKET_IFNAME" TP_SOCKET_IFNAME="$SOCKET_IFNAME"
export HCCL_IF_IP="$LOCAL_IP" HCCL_IF_BASE_PORT="$HCCL_BASE_PORT"
export HCCL_BUFFSIZE=512 HCCL_BUFFSIZE_EP=512
export MASTER_ADDR="$LOCAL_IP" MASTER_PORT
export LCCL_DETERMINISTIC=1 HCCL_DETERMINISTIC=true ATB_MATMUL_SHUFFLE_K_ENABLE=0
ulimit -c 0

# No branch/IP/NPU-occupancy assertions and no automatic process cleanup.
# Ensure devices/ports are available before running. /etc/hccn.conf must be
# accessible inside both containers for the PD transfer backend.
echo "role=$INSTANCE_ROLE world=$RANKS dp=$DP_SIZE tp=$((RANKS / DP_SIZE)) ep=$EP_SIZE"
echo "binary=$XLLM_PATH model=$MODEL_PATH etcd=$ETCD_ADDR"
echo "logs=$LOG_DIR"
echo "ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH"
printf 'rank\tpid\tpgid\n' > "$LOG_DIR/pids.tsv"
cd "$XLLM_ROOT"
for ((rank = 0; rank < RANKS; rank++)); do
    args=(
        --model="$MODEL_PATH"
        --model_id="$MODEL_ID"
        --model_impl=python
        --python_model_path="$XLLM_ROOT"
        --tool_call_parser=deepseekv41
        --reasoning_parser=deepseek-v4
        --port="$((BASE_PORT + rank))"
        --node_rank="$rank"
        --nnodes="$RANKS"
        --master_node_addr="$LOCAL_IP:$MASTER_PORT"
        --etcd_addr="$ETCD_ADDR"
        --etcd_namespace="$ETCD_NAMESPACE"
        --communication_backend=hccl
        --dp_size="$DP_SIZE"
        --ep_size="$EP_SIZE"
        --cp_size="$CP_SIZE"
        --max_seqs_per_batch="$MAX_SEQS_PER_BATCH"
        --max_tokens_per_batch="$MAX_TOKENS_PER_BATCH"
        --max_tokens_per_chunk_for_prefill="$PREFILL_CHUNK"
        --enable_chunked_prefill=true
        --enable_schedule_overlap=true
        --enable_prefix_cache=false
        --max_memory_utilization="$MAX_MEMORY_UTILIZATION"
        --max_cache_size="$MAX_CACHE_SIZE"
        --block_size=128
        --engram_config='{"cpu_offload":true,"dp_shared_memory":false}'
        --enable_graph=true
        --enable_graph_aux_hidden_states=true
        --enable_fused_mc2=1
        --draft_model="$MODEL_PATH"
        --speculative_algorithm=DSpark
        --num_speculative_tokens=5
        --draft_sampling_mode=greedy
        --enable_dsa_cp=true
        --enable_flashcomm1=true
        --flashcomm1_min_prefill_tokens=128
        --expert_parallel_degree=2
        --enable_mega_moe=false
        --enable_swa_bounded_replay=true
        --random_seed=123
        --enable_disagg_pd=true
        --instance_role="$INSTANCE_ROLE"
        --transfer_listen_port="$((TRANSFER_BASE_PORT + rank))"
        --disagg_pd_port="$DISAGG_PD_PORT"
        --enable_online_profile="${ENABLE_ONLINE_PROFILE:-false}"
        --profile_dir="${PROFILE_DIR:-$LOG_ROOT/profiles}"
    )
    # Retain the exact command and PID ownership for reproduction and cleanup.
    printf '%q ' "$XLLM_PATH" "${args[@]}" > "$LOG_DIR/rank_${rank}.command"
    printf '\n' >> "$LOG_DIR/rank_${rank}.command"
    nohup setsid env LD_PRELOAD=/opt/xllm/diagnostics/ascend_svm_guard_v2.so:/usr/lib64/libc.so.6 ASCEND_RT_VISIBLE_DEVICES="$rank" "$XLLM_PATH" "${args[@]}" \
        > "$LOG_DIR/rank_${rank}.log" 2>&1 < /dev/null &
    pid=$!
    printf '%s\t%s\t%s\n' "$rank" "$pid" "$pid" >> "$LOG_DIR/pids.tsv"
    echo "rank=$rank pid=$pid device=$rank port=$((BASE_PORT + rank))"
    sleep 0.5
done

echo "All ranks launched; startup/model warmup may still be in progress."
echo "Rank0 models: curl --noproxy '*' http://$LOCAL_IP:$BASE_PORT/v1/models"
echo "Rank0 log: $LOG_DIR/rank_0.log"
echo "PID/PGID manifest: $LOG_DIR/pids.tsv"
echo "Send test requests through the xLLM Service endpoint configured separately."
echo "Stop only verified process groups listed in this run's pids.tsv; no global pkill."
```

</details>

### Decode（D）：start_decode.sh


<details>
<summary>展开完整 start_decode.sh</summary>

```bash
#!/usr/bin/env bash
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# DeepSeek-V4.1-Flash W8A8 + DSpark gamma5, PD DECODE.
# Standalone script: edit the configuration below on the destination machine.
# No dependency on the author's environment.json, runtime overlay or Git branch.
#
# Source: perf/wxh_dsv41_decode_optimization, rebased revision 38f7f2a81.
# Set XLLM_PATH to the executable freshly built from that revision.
# Rebuild xllm after updating: the Engram/packed-input fix includes C++ changes.
# Install the matching xllm_ops and source the matching CANN environment.
#
# P: DP4/TP4/EP16; D: DP8/TP2/EP16.
# Both containers must use the same image and source.
# Use this run's isolated etcd namespace and send requests to the router.
set -euo pipefail
export TCMALLOC_SKIP_MMAP=1

SVM_GUARD_LIB=/opt/xllm/diagnostics/ascend_svm_guard_v2.so
[[ -r "$SVM_GUARD_LIB" ]] || { echo "Missing SVM address guard: $SVM_GUARD_LIB" >&2; exit 1; }

# ---- Deployment configuration: edit for the colleague's actual containers ----
XLLM_ROOT="${XLLM_ROOT:-/opt/xllm}"
XLLM_PATH="${XLLM_PATH:-$XLLM_ROOT/build/lib.linux-aarch64-cpython-312/xllm/xllm}"
MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V4.1-Flash-1017-w8a8}"
MODEL_ID="${MODEL_ID:-DeepSeek-V4.1-Flash-w8a8}"
ATB_ENV="${ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
# xllm_ops vendors installed in this CANN OPP. Use packages built from xllm_ops;
# do not inject old private dsv41/customize packages or vendor lib directories.
OPS_VENDOR_NAMES="${OPS_VENDOR_NAMES:-custom_xllm_math custom_transformer}"

LOCAL_IP="${LOCAL_IP:-192.0.2.20}"
ETCD_ADDR="${ETCD_ADDR:-192.0.2.10:12389}"
ETCD_NAMESPACE="${ETCD_NAMESPACE:-xllm-pd}"
MASTER_PORT="${MASTER_PORT:-40000}"
BASE_PORT="${BASE_PORT:-28104}"
HCCL_BASE_PORT="${HCCL_BASE_PORT:-42000}"
TRANSFER_BASE_PORT="${TRANSFER_BASE_PORT:-920}"
DISAGG_PD_PORT="${DISAGG_PD_PORT:-7777}"
SOCKET_IFNAME="${SOCKET_IFNAME:-bond0}"
INSTANCE_ROLE=DECODE
RANKS=16
DP_SIZE=8
EP_SIZE=16
CP_SIZE=1

# xLLM token budget is GLOBAL: P=4*8192, D=8*512.
# Sequence budget supports the concurrency sweep through 64 clients.
MAX_SEQS_PER_BATCH=64
MAX_TOKENS_PER_BATCH=4096
PREFILL_CHUNK=8192
MAX_MEMORY_UTILIZATION=0.85
MAX_CACHE_SIZE=8589934592
CACHE_ROOT="${CACHE_ROOT:-/var/tmp/xllm-cache}"
LOG_ROOT="${LOG_ROOT:-$XLLM_ROOT/log/dsv41_pd/$INSTANCE_ROLE}"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$LOG_ROOT/${TS}_$$"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/launcher.log") 2>&1

# ---- Environment: CANN + installed xllm_ops only ----
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
unset ASCEND_CUSTOM_OPP_PATH DSV41_OPS_ROOT HCCL_OP_EXPANSION_MODE
unset XLLM_SMLA_ACCEPT_NONMAINLINE XLLM_V41_DSPARK_DRAFT_GRAPH
unset DSV41_PROFILE_RAW_ONLY
set +u
source "$CANN_ENV"
source "$ATB_ENV"
set -u
PY_SITE="${PY_SITE:-$($PYTHON_BIN -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')}"
TOOLKIT="${TOOLKIT:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
custom_opp=""
read -r -a OPS_VENDORS <<< "$OPS_VENDOR_NAMES"
for vendor in "${OPS_VENDORS[@]}"; do
    custom_opp="${custom_opp:+$custom_opp:}$ASCEND_OPP_PATH/vendors/$vendor"
done
export ASCEND_CUSTOM_OPP_PATH="$custom_opp"
export PYTHONPATH="$XLLM_ROOT:$PY_SITE:$TOOLKIT/python/site-packages:$ASCEND_OPP_PATH/built-in/op_impl/ai_core/tbe"
export LD_LIBRARY_PATH="$(dirname "$XLLM_PATH"):$PY_SITE/torch/lib:$PY_SITE/torch_npu/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=123
export ASCEND_CACHE_PATH="$CACHE_ROOT/ascend_cache"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton_cache"
export TORCH_EXTENSIONS_DIR="$CACHE_ROOT/torch_extensions"
mkdir -p "$ASCEND_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False NPU_MEMORY_FRACTION=0.96
export ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE=3 ATB_WORKSPACE_MEM_ALLOC_GLOBAL=1
export OMP_NUM_THREADS=12 TASK_QUEUE_ENABLE=0 FLA_NPU_DISABLE_PTH=1
# Pin KV transfer to device RoCE: the default HCCS path fails across P/D.
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":"roce:device"}'
export HCCL_CONNECT_TIMEOUT=7200 INF_NAN_MODE_ENABLE=0 INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_SOCKET_IFNAME="$SOCKET_IFNAME" GLOO_SOCKET_IFNAME="$SOCKET_IFNAME" TP_SOCKET_IFNAME="$SOCKET_IFNAME"
export HCCL_IF_IP="$LOCAL_IP" HCCL_IF_BASE_PORT="$HCCL_BASE_PORT"
export HCCL_BUFFSIZE=512 HCCL_BUFFSIZE_EP=512
export MASTER_ADDR="$LOCAL_IP" MASTER_PORT
unset LCCL_DETERMINISTIC HCCL_DETERMINISTIC ATB_MATMUL_SHUFFLE_K_ENABLE
ulimit -c 0

# No branch/IP/NPU-occupancy assertions and no automatic process cleanup.
# Ensure devices/ports are available before running. /etc/hccn.conf must be
# accessible inside both containers for the PD transfer backend.
echo "role=$INSTANCE_ROLE world=$RANKS dp=$DP_SIZE tp=$((RANKS / DP_SIZE)) ep=$EP_SIZE"
echo "binary=$XLLM_PATH model=$MODEL_PATH etcd=$ETCD_ADDR"
echo "logs=$LOG_DIR"
echo "ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH"
printf 'rank\tpid\tpgid\n' > "$LOG_DIR/pids.tsv"
cd "$XLLM_ROOT"
for ((rank = 0; rank < RANKS; rank++)); do
    args=(
        --model="$MODEL_PATH"
        --model_id="$MODEL_ID"
        --model_impl=python
        --python_model_path="$XLLM_ROOT"
        --tool_call_parser=deepseekv41
        --reasoning_parser=deepseek-v4
        --port="$((BASE_PORT + rank))"
        --node_rank="$rank"
        --nnodes="$RANKS"
        --master_node_addr="$LOCAL_IP:$MASTER_PORT"
        --etcd_addr="$ETCD_ADDR"
        --etcd_namespace="$ETCD_NAMESPACE"
        --communication_backend=hccl
        --dp_size="$DP_SIZE"
        --ep_size="$EP_SIZE"
        --cp_size="$CP_SIZE"
        --max_seqs_per_batch="$MAX_SEQS_PER_BATCH"
        --max_tokens_per_batch="$MAX_TOKENS_PER_BATCH"
        --max_tokens_per_chunk_for_prefill="$PREFILL_CHUNK"
        --enable_chunked_prefill=true
        --enable_schedule_overlap=true
        --enable_prefix_cache=false
        --max_memory_utilization="$MAX_MEMORY_UTILIZATION"
        --max_cache_size="$MAX_CACHE_SIZE"
        --block_size=128
        --engram_config='{"cpu_offload":true,"dp_shared_memory":false}'
        --bthread_concurrency=8
        --num_threads=8
        --enable_graph=true
        --enable_graph_aux_hidden_states=true
        --enable_fused_mc2=1
        --draft_model="$MODEL_PATH"
        --speculative_algorithm=DSpark
        --num_speculative_tokens=5
        --draft_sampling_mode=greedy
        --enable_dsa_cp=true
        --enable_flashcomm1=true
        --flashcomm1_min_prefill_tokens=128
        --expert_parallel_degree=2
        --enable_mega_moe=true
        --enable_swa_bounded_replay=true
        --random_seed=123
        --enable_disagg_pd=true
        --instance_role="$INSTANCE_ROLE"
        --transfer_listen_port="$((TRANSFER_BASE_PORT + rank))"
        --disagg_pd_port="$DISAGG_PD_PORT"
        --enable_online_profile="${ENABLE_ONLINE_PROFILE:-false}"
        --profile_dir="${PROFILE_DIR:-$LOG_ROOT/profiles}"
    )
    # Retain the exact command and PID ownership for reproduction and cleanup.
    printf '%q ' "$XLLM_PATH" "${args[@]}" > "$LOG_DIR/rank_${rank}.command"
    printf '\n' >> "$LOG_DIR/rank_${rank}.command"
    nohup setsid env LD_PRELOAD=/opt/xllm/diagnostics/ascend_svm_guard_v2.so:/usr/lib64/libc.so.6 ASCEND_RT_VISIBLE_DEVICES="$rank" "$XLLM_PATH" "${args[@]}" \
        > "$LOG_DIR/rank_${rank}.log" 2>&1 < /dev/null &
    pid=$!
    printf '%s\t%s\t%s\n' "$rank" "$pid" "$pid" >> "$LOG_DIR/pids.tsv"
    echo "rank=$rank pid=$pid device=$rank port=$((BASE_PORT + rank))"
    sleep 0.5
done

echo "All ranks launched; startup/model warmup may still be in progress."
echo "Rank0 models: curl --noproxy '*' http://$LOCAL_IP:$BASE_PORT/v1/models"
echo "Rank0 log: $LOG_DIR/rank_0.log"
echo "PID/PGID manifest: $LOG_DIR/pids.tsv"
echo "Send test requests through the xLLM Service endpoint configured separately."
echo "Stop only verified process groups listed in this run's pids.tsv; no global pkill."
```

</details>

### 5.2 启动与服务验证

在对应节点容器内运行脚本；服务发现、COORDINATOR 与 ROUTER 需事先配置，并与引擎使用相同 etcd 与 namespace。以下为脱敏示例，不会启动现有节点。

```bash
bash /opt/xllm/scripts/start_prefill.sh  # P 节点
bash /opt/xllm/scripts/start_decode.sh  # D 节点
curl --noproxy '*' http://192.0.2.10:38200/readyz
curl --noproxy '*' http://192.0.2.10:38200/v1/models
```

### 5.3 LLM_test 测试工具

LLM_test 用于服务功能、性能与精度评测，可对接部署后的 xLLM 服务入口，并通过 EvalScope 运行 GPQA Diamond 等精度测试。

GitHub 仓库：[LMxyzptlk/LLM_test](https://github.com/LMxyzptlk/LLM_test)。测试配置、依赖与命令说明见仓库 README。

<a id="functional"></a>

## 6 功能验证

### 6.1 文本请求

xLLM 通过统一入口暴露聊天补全接口。参考请求使用 `/v1/chat/completions`，模型标识为 `DeepSeek-V4.1-Flash-w8a8`。下面用环境变量表示服务地址，避免将某台机器地址固化为接口约定。

```bash
export XLLM_BASE_URL=http://<router-host>:<http-port>
curl "$XLLM_BASE_URL/v1/chat/completions"   -H 'Content-Type: application/json'   -d '{"model":"DeepSeek-V4.1-Flash-w8a8","messages":[{"role":"user","content":"请简要介绍一下你自己。"}],"temperature":0,"max_tokens":128}'
```

链路验证关注 HTTP 返回状态、choices 内容、终止原因及各 rank 的运行状态。本次恢复验证中，32 个短请求均返回 HTTP 200；etcd 升级后的另一组 8 并发请求同样全部返回 HTTP 200。这些结果证明了对应测试条件下的基本可用性。

### 6.2 其他功能

当前验收聚焦文本推理。图像输入、工具调用与推理解析等功能需要单独设计验证样例，不能由模型本身的能力或参考框架的支持范围推导出 xLLM 的验收结论。

<a id="accuracy"></a>

## 7 精度评估

通过评测节点上的 LLM_test / EvalScope 调用 xLLM 服务，评测 GPQA-Diamond。以下结果来自用户提供的 2026-11-11 完整评测日志，完成时间为 11:49:58。

| Model | Dataset | Metric | Subset | Num | Score |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-V4.1-Flash-w8a8 | GPQA-Diamond | Accuracy ↑ | default | 198 | 92.9% |

服务模型 ID 沿用 `DeepSeek-V4.1-Flash-w8a8`，实际权重为 DeepSeek-V4.1-Flash-1017 W8A8。准确率与下方生成吞吐是不同指标；DSpark 接受率也不能替代 Accuracy。

### 7.1 评测配置

| 配置项 | 值 |
| --- | --- |
| 评测工具 | LLM_test / EvalScope |
| 数据集 | gpqa_diamond |
| 并发题目数 | 8（原指南记录） |
| temperature / top_p | 1.0 / 0.95（原指南记录） |
| 最大输出 token | 130000（原指南记录） |
| 客户端超时 / 重试 | 3600 秒 / 2（原指南记录） |
| 答案处理 | 按原指南过滤 </think> 及之前内容，再按评测规则提取答案 |

报告片段确认了 198 题及最终得分；以上采样配置继承原指南，未在本次日志片段中重新验证。片段未给出单独的请求失败数、重试次数及 judge 配置，不据此补填为零。

<a id="performance"></a>

## 8 性能评估

### 8.1 测试条件

xLLM，双机 A3，1×1P + 1×1D（EP16），codingService + DeepSeek-V4.1-Flash-1017 W8A8 权重。固定输入 16384、输出 1024 token，客户端并发从 1 扫描至 64；pfx=None，rr=0。数据来自用户提供的性能结果，空白数据集名称与采信率 / 接受长度未作推断。

### 8.2 延迟与吞吐

所有延迟为平均值。表格可横向滚动，字段顺序已从粘贴时错位的行中还原，数值保持原始记录。

| 客户端并发 | 输入 token | 输出 token | pfx | E2EL (ms) | TTFT (ms) | TPOT (ms) | ITL (ms) | 平均输出 token 吞吐 (token/s) | 总吞吐 (token/s) | 请求吞吐 (req/s) | 请求数 | rr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 16384 | 1024 | None | 7827.2 | 1014.5 | 6.7 | 39.4 | 130.8258 | 2223.8559 | 0.1277 | 4 | 0 |
| 4 | 16384 | 1024 | None | 8828.9 | 1344.1 | 7.3 | 43.1 | 116.114 | 7687.6359 | 0.4416 | 16 | 0 |
| 8 | 16384 | 1024 | None | 9454.1 | 1587.8 | 7.7 | 45.2 | 108.6 | 14219.051 | 0.8171 | 32 | 0 |
| 16 | 16384 | 1024 | None | 10583 | 1963.6 | 8.4 | 49.7 | 97.5723 | 24613.0023 | 1.4145 | 64 | 0 |
| 32 | 16384 | 1024 | None | 13059.6 | 3443.4 | 9.4 | 55.4 | 79.9842 | 38616.6722 | 2.2196 | 128 | 0 |
| 64 | 16384 | 1024 | None | 19675.7 | 8718.1 | 10.7 | 63.1 | 53.4469 | 51470.6345 | 2.9576 | 256 | 0 |

并发 64 时总吞吐为 **51470.6345 token/s**，请求吞吐为 **2.9576 req/s**；并发 1 时平均 TTFT 为 **1014.5 ms**，TPOT 为 **6.7 ms**。

<a id="faq"></a>

## 9 常见问题


<details>
<summary>P/D 分离与 COORDINATOR / ROUTER 有什么关系？</summary>

P 与 D 划分模型执行阶段；COORDINATOR 与 ROUTER 划分控制面职责。两者共同构成服务链路，角色名称不能互相替代。

</details>


<details>
<summary>推测解码接受率为什么不能作为模型精度？</summary>

接受率反映 draft 提案被验证路径采纳的比例；模型精度来自数据集评分。两类指标回答不同问题，需要分别记录。

</details>


<details>
<summary>更换 etcd 服务端能解决引擎里的 Go / SVM 冲突吗？</summary>

服务端版本与引擎内 etcd wrapper 的 Go runtime 是独立依赖。本次映射冲突发生在引擎进程的地址空间，升级远端 etcd 服务端不会自动改变该 runtime。

</details>


<details>
<summary>EOF 或延后清理告警是否能直接确定首因？</summary>

EOF 可能由远端 worker 先退出引起；延后清理也可能发生在传输回调尚未退出时。归因需结合最早的异常、对应 rank 和底层驱动日志，单条告警不足以证明端口冲突或传输失败。

</details>


---
title: "编译与运行"
---
<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

## 准备依赖

使用 Linux 开发环境，准备 CMake 3.26 或更新版本、支持 C++20 的编译器、Rust/Cargo、安装了 PyTorch 的 Python、Git 及依赖所需的原生构建工具。Ascend 引擎环境参考[快速开始](/zh/getting_started/quick_start/)准备兼容的 xLLM/CANN 环境。etcd 服务端需从[官方发行版](https://github.com/etcd-io/etcd/releases)单独安装。

service 通过 vcpkg 管理 Boost、gRPC、Protobuf、OpenSSL 和 ZeroMQ。CMake 会检测 PyTorch 的 C++ ABI，构建时需要保持环境一致。

## 编译 service

```bash
git clone https://github.com/xLLM-AI/xllm.git
cd xllm
git submodule update --init third_party/brpc third_party/cpprestsdk third_party/etcd_cpp_apiv3 \
    third_party/minja third_party/sentencepiece third_party/smhasher third_party/xxHash
cd xllm-service
cmake -S . -B build
cmake --build build --target xllm_master_serving --parallel 8
```

复用 vcpkg 时若缺少 Boost locale/interprocess 头文件，使用与架构对应的 triplet（`arm64-linux` 或 `x64-linux`）修复相关包，再执行 CMake。不要复用不同架构或 ABI 的 vcpkg 构建产物。

## 运行 service 测试

在 `xllm-service/` 下使用 Ninja 配置独立的测试构建目录。`tests/all` 目标构建 service 自身的测试程序。

```bash
cmake -S . -B build-tests -G Ninja -DBUILD_TESTING=ON
cmake --build build-tests --target tests/all --parallel 8
ctest --test-dir build-tests/tests --output-on-failure
```

## 启动 etcd

在独立终端运行。下列回环地址仅用于单机示例；多机部署需改成所有参与进程均可访问的地址。

```bash
/path/to/etcd --name=default --data-dir=/path/to/etcd-data \
  --listen-client-urls=http://127.0.0.1:2379 \
  --advertise-client-urls=http://127.0.0.1:2379 \
  --listen-peer-urls=http://127.0.0.1:2380 \
  --initial-advertise-peer-urls=http://127.0.0.1:2380 \
  --initial-cluster=default=http://127.0.0.1:2380
```

## 启动 service

在 `xllm-service/` 目录运行 HTTP/RPC 合一入口：

```bash
./build/xllm_service/xllm_master_serving \
  --etcd_addr=127.0.0.1:2379 \
  --etcd_namespace=demo \
  --http_server_port=8888 \
  --rpc_server_port=8889 \
  --load_balance_policy=RR --block_size=128 \
  --tokenizer_path=/path/to/Qwen3.8-27B
```

`tokenizer_path` 应包含与引擎模型一致的 tokenizer 配置。HTTP 接收客户端请求，RPC 与引擎交互。完整实例组注册前，HTTP 端口可能尚未监听。引擎必须能够访问 RPC 端口；PD 模式下，Decode 通过该端口返回首 token 及后续生成结果。

## 启动引擎

P/D 分离部署请按 [Qwen3.8-27B 图文对话示例](/zh/features/disagg_pd/)启动一组四卡 Prefill 和一组四卡 Decode，再通过此网关发送一张现场生成的图片和一个问题。

若使用同一实例完成 Prefill 和 Decode，按[启动 xLLM](/zh/getting_started/launch_xllm/)启动模型，并追加 `--enable_service_routing=true --instance_role=DEFAULT --etcd_addr=127.0.0.1:2379 --etcd_namespace=demo`。启动更多 DEFAULT 实例时，为每个实例分配独立的设备和端口。

## 发送请求

实例组注册后，用 `curl -fsS http://127.0.0.1:8888/v1/models` 确认模型 ID。按[图文请求示例](/zh/features/disagg_pd/#通过网关发送图文请求)向此网关发送一张现场生成的红色 PNG 图片，让 Qwen3.8-27B 回答图片的颜色。

网关和直连 xLLM 使用相同的推理文本字段。非流式响应使用 `message.reasoning`，流式响应使用 `delta.reasoning`。下一轮请求可以把返回的 assistant 消息直接加入 `messages`。

## 常用 service 参数

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `server_host` | 空 | HTTP 与 RPC 共用的监听地址 |
| `http_server_port` / `rpc_server_port` | 8888 / 8889 | 客户端入口与引擎交互端口 |
| `http_server_num_threads` / `rpc_server_num_threads` | 32 / 32 | 监听线程数 |
| `http_server_max_concurrency` / `rpc_server_max_concurrency` | 128 / 128 | 请求并发上限 |
| `http_server_idle_timeout_s` / `rpc_server_idle_timeout_s` | -1 / -1 | 空闲连接超时；-1 表示不启用 |
| `etcd_namespace` | 空 | 隔离注册与协调信息 |
| `load_balance_policy` | RR | 调度策略 |

缓存感知路由的配置参见 [KV events 与 CAR](/zh/xllm_service/kv_events/)。

启动 service 时设置 `ENABLE_XLLM_DEBUG_LOG=1` 可启用调试日志。

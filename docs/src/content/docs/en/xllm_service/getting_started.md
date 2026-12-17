---
title: "Build and run"
---
<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

## Install a prebuilt wheel

On the Linux gateway host, use Python 3.10 or later and a wheel compatible with the CPU architecture, glibc and libstdc++. Use the same xLLM release as the engine. The gateway runs without the xLLM engine package, PyTorch or a device SDK.

```bash
python -m pip install /path/to/xllm_service-*.whl
```

Install the etcd server separately from the [official releases](https://github.com/etcd-io/etcd/releases), then skip to [Start etcd](#start-etcd). The gateway also needs a directory containing the model's tokenizer configuration.

## Build from source

### Prepare dependencies

Build service in a Linux development environment with CMake 3.27 or later, a compiler supporting C++20, Rust/Cargo, Python with PyTorch, Git and the native build tools required by its dependencies. For Ascend engines, prepare the compatible xLLM/CANN environment using [Quick start](/en/getting_started/quick_start/). Install the etcd server separately using the [official releases](https://github.com/etcd-io/etcd/releases).

The development image includes the synchronous etcd C++ client under `/opt/xllm/etcd`. On an older image or a custom Linux installation, set `VCPKG_ROOT` to a bootstrapped vcpkg checkout and run `bash docker/install_etcd_cpp.sh` from the xLLM repository root before configuring Service.

For a user-local installation, set `ETCD_CPP_INSTALL_PREFIX` to a writable directory before running the script. Add that directory to `CMAKE_PREFIX_PATH` when configuring Service.

### Build the standalone wheel

Build from a full xLLM checkout with `setuptools>=77.0.3` and `wheel` installed. Set `MAX_JOBS` to change the default of eight parallel build jobs.

```bash
git clone https://github.com/xLLM-AI/xllm.git
cd xllm/xllm-service
python setup.py bdist_wheel
bash tests/test_wheel.sh dist/xllm_service-*.whl
```

The test script installs the wheel offline in a temporary virtual environment and runs the CLI. To build and install directly into the current Python environment, run `python setup.py install`.

### Build the executable directly

For a local binary, run these commands from `xllm-service/`.

```bash
cmake -S . -B build
cmake --build build --target xllm_master_serving --parallel 8
```

## Run the service tests

From `xllm-service/`, configure a Ninja build with tests enabled. The `tests/all` target builds the service's test binaries.

```bash
cmake -S . -B build-tests -G Ninja -DBUILD_TESTING=ON
cmake --build build-tests --target tests/all --parallel 8
ctest --test-dir build-tests/tests --output-on-failure
```

## Start etcd

Run the following in a separate terminal. The loopback addresses below describe a single-host example; for multiple hosts, use addresses reachable by every participant.

```bash
/path/to/etcd --name=default --data-dir=/path/to/etcd-data \
  --listen-client-urls=http://127.0.0.1:2379 \
  --advertise-client-urls=http://127.0.0.1:2379 \
  --listen-peer-urls=http://127.0.0.1:2380 \
  --initial-advertise-peer-urls=http://127.0.0.1:2380 \
  --initial-cluster=default=http://127.0.0.1:2380
```

## Start service

The gateway hostname must resolve to a non-loopback IPv4 address reachable from the engine. After installing the wheel, run `xllm-service` to start both HTTP and RPC. For a direct CMake build, run the same command from `xllm-service/` with `./build/xllm_service/xllm_master_serving` in place of `xllm-service`.

```bash
xllm-service \
  --etcd_addr=127.0.0.1:2379 \
  --etcd_namespace=demo \
  --http_server_port=8888 \
  --rpc_server_port=8889 \
  --load_balance_policy=RR --block_size=128 \
  --tokenizer_path=/path/to/Qwen3.8-27B
```

`tokenizer_path` must contain the tokenizer configuration for the engines' model. HTTP accepts client requests; RPC communicates with engines. The HTTP port may remain closed until a complete instance group registers. Engines must be able to reach the RPC port; in PD mode, Decode returns all generated tokens, including the first, through this port.

## Start engines

For a P/D deployment, follow [the Qwen3.8-27B image chat example](/en/features/disagg_pd/). It starts one four-device Prefill instance and one four-device Decode instance, then sends a generated image and a question through this gateway.

For an instance that performs both phases locally, start your model as described in [Launch xLLM](/en/getting_started/launch_xllm/) and add `--enable_service_routing=true --instance_role=DEFAULT --etcd_addr=127.0.0.1:2379 --etcd_namespace=demo`. Additional DEFAULT instances use separate devices and ports.

## Send a request

Once the group has registered, check the model ID with `curl -fsS http://127.0.0.1:8888/v1/models`. Run the [image and text request](/en/features/disagg_pd/#send-an-image-and-text-through-the-gateway) against this same gateway. It generates a red PNG locally and asks Qwen3.8-27B to identify its color.

The gateway returns parsed reasoning in `message.reasoning` or, when streaming, `delta.reasoning`, just like the direct xLLM endpoint. You can include the returned assistant message in the next request’s `messages`.

## Useful service flags

| Flag | Default | Purpose |
| --- | --- | --- |
| `server_host` | empty | Bind address shared by HTTP and RPC listeners |
| `http_server_port` / `rpc_server_port` | 8888 / 8889 | Client and engine-facing ports |
| `http_server_num_threads` / `rpc_server_num_threads` | 32 / 32 | Listener thread counts |
| `http_server_max_concurrency` / `rpc_server_max_concurrency` | 128 / 128 | Request concurrency limits |
| `http_server_idle_timeout_s` / `rpc_server_idle_timeout_s` | -1 / -1 | Idle connection timeout; -1 disables it |
| `etcd_namespace` | empty | Isolates registration and coordination keys |
| `load_balance_policy` | RR | Scheduling policy |

Set `ENABLE_XLLM_DEBUG_LOG=1` when starting service to enable its debug logs.

For optional cache-aware routing, continue with [KV events and CAR](/en/xllm_service/kv_events/).

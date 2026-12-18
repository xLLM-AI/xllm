/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/transport/worker_transport.h"

#include <glog/logging.h>

#include <chrono>
#include <thread>

#include "core/framework/config/service_config.h"
#include "core/runtime/options.h"
#include "core/transport/rpc_channel.h"
#include "core/transport/shm_channel.h"
#include "core/util/net.h"

namespace xllm {
WorkerTransport::WorkerTransport(const std::string& worker_address,
                                 int32_t rank,
                                 const runtime::Options& options)
    : rpc_(std::make_unique<RpcChannel>()) {
  CHECK(rpc_->init_brpc(worker_address))
      << "Failed to initialize worker transport";
  constexpr std::chrono::seconds kRetryDelay{3};
  bool connected = false;
  for (int remaining = ServiceConfig::get_instance().max_reconnect_count();
       remaining > 0;
       --remaining) {
    connected = rpc_->hello();
    if (connected) {
      break;
    }
    if (remaining > 1) {
      std::this_thread::sleep_for(kRetryDelay);
    }
  }
  CHECK(connected) << "Failed to connect to worker " << rank << " at "
                   << worker_address;
  if (options.enable_shm() &&
      net::extract_ip(options.master_node_addr().value_or("")) ==
          net::extract_ip(worker_address)) {
    shm_ = std::make_unique<ShmChannel>(rank, options);
  }
}

WorkerTransport::~WorkerTransport() = default;

RpcChannel& WorkerTransport::rpc() { return *rpc_; }

void WorkerTransport::execute_model_async(
    const ForwardInput& input,
    folly::Promise<std::optional<RawForwardOutput>>& promise,
    ForwardInputEncoding* encoding) {
  if (!shm_ || !shm_->try_execute(input, promise)) {
    rpc_->execute_model_async(input, promise, encoding);
  }
}

void WorkerTransport::execute_model_async(
    const DiTForwardInput& input,
    folly::Promise<std::optional<RawForwardOutput>>& promise) {
  if (!shm_ || !shm_->try_execute(input, promise)) {
    rpc_->execute_dit_model_async(input, promise);
  }
}

}  // namespace xllm

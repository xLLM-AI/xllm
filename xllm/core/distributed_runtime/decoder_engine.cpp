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

#include "core/distributed_runtime/decoder_engine.h"

#include <glog/logging.h>

#include <chrono>
#include <utility>

#include "core/distributed_runtime/kv_capacity_planner.h"
#include "core/distributed_runtime/worker_step_dispatch.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/util/env_var.h"

namespace xllm {

DecoderEngine::DecoderEngine(const runtime::Options& options,
                             bool use_vlm_transport)
    : options_(options), dp_size_(options.dp_size()) {
  options_.validate_startup();
  CHECK(!options.master_node_addr().value_or("").empty())
      << "Please set --master_node_addr.";
  const auto& devices = options_.devices();
  CHECK(!devices.empty()) << "At least one device is required";
  CHECK(!devices.front().is_cpu()) << "CPU device is not supported";
  for (const auto& device : devices) {
    CHECK_EQ(device.type(), devices.front().type())
        << "All devices should be the same type";
  }

  distributed_worker_manager_ =
      std::make_shared<DistributedWorkerManager>(options);
  worker_clients_ = distributed_worker_manager_->get_worker_clients();
  worker_clients_num_ = static_cast<uint32_t>(worker_clients_.size());
  dp_local_size_ = get_workers_per_dp_rank(worker_clients_num_, dp_size_);
  dp_local_tp_size_ = dp_local_size_ / options_.cp_size();
  forward_input_factory_ =
      std::make_unique<ForwardInputFactory>(ForwardInputFactoryOptions{
          .dp_size = dp_size_,
          .cp_size = static_cast<uint32_t>(options_.cp_size()),
          .input_options = {.kv_split_size = options_.kv_split_size(),
                            .build_execution_batch =
                                ModelConfig::is_python_model_impl(
                                    options_.model_impl()),
                            .enable_json_object_output =
                                options_.enable_json_object_output(),
                            .build_eplb_decode_token_mask =
                                options_.eplb_worker_config().enabled,
                            .use_vlm_transport = use_vlm_transport},
          .max_tokens_per_batch =
              static_cast<int64_t>(options_.max_tokens_per_batch()),
          .enable_graph = options_.enable_graph(),
          .enable_shared_kv_cache_deltas =
              KVCacheConfig::get_instance().enable_shared_kv_cache()});

#if !defined(USE_NPU)
  if (worker_clients_num_ > 1) {
    std::vector<folly::SemiFuture<folly::Unit>> futures;
    futures.reserve(worker_clients_num_);
    for (auto& worker : worker_clients_) {
      futures.emplace_back(worker->process_group_test_async());
    }
    folly::collectAll(futures)
        .within(std::chrono::seconds(
            util::get_process_group_test_timeout_seconds()))
        .get();
  }
#endif
}

bool DecoderEngine::init(MasterStatus master_status) {
  return init(master_status, /*prepare_model=*/{});
}

bool DecoderEngine::init(
    MasterStatus master_status,
    const ModelInitCallback& prepare_model,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator) {
  if (!init_model(master_status, prepare_model)) {
    LOG(ERROR) << "Failed to init model from: " << options_.model_path();
    return false;
  }
  initialize_eplb();
  return allocate_kv_cache(
      estimate_kv_cache_capacity(/*initialize_virtual_memory=*/true),
      std::move(transfer_coordinator));
}

void DecoderEngine::initialize_eplb() {
  eplb_controller_ =
      EplbController::create(args_,
                             static_cast<int32_t>(worker_clients_num_),
                             options_.ep_size(),
                             options_.eplb_controller_config());
  forward_input_factory_->set_eplb_controller(eplb_controller_.get());
}

KVCacheCapacity DecoderEngine::estimate_kv_cache_capacity(
    bool initialize_virtual_memory) {
  return KVCapacityPlanner(args_,
                           options_,
                           dtype_,
                           dp_local_tp_size_,
                           worker_clients_,
                           initial_weight_reservation_bytes_)
      .plan(initialize_virtual_memory);
}

}  // namespace xllm

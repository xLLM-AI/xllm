/* Copyright 2025-2026 The xLLM Authors.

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

#include "remote_worker.h"

#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <chrono>
#include <memory>
#include <optional>
#include <utility>

#include "core/framework/config/service_config.h"
#include "runtime/vlm_forward_params.h"

namespace xllm {

RemoteWorker::RemoteWorker(int32_t global_rank,
                           const std::string& server_address,
                           const torch::Device& d,
                           std::unique_ptr<WorkerTransport> transport)
    : global_rank_(global_rank), device_(d), transport_(std::move(transport)) {
  CHECK(wait_for_server_ready(server_address))
      << "Failed to wait for remote worker server ready: " << server_address
      << ", global_rank: " << global_rank_;
}

bool RemoteWorker::wait_for_server_ready(const std::string& server_address) {
  // Retry until server initialize ready
  int try_count = 0;
  const int sleep_time_second = 3;
  while (try_count <
         ::xllm::ServiceConfig::get_instance().max_reconnect_count()) {
    if (transport_->hello()) {
      LOG(INFO) << "RemoteWorker Hello connected, server_address: "
                << server_address << ", global_rank_: " << global_rank_;
      break;
    } else {
      std::this_thread::sleep_for(std::chrono::seconds(sleep_time_second));
    }

    try_count++;
  }

  if (try_count >=
      ::xllm::ServiceConfig::get_instance().max_reconnect_count()) {
    LOG(ERROR) << "RemoteWorker Hello method failed, global_rank_ is "
               << global_rank_;
    return false;
  }

  return true;
}

void RemoteWorker::get_store_key_layout(proto::StoreKeyLayout* layout) {
  transport_->get_store_key_layout(layout);
}

void RemoteWorker::get_cache_info(uint64_t& cluster_id,
                                  std::string& addr,
                                  uint16_t& port) {
  transport_->get_cache_info(cluster_id, addr, port);
}

bool RemoteWorker::link_cluster(const std::vector<uint64_t>& cluster_ids,
                                const std::vector<std::string>& addrs,
                                const std::vector<uint16_t>& ports) {
  return transport_->link_cluster(cluster_ids, addrs, ports);
}

bool RemoteWorker::unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                                  const std::vector<std::string>& addrs,
                                  const std::vector<uint16_t>& ports) {
  return transport_->unlink_cluster(cluster_ids, addrs, ports);
}

bool RemoteWorker::link_p2p(const std::string& remote_addr) {
  return transport_->link_p2p(remote_addr);
}

bool RemoteWorker::unlink_p2p(const std::string& remote_addr) {
  return transport_->unlink_p2p(remote_addr);
}

bool RemoteWorker::pull_kv_blocks(
    const uint64_t src_cluster_id,
    const std::string& src_addr,
    const std::vector<KVTransferMapping>& mappings) {
  return transport_->pull_kv_blocks(src_cluster_id, src_addr, mappings);
}

folly::SemiFuture<std::tuple<int64_t, int64_t>>
RemoteWorker::estimate_kv_cache_capacity_async() {
  folly::Promise<std::tuple<int64_t, int64_t>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    int64_t available_memory = 0;
    int64_t total_memory = 0;

    transport_->estimate_kv_cache_capacity(available_memory, total_memory);
    std::tuple<int64_t, int64_t> result(available_memory, total_memory);
    promise.setValue(result);
  });
  return future;
}

folly::SemiFuture<std::optional<RawForwardOutput>>
RemoteWorker::step_remote_async(
    const LlmForwardInput& input,
    std::shared_ptr<ForwardInputEncoding> encoding) {
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this,
                        input = input.clone(),
                        encoding = std::move(encoding),
                        promise = std::move(promise)]() mutable {
    transport_->execute_llm_model_async(input, promise, encoding.get());
  });
  return future;
}

folly::SemiFuture<std::optional<RawForwardOutput>>
RemoteWorker::step_remote_async(const DiTForwardInput& input) {
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [this, input = input, promise = std::move(promise)]() mutable {
        transport_->execute_dit_model_async(input, promise);
      });
  return future;
}

folly::SemiFuture<std::optional<RawForwardOutput>>
RemoteWorker::step_remote_async(
    const VlmForwardInput& input,
    std::shared_ptr<ForwardInputEncoding> encoding) {
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this,
                        input = input.clone(),
                        encoding = std::move(encoding),
                        promise = std::move(promise)]() mutable {
    transport_->execute_vlm_model_async(input, promise, encoding.get());
  });
  return future;
}

folly::SemiFuture<folly::Unit> RemoteWorker::process_group_test_async() {
  folly::Promise<folly::Unit> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    transport_->process_group_test();
    promise.setValue();
  });
  return future;
}

folly::SemiFuture<bool> RemoteWorker::init_model_async(
    const std::string& model_weights_path,
    int32_t random_seed,
    MasterStatus master_status) {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this,
                        model_weights_path,
                        random_seed,
                        promise = std::move(promise),
                        master_status]() mutable {
    // call InitModel with callback
    transport_->init_model_async(
        model_weights_path, random_seed, promise, master_status);
  });
  return future;
}

folly::SemiFuture<bool> RemoteWorker::allocate_kv_cache_async(
    const KVCacheShape& kv_cache_shape) {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [this, kv_cache_shape, promise = std::move(promise)]() mutable {
        if (!transport_->allocate_kv_cache(kv_cache_shape)) {
          LOG(ERROR) << "allocate_kv_cache_async failed";
          promise.setValue(false);
        } else {
          promise.setValue(true);
        }
      });
  return future;
}

folly::SemiFuture<bool> RemoteWorker::allocate_kv_cache_with_transfer_async(
    const KVCacheShape& kv_cache_shape) {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [this, kv_cache_shape, promise = std::move(promise)]() mutable {
        if (!transport_->allocate_kv_cache_with_transfer(kv_cache_shape)) {
          LOG(ERROR) << "AllocateKVCacheWithTransfer failed";
          promise.setValue(false);
        } else {
          promise.setValue(true);
        }
      });
  return future;
}

folly::SemiFuture<uint32_t> RemoteWorker::transfer_kv_blocks(
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  folly::Promise<uint32_t> promise;
  auto future = promise.getSemiFuture();
  auto& executor =
      !block_transfer_info.empty() &&
              block_transfer_info.front().transfer_type == TransferType::H2G
          ? store_threadpool_
          : copy_threadpool_;
  executor.schedule([this,
                     block_transfer_info = block_transfer_info,
                     promise = std::move(promise)]() mutable {
    transport_->transfer_kv_blocks(block_transfer_info, promise);
  });
  return future;
}

folly::SemiFuture<bool> RemoteWorker::wait_for_host_writeback(
    uint64_t batch_id) {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  copy_threadpool_.schedule(
      [this, batch_id, promise = std::move(promise)]() mutable {
        promise.setValue(transport_->wait_for_kv_blocks_transfer(
            batch_id, /*writeback=*/true));
      });
  return future;
}

HostRestoreReceipt RemoteWorker::transfer_kv_blocks(
    const uint64_t batch_id,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  folly::Promise<folly::Unit> accepted;
  auto registration = accepted.getSemiFuture();
  folly::Promise<uint32_t> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this,
                        batch_id = batch_id,
                        block_transfer_info = block_transfer_info,
                        accepted = std::move(accepted),
                        promise = std::move(promise)]() mutable {
    // Registration must finish before this queue can submit the matching
    // forward. Device completion waits independently to preserve overlap.
    transport_->transfer_kv_blocks(batch_id, block_transfer_info);
    accepted.setValue(folly::unit);
    const uint32_t block_count =
        static_cast<uint32_t>(block_transfer_info.size());
    copy_threadpool_.schedule([this,
                               batch_id,
                               block_count,
                               promise = std::move(promise)]() mutable {
      CHECK(transport_->wait_for_kv_blocks_transfer(batch_id))
          << "Host KV restore completion could not be confirmed for batch_id="
          << batch_id;
      promise.setValue(block_count);
    });
  });
  return {std::move(registration), std::move(future)};
}

void RemoteWorker::prefetch_from_storage(
    const std::shared_ptr<const StoragePrefetchRequest>& request,
    std::shared_ptr<PrefetchResult> result,
    size_t worker_index) {
  store_threadpool_.schedule(
      [this, request, result = std::move(result), worker_index]() mutable {
        transport_->prefetch_from_storage(
            *request, std::move(result), worker_index);
      });
}

const torch::Device& RemoteWorker::device() const {
  NOT_IMPLEMENTED();
  return device_;
}

folly::SemiFuture<std::optional<RawForwardOutput>>
RemoteWorker::get_last_llm_step_result_async() {
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    transport_->get_last_llm_step_result_async(promise);
  });
  return future;
}

folly::SemiFuture<std::optional<RawForwardOutput>>
RemoteWorker::get_last_vlm_step_result_async() {
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    transport_->get_last_vlm_step_result_async(promise);
  });
  return future;
}

bool RemoteWorker::check_health() { return transport_->check_health(); }

folly::SemiFuture<bool> RemoteWorker::sleep_async(MasterStatus master_status,
                                                  uint64_t transition_id) {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this,
                        promise = std::move(promise),
                        master_status,
                        transition_id]() mutable {
    if (!transport_->sleep(master_status, transition_id)) {
      LOG(ERROR) << "Sleep failed";
      promise.setValue(false);
    } else {
      promise.setValue(true);
    }
  });
  return future;
}

folly::SemiFuture<bool> RemoteWorker::wakeup_async(
    const WakeupOptions& options) {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, options, promise = std::move(promise)]() mutable {
    if (!transport_->wakeup(options)) {
      LOG(ERROR) << "Wakeup failed";
      promise.setValue(false);
    } else {
      promise.setValue(true);
    }
  });
  return future;
}

folly::SemiFuture<bool> RemoteWorker::start_profile_async() {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    if (!transport_->start_profile()) {
      LOG(ERROR) << "StartProfile failed";
      promise.setValue(false);
    } else {
      promise.setValue(true);
    }
  });
  return future;
}

folly::SemiFuture<bool> RemoteWorker::stop_profile_async() {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    if (!transport_->stop_profile()) {
      LOG(ERROR) << "StopProfile failed";
      promise.setValue(false);
    } else {
      promise.setValue(true);
    }
  });
  return future;
}

}  // namespace xllm

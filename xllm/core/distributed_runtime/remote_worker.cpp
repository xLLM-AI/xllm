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

#include <memory>
#include <optional>
#include <utility>

#include "core/transport/rpc_channel.h"
#include "runtime/forward_params.h"

namespace xllm {

RemoteWorker::RemoteWorker(int32_t global_rank,
                           const std::string& server_address,
                           const runtime::Options& options)
    : transport_(server_address, global_rank, options) {}

void RemoteWorker::get_store_key_layout(proto::StoreKeyLayout* layout) {
  transport_.rpc().get_store_key_layout(layout);
}

void RemoteWorker::get_cache_info(uint64_t& cluster_id,
                                  std::string& addr,
                                  uint16_t& port) {
  transport_.rpc().get_cache_info(cluster_id, addr, port);
}

bool RemoteWorker::link_cluster(const std::vector<uint64_t>& cluster_ids,
                                const std::vector<std::string>& addrs,
                                const std::vector<uint16_t>& ports) {
  return transport_.rpc().set_cluster_link(
      cluster_ids, addrs, ports, /*link=*/true);
}

bool RemoteWorker::unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                                  const std::vector<std::string>& addrs,
                                  const std::vector<uint16_t>& ports) {
  return transport_.rpc().set_cluster_link(
      cluster_ids, addrs, ports, /*link=*/false);
}

bool RemoteWorker::link_p2p(const std::string& remote_addr) {
  return transport_.rpc().set_p2p_link(remote_addr, /*link=*/true);
}

bool RemoteWorker::unlink_p2p(const std::string& remote_addr) {
  return transport_.rpc().set_p2p_link(remote_addr, /*link=*/false);
}

bool RemoteWorker::pull_kv_blocks(
    const uint64_t src_cluster_id,
    const std::string& src_addr,
    const std::vector<KVTransferMapping>& mappings) {
  return transport_.rpc().pull_kv_blocks(src_cluster_id, src_addr, mappings);
}

folly::SemiFuture<std::tuple<int64_t, int64_t>>
RemoteWorker::estimate_kv_cache_capacity_async() {
  folly::Promise<std::tuple<int64_t, int64_t>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    int64_t available_memory = 0;
    int64_t total_memory = 0;

    transport_.rpc().estimate_kv_cache_capacity(available_memory, total_memory);
    std::tuple<int64_t, int64_t> result(available_memory, total_memory);
    promise.setValue(result);
  });
  return future;
}

folly::SemiFuture<std::optional<RawForwardOutput>>
RemoteWorker::step_remote_async(
    const ForwardInput& input,
    std::shared_ptr<ForwardInputEncoding> encoding) {
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this,
                        input = input.clone(),
                        encoding = std::move(encoding),
                        promise = std::move(promise)]() mutable {
    transport_.execute_model_async(input, promise, encoding.get());
  });
  return future;
}

folly::SemiFuture<std::optional<RawForwardOutput>>
RemoteWorker::step_remote_async(const DiTForwardInput& input) {
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [this, input = input, promise = std::move(promise)]() mutable {
        transport_.execute_model_async(input, promise);
      });
  return future;
}

folly::SemiFuture<folly::Unit> RemoteWorker::warmup_process_group_async() {
  folly::Promise<folly::Unit> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    transport_.rpc().warmup_process_group();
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
    transport_.rpc().init_model_async(
        model_weights_path, random_seed, promise, master_status);
  });
  return future;
}

template <typename Operation>
folly::SemiFuture<bool> RemoteWorker::schedule_rpc(Operation operation) {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [operation = std::move(operation),
       promise = std::move(promise)]() mutable { promise.setWith(operation); });
  return future;
}

folly::SemiFuture<bool> RemoteWorker::allocate_kv_cache_async(
    const KVCacheShape& kv_cache_shape) {
  return schedule_rpc([this, kv_cache_shape] {
    return transport_.rpc().allocate_kv_cache(kv_cache_shape,
                                              /*with_transfer=*/false);
  });
}

folly::SemiFuture<bool> RemoteWorker::allocate_kv_cache_with_transfer_async(
    const KVCacheShape& kv_cache_shape) {
  return schedule_rpc([this, kv_cache_shape] {
    return transport_.rpc().allocate_kv_cache(kv_cache_shape,
                                              /*with_transfer=*/true);
  });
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
    transport_.rpc().transfer_kv_blocks(block_transfer_info, promise);
  });
  return future;
}

folly::SemiFuture<bool> RemoteWorker::wait_for_host_writeback(
    uint64_t batch_id) {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  copy_threadpool_.schedule(
      [this, batch_id, promise = std::move(promise)]() mutable {
        promise.setValue(transport_.rpc().wait_for_kv_blocks_transfer(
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
    transport_.rpc().transfer_kv_blocks(batch_id, block_transfer_info);
    accepted.setValue(folly::unit);
    const uint32_t block_count =
        static_cast<uint32_t>(block_transfer_info.size());
    copy_threadpool_.schedule([this,
                               batch_id,
                               block_count,
                               promise = std::move(promise)]() mutable {
      CHECK(transport_.rpc().wait_for_kv_blocks_transfer(batch_id))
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
        transport_.rpc().prefetch_from_storage(
            *request, std::move(result), worker_index);
      });
}

folly::SemiFuture<std::optional<RawForwardOutput>>
RemoteWorker::get_last_llm_step_result_async() {
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    transport_.rpc().get_last_llm_step_result_async(promise);
  });
  return future;
}

folly::SemiFuture<std::optional<RawForwardOutput>>
RemoteWorker::get_last_vlm_step_result_async() {
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    transport_.rpc().get_last_vlm_step_result_async(promise);
  });
  return future;
}

bool RemoteWorker::check_health() { return transport_.rpc().check_health(); }

folly::SemiFuture<bool> RemoteWorker::sleep_async(MasterStatus master_status,
                                                  uint64_t transition_id) {
  return schedule_rpc([this, master_status, transition_id] {
    return transport_.rpc().sleep(master_status, transition_id);
  });
}

folly::SemiFuture<bool> RemoteWorker::wakeup_async(
    const WakeupOptions& options) {
  return schedule_rpc(
      [this, options] { return transport_.rpc().wakeup(options); });
}

folly::SemiFuture<bool> RemoteWorker::start_profile_async() {
  return schedule_rpc(
      [this] { return transport_.rpc().set_profile(/*is_start=*/true); });
}

folly::SemiFuture<bool> RemoteWorker::stop_profile_async() {
  return schedule_rpc(
      [this] { return transport_.rpc().set_profile(/*is_start=*/false); });
}

}  // namespace xllm

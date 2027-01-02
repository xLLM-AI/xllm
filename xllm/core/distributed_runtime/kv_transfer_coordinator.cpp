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

#include "core/distributed_runtime/kv_transfer_coordinator.h"

#include <glog/logging.h>

#include <cstddef>
#include <utility>

#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/runtime/worker_client.h"

namespace xllm {

KVTransferCoordinator::KVTransferCoordinator(
    Options options,
    std::shared_ptr<const DistributedWorkerManager> distributed_worker_manager)
    : options_(std::move(options)),
      distributed_worker_manager_(std::move(distributed_worker_manager)) {
  CHECK(distributed_worker_manager_ != nullptr);
}

bool KVTransferCoordinator::pull_kv_blocks(
    int32_t src_dp_size,
    int32_t src_dp_rank,
    const std::vector<uint64_t>& src_cluster_ids,
    const std::vector<std::string>& src_addrs,
    int32_t dst_dp_rank,
    const std::vector<KVTransferMapping>& mappings) {
  if (src_addrs.size() != src_cluster_ids.size()) {
    LOG(ERROR) << "Source cache endpoint counts do not match.";
    return false;
  }
  if (src_dp_size != distributed_worker_manager_->dp_size() ||
      src_cluster_ids.size() != distributed_worker_manager_->num_workers() ||
      src_cluster_ids.empty() || src_dp_rank < 0 ||
      src_dp_rank >= src_dp_size || dst_dp_rank < 0 ||
      dst_dp_rank >= src_dp_size) {
    LOG(ERROR) << "Invalid or heterogeneous topology for KV cache PULL.";
    return false;
  }

  bool success = true;
  const auto workers = distributed_worker_manager_->get_dp_workers(dst_dp_rank);
  const size_t begin = src_dp_rank * workers.size();
  for (size_t i = 0; i < workers.size(); ++i) {
    const auto rank = begin + i;
    success &= workers[i]->pull_kv_blocks(
        src_cluster_ids[rank], src_addrs[rank], mappings);
  }
  return success;
}

std::vector<folly::SemiFuture<uint32_t>>
KVTransferCoordinator::transfer_kv_blocks(
    uint32_t dp_rank,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  const auto workers = distributed_worker_manager_->get_dp_workers(dp_rank);

  std::vector<folly::SemiFuture<uint32_t>> futures;
  futures.reserve(workers.size());
  for (const auto& worker : workers) {
    futures.emplace_back(worker->transfer_kv_blocks(block_transfer_info));
  }
  return futures;
}

std::vector<folly::SemiFuture<uint32_t>>
KVTransferCoordinator::transfer_kv_blocks(
    uint32_t dp_rank,
    uint64_t batch_id,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  const auto workers = distributed_worker_manager_->get_dp_workers(dp_rank);
  std::vector<folly::SemiFuture<folly::Unit>> registrations;
  std::vector<folly::SemiFuture<uint32_t>> futures;
  registrations.reserve(workers.size());
  futures.reserve(workers.size());
  for (const auto& worker : workers) {
    auto receipt = worker->transfer_kv_blocks(batch_id, block_transfer_info);
    registrations.emplace_back(std::move(receipt.accepted));
    futures.emplace_back(std::move(receipt.completed));
  }
  // The batch may start after the last rank accepts it. Layer ordering and
  // final publication use separate device completion signals.
  for (auto& registration : registrations) {
    std::move(registration).get();
  }
  return futures;
}

std::vector<folly::SemiFuture<bool>>
KVTransferCoordinator::wait_for_host_writeback(uint32_t dp_rank,
                                               uint64_t batch_id) {
  const auto workers = distributed_worker_manager_->get_dp_workers(dp_rank);
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(workers.size());
  for (const auto& worker : workers) {
    futures.emplace_back(worker->wait_for_host_writeback(batch_id));
  }
  return futures;
}

void KVTransferCoordinator::prefetch_from_storage(
    uint32_t dp_rank,
    std::shared_ptr<const StoragePrefetchRequest> request,
    PrefetchResult::StopPredicate stop_requested,
    PrefetchResult::DoneCallback done) {
  CHECK(request != nullptr);
  const auto workers = distributed_worker_manager_->get_dp_workers(dp_rank);
  const int64_t timeout_ms =
      options_.prefetch_timeout_ms == 0
          ? -1
          : static_cast<int64_t>(options_.prefetch_timeout_ms);
  // A leased prefix has already been fetched into the service's L1.
  // Retrieve the selected pages and terminal state in one Worker batch.
  const size_t batch_size = request->transfer_infos.front().store_prefix
                                ? request->unit_count()
                                : options_.prefetch_batch_size;
  auto result = std::make_shared<PrefetchResult>(workers.size(),
                                                 *request,
                                                 batch_size,
                                                 timeout_ms,
                                                 std::move(stop_requested),
                                                 std::move(done));
  for (size_t local_rank = 0; local_rank < workers.size(); ++local_rank) {
    workers[local_rank]->prefetch_from_storage(request, result, local_rank);
  }
}

}  // namespace xllm

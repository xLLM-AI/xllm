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

#include <algorithm>
#include <cstddef>
#include <utility>

#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/distributed_runtime/kv_transfer_topology.h"
#include "core/kv_cache/transfer/kv_cache_store.h"
#include "core/runtime/options.h"
#include "core/util/threadpool.h"
#include "kv_cache.pb.h"

namespace xllm {
namespace {

// A logical block may require multiple model domains and TP/KV shards.
// Query their metadata together, independently of Worker data transfer batches.
StoreKeyHits lookup_blocks(
    const std::map<BlockType, std::set<std::string>>& prefixes,
    const std::vector<BlockTransferInfo>& blocks,
    KVStoreMetadata& backend) {
  std::vector<std::string> keys;
  std::vector<size_t> offsets{0};
  offsets.reserve(blocks.size() + 1);
  for (const auto& block : blocks) {
    const auto entries = prefixes.find(block.block_type);
    if (entries != prefixes.end()) {
      for (const auto& prefix : entries->second) {
        keys.emplace_back(make_store_object_key(prefix, block));
      }
    }
    offsets.push_back(keys.size());
  }
  std::vector<uint8_t> present(blocks.size(), 0);
  if (keys.empty()) return present;
  auto hits = backend.exists(keys);
  if (!hits.hasValue()) {
    return hits;
  }
  for (size_t i = 0; i < blocks.size(); ++i) {
    const auto first = hits->begin() + offsets[i];
    const auto last = hits->begin() + offsets[i + 1];
    present[i] = first != last && std::all_of(first, last, [](int status) {
                   return status == 1;
                 });
  }
  return present;
}

}  // namespace

KVTransferCoordinator::KVTransferCoordinator(
    Options options,
    std::shared_ptr<DistributedWorkerManager> distributed_worker_manager)
    : options_(std::move(options)),
      distributed_worker_manager_(std::move(distributed_worker_manager)) {
  CHECK_GT(options_.dp_size, 0);
  CHECK(distributed_worker_manager_ != nullptr);
}

KVTransferCoordinator::~KVTransferCoordinator() = default;

void KVTransferCoordinator::initialize_store_lookup(
    const runtime::Options& options) {
  const auto& workers = distributed_worker_manager_->get_worker_clients();
  CHECK(!workers.empty() && workers.size() % options_.dp_size == 0);
  const size_t workers_per_dp = workers.size() / options_.dp_size;
  store_key_prefixes_.resize(options_.dp_size);
  for (size_t rank = 0; rank < workers.size(); ++rank) {
    proto::StoreKeyLayout layout;
    workers[rank]->get_store_key_layout(&layout);
    auto& prefixes = store_key_prefixes_[rank / workers_per_dp];
    for (const auto& entry : layout.entries()) {
      prefixes[static_cast<BlockType>(entry.block_type())].insert(
          entry.key_prefix());
    }
  }
  KVStoreConnectionConfig config;
  config.localhost_name =
      make_store_local_hostname(options.store_local_hostname(), workers.size());
  config.metadata_server = options.store_metadata_server();
  config.backend = options.store_backend();
  config.protocol = options.store_protocol();
  if (config.protocol == "rdma")
    config.rdma_devices = options.store_rdma_devices();
  config.master_server_address = options.store_master_server_address();
  store_metadata_ = KVStoreBackend::create(config, {});
  CHECK(store_metadata_) << "Failed to initialize Store prefix lookup";
  lookup_thread_ = std::make_unique<ThreadPool>(1, false, "GlobalKV.lookup");
}

void KVTransferCoordinator::lookup_prefix(
    uint32_t dp_rank,
    std::shared_ptr<const StoragePrefetchRequest> candidates,
    PrefetchResult::StopPredicate stop_requested,
    LookupDone done) {
  CHECK(lookup_thread_);
  lookup_thread_->schedule([this,
                            dp_rank,
                            candidates = std::move(candidates),
                            stop = std::move(stop_requested),
                            done = std::move(done),
                            timer = Timer()]() {
    auto present = std::make_shared<StoragePrefetchRequest>();
    if (!stop()) {
      const auto block_hits = lookup_blocks(store_key_prefixes_.at(dp_rank),
                                            candidates->transfer_infos,
                                            *store_metadata_);
      if (!block_hits.hasValue()) {
        done(folly::makeUnexpected(block_hits.error()));
        return;
      }
      if (!stop() &&
          (!options_.prefetch_timeout_ms ||
           timer.elapsed_milliseconds() < options_.prefetch_timeout_ms)) {
        *present = candidates->select_present_prefix(*block_hits);
      }
    }
    VLOG(1) << "[GlobalKV][Lookup] dp_rank=" << dp_rank
            << ", candidates=" << candidates->units.size()
            << ", present=" << present->units.size();
    done(std::shared_ptr<const StoragePrefetchRequest>(std::move(present)));
  });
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
  const auto& worker_clients =
      distributed_worker_manager_->get_worker_clients();
  const auto routes =
      KVTransferTopology::get_pull_worker_routes(src_cluster_ids.size(),
                                                 src_dp_size,
                                                 src_dp_rank,
                                                 worker_clients.size(),
                                                 options_.dp_size,
                                                 dst_dp_rank);
  if (!routes.has_value()) {
    LOG(ERROR) << "Invalid or heterogeneous topology for KV cache PULL.";
    return false;
  }

  std::vector<bool> results;
  results.reserve(routes->size());
  // Complete every selected worker call before reporting a failed PULL.
  for (const KVWorkerRoute& route : *routes) {
    results.emplace_back(worker_clients[route.dst_rank]->pull_kv_blocks(
        src_cluster_ids[route.src_rank], src_addrs[route.src_rank], mappings));
  }
  return std::all_of(
      results.begin(), results.end(), [](bool result) { return result; });
}

std::vector<folly::SemiFuture<uint32_t>>
KVTransferCoordinator::transfer_kv_blocks(
    uint32_t dp_rank,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  const auto& worker_clients =
      distributed_worker_manager_->get_worker_clients();
  const auto workers = KVTransferTopology::get_dp_worker_range(
      worker_clients.size(), options_.dp_size, static_cast<int32_t>(dp_rank));
  CHECK(workers.has_value()) << "Invalid DP topology for KV cache transfer.";

  std::vector<folly::SemiFuture<uint32_t>> futures;
  futures.reserve(workers->count);
  for (size_t local_rank = 0; local_rank < workers->count; ++local_rank) {
    futures.emplace_back(
        worker_clients[workers->begin + local_rank]->transfer_kv_blocks(
            block_transfer_info));
  }
  return futures;
}

std::vector<folly::SemiFuture<uint32_t>>
KVTransferCoordinator::transfer_kv_blocks(
    uint32_t dp_rank,
    uint64_t batch_id,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  const auto& worker_clients =
      distributed_worker_manager_->get_worker_clients();
  const auto workers = KVTransferTopology::get_dp_worker_range(
      worker_clients.size(), options_.dp_size, static_cast<int32_t>(dp_rank));
  CHECK(workers.has_value()) << "Invalid DP topology for KV cache transfer.";
  std::vector<folly::SemiFuture<folly::Unit>> registrations;
  std::vector<folly::SemiFuture<uint32_t>> futures;
  registrations.reserve(workers->count);
  futures.reserve(workers->count);
  for (size_t local_rank = 0; local_rank < workers->count; ++local_rank) {
    auto receipt =
        worker_clients[workers->begin + local_rank]->transfer_kv_blocks(
            batch_id, block_transfer_info);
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
  const auto& worker_clients =
      distributed_worker_manager_->get_worker_clients();
  const auto workers = KVTransferTopology::get_dp_worker_range(
      worker_clients.size(), options_.dp_size, static_cast<int32_t>(dp_rank));
  CHECK(workers.has_value()) << "Invalid DP topology for Host KV writeback.";
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(workers->count);
  for (size_t rank = workers->begin; rank < workers->begin + workers->count;
       ++rank) {
    futures.emplace_back(
        worker_clients[rank]->wait_for_host_writeback(batch_id));
  }
  return futures;
}

void KVTransferCoordinator::prefetch_from_storage(
    uint32_t dp_rank,
    std::shared_ptr<const StoragePrefetchRequest> request,
    PrefetchResult::StopPredicate stop_requested,
    PrefetchResult::DoneCallback done) {
  CHECK(request != nullptr);
  const auto& worker_clients =
      distributed_worker_manager_->get_worker_clients();
  const auto workers = KVTransferTopology::get_dp_worker_range(
      worker_clients.size(), options_.dp_size, static_cast<int32_t>(dp_rank));
  CHECK(workers.has_value()) << "Invalid DP topology for storage prefetch.";
  const int64_t timeout_ms =
      options_.prefetch_timeout_ms == 0
          ? -1
          : static_cast<int64_t>(options_.prefetch_timeout_ms);
  auto result = std::make_shared<PrefetchResult>(workers->count,
                                                 *request,
                                                 options_.prefetch_batch_size,
                                                 timeout_ms,
                                                 std::move(stop_requested),
                                                 std::move(done));
  for (size_t local_rank = 0; local_rank < workers->count; ++local_rank) {
    worker_clients[workers->begin + local_rank]->prefetch_from_storage(
        request, result, local_rank);
  }
}

}  // namespace xllm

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

#include "core/distributed_runtime/model_residency_coordinator.h"

#include <folly/futures/Future.h>
#include <glog/logging.h>

#include <future>
#include <utility>
#include <vector>

#include "core/common/scheduler_task_queue.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/framework/allocator/virtual_memory/physical_page_pool.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/model_loader/model_loader.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator_impl.h"
#include "core/runtime/worker_client.h"
#include "core/runtime/worker_memory_resources.h"

namespace xllm {

namespace {

constexpr size_t kWeightPageSafetyMargin = 20;

}  // namespace

ModelResidencyCoordinator::ModelResidencyCoordinator(
    std::string model_id,
    std::shared_ptr<const WorkerClientList> worker_clients)
    : model_id_(std::move(model_id)),
      worker_clients_(std::move(worker_clients)) {
  CHECK(worker_clients_);
}

bool ModelResidencyCoordinator::initialize_model(
    const ModelLoader& model_loader,
    int32_t dp_size,
    int32_t tp_size,
    MasterStatus master_status) {
  std::lock_guard<std::mutex> lock(lifecycle_mutex_);
  const auto& load = LoadConfig::get_instance();
  if (!load.enable_vmm_weights()) {
    return true;
  }
  if (worker_clients_->empty()) {
    LOG(ERROR) << "No worker clients available to initialize model residency.";
    return false;
  }

  const auto num_layers = model_loader.model_args().n_layers();
  CHECK_GT(num_layers, 0);
  int64_t total_weight_size = model_loader.get_total_weight_size();
  if (total_weight_size <= 0) {
    LOG(ERROR)
        << "Invalid total model weight size: " << total_weight_size
        << ". Ensure model .index.json exists and has metadata.total_size";
    return false;
  }
  if (load.enable_rolling_load()) {
    const auto non_decoder = model_loader.get_non_decoder_weight_size();
    if (non_decoder <= 0 || non_decoder > total_weight_size) {
      LOG(ERROR) << "Invalid non-decoder weight size: " << non_decoder << " of "
                 << total_weight_size;
      return false;
    }
    const auto max_layer = model_loader.get_max_decoder_layer_weight_size();
    if (max_layer <= 0) {
      LOG(ERROR) << "Invalid decoder layer weight size: " << max_layer;
      return false;
    }
    total_weight_size =
        non_decoder + load.rolling_load_num_cached_layers() * max_layer;
  }

  const auto& config = KVCacheConfig::get_instance();
  const size_t page_size = config.phy_page_granularity_size();
  auto& coordinator = DistributedVmmCoordinator::get_instance();
  if (!coordinator.is_initialized()) {
    auto& phy_pool = PhysicalPagePool::get_instance();
    CHECK(phy_pool.is_initialized())
        << "PhysicalPagePool must precede the shared worker page budget";
    const int32_t worker_count = static_cast<int32_t>(worker_clients_->size());
    coordinator.init_page_budget(
        phy_pool.num_total(),
        dp_size,
        worker_count,
        page_size,
        /*enable_prealloc=*/config.enable_vmm_kvcache());
  }

  coordinator.set_model_parallel_strategy(model_id_, dp_size, tp_size);

  // Weight-only VMM still uses the residency transaction, with an empty KV
  // mapping plan. Physical KV tensors remain owned by their normal allocator.
  if (!config.enable_vmm_kvcache() &&
      !coordinator.vmm_kv_page_allocator().register_model(model_id_,
                                                          num_layers)) {
    return false;
  }

  const int64_t weight_size_per_tp =
      (total_weight_size + tp_size - 1) / tp_size;
  const size_t num_pages = (weight_size_per_tp + page_size - 1) / page_size +
                           kWeightPageSafetyMargin;

  LOG(INFO) << "Model weight page budget: total_weight_size="
            << total_weight_size << ", tp_size=" << tp_size
            << ", weight_size_per_tp=" << weight_size_per_tp
            << ", num_pages=" << num_pages
            << ", master_status=" << master_status;

  if (master_status.is_sleep()) {
    coordinator.set_weight_page_count(model_id_, num_pages);
    return true;
  }
  return coordinator.reserve_weight_pages(model_id_, num_pages);
}

bool ModelResidencyCoordinator::finish_initialization(
    MasterStatus master_status) {
  std::lock_guard<std::mutex> lock(lifecycle_mutex_);
  if (!LoadConfig::get_instance().enable_vmm_weights() ||
      master_status == MasterStatus::WAKEUP) {
    return true;
  }

  // KV cache allocation must finish before releasing initial resources.
  if (!suspend_memory(/*skip_weight_release=*/true)) {
    LOG(ERROR) << "Failed to sleep model " << model_id_ << " after init";
    return false;
  }
  sleep_status_ = master_status;
  LOG(INFO) << "Model " << model_id_
            << " put to sleep after init (master_status=" << master_status
            << ")";
  return true;
}

void ModelResidencyCoordinator::get_virtual_memory_info(
    std::vector<size_t>& worker_free_phy_pages,
    std::unordered_map<std::string, std::vector<WeightSegment>>&
        model_weight_segments) const {
  if (!KVCacheConfig::get_instance().enable_vmm_kvcache() &&
      !LoadConfig::get_instance().enable_vmm_weights()) {
    return;
  }

  auto& coordinator = DistributedVmmCoordinator::get_instance();
  if (coordinator.is_initialized()) {
    worker_free_phy_pages = coordinator.get_worker_free_page_counts();
  }
  model_weight_segments =
      WorkerMemoryResources::get_instance().get_all_model_weight_segments();
}

bool ModelResidencyCoordinator::sleep(MasterStatus master_status,
                                      KVCacheManager& cache) {
  std::lock_guard<std::mutex> lock(lifecycle_mutex_);
  if (!LoadConfig::get_instance().enable_vmm_weights()) {
    LOG(WARNING) << "sleep requires --enable_vmm_weights=true";
    return false;
  }
  if (!master_status.is_sleep()) {
    LOG(ERROR) << "Invalid sleep status for model " << model_id_;
    return false;
  }
  if (worker_clients_->empty()) {
    LOG(ERROR) << "No worker clients available to sleep.";
    return false;
  }
  if (pending_) {
    if (pending_->wakeup_ || sleep_status_ != master_status) {
      LOG(ERROR) << "Cannot change the pending transition for model "
                 << model_id_;
      return false;
    }
    return notify_pending_workers();
  }

  const auto& worker_clients = *worker_clients_;
  LOG(INFO) << "Starting to sleep model " << model_id_
            << ". Worker clients count: " << worker_clients.size();

  // Eviction can free the last block on a page. Run it on the scheduler
  // before begin_suspend() freezes the allocator and snapshots the mappings.
  if (cache.uses_virtual_memory()) {
    std::promise<bool> completion;
    auto cleared = completion.get_future();
    cache.scheduler_tasks()->post(
        [&cache, completion = std::move(completion)]() mutable {
          completion.set_value(cache.evict_device_prefix_cache());
        });
    if (!cleared.get()) {
      LOG(ERROR) << "Cannot suspend model " << model_id_
                 << " while device cache blocks are still in use";
      return false;
    }
  }

  PendingTransition next{std::nullopt,
                         std::vector<char>(worker_clients.size())};
  if (!suspend_memory(/*skip_weight_release=*/false)) {
    LOG(ERROR) << "Memory suspension failed, aborting sleep flow";
    return false;
  }

  ++transition_id_;
  sleep_status_ = master_status;
  pending_ = std::move(next);
  return notify_pending_workers();
}

bool ModelResidencyCoordinator::wakeup(const WakeupOptions& options) {
  std::lock_guard<std::mutex> lock(lifecycle_mutex_);
  if (!LoadConfig::get_instance().enable_vmm_weights()) {
    LOG(WARNING) << "wakeup requires --enable_vmm_weights=true";
    return false;
  }
  if (!options.master_status.is_sleep() ||
      (sleep_status_.has_value() && *sleep_status_ != options.master_status)) {
    LOG(ERROR) << "Wakeup must match the sleep status for model " << model_id_;
    return false;
  }
  if (KVCacheConfig::get_instance().vmm_elastic() &&
      !options.remote_addrs.empty()) {
    // The current transport requires a dense, fully resident shared arena.
    // Reject this capability before reserving or restoring model resources.
    LOG(ERROR) << "Remote weight wakeup requires --vmm_elastic=false";
    return false;
  }
  if (worker_clients_->empty()) {
    LOG(ERROR) << "No worker clients available to wakeup.";
    return false;
  }

  const auto& worker_clients = *worker_clients_;
  if (pending_) {
    if (pending_->wakeup_) {
      if (!pending_->wakeup_->same_request(options)) {
        LOG(ERROR) << "Cannot change the pending wakeup options for model "
                   << model_id_;
        return false;
      }
    } else if (!notify_pending_workers()) {
      return false;
    }
  }
  LOG(INFO) << "Starting to wakeup model " << model_id_
            << ". Worker clients count: " << worker_clients.size();

  // Restore weight and KV cache pages before workers load or transfer weights.
  auto& coordinator = DistributedVmmCoordinator::get_instance();
  auto& pages = coordinator.vmm_kv_page_allocator();
  if (!pending_) {
    PendingTransition next{options, std::vector<char>(worker_clients.size())};
    next.wakeup_->transition_id = transition_id_;
    const auto plan = pages.begin_resume(model_id_);
    if (!plan.has_value()) {
      return false;
    }
    if (!coordinator.try_reserve_model_memory(model_id_, *plan)) {
      pages.finish_resume(model_id_, /*success=*/false);
      LOG(ERROR) << "Insufficient shared capacity to wake model " << model_id_;
      return false;
    }
    if (!pages.map_pages(model_id_, *plan)) {
      coordinator.release_model_memory_budget(model_id_, *plan);
      pages.finish_resume(model_id_, /*success=*/false);
      LOG(ERROR)
          << "Insufficient physical memory to restore KV pages for model "
          << model_id_;
      return false;
    }
    if (!coordinator.restore_weight_pages(model_id_)) {
      // The weight transaction has already confirmed its rollback on every
      // worker. Release restored KV before returning the combined reservation.
      pages.unmap_pages(model_id_, *plan);
      coordinator.release_model_memory_budget(model_id_, *plan);
      pages.finish_resume(model_id_, /*success=*/false);
      LOG(ERROR) << "Insufficient physical memory to restore weights for model "
                 << model_id_;
      return false;
    }
    // Keep the allocator frozen in RESUMING while any worker can be using
    // these mappings. A retry reuses both the reservation and prepared pages.
    pending_ = std::move(next);
  }

  LOG(INFO) << "Waking up model " << model_id_
            << ", remote_addrs.size()=" << options.remote_addrs.size();
  if (!notify_pending_workers()) {
    return false;
  }
  pages.finish_resume(model_id_, /*success=*/true);
  pending_.reset();
  LOG(INFO) << "Wakeup finished for model " << model_id_ << ".";
  return true;
}

bool ModelResidencyCoordinator::is_suspended() const {
  if (!LoadConfig::get_instance().enable_vmm_weights()) {
    return false;
  }
  auto& coordinator = DistributedVmmCoordinator::get_instance();
  return coordinator.is_initialized() &&
         coordinator.vmm_kv_page_allocator().is_suspended(model_id_);
}

bool ModelResidencyCoordinator::notify_pending_workers() {
  const auto& worker_clients = *worker_clients_;
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients.size());
  std::vector<size_t> pending_ranks;
  pending_ranks.reserve(worker_clients.size());
  auto& [wakeup, acked] = *pending_;
  const bool map_sources_by_rank =
      wakeup && wakeup->remote_addrs.size() == worker_clients.size();
  for (size_t rank = 0; rank < worker_clients.size(); ++rank) {
    if (acked[rank]) {
      continue;
    }
    pending_ranks.emplace_back(rank);
    if (!wakeup) {
      futures.emplace_back(
          worker_clients[rank]->sleep_async(*sleep_status_, transition_id_));
      continue;
    }
    if (map_sources_by_rank) {
      // Each worker pulls weights from the source at the same global rank.
      WakeupOptions per_worker_options;
      per_worker_options.master_status = wakeup->master_status;
      per_worker_options.transition_id = wakeup->transition_id;
      per_worker_options.remote_addrs = {wakeup->remote_addrs[rank]};
      if (rank < wakeup->src_weight_segments.size()) {
        per_worker_options.src_weight_segments = {
            wakeup->src_weight_segments[rank]};
      }
      futures.emplace_back(
          worker_clients[rank]->wakeup_async(per_worker_options));
      continue;
    }
    futures.emplace_back(worker_clients[rank]->wakeup_async(*wakeup));
  }

  auto results = folly::collectAll(futures).get();
  bool all_acked = true;
  for (size_t index = 0; index < results.size(); ++index) {
    const auto& result = results[index];
    const size_t rank = pending_ranks[index];
    if (result.hasValue() && result.value()) {
      acked[rank] = true;
      continue;
    }
    LOG(ERROR) << (wakeup ? "Wakeup" : "Sleep") << " failed for model "
               << model_id_ << " on worker " << rank;
    all_acked = false;
  }
  if (all_acked && !wakeup) {
    pending_.reset();
  }
  return all_acked;
}

bool ModelResidencyCoordinator::suspend_memory(bool skip_weight_release) {
  auto& coordinator = DistributedVmmCoordinator::get_instance();
  auto& pages = coordinator.vmm_kv_page_allocator();
  const auto plan = pages.begin_suspend(model_id_);
  if (!plan.has_value()) {
    return false;
  }
  if (!skip_weight_release) {
    coordinator.release_weight_pages(model_id_);
  }
  pages.unmap_pages(model_id_, *plan);
  coordinator.release_kv_mapping_budget(model_id_, *plan);
  pages.finish_suspend(model_id_);
  return true;
}

}  // namespace xllm

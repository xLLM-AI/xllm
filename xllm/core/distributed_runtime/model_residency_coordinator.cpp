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
#include <numeric>
#include <utility>
#include <vector>

#include "core/common/scheduler_task_queue.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/distributed_worker_manager.h"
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

int64_t get_effective_weight_size(const ModelLoader& model_loader) {
  constexpr int64_t kInvalidWeightSize = -1;
  const int64_t all_size = model_loader.get_total_weight_size();
  if (all_size <= 0) {
    LOG(ERROR)
        << "Invalid total model weight size: " << all_size
        << ". Ensure model .index.json exists and has metadata.total_size";
    return kInvalidWeightSize;
  }

  if (!LoadConfig::get_instance().enable_rolling_load()) {
    return all_size;
  }

  const int64_t non_decoder_size = model_loader.get_non_decoder_weight_size();
  if (non_decoder_size <= 0) {
    LOG(ERROR) << "Invalid non-decoder weight size: " << non_decoder_size;
    return kInvalidWeightSize;
  }
  if (non_decoder_size > all_size) {
    LOG(ERROR) << "non_decoder_weight_size (" << non_decoder_size
               << ") exceeds total_weight_size (" << all_size << ")";
    return kInvalidWeightSize;
  }
  const int64_t all_decoder_size = all_size - non_decoder_size;
  const int64_t max_layer_size =
      model_loader.get_max_decoder_layer_weight_size();
  if (max_layer_size <= 0) {
    LOG(ERROR) << "Failed to get max decoder layer size for rolling load.";
    return kInvalidWeightSize;
  }
  const int64_t rolling_buffer_size =
      LoadConfig::get_instance().rolling_load_num_cached_layers() *
      max_layer_size;
  const int64_t total_weight_size = non_decoder_size + rolling_buffer_size;

  LOG(INFO) << "Rolling-load weight budget: total=" << all_size
            << ", non_decoder=" << non_decoder_size
            << ", all_decoder=" << all_decoder_size
            << ", max_layer=" << max_layer_size
            << ", rolling_buffer=" << rolling_buffer_size << " ("
            << LoadConfig::get_instance().rolling_load_num_cached_layers()
            << " slots x " << max_layer_size << " bytes/max-layer)"
            << ", effective=" << total_weight_size;
  return total_weight_size;
}

}  // namespace

bool ModelResidencyCoordinator::initialize_model(
    const ModelLoader& model_loader,
    MasterStatus master_status) {
  std::lock_guard<std::mutex> lock(lifecycle_mutex_);

  const int64_t total_weight_size = get_effective_weight_size(model_loader);
  if (total_weight_size < 0) {
    return false;
  }
  const auto num_layers = model_loader.model_args().n_layers();
  CHECK_GT(num_layers, 0);
  auto& coordinator = DistributedVmmCoordinator::get_instance();
  coordinator.init_model_memory(model_id_, distributed_worker_manager_);

  // Weight-only VMM still uses the residency transaction, with an empty KV
  // mapping plan. Physical KV tensors remain owned by their normal allocator.
  if (!KVCacheConfig::get_instance().enable_vmm_kvcache() &&
      !coordinator.vmm_kv_page_allocator().register_model(model_id_,
                                                          num_layers)) {
    return false;
  }

  const auto tp_size = distributed_worker_manager_.tp_size();
  const int64_t weight_size_per_tp =
      (total_weight_size + tp_size - 1) / tp_size;
  const size_t page_size =
      KVCacheConfig::get_instance().phy_page_granularity_size();
  const size_t num_pages = (weight_size_per_tp + page_size - 1) / page_size +
                           kWeightPageSafetyMargin;

  LOG(INFO) << "Model weight page budget: total_weight_size="
            << total_weight_size << ", tp_size=" << tp_size
            << ", weight_size_per_tp=" << weight_size_per_tp
            << ", num_pages=" << num_pages
            << ", master_status=" << master_status;

  if (master_status == MasterStatus::WAKEUP) {
    return coordinator.reserve_weight_pages(model_id_, num_pages);
  }
  sleep_status_ = master_status;
  coordinator.set_weight_page_count(model_id_, num_pages);
  return true;
}

bool ModelResidencyCoordinator::finish_initialization() {
  return !sleep_status_ || suspend_memory();
}

void ModelResidencyCoordinator::get_virtual_memory_info(
    std::vector<size_t>& worker_free_phy_pages,
    std::unordered_map<std::string, std::vector<WeightSegment>>&
        model_weight_segments) const {
  auto& coordinator = DistributedVmmCoordinator::get_instance();
  if (coordinator.is_initialized()) {
    worker_free_phy_pages = coordinator.get_worker_free_page_counts();
  }
  model_weight_segments =
      WorkerMemoryResources::get_instance().get_all_model_weight_segments();
}

bool ModelResidencyCoordinator::sleep(MasterStatus master_status,
                                      KVCacheManager& cache) {
  std::lock_guard lock(lifecycle_mutex_);
  if (!master_status.is_sleep() || sleep_status_) {
    return false;
  }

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

  // Release weight and KV cache pages before changing worker model state.
  if (!suspend_memory()) {
    LOG(ERROR) << "Memory suspension failed, aborting sleep flow";
    return false;
  }

  ++transition_id_;
  sleep_status_ = master_status;
  return apply_worker_transition();
}

bool ModelResidencyCoordinator::wakeup(WakeupOptions options) {
  std::lock_guard<std::mutex> lock(lifecycle_mutex_);
  if (!sleep_status_) {
    return false;
  }
  if (options.remote_addrs.size() != options.src_weight_segments.size()) {
    LOG(ERROR) << "Remote weight sources and segment lists must match";
    return false;
  }
  if (!options.remote_addrs.empty() &&
      KVCacheConfig::get_instance().vmm_elastic()) {
    LOG(ERROR) << "Remote weight wakeup requires --vmm_elastic=false";
    return false;
  }

  auto& coordinator = DistributedVmmCoordinator::get_instance();
  auto& pages = coordinator.vmm_kv_page_allocator();
  options.master_status = *sleep_status_;
  options.transition_id = transition_id_;
  if (pending_wakeup_) {
    if (*pending_wakeup_ != options) {
      LOG(ERROR) << "Cannot change pending wakeup sources for " << model_id_;
      return false;
    }
  } else {
    if (!pending_ranks_.empty() && !apply_worker_transition()) {
      return false;
    }
    const auto plan = pages.begin_resume(model_id_);
    if (!plan.has_value()) {
      return false;
    }
    if (!coordinator.try_reserve_model_memory(model_id_, *plan)) {
      pages.finish_resume(model_id_, /*success=*/false);
      LOG(ERROR) << "Insufficient shared capacity to wake model " << model_id_;
      return false;
    }
    const bool mapped = pages.map_pages(model_id_, *plan);
    if (!mapped || !coordinator.restore_weight_pages(model_id_)) {
      if (mapped) {
        pages.unmap_pages(model_id_, *plan);
      }
      coordinator.release_model_memory_budget(model_id_, *plan);
      pages.finish_resume(model_id_, /*success=*/false);
      LOG(ERROR) << "Failed to restore " << (mapped ? "weights" : "KV pages")
                 << " for model " << model_id_;
      return false;
    }
    // Keep the allocator frozen in RESUMING while any worker can be using
    // these mappings. A retry reuses both the reservation and prepared pages.
    pending_wakeup_.emplace(std::move(options));
  }

  if (!apply_worker_transition()) {
    return false;
  }
  pages.finish_resume(model_id_, /*success=*/true);
  pending_wakeup_.reset();
  sleep_status_.reset();
  return true;
}

bool ModelResidencyCoordinator::apply_worker_transition() {
  const auto& worker_clients = distributed_worker_manager_.get_worker_clients();
  if (pending_ranks_.empty()) {
    pending_ranks_.resize(worker_clients.size());
    std::iota(pending_ranks_.begin(), pending_ranks_.end(), size_t{0});
  }
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(pending_ranks_.size());
  for (const auto rank : pending_ranks_) {
    if (!pending_wakeup_) {
      futures.emplace_back(
          worker_clients[rank]->sleep_async(*sleep_status_, transition_id_));
      continue;
    }
    const auto& prepared_options = *pending_wakeup_;
    if (prepared_options.remote_addrs.size() == worker_clients.size()) {
      // Each worker pulls weights from the source at the same global rank.
      WakeupOptions per_worker_options;
      per_worker_options.master_status = prepared_options.master_status;
      per_worker_options.transition_id = prepared_options.transition_id;
      per_worker_options.remote_addrs = {prepared_options.remote_addrs[rank]};
      per_worker_options.src_weight_segments = {
          prepared_options.src_weight_segments[rank]};
      futures.emplace_back(
          worker_clients[rank]->wakeup_async(per_worker_options));
      continue;
    }
    futures.emplace_back(worker_clients[rank]->wakeup_async(prepared_options));
  }

  auto results = folly::collectAll(futures).get();
  size_t failed = 0;
  for (size_t index = 0; index < results.size(); ++index) {
    const auto& result = results[index];
    if (result.hasValue() && result.value()) {
      continue;
    }
    const auto rank = pending_ranks_[index];
    pending_ranks_[failed++] = rank;
    LOG(ERROR) << (pending_wakeup_ ? "Wakeup" : "Sleep") << " failed for model "
               << model_id_ << " on worker " << rank;
  }
  pending_ranks_.resize(failed);
  return pending_ranks_.empty();
}

bool ModelResidencyCoordinator::is_suspended() const {
  auto& coordinator = DistributedVmmCoordinator::get_instance();
  return coordinator.is_initialized() &&
         coordinator.vmm_kv_page_allocator().is_suspended(model_id_);
}

bool ModelResidencyCoordinator::suspend_memory() {
  auto& coordinator = DistributedVmmCoordinator::get_instance();
  auto& pages = coordinator.vmm_kv_page_allocator();
  const auto plan = pages.begin_suspend(model_id_);
  if (!plan.has_value()) {
    return false;
  }
  if (!sleep_status_) {
    coordinator.release_weight_pages(model_id_);
  }
  pages.unmap_pages(model_id_, *plan);
  coordinator.release_kv_mapping_budget(model_id_, *plan);
  pages.finish_suspend(model_id_);
  return true;
}

}  // namespace xllm

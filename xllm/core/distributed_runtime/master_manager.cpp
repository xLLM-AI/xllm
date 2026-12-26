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

#include "core/distributed_runtime/master_manager.h"

#include <glog/logging.h>

#include <atomic>
#include <mutex>
#include <utility>

#include "core/distributed_runtime/llm_master.h"
#include "core/distributed_runtime/master.h"
#include "core/distributed_runtime/master_factory.h"
#include "core/distributed_runtime/vlm_master.h"
#include "core/framework/config/load_config.h"

namespace xllm {

template <typename Function>
Status MasterManager::dispatch_generation_master(
    const std::string& model_id,
    StatusCode missing_code,
    const char* unsupported_message,
    Function&& function) {
  const auto master = find_master(model_id);
  if (!master) {
    LOG(ERROR) << "Master for model " << model_id << " not found";
    return {missing_code, "Master for model not found"};
  }
  if (auto* llm = dynamic_cast<LLMMaster*>(master.get())) {
    return function(llm);
  }
  if (auto* vlm = dynamic_cast<VLMMaster*>(master.get())) {
    return function(vlm);
  }
  return {StatusCode::UNKNOWN, unsupported_message};
}

MasterManager::MasterManager(MasterHandle primary_master)
    : primary_master_(std::move(primary_master)) {
  CHECK(primary_master_);
  const auto& model_id = primary_master_->options().model_id();
  CHECK(!model_id.empty());
  masters_.emplace(model_id, primary_master_);
}

MasterManager::MasterHandle MasterManager::find_master(
    const std::string& model_id) const {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  auto it = masters_.find(model_id);
  return it == masters_.end() ? nullptr : it->second;
}

std::vector<std::string> MasterManager::model_ids() const {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  std::vector<std::string> ids;
  ids.reserve(masters_.size());
  for (const auto& entry : masters_) {
    ids.push_back(entry.first);
  }
  return ids;
}

Status MasterManager::fork_master(const Options& options) {
  if (options.model_id().empty()) {
    return {StatusCode::UNKNOWN, "Forked master model id is empty"};
  }

  std::lock_guard lifecycle_lock(lifecycle_mutex_);
  const bool is_python_vlm =
      dynamic_cast<VLMMaster*>(primary_master_.get()) != nullptr &&
      primary_master_->options().uses_python_model();
  if (dynamic_cast<LLMMaster*>(primary_master_.get()) == nullptr &&
      !is_python_vlm) {
    return {StatusCode::UNKNOWN,
            "fork master requires an LLM or Python VLM master"};
  }

  if (find_master(options.model_id())) {
    return {};
  }

  if (!LoadConfig::get_instance().enable_vmm_weights()) {
    return {StatusCode::UNKNOWN,
            "fork master requires --enable_vmm_weights=true"};
  }
  static std::atomic<int64_t> server_idx{1};
  Options new_options = primary_master_->options();

  new_options.model_id() = options.model_id();
  new_options.model_path() = options.model_path();
  new_options.master_node_addr() = options.master_node_addr();
  new_options.master_status() = options.master_status();
  if (options.nnodes() > 0 && new_options.nnodes() >= options.nnodes()) {
    new_options.nnodes() = options.nnodes();
  }
  if (options.dp_size() > 0 && new_options.dp_size() >= options.dp_size()) {
    new_options.dp_size() = options.dp_size();
  }
  new_options.validate();
  new_options.server_idx() =
      server_idx.fetch_add(/*arg=*/1, std::memory_order_relaxed);
  MasterHandle master = create_master(new_options);
  master->run();

  // A forked master may start in a sleeping state. Reserve the sleeping
  // sentinel before publishing it so requests cannot race initialization.
  if (options.master_status() != MasterStatus::WAKEUP &&
      !master->get_rate_limiter()->try_set_sleeping()) {
    const int32_t num_requests =
        master->get_rate_limiter()->get_num_concurrent_requests();
    LOG(ERROR) << "Cannot sleep model " << options.model_id() << " with "
               << num_requests << " in-flight requests";
    return {StatusCode::UNKNOWN, "Cannot sleep model with in-flight requests"};
  }

  std::unique_lock<std::shared_mutex> lock(mutex_);
  masters_.emplace(options.model_id(), std::move(master));
  return {};
}

Status MasterManager::sleep(const std::string& model_id,
                            MasterStatus master_status) {
  if (master_status != MasterStatus::LIGHT_SLEEP &&
      master_status != MasterStatus::DEEP_SLEEP) {
    LOG(ERROR) << "Invalid sleep status: " << master_status.to_proto();
    return {StatusCode::UNKNOWN, "Invalid sleep status"};
  }

  std::lock_guard lifecycle_lock(lifecycle_mutex_);
  return dispatch_generation_master(
      model_id,
      /*missing_code=*/StatusCode::UNKNOWN,
      "Sleep is only supported for text generation masters",
      [&](auto* generation_master) -> Status {
        if (generation_master->is_sleeping()) {
          LOG(INFO) << "Master for model " << model_id
                    << " is already sleeping";
          return {StatusCode::UNKNOWN, "Master for model is already sleeping"};
        }

        RateLimiter* rate_limiter = generation_master->get_rate_limiter();
        if (!rate_limiter->try_set_sleeping()) {
          const int32_t num_requests =
              rate_limiter->get_num_concurrent_requests();
          LOG(ERROR) << "Cannot sleep model " << model_id << " with "
                     << num_requests << " in-flight requests";
          return {StatusCode::UNKNOWN,
                  "Cannot sleep model with in-flight requests"};
        }

        const MasterStatus previous_status =
            generation_master->get_master_status();
        generation_master->set_master_status(master_status);
        if (generation_master->sleep()) {
          return {};
        }

        // Worker RPC failure cannot undo released mappings. Keep admission
        // blocked until wakeup has restored memory and every worker has
        // acknowledged it.
        if (generation_master->requires_wakeup()) {
          LOG(ERROR) << "Failed to sleep model " << model_id
                     << "; memory remains suspended and admission is blocked";
          return {
              StatusCode::UNKNOWN,
              "Failed to sleep model; memory remains suspended, retry wakeup"};
        }

        generation_master->set_master_status(previous_status);
        if (!rate_limiter->try_wakeup()) {
          LOG(ERROR) << "Failed to restore rate limiter for model " << model_id
                     << " after sleep failure";
        }
        LOG(ERROR) << "Failed to sleep model " << model_id << " from status "
                   << previous_status.to_proto();
        return {StatusCode::UNKNOWN, "Failed to sleep model"};
      });
}

Status MasterManager::wakeup(const std::string& model_id,
                             const WakeupOptions& options) {
  std::lock_guard lifecycle_lock(lifecycle_mutex_);
  return dispatch_generation_master(
      model_id,
      /*missing_code=*/StatusCode::UNKNOWN,
      "Wakeup is only supported for text generation masters",
      [&](auto* generation_master) -> Status {
        if (!generation_master->is_sleeping()) {
          LOG(INFO) << "Master for model " << model_id << " is already awake";
          return {StatusCode::UNKNOWN, "Master for model is already awake"};
        }

        RateLimiter* rate_limiter = generation_master->get_rate_limiter();
        if (!rate_limiter->is_sleeping()) {
          LOG(ERROR) << "Cannot wakeup model " << model_id
                     << " because its rate limiter is not sleeping";
          return {StatusCode::UNKNOWN,
                  "Cannot wakeup model with an inconsistent rate limiter"};
        }

        if (!generation_master->wakeup(options)) {
          const bool has_remote_weights = !options.remote_addrs.empty();
          LOG(ERROR) << "Failed to wakeup model " << model_id
                     << (has_remote_weights ? " with remote weight transfer"
                                            : "");
          return {StatusCode::UNKNOWN,
                  has_remote_weights
                      ? "Failed to wakeup model with remote weight transfer"
                      : "Failed to wakeup model"};
        }

        if (!rate_limiter->try_wakeup()) {
          LOG(ERROR) << "Failed to restore rate limiter for model " << model_id;
          return {StatusCode::UNKNOWN, "Failed to restore rate limiter"};
        }

        generation_master->set_master_status(MasterStatus::WAKEUP);
        return {};
      });
}

Status MasterManager::link_p2p(const std::string& model_id,
                               const std::vector<std::string>& remote_addrs) {
  std::lock_guard lifecycle_lock(lifecycle_mutex_);
  return dispatch_generation_master(
      model_id,
      /*missing_code=*/StatusCode::NOT_FOUND,
      "P2P linking is only supported for text generation masters",
      [&](auto* generation_master) -> Status {
        if (!generation_master->link_p2p(remote_addrs)) {
          return {StatusCode::UNKNOWN, "Failed to link P2P peers"};
        }
        return {};
      });
}

Status MasterManager::unlink_p2p(const std::string& model_id,
                                 const std::vector<std::string>& remote_addrs) {
  std::lock_guard lifecycle_lock(lifecycle_mutex_);
  return dispatch_generation_master(
      model_id,
      /*missing_code=*/StatusCode::NOT_FOUND,
      "P2P unlinking is only supported for text generation masters",
      [&](auto* generation_master) -> Status {
        if (!generation_master->unlink_p2p(remote_addrs)) {
          return {StatusCode::UNKNOWN, "Failed to unlink P2P peers"};
        }
        return {};
      });
}

Status MasterManager::start_profile() {
  std::lock_guard lifecycle_lock(lifecycle_mutex_);
  if (!primary_master_->options().enable_online_profile()) {
    return {StatusCode::UNAVAILABLE,
            "Profiling is disabled. Start the server with "
            "--enable_online_profile=true."};
  }

  if (!primary_master_->start_profile()) {
    return {StatusCode::UNKNOWN, "Failed to start profiler"};
  }
  return {};
}

Status MasterManager::stop_profile() {
  std::lock_guard lifecycle_lock(lifecycle_mutex_);
  if (!primary_master_->options().enable_online_profile()) {
    return {StatusCode::UNAVAILABLE,
            "Profiling is disabled. Start the server with "
            "--enable_online_profile=true."};
  }

  if (!primary_master_->stop_profile()) {
    return {StatusCode::UNKNOWN, "Failed to stop profiler"};
  }
  return {};
}

}  // namespace xllm

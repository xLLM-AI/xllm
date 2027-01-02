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
#include <exception>
#include <mutex>
#include <utility>

#include "api_service/stream_output_parser.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/llm_master.h"
#include "core/distributed_runtime/master.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/model_loader/hf_model_config.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator_impl.h"

namespace xllm {
namespace {
constexpr char kProfilingDisabled[] =
    "Profiling is disabled. Start the server with "
    "--enable_online_profile=true.";
}  // namespace

MasterManager::MasterManager(std::unique_ptr<Master> primary_master)
    : primary_master_(std::move(primary_master)) {
  CHECK(primary_master_);
  CHECK(!primary_master_->options().model_id().empty());
}

MasterManager::~MasterManager() {
  for (auto& [_, master] : forked_masters_) {
    master->shutdown();
  }
  primary_master_->shutdown();
  const auto& options = primary_master_->options();
  if (options.node_rank() == 0 && options.nnodes() > 1 &&
      KVCacheConfig::get_instance().enable_vmm_kvcache()) {
    // Workers can exit concurrently. Leave final mappings to device teardown.
    DistributedVmmCoordinator::get_instance()
        .vmm_kv_page_allocator()
        .shutdown();
  }
}

LLMMaster* MasterManager::find_llm_master(const std::string& model_id) const {
  if (model_id == primary_master_->options().model_id()) {
    return dynamic_cast<LLMMaster*>(primary_master_.get());
  }
  std::shared_lock<std::shared_mutex> lock(mutex_);
  auto it = forked_masters_.find(model_id);
  return it == forked_masters_.end() ? nullptr : it->second.get();
}

std::vector<const Master*> MasterManager::masters() const {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  std::vector<const Master*> result;
  result.reserve(forked_masters_.size() + 1);
  result.push_back(primary_master_.get());
  for (const auto& entry : forked_masters_) {
    result.push_back(entry.second.get());
  }
  return result;
}

Status MasterManager::fork_master(Options options) {
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  const auto* llm = dynamic_cast<const LLMMaster*>(primary_master_.get());
  if (!llm ||
      (!llm->options().uses_python_model() && llm->supports_multimodal())) {
    return {StatusCode::UNKNOWN,
            "fork master requires a text decoder or a Python multimodal model"};
  }

  if (find_llm_master(options.model_id())) {
    return {};
  }

  if (!LoadConfig::get_instance().enable_vmm_weights()) {
    return {StatusCode::UNKNOWN,
            "fork master requires --enable_vmm_weights=true"};
  }
  ResolvedModel model;
  try {
    model =
        resolve_checkpoint_model(options.model_path(), !options.multimodal());
  } catch (const std::exception&) {
    return {StatusCode::INVALID_ARGUMENT, "Invalid fork model configuration"};
  }
  if (model.model_type.empty()) {
    return {StatusCode::INVALID_ARGUMENT, "Missing fork model configuration"};
  }
  if (model.multimodal && !options.uses_python_model()) {
    return {StatusCode::UNKNOWN, "Cannot fork native multimodal weights"};
  }
  if (!resolve_model_parsers(model.model_type, options)) {
    return {StatusCode::INVALID_ARGUMENT, "Unsupported fork model parser"};
  }
  options.multimodal(model.multimodal);
  static std::atomic<int64_t> server_idx{1};
  options.server_idx() = server_idx.fetch_add(1, std::memory_order_relaxed);
  auto master = std::make_unique<LLMMaster>(options);
  master->run();

  std::unique_lock<std::shared_mutex> lock(mutex_);
  forked_masters_.emplace(options.model_id(), std::move(master));
  return {};
}

Status MasterManager::sleep(const std::string& model_id,
                            MasterStatus master_status) {
  if (!master_status.is_sleep()) {
    LOG(ERROR) << "Invalid sleep status: " << master_status.to_proto();
    return {StatusCode::UNKNOWN, "Invalid sleep status"};
  }

  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  if (auto master = find_llm_master(model_id)) {
    return master->sleep(master_status);
  }
  return {StatusCode::UNKNOWN, "Text generation master not found"};
}

Status MasterManager::wakeup(const std::string& model_id,
                             WakeupOptions options) {
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  if (auto master = find_llm_master(model_id)) {
    return master->wakeup(std::move(options));
  }
  return {StatusCode::UNKNOWN, "Text generation master not found"};
}

Status MasterManager::p2p_lookup_error(const std::string& model_id) const {
  if (model_id == primary_master_->options().model_id()) {
    return {StatusCode::UNKNOWN, "P2P requires a text generation master"};
  }
  return {StatusCode::NOT_FOUND, "Master for model not found"};
}

Status MasterManager::link_p2p(const std::string& model_id,
                               const std::vector<std::string>& remote_addrs) {
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  if (auto* master = find_llm_master(model_id)) {
    return master->link_p2p(remote_addrs)
               ? Status{}
               : Status{StatusCode::UNKNOWN, "Failed to link P2P peers"};
  }
  return p2p_lookup_error(model_id);
}

Status MasterManager::unlink_p2p(const std::string& model_id,
                                 const std::vector<std::string>& remote_addrs) {
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  if (auto* master = find_llm_master(model_id)) {
    return master->unlink_p2p(remote_addrs)
               ? Status{}
               : Status{StatusCode::UNKNOWN, "Failed to unlink P2P peers"};
  }
  return p2p_lookup_error(model_id);
}

Status MasterManager::start_profile() {
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  if (!primary_master_->options().enable_online_profile()) {
    return {StatusCode::UNAVAILABLE, kProfilingDisabled};
  }
  if (!primary_master_->start_profile()) {
    return {StatusCode::UNKNOWN, "Failed to start profiler"};
  }
  return {};
}

Status MasterManager::stop_profile() {
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  if (!primary_master_->options().enable_online_profile()) {
    return {StatusCode::UNAVAILABLE, kProfilingDisabled};
  }
  if (!primary_master_->stop_profile()) {
    return {StatusCode::UNKNOWN, "Failed to stop profiler"};
  }
  return {};
}

}  // namespace xllm

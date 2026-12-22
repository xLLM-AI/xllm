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

#pragma once

#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/common/macros.h"
#include "core/common/options.h"
#include "core/common/types.h"

namespace xllm {

class Master;

// Owns and routes the masters hosted by one API service process. A model id is
// the public routing key at present; a later instance id can be added without
// changing the ownership and lifecycle contract.
class MasterManager final {
 public:
  using MasterHandle = std::shared_ptr<Master>;

  explicit MasterManager(MasterHandle primary_master);

  MasterHandle find_master(const std::string& model_id) const;
  std::vector<std::string> model_ids() const;

  Status fork_master(const Options& options);
  Status sleep(const std::string& model_id, MasterStatus master_status);
  Status wakeup(const std::string& model_id, const WakeupOptions& options);
  Status link_p2p(const std::string& model_id,
                  const std::vector<std::string>& remote_addrs);
  Status unlink_p2p(const std::string& model_id,
                    const std::vector<std::string>& remote_addrs);
  Status start_profile();
  Status stop_profile();

 private:
  template <typename Function>
  Status dispatch_generation_master(const std::string& model_id,
                                    StatusCode missing_code,
                                    const char* unsupported_message,
                                    Function&& function);

  const MasterHandle primary_master_;
  std::mutex lifecycle_mutex_;
  mutable std::shared_mutex mutex_;
  std::unordered_map<std::string, MasterHandle> masters_;

  DISALLOW_COPY_AND_ASSIGN(MasterManager);
};

}  // namespace xllm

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
class LLMMaster;

class MasterManager final {
 public:
  explicit MasterManager(std::unique_ptr<Master> primary_master);
  ~MasterManager();

  Master& primary_master() const { return *primary_master_; }
  LLMMaster* find_llm_master(const std::string& model_id) const;
  std::vector<const Master*> masters() const;

  Status fork_master(Options options);
  Status sleep(const std::string& model_id, MasterStatus master_status);
  Status wakeup(const std::string& model_id, WakeupOptions options);
  Status link_p2p(const std::string& model_id,
                  const std::vector<std::string>& remote_addrs);
  Status unlink_p2p(const std::string& model_id,
                    const std::vector<std::string>& remote_addrs);
  Status start_profile();
  Status stop_profile();

 private:
  Status p2p_lookup_error(const std::string& model_id) const;

  const std::unique_ptr<Master> primary_master_;
  std::mutex lifecycle_mutex_;
  mutable std::shared_mutex mutex_;
  std::unordered_map<std::string, std::unique_ptr<LLMMaster>> forked_masters_;

  DISALLOW_COPY_AND_ASSIGN(MasterManager);
};

}  // namespace xllm

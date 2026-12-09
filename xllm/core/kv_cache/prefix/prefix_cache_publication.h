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

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "core/kv_cache/events/kv_cache_event_journal.h"

namespace xllm {

struct PrefixCacheEventData {
  std::string parent_hash;
  std::vector<int32_t> tokens;
  uint32_t block_index = 0;
};

// One cache entry's event lifetime, shared with its producer without retaining
// the entry or its blocks. Removal invalidates even a late producer completion.
class PrefixCachePublication final {
 public:
  PrefixCachePublication(std::shared_ptr<KVCacheEventJournal> journal,
                         KVCacheEventScope scope,
                         std::string hash,
                         std::optional<PrefixCacheEventData> data = {});

  void publish();
  void remove();

 private:
  enum class State : uint8_t { PENDING, PUBLISHED, REMOVED };
  std::mutex mutex_;
  State state_ = State::PENDING;
  std::shared_ptr<KVCacheEventJournal> journal_;
  KVCacheEventScope scope_;
  std::string hash_;
  std::optional<PrefixCacheEventData> data_;
};

}  // namespace xllm

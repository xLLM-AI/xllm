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

// ref to:
// https://
// github.com/snowflakedb/ArcticInference/blob/main/arctic_inference/suffix_decoding/cache.py

#pragma once

#include <cstdint>
#include <list>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "core/framework/speculative/suffix_tree.h"

namespace xllm {

class SuffixDecodingCache final {
 public:
  explicit SuffixDecodingCache(int32_t max_tree_depth,
                               int32_t max_cached_requests);

  void stop_request(int32_t slot, const std::string& req_id);

  void prefill(int32_t slot,
               const std::string& req_id,
               std::span<const int32_t> tokens,
               int32_t response,
               bool continuation);

  void add_active_response(int32_t slot, std::span<const int32_t> token_ids);

  Draft speculate(int32_t slot,
                  const std::string& req_id,
                  int32_t token,
                  int32_t max_tokens);

 private:
  struct CacheEntry {
    int32_t seq_id = 0;
    std::list<std::string>::iterator order_it;
  };

  void evict(const std::string& req_id);

  int32_t max_tree_depth_;
  int32_t max_cached_requests_;

  class LocalRequest final {
   public:
    LocalRequest(const std::string& id, int32_t depth)
        : id_(id), tree_(depth) {}
    std::string id_;
    SuffixTree tree_;
  };
  LocalRequest& local_request(int32_t slot,
                              const std::string& req_id,
                              std::span<const int32_t> initial,
                              bool restart = false);

  std::optional<SuffixTree> global_tree_;
  std::unordered_map<int32_t, LocalRequest> local_trees_;

  std::unordered_map<std::string, CacheEntry> req_to_seq_id_;
  std::unordered_set<int32_t> seq_ids_;
  uint32_t next_seq_id_ = 0;

  std::list<std::string> cache_order_;
};

}  // namespace xllm

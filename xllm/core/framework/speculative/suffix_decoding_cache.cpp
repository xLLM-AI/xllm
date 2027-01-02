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

#include "core/framework/speculative/suffix_decoding_cache.h"

#include <iterator>

namespace xllm {

SuffixDecodingCache::SuffixDecodingCache(int32_t max_tree_depth,
                                         int32_t max_cached_requests)
    : max_tree_depth_(max_tree_depth),
      max_cached_requests_(max_cached_requests) {
  if (max_cached_requests_) {
    global_tree_.emplace(max_tree_depth_);
  }
}

void SuffixDecodingCache::stop_request(int32_t slot,
                                       const std::string& req_id) {
  auto it = local_trees_.find(slot);
  if (it != local_trees_.end() && it->second.id_ == req_id) {
    local_trees_.erase(it);
  }
}

SuffixDecodingCache::LocalRequest& SuffixDecodingCache::local_request(
    int32_t slot,
    const std::string& req_id,
    std::span<const int32_t> initial,
    bool restart) {
  auto [it, inserted] = local_trees_.try_emplace(slot, req_id, max_tree_depth_);
  auto& request = it->second;
  if (!inserted && !restart && request.id_ == req_id) {
    return request;
  }
  if (!inserted) {
    request = LocalRequest(req_id, max_tree_depth_);
  }
  request.tree_.extend(/*seq_id=*/0, initial);
  if (global_tree_ && (restart || !req_to_seq_id_.contains(req_id))) {
    evict(req_id);
    int32_t seq_id;
    do {
      seq_id = next_seq_id_++ & INT32_MAX;
    } while (!seq_ids_.insert(seq_id).second);

    cache_order_.push_back(req_id);
    req_to_seq_id_[req_id] = {seq_id, std::prev(cache_order_.end())};
    if (max_cached_requests_ > 0 &&
        cache_order_.size() > static_cast<size_t>(max_cached_requests_)) {
      evict(cache_order_.front());
    }
  }
  return request;
}

void SuffixDecodingCache::prefill(int32_t slot,
                                  const std::string& req_id,
                                  std::span<const int32_t> tokens,
                                  int32_t response,
                                  bool continuation) {
  local_request(slot, req_id, tokens, !continuation);
  add_active_response(slot, {&response, 1});
}

void SuffixDecodingCache::add_active_response(
    int32_t slot,
    std::span<const int32_t> token_ids) {
  auto& request = local_trees_.at(slot);
  request.tree_.extend(/*seq_id=*/0, token_ids);
  if (!global_tree_) {
    return;
  }
  auto cached_it = req_to_seq_id_.find(request.id_);
  if (cached_it != req_to_seq_id_.end()) {
    global_tree_->extend(cached_it->second.seq_id, token_ids);
  }
}

void SuffixDecodingCache::evict(const std::string& req_id) {
  auto cached = req_to_seq_id_.extract(req_id);
  if (cached) {
    const auto& [seq_id, order_it] = cached.mapped();
    seq_ids_.erase(seq_id);
    global_tree_->remove(seq_id);
    cache_order_.erase(order_it);
  }
}

Draft SuffixDecodingCache::speculate(int32_t slot,
                                     const std::string& req_id,
                                     int32_t token,
                                     int32_t max_tokens) {
  auto& local_tree = local_request(slot, req_id, {&token, 1}).tree_;
  const std::span<const int32_t> context =
      local_tree.tail(/*seq_id=*/0, max_tree_depth_);

  Draft draft = local_tree.speculate(context, max_tokens);
  if (global_tree_) {
    Draft global = global_tree_->speculate(context, max_tokens);
    if (global.score > draft.score) {
      return global;
    }
  }
  return draft;
}

}  // namespace xllm

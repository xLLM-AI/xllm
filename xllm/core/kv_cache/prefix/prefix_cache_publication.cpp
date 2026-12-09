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

#include "core/kv_cache/prefix/prefix_cache_publication.h"

#include <utility>

namespace xllm {

PrefixCachePublication::PrefixCachePublication(
    std::shared_ptr<KVCacheEventJournal> journal,
    KVCacheEventScope scope,
    std::string hash,
    std::optional<PrefixCacheEventData> data)
    : journal_(std::move(journal)),
      scope_(std::move(scope)),
      hash_(std::move(hash)),
      data_(std::move(data)) {}

void PrefixCachePublication::publish() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (state_ != State::PENDING) {
    return;
  }
  if (data_) {
    journal_->store(scope_,
                    hash_,
                    std::move(data_->parent_hash),
                    std::move(data_->tokens),
                    data_->block_index);
  } else {
    journal_->store_copy(scope_, hash_);
  }
  data_.reset();
  state_ = State::PUBLISHED;
}

void PrefixCachePublication::remove() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (state_ == State::PUBLISHED) {
    journal_->remove(scope_, hash_);
  }
  state_ = State::REMOVED;
  data_.reset();
}

}  // namespace xllm

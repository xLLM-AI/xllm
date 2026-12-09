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

#include "core/kv_cache/prefix/prefix_cache_producer.h"

#include "core/kv_cache/prefix/prefix_cache_publication.h"

namespace xllm {

void PrefixCacheProducer::track_publication(
    const std::shared_ptr<PrefixCachePublication>& publication) {
  // Register interest before observing completion so its atomic fast path
  // cannot leave a publication pending.
  has_publications_.store(true);
  std::lock_guard<std::mutex> lock(publications_mutex_);
  const State state = state_.load();
  if (state == State::COMPLETED) {
    finish_publications();
    publication->publish();
  } else if (state == State::ABORTED) {
    finish_publications();
    publication->remove();
  } else {
    publications_.emplace_back(publication);
  }
}

void PrefixCacheProducer::finish(State next) {
  State state = state_.load();
  while (state != State::COMPLETED && state != State::ABORTED &&
         !state_.compare_exchange_weak(state, next)) {
  }
  if (!has_publications_.load()) {
    return;
  }
  std::lock_guard<std::mutex> lock(publications_mutex_);
  finish_publications();
}

void PrefixCacheProducer::finish_publications() {
  const State state = state_.load();
  // A late registration drains older records first, including when it observes
  // the terminal state before finish() acquires the publication lock.
  for (const auto& pending : publications_) {
    const auto publication = pending.lock();
    if (!publication) {
      continue;
    }
    if (state == State::COMPLETED) {
      publication->publish();
    } else {
      publication->remove();
    }
  }
  publications_.clear();
}

}  // namespace xllm

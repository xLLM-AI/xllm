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

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace xllm {

class PrefixCachePublication;

// A rank-local forward's content dependency. The domain identifies one ordered
// execution queue, independently of token cursors and physical block ownership.
class PrefixCacheProducer final {
 public:
  PrefixCacheProducer(uint64_t domain, uint64_t step)
      : domain_(domain), step_(step) {}

  static uint64_t new_domain() {
    static std::atomic<uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
  }

  bool can_reuse(const std::shared_ptr<PrefixCacheProducer>& consumer) const {
    const State state = state_.load(std::memory_order_acquire);
    if (state == State::COMPLETED) {
      return true;
    }
    if (state == State::ABORTED || consumer == nullptr ||
        consumer->state_.load(std::memory_order_acquire) == State::ABORTED) {
      return false;
    }
    return domain_ == consumer->domain_ &&
           (step_ == consumer->step_ ||
            (state == State::SUBMITTED && step_ < consumer->step_));
  }

  bool aborted() const {
    return state_.load(std::memory_order_acquire) == State::ABORTED;
  }
  bool reclaimable() const {
    const State state = state_.load(std::memory_order_acquire);
    return state == State::COMPLETED || state == State::ABORTED;
  }
  void submit() {
    State expected = State::PLANNED;
    state_.compare_exchange_strong(expected, State::SUBMITTED);
  }
  void complete() { finish(State::COMPLETED); }
  void abort() { finish(State::ABORTED); }

  void track_publication(
      const std::shared_ptr<PrefixCachePublication>& publication);

 private:
  enum class State : int8_t { PLANNED, SUBMITTED, COMPLETED, ABORTED };
  void finish(State next);
  void finish_publications();
  const uint64_t domain_;
  const uint64_t step_;
  std::atomic<State> state_{State::PLANNED};
  std::atomic<bool> has_publications_{false};
  std::mutex publications_mutex_;
  std::vector<std::weak_ptr<PrefixCachePublication>> publications_;
};

}  // namespace xllm

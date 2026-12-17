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

#include <folly/Executor.h>
#include <folly/Function.h>

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <utility>

namespace xllm {

// Producers post tasks from Worker and RPC threads. The scheduler runs them.
class SchedulerTaskQueue final : public folly::Executor {
 public:
  void add(folly::Func task) override { post(std::move(task)); }

  void set_wakeup(std::function<void()> wakeup) {
    std::function<void()> notify;
    {
      std::lock_guard lock(mutex_);
      wakeup_ = std::move(wakeup);
      if (!ready_.empty()) {
        notify = wakeup_;
      }
    }
    if (notify) {
      notify();
    }
  }

  void post(folly::Function<void()> task) {
    std::function<void()> wakeup;
    {
      std::lock_guard lock(mutex_);
      ready_.emplace_back(std::move(task));
      wakeup = wakeup_;
    }
    changed_.notify_one();
    if (wakeup) {
      wakeup();
    }
  }

  void run_ready() {
    std::deque<folly::Function<void()>> ready;
    {
      std::lock_guard lock(mutex_);
      ready.swap(ready_);
    }
    for (auto& task : ready) {
      task();
    }
  }

  void wait_for_work() {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return !ready_.empty(); });
  }

 private:
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<folly::Function<void()>> ready_;
  std::function<void()> wakeup_;
};

}  // namespace xllm

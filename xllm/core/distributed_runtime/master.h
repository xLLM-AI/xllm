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

#include <torch/types.h>

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include "common/options.h"
#include "common/rate_limiter.h"
#include "core/util/threadpool.h"

namespace xllm {

class ModelArgs;
class XServiceClient;
struct SchedulerOptions;

class Master {
 public:
  explicit Master(const Options& options);
  virtual ~Master();
  // Rank-0 masters override this to start the scheduler loop. Non-zero
  // ranks use the default implementation, which starts a background idle
  // thread. The destructor stops that thread.
  virtual void run();
  // Derived destructors must drain work before their scheduler is destroyed.
  virtual void shutdown();
  // Block until the idle thread exits (SIGINT/SIGTERM). Used by the
  // binary when no HTTP server is started on a non-leader rank.
  void wait();
  const Options& options() const { return options_; }

  virtual const ModelArgs* model_args() const = 0;

  virtual bool start_profile() { return false; }
  virtual bool stop_profile() { return false; }

  RateLimiter* get_rate_limiter() { return &rate_limiter_; }

 protected:
  // node_rank == 0. Only the base class and derived masters branch on this;
  // no external caller needs it.
  bool is_leader() const { return options_.node_rank() == 0; }

  SchedulerOptions create_scheduler_options() const;
  XServiceClient* init_service_routing() const;

  Options options_;
  std::vector<torch::Device> devices_;
  RateLimiter rate_limiter_;
  std::unique_ptr<ThreadPool> threadpool_;
  std::thread loop_thread_;
  std::atomic_bool stopped_{false};

 private:
  static void handle_shutdown_signal(int signum);
  static std::atomic<bool> idle_running_;
  std::thread idle_thread_;
};

}  // namespace xllm

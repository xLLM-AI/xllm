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

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "macros.h"

namespace xllm {

// Singleton class to manage cluster health status.
// When master detects any worker disconnection,
// it will set the cluster health status to unhealthy.
class HealthCheckManager {
 public:
  using HealthChecks = std::vector<std::function<bool()>>;

  static HealthCheckManager& instance() {
    static HealthCheckManager manager;
    return manager;
  }

  // Check if the cluster is healthy
  bool is_healthy() const {
    return is_healthy_.load(std::memory_order_acquire);
  }

  // Set cluster health status to unhealthy
  void set_unhealthy(const std::string& reason = "") {
    {
      std::lock_guard<std::mutex> lock(reason_mutex_);
      unhealthy_reason_ = reason;
    }
    is_healthy_.store(false, std::memory_order_release);
  }

  // Set cluster health status to healthy
  void set_healthy() {
    is_healthy_.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lock(reason_mutex_);
      unhealthy_reason_.clear();
    }
  }

  // Get the reason for unhealthy status
  std::string unhealthy_reason() const {
    std::lock_guard<std::mutex> lock(reason_mutex_);
    return unhealthy_reason_;
  }

  // Checks are ordered by worker rank within a collective server.
  void register_health_checks(const std::string& server_name,
                              HealthChecks checks,
                              int interval_ms) {
    std::lock_guard<std::mutex> lock(checks_mutex_);
    health_checks_.insert_or_assign(
        server_name, std::make_shared<const HealthChecks>(std::move(checks)));
    if (health_check_thread_.joinable()) {
      return;
    }

    health_check_running_.store(true);
    health_check_thread_ = std::thread([this, interval_ms]() {
      while (health_check_running_.load()) {
        check_all_workers();
        std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
      }
    });
  }

  void unregister_health_checks(const std::string& server_name) {
    std::lock_guard<std::mutex> lock(checks_mutex_);
    health_checks_.erase(server_name);
  }

 private:
  HealthCheckManager() : is_healthy_(true), health_check_running_(false) {}
  ~HealthCheckManager() {
    health_check_running_.store(false);
    if (health_check_thread_.joinable()) {
      health_check_thread_.join();
    }
  }

  DISALLOW_COPY_AND_ASSIGN(HealthCheckManager);

  void check_all_workers() {
    // Probes may block on RPC. Keep the callbacks alive without locking
    // registration or teardown while a probe runs.
    decltype(health_checks_) registered_checks;
    {
      std::lock_guard<std::mutex> lock(checks_mutex_);
      registered_checks = health_checks_;
    }
    for (const auto& [server_name, checks] : registered_checks) {
      for (size_t rank = 0; rank < checks->size(); ++rank) {
        if ((*checks)[rank]()) {
          continue;
        }
        std::lock_guard<std::mutex> lock(checks_mutex_);
        const auto current = health_checks_.find(server_name);
        if (current != health_checks_.end() && current->second == checks) {
          set_unhealthy("Worker " + std::to_string(rank) + " disconnected");
          return;
        }
        // The server was unregistered or replaced while the RPC was running.
        break;
      }
    }
  }

  std::atomic<bool> is_healthy_;
  std::atomic<bool> health_check_running_;
  mutable std::mutex reason_mutex_;
  std::string unhealthy_reason_;
  std::mutex checks_mutex_;
  std::unordered_map<std::string, std::shared_ptr<const HealthChecks>>
      health_checks_;
  std::thread health_check_thread_;
};

}  // namespace xllm

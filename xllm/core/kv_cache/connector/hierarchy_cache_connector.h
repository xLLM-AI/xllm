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

#include <functional>
#include <memory>

#include "core/common/types.h"

namespace xllm {

class GlobalKVConnector;
class HostKVConnector;
class SchedulerTaskQueue;
class Request;

// Composes Host and Store operations for scheduler prefetch and snapshot
// writes.
class HierarchyCacheConnector final {
 public:
  using DoneCallback = std::function<void(std::shared_ptr<Request>, Status)>;

  HierarchyCacheConnector(SchedulerTaskQueue& scheduler_tasks,
                          HostKVConnector& host,
                          GlobalKVConnector& global);
  ~HierarchyCacheConnector();

  void prefetch(std::shared_ptr<Request> request, DoneCallback done);
  void shutdown();

 private:
  SchedulerTaskQueue& scheduler_tasks_;
  HostKVConnector& host_;
  GlobalKVConnector& global_;
  bool stopping_ = false;
};

}  // namespace xllm

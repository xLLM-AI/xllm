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

#include <folly/Expected.h>

#include <future>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/common/types.h"

namespace xllm {

class BatchGroup;
class KVCacheManager;
class KVTransferCoordinator;
class Request;
class SchedulerTaskQueue;

struct PDPullSource {
  int32_t dp_size_;
  int32_t dp_rank_;
  std::vector<uint64_t> cluster_ids_;
  std::vector<std::string> addrs_;
  std::vector<KVTransferMapping> mappings_;
};

class PDConnector {
 public:
  virtual ~PDConnector() = default;

  static std::unique_ptr<PDConnector> create(
      SchedulerTaskQueue& scheduler_tasks,
      KVCacheManager* cache,
      std::shared_ptr<KVTransferCoordinator> transport,
      std::string transfer_mode);

  class Reservation {
   public:
    virtual ~Reservation() = default;
    virtual bool publish_reservation(const std::string& peer) && = 0;
  };
  using Allocation = folly::Expected<std::unique_ptr<Reservation>, Status>;

  virtual folly::Expected<int32_t, Status> reserve_decode(
      Request& request,
      const InstanceInfo& prefill,
      InstanceInfo decode,
      bool uses_eagle_draft_input) = 0;
  virtual Allocation reserve_destination(
      const std::shared_ptr<Request>& request) = 0;
  virtual void bind_batch(BatchGroup& batches, uint32_t kv_split_size) = 0;
  virtual Status send_first_generation(Request& request,
                                       const InstanceInfo& prefill,
                                       bool include_linear,
                                       bool requires_eagle_draft_input) = 0;
  virtual bool complete_receive(Request& request,
                                std::optional<PDPullSource>&& pull_source) = 0;

  virtual std::shared_ptr<Request> claim(const std::string& id,
                                         const std::string& reservation) = 0;
  virtual std::shared_ptr<Request> cancel(const std::string& id,
                                          const std::string& reservation) = 0;
  virtual std::vector<std::shared_ptr<Request>> detach(
      const std::string& peer) = 0;
  virtual void release_remote(Request& request) = 0;
  virtual std::future<void> retire(std::shared_ptr<Request> request,
                                   bool cache_prefix) = 0;
  virtual void finish_transfers() = 0;
};

}  // namespace xllm

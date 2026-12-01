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
#include <string>
#include <vector>

#include "core/common/types.h"

namespace xllm {

class BatchGroup;
class KVCacheManager;
class KVTransferCoordinator;
class Request;
class SchedulerTaskQueue;
class Sequence;

class PDConnector {
 public:
  virtual ~PDConnector() = default;

  static std::unique_ptr<PDConnector> create(
      SchedulerTaskQueue& scheduler_tasks,
      KVCacheManager* cache,
      std::shared_ptr<KVTransferCoordinator> transport);

  class Reservation {
   public:
    virtual ~Reservation() = default;
  };
  using Allocation = folly::Expected<std::unique_ptr<Reservation>, Status>;

  virtual Status reserve_decode(Request& request,
                                const InstanceInfo& prefill,
                                const InstanceInfo& decode,
                                bool push,
                                int32_t& remote_status) = 0;
  virtual Allocation reserve_destination(
      const std::shared_ptr<Request>& request) = 0;
  virtual bool register_destination(std::unique_ptr<Reservation> reservation,
                                    const std::string& peer) = 0;
  virtual void bind_batch(BatchGroup& batches, uint32_t kv_split_size) = 0;
  virtual Status send_first_generation(Request& request,
                                       const InstanceInfo& prefill,
                                       const std::string& transfer_mode,
                                       bool include_linear,
                                       bool requires_eagle_draft_input) = 0;
  virtual bool complete_receive(Request& request,
                                Sequence& sequence,
                                const std::string& transfer_mode,
                                int32_t src_dp_size,
                                int32_t src_dp_rank,
                                const std::vector<uint64_t>& src_cluster_ids,
                                const std::vector<std::string>& src_addrs,
                                std::vector<KVTransferMapping> mappings) = 0;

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

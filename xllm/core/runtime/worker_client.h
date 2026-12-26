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

#include <folly/futures/Future.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "common/types.h"
#include "core/kv_cache/layout/kv_cache_allocation.h"
#include "core/kv_cache/transfer/prefetch_result.h"
#include "core/runtime/forward_params.h"

namespace xllm {
namespace proto {
class StoreKeyLayout;
}
class ForwardInputEncoding;

struct HostRestoreReceipt {
  folly::SemiFuture<folly::Unit> accepted;
  folly::SemiFuture<uint32_t> completed;
};

class WorkerClient {
 public:
  virtual ~WorkerClient() = default;

  virtual folly::SemiFuture<bool> sleep_async(MasterStatus master_status,
                                              uint64_t transition_id) = 0;

  virtual folly::SemiFuture<bool> wakeup_async(
      const WakeupOptions& options) = 0;

  virtual folly::SemiFuture<bool> start_profile_async() = 0;

  virtual folly::SemiFuture<bool> stop_profile_async() = 0;

  virtual void get_store_key_layout(proto::StoreKeyLayout* layout) = 0;

  virtual void get_cache_info(uint64_t& cluster_id,
                              std::string& addr,
                              uint16_t& port) = 0;

  virtual bool link_cluster(const std::vector<uint64_t>& cluster_ids,
                            const std::vector<std::string>& addrs,
                            const std::vector<uint16_t>& ports) = 0;

  virtual bool unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                              const std::vector<std::string>& addrs,
                              const std::vector<uint16_t>& ports) = 0;

  virtual bool link_p2p(const std::string& remote_addr) = 0;
  virtual bool unlink_p2p(const std::string& remote_addr) = 0;

  virtual bool pull_kv_blocks(
      const uint64_t src_cluster_id,
      const std::string& src_addr,
      const std::vector<KVTransferMapping>& mappings) = 0;

  virtual folly::SemiFuture<bool> init_model_async(
      const std::string& model_weights_path,
      int32_t random_seed,
      MasterStatus master_status) = 0;

  virtual folly::SemiFuture<std::tuple<int64_t, int64_t>>
  estimate_kv_cache_capacity_async() = 0;

  virtual folly::SemiFuture<bool> allocate_kv_cache_async(
      const KVCacheAllocation& allocation) = 0;

  virtual folly::SemiFuture<bool> allocate_kv_cache_with_transfer_async(
      const KVCacheAllocation& allocation) = 0;

  virtual folly::SemiFuture<uint32_t> transfer_kv_blocks(
      const std::vector<BlockTransferInfo>& block_transfer_info) = 0;

  virtual folly::SemiFuture<bool> wait_for_host_writeback(
      uint64_t batch_id) = 0;

  virtual HostRestoreReceipt transfer_kv_blocks(
      const uint64_t batch_id,
      const std::vector<BlockTransferInfo>& block_transfer_info) = 0;

  virtual void prefetch_from_storage(
      const std::shared_ptr<const StoragePrefetchRequest>& request,
      std::shared_ptr<PrefetchResult> result,
      size_t worker_index) = 0;

  virtual folly::SemiFuture<std::optional<RawForwardOutput>> step_remote_async(
      const ForwardInput& inputs,
      std::shared_ptr<ForwardInputEncoding> encoding) = 0;

  virtual folly::SemiFuture<std::optional<RawForwardOutput>> step_remote_async(
      const DiTForwardInput& inputs) = 0;

  virtual folly::SemiFuture<folly::Unit> warmup_process_group_async() = 0;

  virtual folly::SemiFuture<std::optional<RawForwardOutput>>
  get_last_llm_step_result_async() = 0;

  virtual folly::SemiFuture<std::optional<RawForwardOutput>>
  get_last_vlm_step_result_async() = 0;
};

using WorkerClientList = std::vector<std::shared_ptr<WorkerClient>>;

}  // namespace xllm

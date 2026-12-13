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

#include <brpc/channel.h>
#include <brpc/controller.h>
#include <folly/futures/Future.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/framework/allocator/virtual_memory/mapped_virtual_memory_region.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/transfer/prefetch_result.h"
#include "runtime/forward_params.h"
#include "worker.pb.h"

namespace xllm {
class ForwardInput;
class ForwardInputEncoding;

class RpcChannel final {
 public:
  bool init_brpc(const std::string& server_address);

  bool hello();

  bool allocate_kv_cache(const KVCacheShape& kv_cache_shape,
                         bool with_transfer);

  void get_store_key_layout(proto::StoreKeyLayout* layout);

  bool get_cache_info(uint64_t& cluster_id, std::string& addr, uint16_t& port);

  bool set_cluster_link(const std::vector<uint64_t>& cluster_ids,
                        const std::vector<std::string>& addrs,
                        const std::vector<uint16_t>& ports,
                        bool link);

  bool set_p2p_link(const std::string& remote_addr, bool link);

  void init_model_async(const std::string& model_weights_path,
                        int32_t random_seed,
                        folly::Promise<bool>& promise,
                        MasterStatus master_status);

  bool estimate_kv_cache_capacity(int64_t& available_memory,
                                  int64_t& total_memory);

  bool pull_kv_blocks(const uint64_t src_cluster_id,
                      const std::string& src_addr,
                      const std::vector<KVTransferMapping>& mappings);

  void execute_model_async(
      const ForwardInput& input,
      folly::Promise<std::optional<RawForwardOutput>>& promise,
      ForwardInputEncoding* encoding = nullptr);

  void execute_dit_model_async(
      const DiTForwardInput& input,
      folly::Promise<std::optional<RawForwardOutput>>& promise);

  void warmup_process_group();

  void transfer_kv_blocks(
      const std::vector<BlockTransferInfo>& block_transfer_info,
      folly::Promise<uint32_t>& promise);

  void transfer_kv_blocks(
      const uint64_t batch_id,
      const std::vector<BlockTransferInfo>& block_transfer_info);

  bool wait_for_kv_blocks_transfer(uint64_t batch_id, bool writeback = false);

  void prefetch_from_storage(const StoragePrefetchRequest& request,
                             std::shared_ptr<PrefetchResult> result,
                             size_t worker_index);

  void get_last_llm_step_result_async(
      folly::Promise<std::optional<RawForwardOutput>>& promise);

  void get_last_vlm_step_result_async(
      folly::Promise<std::optional<RawForwardOutput>>& promise);

  bool check_health();

  bool sleep(MasterStatus master_status, uint64_t transition_id = 0);

  bool wakeup(const WakeupOptions& options);

  bool set_profile(bool is_start);

 private:
  brpc::Channel channel_;
  std::unique_ptr<proto::DistributeWorker_Stub> stub_;
};
}  // namespace xllm

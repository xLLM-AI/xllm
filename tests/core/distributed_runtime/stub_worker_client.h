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

#include <glog/logging.h>

#include "core/runtime/worker_client.h"

namespace xllm {

class StubWorkerClient : public WorkerClient {
 public:
  folly::SemiFuture<bool> sleep_async(MasterStatus, uint64_t) override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<bool> wakeup_async(const WakeupOptions&) override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<bool> start_profile_async() override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<bool> stop_profile_async() override {
    LOG(FATAL) << __func__;
  }
  void get_store_key_layout(proto::StoreKeyLayout*) override {
    LOG(FATAL) << __func__;
  }
  void get_cache_info(uint64_t&, std::string&, uint16_t&) override {
    LOG(FATAL) << __func__;
  }
  bool link_cluster(const std::vector<uint64_t>&,
                    const std::vector<std::string>&,
                    const std::vector<uint16_t>&) override {
    LOG(FATAL) << __func__;
  }
  bool unlink_cluster(const std::vector<uint64_t>&,
                      const std::vector<std::string>&,
                      const std::vector<uint16_t>&) override {
    LOG(FATAL) << __func__;
  }
  bool link_p2p(const std::string&) override { LOG(FATAL) << __func__; }
  bool unlink_p2p(const std::string&) override { LOG(FATAL) << __func__; }
  bool pull_kv_blocks(const uint64_t,
                      const std::string&,
                      const std::vector<KVTransferMapping>&) override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<bool> init_model_async(const std::string&,
                                           int32_t,
                                           MasterStatus) override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<std::tuple<int64_t, int64_t>>
  estimate_kv_cache_capacity_async() override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<bool> allocate_kv_cache_async(
      const KVCacheAllocation&) override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<bool> allocate_kv_cache_with_transfer_async(
      const KVCacheAllocation&) override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<uint32_t> transfer_kv_blocks(
      const std::vector<BlockTransferInfo>&) override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<bool> wait_for_host_writeback(uint64_t) override {
    LOG(FATAL) << __func__;
  }
  HostRestoreReceipt transfer_kv_blocks(
      const uint64_t,
      const std::vector<BlockTransferInfo>&) override {
    LOG(FATAL) << __func__;
  }
  void prefetch_from_storage(
      const std::shared_ptr<const StoragePrefetchRequest>&,
      std::shared_ptr<PrefetchResult>,
      size_t) override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<std::optional<RawForwardOutput>> step_remote_async(
      const ForwardInput&,
      std::shared_ptr<ForwardInputEncoding>) override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<std::optional<RawForwardOutput>> step_remote_async(
      const DiTForwardInput&) override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<folly::Unit> warmup_process_group_async() override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<std::optional<RawForwardOutput>>
  get_last_llm_step_result_async() override {
    LOG(FATAL) << __func__;
  }
  folly::SemiFuture<std::optional<RawForwardOutput>>
  get_last_vlm_step_result_async() override {
    LOG(FATAL) << __func__;
  }
};
}  // namespace xllm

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

#include <gtest/gtest.h>

#include <optional>

#include "core/kv_cache/transfer/kv_transfer_coordinator_base.h"

namespace xllm::test {

class PrefixCopyRecorder final : public KVTransferCoordinatorBase {
 public:
  explicit PrefixCopyRecorder(bool delay_load = false)
      : delay_load_(delay_load) {}
  void finish_load() {
    pending_load_.setValue(static_cast<uint32_t>(loads_.size()));
  }

  std::vector<folly::SemiFuture<uint32_t>> transfer_kv_blocks(
      uint32_t dp_rank,
      const std::vector<BlockTransferInfo>& infos) override {
    if (infos.front().transfer_type == TransferType::H2D) {
      return transfer_kv_blocks(dp_rank, /*batch_id=*/0, infos);
    }
    write_dp = dp_rank;
    writes_ = infos;
    return completed(infos.size());
  }

  std::vector<folly::SemiFuture<uint32_t>> transfer_kv_blocks(
      uint32_t dp_rank,
      uint64_t batch_id,
      const std::vector<BlockTransferInfo>& infos) override {
    load_batch_id = batch_id;
    load_dp = dp_rank;
    loads_ = infos;
    if (delay_load_) {
      std::vector<folly::SemiFuture<uint32_t>> results;
      results.emplace_back(pending_load_.getSemiFuture());
      return results;
    }
    return completed(infos.size());
  }

  void lookup_prefix(uint32_t,
                     std::shared_ptr<const StoragePrefetchRequest> candidates,
                     PrefetchResult::StopPredicate,
                     LookupDone done) override {
    done(std::move(candidates));
  }

  void prefetch_from_storage(
      uint32_t /*dp_rank*/,
      std::shared_ptr<const StoragePrefetchRequest> /*request*/,
      PrefetchResult::StopPredicate /*stop_requested*/,
      PrefetchResult::DoneCallback /*done*/) override {
    ADD_FAILURE() << "Host prefix reuse must not read remote storage.";
  }

  const std::vector<BlockTransferInfo>& writes() const { return writes_; }
  const std::vector<BlockTransferInfo>& loads() const { return loads_; }

  int32_t write_dp = -1;
  int32_t load_dp = -1;
  std::optional<uint64_t> load_batch_id;

 private:
  bool delay_load_;
  folly::Promise<uint32_t> pending_load_;
  static std::vector<folly::SemiFuture<uint32_t>> completed(size_t count) {
    std::vector<folly::SemiFuture<uint32_t>> results;
    results.reserve(1);
    results.emplace_back(folly::makeSemiFuture(static_cast<uint32_t>(count)));
    return results;
  }

  std::vector<BlockTransferInfo> writes_;
  std::vector<BlockTransferInfo> loads_;
};

}  // namespace xllm::test

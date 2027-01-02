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

#include "core/kv_cache/connector/global_kv_connector.h"

#include <folly/executors/InlineExecutor.h>
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <utility>

namespace xllm {

class GlobalKVConnector::ReadPlan final : public TransferPlan {
 public:
  ReadPlan(GlobalKVConnector& owner, uint32_t dp_rank, StoreRead read)
      : TransferPlan(owner, dp_rank, std::nullopt),
        workers_(owner.workers_),
        read_(std::move(read)) {}

 private:
  void dispatch(Done done) const override {
    if (!read_.transfers || read_.stop_requested()) {
      retire(std::move(done), {Outcome::CANCELLED, 0});
      return;
    }
    workers_->prefetch_from_storage(
        dp_rank,
        read_.transfers,
        read_.stop_requested,
        [this, done = std::move(done)](PrefetchSummary summary,
                                       bool quiescent) {
          const size_t units = read_.transfers->unit_count();
          const auto count = static_cast<size_t>(std::count(
              summary.gated_hits.begin(), summary.gated_hits.end(), 1));
          const bool read = quiescent && count == units &&
                            (!read_.transfers->units.back().has_non_gated ||
                             (!summary.non_gated_hits.empty() &&
                              summary.non_gated_hits.back()));
          summary_ = std::move(summary);
          quiescent_ = quiescent;
          const auto outcome = summary_.failed ? Outcome::FAILED
                               : read          ? Outcome::SUCCEEDED
                                               : Outcome::INCOMPLETE;
          retire(std::move(done), {outcome, count});
        });
  }

  // Lookup locks cover all Workers, including cancellation after lookup
  // and reservations that could not be satisfied. Publish only after release.
  void retire(Done done, Result result) const {
    if (!read_.lease) {
      done(result);
      return;
    }
    read_.lease->finish()
        .via(read_.executor)
        .thenTry([this, done = std::move(done), result](
                     folly::Try<bool> ok) noexcept {
          if (!std::move(ok).value()) {
            summary_.failed = true;
            done({Outcome::FAILED, 0});
            return;
          }
          done(result);
        });
  }

  void finish(const Result&) const override {
    read_.on_read(summary_, quiescent_);
  }

  std::shared_ptr<KVTransferCoordinatorBase> workers_;
  const StoreRead read_;
  mutable PrefetchSummary summary_;
  mutable bool quiescent_ = true;
};

class GlobalKVConnector::WritePlan final : public TransferPlan {
 public:
  WritePlan(GlobalKVConnector& owner,
            uint32_t dp_rank,
            std::vector<Block> blocks,
            std::vector<BlockTransferInfo> mappings)
      : TransferPlan(owner, dp_rank, std::nullopt),
        workers_(owner.workers_),
        source_(std::move(blocks)),
        mappings_(std::move(mappings)) {
    // The window carries compressor state and closes a grouped checkpoint.
    // Retain the Host lease across both writes. A sparse write can contain
    // only one phase if the other pages were already cached.
    const auto first = std::ranges::find(
        mappings_, BlockType::SWA, &BlockTransferInfo::block_type);
    if (first == mappings_.end()) {
      return;
    }
    windows_.reserve(mappings_.end() - first);
    auto history = first;
    for (auto it = first; it != mappings_.end(); ++it) {
      if (it->block_type == BlockType::SWA) {
        windows_.emplace_back(std::move(*it));
      } else {
        *history++ = std::move(*it);
      }
    }
    mappings_.erase(history, mappings_.end());
  }

 private:
  void dispatch(Done done) const override {
    auto write = mappings_.empty() ? folly::makeFuture(true) : put(mappings_);
    if (!windows_.empty()) {
      write = std::move(write).thenValue([this](bool complete) {
        return complete ? put(windows_) : folly::makeFuture(false);
      });
    }
    std::move(write).thenValue([expected = mappings_.size() + windows_.size(),
                                done = std::move(done)](bool complete) {
      done({complete ? Outcome::SUCCEEDED : Outcome::INCOMPLETE,
            complete ? expected : 0});
    });
  }

  folly::Future<bool> put(const std::vector<BlockTransferInfo>& pages) const {
    return folly::collectAll(workers_->transfer_kv_blocks(dp_rank, pages))
        .via(&folly::InlineExecutor::instance())
        .thenValue([expected = pages.size()](
                       std::vector<folly::Try<uint32_t>>&& receipts) {
          bool success = !receipts.empty();
          for (const auto& receipt : receipts) {
            CHECK(receipt.hasValue())
                << "Lost Store Put completion while reading a Host snapshot";
            success &= receipt.value() == expected;
          }
          return success;
        });
  }

  void finish(const Result& result) const override {
    if (result.outcome != Outcome::SUCCEEDED) {
      LOG(WARNING) << "Incomplete Store Put for "
                   << mappings_.size() + windows_.size() << " Host blocks";
    }
  }
  std::shared_ptr<KVTransferCoordinatorBase> workers_;
  KVCacheBlockLease source_;
  std::vector<BlockTransferInfo> mappings_;
  std::vector<BlockTransferInfo> windows_;
};

GlobalKVConnector::GlobalKVConnector(
    SchedulerTaskQueue& scheduler_tasks,
    std::shared_ptr<KVTransferCoordinatorBase> workers)
    : KVConnector(scheduler_tasks), workers_(std::move(workers)) {}
GlobalKVConnector::~GlobalKVConnector() { wait_for_io(); }

Status GlobalKVConnector::submit_read(uint32_t dp_rank, StoreRead read) {
  return submit(std::make_shared<ReadPlan>(*this, dp_rank, std::move(read)));
}

Status GlobalKVConnector::write_snapshot(
    uint32_t dp_rank,
    std::vector<Block> blocks,
    std::vector<BlockTransferInfo> mappings) {
  if (blocks.empty() || blocks.size() != mappings.size()) {
    Block::release(std::move(blocks));
    return {StatusCode::INVALID_ARGUMENT,
            "Expected one Store mapping per Host snapshot block"};
  }
  return submit(std::make_shared<WritePlan>(
      *this, dp_rank, std::move(blocks), std::move(mappings)));
}

void GlobalKVConnector::configure_lookup(KVStoreLookupConfig config) {
  metadata_ = std::move(config.metadata);
  lookup_timeout_ms_ = config.timeout_ms;
}

KVStoreMetadata::LookupFuture GlobalKVConnector::match_store_prefix(
    uint32_t dp_rank,
    const StoragePrefetchRequest& keys,
    size_t required_tail_units,
    StoreLookupContext::Clock::time_point start,
    PrefetchResult::StopPredicate stop_requested) const {
  CHECK(metadata_);
  StoreLookupContext context;
  context.stop_requested = std::move(stop_requested);
  if (lookup_timeout_ms_) {
    context.deadline = start + std::chrono::milliseconds(lookup_timeout_ms_);
  }
  if (context.stopped()) {
    return folly::makeSemiFuture(StorePrefixMatch(StoreLookup{}));
  }
  const auto deadline = context.deadline;
  return metadata_
      ->lookup_prefix(dp_rank, keys, required_tail_units, std::move(context))
      .deferValue([start, deadline](StorePrefixMatch result) {
        const auto now = StoreLookupContext::Clock::now();
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::microseconds>(now - start);
        VLOG(1) << "[GlobalKV][Lookup] elapsed_us=" << elapsed.count();
        if (result.hasValue() && now >= deadline) {
          // The lease still has to be released even if admission timed out.
          result->selected = {};
        }
        return result;
      });
}

void GlobalKVConnector::wait_for_io() { wait_for_transfers(); }

}  // namespace xllm

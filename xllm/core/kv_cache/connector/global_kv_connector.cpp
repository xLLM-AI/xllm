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

#include <algorithm>

#include "core/framework/request/request.h"
#include "core/util/timer.h"

namespace xllm {

class GlobalKVConnector::ReadPlan final : public TransferPlan {
 public:
  ReadPlan(GlobalKVConnector& owner, ReadOption&& option)
      : TransferPlan(owner, option.rank, std::nullopt),
        owner_(owner),
        request_(std::move(option.request)),
        dest_(std::move(option.dest)) {}

 private:
  void dispatch(Done done) const override {
    auto stop = [this] {
      return owner_.stopping_.load() || request_->finished() ||
             request_->cancelled();
    };
    if (stop()) {
      done({Outcome::CANCELLED, 0});
      return;
    }
    owner_.workers_->prefetch_from_storage(
        dp_rank,
        dest_->transfers(),
        std::move(stop),
        [this, done = std::move(done)](PrefetchSummary summary,
                                       bool quiescent) {
          const size_t units = dest_->transfers()->units.size();
          const auto count = static_cast<size_t>(std::count(
              summary.gated_hits.begin(), summary.gated_hits.end(), 1));
          const bool read = quiescent && count == units &&
                            (!dest_->transfers()->units.back().has_non_gated ||
                             (!summary.non_gated_hits.empty() &&
                              summary.non_gated_hits.back()));
          summary_ = std::move(summary);
          quiescent_ = quiescent;
          if (summary_.failed) {
            done({Outcome::FAILED, 0});
          } else {
            done({read ? Outcome::SUCCEEDED : Outcome::INCOMPLETE, count});
          }
        });
  }
  void finish(const Result& result) const override {
    dest_->finish(summary_,
                  quiescent_,
                  result.outcome == Outcome::CANCELLED ||
                      request_->cancelled() || request_->finished());
  }
  GlobalKVConnector& owner_;
  const std::shared_ptr<Request> request_;
  const std::unique_ptr<HostKVConnector::StoreReservation> dest_;
  mutable PrefetchSummary summary_;
  mutable bool quiescent_ = true;
};

class GlobalKVConnector::WritePlan final : public TransferPlan {
 public:
  WritePlan(GlobalKVConnector& owner,
            SnapshotOption& snapshot,
            std::vector<BlockTransferInfo> mappings)
      : TransferPlan(owner, snapshot.dp_rank, std::nullopt),
        workers_(owner.workers_),
        source_(std::move(snapshot.blocks)),
        mappings_(std::move(mappings)) {}

 private:
  void dispatch(Done done) const override {
    folly::collectAll(workers_->transfer_kv_blocks(dp_rank, mappings_))
        .via(&folly::InlineExecutor::instance())
        .thenValue([expected = mappings_.size(), done = std::move(done)](
                       std::vector<folly::Try<uint32_t>>&& receipts) {
          bool success = !receipts.empty();
          for (const auto& receipt : receipts) {
            CHECK(receipt.hasValue())
                << "Lost Store Put completion while reading a Host snapshot";
            success &= receipt.value() == expected;
          }
          done({success ? Outcome::SUCCEEDED : Outcome::INCOMPLETE,
                success ? expected : 0});
        });
  }
  void finish(const Result& result) const override {
    if (result.outcome != Outcome::SUCCEEDED) {
      LOG(WARNING) << "Incomplete Store Put for " << mappings_.size()
                   << " Host blocks";
    }
  }
  std::shared_ptr<KVTransferCoordinatorBase> workers_;
  KVCacheBlockLease source_;
  const std::vector<BlockTransferInfo> mappings_;
};

GlobalKVConnector::GlobalKVConnector(
    SchedulerTaskQueue& scheduler_tasks,
    std::shared_ptr<KVTransferCoordinatorBase> workers)
    : KVConnector(scheduler_tasks), workers_(std::move(workers)) {}
GlobalKVConnector::~GlobalKVConnector() { wait_for_io(); }

KVConnector::BuildResult GlobalKVConnector::build_transfer_plan(
    TransferOption&& option) {
  if (auto* read = dynamic_cast<ReadOption*>(&option)) {
    return Plan(std::make_shared<ReadPlan>(*this, std::move(*read)));
  }
  auto* snapshot = dynamic_cast<SnapshotOption*>(&option);
  if (!snapshot || snapshot->blocks.empty() ||
      snapshot->blocks.size() != snapshot->types.size()) {
    return folly::makeUnexpected(
        Status{StatusCode::INVALID_ARGUMENT,
               "Expected a published Host snapshot or a reserved Store read"});
  }
  std::vector<BlockTransferInfo> mappings;
  mappings.reserve(snapshot->blocks.size());
  for (size_t i = 0; i < snapshot->blocks.size(); ++i) {
    const auto& block = snapshot->blocks[i];
    mappings.emplace_back(block.id(),
                          -1,
                          block.get_immutable_hash_value(),
                          TransferType::H2G,
                          snapshot->types[i]);
  }
  return Plan(
      std::make_shared<WritePlan>(*this, *snapshot, std::move(mappings)));
}

void GlobalKVConnector::configure_lookup(KVStoreLookupConfig config) {
  CHECK(config.metadata) << "Failed to initialize Store prefix lookup";
  metadata_ = std::move(config.metadata);
  lookup_timeout_ms_ = config.timeout_ms;
}

GlobalKVConnector::LookupResult GlobalKVConnector::match_store_prefix(
    uint32_t dp_rank,
    const HostKVConnector::StoreProbe& probe,
    const Timer& timer) const {
  CHECK(metadata_);
  auto result =
      metadata_->lookup_prefix(dp_rank, probe.keys, probe.required_tail_units);
  if (result.hasValue() && lookup_timeout_ms_ &&
      timer.elapsed_milliseconds() >= lookup_timeout_ms_) {
    return StoragePrefetchRequest{};
  }
  return result;
}

void GlobalKVConnector::wait_for_io() {
  stopping_.store(true);
  wait_for_transfers();
}

}  // namespace xllm

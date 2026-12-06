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
#include "core/util/threadpool.h"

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
GlobalKVConnector::~GlobalKVConnector() { shutdown(); }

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

void GlobalKVConnector::initialize_store_lookup(
    std::unique_ptr<KVStoreMetadata> metadata,
    std::vector<KeyPrefixes> layouts,
    uint32_t timeout_ms) {
  CHECK(metadata) << "Failed to initialize Store prefix lookup";
  metadata_ = std::move(metadata);
  layouts_ = std::move(layouts);
  lookup_timeout_ms_ = timeout_ms;
  lookup_thread_ = std::make_unique<ThreadPool>(1, false, "GlobalKV.lookup");
}

GlobalKVConnector::LookupResult GlobalKVConnector::match_store_prefix(
    uint32_t dp_rank,
    const HostKVConnector::StoreProbe& probe) const {
  const auto& blocks = probe.keys.transfer_infos;
  const auto& prefixes = layouts_.at(dp_rank);
  std::vector<std::string> keys;
  std::vector<size_t> offsets{0};
  offsets.reserve(blocks.size() + 1);
  for (const auto& block : blocks) {
    const auto entries = prefixes.find(block.block_type);
    if (entries != prefixes.end()) {
      for (const auto& prefix : entries->second) {
        keys.emplace_back(make_store_object_key(prefix, block));
      }
    }
    offsets.push_back(keys.size());
  }
  std::vector<uint8_t> present(blocks.size(), 0);
  if (keys.empty()) {
    return StoragePrefetchRequest{};
  }
  auto hits = metadata_->exists(keys);
  if (!hits.hasValue()) {
    return folly::makeUnexpected(std::move(hits).error());
  }
  for (size_t i = 0; i < blocks.size(); ++i) {
    const auto first = hits->begin() + offsets[i];
    const auto last = hits->begin() + offsets[i + 1];
    present[i] = first != last && std::all_of(first, last, [](uint8_t status) {
                   return status == 1;
                 });
  }
  return probe.keys.select_present_prefix(present, probe.required_tail_units);
}

void GlobalKVConnector::lookup_prefix(
    uint32_t dp_rank,
    std::shared_ptr<const HostKVConnector::StoreProbe> probe,
    PrefetchResult::StopPredicate stop_requested,
    LookupDone done) {
  CHECK(lookup_thread_);
  lookup_thread_->schedule([this,
                            dp_rank,
                            probe = std::move(probe),
                            stop_requested = std::move(stop_requested),
                            done = std::move(done),
                            active = lookups_.track(),
                            timer = Timer()]() mutable {
    LookupResult result = StoragePrefetchRequest{};
    if (!stopping_.load() && !stop_requested()) {
      result = match_store_prefix(dp_rank, *probe);
      if (result.hasValue() && lookup_timeout_ms_ &&
          timer.elapsed_milliseconds() >= lookup_timeout_ms_) {
        result = StoragePrefetchRequest{};
      }
    }
    if (result.hasValue()) {
      VLOG(1) << "[GlobalKV][Lookup] dp_rank=" << dp_rank
              << ", candidates=" << probe->keys.units.size()
              << ", present=" << result->units.size();
    }
    scheduler_tasks_.post(
        [done = std::move(done), result = std::move(result)]() mutable {
          done(std::move(result));
        });
    active.reset();
  });
}

void GlobalKVConnector::shutdown() {
  stopping_.store(true);
  lookups_.wait();
  wait_for_transfers();
}

}  // namespace xllm

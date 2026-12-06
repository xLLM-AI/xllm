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

#include "core/kv_cache/connector/hierarchy_cache_connector.h"

#include <glog/logging.h>

#include <utility>

#include "core/framework/request/request.h"
#include "core/kv_cache/connector/global_kv_connector.h"
#include "core/kv_cache/connector/host_kv_connector.h"

namespace xllm {

HierarchyCacheConnector::HierarchyCacheConnector(
    SchedulerTaskQueue& scheduler_tasks,
    HostKVConnector& host,
    GlobalKVConnector& global)
    : scheduler_tasks_(scheduler_tasks), host_(host), global_(global) {
  host_.set_snapshot_callback([this](int32_t dp_rank,
                                     std::vector<Block> blocks,
                                     const std::vector<BlockType>& types) {
    auto plan = global_.build_transfer_plan(
        GlobalKVConnector::SnapshotOption(dp_rank, std::move(blocks), types));
    CHECK(plan.hasValue());
    const auto status = global_.submit(std::move(*plan));
    CHECK(status.ok()) << status.message();
  });
}

HierarchyCacheConnector::~HierarchyCacheConnector() { shutdown(); }

void HierarchyCacheConnector::prefetch(std::shared_ptr<Request> request,
                                       DoneCallback done) {
  if (request->sequences().empty()) {
    done(std::move(request), Status{});
    return;
  }
  struct Progress {
    size_t remaining;
    Status status;
  };
  auto progress =
      std::make_shared<Progress>(Progress{request->sequences().size(), {}});
  auto finish_sequence =
      [request, progress, done = std::move(done)](Status status = {}) {
        if (progress->status.ok() && !status.ok()) {
          progress->status = std::move(status);
        }
        if (--progress->remaining == 0) {
          done(request, std::move(progress->status));
        }
      };
  for (const auto& request_sequence : request->sequences()) {
    Sequence& sequence = *request_sequence;
    CHECK(!sequence.has_any_blocks())
        << "Store prefetch requires a request awaiting admission";
    auto match = std::make_shared<KVConnector::PrefixMatch>(host_.lookup_prefix(
        sequence, sequence.kv_state().kv_cache_tokens_num()));
    auto probe = std::make_shared<HostKVConnector::StoreProbe>(
        host_.store_prefix_keys(sequence, match->tokens()));
    if (probe->keys.units.empty()) {
      scheduler_tasks_.post(
          [this, request, seq = &sequence, match, finish_sequence] {
            if (!stopping_ && !request->finished() && !request->cancelled()) {
              std::move(*match).mount(*seq);
            }
            finish_sequence();
          });
      continue;
    }

    global_.lookup_prefix(
        sequence.dp_rank(),
        probe,
        [request] { return request->finished() || request->cancelled(); },
        [this, request, seq = &sequence, match, probe, finish_sequence](
            GlobalKVConnector::LookupResult lookup) {
          if (stopping_ || request->finished() || request->cancelled()) {
            finish_sequence();
            return;
          }
          std::move(*match).mount(*seq);
          if (!lookup.hasValue()) {
            finish_sequence({StatusCode::UNAVAILABLE, lookup.error()});
            return;
          }
          if (lookup->units.empty()) {
            finish_sequence();
            return;
          }
          HostKVConnector::StoreReadOption option(*seq, *probe, *lookup);
          auto dest = host_.allocate_cache(option);
          if (!dest.hasValue()) {
            finish_sequence();
            return;
          }
          std::unique_ptr<HostKVConnector::StoreReservation> reservation(
              static_cast<HostKVConnector::StoreReservation*>(dest->release()));
          auto plan = global_.build_transfer_plan(GlobalKVConnector::ReadOption(
              seq->dp_rank(), request, std::move(reservation)));
          CHECK(plan.hasValue());
          const auto status = global_.submit(
              std::move(*plan),
              [finish_sequence](const KVConnector::Result& result) {
                if (result.outcome == KVConnector::Outcome::FAILED) {
                  finish_sequence(
                      {StatusCode::UNAVAILABLE, "Global KV Store Get failed"});
                } else {
                  finish_sequence();
                }
              });
          CHECK(status.ok()) << status.message();
        });
  }
}

void HierarchyCacheConnector::shutdown() {
  if (stopping_) {
    return;
  }
  stopping_ = true;
  host_.finish_transfers();
  scheduler_tasks_.run_ready();
  host_.set_snapshot_callback({});
  global_.shutdown();
  scheduler_tasks_.run_ready();
}

}  // namespace xllm

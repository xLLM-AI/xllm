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

#include "core/common/scheduler_task_queue.h"
#include "core/framework/batch/batch_group.h"
#include "core/framework/request/request.h"
#include "core/kv_cache/connector/global_kv_connector.h"
#include "core/kv_cache/connector/host_kv_connector.h"
#include "core/util/timer.h"

namespace xllm {

HierarchyCacheConnector::HierarchyCacheConnector(
    SchedulerTaskQueue& scheduler_tasks,
    std::unique_ptr<HostKVConnector> host,
    std::unique_ptr<GlobalKVConnector> global)
    : scheduler_tasks_(scheduler_tasks),
      host_(std::move(host)),
      global_(std::move(global)) {
  if (!global_) {
    return;
  }
  host_->set_snapshot_callback([this](int32_t dp_rank,
                                      std::vector<Block> blocks,
                                      const std::vector<BlockType>& types) {
    auto plan = global_->build_transfer_plan(
        GlobalKVConnector::SnapshotOption(dp_rank, std::move(blocks), types));
    CHECK(plan.hasValue());
    const auto status = global_->submit(std::move(*plan));
    CHECK(status.ok()) << status.message();
  });
}

HierarchyCacheConnector::~HierarchyCacheConnector() { shutdown(); }

void HierarchyCacheConnector::configure_store(KVStoreLookupConfig config) {
  CHECK(global_);
  global_->configure_lookup(std::move(config));
}

void HierarchyCacheConnector::bind_batch(BatchGroup* batches) {
  if (batches) {
    for (size_t rank = 0; rank < batches->size(); ++rank) {
      auto& batch = (*batches)[rank];
      if (!batch.empty()) {
        host_->prepare_prefill_writeback(rank, batch);
        host_->submit_restore(batch, rank);
      }
    }
  }
  host_->submit_pending();
}

bool HierarchyCacheConnector::submit_restore(Sequence& sequence) {
  return host_->submit_restore(sequence);
}

bool HierarchyCacheConnector::is_restoring(Sequence* sequence) const {
  return host_->is_loading(sequence);
}

bool HierarchyCacheConnector::needs_match(Sequence* sequence) const {
  return host_->needs_match(sequence);
}

void HierarchyCacheConnector::match_prefix(Sequence& sequence) {
  host_->lookup_prefix(sequence, sequence.kv_state().kv_cache_tokens_num())
      .mount(sequence);
}

HostCacheRestorePoint HierarchyCacheConnector::select_restore(
    Sequence* sequence,
    size_t max_copy_units,
    const PrefillRestoreSources* sources) const {
  return host_->select_load(sequence, max_copy_units, sources);
}

void HierarchyCacheConnector::trim_restore(
    Sequence* sequence,
    const HostCacheRestorePoint& selected) {
  host_->trim(sequence, selected);
}

void HierarchyCacheConnector::release_match(Sequence* sequence) {
  host_->release_match(sequence);
}

void HierarchyCacheConnector::prepare_restore(
    Sequence* sequence,
    size_t num_tokens,
    size_t restore_tokens,
    const std::map<BlockType, size_t>& previous_device_cached_blocks,
    PrefillRestoreBatch* batch) {
  host_->prepare_transfers(sequence,
                           num_tokens,
                           restore_tokens,
                           previous_device_cached_blocks,
                           batch);
}

void HierarchyCacheConnector::release_sequence(
    Sequence* sequence,
    const std::function<void()>& publish_device) {
  if (!host_->cancel_load(sequence) && publish_device) {
    publish_device();
    host_->save(sequence);
  }
}

bool HierarchyCacheConnector::has_pending_hbm_release() const {
  return host_->has_pending_hbm_release();
}

void HierarchyCacheConnector::prefetch(
    std::shared_ptr<Request> request,
    DoneCallback done,
    const KVCacheLookupExecutor& execute_lookup) {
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
    auto match =
        std::make_shared<KVConnector::PrefixMatch>(host_->lookup_prefix(
            sequence, sequence.kv_state().kv_cache_tokens_num()));
    auto probe = std::make_shared<HostKVConnector::StoreProbe>(
        host_->store_prefix_keys(sequence, match->tokens()));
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

    auto complete_lookup =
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
          auto dest = host_->allocate_cache(option);
          if (!dest.hasValue()) {
            finish_sequence();
            return;
          }
          std::unique_ptr<HostKVConnector::StoreReservation> reservation(
              static_cast<HostKVConnector::StoreReservation*>(dest->release()));
          auto plan =
              global_->build_transfer_plan(GlobalKVConnector::ReadOption(
                  seq->dp_rank(), request, std::move(reservation)));
          CHECK(plan.hasValue());
          const auto status = global_->submit(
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
        };
    const int32_t dp_rank = sequence.dp_rank();
    auto lookup = [this,
                   dp_rank,
                   request,
                   probe,
                   complete = std::move(complete_lookup),
                   active = lookups_.track(),
                   timer = Timer()]() mutable {
      GlobalKVConnector::LookupResult result = StoragePrefetchRequest{};
      if (!request->finished() && !request->cancelled()) {
        result = global_->match_store_prefix(dp_rank, *probe, timer);
      }
      scheduler_tasks_.post([complete = std::move(complete),
                             result = std::move(result)]() mutable {
        complete(std::move(result));
      });
      active.reset();
    };
    if (execute_lookup) {
      execute_lookup(std::move(lookup));
    } else {
      lookup();
    }
  }
}

void HierarchyCacheConnector::shutdown() {
  if (stopping_ || !global_) {
    return;
  }
  stopping_ = true;
  lookups_.wait();
  host_->finish_transfers();
  scheduler_tasks_.run_ready();
  host_->set_snapshot_callback({});
  global_->wait_for_io();
  scheduler_tasks_.run_ready();
}

}  // namespace xllm

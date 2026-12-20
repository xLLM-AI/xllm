/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include <folly/experimental/coro/Timeout.h>
#include <folly/fibers/BatchSemaphore.h>
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <utility>
#include <vector>

#include "core/kv_cache/transfer/lmcache/lmcache_client.h"
#include "core/kv_cache/transfer/lmcache/lmcache_store_backend.h"

namespace xllm {
namespace lmcache_client {
namespace {

struct LookupLimits {
  folly::fibers::BatchSemaphore slots;
  folly::fibers::BatchSemaphore bytes;
};

folly::coro::Task<bool> acquire(folly::fibers::BatchSemaphore& capacity,
                                size_t amount,
                                const StoreLookupContext& context) {
  using Clock = StoreLookupContext::Clock;
  if (context.stopped()) {
    co_return false;
  }
  if (!amount || capacity.try_wait(amount)) {
    co_return true;
  }
  if (context.deadline == Clock::time_point::max()) {
    co_await capacity.co_wait(amount);
    co_return true;
  }
  const auto remaining = std::chrono::ceil<std::chrono::microseconds>(
      context.deadline - Clock::now());
  if (remaining.count() <= 0) {
    co_return false;
  }
  // If a signal wins the race with the timer, the lease owns the permit
  // and must return it even when the deadline has just passed.
  auto result = co_await folly::coro::co_awaitTry(
      folly::coro::timeoutNoDiscard(capacity.co_wait(amount), remaining));
  if (result.hasException<folly::OperationCancelled>()) {
    co_return false;
  }
  result.value();
  co_return true;
}

class PrefixLease final : public StoreReadLease {
 public:
  PrefixLease(Client& client, LookupLimits& limits, StoreLookupContext context)
      : client_(client), limits_(limits), context_(std::move(context)) {}

  bool stopped() const { return context_.stopped(); }

  folly::coro::Task<bool> reserve_bytes(size_t bytes) {
    // An idle server can admit a single oversized Lookup. Give that prefix
    // exclusive access and let the server determine its actual hit length.
    bytes = std::min(bytes, limits_.bytes.getCapacity());
    if (!(co_await acquire(limits_.bytes, bytes, context_))) {
      co_return false;
    }
    reserved_bytes_ = bytes;
    co_return !stopped();
  }

  // Lookup expands a key with no worker_id across every TP shard and group.
  // Its result is an absolute token endpoint, even for a nonzero start.
  folly::coro::Task<std::optional<size_t>> lookup(
      const proto::StorePrefix& prefix,
      const proto::StorePrefixLayout& layout,
      BlockType type,
      size_t begin,
      size_t end) {
    const size_t chunk = layout.chunk_size();
    auto range = make_key(layout, prefix, type, begin, end);
    if (!range) {
      co_return std::nullopt;
    }
    auto& key = *range;
    const size_t stride = client_.service().chunk_size;
    // A compressed page or Linear checkpoint lives at its final native
    // chunk. LMCache sizes admission for every chunk in [start, end), even
    // when a recurrent group will only retain one checkpoint.
    if (chunk > stride) {
      key.set_start(key.end() - stride);
    }
    if (stopped()) {
      co_return begin;
    }
    const auto hit = co_await client_.lookup(key, context_);
    if (!hit || *hit < 0 || *hit > key.end() ||
        (*hit > key.start() && *hit % chunk) ||
        (*hit != 0 && *hit < key.start())) {
      LOG(ERROR) << "Invalid or unavailable LMCache prefix result";
      co_await client_.free_locks(key);
      co_await client_.end_session(key.request_id());
      co_return std::nullopt;
    }
    if (*hit <= key.start()) {
      if (!(co_await client_.end_session(key.request_id()))) {
        co_return std::nullopt;
      }
      co_return begin;
    }
    key.set_end(*hit);
    ranges_.push_back(std::move(key));
    co_return *hit / chunk;
  }

  size_t stride() const { return client_.service().chunk_size; }

  folly::SemiFuture<bool> finish() override { return retire().semi(); }

 private:
  folly::coro::Task<bool> retire() {
    bool ok = true;
    for (const auto& key : ranges_) {
      ok &= co_await client_.free_locks(key);
      ok &= co_await client_.end_session(key.request_id());
    }
    ranges_.clear();
    if (reserved_bytes_) {
      limits_.bytes.signal(reserved_bytes_);
    }
    limits_.slots.signal(1);
    co_return ok;
  }

  Client& client_;
  LookupLimits& limits_;
  const StoreLookupContext context_;
  size_t reserved_bytes_ = 0;
  std::vector<mp::IpcCacheServerKey> ranges_;
};

struct MissingPage {
  size_t unit;
  size_t page;
};

// A local page splits two remote ranges. Do not ask LMCache to prefetch
// through it, or probe a later range after a missing dependency.
folly::coro::Task<bool> lookup_attention(
    PrefixLease& lease,
    const proto::StorePrefix& prefix,
    BlockType type,
    const std::vector<proto::StorePrefixLayout>& layouts,
    std::span<const MissingPage> missing,
    size_t& limit) {
  const size_t chunk = layouts.front().chunk_size();
  const auto salt_for = [&prefix, type, missing, chunk](size_t index) {
    return salt_index(prefix, type, (missing[index].page + 1) * chunk);
  };
  size_t begin = 0;
  while (begin < missing.size() && missing[begin].unit < limit) {
    const size_t salt = salt_for(begin);
    size_t end = begin + 1;
    while (chunk == lease.stride() && end < missing.size() &&
           missing[end].unit < limit &&
           missing[end].page == missing[end - 1].page + 1 &&
           (prefix.multimodal_salts().empty() || salt_for(end) == salt)) {
      ++end;
    }
    const size_t first = missing[begin].page;
    size_t reach = missing[end - 1].page + 1;
    for (const auto& layout : layouts) {
      const auto hit =
          co_await lease.lookup(prefix, layout, type, first, reach);
      if (!hit) {
        co_return false;
      }
      reach = *hit;
      if (reach == first) {
        break;
      }
    }
    if (reach != missing[end - 1].page + 1) {
      limit = missing[begin + reach - first].unit;
      break;
    }
    begin = end;
  }
  co_return true;
}

using Layouts = std::map<BlockType, std::vector<proto::StorePrefixLayout>>;

class Metadata final : public KVStoreMetadata {
 public:
  Metadata(const KVStoreConnectionConfig& options, std::vector<Layouts> layouts)
      : client_(options),
        layouts_(std::move(layouts)),
        limits_{folly::fibers::BatchSemaphore(options.max_inflight_lookups),
                folly::fibers::BatchSemaphore(
                    client_.service().prefetch_budget_bytes)} {}

  bool connected() const { return client_.service().chunk_size != 0; }
  bool needs_token_prefix() const override { return true; }

  LookupFuture lookup_prefix(uint32_t dp_rank,
                             const StoragePrefetchRequest& candidates,
                             size_t required_tail_units,
                             StoreLookupContext context) override {
    // Direct metadata callers can omit the scheduler's earlier deadline.
    if (client_.timeout().count()) {
      context.deadline =
          std::min(context.deadline,
                   StoreLookupContext::Clock::now() + client_.timeout());
    }
    return lookup(layouts_.at(dp_rank),
                  candidates,
                  required_tail_units,
                  std::move(context))
        .semi();
  }

 private:
  folly::coro::Task<StorePrefixMatch> lookup(
      const Layouts& layouts,
      const StoragePrefetchRequest& candidates,
      size_t required_tail_units,
      StoreLookupContext context) {
    // One slot covers every range and TP shard of a logical prefix. A hit
    // pins L1 until the Workers finish and the lookup locks are released.
    if (!(co_await acquire(limits_.slots, /*amount=*/1, context))) {
      co_return StoreLookup{};
    }
    auto lease =
        std::make_unique<PrefixLease>(client_, limits_, std::move(context));
    auto selected =
        co_await find_prefix(layouts, candidates, required_tail_units, *lease);
    if (selected && !selected->units.empty() && !lease->stopped()) {
      co_return StoreLookup{std::move(*selected), std::move(lease)};
    }
    const bool released = co_await lease->finish();
    if (!selected || !released) {
      co_return folly::makeUnexpected(
          std::string("LMCache prefix lookup failed"));
    }
    co_return StoreLookup{};
  }

  folly::coro::Task<std::optional<StoragePrefetchRequest>> find_prefix(
      const Layouts& layouts,
      const StoragePrefetchRequest& candidates,
      size_t required_tail_units,
      PrefixLease& lease) {
    const auto& blocks = candidates.transfer_infos;
    if (blocks.empty() || !blocks.front().store_prefix) {
      LOG(ERROR) << "LMCache lookup requires a token prefix";
      co_return std::nullopt;
    }
    const auto& prefix = *blocks.front().store_prefix;
    size_t limit = candidates.units.size();
    std::map<BlockType, std::vector<MissingPage>> attention;
    // Reserve the whole restore before pinning any pages. LMCache admits
    // individual ranges in order, so a queued range must not block a
    // checkpoint on bytes held by this same reader.
    size_t bytes = 0;
    bool budgeted_checkpoint = false;
    size_t begin = 0;
    for (size_t i = 0; i < limit; ++i) {
      const auto& unit = candidates.units[i];
      for (size_t j = begin; j < unit.end; ++j) {
        const auto& block = blocks[j];
        auto it = layouts.find(block.block_type);
        if (it == layouts.end()) {
          LOG(ERROR) << "Missing LMCache layout for block type "
                     << static_cast<int32_t>(block.block_type);
          co_return std::nullopt;
        }
        if (j < unit.gated_end) {
          attention[block.block_type].push_back({i, block.store_page});
        }
        if (block.block_type == BlockType::LINEAR) {
          if (budgeted_checkpoint) {
            continue;
          }
          budgeted_checkpoint = true;
        }
        for (const auto& layout : it->second) {
          bytes += layout.l1_bytes_per_page();
        }
      }
      begin = unit.end;
    }
    if (!(co_await lease.reserve_bytes(bytes))) {
      co_return StoragePrefetchRequest{};
    }
    for (const auto& [type, pages] : attention) {
      if (!(co_await lookup_attention(
              lease, prefix, type, layouts.at(type), pages, limit))) {
        co_return std::nullopt;
      }
    }

    std::vector<uint8_t> present(blocks.size(), 0);
    begin = 0;
    for (size_t i = 0; i < limit; ++i) {
      const auto& unit = candidates.units[i];
      std::fill(present.begin() + begin, present.begin() + unit.gated_end, 1);
      begin = unit.end;
    }
    // Probe the terminal state only. For a recurrent model this is one
    // checkpoint across all TP shards. A sliding window can span more units.
    size_t consecutive = 0;
    for (size_t i = limit; i > 0 && consecutive < required_tail_units; --i) {
      if (lease.stopped()) {
        co_return StoragePrefetchRequest{};
      }
      const auto& unit = candidates.units[i - 1];
      bool complete = true;
      for (size_t j = unit.gated_end; j < unit.end && complete; ++j) {
        const auto& block = blocks[j];
        const size_t page = block.store_page;
        for (const auto& layout : layouts.at(block.block_type)) {
          const auto hit = co_await lease.lookup(
              prefix, layout, block.block_type, page, page + 1);
          if (!hit) {
            co_return std::nullopt;
          }
          if (*hit != page + 1) {
            complete = false;
            break;
          }
        }
      }
      if (complete) {
        ++consecutive;
        std::fill(
            present.begin() + unit.gated_end, present.begin() + unit.end, 1);
      } else {
        consecutive = 0;
      }
    }
    co_return candidates.select_present_prefix(present, required_tail_units);
  }

  Client client_;
  const std::vector<Layouts> layouts_;
  LookupLimits limits_;
};

}  // namespace
}  // namespace lmcache_client

std::unique_ptr<KVStoreMetadata> make_lmcache_store_metadata(
    const KVStoreConnectionConfig& options,
    std::vector<StoreKeyPrefixes> descriptors) {
  std::vector<lmcache_client::Layouts> layouts(descriptors.size());
  for (size_t i = 0; i < descriptors.size(); ++i) {
    for (const auto& [type, entries] : descriptors[i]) {
      for (const auto& bytes : entries) {
        auto& group = layouts[i][type];
        auto& layout = group.emplace_back();
        if (!layout.ParseFromString(bytes) || !layout.chunk_size() ||
            !layout.world_size() || !layout.l1_bytes_per_page() ||
            layout.model_name().empty() ||
            layout.chunk_size() != group.front().chunk_size()) {
          LOG(ERROR) << "Invalid LMCache registration descriptor";
          return nullptr;
        }
      }
    }
  }
  auto metadata =
      std::make_unique<lmcache_client::Metadata>(options, std::move(layouts));
  if (!metadata->connected()) {
    return nullptr;
  }
  return metadata;
}

}  // namespace xllm

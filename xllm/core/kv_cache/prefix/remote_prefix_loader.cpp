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

#include "core/kv_cache/prefix/remote_prefix_loader.h"

#include <algorithm>
#include <utility>

#include "core/framework/request/request.h"
#include "core/framework/request/sequence.h"
#include "core/kv_cache/layout/cache_restore.h"

namespace xllm {

namespace {

bool append_prefetch_transfer(StoragePrefetchRequest& request,
                              BlockType type,
                              size_t block_index,
                              const KVCacheState& host_state) {
  const Slice<Block> blocks = host_state.blocks(type);
  if (block_index >= blocks.size() || !blocks[block_index].is_valid()) {
    return false;
  }
  request.transfer_infos.emplace_back(
      /*src_id=*/-1,
      /*dst_id=*/blocks[block_index].id(),
      blocks[block_index].get_immutable_hash_value(),
      TransferType::G2H,
      type);
  return true;
}

StoragePrefetchRequest build_prefetch_request(
    const Sequence& sequence,
    const CompositeBlockManager& host_manager) {
  const KVCacheState& host_state = sequence.host_kv_state();
  switch (host_manager.leaf_combination()) {
    case CompositeBlockManager::LeafCombination::FLAT_KV: {
      const Slice<Block> kv_blocks = host_state.blocks(BlockType::KV);
      if (kv_blocks.empty()) {
        return {};
      }
      const size_t block_size =
          host_manager.leaf_of(BlockType::KV)->block_size();
      const size_t base_units = host_state.shared_tokens_num() / block_size;
      if (base_units >= kv_blocks.size()) {
        return {};
      }

      StoragePrefetchRequest request;
      request.units.reserve(kv_blocks.size() - base_units);
      request.transfer_infos.reserve(kv_blocks.size() - base_units);
      for (size_t unit = base_units; unit < kv_blocks.size(); ++unit) {
        if (!append_prefetch_transfer(
                request, BlockType::KV, unit, host_state)) {
          break;
        }
        PrefetchUnit& prefetch_unit = request.units.emplace_back();
        prefetch_unit.gated_end = request.transfer_infos.size();
        prefetch_unit.end = prefetch_unit.gated_end;
      }
      return request;
    }
    case CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR: {
      const Slice<Block> kv_blocks = host_state.blocks(BlockType::KV);
      const Slice<Block> linear_blocks = host_state.blocks(BlockType::LINEAR);
      if (kv_blocks.empty() || linear_blocks.empty()) {
        return {};
      }
      const size_t kv_block_size =
          host_manager.leaf_of(BlockType::KV)->block_size();
      const size_t unit_size =
          host_manager.leaf_of(BlockType::LINEAR)->block_size();
      const size_t base_units = host_state.shared_tokens_num() / unit_size;
      if (base_units >= linear_blocks.size()) {
        return {};
      }

      StoragePrefetchRequest request;
      const size_t unit_count = linear_blocks.size() - base_units;
      request.units.reserve(unit_count);
      request.transfer_infos.reserve(
          linear_blocks.size() * unit_size / kv_block_size -
          base_units * unit_size / kv_block_size + unit_count);
      for (size_t unit = base_units; unit < linear_blocks.size(); ++unit) {
        const size_t unit_begin = request.transfer_infos.size();
        const size_t kv_begin = unit * unit_size / kv_block_size;
        const size_t kv_end = (unit + 1) * unit_size / kv_block_size;
        for (size_t block_index = kv_begin; block_index < kv_end;
             ++block_index) {
          if (!append_prefetch_transfer(
                  request, BlockType::KV, block_index, host_state)) {
            break;
          }
        }
        if (request.transfer_infos.size() - unit_begin != kv_end - kv_begin) {
          request.transfer_infos.erase(
              request.transfer_infos.begin() + unit_begin,
              request.transfer_infos.end());
          break;
        }
        PrefetchUnit& prefetch_unit = request.units.emplace_back();
        prefetch_unit.has_non_gated = true;
        prefetch_unit.gated_end = request.transfer_infos.size();
        if (linear_blocks[unit].is_valid()) {
          append_prefetch_transfer(
              request, BlockType::LINEAR, unit, host_state);
        }
        prefetch_unit.end = request.transfer_infos.size();
      }
      return request;
    }
    case CompositeBlockManager::LeafCombination::SWA_COMPRESSED: {
      const Slice<Block> c4_blocks = host_state.blocks(BlockType::C4);
      const Slice<Block> c128_blocks = host_state.blocks(BlockType::C128);
      if (c4_blocks.empty() || c128_blocks.empty()) {
        return {};
      }
      const BlockManager* swa_leaf = host_manager.leaf_of(BlockType::SWA);
      const size_t swa_block_size =
          swa_leaf == nullptr ? 0 : swa_leaf->block_size();
      const size_t c4_block_size =
          host_manager.leaf_of(BlockType::C4)->block_size();
      const size_t unit_size =
          host_manager.leaf_of(BlockType::C128)->block_size();
      const size_t base_units = host_state.shared_tokens_num() / unit_size;
      if (base_units >= c128_blocks.size()) {
        return {};
      }

      StoragePrefetchRequest request;
      const size_t units_per_request = c128_blocks.size() - base_units;
      const size_t window_span =
          swa_leaf == nullptr
              ? 0
              : std::min<size_t>(swa_leaf->options().swa_blocks_per_seq(),
                                 unit_size / swa_block_size);
      request.units.reserve(units_per_request);
      request.transfer_infos.reserve(
          units_per_request * (unit_size / c4_block_size + 1 + window_span));
      for (size_t unit = base_units; unit < c128_blocks.size(); ++unit) {
        const size_t unit_begin = request.transfer_infos.size();
        const size_t c4_begin = unit * unit_size / c4_block_size;
        const size_t c4_end = (unit + 1) * unit_size / c4_block_size;
        for (size_t block_index = c4_begin; block_index < c4_end;
             ++block_index) {
          if (!append_prefetch_transfer(
                  request, BlockType::C4, block_index, host_state)) {
            break;
          }
        }
        if (request.transfer_infos.size() - unit_begin != c4_end - c4_begin ||
            !append_prefetch_transfer(
                request, BlockType::C128, unit, host_state)) {
          request.transfer_infos.erase(
              request.transfer_infos.begin() + unit_begin,
              request.transfer_infos.end());
          break;
        }

        PrefetchUnit& prefetch_unit = request.units.emplace_back();
        prefetch_unit.has_non_gated = true;
        prefetch_unit.gated_end = request.transfer_infos.size();
        if (window_span != 0) {
          const size_t swa_end = (unit + 1) * unit_size / swa_block_size;
          const size_t swa_begin = swa_end - std::min(swa_end, window_span);
          for (size_t block_index = swa_begin; block_index < swa_end;
               ++block_index) {
            if (!append_prefetch_transfer(
                    request, BlockType::SWA, block_index, host_state)) {
              request.transfer_infos.erase(
                  request.transfer_infos.begin() + prefetch_unit.gated_end,
                  request.transfer_infos.end());
              break;
            }
          }
        }
        prefetch_unit.end = request.transfer_infos.size();
      }
      return request;
    }
    case CompositeBlockManager::LeafCombination::UNSUPPORTED:
      return {};
  }
  return {};
}

}  // namespace

RemotePrefixLoader::RemotePrefixLoader(
    HostPrefixCache& host_cache,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator)
    : host_cache_(host_cache),
      transfer_coordinator_(std::move(transfer_coordinator)),
      prefetch_disabled_(host_cache.host_managers_.size(), false) {}

RemotePrefixLoader::~RemotePrefixLoader() { shutdown(); }

void RemotePrefixLoader::shutdown() {
  stopping_.store(true, std::memory_order_release);
  transfers_.wait();
  drain_completions();
}

void RemotePrefixLoader::set_completion_callback(CompletionCallback callback) {
  CompletionCallback notify;
  {
    std::lock_guard<std::mutex> lock(completion_mutex_);
    completion_callback_ = std::move(callback);
    if (!completions_.empty()) {
      notify = completion_callback_;
    }
  }
  if (notify) {
    notify();
  }
}

void RemotePrefixLoader::drain_completions() {
  std::deque<PrefetchCompletion> completed;
  {
    std::lock_guard<std::mutex> lock(completion_mutex_);
    completed.swap(completions_);
  }
  for (auto& completion : completed) {
    complete(std::move(completion));
  }
}

void RemotePrefixLoader::quarantine(PrefetchOperation& operation) {
  const int32_t dp_rank = operation.sequence->dp_rank();
  quarantined_leases_.emplace_back(std::move(operation.lease));
  operation.sequence->host_kv_state().reset();
  operation.sequence->clear_host_cache_match();
  prefetch_disabled_[dp_rank] = true;
  LOG(ERROR)
      << "Mooncake prefetch interrupted without remote-write completion; "
         "reserved host blocks quarantined and storage prefetch disabled "
         "until restart: dp_rank="
      << dp_rank;
}

void RemotePrefixLoader::complete(PrefetchCompletion completion) {
  PrefetchOperation& operation = completion.operation;
  Sequence* sequence = operation.sequence;
  auto* host_manager = host_cache_.host_managers_[sequence->dp_rank()].get();
  KVCacheState& host_state = sequence->host_kv_state();
  const PrefetchSummary& summary = completion.summary;
  if (!completion.workers_quiescent) {
    quarantine(operation);
  } else if ((operation.unit_count != 0 &&
              summary.gated_hits.size() != operation.unit_count) ||
             operation.request->finished() || operation.request->cancelled()) {
    host_state.reset();
  } else {
    const size_t unit_size = operation.unit_size;
    const size_t gated_tokens = DenseCacheRestore(unit_size).contiguous_tokens(
        summary.gated_hits.size(),
        [&](size_t index) { return summary.gated_hits[index] != 0; });
    size_t final_tokens = operation.base_tokens + gated_tokens;
    const CompositeBlockManager::LeafCombination combination =
        host_manager->leaf_combination();
    if (combination == CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR) {
      final_tokens =
          operation.base_tokens +
          RecurrentCacheRestore(unit_size).select_tokens(
              gated_tokens, summary.non_gated_hits.size(), [&](size_t index) {
                return summary.non_gated_hits[index] != 0;
              });
    } else if (combination ==
               CompositeBlockManager::LeafCombination::SWA_COMPRESSED) {
      // Store reports a complete optional tail per unit. A miss invalidates
      // later windows until enough consecutive unit tails cover the window.
      size_t required_non_gated_hits = 1;
      if (const BlockManager* swa = host_manager->leaf_of(BlockType::SWA)) {
        required_non_gated_hits =
            (swa->options().swa_blocks_per_seq() * swa->block_size() +
             unit_size - 1) /
            unit_size;
      }
      size_t consecutive_non_gated_hits = required_non_gated_hits;
      const size_t inspect =
          std::min(gated_tokens / unit_size, summary.non_gated_hits.size());
      final_tokens = operation.base_tokens;
      for (size_t index = 0; index < inspect; ++index) {
        consecutive_non_gated_hits = summary.non_gated_hits[index] != 0
                                         ? consecutive_non_gated_hits + 1
                                         : 0;
        if (consecutive_non_gated_hits >= required_non_gated_hits) {
          final_tokens = operation.base_tokens + (index + 1) * unit_size;
        }
      }
    }
    host_manager->trim_prefetch_blocks(*sequence, final_tokens);
    host_state.set_kv_cache_tokens_num(final_tokens);
    host_state.set_prefix_cache_matched();
  }
  // Retire unaccepted destinations before returning the request to admission.
  operation.lease.reset();
  operation.finish_sequence();
}

void RemotePrefixLoader::prefetch(std::shared_ptr<Request> request,
                                  DoneCallback done) {
  CHECK(request != nullptr);
  CHECK(done != nullptr);
  if (request->sequences().empty()) {
    done(std::move(request));
    return;
  }

  const size_t sequence_count = request->sequences().size();
  auto remaining = std::make_shared<size_t>(sequence_count);
  auto finish_sequence =
      [request, remaining, done = std::move(done)]() mutable {
        if (--*remaining == 0) {
          done(std::move(request));
        }
      };
  for (const auto& prefill_sequence : request->sequences()) {
    Sequence* sequence = prefill_sequence.get();
    CHECK(sequence != nullptr);
    CHECK(!sequence->has_any_blocks())
        << "Mooncake prefetch admission requires an empty Sequence state.";

    const int32_t dp_rank = sequence->dp_rank();
    if (prefetch_disabled_[dp_rank] ||
        host_cache_.host_managers_[dp_rank] == nullptr) {
      finish_sequence();
      continue;
    }
    auto* host_manager = host_cache_.host_managers_[dp_rank].get();
    const CompositeBlockManager::LeafCombination combination =
        host_manager->leaf_combination();
    const CompositeBlockManager::LegacyLeafMap& host_leaves =
        host_manager->leaf_entries();
    BlockType unit_type = BlockType::KV;
    if (combination == CompositeBlockManager::LeafCombination::SWA_COMPRESSED) {
      unit_type = BlockType::C128;
    } else if (combination ==
               CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR) {
      unit_type = BlockType::LINEAR;
    }
    const auto unit_leaf = host_leaves.find(unit_type);
    CHECK(unit_leaf != host_leaves.end());
    const size_t unit_size = unit_leaf->second.leaf->block_size();
    if (unit_type == BlockType::LINEAR) {
      const auto kv_leaf = host_leaves.find(BlockType::KV);
      CHECK(kv_leaf != host_leaves.end());
      CHECK_EQ(unit_size % kv_leaf->second.leaf->block_size(), 0u);
    }
    size_t cacheable_tokens =
        DenseCacheRestore::prefix_limit(sequence->num_tokens());
    for (const auto& [type, entry] : host_leaves) {
      const size_t num_lookahead_tokens =
          entry.leaf->options().num_lookahead_tokens();
      const size_t block_size = entry.leaf->block_size();
      const size_t hashable_tokens =
          num_hash_blocks(num_lookahead_tokens,
                          sequence->hash_tokens(num_lookahead_tokens).size(),
                          block_size) *
          block_size;
      cacheable_tokens = std::min(cacheable_tokens, hashable_tokens);
    }
    const size_t target_tokens = (cacheable_tokens / unit_size) * unit_size;

    host_manager->allocate_shared_for_sequence(sequence);
    // Publish the Host prefix only after Store completion validates all units.
    sequence->host_kv_state().set_prefix_cache_matched(false);
    const size_t base_tokens = sequence->host_kv_state().kv_cache_tokens_num();

    for (const auto& [type, entry] : host_leaves) {
      entry.leaf->allocate_for_prefetch(sequence, target_tokens);
    }

    StoragePrefetchRequest storage_request =
        build_prefetch_request(*sequence, *host_manager);
    auto storage_request_ptr = std::make_shared<const StoragePrefetchRequest>(
        std::move(storage_request));
    const size_t unit_count = storage_request_ptr->units.size();

    size_t retained_count = 0;
    for (const auto& [type, entry] : host_leaves) {
      retained_count += sequence->host_kv_state().blocks(type).size();
    }
    std::vector<Block> retained_blocks;
    retained_blocks.reserve(retained_count);
    for (const auto& [type, entry] : host_leaves) {
      for (const Block& block : sequence->host_kv_state().blocks(type)) {
        if (block.is_valid()) {
          retained_blocks.emplace_back(block);
        }
      }
    }
    PrefetchOperation operation{
        request,
        sequence,
        base_tokens,
        unit_size,
        unit_count,
        std::make_shared<KVCacheBlockLease>(std::move(retained_blocks)),
        finish_sequence};
    auto tracked = transfers_.track();
    auto finalize =
        [this, operation = std::move(operation), tracked = std::move(tracked)](
            PrefetchSummary summary, bool workers_quiescent) mutable {
          CompletionCallback notify;
          {
            std::lock_guard<std::mutex> lock(completion_mutex_);
            completions_.emplace_back(PrefetchCompletion{
                std::move(operation), std::move(summary), workers_quiescent});
            notify = completion_callback_;
          }
          if (notify) {
            notify();
          }
          tracked.reset();
        };

    if (unit_count == 0) {
      finalize(PrefetchSummary{}, /*workers_quiescent=*/true);
      continue;
    }

    CHECK(transfer_coordinator_ != nullptr)
        << "Mooncake prefetch requires a KV cache transfer coordinator.";
    transfer_coordinator_->prefetch_from_storage(
        dp_rank,
        storage_request_ptr,
        [this, request]() {
          return stopping_.load(std::memory_order_acquire) ||
                 request->finished() || request->cancelled();
        },
        std::move(finalize));
  }
}

}  // namespace xllm

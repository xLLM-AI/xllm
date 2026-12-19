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

#include "core/kv_cache/connector/host_kv_connector.h"

#include <absl/strings/escaping.h>
#include <folly/executors/InlineExecutor.h>

#include <algorithm>
#include <iterator>
#include <unordered_set>
#include <utility>

#include "core/framework/batch/batch_group.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/multimodal/content_hash.h"
#include "core/framework/request/sequence.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/block/concurrent_block_manager_impl.h"
#include "core/kv_cache/block/linear_state_block_manager.h"
#include "core/kv_cache/block/sliding_window_block_manager.h"
#include "core/kv_cache/connector/prefill_restore_batch.h"
#include "core/kv_cache/manager/kv_cache_manager_options.h"
#include "core/util/uuid.h"
#include "kv_cache.pb.h"

namespace xllm {

namespace {
void trim_blocks_from_back(std::vector<Block>& blocks, size_t keep) {
  if (blocks.size() <= keep) {
    return;
  }
  std::vector<Block> dropped;
  dropped.reserve(blocks.size() - keep);
  for (size_t i = keep; i < blocks.size(); ++i) {
    dropped.emplace_back(std::move(blocks[i]));
  }
  blocks.resize(keep);
  Block::release(std::move(dropped));
}

void capture_prefix_data(
    HostPrefixWrite& write,
    Sequence& sequence,
    const BlockManager& leaf,
    size_t block_index,
    const std::shared_ptr<const proto::StorePrefix>& prefix) {
  write.store_page = block_index;
  write.store_prefix = prefix;
  const auto& journal = leaf.options().event_journal();
  if (!journal || !journal->enabled()) {
    return;
  }
  const size_t block_size = leaf.block_size();
  const size_t lookahead = leaf.options().num_lookahead_tokens();
  const auto tokens = sequence.hash_tokens(lookahead);
  const auto hashes = sequence.block_hashes(block_size, lookahead);
  const size_t begin = block_index * block_size;
  write.event_data = PrefixCacheEventData{
      block_index == 0
          ? std::string()
          : KVCacheEventJournal::encode_hash(hashes[block_index - 1].data),
      std::vector<int32_t>(tokens.begin() + begin,
                           tokens.begin() + begin + block_size),
      static_cast<uint32_t>(block_index)};
}

void finalize_host_blocks(bool publish,
                          std::vector<Block> host_blocks,
                          const std::vector<BlockType>& block_types,
                          std::vector<PrefixCacheEventData> event_data,
                          const CompositeBlockManager& host_manager) {
  CHECK_EQ(host_blocks.size(), block_types.size());
  struct HostBlocks {
    std::vector<Block> blocks;
    std::vector<PrefixCacheEventData> event_data;
  };
  std::unordered_map<BlockType, HostBlocks> blocks_by_type;
  for (size_t i = 0; i < host_blocks.size(); ++i) {
    auto& batch = blocks_by_type[block_types[i]];
    batch.blocks.emplace_back(std::move(host_blocks[i]));
    if (!event_data.empty()) {
      batch.event_data.emplace_back(std::move(event_data[i]));
    }
  }

  for (auto& [type, batch] : blocks_by_type) {
    BlockManager* leaf = host_manager.leaf_of(type);
    if (leaf == nullptr) {
      LOG(ERROR) << "Missing Host block manager for block type "
                 << static_cast<int32_t>(type);
      continue;
    }
    if (publish) {
      leaf->cache(batch.blocks, std::move(batch.event_data));
    }
    Block::release(std::move(batch.blocks));
  }
}

}  // namespace

HostKVConnector::HostKVConnector(
    SchedulerTaskQueue& scheduler_tasks,
    MultiDPGroupBlockManager& device_managers,
    const KVCacheManagerOptions& options,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator)
    : KVConnector(scheduler_tasks),
      device_managers_(device_managers),
      transfer_coordinator_(std::move(transfer_coordinator)),
      pending_writes_(device_managers.size()),
      layerwise_host_offload_(options.layerwise_host_offload()) {
  const size_t host_pool_count =
      options.share_fabric_host_storage() ? 1 : device_managers.size();
  host_managers_.reserve(host_pool_count);

  std::map<BlockType, uint32_t> host_capacities =
      options.host_num_blocks_by_type();
  if (host_capacities.empty() && options.host_num_blocks() > 0) {
    host_capacities.emplace(BlockType::KV, options.host_num_blocks());
  }

  for (size_t i = 0; i < host_pool_count; ++i) {
    CompositeBlockManager::PartitionMap host_partitions;
    auto& composite = device_managers.at(i);
    const CompositeBlockManager::LeafCombination combination =
        composite.leaf_combination();
    switch (combination) {
      case CompositeBlockManager::LeafCombination::FLAT_KV:
      case CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR:
      case CompositeBlockManager::LeafCombination::SWA_COMPRESSED:
        break;
      case CompositeBlockManager::LeafCombination::UNSUPPORTED:
        CHECK(!options.enable_prefix_cache())
            << "Unsupported prefix-cache leaf combination";
        break;
    }
    const CompositeBlockManager::LegacyLeafMap& device_leaves =
        composite.leaf_entries();
    for (const auto& [type, num_blocks] : host_capacities) {
      const auto device_leaf_it = device_leaves.find(type);
      if (device_leaf_it == device_leaves.end() || num_blocks == 0) {
        continue;
      }
      BlockManager::Options host_options =
          device_leaf_it->second.leaf->options();
      host_options.num_blocks(num_blocks)
          .enable_vmm_kvcache(false)
          .enable_disagg_pd(options.enable_disagg_pd())
          .enable_kvcache_store(options.enable_kvcache_store())
          .enable_host_offload(options.enable_host_offload());
      if (host_options.event_journal()) {
        KVCacheEventScope scope = host_options.event_scope();
        scope.medium = "cpu";
        if (options.share_fabric_host_storage()) {
          scope.shared_dp_size = static_cast<int32_t>(device_managers.size());
        }
        host_options.event_scope(scope);
      }

      std::unique_ptr<BlockManager> leaf;
      if (type == BlockType::SWA) {
        leaf = std::make_unique<SlidingWindowBlockManager>(host_options);
      } else if (type == BlockType::LINEAR) {
        leaf = std::make_unique<HostLinearStateBlockManager>(host_options);
      } else {
        leaf = std::make_unique<BlockManagerImpl>(host_options);
      }
      if (host_options.enable_disagg_pd() ||
          host_options.enable_kvcache_store() ||
          host_options.enable_host_offload()) {
        leaf = std::make_unique<ConcurrentBlockManagerImpl>(std::move(leaf));
      }
      const CachePartitionId partition_id = leaf->partition_id();
      host_partitions.emplace(
          partition_id,
          CompositeBlockManager::LeafEntry{std::move(leaf),
                                           /*participates_in_admission=*/false,
                                           type});
    }
    if (host_partitions.empty()) {
      host_managers_.emplace_back(nullptr);
    } else {
      host_managers_.emplace_back(std::make_unique<CompositeBlockManager>(
          std::move(host_partitions),
          composite.options(),
          CompositeBlockManager::CacheTier::HOST));
    }
  }
}

HostKVConnector::~HostKVConnector() {
  // The scheduler may already have released the requests. Retire late loads
  // without publishing through their borrowed Sequence pointers.
  loading_sequences_.clear();
  wait_for_transfers();
  scheduler_tasks_.run_ready();
  for (auto& queue : pending_writes_) {
    std::shared_ptr<HostPrefixWrite> pair;
    while (queue.try_dequeue(pair)) {
      std::vector<Block> abandoned;
      abandoned.reserve(2);
      abandoned.emplace_back(std::move(pair->src));
      abandoned.emplace_back(std::move(pair->dst));
      Block::release(std::move(abandoned));
      pair.reset();
    }
  }
}

void HostKVConnector::prepare_transfers(
    Sequence* sequence,
    size_t num_tokens,
    size_t restore_tokens,
    const std::map<BlockType, size_t>& previous_device_cached_blocks,
    PrefillRestoreBatch* batch) {
  auto* host = host_manager(sequence->dp_rank());
  if (host != nullptr && !host->allocate_sequence(sequence, num_tokens)) {
    host->release_out_of_window_for_sequence(sequence);
  }
  prepare_load(sequence, restore_tokens, previous_device_cached_blocks, batch);
  save(sequence,
       /*defer_checkpoint=*/layerwise_host_offload_ &&
           sequence->is_prefill_stage());
}

bool HostKVConnector::has_pending_hbm_release() const {
  const auto alive = [](const auto& lease) { return !lease.expired(); };
  if (std::any_of(
          host_restore_leases_.begin(), host_restore_leases_.end(), alive) ||
      std::any_of(
          host_write_leases_.begin(), host_write_leases_.end(), alive)) {
    return true;
  }
  return std::any_of(pending_writes_.begin(),
                     pending_writes_.end(),
                     [](const auto& queue) { return queue.size_approx() > 0; });
}

void HostKVConnector::release_match(Sequence* sequence) {
  CHECK(sequence != nullptr);
  KVCacheState& host_state = sequence->host_kv_state();
  host_state.reset();
  sequence->clear_host_cache_match();
}

void HostKVConnector::trim(Sequence* sequence,
                           const HostCacheRestorePoint& selected_restore) {
  CHECK(sequence != nullptr);
  const int32_t dp_rank = sequence->dp_rank();
  const size_t restore_tokens = selected_restore.restore_target_tokens;
  KVCacheState& hbm_state = sequence->kv_state();
  KVCacheState& host_state = sequence->host_kv_state();
  const size_t matched_tokens = sequence->kv_cache_tokens_num();
  CHECK_LE(hbm_state.kv_cache_tokens_num(), restore_tokens);
  CHECK_LE(restore_tokens, matched_tokens);

  const auto& composite = device_managers_.at(dp_rank);
  for (const auto& [type, entry] : composite.leaf_entries()) {
    if (type == BlockType::EMBEDDING || type == BlockType::LINEAR) {
      continue;
    }
    const size_t block_size = entry.leaf->block_size();
    const size_t keep = restore_tokens / block_size;
    host_state.set_num_cached_blocks(
        type, std::min(host_state.num_cached_blocks(type), keep));
    const Slice<Block> current = hbm_state.blocks(type);
    if (current.size() <= keep) {
      continue;
    }

    const size_t shared = std::min(hbm_state.shared_blocks_num(type), keep);
    const size_t cached = std::min(hbm_state.num_cached_blocks(type), keep);
    std::vector<Block> blocks = std::move(*hbm_state.mutable_blocks(type));
    trim_blocks_from_back(blocks, keep);
    if (blocks.empty()) {
      hbm_state.erase_blocks(type);
    } else {
      hbm_state.replace_composite_blocks(
          type, std::move(blocks), shared, cached);
    }
  }

  host_state.set_kv_cache_tokens_num(
      std::min(host_state.kv_cache_tokens_num(), restore_tokens));
  sequence->set_host_cache_restore(restore_tokens, selected_restore.copy_units);
}

void HostKVConnector::prepare_load(
    Sequence* sequence,
    size_t restore_tokens,
    const std::map<BlockType, size_t>& previous_device_cached_blocks,
    PrefillRestoreBatch* batch) {
  const int32_t dp_rank = sequence->dp_rank();
  KVCacheState& hbm_state = sequence->kv_state();
  KVCacheState& host_state = sequence->host_kv_state();
  const auto* host = host_manager(dp_rank);
  const bool already_restoring = is_loading(sequence);
  std::vector<Block> restore_blocks;
  std::vector<BlockTransferInfo> mappings;
  if (host != nullptr && !already_restoring) {
    const size_t host_cached_tokens = host_state.kv_cache_tokens_num();
    const size_t hbm_cached_tokens = hbm_state.kv_cache_tokens_num();
    if (host_cached_tokens > hbm_cached_tokens) {
      const auto queue_restore =
          [&](const Block& host_block, Block& hbm_block, BlockType type) {
            hbm_block.set_hash_value(host_block.get_immutable_hash_value());
            mappings.emplace_back(host_block.id(),
                                  hbm_block.id(),
                                  host_block.get_immutable_hash_value(),
                                  TransferType::H2D,
                                  type);
            restore_blocks.emplace_back(host_block);
            restore_blocks.emplace_back(hbm_block);
          };
      for (const auto& [type, entry] : host->leaf_entries()) {
        if (type == BlockType::LINEAR) {
          std::vector<Block>* host_blocks = host_state.mutable_blocks(type);
          std::vector<Block>* hbm_blocks = hbm_state.mutable_blocks(type);
          const size_t checkpoint_count =
              host_cached_tokens / entry.leaf->block_size();
          CHECK_GT(checkpoint_count, 0u);
          CHECK_LE(checkpoint_count, host_blocks->size());
          CHECK(!hbm_blocks->empty());
          const Block& host_source = (*host_blocks)[checkpoint_count - 1];
          CHECK(host_source.is_valid());
          CHECK(hbm_blocks->back().is_valid());
          CHECK(!hbm_blocks->back().is_shared());
          if (hbm_blocks->size() > 1) {
            // The Host checkpoint supersedes the older HBM read source.
            std::vector<Block> superseded_blocks;
            superseded_blocks.reserve(hbm_blocks->size() - 1);
            for (auto it = hbm_blocks->begin(); it != hbm_blocks->end() - 1;
                 ++it) {
              superseded_blocks.emplace_back(std::move(*it));
            }
            hbm_blocks->erase(hbm_blocks->begin(), hbm_blocks->end() - 1);
            Block::release(std::move(superseded_blocks));
          }
          hbm_state.set_shared_blocks_num(type, 0);
          hbm_state.set_num_cached_blocks(type, checkpoint_count);
          Block& restore_block = hbm_blocks->back();
          queue_restore(host_source, restore_block, type);
          continue;
        }

        const size_t block_size = entry.leaf->block_size();
        std::vector<Block>* host_blocks = host_state.mutable_blocks(type);
        std::vector<Block>* hbm_blocks = hbm_state.mutable_blocks(type);
        const auto hbm_matched_it = previous_device_cached_blocks.find(type);
        const size_t begin_block =
            hbm_matched_it == previous_device_cached_blocks.end()
                ? 0
                : hbm_matched_it->second;
        const size_t host_matched_blocks = host_state.num_cached_blocks(type);
        const size_t end_block = std::min({host_cached_tokens / block_size,
                                           host_matched_blocks,
                                           host_blocks->size(),
                                           hbm_blocks->size()});
        if (end_block > begin_block) {
          restore_blocks.reserve(restore_blocks.size() +
                                 2 * (end_block - begin_block));
          mappings.reserve(mappings.size() + end_block - begin_block);
        }
        for (size_t block_index = begin_block; block_index < end_block;
             ++block_index) {
          Block& host_block = (*host_blocks)[block_index];
          Block& hbm_block = (*hbm_blocks)[block_index];
          if (!hbm_block.is_valid() || !host_block.is_valid()) {
            continue;
          }
          // Shared Host sources can restore multiple private HBM destinations.
          // Reference counts do not indicate whether a destination is
          // initialized.
          queue_restore(host_block, hbm_block, type);
          if (batch) {
            batch->record(*sequence, type, block_index, hbm_block);
          }
        }
      }
    }
  }
  auto lease = sequence->retain_host_restore_blocks(std::move(restore_blocks));
  if (lease != nullptr) {
    loading_sequences_.emplace(
        sequence, SequenceLoad{restore_tokens, lease, std::move(mappings)});
    std::erase_if(host_restore_leases_,
                  [](const auto& prior) { return prior.expired(); });
    host_restore_leases_.reserve(host_restore_leases_.size() + 1);
    host_restore_leases_.emplace_back(lease);
  }
  CHECK_GE(hbm_state.current_max_tokens_capacity(), restore_tokens);
  hbm_state.set_kv_cache_tokens_num(restore_tokens);
  sequence->clear_host_cache_match();
}

// Snapshot tokens before the sequence can advance or be released. A Worker
// can then name a suffix using the exact prefix that produced its Host pages.
std::shared_ptr<const proto::StorePrefix> HostKVConnector::store_prefix(
    const Sequence& sequence,
    const CompositeBlockManager& host,
    size_t end) const {
  if (!store_prefix_required_) {
    return nullptr;
  }
  auto prefix = std::make_shared<proto::StorePrefix>();
  const auto& leaves = host.leaf_entries();
  const auto& attention = leaves.at(
      leaves.contains(BlockType::KV) ? BlockType::KV : BlockType::C128);
  const size_t lookahead = attention.leaf->options().num_lookahead_tokens();
  prefix->set_lookahead(lookahead != 0);
  const auto tokens = sequence.tokens();
  const size_t size = std::min(tokens.size(), end + lookahead);
  prefix->mutable_token_ids()->Add(tokens.begin(), tokens.begin() + size);
  prefix->set_lookup_id(ShortUUID().random());
  const auto digest = [](const std::string& value) {
    const XXH3Key hash = hash_string(value);
    return absl::BytesToHexString(absl::string_view(
        reinterpret_cast<const char*>(hash.data), sizeof(hash.data)));
  };
  std::string salt =
      digest(std::to_string(KVCacheConfig::get_instance().xxh3_128bits_seed()));
  prefix->set_cache_salt(salt);
  // As in BlockHasher, an item affects the first page that sees its
  // placeholder and all subsequent pages, never the preceding text.
  const auto& mm = sequence.mm_data();
  if (mm.hold<MMItemVec>()) {
    for (const auto& item : mm.items<MMItemVec>()) {
      const auto& position = item.state().token_pos();
      if (static_cast<size_t>(position.offset) >= size) {
        break;
      }
      salt += ":" + std::to_string(position.offset) + ":" +
              std::to_string(position.length) + ":";
      const auto& key = item.state().schedule_data().key;
      salt.append(reinterpret_cast<const char*>(key.data), sizeof(key.data));
      salt = digest(salt);
      auto* entry = prefix->add_multimodal_salts();
      entry->set_offset(position.offset);
      entry->set_cache_salt(salt);
    }
  }
  return prefix;
}

KVConnector::PrefixMatch HostKVConnector::lookup_prefix(Sequence& sequence,
                                                        size_t hbm_tokens) {
  auto* host = host_manager(sequence.dp_rank());
  auto& state = sequence.host_kv_state();
  if (host && !state.prefix_cache_matched()) {
    host->allocate_shared_for_sequence(&sequence);
  }
  state.set_prefix_cache_matched();
  const size_t tokens = state.kv_cache_tokens_num();
  const BlockType unit =
      host && host->leaf_combination() ==
                  CompositeBlockManager::LeafCombination::SWA_COMPRESSED
          ? BlockType::C128
          : BlockType::KV;
  const size_t units =
      tokens > hbm_tokens
          ? (tokens - hbm_tokens) / host->leaf_of(unit)->block_size()
          : 0;
  // Dropping a lookup must release logical block references through the
  // owning managers. Moving the state to the sequence accepts the lease.
  class MatchLease final {
   public:
    explicit MatchLease(KVCacheState state) : state_(std::move(state)) {}
    MatchLease(MatchLease&&) = default;
    ~MatchLease() { state_.reset(); }
    KVCacheState state_;
  };
  return {units ? tokens : 0,
          [lease = MatchLease(std::exchange(state, {})), tokens, units](
              Sequence& target) mutable {
            target.host_kv_state() = std::move(lease.state_);
            target.clear_host_cache_match();
            if (units) {
              target.set_host_cache_match(tokens, units);
            }
          }};
}

HostCacheRestorePoint HostKVConnector::select_load(
    Sequence* sequence,
    size_t max_copy_units,
    const PrefillRestoreSources* sources) const {
  if (!sources) {
    return fit_load(sequence, max_copy_units);
  }
  auto selected = fit_load(sequence, std::numeric_limits<size_t>::max());
  while (selected.copy_units > 0) {
    const size_t shared =
        sources->shared_units(*sequence,
                              device_managers_.at(sequence->dp_rank()),
                              selected.restore_target_tokens);
    selected.copy_units -= std::min(selected.copy_units, shared);
    if (selected.copy_units <= max_copy_units) {
      break;
    }
    // A shorter SWA restore can need a different window of pages.
    selected = fit_load(sequence, max_copy_units + shared);
  }
  return selected;
}

HostCacheRestorePoint HostKVConnector::fit_load(Sequence* sequence,
                                                size_t max_copy_units) const {
  CHECK(sequence != nullptr);
  const size_t restore_tokens = sequence->kv_cache_tokens_num();

  const int32_t dp_rank = sequence->dp_rank();
  const auto& composite = device_managers_.at(dp_rank);
  const bool is_swa_compressed =
      composite.leaf_combination() ==
      CompositeBlockManager::LeafCombination::SWA_COMPRESSED;
  const BlockType unit_type =
      is_swa_compressed ? BlockType::C128 : BlockType::KV;
  const auto unit_leaf = composite.leaf_entries().find(unit_type);
  CHECK(unit_leaf != composite.leaf_entries().end());
  const size_t copy_unit_tokens = unit_leaf->second.leaf->block_size();
  const size_t restore_units = restore_tokens / copy_unit_tokens;
  const size_t hbm_cached_units = std::min(
      sequence->kv_state().num_cached_blocks(unit_type), restore_units);
  const size_t full_copy_units = restore_units - hbm_cached_units;
  if (full_copy_units == 0) {
    return HostCacheRestorePoint{/*restore_target_tokens=*/restore_tokens,
                                 /*copy_units=*/0};
  }

  const DenseCacheRestore history(copy_unit_tokens);
  size_t selected_tokens =
      history.budgeted_tokens(restore_tokens, hbm_cached_units, max_copy_units);
  size_t selected_copy_units =
      selected_tokens / copy_unit_tokens - hbm_cached_units;

  if (composite.leaf_combination() ==
      CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR) {
    const size_t checkpoint_stride =
        composite.leaf_of(BlockType::LINEAR)->block_size();
    const Slice<Block> checkpoints =
        sequence->host_kv_state().blocks(BlockType::LINEAR);
    const RecurrentCacheRestore recurrent(checkpoint_stride, copy_unit_tokens);
    selected_tokens =
        std::max(hbm_cached_units * copy_unit_tokens,
                 recurrent.select_tokens(
                     selected_tokens, checkpoints.size(), [&](size_t index) {
                       return checkpoints[index].is_valid();
                     }));
    return HostCacheRestorePoint{
        /*restore_target_tokens=*/selected_tokens,
        /*copy_units=*/selected_tokens / copy_unit_tokens - hbm_cached_units};
  }

  if (!is_swa_compressed) {
    return HostCacheRestorePoint{/*restore_target_tokens=*/selected_tokens,
                                 /*copy_units=*/selected_copy_units};
  }

  const auto swa_leaf = composite.leaf_entries().find(BlockType::SWA);
  CHECK(swa_leaf != composite.leaf_entries().end());
  const size_t swa_block_size = swa_leaf->second.leaf->block_size();
  const size_t blocks_per_window = static_cast<size_t>(
      swa_leaf->second.leaf->options().swa_blocks_per_seq());
  const Slice<Block> host_swa =
      sequence->host_kv_state().blocks(BlockType::SWA);
  selected_tokens =
      GroupedCacheRestore(copy_unit_tokens, swa_block_size, blocks_per_window)
          .select_tokens(
              selected_tokens,
              host_swa.size(),
              [&](size_t index) { return host_swa[index].is_valid(); },
              /*resident_tokens=*/hbm_cached_units * copy_unit_tokens);
  selected_copy_units = selected_tokens / copy_unit_tokens - hbm_cached_units;

  return HostCacheRestorePoint{/*restore_target_tokens=*/selected_tokens,
                               /*copy_units=*/selected_copy_units};
}

bool HostKVConnector::needs_match(Sequence* sequence) const {
  if (!device_managers_.at(0).options().enable_prefix_cache() ||
      sequence == nullptr) {
    return false;
  }
  // Decode only has a device cache.  Prefill may enter with Host already
  // matched by a Store prefetch. Use the tier completion flags to decide
  // whether another probe is needed.
  KVCacheState& hbm_state = sequence->kv_state();
  if (sequence->stage() == SequenceStage::DECODE) {
    return !hbm_state.prefix_cache_matched();
  }
  if (!hbm_state.prefix_cache_matched()) {
    return true;
  }
  // A Host match released after an HBM allocation failure may be re-probed
  // while HBM still contains only its immutable prefix aliases. Once forward
  // has advanced beyond that prefix, re-probing would detach computed DSV4
  // SWA/C4/C128 blocks and replace the cursor with a shorter cache match.
  if (hbm_state.kv_cache_tokens_num() > hbm_state.shared_tokens_num()) {
    return false;
  }
  return !sequence->host_kv_state().prefix_cache_matched();
}

class HostKVConnector::WriteRequest final : public AllocationOption {
 public:
  WriteRequest(const Block& source,
               Block& slot,
               BlockType type,
               const uint8_t* hash)
      : source(source), slot(slot), type(type), hash(hash) {}
  const Block& source;
  Block& slot;
  const BlockType type;
  const uint8_t* hash;
};
class HostKVConnector::SlotReservation final : public Reservation {
 public:
  explicit SlotReservation(HostPrefixWrite write) : write(std::move(write)) {}
  ~SlotReservation() override {
    std::vector<Block> blocks;
    if (write.src.is_valid()) {
      blocks.emplace_back(std::move(write.src));
    }
    if (write.dst.is_valid()) {
      blocks.emplace_back(std::move(write.dst));
    }
    Block::release(std::move(blocks));
  }
  HostPrefixWrite write;
};
KVConnector::Allocation HostKVConnector::allocate_cache(
    AllocationOption& option) {
  if (auto* read = dynamic_cast<StoreReadOption*>(&option)) {
    return reserve_store_read(*read);
  }
  auto* write = dynamic_cast<WriteRequest*>(&option);
  if (!write) {
    return folly::makeUnexpected(NoAllocation::UNSUPPORTED);
  }
  if (!write->source.is_valid()) {
    return folly::makeUnexpected(NoAllocation::NO_WRITABLE_RANGE);
  }
  if (!write->slot.is_valid()) {
    return folly::makeUnexpected(NoAllocation::NO_CAPACITY);
  }
  if (write->slot.is_shared()) {
    return folly::makeUnexpected(NoAllocation::ALREADY_CACHED);
  }
  write->slot.set_hash_value(write->hash);
  return std::unique_ptr<Reservation>(std::make_unique<SlotReservation>(
      HostPrefixWrite{write->source, std::move(write->slot), write->type}));
}

std::unique_ptr<HostKVConnector::SlotReservation> HostKVConnector::reserve_slot(
    const Block& source,
    Block& slot,
    BlockType type,
    const uint8_t* hash) {
  WriteRequest option(source, slot, type, hash);
  auto allocated = allocate_cache(option);
  if (!allocated.hasValue()) {
    return nullptr;
  }
  return std::unique_ptr<SlotReservation>(
      static_cast<SlotReservation*>(allocated->release()));
}

class HostKVConnector::WriteReservation final {
 public:
  std::vector<Block> sources;
  std::vector<Block> host_blocks;
  std::vector<BlockType> block_types;
  std::vector<PrefixCacheEventData> event_data;
  std::vector<BlockTransferInfo> snapshots;
  ~WriteReservation() {
    Block::release(std::move(sources));
    Block::release(std::move(host_blocks));
  }
  void append(HostPrefixWrite page) {
    if (page.store_prefix) {
      auto& mapping =
          snapshots.emplace_back(page.dst.id(),
                                 -1,
                                 page.dst.get_immutable_hash_value(),
                                 TransferType::H2G,
                                 page.block_type);
      mapping.store_page = page.store_page;
      mapping.store_prefix = std::move(page.store_prefix);
    }
    sources.emplace_back(std::move(page.src));
    host_blocks.emplace_back(std::move(page.dst));
    block_types.emplace_back(page.block_type);
    if (page.event_data || !event_data.empty()) {
      event_data.resize(host_blocks.size());
      if (page.event_data) {
        event_data.back() = std::move(*page.event_data);
      }
    }
  }
};

class HostKVConnector::TransferRequest final : public TransferOption {
 public:
  explicit TransferRequest(uint32_t dp_rank) : dp_rank(dp_rank) {}
  uint32_t dp_rank;
  std::optional<uint64_t> batch_id;
  std::vector<BlockTransferInfo> blocks;
  std::vector<LoadingSequence> restoring;
  std::shared_ptr<WriteReservation> write;
  std::weak_ptr<BatchKVTransfers> binding;
};

class HostKVConnector::HostPlan final : public TransferPlan {
 public:
  HostPlan(HostKVConnector& owner, TransferRequest request)
      : TransferPlan(owner, request.dp_rank, request.batch_id),
        owner_(owner),
        data(std::move(request)) {}
  void dispatch(Done done) const override {
    if (data.write && batch_id) {
      auto binding = data.binding.lock();
      if (!binding) {
        done({Outcome::CANCELLED, 0});
        return;
      }
      std::vector<HostWritebackBlock> blocks;
      blocks.reserve(data.blocks.size());
      for (const auto& page : data.blocks) {
        blocks.emplace_back(HostWritebackBlock{
            page.src_block_id, page.dst_block_id, page.block_type});
      }
      binding->bind_writeback(
          std::move(blocks),
          [done = std::move(done),
           coordinator = owner_.transfer_coordinator_,
           rank = dp_rank,
           batch = *batch_id,
           count = data.blocks.size()](bool ran) mutable {
            if (!ran) {
              done({Outcome::CANCELLED, 0});
              return;
            }
            CHECK(coordinator);
            auto receipts = coordinator->wait_for_host_writeback(rank, batch);
            CHECK(!receipts.empty());
            folly::collectAll(std::move(receipts))
                .via(&folly::InlineExecutor::instance())
                .thenValue([done = std::move(done), count](auto&& results) {
                  for (const auto& result : results) {
                    CHECK(result.hasValue() && result.value())
                        << "Unconfirmed Host KV writeback";
                  }
                  done({Outcome::SUCCEEDED, count});
                });
          });
      return;
    }
    if (!data.restoring.empty()) {
      auto binding = data.binding.lock();
      if (batch_id && !binding) {
        done({Outcome::CANCELLED, 0});
        return;
      }
      for (const auto& row : data.restoring) {
        auto it = owner_.loading_sequences_.find(row.sequence);
        if (it == owner_.loading_sequences_.end() ||
            it->second.lease.lock() != row.lease ||
            it->second.mappings.empty()) {
          done({Outcome::CANCELLED, 0});
          return;
        }
      }
      for (const auto& row : data.restoring) {
        owner_.loading_sequences_.at(row.sequence).mappings.clear();
        row.sequence->take_host_restore_blocks();
      }
      if (binding) {
        binding->require_host_restore();
      }
    }
    auto& workers_ = owner_.transfer_coordinator_;
    CHECK(workers_);
    auto futures =
        batch_id ? workers_->transfer_kv_blocks(dp_rank, *batch_id, data.blocks)
                 : workers_->transfer_kv_blocks(dp_rank, data.blocks);
    folly::collectAll(std::move(futures))
        .via(&folly::InlineExecutor::instance())
        .thenValue([done = std::move(done),
                    restore = !data.write,
                    count = data.blocks.size()](
                       std::vector<folly::Try<uint32_t>>&& results) {
          bool complete = !results.empty();
          for (const auto& result : results) {
            CHECK(result.hasValue()) << "Unconfirmed Host KV worker completion";
            complete &= result.value() == count;
          }
          CHECK(!restore || complete) << "Host KV restore failed";
          done({complete ? Outcome::SUCCEEDED : Outcome::INCOMPLETE,
                complete ? count : 0});
        });
  }
  void finish(const Result& result) const override {
    if (data.write) {
      owner_.complete_write(dp_rank, *data.write, result);
      return;
    }
    auto& device = owner_.device_managers_.at(dp_rank);
    for (const auto& row : data.restoring) {
      auto active = owner_.loading_sequences_.find(row.sequence);
      if (active == owner_.loading_sequences_.end() ||
          active->second.lease.lock() != row.lease ||
          result.outcome == Outcome::CANCELLED) {
        continue;
      }
      owner_.loading_sequences_.erase(active);
      device.publish_prefix_up_to(row.sequence, row.restore_tokens);
    }
  }
  HostKVConnector& owner_;
  const TransferRequest data;
};

KVConnector::BuildResult HostKVConnector::build_transfer_plan(
    TransferOption&& option) {
  if (auto* restore = dynamic_cast<RestoreOption*>(&option)) {
    TransferRequest request(restore->dp_rank);
    Batch* batch = restore->batch;
    const size_t num_rows = batch ? batch->size() : 1;
    for (size_t row = 0; row < num_rows; ++row) {
      Sequence* sequence = batch ? (*batch)[row] : restore->sequence;
      const auto it = loading_sequences_.find(sequence);
      if (it == loading_sequences_.end() || it->second.mappings.empty()) {
        continue;
      }
      const auto& load = it->second;
      auto lease = load.lease.lock();
      CHECK(lease);
      request.restoring.push_back(
          {sequence, load.restore_tokens, std::move(lease)});
      request.blocks.insert(
          request.blocks.end(), load.mappings.begin(), load.mappings.end());
    }
    if (request.blocks.empty()) {
      return Plan{};
    }
    if (request.restoring.size() > 1) {
      std::unordered_map<BlockType, std::unordered_set<int32_t>> destinations;
      std::erase_if(request.blocks, [&](const BlockTransferInfo& block) {
        return !destinations[block.block_type]
                    .insert(block.dst_block_id)
                    .second;
      });
    }
    if (batch) {
      request.batch_id = batch->batch_id();
      request.binding = batch->bind_kv_transfers();
    }
    VLOG(1) << "[HostKV][Restore] batch_id=" << request.batch_id.value_or(0)
            << " dp_rank=" << request.dp_rank
            << " sequences=" << request.restoring.size()
            << " mappings=" << request.blocks.size();
    return Plan(std::make_shared<HostPlan>(*this, std::move(request)));
  }
  auto* request = dynamic_cast<TransferRequest*>(&option);
  if (!request || !request->write) {
    return folly::makeUnexpected(
        Status{StatusCode::INVALID_ARGUMENT,
               "Expected a Host KV restore or write reservation"});
  }
  const auto& pages = *request->write;
  request->blocks.reserve(pages.sources.size());
  for (size_t i = 0; i < pages.sources.size(); ++i) {
    request->blocks.emplace_back(
        pages.sources[i].id(),
        pages.host_blocks[i].id(),
        pages.host_blocks[i].get_immutable_hash_value(),
        TransferType::D2H,
        pages.block_types[i]);
  }
  return Plan(std::make_shared<HostPlan>(*this, std::move(*request)));
}

void HostKVConnector::complete_write(int32_t dp_rank,
                                     WriteReservation& write,
                                     const Result& result) {
  std::vector<Block> snapshot;
  if (result.outcome == Outcome::SUCCEEDED && snapshot_callback_) {
    snapshot = write.host_blocks;
  }
  finalize_host_blocks(result.outcome == Outcome::SUCCEEDED,
                       std::move(write.host_blocks),
                       write.block_types,
                       std::move(write.event_data),
                       *host_manager(dp_rank));
  if (snapshot.empty()) {
    return;
  }
  auto& mappings = write.snapshots;
  if (mappings.empty()) {
    mappings.reserve(snapshot.size());
    for (size_t i = 0; i < snapshot.size(); ++i) {
      mappings.emplace_back(snapshot[i].id(),
                            -1,
                            snapshot[i].get_immutable_hash_value(),
                            TransferType::H2G,
                            write.block_types[i]);
    }
  }
  CHECK_EQ(snapshot.size(), mappings.size());
  // A layerwise D2H batch can contain several sequences. Each Store RPC
  // carries exactly one immutable history, shared by its page mappings.
  size_t begin = 0;
  while (begin < mappings.size()) {
    size_t end = begin + 1;
    while (end < mappings.size() &&
           mappings[end].store_prefix == mappings[begin].store_prefix) {
      ++end;
    }
    if (begin == 0 && end == mappings.size()) {
      snapshot_callback_(dp_rank, std::move(snapshot), std::move(mappings));
      return;
    }
    snapshot_callback_(dp_rank,
                       {std::make_move_iterator(snapshot.begin() + begin),
                        std::make_move_iterator(snapshot.begin() + end)},
                       {std::make_move_iterator(mappings.begin() + begin),
                        std::make_move_iterator(mappings.begin() + end)});
    begin = end;
  }
}

void HostKVConnector::start_plan(TransferRequest request) {
  std::erase_if(host_write_leases_,
                [](const auto& lease) { return lease.expired(); });
  host_write_leases_.emplace_back(request.write);
  auto built = build_transfer_plan(std::move(request));
  CHECK(built.hasValue());
  auto plan = std::static_pointer_cast<const HostPlan>(*built);
  if (plan->batch_id) {
    VLOG(1) << "[HostKV][PrefillWriteback] batch_id=" << *plan->batch_id
            << " dp_rank=" << plan->dp_rank
            << " mappings=" << plan->data.blocks.size();
  }
  const Status status = submit(plan);
  CHECK(status.ok()) << status.message();
}

HostKVConnector::RestoreOption::RestoreOption(Sequence& sequence)
    : dp_rank(sequence.dp_rank()), sequence(&sequence) {}

bool HostKVConnector::submit_restore(Sequence& sequence) {
  return submit_restore(RestoreOption(sequence));
}

void HostKVConnector::submit_restore(Batch& batch, uint32_t dp_rank) {
  submit_restore(RestoreOption(dp_rank, batch));
}

bool HostKVConnector::submit_restore(RestoreOption&& option) {
  auto built = build_transfer_plan(std::move(option));
  CHECK(built.hasValue());
  if (!*built) {
    return false;
  }
  const auto status = submit(std::move(*built));
  CHECK(status.ok()) << status.message();
  return true;
}

bool HostKVConnector::is_loading(Sequence* sequence) const {
  return loading_sequences_.contains(sequence);
}

bool HostKVConnector::cancel_load(Sequence* sequence) {
  return loading_sequences_.erase(sequence) != 0;
}

void HostKVConnector::prepare_prefill_writeback(int32_t dp_rank, Batch& batch) {
  const auto* host = host_manager(dp_rank);
  if (!layerwise_host_offload_ || !host ||
      !host->options().enable_prefix_cache()) {
    return;
  }
  auto write = std::make_shared<WriteReservation>();
  const auto& budgets = batch.get_allowed_max_tokens();
  for (size_t row = 0; row < batch.size(); ++row) {
    Sequence* seq = batch[row];
    if (!seq->is_prefill_stage() || seq->is_graph_warmup()) {
      continue;
    }
    const uint32_t budget = budgets[row];
    const auto& device = seq->kv_state();
    auto& staging = seq->host_kv_state();
    const size_t ready = device.kv_cache_tokens_num();
    const size_t end =
        std::min<size_t>(seq->num_prompt_tokens(), ready + budget);
    const auto prefix = store_prefix(*seq, *host, end);
    for (const auto& [type, entry] : host->leaf_entries()) {
      const auto pages = device.blocks(type);
      auto& slots = *staging.mutable_blocks(type);
      if (slots.empty() || pages.empty()) {
        continue;
      }
      const size_t width = entry.leaf->block_size();
      const auto claim =
          [&, &type = type, &entry = entry](
              size_t index, const Block& source, const uint8_t* hash) {
            Block& slot = slots[index];
            if (auto reservation = reserve_slot(source, slot, type, hash)) {
              capture_prefix_data(
                  reservation->write, *seq, *entry.leaf, index, prefix);
              write->append(std::move(reservation->write));
            }
          };
      if (type == BlockType::LINEAR) {
        // This checkpoint belongs to the previous chunk. With no spare device
        // slot the current forward overwrites its only live copy.
        if (ready == 0 || ready % width != 0 || is_loading(seq)) {
          continue;
        }
        const size_t checkpoint = ready / width;
        if (checkpoint > slots.size() ||
            slots[checkpoint - 1].ref_count() != 1) {
          continue;
        }
        seq->update_linear_state_hashes(width);
        claim(checkpoint - 1,
              pages.front(),
              seq->linear_state_hashes()[checkpoint - 1].data);
        continue;
      }
      const auto hashes = seq->block_hashes(
          width, entry.leaf->options().num_lookahead_tokens());
      const size_t count =
          std::min({end / width, pages.size(), slots.size(), hashes.size()});
      for (size_t i = ready / width; i < count; ++i) {
        claim(i, pages[i], hashes[i].data);
      }
    }
  }
  if (write->sources.empty()) {
    return;
  }
  TransferRequest request(dp_rank);
  request.batch_id = batch.batch_id();
  request.binding = batch.bind_kv_transfers();
  request.write = std::move(write);
  start_plan(std::move(request));
}

void HostKVConnector::save(Sequence* sequence, bool defer_checkpoint) {
  if (is_loading(sequence)) {
    return;
  }
  const int32_t dp_rank = sequence->dp_rank();
  const auto* host = host_manager(dp_rank);
  if (host == nullptr || !host->options().enable_prefix_cache()) {
    return;
  }

  KVCacheState& hbm_state = sequence->kv_state();
  const size_t completed_tokens = hbm_state.kv_cache_tokens_num();
  const auto prefix = store_prefix(*sequence, *host, completed_tokens);
  KVCacheState& host_state = sequence->host_kv_state();
  for (const auto& [type, entry] : host->leaf_entries()) {
    std::vector<Block>* hbm_blocks = hbm_state.mutable_blocks(type);
    std::vector<Block>* host_blocks = host_state.mutable_blocks(type);
    const size_t block_size = entry.leaf->block_size();
    if (type == BlockType::LINEAR) {
      if (defer_checkpoint || !sequence->is_prefill_stage() ||
          hbm_blocks->size() < 2) {
        continue;
      }
      const size_t checkpoint_count =
          hbm_state.num_cached_blocks(BlockType::LINEAR);
      if (checkpoint_count == 0 || checkpoint_count > host_blocks->size()) {
        continue;
      }
      const Block& hbm_block = hbm_blocks->front();
      Block& host_destination = (*host_blocks)[checkpoint_count - 1];
      if (!hbm_block.is_valid() || !host_destination.is_valid() ||
          host_destination.is_shared()) {
        continue;
      }
      if (auto reserved = reserve_slot(hbm_block,
                                       host_destination,
                                       type,
                                       hbm_block.get_immutable_hash_value())) {
        capture_prefix_data(reserved->write,
                            *sequence,
                            *entry.leaf,
                            checkpoint_count - 1,
                            prefix);
        pending_writes_[dp_rank].enqueue(
            std::make_shared<HostPrefixWrite>(std::move(reserved->write)));
      }
      continue;
    }

    size_t completed_blocks = completed_tokens / block_size;
    const size_t num_lookahead_tokens =
        entry.leaf->options().num_lookahead_tokens();
    const bool needs_sequence_hash = !entry.supports_prefix_cache;
    Slice<XXH3Key> hashes;
    if (needs_sequence_hash) {
      hashes = sequence->block_hashes(static_cast<uint32_t>(block_size),
                                      num_lookahead_tokens);
      completed_blocks = std::min(completed_blocks, hashes.size());
    } else if (num_lookahead_tokens) {
      completed_blocks = std::min(
          completed_blocks,
          num_hash_blocks(num_lookahead_tokens,
                          sequence->hash_tokens(num_lookahead_tokens).size(),
                          block_size));
    }
    const size_t comparable_blocks =
        std::min({hbm_blocks->size(), host_blocks->size(), completed_blocks});
    // Cached HBM blocks have an extra prefix-cache reference.
    const uint32_t expected_hbm_refs = needs_sequence_hash ? 1 : 2;
    for (size_t i = 0; i < comparable_blocks; ++i) {
      Block& hbm_block = (*hbm_blocks)[i];
      Block& host_block = (*host_blocks)[i];
      if (hbm_block.unpinned_ref_count() != expected_hbm_refs ||
          host_block.ref_count() != 1) {
        continue;
      }
      // Prefix-capable leaves already carry the hasher's identity stamp.
      // Decode SWA has no device stamp, so derive its Host/Store key from
      // the sequence for both ordinary and MTP hashers.
      const auto* hash = needs_sequence_hash
                             ? hashes[i].data
                             : hbm_block.get_immutable_hash_value();
      if (auto reserved = reserve_slot(hbm_block, host_block, type, hash)) {
        capture_prefix_data(reserved->write, *sequence, *entry.leaf, i, prefix);
        pending_writes_[dp_rank].enqueue(
            std::make_shared<HostPrefixWrite>(std::move(reserved->write)));
      }
    }
  }
}

void HostKVConnector::submit_pending() {
  for (size_t rank = 0; rank < pending_writes_.size(); ++rank) {
    const size_t queued = pending_writes_[rank].size_approx();
    if (!queued) {
      continue;
    }
    auto write = std::make_shared<WriteReservation>();
    write->sources.reserve(queued);
    write->host_blocks.reserve(queued);
    write->block_types.reserve(queued);
    std::shared_ptr<HostPrefixWrite> page;
    while (pending_writes_[rank].try_dequeue(page)) {
      write->append(std::move(*page));
    }
    if (!write->sources.empty()) {
      TransferRequest request(static_cast<uint32_t>(rank));
      request.write = std::move(write);
      start_plan(std::move(request));
    }
  }
}

}  // namespace xllm

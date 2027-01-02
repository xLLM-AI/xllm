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
#include "core/kv_cache/block/sliding_window_block_manager.h"
#include "core/kv_cache/connector/prefill_restore_batch.h"
#include "core/kv_cache/layout/cache_restore.h"
#include "core/kv_cache/manager/kv_cache_manager_options.h"
#include "core/util/uuid.h"
#include "kv_cache.pb.h"

namespace xllm {

namespace {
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
                          std::vector<PrefixCacheEventData> event_data) {
  struct HostBlocks {
    std::vector<Block> blocks;
    std::vector<PrefixCacheEventData> event_data;
  };
  std::unordered_map<BlockManager*, HostBlocks> blocks_by_owner;
  for (size_t i = 0; i < host_blocks.size(); ++i) {
    auto& batch = blocks_by_owner[host_blocks[i].manager()];
    batch.blocks.emplace_back(std::move(host_blocks[i]));
    if (!event_data.empty()) {
      batch.event_data.emplace_back(std::move(event_data[i]));
    }
  }

  for (auto& [leaf, batch] : blocks_by_owner) {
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
    CHECK(!options.enable_prefix_cache() ||
          !composite.prefix_dependencies().empty())
        << "No complete set of prefix cache dependencies";
    // Host capacities and Worker transfers share the validated, one-to-one
    // slot bindings. Keep the device partition identity on each Host leaf.
    for (const auto& [id, entry] : composite.partition_entries()) {
      if (!entry.legacy_type) {
        continue;
      }
      const BlockType type = *entry.legacy_type;
      const auto capacity = host_capacities.find(type);
      if (capacity == host_capacities.end() || !capacity->second) {
        continue;
      }
      BlockManager::Options host_options = entry.leaf->options();
      host_options.block_type(type)
          .num_blocks(capacity->second)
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
      if (entry.leaf->cache_retention() == CacheRetention::WINDOW) {
        leaf = std::make_unique<SlidingWindowBlockManager>(host_options);
      } else {
        // Host recurrent pages use the resolved checkpoint stride and index,
        // without the device leaf's live-slot allocation policy.
        leaf = std::make_unique<BlockManagerImpl>(host_options);
      }
      if (host_options.enable_disagg_pd() ||
          host_options.enable_kvcache_store() ||
          host_options.enable_host_offload()) {
        leaf = std::make_unique<ConcurrentBlockManagerImpl>(std::move(leaf));
      }
      host_partitions.emplace(
          id,
          CompositeBlockManager::LeafEntry{std::move(leaf),
                                           /*participates_in_admission=*/false,
                                           type});
    }
    if (host_partitions.empty()) {
      host_managers_.emplace_back(nullptr);
    } else {
      // A partial Host pool cannot restore a prefix required by the device.
      auto host_options = composite.options();
      const auto required = composite.prefix_dependencies().partitions();
      if (!std::ranges::all_of(required, [&](const BlockManager* leaf) {
            return host_partitions.contains(leaf->partition_id());
          })) {
        host_options.enable_prefix_cache(false);
      }
      host_managers_.emplace_back(std::make_unique<CompositeBlockManager>(
          std::move(host_partitions),
          std::move(host_options),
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
    const std::map<CachePartitionId, size_t>& previous_device_cached_blocks,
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
  for (const auto* leaf : composite.prefix_dependencies().partitions()) {
    if (leaf->cache_retention() == CacheRetention::RECURRENT) {
      continue;
    }
    const auto& id = leaf->partition_id();
    const size_t keep = restore_tokens / leaf->block_size();
    host_state.set_num_cached_blocks(
        id, std::min(host_state.num_cached_blocks(id), keep));
    if (hbm_state.num_blocks(id) > keep) {
      hbm_state.truncate_blocks(id, keep);
      if (keep == 0) {
        hbm_state.erase_blocks(id);
      }
    }
  }

  host_state.set_kv_cache_tokens_num(
      std::min(host_state.kv_cache_tokens_num(), restore_tokens));
  sequence->set_host_cache_restore(restore_tokens, selected_restore.copy_units);
}

void HostKVConnector::prepare_load(
    Sequence* sequence,
    size_t restore_tokens,
    const std::map<CachePartitionId, size_t>& previous_device_cached_blocks,
    PrefillRestoreBatch* batch) {
  const int32_t dp_rank = sequence->dp_rank();
  KVCacheState& hbm_state = sequence->kv_state();
  KVCacheState& host_state = sequence->host_kv_state();
  const auto* host = host_manager(dp_rank);
  const bool already_restoring = is_loading(sequence);
  std::vector<Block> restore_blocks;
  std::vector<RestorePage> mappings;
  if (host != nullptr && !already_restoring) {
    const size_t host_cached_tokens = host_state.kv_cache_tokens_num();
    const size_t hbm_cached_tokens = hbm_state.kv_cache_tokens_num();
    if (host_cached_tokens > hbm_cached_tokens) {
      const auto queue_restore = [&](const Block& host_block,
                                     Block& hbm_block) {
        const auto* hash = host_block.get_immutable_hash_value();
        hbm_block.set_hash_value(hash);
        mappings.emplace_back(RestorePage{host_block.manager(),
                                          host_block.id(),
                                          hbm_block.id(),
                                          XXH3Key(hash)});
        restore_blocks.emplace_back(host_block);
        restore_blocks.emplace_back(hbm_block);
      };
      for (const auto& [id, entry] : host->partition_entries()) {
        auto* host_blocks = host_state.mutable_blocks(id);
        auto* hbm_blocks = hbm_state.mutable_blocks(id);
        if (entry.leaf->cache_retention() == CacheRetention::RECURRENT) {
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
          hbm_state.set_shared_blocks_num(id, 0);
          hbm_state.set_num_cached_blocks(id, checkpoint_count);
          Block& restore_block = hbm_blocks->back();
          queue_restore(host_source, restore_block);
          continue;
        }

        const size_t block_size = entry.leaf->block_size();
        const auto hbm_matched_it = previous_device_cached_blocks.find(id);
        const size_t begin_block =
            hbm_matched_it == previous_device_cached_blocks.end()
                ? 0
                : hbm_matched_it->second;
        const size_t host_matched_blocks = host_state.num_cached_blocks(id);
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
          queue_restore(host_block, hbm_block);
          if (batch) {
            batch->record(*sequence, block_index, hbm_block);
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
    // Object keys already include the content hash. An empty prefix keeps
    // each grouped write and its logical page indices together when several
    // sequences share a D2H batch, without copying prompt tokens.
    if (snapshot_callback_ && host.prefix_dependencies().has_window()) {
      return std::make_shared<proto::StorePrefix>();
    }
    return nullptr;
  }
  auto prefix = std::make_shared<proto::StorePrefix>();
  const size_t lookahead = host.options().num_lookahead_tokens();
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

void HostKVConnector::PrefixMatch::mount(Sequence& sequence) && {
  if (auto mount = std::move(mount_)) {
    mount(sequence);
  }
}

HostKVConnector::PrefixMatch HostKVConnector::lookup_prefix(Sequence& sequence,
                                                            size_t hbm_tokens) {
  auto* host = host_manager(sequence.dp_rank());
  auto& state = sequence.host_kv_state();
  if (host && !state.prefix_cache_matched()) {
    host->allocate_shared_for_sequence(&sequence);
  }
  state.set_prefix_cache_matched();
  const size_t tokens = state.kv_cache_tokens_num();
  const size_t units =
      tokens > hbm_tokens
          ? (tokens - hbm_tokens) / host->prefix_dependencies().history_stride()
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
  CHECK(sequence != nullptr);
  // Transfers may populate legacy worker slots before the first cache probe.
  const auto& device = device_managers_.at(sequence->dp_rank());
  device.bind_sequence_state(sequence->kv_state());
  if (const auto* host = host_manager(sequence->dp_rank())) {
    host->bind_sequence_state(sequence->host_kv_state());
  }
  if (!sources) {
    return fit_load(sequence, max_copy_units);
  }
  auto selected = fit_load(sequence, std::numeric_limits<size_t>::max());
  while (selected.copy_units > 0) {
    const size_t shared = sources->shared_units(
        *sequence, device, selected.restore_target_tokens);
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
  const size_t restore_tokens = sequence->kv_cache_tokens_num();

  const int32_t dp_rank = sequence->dp_rank();
  const auto& composite = device_managers_.at(dp_rank);
  const auto& dependencies = composite.prefix_dependencies();
  const size_t stride = dependencies.history_stride();
  const size_t resident =
      std::min(dependencies.published_units(sequence->kv_state()),
               restore_tokens / stride);
  const size_t limit = DenseCacheRestore(stride).budgeted_tokens(
      restore_tokens, resident, max_copy_units);
  const size_t selected = dependencies.select_tokens(
      limit, resident * stride, sequence->host_kv_state());
  return HostCacheRestorePoint{.restore_target_tokens = selected,
                               .copy_units = selected / stride - resident};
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

class HostKVConnector::SlotReservation final {
 public:
  SlotReservation(const Block& source, Block& slot)
      : write{source, std::move(slot)} {}
  SlotReservation(const SlotReservation&) = delete;
  SlotReservation& operator=(const SlotReservation&) = delete;
  ~SlotReservation() {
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

std::optional<HostKVConnector::SlotReservation> HostKVConnector::reserve_slot(
    const Block& source,
    Block& slot,
    const uint8_t* hash) {
  if (!source.is_valid() || !slot.is_valid() || slot.is_shared()) {
    return std::nullopt;
  }
  slot.set_hash_value(hash);
  return std::optional<SlotReservation>(std::in_place, source, slot);
}

class HostKVConnector::WriteReservation final {
 public:
  std::vector<Block> sources;
  std::vector<Block> host_blocks;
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
                                 page.dst.manager()->block_type());
      mapping.store_page = page.store_page;
      mapping.store_prefix = std::move(page.store_prefix);
    }
    sources.emplace_back(std::move(page.src));
    host_blocks.emplace_back(std::move(page.dst));
    if (page.event_data || !event_data.empty()) {
      event_data.resize(host_blocks.size());
      if (page.event_data) {
        event_data.back() = std::move(*page.event_data);
      }
    }
  }
};

void HostKVConnector::copy_blocks(uint32_t dp_rank,
                                  std::optional<uint64_t> batch_id,
                                  const std::vector<BlockTransferInfo>& blocks,
                                  Done done) {
  const auto& workers = transfer_coordinator_;
  CHECK(workers);
  auto futures = batch_id
                     ? workers->transfer_kv_blocks(dp_rank, *batch_id, blocks)
                     : workers->transfer_kv_blocks(dp_rank, blocks);
  folly::collectAll(std::move(futures))
      .via(&folly::InlineExecutor::instance())
      .thenValue([done = std::move(done),
                  restore = blocks.front().transfer_type == TransferType::H2D,
                  count = blocks.size()](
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

class HostKVConnector::RestorePlan final : public TransferPlan {
 public:
  using Destinations =
      std::unordered_map<const BlockManager*, std::unordered_set<int32_t>>;

  RestorePlan(HostKVConnector& owner, uint32_t dp_rank, Batch* batch)
      : TransferPlan(owner,
                     dp_rank,
                     batch ? std::optional(batch->batch_id()) : std::nullopt),
        owner_(owner) {
    if (batch) {
      binding_ = batch->bind_kv_transfers();
      restoring_.reserve(batch->size());
    }
  }

  void append(Sequence* sequence,
              const SequenceLoad& load,
              Destinations* destinations = nullptr) {
    auto lease = load.lease.lock();
    CHECK(lease);
    restoring_.push_back({sequence, load.restore_tokens, std::move(lease)});
    if (blocks_.empty()) {
      blocks_.reserve(load.mappings.size());
    }
    for (const auto& page : load.mappings) {
      if (destinations &&
          !(*destinations)[page.partition].insert(page.destination).second) {
        continue;
      }
      blocks_.emplace_back(page.transfer());
    }
  }

 private:
  void dispatch(Done done) const override {
    auto binding = binding_.lock();
    if (batch_id && !binding) {
      done({Outcome::CANCELLED, 0});
      return;
    }
    for (const auto& row : restoring_) {
      auto it = owner_.loading_sequences_.find(row.sequence);
      if (it == owner_.loading_sequences_.end() ||
          it->second.lease.lock() != row.lease || it->second.mappings.empty()) {
        done({Outcome::CANCELLED, 0});
        return;
      }
    }
    for (const auto& row : restoring_) {
      owner_.loading_sequences_.at(row.sequence).mappings.clear();
      row.sequence->take_host_restore_blocks();
    }
    if (binding) {
      binding->require_host_restore();
    }

    VLOG(1) << "[HostKV][Restore] batch_id=" << batch_id.value_or(0)
            << " dp_rank=" << dp_rank << " sequences=" << restoring_.size()
            << " mappings=" << blocks_.size();
    owner_.copy_blocks(dp_rank, batch_id, blocks_, std::move(done));
  }

  void finish(const Result& result) const override {
    if (result.outcome == Outcome::CANCELLED) {
      return;
    }
    auto& device = owner_.device_managers_.at(dp_rank);
    for (const auto& row : restoring_) {
      auto active = owner_.loading_sequences_.find(row.sequence);
      if (active == owner_.loading_sequences_.end() ||
          active->second.lease.lock() != row.lease) {
        continue;
      }
      owner_.loading_sequences_.erase(active);
      device.publish_prefix_up_to(row.sequence, row.restore_tokens);
    }
  }

  HostKVConnector& owner_;
  std::vector<BlockTransferInfo> blocks_;
  std::vector<LoadingSequence> restoring_;
  std::weak_ptr<BatchKVTransfers> binding_;
};

class HostKVConnector::WritePlan final : public TransferPlan {
 public:
  WritePlan(HostKVConnector& owner,
            uint32_t dp_rank,
            std::shared_ptr<WriteReservation> write,
            Batch* batch)
      : TransferPlan(owner,
                     dp_rank,
                     batch ? std::optional(batch->batch_id()) : std::nullopt),
        owner_(owner),
        write_(std::move(write)) {
    if (batch) {
      binding_ = batch->bind_kv_transfers();
      return;
    }
    blocks_.reserve(write_->sources.size());
    for (size_t i = 0; i < write_->sources.size(); ++i) {
      const auto& dest = write_->host_blocks[i];
      blocks_.emplace_back(write_->sources[i].id(),
                           dest.id(),
                           dest.get_immutable_hash_value(),
                           TransferType::D2H,
                           dest.manager()->block_type());
    }
  }

 private:
  void dispatch(Done done) const override {
    if (!batch_id) {
      owner_.copy_blocks(dp_rank, std::nullopt, blocks_, std::move(done));
      return;
    }
    auto binding = binding_.lock();
    if (!binding) {
      done({Outcome::CANCELLED, 0});
      return;
    }
    VLOG(1) << "[HostKV][PrefillWriteback] batch_id=" << *batch_id
            << " dp_rank=" << dp_rank << " mappings=" << write_->sources.size();
    std::vector<HostWritebackBlock> blocks;
    blocks.reserve(write_->sources.size());
    for (size_t i = 0; i < write_->sources.size(); ++i) {
      const auto& dest = write_->host_blocks[i];
      blocks.emplace_back(HostWritebackBlock{
          write_->sources[i].id(), dest.id(), dest.manager()->block_type()});
    }
    binding->bind_writeback(
        std::move(blocks),
        [done = std::move(done),
         coordinator = owner_.transfer_coordinator_,
         rank = dp_rank,
         batch = *batch_id,
         count = write_->sources.size()](bool ran) mutable {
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
  }

  void finish(const Result& result) const override {
    owner_.complete_write(dp_rank, *write_, result);
  }

  HostKVConnector& owner_;
  std::shared_ptr<WriteReservation> write_;
  std::weak_ptr<BatchKVTransfers> binding_;
  std::vector<BlockTransferInfo> blocks_;
};

void HostKVConnector::complete_write(int32_t dp_rank,
                                     WriteReservation& write,
                                     const Result& result) {
  std::vector<Block> snapshot;
  if (result.outcome == Outcome::SUCCEEDED && snapshot_callback_) {
    snapshot = write.host_blocks;
  }
  finalize_host_blocks(result.outcome == Outcome::SUCCEEDED,
                       std::move(write.host_blocks),
                       std::move(write.event_data));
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
                            snapshot[i].manager()->block_type());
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

void HostKVConnector::submit_write(uint32_t dp_rank,
                                   std::shared_ptr<WriteReservation> write,
                                   Batch* batch) {
  std::erase_if(host_write_leases_,
                [](const auto& lease) { return lease.expired(); });
  host_write_leases_.emplace_back(write);
  const auto status = submit(
      std::make_shared<WritePlan>(*this, dp_rank, std::move(write), batch));
  CHECK(status.ok()) << status.message();
}

bool HostKVConnector::submit_restore(Sequence& sequence) {
  const auto it = loading_sequences_.find(&sequence);
  if (it == loading_sequences_.end() || it->second.mappings.empty()) {
    return false;
  }
  auto plan = std::make_shared<RestorePlan>(
      *this, sequence.dp_rank(), /*batch=*/nullptr);
  plan->append(&sequence, it->second);
  const auto status = submit(std::move(plan));
  CHECK(status.ok()) << status.message();
  return true;
}

KVConnector::Plan HostKVConnector::build_restore(Batch& batch,
                                                 uint32_t dp_rank) {
  std::shared_ptr<RestorePlan> plan;
  RestorePlan::Destinations destinations;
  for (size_t i = 0; i < batch.size(); ++i) {
    Sequence* sequence = batch[i];
    const auto it = loading_sequences_.find(sequence);
    if (it == loading_sequences_.end() || it->second.mappings.empty()) {
      continue;
    }
    if (!plan) {
      plan = std::make_shared<RestorePlan>(*this, dp_rank, &batch);
    }
    plan->append(
        sequence, it->second, batch.size() > 1 ? &destinations : nullptr);
  }
  return plan;
}

void HostKVConnector::submit_restore(Batch& batch, uint32_t dp_rank) {
  if (auto plan = build_restore(batch, dp_rank)) {
    const auto status = submit(std::move(plan));
    CHECK(status.ok()) << status.message();
  }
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
    for (const auto& [id, entry] : host->partition_entries()) {
      const auto pages = device.blocks(id);
      auto& slots = *staging.mutable_blocks(id);
      if (slots.empty() || pages.empty()) {
        continue;
      }
      const size_t width = entry.leaf->block_size();
      const auto claim = [&, &entry = entry](size_t index,
                                             const Block& source,
                                             const uint8_t* hash) {
        Block& slot = slots[index];
        if (auto reservation = reserve_slot(source, slot, hash)) {
          capture_prefix_data(
              reservation->write, *seq, *entry.leaf, index, prefix);
          write->append(std::move(reservation->write));
        }
      };
      if (entry.leaf->cache_retention() == CacheRetention::RECURRENT) {
        // This checkpoint belongs to the previous chunk. With no spare device
        // slot the current forward overwrites its only live copy.
        const auto checkpoint = CheckpointBlockRange::recurrent(ready, width);
        if (!checkpoint.complete || is_loading(seq) ||
            checkpoint.end > slots.size() ||
            slots[checkpoint.begin].ref_count() != 1) {
          continue;
        }
        seq->update_linear_state_hashes(width);
        claim(checkpoint.begin,
              pages.front(),
              seq->linear_state_hashes()[checkpoint.begin].data);
        continue;
      }
      const auto hashes = seq->block_hashes(
          width, entry.leaf->options().num_lookahead_tokens());
      const size_t count =
          std::min({end / width, pages.size(), slots.size(), hashes.size()});
      size_t window_stride = 1;
      size_t skip = 0;
      if (entry.leaf->cache_retention() == CacheRetention::WINDOW) {
        // Copy only the window tail consumed by each Store checkpoint.
        const auto window = CheckpointBlockRange::window(
            host->prefix_dependencies().history_stride(),
            width,
            entry.leaf->options().swa_blocks_per_seq());
        window_stride = window.end;
        skip = window.begin;
      }
      for (size_t i = ready / width; i < count; ++i) {
        if (skip && i % window_stride < skip) {
          continue;
        }
        claim(i, pages[i], hashes[i].data);
      }
    }
  }
  if (write->sources.empty()) {
    return;
  }
  submit_write(dp_rank, std::move(write), &batch);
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
  for (const auto& [id, entry] : host->partition_entries()) {
    std::vector<Block>* hbm_blocks = hbm_state.mutable_blocks(id);
    std::vector<Block>* host_blocks = host_state.mutable_blocks(id);
    const size_t block_size = entry.leaf->block_size();
    if (entry.leaf->cache_retention() == CacheRetention::RECURRENT) {
      if (defer_checkpoint || !sequence->is_prefill_stage() ||
          hbm_blocks->size() < 2) {
        continue;
      }
      const size_t checkpoint_count = hbm_state.num_cached_blocks(id);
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
    const bool needs_sequence_hash =
        !entry.leaf->options().enable_prefix_cache();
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
      if (hbm_block.ref_count() != expected_hbm_refs ||
          host_block.ref_count() != 1) {
        continue;
      }
      // Prefix-capable leaves already carry the hasher's identity stamp.
      // Decode SWA has no device stamp, so derive its Host/Store key from
      // the sequence for both ordinary and MTP hashers.
      const auto* hash = needs_sequence_hash
                             ? hashes[i].data
                             : hbm_block.get_immutable_hash_value();
      if (auto reserved = reserve_slot(hbm_block, host_block, hash)) {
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
    std::shared_ptr<HostPrefixWrite> page;
    while (pending_writes_[rank].try_dequeue(page)) {
      write->append(std::move(*page));
    }
    if (!write->sources.empty()) {
      submit_write(static_cast<uint32_t>(rank), std::move(write));
    }
  }
}

}  // namespace xllm

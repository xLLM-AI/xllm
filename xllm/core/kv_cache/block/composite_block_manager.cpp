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

#include "core/kv_cache/block/composite_block_manager.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>

#include "core/framework/block/vmm_kv_block_manager.h"
#include "core/framework/request/sequence.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/block/concurrent_block_manager_impl.h"
#include "core/kv_cache/block/linear_state_block_manager.h"
#include "core/kv_cache/block/sliding_window_block_manager.h"
#include "core/kv_cache/block/vmm_partition_block_manager.h"
#include "core/kv_cache/layout/cache_restore.h"
#include "core/kv_cache/layout/cache_table_layout.h"
#include "core/kv_cache/layout/history_growth_plan.h"
#include "core/kv_cache/layout/recurrent_state_growth_plan.h"
#include "core/kv_cache/layout/sliding_window_retention.h"
#include "core/kv_cache/layout/static_kv_layout.h"

namespace xllm {

namespace {

// Sequence-scoped partitions hold a single slot regardless of token count.
size_t append_block_count(const BlockManager& leaf,
                          size_t held_blocks,
                          size_t num_tokens) {
  if (leaf.cache_retention() == CacheRetention::SEQUENCE) {
    return held_blocks == 0 ? 1 : 0;
  }
  return HistoryGrowthPlan(leaf.block_size(), held_blocks, num_tokens)
      .additional_blocks();
}

const CacheTableSlot* decoder_window(const BlockManager::Options& options) {
  const auto& tables = options.cache_tables();
  return tables ? tables->decoder_window() : nullptr;
}

// Replaying only the encoder can reconstruct a missing resident window.
// Host and virtual histories need the original snapshot at the same boundary.
bool can_replay_encoder(const BlockManager::Options& options) {
  return decoder_window(options) && !options.enable_vmm_kvcache() &&
         !options.enable_host_offload();
}

SlidingWindowRetention window_retention(const BlockManager& leaf) {
  return SlidingWindowRetention(leaf.block_size(),
                                leaf.options().sliding_window_size(),
                                leaf.options().num_speculative_tokens());
}

struct WindowGrowth {
  size_t skipped_blocks = 0;
  size_t live_blocks = 0;
  size_t expired_blocks = 0;
};

WindowGrowth plan_window_growth(const BlockManager& leaf,
                                const Sequence& sequence,
                                const KVCacheState& state,
                                size_t num_tokens,
                                const CacheTableSlot* decoder) {
  const size_t held = state.num_blocks(leaf.partition_id());
  const HistoryGrowthPlan history(leaf.block_size(), held, num_tokens);
  if (history.additional_blocks() == 0) {
    return {};
  }

  const auto retention = window_retention(leaf);
  // Device progress also determines which part of the Host window is live.
  const size_t restored = sequence.kv_cache_tokens_num();
  size_t begin = held;
  if (held == 0 && decoder && decoder->partition_id == leaf.partition_id() &&
      restored > 0) {
    // The decoder has no shared encoder history before the restored suffix.
    CHECK_LE(restored, num_tokens);
    begin = restored / leaf.block_size();
  } else if (held == 0 && state.swa_replay_start()) {
    const size_t replay = *state.swa_replay_start();
    CHECK_LE(replay, num_tokens);
    begin = replay / leaf.block_size();
  } else if (restored > state.kv_cache_tokens_num()) {
    CHECK_LE(restored, num_tokens);
    begin = std::max(held, retention.restore_begin_block(restored));
  } else if (held == 0 && leaf.options().instance_is_decode()) {
    begin = retention.restore_begin_block(num_tokens);
  }

  return {.skipped_blocks = begin - held,
          .live_blocks = history.required_blocks() - begin,
          .expired_blocks = retention.release_end_block(restored, held)};
}

RecurrentStateGrowthPlan plan_recurrent_growth(const BlockManager& leaf,
                                               const Sequence& sequence,
                                               const KVCacheState& state) {
  const auto& id = leaf.partition_id();
  const Slice<Block> slots = state.blocks(id);
  CHECK(slots.empty() || slots.back().is_valid());
  RecurrentLiveSlot live_slot = RecurrentLiveSlot::ABSENT;
  if (!slots.empty()) {
    // A forward lease pins virtual storage without making its output a
    // checkpoint. Only a mounted restore source needs a separate write ID.
    const bool shared = leaf.options().virtual_block_pool()
                            ? state.shared_blocks_num(id) == slots.size()
                            : slots.back().is_shared();
    live_slot = shared ? RecurrentLiveSlot::SHARED : RecurrentLiveSlot::PRIVATE;
  }
  return RecurrentStateGrowthPlan(
      leaf.block_size(),
      leaf.options().enable_prefix_cache(),
      RecurrentStateProgress{
          .live_slot = live_slot,
          .cached_tokens = state.kv_cache_tokens_num(),
          .published_checkpoint_index = state.num_cached_blocks(id),
          .decode_step = leaf.options().instance_is_decode() ||
                         !sequence.is_prefill_stage(),
          .graph_warmup = sequence.is_graph_warmup()});
}

struct RecurrentCheckpoint {
  size_t index;
  XXH3Key hash;
  bool publish;
};

struct StagedGrowth {
  CacheGrowthReservation reservation;
  size_t skipped_blocks = 0;
  Slice<Block> expired = {};
  std::optional<RecurrentCheckpoint> checkpoint = std::nullopt;
  bool optional_output = false;
};

std::optional<StagedGrowth> reserve_recurrent_growth(BlockManager& leaf,
                                                     Sequence& sequence,
                                                     const KVCacheState& state,
                                                     SlabPlacement* placement) {
  const auto plan = plan_recurrent_growth(leaf, sequence, state);
  std::optional<RecurrentCheckpoint> checkpoint;
  bool cached = false;
  if (const auto index = plan.checkpoint_index()) {
    sequence.update_linear_state_hashes(
        static_cast<uint32_t>(leaf.block_size()));
    const auto hashes = sequence.linear_state_hashes();
    CHECK_GE(hashes.size(), *index);
    const XXH3Key& hash = hashes[*index - 1];
    cached = leaf.has_checkpoint(hash, state.prefix_producer());
    checkpoint =
        RecurrentCheckpoint{.index = *index, .hash = hash, .publish = !cached};
  }
  if (plan.additional_slots(cached) == 0) {
    return StagedGrowth{.reservation = CacheGrowthReservation(),
                        .checkpoint = checkpoint};
  }

  // Never recycle the live read source, even when its hash is already cached.
  const Slice<Block> slots = state.blocks(leaf.partition_id());
  const auto recyclable = slots.slice(0, slots.empty() ? 0 : slots.size() - 1);
  auto output = leaf.reserve_recurrent_slot(recyclable, placement);
  if (!output) {
    if (!plan.can_advance_with(/*allocated_slots=*/0)) {
      return std::nullopt;
    }
    // Keep the private live slot writable and skip this optional checkpoint.
    return StagedGrowth{.reservation = CacheGrowthReservation()};
  }
  return StagedGrowth{.reservation = std::move(*output),
                      .checkpoint = checkpoint,
                      .optional_output = plan.can_advance_with(0)};
}

void commit_recurrent_growth(
    BlockManager& leaf,
    KVCacheState& state,
    const std::optional<RecurrentCheckpoint>& checkpoint) {
  const auto& id = leaf.partition_id();
  state.retain_recurrent_source(id);
  if (!checkpoint) {
    return;
  }
  if (checkpoint->publish) {
    Block& source = state.mutable_blocks(id)->back();
    source.set_hash_value(checkpoint->hash.data);
    leaf.cache_checkpoint(source, state.prefix_producer());
  }
  state.set_num_cached_blocks(id, checkpoint->index);
}

// The logical cursor bounds the scheduled contents; the attached producer
// independently controls readability. Confirmed tokens provide hash lookahead.
size_t publishable_tokens(const Sequence& seq, const BlockManager& leaf) {
  const size_t num_lookahead_tokens = leaf.options().num_lookahead_tokens();
  const size_t token_count = seq.hash_tokens(num_lookahead_tokens).size();
  const size_t ready_tokens = token_count > num_lookahead_tokens
                                  ? token_count - num_lookahead_tokens
                                  : 0;
  return std::min(seq.kv_cache_tokens_num(), ready_tokens);
}

// Publish a dependency-complete range and advance its cursor together. Callers
// select the range; the leaf's identity policy owns the extra hash tokens.
void publish_blocks(Sequence& seq,
                    BlockManager& leaf,
                    size_t begin,
                    size_t end,
                    const std::shared_ptr<PrefixCacheProducer>& producer) {
  if (end <= begin) {
    return;
  }
  const size_t num_lookahead_tokens = leaf.options().num_lookahead_tokens();
  const size_t block_size = leaf.block_size();
  const size_t token_end = end * block_size + num_lookahead_tokens;
  KVCacheState& kv = seq.kv_state();
  const CachePartitionId& id = leaf.partition_id();
  leaf.cache(
      seq.hash_tokens(num_lookahead_tokens).slice(/*start=*/0, token_end),
      *kv.mutable_blocks(id),
      begin,
      seq.mm_data(),
      seq.block_hashes(static_cast<uint32_t>(block_size), num_lookahead_tokens),
      producer);
  kv.set_num_cached_blocks(id, end);
}

// Wrap the leaf in a concurrency adapter when sequence-level calls may run
// off the scheduler thread (disagg PD / kvcache store / host-offload).
std::unique_ptr<BlockManager> maybe_concurrent(
    std::unique_ptr<BlockManager> leaf) {
  const BlockManager::Options& options = leaf->options();
  if (options.enable_disagg_pd() || options.enable_kvcache_store() ||
      options.enable_host_offload()) {
    return std::make_unique<ConcurrentBlockManagerImpl>(std::move(leaf));
  }
  return leaf;
}

// Restore always consumes a complete history prefix. Keep only the exact
// recurrent checkpoint and leave its preceding logical positions empty.
void mount_prefix(KVCacheState& state,
                  CompositeBlockManager::ProbeResult& probe,
                  size_t tokens) {
  BlockManager& leaf = *probe.leaf;
  auto& blocks = probe.blocks;
  const size_t end = tokens / leaf.block_size();
  if (end < blocks.size()) {
    leaf.release(std::span<Block>(blocks).subspan(end));
    blocks.resize(end);
  }
  if (leaf.cache_retention() == CacheRetention::HISTORY) {
    state.mount_shared_history(leaf.partition_id(), std::move(blocks));
    return;
  }
  if (leaf.cache_retention() == CacheRetention::RECURRENT && end > 1) {
    leaf.release(std::span<Block>(blocks).first(end - 1));
  }
  state.mount_composite_shared(leaf.partition_id(), std::move(blocks));
}

}  // namespace

CompositeBlockManager::PartitionMap build_composite_partitions(
    const BlockManager::Options& options,
    int32_t dp_rank,
    VmmKVPageAllocator* page_allocator) {
  CompositeBlockManager::PartitionMap leaves;
  const std::string& model_id = options.model_id();
  BlockManager::Options cache_options = options;
  if (options.enable_shared_kv_cache()) {
    CHECK(!options.enable_vmm_kvcache());
    CHECK(options.enable_linear_state());
    CHECK(options.grouped_partitions().empty());
    CHECK_EQ(options.num_blocks(),
             static_cast<uint32_t>(options.linear_state_num_slots()));
    cache_options.shared_block_pool(
        options.shared_layout()
            ? std::make_shared<StaticKVBlockPool>(options.num_blocks(),
                                                  *options.shared_layout())
            : std::make_shared<StaticKVBlockPool>(
                  options.num_blocks(), options.shared_linear_state_slots()));
  }

  bool prefix_cache_on = options.enable_prefix_cache();
  const bool is_decode = options.instance_is_decode();
  // A window alone cannot restore a complete grouped prefix.
  const auto& partitions = options.grouped_partitions();
  if (prefix_cache_on && !partitions.empty()) {
    const bool has_history =
        std::ranges::any_of(partitions, [](const auto& partition) {
          return partition.participates_in_admission();
        });
    prefix_cache_on =
        has_history &&
        std::ranges::all_of(partitions, [is_decode](const auto& partition) {
          return partition.enable_prefix_cache() ||
                 (is_decode && partition.is_sliding_window());
        });
  }

  std::shared_ptr<VmmKVBlockPool> virtual_pool;
  // Only flat K/V pages have a common block width. A single packed
  // history partition also needs per-tensor byte ranges.
  if (options.enable_vmm_kvcache() && options.virtual_block_bytes() == 0) {
    CHECK(page_allocator);
    virtual_pool = std::make_shared<VmmKVBlockPool>(
        *page_allocator, model_id, dp_rank, options.draft_partitions());
    cache_options.virtual_block_pool(virtual_pool);
  }
  const bool prefill_prefix_cache = prefix_cache_on && !is_decode;

  // LINEAR holds recurrent state in addition to KV and must not determine
  // token capacity. The concurrent wrapper also covers off-scheduler callers.
  if (options.enable_linear_state()) {
    CHECK_GT(options.linear_state_num_slots(), 0)
        << "linear_state_num_slots must be set when linear state is enabled";
    int32_t chunk_stride = options.linear_state_chunk_stride();
    // With prefix caching, the slot stride is the checkpoint boundary.
    // Decode can disable chunked prefill, leaving its unused stride unset.
    if (prefill_prefix_cache) {
      CHECK_GT(chunk_stride, 0) << "max_tokens_per_chunk_for_prefill must be "
                                   "positive for linear state prefix cache";
    } else if (chunk_stride <= 0) {
      chunk_stride = 1;
    }
    BlockManager::Options linear_opts = cache_options;
    linear_opts
        .num_blocks(static_cast<uint32_t>(options.linear_state_num_slots()))
        .block_size(chunk_stride)
        .enable_prefix_cache(prefill_prefix_cache)
        .instance_is_decode(is_decode)
        .partition_id(options.linear_partition_id().value_or(
            CachePartitionId{model_id, 1}));
    const CachePartitionId linear_id = *linear_opts.partition_id();
    std::unique_ptr<BlockManager> leaf;
    if (virtual_pool) {
      leaf =
          std::make_unique<VmmPartitionBlockManager<LinearStateBlockManager>>(
              linear_opts);
    } else {
      leaf = std::make_unique<LinearStateBlockManager>(std::move(linear_opts));
    }
    CHECK(leaves
              .emplace(linear_id,
                       CompositeBlockManager::LeafEntry{
                           maybe_concurrent(std::move(leaf)),
                           /*participates_in_admission=*/false,
                           BlockType::LINEAR})
              .second)
        << "Cache partitions require distinct model-scoped identities";
  }

  if (options.grouped_partitions().empty()) {
    // Normal / Qwen / virtual memory: a single KV leaf.
    BlockManager::Options kv_opts = cache_options;
    kv_opts.block_type(BlockType::KV)
        .partition_id(
            options.partition_id().value_or(CachePartitionId{model_id, 0}));
    kv_opts.enable_prefix_cache(prefix_cache_on);

    std::unique_ptr<BlockManager> leaf;
    if (virtual_pool) {
      leaf =
          std::make_unique<VmmPartitionBlockManager<BlockManagerImpl>>(kv_opts);
    } else if (kv_opts.enable_vmm_kvcache()) {
      CHECK(page_allocator != nullptr)
          << "Virtual memory KV cache requires a page allocator";
      leaf = std::make_unique<VmmKVBlockManager>(
          kv_opts, *page_allocator, dp_rank);
    } else {
      leaf = std::make_unique<BlockManagerImpl>(kv_opts);
    }
    CHECK(leaves
              .emplace(*kv_opts.partition_id(),
                       CompositeBlockManager::LeafEntry{
                           maybe_concurrent(std::move(leaf)),
                           /*participates_in_admission=*/true,
                           BlockType::KV})
              .second)
        << "Cache partitions require distinct model-scoped identities";
    return leaves;
  }

  const auto& tables = options.cache_tables();
  const auto make_window =
      [](const BlockManager::Options& opts) -> std::unique_ptr<BlockManager> {
    if (opts.virtual_block_pool()) {
      return std::make_unique<
          VmmPartitionBlockManager<SlidingWindowBlockManager>>(opts);
    }
    return std::make_unique<SlidingWindowBlockManager>(opts);
  };
  // A standalone partition set can contain several leaves in one pool.
  // Only unambiguous pool aliases can serve legacy callers.
  std::map<BlockType, size_t> binding_counts;
  if (!tables) {
    for (const auto& partition : partitions) {
      if (const auto pool = CacheTableLayout::grouped_pool(partition)) {
        ++binding_counts[*pool];
      }
    }
  }
  for (const auto& partition : partitions) {
    BlockManager::Options opts = options;
    const std::optional<BlockType> key =
        tables ? tables->pool(partition.id())
               : CacheTableLayout::grouped_pool(partition);
    const bool sliding = key == BlockType::SWA;
    const bool prefill_only =
        sliding || key == BlockType::C1 || key == BlockType::C2;
    const bool enable_prefix =
        partition.enable_prefix_cache() &&
        (prefill_only ? prefill_prefix_cache : prefix_cache_on);
    opts.virtual_block_pool(virtual_pool)
        .block_size(partition.token_stride())
        .block_type(key.value_or(BlockType::KV))
        .partition_id(partition.id())
        .enable_prefix_cache(enable_prefix);
    std::unique_ptr<BlockManager> leaf;
    if (sliding) {
      CHECK_GT(options.swa_num_blocks(), 0u)
          << "swa_num_blocks must be provided by the KV cache estimator";
      opts.num_blocks(options.swa_num_blocks())
          .sliding_window_size(partition.sliding_window());
      if (const auto* decoder = decoder_window(options)) {
        auto decoder_opts = opts;
        const auto& decoder_id = decoder->partition_id;
        decoder_opts.partition_id(decoder_id).enable_prefix_cache(false);
        CHECK(leaves
                  .emplace(decoder_id,
                           CompositeBlockManager::LeafEntry{
                               make_window(decoder_opts),
                               /*participates_in_admission=*/false,
                               /*legacy_type=*/std::nullopt})
                  .second);
      }
      leaf = make_window(opts);
    } else {
      opts.num_blocks(options.num_blocks() / partition.compression_ratio());
      if (virtual_pool) {
        leaf =
            std::make_unique<VmmPartitionBlockManager<BlockManagerImpl>>(opts);
      } else {
        leaf = std::make_unique<BlockManagerImpl>(opts);
      }
    }
    auto legacy_type = key;
    if (!tables && key && binding_counts.at(*key) != 1) {
      legacy_type.reset();
    }
    const bool inserted =
        leaves
            .emplace(partition.id(),
                     CompositeBlockManager::LeafEntry{
                         maybe_concurrent(std::move(leaf)),
                         partition.participates_in_admission(),
                         legacy_type})
            .second;
    CHECK(inserted)
        << "Cache partitions require distinct model-scoped identities";
  }
  return leaves;
}

CompositeBlockManager::CompositeBlockManager(PartitionMap partitions,
                                             BlockManager::Options options,
                                             CacheTier cache_tier)
    : options_(std::move(options)),
      partitions_(std::move(partitions)),
      cache_tier_(cache_tier) {
  CHECK(!partitions_.empty());
  for (const auto& [id, entry] : partitions_) {
    CHECK(id == entry.leaf->partition_id());
    if (const auto& pool = entry.leaf->options().virtual_block_pool()) {
      virtual_block_pool_ = pool;
    }
    const bool supports_prefix_cache =
        entry.leaf->options().enable_prefix_cache();
    if (!entry.legacy_type.has_value()) {
      // Host and Store restore the encoder window. The decoder uses private
      // pages rebuilt from the prompt suffix and has no transfer slot.
      const auto* decoder = decoder_window(options_);
      CHECK(!options_.enable_disagg_pd() &&
            ((!options_.enable_host_offload() &&
              !options_.enable_kvcache_store()) ||
             (decoder && id == decoder->partition_id)))
          << "Unbound partitions require partition-aware transfer protocols";
      continue;
    }
    CHECK(leaves_
              .emplace(*entry.legacy_type,
                       LegacyLeafEntry{entry.leaf.get(), supports_prefix_cache})
              .second)
        << "A worker slot can bind only one partition";
  }
  growth_order_.reserve(partitions_.size());
  for (const auto& [type, entry] : leaves_) {
    growth_order_.emplace_back(entry.leaf);
  }
  for (const auto& [id, entry] : partitions_) {
    if (!entry.legacy_type.has_value()) {
      growth_order_.emplace_back(entry.leaf.get());
    }
  }
  if (options_.enable_prefix_cache()) {
    prefix_dependencies_ = PrefixCacheDependencies(growth_order_);
  }
  if (options_.enable_shared_kv_cache()) {
    CHECK(cache_tier == CacheTier::DEVICE);
    shared_block_pool_ = leaf_of(BlockType::KV)->options().shared_block_pool();
    CHECK(shared_block_pool_ != nullptr);
    CHECK_EQ(shared_block_pool_,
             leaf_of(BlockType::LINEAR)->options().shared_block_pool());
  }
}

BlockManager* CompositeBlockManager::leaf_of(BlockType type) const {
  auto it = leaves_.find(type);
  return it == leaves_.end() ? nullptr : it->second.leaf;
}

void CompositeBlockManager::bind_sequence_state(KVCacheState& state) const {
  if (cache_tier_ == CacheTier::DEVICE &&
      state.cache_tables() != options_.cache_tables()) {
    state.bind_cache_tables(options_.cache_tables());
  }
  for (const auto& [id, entry] : partitions_) {
    state.bind_partition(id, entry.leaf->cache_retention(), entry.legacy_type);
  }
}

std::shared_ptr<KVCacheBlockLease> CompositeBlockManager::begin_prefix_batch() {
  auto producer = std::make_shared<PrefixCacheProducer>(
      prefix_execution_domain_, ++prefix_step_);
  return std::make_shared<KVCacheBlockLease>(
      std::vector<Block>{},
      std::vector<std::shared_ptr<KVCacheBlockLease>>{},
      std::move(producer));
}

void CompositeBlockManager::publish_prefix(Sequence* seq) {
  publish_prefix_up_to(seq,
                       std::numeric_limits<size_t>::max(),
                       seq ? seq->kv_state().prefix_producer() : nullptr);
}

void CompositeBlockManager::publish_prefix_up_to(
    Sequence* seq,
    size_t token_limit,
    const std::shared_ptr<PrefixCacheProducer>& producer) {
  if (seq == nullptr || seq->is_graph_warmup() ||
      cache_tier_ == CacheTier::HOST) {
    return;
  }
  KVCacheState& kv = seq->kv_state();
  bind_sequence_state(kv);

  const size_t stride = prefix_dependencies_.history_stride();
  size_t cacheable_tokens = token_limit;
  for (const auto* leaf : prefix_dependencies_.partitions()) {
    if (leaf->cache_retention() == CacheRetention::RECURRENT) {
      continue;
    }
    cacheable_tokens =
        std::min({cacheable_tokens,
                  publishable_tokens(*seq, *leaf),
                  kv.num_blocks(leaf->partition_id()) * leaf->block_size()});
  }
  cacheable_tokens = cacheable_tokens / stride * stride;
  for (BlockManager* partition : prefix_dependencies_.partitions()) {
    BlockManager& leaf = *partition;
    if (leaf.cache_retention() == CacheRetention::RECURRENT) {
      continue;
    }
    const size_t block_size = leaf.block_size();
    size_t cached = kv.num_cached_blocks(leaf.partition_id());
    const size_t end = cacheable_tokens / block_size;
    if (end <= cached) {
      continue;
    }
    if (leaf.cache_retention() == CacheRetention::WINDOW) {
      if (can_replay_encoder(options_) &&
          kv.kv_cache_tokens_num() < seq->num_prompt_tokens()) {
        continue;
      }
      const size_t blocks_per_unit = stride / block_size;
      const size_t blocks_per_window = leaf.options().swa_blocks_per_seq();

      // SWA only needs the window immediately preceding each restorable
      // checkpoint. Advance the cursor over earlier positions without
      // inserting them; LinearStatePrefixCache keeps those positions sparse.
      const size_t completed_units = cacheable_tokens / stride;
      for (size_t unit = cached / blocks_per_unit + 1; unit <= completed_units;
           ++unit) {
        const size_t unit_end = unit * blocks_per_unit;
        const size_t window_begin =
            unit_end > blocks_per_window ? unit_end - blocks_per_window : 0;
        const size_t publish_begin = std::max(cached, window_begin);
        publish_blocks(*seq, leaf, publish_begin, unit_end, producer);
        cached = unit_end;
      }
      continue;
    }

    publish_blocks(*seq, leaf, cached, end, producer);
  }
}

KVCacheState& CompositeBlockManager::kv_state_for(Sequence& seq) const {
  if (cache_tier_ == CacheTier::HOST) {
    return seq.host_kv_state();
  }
  return seq.kv_state();
}

bool CompositeBlockManager::uses_recurrent_slots(
    CacheRetention retention) const {
  // Host checkpoints grow by logical stride. Only device state needs a
  // private live slot and may publish a recurrent checkpoint.
  return retention == CacheRetention::RECURRENT &&
         cache_tier_ == CacheTier::DEVICE;
}

bool CompositeBlockManager::allocate_sequence(Sequence* seq,
                                              size_t num_tokens,
                                              bool cache_prefix) {
  if (seq == nullptr) {
    return false;
  }
  KVCacheState& kv_state = kv_state_for(*seq);
  bind_sequence_state(kv_state);
  const size_t previous_checkpoint =
      kv_state.num_cached_blocks(BlockType::LINEAR);

  // Reservations own newly acquired resources and recyclable aliases. No leaf
  // changes sequence blocks or publication cursors until all demands are met.
  std::map<CachePartitionId, StagedGrowth> staged;
  // KV and recurrent allocations share one hint. Discard its changes if a
  // later partition cannot reserve its blocks.
  std::optional<SlabPlacement> placement;
  if (shared_block_pool_ && shared_block_pool_->uses_slabs()) {
    placement = kv_state.slab_placement();
  }

  for (BlockManager* leaf : growth_order_) {
    const CachePartitionId& id = leaf->partition_id();
    const CacheRetention retention = leaf->cache_retention();
    const bool recurrent = uses_recurrent_slots(retention);
    WindowGrowth window;
    size_t count = 0;
    if (retention == CacheRetention::WINDOW) {
      window = plan_window_growth(
          *leaf, *seq, kv_state, num_tokens, decoder_window(options_));
      count = window.live_blocks;
    } else if (!recurrent) {
      count = append_block_count(*leaf, kv_state.num_blocks(id), num_tokens);
    }
    if (!recurrent && count == 0) {
      // A restored decoder may need only logical gaps until its first write.
      if (window.skipped_blocks > 0) {
        staged.emplace(
            id, StagedGrowth{CacheGrowthReservation(), window.skipped_blocks});
      }
      continue;
    }

    const auto& pool = leaf->options().shared_block_pool();
    SlabPlacement* hint = pool && placement ? &*placement : nullptr;
    const auto reserve = [&]() -> std::optional<StagedGrowth> {
      if (recurrent) {
        return reserve_recurrent_growth(*leaf, *seq, kv_state, hint);
      }
      if (retention == CacheRetention::WINDOW) {
        const auto expired =
            kv_state.blocks(id).slice(0, window.expired_blocks);
        auto live = leaf->reserve_window_blocks(count, expired);
        if (!live) {
          return std::nullopt;
        }
        return StagedGrowth{std::move(*live), window.skipped_blocks, expired};
      }
      auto history = leaf->reserve_history_blocks(count, hint);
      if (!history) {
        return std::nullopt;
      }
      return StagedGrowth{.reservation = std::move(*history)};
    };
    auto growth = reserve();
    if (!growth && shared_block_pool_ && pool == shared_block_pool_) {
      // Bound retries to the cache snapshot. Other threads may publish new
      // entries between attempts, but the planned append count stays fixed.
      size_t remaining_evictions = num_blocks_in_prefix_cache();
      while (!growth && remaining_evictions > 0 && reclaim_shared_cache()) {
        --remaining_evictions;
        growth = reserve();
      }
    }
    if (!growth) {
      return false;
    }
    staged.emplace(id, std::move(*growth));
  }

  // Map all required partitions before publishing any sequence changes.
  if (virtual_block_pool_) {
    std::vector<VmmKVBlockPool::Growth> mappings;
    mappings.reserve(staged.size());
    StagedGrowth* optional_output = nullptr;
    for (auto& [id, growth] : staged) {
      auto& leaf = *partitions_.at(id).leaf;
      if (growth.optional_output) {
        optional_output = &growth;
      } else if (growth.reservation.size()) {
        mappings.emplace_back(leaf, growth.reservation, growth.expired);
      }
    }
    if (optional_output) {
      // Try the checkpoint before evicting any prefix. Under page pressure
      // the live state stays writable and no checkpoint can be published.
      mappings.emplace_back(*leaf_of(BlockType::LINEAR),
                            optional_output->reservation);
      if (virtual_block_pool_->map_growth(mappings)) {
        mappings.clear();
      } else {
        mappings.pop_back();
        optional_output->reservation = CacheGrowthReservation();
        optional_output->checkpoint.reset();
      }
    }
    if (!mappings.empty() && !virtual_block_pool_->reserve_growth(
                                 mappings, prefix_dependencies_.partitions())) {
      return false;
    }
  }

  // Retire borrowed window sources before publication can expose them again.
  // All other expired blocks can still participate in the completed prefix.
  for (auto& [id, growth] : staged) {
    BlockManager& leaf = *partitions_.at(id).leaf;
    auto& reserved = growth.reservation;
    if (leaf.cache_retention() == CacheRetention::WINDOW) {
      kv_state.append_window_blocks(id,
                                    growth.skipped_blocks,
                                    reserved.recycled_positions(),
                                    std::move(reserved).take_blocks());
      continue;
    }
    if (uses_recurrent_slots(leaf.cache_retention())) {
      commit_recurrent_growth(leaf, kv_state, growth.checkpoint);
    }
    kv_state.add_blocks(id, std::move(reserved).take_blocks());
  }
  staged.clear();
  if (placement) {
    kv_state.set_slab_placement(*placement);
  }
  if (cache_prefix) {
    publish_prefix(seq);
  }
  const size_t checkpoint = kv_state.num_cached_blocks(BlockType::LINEAR);
  if (placement && checkpoint > previous_checkpoint) {
    record_shared_checkpoint(*seq, checkpoint);
  }

  // Release slid-out SWA blocks only after they have had a chance to enter the
  // prefix cache.
  release_out_of_window_for_sequence(seq);
  return true;
}

void CompositeBlockManager::release_out_of_window_for_sequence(Sequence* seq) {
  if (seq == nullptr) {
    return;
  }
  KVCacheState& kv_state = kv_state_for(*seq);
  bind_sequence_state(kv_state);
  for (auto& [id, entry] : partitions_) {
    if (entry.leaf->cache_retention() != CacheRetention::WINDOW) {
      continue;
    }
    const size_t expired = window_retention(*entry.leaf)
                               .release_end_block(seq->kv_cache_tokens_num(),
                                                  kv_state.num_blocks(id));
    if (expired > 0) {
      kv_state.release_blocks_before(id, expired);
    }
  }
}

void CompositeBlockManager::deallocate_for_sequence(Sequence* seq,
                                                    bool cache_prefix) {
  if (seq == nullptr || cache_tier_ == CacheTier::HOST) {
    return;
  }
  // Prefix publication needs the live cache state. Reset consumes its block
  // ownership as well as the sequence metadata.
  if (cache_prefix) {
    publish_prefix(seq);
  }
  seq->reset();
}

std::vector<CompositeBlockManager::ProbeResult>
CompositeBlockManager::probe_prefix_cache(Sequence& seq) const {
  const KVCacheState& existing_state = kv_state_for(seq);
  std::vector<ProbeResult> probes;
  probes.reserve(prefix_dependencies_.partitions().size());
  for (BlockManager* partition : prefix_dependencies_.partitions()) {
    BlockManager& leaf = *partition;
    const uint32_t block_size = static_cast<uint32_t>(leaf.block_size());
    const size_t num_lookahead_tokens = leaf.options().num_lookahead_tokens();
    Slice<XXH3Key> hashes;
    Slice<Block> existed;
    if (leaf.cache_retention() == CacheRetention::RECURRENT) {
      seq.update_linear_state_hashes(block_size);
      hashes = seq.linear_state_hashes();
    } else {
      hashes = seq.block_hashes(block_size, num_lookahead_tokens);
      const auto& id = leaf.partition_id();
      existed = existing_state.blocks(id).slice(
          0, existing_state.shared_blocks_num(id));
    }
    probes.emplace_back(
        ProbeResult{/*leaf=*/&leaf,
                    /*blocks=*/
                    leaf.allocate_shared(seq.hash_tokens(num_lookahead_tokens),
                                         existed,
                                         seq.mm_data(),
                                         hashes,
                                         seq.kv_state().prefix_consumer())});
  }
  return probes;
}

void CompositeBlockManager::release_probes(std::vector<ProbeResult>& probes) {
  for (ProbeResult& probe : probes) {
    if (!probe.blocks.empty()) {
      Block::release(std::move(probe.blocks));
    }
  }
  probes.clear();
}

size_t CompositeBlockManager::prefix_token_limit(size_t prompt_tokens) const {
  const size_t limit = DenseCacheRestore::prefix_limit(prompt_tokens);
  if (!decoder_window(options_)) {
    return limit;
  }
  // Every tier must leave the decoder enough tokens to rebuild its private
  // window and cover speculative backtracking before the next prediction.
  const size_t suffix =
      leaf_of(BlockType::SWA)->options().sliding_window_size() +
      options_.num_speculative_tokens();
  return limit - std::min(limit, suffix);
}

void CompositeBlockManager::allocate_shared_for_sequence(Sequence* seq) {
  if (seq == nullptr || prefix_dependencies_.empty()) {
    return;
  }
  KVCacheState& kv_state = kv_state_for(*seq);
  bind_sequence_state(kv_state);
  const auto* recurrent = prefix_dependencies_.recurrent();
  if (((recurrent || prefix_dependencies_.has_window()) &&
       kv_state.prefix_cache_matched()) ||
      kv_state.swa_replay_start()) {
    return;
  }

  const size_t num_tokens = seq->num_tokens();
  const size_t stride = prefix_dependencies_.history_stride();
  const bool shared_slabs =
      shared_block_pool_ && shared_block_pool_->uses_slabs();
  if (shared_slabs && recurrent) {
    const size_t full_blocks = num_tokens / stride + (num_tokens % stride != 0);
    // Pinning the source checkpoint requires space for a private output.
    if (!options_.shared_layout()->can_fit(full_blocks, 2)) {
      kv_state.set_prefix_cache_matched();
      return;
    }
  }

  // A decode handoff carries the prompt cursor before device pages arrive.
  if (options_.instance_is_decode() && !kv_state.has_any_blocks()) {
    kv_state.set_kv_cache_tokens_num(0);
  }
  const size_t previous_tokens = kv_state.kv_cache_tokens_num();
  auto probes = probe_prefix_cache(*seq);
  const bool bounded_replay = decoder_window(options_) != nullptr;
  size_t limit = prefix_token_limit(num_tokens);
  for (const auto& probe : probes) {
    const auto& leaf = *probe.leaf;
    if (leaf.cache_retention() == CacheRetention::HISTORY) {
      limit = std::min(limit, probe.blocks.size() * leaf.block_size());
    }
  }
  const size_t history = limit / stride * stride;
  const bool allow_replay = can_replay_encoder(options_);
  const size_t floor = allow_replay && history > 0 ? history - stride : 0;
  const size_t selected =
      prefix_dependencies_.select_tokens(history, floor, [&](size_t slot) {
        return Slice<Block>(probes[slot].blocks);
      });
  const bool replay_window = allow_replay && selected < history;
  const size_t restored = replay_window ? history : selected;
  if (restored <= previous_tokens) {
    release_probes(probes);
    kv_state.set_prefix_cache_matched();
    return;
  }
  if (shared_slabs && recurrent) {
    record_shared_checkpoint(*seq, restored / recurrent->block_size());
  }
  for (auto& probe : probes) {
    if (replay_window &&
        probe.leaf->cache_retention() == CacheRetention::WINDOW) {
      Block::release(std::move(probe.blocks));
      continue;
    }
    mount_prefix(kv_state, probe, restored);
  }
  if (bounded_replay) {
    kv_state.set_shared_tokens_num(restored);
  }
  if (replay_window) {
    // Keep the mounted history immutable while replaying the C2-aligned tail.
    const size_t window_tokens =
        leaf_of(BlockType::SWA)->options().sliding_window_size();
    const size_t start = (restored - std::min(restored, window_tokens)) / 2 * 2;
    kv_state.set_swa_replay_start(start);
    kv_state.set_kv_cache_tokens_num(start);
  } else {
    kv_state.set_kv_cache_tokens_num(restored);
  }
  if (kv_state.kv_cache_tokens_num() > previous_tokens) {
    // A newly mounted prefix is readable in this consumer's execution scope.
    // A discarded scope must not leave its advanced cursor usable on retry.
    kv_state.set_prefix_producer(kv_state.prefix_consumer());
  }
  kv_state.set_prefix_cache_matched();
}

void CompositeBlockManager::record_shared_checkpoint(Sequence& seq,
                                                     size_t checkpoint_index) {
  BlockManager* full = leaf_of(BlockType::KV);
  BlockManager* linear = leaf_of(BlockType::LINEAR);
  CHECK(full != nullptr && linear != nullptr);
  const size_t full_block_size = full->block_size();
  const size_t linear_block_size = linear->block_size();
  const size_t tokens = checkpoint_index * linear_block_size;
  if (tokens == 0 || tokens % full_block_size != 0) {
    return;
  }
  const Slice<XXH3Key> full_hashes =
      seq.block_hashes(static_cast<uint32_t>(full_block_size),
                       full->options().num_lookahead_tokens());
  seq.update_linear_state_hashes(static_cast<uint32_t>(linear_block_size));
  const size_t full_count = tokens / full_block_size;
  CHECK_LE(full_count, full_hashes.size());
  CHECK_LE(checkpoint_index, seq.linear_state_hashes().size());
  // MTP Full keys include the next token, while the recurrent checkpoint key
  // describes only the prefix. Multiple Full endpoints may share one state.
  full->set_prefix_dependency(full_hashes[full_count - 1],
                              seq.linear_state_hashes()[checkpoint_index - 1]);
}

void CompositeBlockManager::publish_prefix(Sequence* seq, size_t num_tokens) {
  // Windows are published at the next growth boundary, before expiration.
  if (seq == nullptr || seq->is_graph_warmup() ||
      cache_tier_ == CacheTier::HOST) {
    return;
  }
  if (prefix_dependencies_.has_window() || prefix_dependencies_.empty()) {
    return;
  }
  KVCacheState& kv_state = seq->kv_state();
  bind_sequence_state(kv_state);
  for (BlockManager* partition : prefix_dependencies_.partitions()) {
    if (partition->cache_retention() != CacheRetention::HISTORY) {
      continue;
    }
    BlockManager& kv_leaf = *partition;
    const CachePartitionId& id = kv_leaf.partition_id();
    const size_t block_size = kv_leaf.block_size();
    const size_t num_lookahead_tokens =
        kv_leaf.options().num_lookahead_tokens();
    const Slice<int32_t> tokens = seq->hash_tokens(num_lookahead_tokens);
    const size_t publish_tokens =
        num_lookahead_tokens || kv_state.prefix_consumer() == nullptr
            ? std::min(num_tokens, kv_state.kv_cache_tokens_num())
            : num_tokens;
    const size_t publish_end = std::min(
        {publish_tokens / block_size,
         kv_state.num_blocks(id),
         num_hash_blocks(num_lookahead_tokens, tokens.size(), block_size)});
    const size_t previous_end =
        std::min(publish_end, kv_state.kv_cache_tokens_num() / block_size);
    publish_blocks(*seq,
                   kv_leaf,
                   kv_state.num_cached_blocks(id),
                   previous_end,
                   kv_state.prefix_producer());
    publish_blocks(*seq,
                   kv_leaf,
                   std::min(kv_state.num_cached_blocks(id), previous_end),
                   publish_end,
                   kv_state.prefix_consumer());
  }
}

void CompositeBlockManager::finish_prefetch(Sequence& seq,
                                            size_t hit_tokens,
                                            Block checkpoint) {
  KVCacheState& state = seq.host_kv_state();
  bind_sequence_state(state);
  for (const auto& [id, entry] : partitions_) {
    BlockManager& leaf = *entry.leaf;
    const CacheRetention retention = leaf.cache_retention();
    if (retention == CacheRetention::SEQUENCE) {
      continue;
    }
    const size_t stride = leaf.block_size();
    const size_t published = state.num_cached_blocks(id);
    auto slots = state.take_blocks(id);
    size_t end = std::min(hit_tokens / stride, slots.size());
    size_t begin = 0;
    if (retention == CacheRetention::RECURRENT && checkpoint.is_valid()) {
      // A completed Store read supplies the exact terminal checkpoint.
      leaf.release(slots);
      end = hit_tokens / stride;
      slots.resize(end);
      slots.back() = std::move(checkpoint);
    } else if (retention == CacheRetention::RECURRENT) {
      const size_t restored = RecurrentCacheRestore(stride).select_tokens(
          hit_tokens, slots.size(), [&](size_t i) {
            return slots[i].is_valid();
          });
      end = restored / stride;
      begin = end > 0 ? end - 1 : 0;
    } else if (retention == CacheRetention::WINDOW) {
      while (end > 0 && !slots[end - 1].is_valid()) {
        --end;
      }
      begin = end - std::min<size_t>(end, leaf.options().swa_blocks_per_seq());
    }

    // A sparse window or checkpoint keeps its absolute position. Release
    // aliases through the leaf while the transfer lease may still pin them.
    if (begin > 0) {
      leaf.release(std::span<Block>(slots).first(begin));
    }
    if (end < slots.size()) {
      leaf.release(std::span<Block>(slots).subspan(end));
      slots.resize(end);
    }
    if (slots.empty()) {
      continue;
    }
    if (retention == CacheRetention::WINDOW) {
      // Pinned pages and new Store destinations already carry their hashes.
      leaf.cache(slots);
    } else if (retention == CacheRetention::RECURRENT) {
      seq.update_linear_state_hashes(static_cast<uint32_t>(stride));
      leaf.cache(seq.tokens(),
                 slots,
                 end - 1,
                 seq.mm_data(),
                 seq.linear_state_hashes());
    } else {
      const size_t lookahead = leaf.options().num_lookahead_tokens();
      leaf.cache(seq.hash_tokens(lookahead),
                 slots,
                 std::min(published, end),
                 seq.mm_data(),
                 seq.block_hashes(static_cast<uint32_t>(stride), lookahead));
    }
    state.replace_composite_blocks(id, std::move(slots), end, end);
  }
  if (decoder_window(options_)) {
    state.set_shared_tokens_num(hit_tokens);
  }
  state.set_kv_cache_tokens_num(hit_tokens);
  state.set_prefix_cache_matched();
}

size_t CompositeBlockManager::num_blocks_in_prefix_cache() const {
  size_t total = 0;
  for (const auto& [id, entry] : partitions_) {
    total += entry.leaf->num_blocks_in_prefix_cache();
  }
  return total;
}

const CompositeBlockManager::LeafEntry* CompositeBlockManager::capacity_leaf()
    const {
  // Smallest block_size = finest granularity = closest to the base block the
  // scheduler assumes. KV for normal models; C4 for DSV4.
  const LeafEntry* chosen = nullptr;
  for (const auto& [id, entry] : partitions_) {
    if (!entry.participates_in_admission) {
      continue;
    }
    if (chosen == nullptr ||
        entry.leaf->block_size() < chosen->leaf->block_size()) {
      chosen = &entry;
    }
  }
  return chosen;
}

bool CompositeBlockManager::reclaim_shared_cache() {
  CHECK(shared_block_pool_ != nullptr);
  if (shared_block_pool_->uses_slabs()) {
    return reclaim_shared_prefix();
  }
  for (auto& [id, entry] : partitions_) {
    if (entry.leaf->options().shared_block_pool() != shared_block_pool_) {
      continue;
    }
    // Each call takes only this leaf lock. A cached Block destructor may
    // re-enter its own free(), but never another leaf allocator.
    if (entry.leaf->evict_prefix_cache(1) != 0) {
      return true;
    }
  }
  return false;
}

bool CompositeBlockManager::reclaim_shared_prefix() {
  BlockManager& full_leaf = *leaf_of(BlockType::KV);
  BlockManager& linear_leaf = *leaf_of(BlockType::LINEAR);
  const std::vector<PrefixCacheEntry> full = full_leaf.prefix_cache_entries();
  const std::vector<PrefixCacheEntry> linear =
      linear_leaf.prefix_cache_entries();
  using HashIndex = std::
      unordered_map<XXH3Key, size_t, FixedStringKeyHash, FixedStringKeyEqual>;
  HashIndex full_indices;
  full_indices.reserve(full.size());
  for (size_t index = 0; index < full.size(); ++index) {
    full_indices.emplace(full[index].hash, index);
  }
  std::vector<size_t> order(full.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::sort(order.begin(), order.end(), [&full](size_t left, size_t right) {
    return full[left].block_index < full[right].block_index;
  });
  std::vector<std::optional<size_t>> parents(full.size());
  std::vector<bool> complete(full.size(), false);
  for (const size_t index : order) {
    const auto parent = full[index].parent
                            ? full_indices.find(*full[index].parent)
                            : full_indices.end();
    if (parent != full_indices.end()) {
      parents[index] = parent->second;
    }
    complete[index] = full[index].chain_known &&
                      (!full[index].parent || (parents[index].has_value() &&
                                               complete[*parents[index]]));
  }
  HashIndex linear_indices;
  linear_indices.reserve(linear.size());
  for (size_t index = 0; index < linear.size(); ++index) {
    linear_indices.emplace(linear[index].hash, index);
  }
  constexpr size_t kNoCheckpoint = std::numeric_limits<size_t>::max();
  constexpr size_t kSharedCheckpoint = kNoCheckpoint - 1;
  std::vector<size_t> owners(full.size(), kNoCheckpoint);
  std::vector<std::optional<size_t>> checkpoints(full.size());
  std::vector<bool> restorable(linear.size(), false);
  for (size_t index = 0; index < full.size(); ++index) {
    const auto checkpoint = full[index].dependency
                                ? linear_indices.find(*full[index].dependency)
                                : linear_indices.end();
    if (complete[index] && checkpoint != linear_indices.end()) {
      checkpoints[index] = checkpoint->second;
      owners[index] = checkpoint->second;
      restorable[checkpoint->second] = true;
    }
  }
  // Merge checkpoint identity, rather than counting endpoints: MTP branches
  // belonging to one state still have exclusive ownership of their ancestors.
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    if (parents[*it].has_value()) {
      size_t& parent_owner = owners[*parents[*it]];
      if (parent_owner == kNoCheckpoint) {
        parent_owner = owners[*it];
      } else if (owners[*it] != kNoCheckpoint && parent_owner != owners[*it]) {
        parent_owner = kSharedCheckpoint;
      }
    }
  }
  const auto slab_benefit =
      [this](BlockType type,
             const std::vector<const PrefixCacheEntry*>& entries) {
        std::vector<int32_t> ids;
        ids.reserve(entries.size());
        for (const PrefixCacheEntry* entry : entries) {
          ids.emplace_back(entry->block_id);
        }
        return shared_block_pool_->reclaimable_slab_count(type, ids);
      };
  std::vector<const PrefixCacheEntry*> full_orphans;
  std::vector<const PrefixCacheEntry*> linear_orphans;
  full_orphans.reserve(full.size());
  linear_orphans.reserve(linear.size());
  for (size_t index = 0; index < full.size(); ++index) {
    if (owners[index] == kNoCheckpoint && full[index].evictable) {
      full_orphans.emplace_back(&full[index]);
    }
  }
  for (size_t index = 0; index < linear.size(); ++index) {
    if (!restorable[index] && linear[index].evictable) {
      linear_orphans.emplace_back(&linear[index]);
    }
  }
  const size_t full_benefit = slab_benefit(BlockType::KV, full_orphans);
  const size_t linear_benefit = slab_benefit(BlockType::LINEAR, linear_orphans);
  const auto evict_orphans =
      [](BlockManager& leaf,
         const std::vector<const PrefixCacheEntry*>& entries,
         size_t benefit) {
        bool reclaimed = false;
        for (const PrefixCacheEntry* entry : entries) {
          reclaimed = leaf.evict_cached_block(entry->hash) || reclaimed;
          if (reclaimed && benefit == 0) {
            break;
          }
        }
        return reclaimed;
      };
  const bool prefer_full = linear_orphans.empty() ||
                           (!full_orphans.empty() &&
                            (full_benefit > linear_benefit ||
                             (full_benefit == linear_benefit &&
                              full_orphans.front()->last_access_time <=
                                  linear_orphans.front()->last_access_time)));
  if (prefer_full) {
    if (evict_orphans(full_leaf, full_orphans, full_benefit) ||
        evict_orphans(linear_leaf, linear_orphans, linear_benefit)) {
      return true;
    }
  } else if (evict_orphans(linear_leaf, linear_orphans, linear_benefit) ||
             evict_orphans(full_leaf, full_orphans, full_benefit)) {
    return true;
  }

  // A checkpoint and the Full suffix used only by it form one eviction unit.
  // Shared ancestors stay cached for other recoverable checkpoints.
  std::vector<size_t> exclusive_counts(linear.size(), 0);
  for (size_t index = 0; index < full.size(); ++index) {
    if (owners[index] < linear.size() && full[index].evictable) {
      ++exclusive_counts[owners[index]];
    }
  }
  std::vector<std::vector<const PrefixCacheEntry*>> exclusive(linear.size());
  for (size_t index = 0; index < linear.size(); ++index) {
    exclusive[index].reserve(exclusive_counts[index]);
  }
  for (size_t index = 0; index < full.size(); ++index) {
    if (owners[index] < linear.size() && full[index].evictable) {
      exclusive[owners[index]].emplace_back(&full[index]);
    }
  }
  std::optional<size_t> victim;
  size_t best_benefit = 0;
  for (size_t index = 0; index < linear.size(); ++index) {
    if (!linear[index].evictable || !restorable[index]) {
      continue;
    }
    const size_t benefit = slab_benefit(BlockType::KV, exclusive[index]) +
                           shared_block_pool_->reclaimable_slab_count(
                               BlockType::LINEAR, {linear[index].block_id});
    if (!victim.has_value() || benefit > best_benefit) {
      victim = index;
      best_benefit = benefit;
    }
  }
  if (victim.has_value() &&
      linear_leaf.evict_cached_block(linear[*victim].hash)) {
    for (const PrefixCacheEntry* entry : exclusive[*victim]) {
      full_leaf.evict_cached_block(entry->hash);
    }
    return true;
  }

  // If checkpoints are pinned, an unused Full block may still be reclaimed.
  // Drop its dependent cache records where possible; live aliases remain valid.
  for (size_t index = 0; index < full.size(); ++index) {
    if (!full[index].evictable ||
        !full_leaf.evict_cached_block(full[index].hash)) {
      continue;
    }
    std::vector<bool> survives(linear.size(), false);
    for (size_t endpoint = 0; endpoint < full.size(); ++endpoint) {
      if (!checkpoints[endpoint].has_value()) {
        continue;
      }
      std::optional<size_t> current = endpoint;
      while (current.has_value() && *current != index) {
        current = parents[*current];
      }
      if (!current.has_value()) {
        survives[*checkpoints[endpoint]] = true;
      }
    }
    for (size_t state = 0; state < linear.size(); ++state) {
      if (restorable[state] && !survives[state]) {
        linear_leaf.evict_cached_block(linear[state].hash);
      }
    }
    return true;
  }
  return false;
}

CacheGrowthRequirements CompositeBlockManager::cache_growth_requirements(
    const Sequence& sequence,
    size_t num_tokens,
    int32_t dp_rank,
    std::optional<size_t> chunk_end_tokens) const {
  const KVCacheState& state = cache_tier_ == CacheTier::HOST
                                  ? sequence.host_kv_state()
                                  : sequence.kv_state();
  CacheGrowthRequirements requirements{.dp_rank = dp_rank,
                                       .target_tokens = num_tokens};
  requirements.partitions.reserve(partitions_.size());
  for (const auto& [id, entry] : partitions_) {
    const BlockManager& leaf = *entry.leaf;
    const SequenceCacheView current = state.view(id);
    CacheBlockGrowthRequirements growth;
    if (leaf.cache_retention() == CacheRetention::WINDOW) {
      const auto window =
          plan_window_growth(leaf,
                             sequence,
                             state,
                             chunk_end_tokens.value_or(num_tokens),
                             decoder_window(options_));
      growth.additional_blocks = window.live_blocks;
      if (chunk_end_tokens && window.expired_blocks > 0) {
        growth.recyclable_blocks = leaf.num_recyclable_window_blocks(
            state.blocks(id).slice(0, window.expired_blocks),
            window.live_blocks);
      }
    } else if (uses_recurrent_slots(leaf.cache_retention())) {
      const auto plan = plan_recurrent_growth(leaf, sequence, state);
      growth.additional_blocks =
          plan.can_advance_with(/*allocated_slots=*/0) ? 0 : 1;
      // Admission reports the upper bound without hashing or probing the index.
      growth.optional_blocks =
          plan.additional_slots(/*checkpoint_cached=*/false) -
          growth.additional_blocks;
    } else {
      growth.additional_blocks =
          append_block_count(leaf, current.logical_blocks, num_tokens);
    }
    requirements.partitions.emplace_back(
        CachePartitionGrowthRequirements{.partition_id = id,
                                         .retention = leaf.cache_retention(),
                                         .token_stride = leaf.block_size(),
                                         .current = current,
                                         .growth = growth});
  }
  return requirements;
}

CacheCapacitySnapshot CompositeBlockManager::capacity_snapshot(
    int32_t dp_rank) const {
  CacheCapacitySnapshot snapshot{.dp_rank = dp_rank};
  snapshot.partitions.reserve(partitions_.size());
  for (const auto& [id, entry] : partitions_) {
    const BlockManager& leaf = *entry.leaf;
    std::optional<size_t> shared_units;
    if (shared_block_pool_ &&
        leaf.options().shared_block_pool() == shared_block_pool_) {
      shared_units = shared_block_pool_->slots_per_block(leaf.block_type());
    }
    snapshot.partitions.emplace_back(CachePartitionCapacity{
        .partition_id = id,
        .retention = leaf.cache_retention(),
        .token_stride = leaf.block_size(),
        .participates_in_admission = entry.participates_in_admission,
        .blocks = leaf.capacity_snapshot(),
        .shared_units_per_block = shared_units});
  }
  if (shared_block_pool_) {
    snapshot.shared_pool = SharedCacheCapacity{
        .unit = shared_block_pool_->uses_slabs() ? SharedCacheUnit::BYTES
                                                 : SharedCacheUnit::SLOTS,
        .total_units = shared_block_pool_->num_total_slots(),
        .free_units = shared_block_pool_->num_free_slots(),
        .used_units = shared_block_pool_->num_used_slots()};
  }
  return snapshot;
}

size_t CompositeBlockManager::num_free_blocks() const {
  if (shared_block_pool_) {
    return shared_block_pool_->num_free_slots();
  }
  // Reports one admission leaf's raw block count. Mixing leaves of different
  // block_size would make num_free * block_size() meaningless.
  const LeafEntry* leaf = capacity_leaf();
  return leaf == nullptr ? 0 : leaf->leaf->num_free_blocks();
}

size_t CompositeBlockManager::num_used_blocks() const {
  if (shared_block_pool_) {
    return shared_block_pool_->num_used_slots();
  }
  const LeafEntry* leaf = capacity_leaf();
  return leaf == nullptr ? 0 : leaf->leaf->num_used_blocks();
}

double CompositeBlockManager::kv_cache_utilization() const {
  if (shared_block_pool_) {
    return static_cast<double>(shared_block_pool_->num_used_slots()) /
           shared_block_pool_->num_total_slots();
  }
  const LeafEntry* leaf = capacity_leaf();
  return leaf == nullptr ? 0.0 : leaf->leaf->kv_cache_utilization();
}

size_t CompositeBlockManager::admission_capacity() const {
  if (shared_block_pool_) {
    return shared_block_pool_->num_total_slots();
  }
  const auto* leaf = capacity_leaf();
  return leaf == nullptr ? 0 : leaf->leaf->admission_capacity();
}

size_t CompositeBlockManager::num_total_blocks() const {
  if (shared_block_pool_) {
    return shared_block_pool_->num_total_slots();
  }
  const LeafEntry* leaf = capacity_leaf();
  return leaf == nullptr ? 0 : leaf->leaf->num_total_blocks();
}

void CompositeBlockManager::reserve_virtual_memory_padding_blocks() {
  if (virtual_block_pool_) {
    VmmKVBlocks padding;
    padding.reserve(partitions_.size());
    for (const auto& [id, entry] : partitions_) {
      if (entry.leaf->options().virtual_block_pool()) {
        padding.push_back({{CacheNamespace::MAIN, id.ordinal}, {0}});
      }
    }
    virtual_block_pool_->reserve_padding(std::move(padding));
    return;
  }
  for (auto& [id, entry] : partitions_) {
    entry.leaf->reserve_virtual_memory_padding_blocks();
  }
}

}  // namespace xllm

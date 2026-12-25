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

#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "core/common/types.h"
#include "core/kv_cache/block/block.h"
#include "core/kv_cache/block/cache_partition_binding.h"
#include "core/kv_cache/layout/sequence_cache_view.h"
#include "core/kv_cache/transfer/pd_cache_transfer.h"
#include "core/util/slice.h"

namespace xllm {

class CacheTableLayout;

class KVCacheState {
 public:
  const std::shared_ptr<PrefixCacheProducer>& prefix_consumer() const {
    return prefix_consumer_;
  }
  void set_prefix_consumer(std::shared_ptr<PrefixCacheProducer> consumer) {
    prefix_consumer_ = std::move(consumer);
  }
  const std::shared_ptr<PrefixCacheProducer>& prefix_producer() const {
    return prefix_producer_;
  }
  void set_prefix_producer(std::shared_ptr<PrefixCacheProducer> producer) {
    prefix_producer_ = std::move(producer);
  }
  size_t kv_cache_tokens_num() const { return kv_cache_tokens_num_; }
  void set_kv_cache_tokens_num(size_t num);
  void incr_kv_cache_tokens_num(size_t num);

  const SlabPlacement& slab_placement() const { return slab_placement_; }
  void set_slab_placement(const SlabPlacement& placement) {
    slab_placement_ = placement;
  }

  // Register layout identity before mounting resources. A legacy binding is
  // optional and exists only for worker/export callers still using BlockType.
  void bind_partition(const CachePartitionId& id,
                      CacheRetention retention,
                      std::optional<BlockType> legacy_type = std::nullopt);
  SequenceCacheView view(const CachePartitionId& id) const;
  Slice<Block> blocks(const CachePartitionId& id) const;
  size_t num_blocks(const CachePartitionId& id) const;
  void add_blocks(const CachePartitionId& id, const std::vector<Block>& blocks);
  // Compact the previous read/write pair or sparse restore to its live source.
  void retain_recurrent_source(const CachePartitionId& id);
  // Preserve logical table positions for both replay gaps and reused blocks.
  void append_window_blocks(const CachePartitionId& id,
                            size_t skipped_blocks,
                            std::span<const size_t> recycled_positions,
                            std::vector<Block>&& live_blocks);
  void mount_composite_shared(const CachePartitionId& id,
                              std::vector<Block>&& blocks);
  void replace_composite_blocks(const CachePartitionId& id,
                                std::vector<Block>&& blocks,
                                size_t shared,
                                size_t published);
  void set_shared_blocks_num(const CachePartitionId& id, size_t num);
  void erase_blocks(const CachePartitionId& id);
  std::vector<Block> take_blocks(const CachePartitionId& id);
  size_t shared_blocks_num(const CachePartitionId& id) const;
  size_t num_cached_blocks(const CachePartitionId& id) const;
  void set_num_cached_blocks(const CachePartitionId& id, size_t n);

  // Drop a logical suffix and clamp shared reach and paged publication. The
  // recurrent publication cursor counts checkpoints, not compact live slots.
  void truncate_blocks(const CachePartitionId& id, size_t logical_end);
  // Release a physical prefix while retaining its logical positions (SWA).
  void release_blocks_before(const CachePartitionId& id, size_t logical_end);

  // Transitional borrow for prefix insertion and recurrent live-slot updates.
  // Prefer mount/truncate/take operations for ownership changes.
  std::vector<Block>* mutable_blocks(const CachePartitionId& id);

  // Legacy worker-slot compatibility. New allocation paths use partition IDs.
  // Blocks held under `type`; empty slice when the type is absent.
  Slice<Block> blocks(BlockType type) const;
  // Mutable block list for `type`, created on demand.
  std::vector<Block>* mutable_blocks(BlockType type);
  // Number of blocks held under `type`.
  size_t num_blocks(BlockType type) const;
  void append_pinned_blocks(std::vector<Block>& pinned,
                            std::optional<BlockType> excluded_type) const;
  // True if the sequence holds any cache-bearing blocks (KV / SWA / C4 / C128).
  // Excludes EMBEDDING, which is a per-sequence resource, not token cache. Used
  // to decide whether an allocation that started from an empty sequence should
  // be fully rolled back on failure (vs. a grow on an already-populated seq).
  bool has_any_blocks() const;

  // True after this cache tier has completed its prefix-cache probe.  This is
  // deliberately independent from has_any_blocks(): a completed probe may
  // have matched zero blocks, and a Mooncake prefetch may have populated Host
  // blocks before HBM has been probed.
  bool prefix_cache_matched() const { return prefix_cache_matched_; }
  void set_prefix_cache_matched(bool matched = true) {
    prefix_cache_matched_ = matched;
  }
  void append_flat_kv_slots(size_t first_token,
                            std::vector<int32_t>& slots) const;

  void add_blocks(BlockType type, const std::vector<Block>& new_blocks);
  void add_shared_blocks(std::vector<Block>&& blocks,
                         size_t current_total_num_tokens);
  // Composite mount for DSV4 admission: install the (possibly gap-containing)
  // shared block vector for `type` at logical positions [0, blocks.size()).
  // The vector came directly from this state's/type's prefix-cache probe, so
  // its logical length is also the actual per-type cache hit cursor. Does NOT
  // touch kv_cache_tokens_num_; the composite advances that once after all
  // leaves have mounted, so all leaves observe a consistent usable-token
  // count while retaining their independent cache hit cursors.
  void mount_composite_shared(BlockType type,
                              std::vector<Block>&& shared_blocks);
  // Replace the full block vector and its shared/cache publication metadata.
  void replace_composite_blocks(BlockType type,
                                std::vector<Block>&& blocks,
                                size_t num_shared_blocks,
                                size_t cache_publish_cursor);
  void set_shared_blocks_num(BlockType type, size_t num);
  // Drop all blocks held under `type` (releases their Block refs and removes
  // the map entry).
  void erase_blocks(BlockType type);

  // Move the blocks for `type` out without dropping their references.  The
  // caller becomes responsible for the returned aliases and may mount them
  // again after combining probes from another cache tier.
  std::vector<Block> take_blocks(BlockType type);

  // Number of shared (prefix-cache-hit) blocks held under `type`.
  size_t shared_blocks_num(BlockType type) const;
  // Number of shared tokens for this sequence. Sequence-level: the value is the
  // same across block types, so it takes no BlockType.
  size_t shared_tokens_num() const;
  void set_shared_tokens_num(size_t tokens) { exact_shared_tokens_ = tokens; }
  std::optional<size_t> swa_replay_start() const { return swa_replay_start_; }
  void set_swa_replay_start(size_t start) { swa_replay_start_ = start; }

  // Prefix-cache cursor in units of this BlockType's blocks. It starts at the
  // actual logical reach returned by this state/type's probe (not the common
  // sequence restore length), then advances as newly forwarded blocks are
  // inserted. For sparse SWA this is a logical position and may span invalid
  // placeholders. Grows monotonically:
  //   - Admission mount: set to that type's retained probe-vector length.
  //   - Pre-grow hook: after processing positions through `end`, advance the
  //     cursor to `end`. Sparse SWA may intentionally insert only the trailing
  //     window of each cache unit while skipping earlier positions.
  //   - reset(): cleared alongside the rest of the sequence's cache state.
  size_t num_cached_blocks(BlockType type) const;
  // Per-type cursor table. Callers that need a stable snapshot must copy it.
  std::map<BlockType, size_t> num_cached_blocks() const;
  void set_num_cached_blocks(BlockType type, size_t n);

  size_t current_max_tokens_capacity() const;

  void bind_cache_tables(std::shared_ptr<const CacheTableLayout> tables) {
    cache_tables_ = std::move(tables);
  }
  const std::shared_ptr<const CacheTableLayout>& cache_tables() const {
    return cache_tables_;
  }
  Slice<Block> secondary_window_blocks() const;
  bool has_multi_block_export() const;

  // Per-sequence embedding-row block (BlockType::EMBEDDING): returns the
  // EMBEDDING block id, or -1 when absent. Used for embedding_ids export
  // (spec-decode EmbeddingCache). Other block types read via blocks(type).
  int32_t get_embedding_block_id() const;

  // Linear-state live slot id (BlockType::LINEAR), or -1 when absent.
  int32_t get_linear_block_id() const;

  // Adapt sequence storage at the transfer boundary. The operation owns wire
  // mappings and progress; it never borrows the Sequence or this state.
  void start_pd_send(TransferKVInfo info);
  void start_pd_receive(size_t target_tokens);
  PDCacheTransfer::Chunk prepare_pd_push(uint32_t seq_len,
                                         uint32_t kv_split_size);
  const std::shared_ptr<PDCacheTransfer>& pd_transfer() const {
    return pd_transfer_;
  }
  void clear_pd_transfer() { pd_transfer_.reset(); }

  // Pin every retained partition, including sequence-scoped state, through an
  // asynchronous transfer without retaining the Sequence itself.
  std::shared_ptr<KVCacheBlockLease> retain_blocks() const;

  void reset();

 private:
  std::vector<PDCacheTransfer::BlockGroup> pd_block_groups() const;
  const CachePartitionId& partition_id(BlockType type) const;
  const CachePartitionId& writable_partition_id(BlockType type);
  void remember_restore_point(const CachePartitionId& id,
                              const std::vector<Block>& blocks,
                              size_t shared);
  void remember_block_size(const CachePartitionId& id,
                           const std::vector<Block>& blocks);

  // Scheduling progress and physical readability are separate facts.
  std::shared_ptr<PrefixCacheProducer> prefix_producer_;
  std::shared_ptr<PrefixCacheProducer> prefix_consumer_;
  size_t kv_cache_tokens_num_ = 0;

  bool prefix_cache_matched_ = false;

  // Layout bindings do not own blocks and are copied on fork.
  std::shared_ptr<const CacheTableLayout> cache_tables_;
  std::map<BlockType, CachePartitionId> legacy_bindings_;
  std::map<CachePartitionId, CacheRetention> retentions_;

  SlabPlacement slab_placement_;

  // Sorted identities keep allocation/release traversal deterministic.
  std::map<CachePartitionId, std::vector<Block>> composite_blocks_;
  // Sliding windows preserve logical indices after releasing a prefix.
  std::map<CachePartitionId, size_t> released_prefix_;

  // Logical block size is layout metadata, not Block ownership state. Host
  // offload moves physical Block handles into an asynchronous queue and leaves
  // invalid placeholders behind, so capacity calculations cannot read size()
  // from the first current handle.
  std::map<CachePartitionId, size_t> block_sizes_;

  std::shared_ptr<PDCacheTransfer> pd_transfer_;
  std::optional<size_t> exact_shared_tokens_;
  std::optional<size_t> swa_replay_start_;

  // Mounted recurrent restore boundary survives live-vector compaction.
  std::map<CachePartitionId, size_t> restore_tokens_;

  // Shared logical reach per partition.
  std::map<CachePartitionId, uint32_t> num_owned_shared_blocks_;

  // Pre-grow cache insert cursor per partition. See num_cached_blocks() above.
  std::map<CachePartitionId, size_t> num_cached_blocks_;
};

}  // namespace xllm

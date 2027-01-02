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

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/common/macros.h"
#include "core/kv_cache/block/block.h"
#include "core/kv_cache/layout/paged_cache_partition.h"

namespace xllm {

class CacheTableLayout;
class KVCacheEventJournal;
class StaticKVLayout;
class VmmKVLayout;

// Construction settings shared by local and Host-backed cache coordination.
class KVCacheManagerOptions final {
 public:
  using HostBlockCounts = std::map<BlockType, uint32_t>;
  // Empty for caches that must not publish, including external draft caches.
  PROPERTY(std::string, kv_events_config);
  PROPERTY(std::shared_ptr<KVCacheEventJournal>, event_journal);
  PROPERTY(uint32_t, num_blocks) = 0;
  PROPERTY(uint32_t, host_num_blocks) = 0;
  // Host prefix-cache capacity keyed by the cache block type. Empty keeps the
  // legacy flat-KV behavior and uses host_num_blocks for BlockType::KV.
  PROPERTY(HostBlockCounts, host_num_blocks_by_type) = {};
  PROPERTY(int32_t, block_size) = 0;
  PROPERTY(bool, enable_linear_state) = false;
  // Total physical state slots [0, N) for the unified GDN/KPool slot pool
  // (= num_linear_state_blocks). Only used when enable_linear_state is true.
  PROPERTY(int32_t, linear_state_num_slots) = 0;
  // Effective prefill chunk size used as the state checkpoint interval.
  PROPERTY(int32_t, linear_state_chunk_stride) = -1;
  PROPERTY(bool, enable_prefix_cache) = true;
  PROPERTY(bool, enable_disagg_pd) = false;
  PROPERTY(bool, enable_kvcache_store) = false;
  // Host prefix-cache offload (host_blocks_factor > 1). Wraps composite
  // leaves in ConcurrentBlockManagerImpl so the async D2H offload callback
  // can free blocks off-thread safely.
  PROPERTY(bool, share_fabric_host_storage) = false;
  PROPERTY(bool, enable_host_offload) = false;
  PROPERTY(bool, layerwise_host_offload) = false;
  PROPERTY(bool, enable_vmm_kvcache) = false;
  PROPERTY(bool, enable_shared_kv_cache) = false;
  PROPERTY(uint32_t, shared_linear_state_slots) = 1;
  PROPERTY(std::shared_ptr<const StaticKVLayout>, shared_layout);
  PROPERTY(size_t, virtual_block_bytes) = 0;
  PROPERTY(std::shared_ptr<const VmmKVLayout>, virtual_partition_layout);
  PROPERTY(std::string, model_id);  // Model ID for multi-model support
  // Base SWA/cache-state block rows retained per sequence.
  PROPERTY(uint32_t, swa_blocks_per_seq) = 0;
  // Total physical SWA rows. This is computed by the KV cache estimator and
  // shared with the device tensor shape to keep both id spaces identical.
  PROPERTY(uint32_t, swa_num_blocks) = 0;
  // Scheduler token budget used to size the shared SWA burst pool.
  PROPERTY(uint32_t, max_tokens_per_batch) = 0;
  // For CompositeBlockManager.
  PROPERTY(std::shared_ptr<const CacheTableLayout>, cache_tables);
  PROPERTY(std::vector<PagedCachePartition>, grouped_partitions) = {};
  PROPERTY(uint32_t, max_seqs_per_batch) = 0;
  PROPERTY(size_t, num_lookahead_tokens) = 0;
  PROPERTY(uint32_t, num_embedding_blocks) = 0;
  PROPERTY(uint32_t, num_speculative_tokens) = 0;
  PROPERTY(bool, track_embedding_releases) = false;
  PROPERTY(bool, instance_is_decode) = false;
};

}  // namespace xllm

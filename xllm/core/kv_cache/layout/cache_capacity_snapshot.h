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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "core/kv_cache/layout/cache_partition.h"

namespace xllm {

// Mapped blocks include active, cache-only and free handles. Reserved pages
// are already backed but have no handles yet. Only new mappings draw from
// the physical page budget shared by partitions on the same DP rank.
struct CacheVirtualPageCapacity {
  size_t blocks_per_virtual_page;
  size_t physical_pages_per_virtual_page;
  size_t mapped_blocks = 0;
  size_t reserved_virtual_pages = 0;
  size_t available_physical_pages = 0;
  size_t pending_padding_blocks = 0;
};

// Counts logical handles in this partition, including recurrent state slots.
// Padding is excluded. Free handles do not include cache-only aliases; cached
// counts can include active aliases, so these fields must not be summed.
struct CacheBlockCapacity {
  size_t configured_blocks = 0;
  // Virtual caches include growth allowed by the sampled physical budget.
  size_t free_blocks = 0;
  size_t used_blocks = 0;
  size_t prefix_cached_blocks = 0;
  // Current backing limit, including held handles. Shared partitions project
  // the whole pool into their own units and must also honor the shared budget.
  // A virtual cache bound is advisory, never proof of permanent failure.
  size_t admission_blocks = 0;
  std::optional<CacheVirtualPageCapacity> virtual_pages;
};

struct CachePartitionCapacity {
  CachePartitionId partition_id;
  CacheRetention retention;
  size_t token_stride;
  bool participates_in_admission;
  CacheBlockCapacity blocks;
  // Present only when this partition draws from the snapshot's shared pool.
  std::optional<size_t> shared_units_per_block;
};

enum class SharedCacheUnit : int8_t { SLOTS, BYTES };

// Shared physical accounting is reported once, rather than once per partition.
// Free bytes do not promise a placement: fragmentation and logical IDs also
// constrain allocation. Used units exclude cache-only ownership.
struct SharedCacheCapacity {
  SharedCacheUnit unit;
  size_t total_units;
  size_t free_units;
  size_t used_units;
};

class VmmKVLayout;

// Windows and histories have independent page boundaries. Their combined
// capacity includes pages already mapped for this rank plus unclaimed pages.
struct CachePartitionPageBudget {
  std::shared_ptr<const VmmKVLayout> layout;
  size_t page_size;
  size_t total_pages;
};

// Values are sampled under the resources' existing synchronization; this is
// neither an atomic observation across partitions nor an allocation guarantee.
struct CacheCapacitySnapshot {
  int32_t dp_rank;
  std::vector<CachePartitionCapacity> partitions;
  std::optional<SharedCacheCapacity> shared_pool;
  std::optional<CachePartitionPageBudget> partition_pages;
};

}  // namespace xllm

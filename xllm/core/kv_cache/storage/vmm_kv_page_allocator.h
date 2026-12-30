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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/kv_cache/storage/kv_cache_mapping_plan.h"

namespace xllm {

// Resident reserves are already paid for. Keep the remaining physical budget
// in pages so partitions with different mapping costs can share it.
struct VmmKVPageCapacity {
  size_t unmapped_virtual_pages = 0;
  size_t reserved_virtual_pages = 0;
  size_t available_physical_pages = 0;
  size_t physical_pages_per_virtual_page;
  size_t mapped_partition_pages = 0;
};

inline size_t available_virtual_pages(const VmmKVPageCapacity& capacity) {
  if (capacity.unmapped_virtual_pages == 0) {
    return capacity.reserved_virtual_pages;
  }
  return capacity.reserved_virtual_pages +
         std::min(capacity.unmapped_virtual_pages,
                  capacity.available_physical_pages /
                      capacity.physical_pages_per_virtual_page);
}

// Already mapped pages precede newly charged pages. Cancellation must return
// the former to the reserve and unmap only the latter.
struct VmmKVPageBatch {
  std::vector<int64_t> page_ids;
  size_t num_preallocated = 0;
};

// KV page operations supplied by the runtime. Implementations retain the
// shared memory budget and mapping coordination; cache block managers do not
// depend on model lifecycle, weight reservations or distributed RPCs.
class VmmKVPageAllocator {
 public:
  virtual ~VmmKVPageAllocator() = default;

  virtual bool is_initialized() const = 0;
  virtual void start_prealloc_thread(const std::string& model_id) = 0;

  virtual std::optional<VmmKVPageBatch> reserve_kv_cache_pages(
      const std::string& model_id,
      int32_t dp_rank,
      size_t count) = 0;
  // Refill only after growth commits. A cancelled batch can return its
  // resident pages directly without triggering speculative mappings.
  virtual void commit_kv_cache_pages(const std::string& /*model_id*/,
                                     int32_t /*dp_rank*/) {}
  virtual void rollback_kv_cache_pages(const std::string& model_id,
                                       int32_t dp_rank,
                                       const VmmKVPageBatch& batch) {
    free_kv_cache_pages(model_id, dp_rank, batch.page_ids);
  }
  virtual void free_kv_cache_pages(
      const std::string& model_id,
      int32_t dp_rank,
      const std::vector<int64_t>& virtual_page_ids) = 0;
  virtual void trim_kv_cache(const std::string& model_id, int32_t dp_rank) = 0;

  // Windows and histories share a physical budget but have independent block
  // IDs. Offset-only allocators cannot back such a transaction.
  virtual bool reserve_blocks(const std::string&, std::vector<VmmKVBlocks>) {
    return false;
  }
  virtual bool release_blocks(const std::string&, std::vector<VmmKVBlocks>) {
    return false;
  }

  // A scheduling hint only. reserve_kv_cache_pages performs the reservation.
  virtual VmmKVPageCapacity page_capacity(const std::string& model_id,
                                          int32_t dp_rank) const = 0;
  size_t get_num_available_virt_pages(const std::string& model_id,
                                      int32_t dp_rank) const {
    return available_virtual_pages(page_capacity(model_id, dp_rank));
  }
  virtual size_t get_num_inuse_virt_pages(const std::string& model_id,
                                          int32_t dp_rank) const = 0;
  virtual size_t get_num_reserved_virt_pages(const std::string& model_id,
                                             int32_t dp_rank) const = 0;
  virtual int64_t get_virt_page_id(int64_t block_id,
                                   size_t block_memory_size) const = 0;
  virtual size_t page_size() const = 0;
  virtual size_t phy_pages_per_virt_page(const std::string& model_id) const = 0;
};

}  // namespace xllm

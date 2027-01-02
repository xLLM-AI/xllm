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
#include <string>
#include <utility>
#include <vector>

#include "core/kv_cache/layout/vmm_kv_offsets.h"

namespace xllm {

struct KVTransferMapping;

// The optional lease keeps the mapping valid while registered for transfers.
struct VmmKVTransferRegion {
  void* base_address = nullptr;
  size_t size_bytes = 0;
  std::shared_ptr<void> lifetime;
  size_t page_size_bytes = 0;
  // Mooncake's buffer-0 protocol registers one fully backed virtual range. A
  // reserved arena with unmapped slots cannot be passed to the transport. The
  // provider must acquire a lease atomically with the residency check.
  bool fully_resident = false;
  // With elastic backing only pinned ranges are valid.
  bool elastic = false;
};

// The runtime supplies shared mappings and physical byte offsets for virtual
// KV caches without exposing model lifecycle or distributed coordination.
class VmmKVTransferProvider {
 public:
  virtual ~VmmKVTransferProvider() = default;

  virtual VmmKVTransferRegion memory_region() const = 0;

  virtual std::optional<PinnedKVBlocks> pin_blocks(
      const std::string& /*model_id*/,
      const std::vector<uint64_t>& /*block_ids*/) const {
    return std::nullopt;
  }

  virtual std::optional<PinnedKVPartitions> pin_partitions(
      const std::string& /*model_id*/,
      const std::vector<KVTransferMapping>& /*mappings*/) const {
    return std::nullopt;
  }

  virtual std::optional<VmmKVBlockGlobalOffsets> get_global_offsets_for_block(
      const std::string& model_id,
      int64_t layer_id,
      uint64_t block_id) const = 0;

  // Returns {UINT64_MAX, UINT64_MAX} for an invalid or unmapped block.
  virtual std::pair<uint64_t, uint64_t> get_global_offsets_for_block(
      const std::string& model_id,
      int64_t layer_id,
      uint64_t block_id,
      size_t block_size) const = 0;
};

}  // namespace xllm

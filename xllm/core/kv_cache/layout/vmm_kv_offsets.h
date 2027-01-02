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
#include <memory>
#include <optional>
#include <vector>

namespace xllm {

// Byte bases of one block in the shared physical-page pool mapping. Each role
// uses its own block geometry. INDEX is absent on layers that do not own it.
struct VmmKVBlockGlobalOffsets {
  uint64_t k_offset = 0;
  uint64_t v_offset = 0;
  std::optional<uint64_t> index_offset;
};

// One valid byte interval within a single physical page, relative to the
// shared arena. Consecutive intervals need not use adjacent physical pages.
struct VmmKVPageRange {
  uint64_t offset;
  uint64_t bytes;
};

struct VmmKVBlockRanges {
  std::vector<VmmKVPageRange> key;
  std::vector<VmmKVPageRange> value;
  std::vector<VmmKVPageRange> index;
};

struct PinnedKVBlocks {
  // Indexed by layer, then by position in the requested block list.
  std::vector<std::vector<VmmKVBlockRanges>> layers;
  std::shared_ptr<void> lifetime;
};

struct PinnedKVTensor {
  int32_t group_id;
  int64_t layer_id;
  int32_t role;
  // Each block contains only valid bytes, in the caller's local ID order.
  std::vector<std::vector<VmmKVPageRange>> blocks;
};

struct PinnedKVPartitions {
  std::vector<PinnedKVTensor> tensors;
  // All requested partitions share one physical page reservation.
  std::shared_ptr<void> lifetime;
};

}  // namespace xllm

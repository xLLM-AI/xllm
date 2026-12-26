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
#include <vector>

#include "core/kv_cache/layout/cache_partition.h"
#include "core/kv_cache/layout/sequence_cache_view.h"

namespace xllm {

// Handles requested by the next growth, before recycling or prefix eviction.
// Optional recurrent checkpoints may be omitted without blocking execution.
// Querying growth requirements does not probe caches, memoize hashes or pin
// block aliases.
struct CacheBlockGrowthRequirements {
  size_t additional_blocks = 0;
  size_t optional_blocks = 0;
  // Expired handles the window allocator can reuse in this chunk.
  size_t recyclable_blocks = 0;
};

struct CachePartitionGrowthRequirements {
  CachePartitionId partition_id;
  CacheRetention retention;
  // History/window token spacing, recurrent checkpoint stride, or one for
  // sequence resources. This is not a token-to-slot multiplier for state.
  size_t token_stride;
  SequenceCacheView current;
  CacheBlockGrowthRequirements growth;
};

// A read-only observation for an explicitly selected rank. Does not bind the
// sequence to that rank or reserve resources. Prefix matching can reduce
// requirements.
struct CacheGrowthRequirements {
  int32_t dp_rank;
  size_t target_tokens;
  std::vector<CachePartitionGrowthRequirements> partitions;
};

}  // namespace xllm
